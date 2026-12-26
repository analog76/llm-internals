# PyTorch AMP from First Principles

A foundations page: how mixed precision makes training faster without breaking it. The intuition and every worked example come from the [Medium post](https://medium.com/@analog76/pytorch-amp-from-first-principles-3c99b52a1e9c).

If you’ve trained a neural network in PyTorch, you’ve probably seen two lines show up in “make it faster” tutorials: `torch.autocast` and `GradScaler`. Together they're called **AMP, Automatic Mixed Precision**. They often give a large speedup and a big memory saving for very little code, but they can look like magic.

This post builds AMP from the ground up. We start with the hardware, look at what goes wrong when you naively use smaller numbers, and then see how PyTorch’s design fixes each problem, one piece at a time.

## 1. Start with the hardware: tensor cores

Modern NVIDIA GPUs have two kinds of math units:

- **CUDA cores** are general-purpose units that do one multiply-add at a time.
- **Tensor cores** are specialized units that multiply small *matrices* in a single instruction.

Deep learning is mostly matrix multiplication. A linear layer is a matmul, a convolution is computed as a matmul, and attention is a couple of matmuls. So tensor cores are where most of the speed is.

The catch is that tensor cores are fastest on **lower-precision numbers** such as 16-bit floats. Hand them 32-bit floats and you leave much of the hardware’s throughput unused.

## 2. Why float32 is slow and memory-hungry

By default, PyTorch stores every tensor as **float32**: 4 bytes per number, with about 7 decimal digits of precision.

That’s comfortable for accuracy, but it costs you twice:

1. **Compute.** float32 matmuls can’t use the fastest tensor-core paths.
2. **Memory and bandwidth.** Every activation saved for the backward pass takes 4 bytes. GPUs often spend more time *moving* data than computing on it, so bigger numbers mean more time waiting on memory.

## 3. Why float16 is fast

**float16** (half precision) uses 2 bytes per number. That gives you:

- **Tensor-core speed:** matmuls and convolutions run on the fast half-precision paths.
- **Half the memory:** activations take half the space, so you can fit bigger batches or bigger models.
- **Half the bandwidth:** moving half as many bytes means less waiting.

So why not run everything in float16? Because float16 has sharp limits.

## 4. float16’s limits: range and precision

A float has a sign bit, an exponent (which sets the *range*) and a mantissa (which sets the *precision*). float16 has only 5 exponent bits and 10 mantissa bits, and that gives it three hard limits:

| Property | float16 | float32 |
|---|---|---|
| Largest value | $\approx 65{,}504$ | $\approx 3.4 \times 10^{38}$ |
| Smallest normal positive | $\approx 6.1 \times 10^{-5}$ | $\approx 1.2 \times 10^{-38}$ |
| Precision | $\approx 3$ digits | $\approx 7$ digits |

(float16 can go a little smaller using “subnormal” numbers, down to about $6 \times 10^{-8}$, but with very little precision left.)

Three things go wrong as a result:

- **Overflow:** anything above 65,504 becomes `inf`. For example, `exp(12)` is already about 162,755.
- **Underflow:** tiny values round to exactly **0**. In float16, `1e-8` becomes `0`.
- **Rounding:** with about 3 digits, `1.0001` rounds to `1.0`. Small updates can simply vanish.

## 5. The real danger: gradients underflow in the backward pass

Forward-pass activations usually sit in a reasonable range. **Gradients are different.** Backprop multiplies many small numbers together through the chain rule, and gradients for many weights end up tiny, often around $10^{-6}$ to $10^{-8}$ or smaller.

In float16 many of those values fall below the representable range and become **exactly zero**. A zero gradient means no update, so that part of the network silently stops learning. Nothing crashes; the model just trains worse.

So we have two problems to solve:

1. Some *operations* are numerically sensitive and shouldn’t run in float16.
2. *Gradients* are too small for float16 to represent.

AMP solves the first with **autocast** and the second with **GradScaler**.

## 6. The AMP design: mixed, not half

The key idea is in the name: **mixed** precision. Don’t convert the whole model to float16. Choose per operation.

- **Downcast to float16** the heavy, well-behaved ops where tensor cores shine: `matmul`, `mm`, `bmm`, `linear`, convolutions (`conv1d`, `conv2d`, `conv3d`), and scaled dot-product attention.
- **Keep in float32** the numerically sensitive ops: `softmax`, `exp`, `log`, `pow`, `layer_norm`, `group_norm`, `logsumexp`, and **loss functions** such as `mse_loss`, `nll_loss`, `cross_entropy` and `binary_cross_entropy_with_logits`.

Why those? Matmuls are many multiply-adds whose results fit comfortably in float16, and the tensor cores accumulate internally at higher precision. Exponentials, logs, normalizations and losses involve big ranges, sums over many elements, or tiny differences, which is exactly where float16’s overflow, underflow and rounding hurt.

Also important: the **model weights stay in float32**. Autocast only casts *copies* of them to float16 for the heavy ops. The optimizer updates the float32 originals, so small updates aren’t rounded away.

## 7. Autocast: a context manager with per-op casting tables

You turn this on with a context manager:

```python
with torch.autocast(device_type="cuda", dtype=torch.float16):
    output = model(input)
    loss = loss_fn(output, target)
```

What happens inside?

1. **Entering** the `with` block just flips a few thread-local flags: "autocast is on for CUDA, and the fast dtype is float16." **Exiting** restores the previous state and clears a small cache.
2. **The real decision happens per operation.** PyTorch’s dispatcher routes every op through an *autocast layer* first. Each op is registered with a **casting policy** from a **hard-coded table for each device type** (CUDA, CPU, MPS and others):
   - **lower precision:** cast all inputs to float16 (matmul, conv, linear…).
   - **fp32:** cast all inputs to float32 (exp, log, layer_norm, losses…).
   - **fp32 with an output-dtype argument:** for ops like `softmax`, run in float32 unless you asked for a specific output dtype.
   - **promote:** for ops that take several inputs (like `addcmul`, `dot`, `index_put`, `scatter_add`), run in the widest dtype among the inputs so nothing is silently truncated.
   - **Not in any table:** run in whatever dtype the inputs already have.
3. After casting, the op **redispatches** to the normal kernel.
4. **Caching:** casting the same float32 weight to float16 every time would waste work, so autocast casts each weight once per autocast region and reuses the float16 copy.

Two practical notes. On CPU, the default lower-precision type is **bfloat16** rather than float16. Also, autocast should wrap the **forward pass and the loss**, not the backward pass: backward ops automatically run in the same dtype their forward ops used.

## 8. GradScaler: rescuing gradients from underflow

Autocast decides which ops run in float16, but gradients can still underflow. The fix is simple:

> If gradients are too small to represent, make them bigger first, then shrink them back before using them.

$$
\frac{\partial (S \cdot L)}{\partial w} \;=\; \underbrace{S}_{\text{scale factor}} \cdot \underbrace{\frac{\partial L}{\partial w}}_{\text{true gradient}}
$$

**Worked example.** A true gradient of $10^{-8}$ becomes exactly 0 in float16. With the default scale $S = 2^{16} = 65{,}536$:

$$
10^{-8} \times 65{,}536 \approx 6.6 \times 10^{-4}
$$

That’s comfortably representable. After backward, divide by 65,536 (in float32) and you get the true gradient back.

Here’s what `GradScaler` does at each stage:

1. **Scale:** before `backward()`, multiply the loss by the scale factor. The default starting value is $2^{16} = 65{,}536$.
2. **Unscale:** after backward and *before* the optimizer step, multiply every gradient by $1/S$. In the same fused pass, check every gradient element for `inf` or `NaN`.
3. **Skip on overflow:** if *any* gradient is `inf` or `NaN`, the scale was too big and something overflowed. GradScaler **skips the optimizer step** for that iteration, so the bad gradients never touch the weights.
4. **Adjust the scale automatically:**
   - On overflow, **halve the scale** (backoff factor 0.5) and reset a counter.
   - After **2,000 consecutive clean steps** (the growth interval), **double the scale** (growth factor 2.0), since there’s probably room to go bigger.

The result is a scale that hovers near the largest safe value: big enough to keep tiny gradients alive, small enough not to overflow. The occasional skipped step early in training is normal; it’s the scaler calibrating itself.

## 9. Putting it together: the four calls

```python
scaler = torch.amp.GradScaler("cuda")

for input, target in loader:
    optimizer.zero_grad()

    # 1. Forward and loss under autocast
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(input)
        loss = loss_fn(output, target)

    # 2. Scale the loss, then backward
    scaler.scale(loss).backward()

    # 3. Unscale grads, check for inf/NaN, step only if clean
    scaler.step(optimizer)

    # 4. Adjust the scale factor for the next iteration
    scaler.update()
```

1. **`torch.autocast(...)`** picks float16 or float32 per op during forward and loss.
2. **`scaler.scale(loss).backward()`** multiplies the loss by the scale and runs backward, so gradients come out scaled.
3. **`scaler.step(optimizer)`** unscales the gradients, checks for `inf` and `NaN`, and calls `optimizer.step()` only if they're all finite.
4. **`scaler.update()`** halves the scale after an overflow or doubles it after 2,000 clean steps.

If you clip gradients, call **`scaler.unscale_(optimizer)`** first, so you clip the *true* gradients rather than the scaled ones:

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

## 10. The payoff

With roughly five extra lines of code you get:

- **Speed:** matmuls and convolutions run on tensor cores at half precision, often giving a substantial end-to-end speedup on modern GPUs (the exact gain depends on the model and the hardware).
- **Memory:** activations saved for backward take about half the space.
- **Scale:** that freed memory goes into **larger batches or larger models** on the same GPU.
- **Accuracy:** float32 master weights, float32 sensitive ops and dynamic loss scaling mean accuracy usually matches full float32 training.

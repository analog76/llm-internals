# torch.compile() in PyTorch

What Dynamo, AOTAutograd and Inductor each do, and how they work together — A beginners guide. The original is the [Medium post](https://medium.com/@analog76/torch-compile-in-pytorch-bddfa2af388d).

## 1. Eager mode: the starting point

**The problem.** We need a baseline to understand what “compiling” improves on.

**What it does.** By default, PyTorch runs in **eager mode**, just like normal Python. It sees one statement, runs it right away, returns to Python, and only then sees the next statement. It **never sees ahead**, so it can’t combine work across statements.

Each operation is still fast: the multiply runs in optimized C++ or GPU code, not slow Python math. What’s missing is the **big picture**.

```python
y = x * 2     # launch kernel 1, write the result to memory
y = y + 1     # launch kernel 2, read it back, write again
y = relu(y)   # launch kernel 3, read again, write again
```

A **kernel** is one small program that runs on the GPU (or CPU) for one operation. Three statements mean three kernels and three trips through memory.

So when people say “we wrote a custom kernel” or “this is kernel-bound,” they mean the actual GPU code that performs the arithmetic, not the Python-level training loop or the parallelism strategy

**Everyday analogy.** A cook gets the recipe by phone, **one instruction at a time**. “Take the milk out.” The cook walks to the fridge, gets the milk, and puts it on the counter. “Add sugar.” Walk to the pantry, come back. “Heat it.” Each step is done well, but because the cook never knows the next step, they can’t plan to fetch everything in one trip.

**Remember.** *Eager mode is one statement at a time with no look-ahead: each step is fast, but nothing is planned across steps.*

## 2. Why compile at all?

**The problem.** Running one statement at a time has three hidden costs, paid on **every** operation, every time:

1. **Python and dispatch overhead.** Each `x * 2` is a Python call. Inside PyTorch, a component called the **dispatcher** then works out which version to run: CPU or GPU, which number type, whether gradients are needed. That bookkeeping happens again for every op.
2. **Kernel launch overhead.** On a GPU, the CPU has to “launch” each kernel, which means queueing it to run. Each launch has a fixed cost. With small tensors the GPU can finish the work faster than the CPU can queue the next launch, so the GPU sits waiting.
3. **Memory traffic for every intermediate.** This is usually the biggest cost. Every intermediate result is written to memory and read back by the next op. GPUs can do arithmetic much faster than they can move data, so simple ops like add, multiply, and relu spend most of their time **moving bytes**, not computing.

**A worked example (arithmetic only).** Take `relu(x*2 + 1)` on 1,000,000 float32 numbers. Each float32 is 4 bytes, so one tensor is 4 MB.

| | Reads | Writes | Total moved |
|---|---|---|---|
| Eager: 3 kernels, each reads 4 MB and writes 4 MB | 12 MB | 12 MB | **24 MB** |
| Compiled into 1 fused kernel: read x once, write y once | 4 MB | 4 MB | **8 MB** |

Both versions do exactly the same math (3 million small operations). The fused one simply moves **3× fewer bytes** and launches 1 kernel instead of 3.

**When compiling does NOT help:**

- **Tiny workloads or scripts that run once.** Compiling itself takes time (often seconds). If the code runs only briefly, you never earn that time back.
- **Lots of graph breaks** (section 4). Each break splits the work into pieces that can’t be combined.
- **Shapes that change constantly.** These can cause repeated recompiles (section 5).
- **Work dominated by one big matrix multiply.** That already uses a highly tuned library, so there’s little left to gain.

**Everyday analogy.** Batch your errands. Going to the store once for the whole list beats three trips for three items, even if each trip is quick.

**Remember.** *Compiling saves the per-op overhead and the memory trips between ops, but it only pays off for code you run many times.*

## 3. Dynamo: someone has to see the whole function

**The problem.** To combine work, someone must look at the **whole function before it runs**. And it should do that **without making you rewrite your Python** in a special language. Older approaches (such as TorchScript) often asked users to change their code.

**What it does.** When you write `torch.compile(f)`, **Dynamo** steps in just before Python runs `f`. It reads the function’s **bytecode** (the low-level instructions Python compiles your code into) and follows it step by step. As it goes:

- every **tensor operation** is recorded into a **graph**, a list of ops and how data flows between them (`mul → add → relu`);
- ordinary **non-tensor Python** (integer math, fixed loops, lists) is simply worked out during this reading. It doesn’t need to appear in the graph.

While reading, Dynamo uses **fake tensors**: stand-ins that carry only a shape and a type, no actual numbers. So reading the function is cheap and computes nothing real.

Dynamo **does not** make anything faster by itself. It captures the graph and hands it to the next stages.

**Everyday analogy.** A chef **reads the whole recipe before starting**: “milk, sugar, heat. I’ll get the milk and sugar in one trip and use one pot.”

**Tiny example .** A custom “backend” (the function that receives Dynamo’s graph) just prints what it gets:

```python
import torch

# 1. A custom "backend": torch.compile hands it the graph Dynamo captured.
def print_graph_backend(graph_module, example_inputs):
    print("=== Graph that Dynamo captured ===")
    print(graph_module.code)          # the graph, shown as Python code
    return graph_module.forward       # run it as-is (no real compiling)

# 2. The plain Python function we want to compile.
def my_function(x, w):
    y = x * w        # multiply
    y = y + 1        # add
    return torch.relu(y)

# 3. Compile it with our backend, then call it once to trigger capture.
compiled_fn = torch.compile(my_function, backend=print_graph_backend)

x = torch.randn(4)
w = torch.randn(4)
result = compiled_fn(x, w)

# 4. Check it gives the same answer as normal (eager) PyTorch.
print("Result:      ", result)
print("Same as eager:", torch.allclose(result, my_function(x, w)))
```

```
=== Graph that Dynamo captured ===
def forward(self, L_x_ : torch.Tensor, L_w_ : torch.Tensor):
    l_x_ = L_x_
    l_w_ = L_w_
    y = l_x_ * l_w_;  l_x_ = l_w_ = None
    y_1 = y + 1;  y = None
    relu = torch.relu(y_1);  y_1 = None
    return (relu,)

Result:       tensor([0.8938, 1.2449, 0.0000, 1.4425])
Same as eager: True
```

Three Python operations became **one graph** with three steps.

**Remember.** *Dynamo reads your whole function ahead of time and writes down the tensor math as one graph, without you changing your code.*

## 4. Graph breaks: when Dynamo has to stop

**The problem.** Dynamo can only record **tensor math** into the graph. Sometimes it reaches something it can’t record. It doesn’t crash. It **stops the current graph**, lets normal Python run that part, and then **starts a new graph** afterwards. That is a **graph break**.

**What happens, in plain words.** You get two (or more) smaller graphs with ordinary Python between them. Each piece is still compiled, but nothing can be combined **across** the break.

**Everyday analogy.** The chef is following the recipe smoothly and reaches “taste and decide whether to add salt”. They can’t plan past that line without tasting. So they cook up to that point, stop and taste, then plan the rest.

Common scenarios (all Verified with `torch._dynamo.explain`)

| Scenario | Tiny code | Result | Plain reason |
|---|---|---|---|
| `print` / logging | `y = x*2; print('hi');`<br>`return y+1` | 2 graphs, 1 break | Printing is a side effect in the outside world, not tensor math ("Failed to trace builtin operator") |
| `.item()` | `s = y.sum().item();`<br>`return y + s` | 2 graphs, 1 break | It pulls a real number out of the tensor, and fake tensors have no real numbers ("Unsupported Tensor.item() call") |
| `if` on a tensor's value | `if y.sum() > 0:`<br>`return y+1` | 2 graphs, 1 break | Which branch to take depends on data Dynamo doesn't have while reading ("generic_jump") |
| `while` on tensor data | `while y.sum() < 100:`<br>`y = y*2` | Break reported ("generic_jump"); only the part before the loop was compiled, as graph `[mul, sum, lt]` | The number of loop turns depends on the data |
| `.tolist()` + plain Python/numpy math | `[math.sqrt(abs(t))`<br>`for t in y.tolist()]` | 2 graphs, 1 break | The data leaves the tensor world ("Tensor.tolist() with non-integer tensor"); numpy or C-extension code on the values breaks for the same reason |

**Things that do NOT break (Verified):**

- `for _ in range(3): x = x*2` gives **1 graph, 0 breaks**. The loop count is a fixed Python number, so Dynamo simply **unrolls** it (writes the body out 3 times).
- `if x.shape[0] > 4:` gives **1 graph, 0 breaks**. The shape is known while reading, so Dynamo picks the branch and records a **guard** ("this was compiled for size > 4"; see section 5).

**The cost.** No fusion across the break, so you get extra kernels, extra memory trips, and a return to Python between graphs.

**How to find them:**

- `torch._dynamo.explain(f)(x)` reports the graph count, break count, and reasons.
- Running with **`TORCH_LOGS="graph_breaks"`** prints each break as it happens.
- `torch.compile(f, fullgraph=True)` turns any break into an error.

## 5. Guards: is this compiled code still valid?

**The problem.** The compiled code was built under certain **assumptions**: input shape (say, 8 elements), number type (float32), device (CPU or GPU), whether gradients are needed, whether the model is in training mode. If any of those change, the old compiled code could be **wrong**. Something must check before reusing it.

**What it does.** For every assumption it relied on, Dynamo records a **guard**: a small, cheap check. Before each call, the guards run:

- **all pass**: use the cached compiled code (the fast path);
- **any fails**: compile again for the new situation and keep both versions.

**Everyday analogy.** A dinner planned for **4 guests**: if 8 show up, you re-plan the recipe instead of serving half portions.

## 6. AOTAutograd: plan the way back before you leave

**The problem.** Dynamo’s graph only covers the **forward** pass (computing the answer). Training also needs the **backward** pass (computing gradients). In eager mode, autograd builds the backward **while** the forward runs: each op leaves a note such as `MulBackward0` and **saves the tensors** it will need later, as in your autograd lessons. We want the backward **compiled and optimized too**, so it has to be known **ahead of time** (that is what "AOT" means).

**What it does:**

- **Traces autograd ahead of time.** It runs the forward on fake tensors with autograd turned on, and writes out both a **forward graph** and a **backward graph**.
- **Turns in-place ops into normal ones.** `c += 1` changes `c` in place, which bumps its version counter: the cause of the "modified by an inplace operation" error from your lessons. In-place changes make reordering risky, so AOTAutograd rewrites them as "make a new tensor". Verified earlier: `add_` became `aten.add.Tensor`. This is called **functionalization**.
- **Breaks big ops into basic ones**, so the next stage has fewer kinds of op to handle. Verified earlier: `silu` became `sigmoid` + `mul`.
- **Decides what to save vs recompute.** Keeping a value for the backward costs memory, while recomputing it costs a little math. It picks a good balance. Verified earlier: for `silu(x*2)` it saved only `x*2` and recomputed the sigmoid in the backward.

It still does the first three (minus the backward graph) when you run inference under `torch.no_grad()`.

**Everyday analogy.** **Planning the return trip before you leave.** As you drive out, you decide which landmarks to note (save) and which turns you can just figure out again (recompute), so the way home is already planned.

```
FORWARD:  mul, add, relu, detach
          returns (relu, primals_1, primals_2, detach)   # output + tensors saved for backward
BACKWARD: detach, threshold_backward, mul_1, mul_2
          returns (mul_2, mul_1)                         # gradients for x and w
```

The gradients matched eager mode. The saved `primals_1`, `primals_2` (x and w) are the compiled version of what `MulBackward0` saves in eager mode.

**Remember.** *AOTAutograd writes the backward pass ahead of time, cleans up in-place ops, and chooses what to save, so the backward can be compiled too.*

## 7. Inductor: turning the graph into fast code

**The problem.** A graph is just a description. By itself it isn’t faster. Someone has to turn it into **efficient machine code**.

**What it does:**

- **Fuses** ops: `mul → add → relu` becomes **one kernel**, removing the 24 MB → 8 MB memory trips from section 2.
- **Plans memory**: fused intermediates never get stored at all, and leftover buffers are reused.
- **Generates code**: **Triton** for GPUs (a Python-like language for GPU kernels) and **C++** for CPUs.
- **Uses vendor libraries** for the hard parts, such as matrix multiply (cuBLAS on NVIDIA), instead of writing its own.
- **Autotunes**: tries a few settings and keeps the fastest.
- **Caches** the results on disk, so a later run can skip recompiling.

**Everyday analogy.** A **factory manager** sees three stations (mix, add, bake), each carrying the product to the warehouse and back. They merge them into **one station** where the product never leaves the belt.

```python
fast = torch.compile(lambda x: torch.relu(x * 2 + 1))   # default backend = inductor
```

In plain words, the generated code is **one loop (one kernel)**: for each element, load `x`, compute `max(0, x*2 + 1)`, store `y`. There are no intermediate tensors.

**Remember.** *Inductor is the part that actually makes things fast: it merges ops into fewer kernels and writes the machine code.*

## 8. How they work together

On the **first call**, Dynamo intercepts the function, reads it, and builds the graph. It hands the graph to AOTAutograd, which produces clean forward and backward graphs. Inductor turns those into fast kernels. The result is stored in Dynamo’s **cache** together with its **guards**. On **later calls**, the guards run (a quick checklist); if they pass, the cached fast code runs straight away. When the result is used in training, `loss.backward()` runs the compiled backward. If the **shape changes**, a guard fails and the function is recompiled once; after a second new shape, that size becomes symbolic so it stops recompiling.

```mermaid
flowchart TD
    A["Your Python function, wrapped<br/>with torch.compile"]
    B{"First call, or guards failed?"}
    C["Dynamo: read the whole function, build the graph, record guards"]
    D["AOTAutograd: forward + backward graphs, no in-place ops"]
    E["Inductor: fuse ops, write Triton or C++ kernels"]
    F["Store the code + guards in the cache"]
    G["Run cached fast code"]
    H["During training, loss.backward() runs the compiled backward"]
    A --> B
    B -->|yes| C
    C --> D
    D --> E
    E --> F
    F --> G
    B -->|"no: guards pass"| G
    G --> H
```

**Everyday analogy.** A restaurant: the head chef reads the recipe (Dynamo), the planner works out prep and cleanup (AOTAutograd), the kitchen manager sets up efficient stations (Inductor), and the recipe card is filed with a note like “for 4 guests, vegetarian” (cache + guards).

**Remember.** *Dynamo captures, AOTAutograd prepares forward and backward, Inductor makes it fast, and guards decide when to reuse.*

## 9. One-page recap and self-check

| Piece | Why it exists | Remember |
|---|---|---|
| Eager mode | Default: simple and flexible | One statement at a time, no look-ahead |
| Compile | Per-op overhead and memory trips add up | 24 MB becomes 8 MB for the same math |
| Dynamo | Someone must see the whole function, without rewriting Python | Reads ahead, records tensor math as a graph |
| Graph break | Some code isn't tensor math | The graph is cut in two, with no fusion across |
| Guards | Compiled code relies on assumptions | Cheap checklist: reuse or recompile |
| AOTAutograd | Training needs a backward pass, compiled too | Plans the way back before leaving |
| Inductor | A graph alone isn't fast | Merges ops, writes the kernels |

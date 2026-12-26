# PyTorch Autograd — beginners guide

How PyTorch builds a graph during the forward pass and walks it backward to compute gradients, step by step with pictures. This page keeps every worked example from the [Medium post](https://medium.com/@analog76/pytorch-autograd-beginners-guide-81933ef1ab98).

When you call `loss.backward()`, PyTorch computes the gradient of every weight for you. That feature is called **Autograd**. It isn't magic: during the forward pass PyTorch quietly records a small graph of "backward nodes", and `backward()` walks that graph in reverse, applying the chain rule at each node.

In this post we build that graph by hand with tiny numbers (2, 3 and 4) so you can see every node, every saved value and every gradient. Each step has a diagram followed by the code that produces it.

**How to read the diagrams:** green boxes are leaf tensors that require gradients, yellow is a leaf that doesn’t, tan is an intermediate result, and blue boxes are Autograd’s backward nodes. Orange dashed arrows are gradients flowing back.

## Step 1 — Basic forward

We create two tensors. `a` has `requires_grad=True`, which tells PyTorch "I want a gradient for this one". `b` doesn't.

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0)
c = a * b
```

It looks very simple and let’s look how to visualize this.

![Step 1 — Basic forward: c = a * b. Leaf a (green, requires_grad=True, data=2.0) and leaf b (yellow, requires_grad=False, data=3.0) feed a Mul op, which produces non-leaf c (tan, data=6.0, grad_fn=MulBackward0, is_leaf=False, requires_grad=True). All grad fields are still None.](pytorch-autograd-beginners-guide-images/step1-basic-forward.png)

A few things to notice:

- `a` and `b` are **leaf** tensors: we created them directly, so `grad_fn` is `None`.
- `c` is not a leaf. It came from an operation, so it remembers how it was made: `grad_fn = MulBackward0`.
- `c.requires_grad` is `True` automatically, because one of its inputs (`a`) requires a gradient.

> **Remember:** leaves are the tensors you create; everything computed from them carries a `grad_fn`.

## Step 2 — Backward graph built, no gradient yet

Nothing has been computed backward yet. But the moment `c = a * b` ran, Autograd already built the backward graph. Let's peek at it with `next_functions`.

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0)
c = a * b
print(c.grad_fn.next_functions)
# ((, 0), (None, 0))
```

here is the visualization part of this code..

![Step 2 — Backward graph built, no gradient yet. MulBackward0 for c has next_functions listing AccumulateGrad for a and None for b, a ctx that saved tensors during the multiply, and a dashed backward link from c.grad_fn to that node and on to AccumulateGrad for a. All grad fields are still None.](pytorch-autograd-beginners-guide-images/step2-backward-graph.png)

- While running the multiply, PyTorch saved what it will need later (`ctx.save_for_backward`). For $c = a \times b$, the slope with respect to `a` is `b`, so `b` is saved.
- `c.grad_fn` is a **MulBackward0** node. Its `next_functions` say where gradients go next: `(AccumulateGrad, 0)` for `a`, and `None` for `b`, because `b` doesn't need a gradient.
- **AccumulateGrad** is the node that finally writes into `a.grad`.
- All `grad` fields are still `None`; this is just the plan, not the computation.

> **Remember:** the backward graph is built during the forward pass, not when you call `backward()`.

## Step 3 — c.backward(): gradient flows

```python
c.backward()
print(a.grad) # tensor(3.)
print(b.grad) # None
```

![Step 3 — c.backward(): gradient flows. A gradient of 1.0 enters MulBackward0, which multiplies by the saved b to get 3.0 and sends it to AccumulateGrad, so a.grad becomes 3.0. An annotation shows dc/da = b = 3.0 and a.grad = 1.0 × 3.0 = 3.0. b.grad stays None.](pytorch-autograd-beginners-guide-images/step3-gradient-flows.png)

Now we call `backward()` on `c`. Autograd starts with a gradient of 1.0 ($\mathrm{d}c/\mathrm{d}c = 1$) and walks the graph we just saw.

- MulBackward0 receives 1.0.
- It multiplies by the saved `b`: $1.0 \times 3 = 3.0$. That's $\mathrm{d}c/\mathrm{d}a$.
- AccumulateGrad adds 3.0 into `a.grad`, so `a.grad = 3.0`.
- `b.grad` stays `None`, because it never asked for a gradient.

> **Remember:** for multiplication, each input’s gradient is the other input’s value.

## Step 4 — Complex graph, no gradient yet

Let’s add some complexity into the graph..

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = a * b # 6.0

d = torch.tensor(4.0, requires_grad=True)

e = c * d # 24.0
```

![Step 4 — Complex graph: e = (a * b) * d, no gradient yet. Two Mul ops and two MulBackward0 nodes are chained. e.grad_fn points to MulBackward0 for c and AccumulateGrad for d; c.grad_fn points to AccumulateGrad for a and for b. Leaves a, b and d are green (requires_grad=True). All grad fields are still None.](pytorch-autograd-beginners-guide-images/step4-complex-graph.png)

Now there are two multiplications, so there are two MulBackward0 nodes chained together:

- `e.grad_fn` (MulBackward0 for `e`) points to **MulBackward0 for `c`** and to **AccumulateGrad for `d`**.
- `c.grad_fn` points to **AccumulateGrad for `a`** and **AccumulateGrad for `b`**.
- Each MulBackward0 saved its own two inputs: `a, b` for the first and `c, d` for the second.

The graph is basically a linked list of callback objects. `backward()` just walks it from `e` back to the leaves.

## Step 5 — e.backward(): chain rule in numbers

```python
e.backward()
print(a.grad, b.grad, d.grad)
# tensor(12.) tensor(8.) tensor(6.)
```

![Step 5 — e.backward(): chain rule in numbers. Starting from 1.0 at e, MulBackward0 for e sends 6.0 (= c) into d.grad and 4.0 (= d) into MulBackward0 for c, which then sends 4×3=12.0 into a.grad and 4×2=8.0 into b.grad.](pytorch-autograd-beginners-guide-images/step5-chain-rule-numbers.png)

Follow the orange numbers from top to bottom:

- Start: $\mathrm{d}e/\mathrm{d}e = 1.0$.
- At $e = c \times d$: `d` gets $1.0 \times c = 6.0$, so `d.grad = 6`. `c` gets $1.0 \times d = 4.0$.
- At $c = a \times b$, the incoming 4.0 is multiplied again: `a` gets $4 \times b = 12$, and `b` gets $4 \times a = 8$.

That’s the chain rule: multiply the gradients along the path.

$\mathrm{d}e/\mathrm{d}a = \mathrm{d}e/\mathrm{d}c \times \mathrm{d}c/\mathrm{d}a = 4 \times 3 = 12$.

$$
\frac{\partial e}{\partial a}
= \underbrace{\frac{\partial e}{\partial c}}_{d=4}
\times
\underbrace{\frac{\partial c}{\partial a}}_{b=3}
= 12
$$

> **Remember:** gradients flow backward and get multiplied at each node; each AccumulateGrad stores the final value in `.grad`.

## Corner cases

This section explains why changing a tensor after the forward pass breaks backward, when it’s fine, and how to fix it.

### Corner case 1: Modifying c in place after the forward pass (`c += 1`)

Here’s the trap: we compute e = c * d, then change c in place before calling backward().

```python
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
d = torch.tensor(4.0, requires_grad=True)
c = a * b # 6.0, not a leaf
e = c * d # MulBackward0 saves c (version 0)
c += 1 # in-place: c = 7.0, version 1
e.backward() # RuntimeError
```

![Corner case 1 — why you can't modify c after the forward pass. In the forward pass, MulBackward0 for e saves references to c and d at version 0. An in-place c += 1 writes into the same storage (6.0 becomes 7.0, version 0 becomes 1). Backward then sees saved version 0 ≠ current version 1 and raises RuntimeError. If it were allowed, d.grad would be 7 (wrong); the correct answer is 6.](pytorch-autograd-beginners-guide-images/corner-case-1-inplace-version.png)

**Why does this fail?**

- **MulBackward0** needs the *original* `c` to compute d's gradient ($\mathrm{d}e/\mathrm{d}d = c = 6$). It saves a **reference** to `c`, not a copy, to save memory.
- Every tensor has a version counter, `_version`. When `c` was saved it was at version **0**.
- `c += 1` writes into **the same memory**: `c` becomes 7.0 and `_version` becomes **1**.
- During `backward()`, PyTorch compares the saved version (0) with the current one (1). They differ, so it stops with: *"one of the variables needed for gradient computation has been modified by an inplace operation."*
- If PyTorch allowed it, `d.grad` would silently come out as **7** instead of the correct **6**. A loud error is better than a wrong gradient.

Java developers will recognize this: it’s the same idea as `ArrayList`'s `modCount`, which throws `ConcurrentModificationException` when the list changes under an iterator.

**How to fix it**

- Use an out-of-place op: `c = c + 1` creates a new tensor, the saved `c` stays 6, and `d.grad = 6`.
- Or modify a copy: `c2 = c.clone(); c2 += 1`.
- Or do the in-place change **before** `c` is used in the forward pass.

## Step 6: Unbind

### Introduction: what does `unbind` do?

1. `a.unbind(dim=0)` removes dimension 0 and returns a **tuple** of tensors, one per index: for a = [1., 2., 3.] you get three 0-d tensors b = 1.0, c = 2.0, d = 3.0.
2. They are **views**, not copies: they share a’s storage (offsets 0, 1, 2) and `b._base is a` (verified).
3. Autograd records **one** UnbindBackward0 node for the whole call. Each output remembers its slot in that node (`output_nr` 0, 1, 2).
4. In backward, UnbindBackward0 is just **stack**: it collects one gradient per slot and stacks them into a single tensor shaped like a.

> **Remember:** unbind splits forward; UnbindBackward0 stacks backward.

```python
import torch
a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
b, c, d = a.unbind()
e = b * c * d # 6.0
e.backward()
print(a.grad) # tensor([6., 3., 2.])
```

### The math

$$
e = b\,c\,d, \qquad (b,c,d)=\mathrm{unbind}(a)
$$

$$
\frac{\partial e}{\partial a_0}=\underbrace{c\,d}_{\text{slot 0}}=2\cdot 3=6,
\qquad
\frac{\partial e}{\partial a_1}=\underbrace{b\,d}_{\text{slot 1}}=1\cdot 3=3,
\qquad
\frac{\partial e}{\partial a_2}=\underbrace{b\,c}_{\text{slot 2 = tmp}}=2
$$

$$
\text{a.grad}=\mathrm{stack}\big(\underbrace{3\cdot c}_{6},\ \underbrace{3\cdot b}_{3},\ \underbrace{1\cdot tmp}_{2}\big)=[6,\ 3,\ 2]
$$

### Step 6.1 — Forward: b, c, d = a.unbind()

![Step 6.1 — Forward: b, c, d = a.unbind(). Leaf a holds storage 1.0, 2.0, 3.0. Unbind (dim=0) produces three non-leaf views b, c, d that share the same UnbindBackward0 node and have output_nr 0, 1, 2. The node's next_functions point to AccumulateGrad for a. Every .grad is still None.](pytorch-autograd-beginners-guide-images/step6-1-unbind-forward.png)

1. `a` is a **leaf** (you created it) with `requires_grad=True`. Its storage holds 1.0, 2.0, 3.0.
2. `a.unbind()` (dim 0) splits it into three tensors b = 1.0, c = 2.0, d = 3.0. No numbers are copied: each is a **view** into a's storage at offset 0, 1, 2, and `b._base is a`.
3. b, c, d are **non-leaves**: `is_leaf=False`, `requires_grad=True`, `grad_fn=UnbindBackward0`.
4. All three share the **same** UnbindBackward0 node. What tells them apart is `output_nr` = 0, 1, 2 (which output slot of the node they are).
5. The node remembers only `dim = 0` (`_saved_dim`), and its `next_functions = ((AccumulateGrad, 0),)` points back to a's AccumulateGrad.
6. Nothing has a gradient yet: every `.grad` is None.

> **Remember:** One op with N outputs = ONE backward node with N input slots. Each output knows its slot through `output_nr`.

```python
import torch
a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
b, c, d = a.unbind() # dim=0 -> three 0-d tensors
print(b.grad_fn is c.grad_fn is d.grad_fn) # True (ONE node)
print(b.output_nr, c.output_nr, d.output_nr) # 0 1 2
print(b.grad_fn.next_functions) # ((, 0),)
print(b._base is a, b.storage_offset()) # True 0 (a view, no copy)
```

### Step 6.2— Forward continued: tmp = b·c, then e = tmp·d

![Step 6.2 — Forward continued: tmp = b·c, then e = tmp·d, no gradient yet. A first Mul of b and c produces tmp=2.0; a second Mul of tmp and d produces e=6.0. Two new MulBackward0 nodes are chained onto the shared UnbindBackward0: one saved (b, c) and one saved (tmp, d). Incoming grads at UnbindBackward0 are still None.](pytorch-autograd-beginners-guide-images/step6-2-tmp-and-e.png)

## Key takeaways

- The forward pass builds the backward graph; `backward()` only walks it.
- Leaf tensors get `.grad` through AccumulateGrad; intermediate tensors don't keep one unless you call `retain_grad()`.
- For multiplication, each input’s gradient is the other input’s value, times the gradient flowing in.
- Don’t modify in place a tensor that backward saved; PyTorch’s version counter will catch it.

*Next in this series: **Autograd hooks**, and how DDP uses them to overlap gradient sync with the backward pass.*

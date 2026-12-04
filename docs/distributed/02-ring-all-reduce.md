# Data Parallelism and Ring All-Reduce: 4×4 Full Worked Calculation

*First the vocabulary (ranks, process groups, collectives), then what all-reduce is and why data parallelism depends on it, then how a ring of GPUs runs it in six steps, then one full training step on four GPUs with every number shown.*

## 1. Foundations: ranks, process groups and collectives

The vocabulary used in the rest of this document, and where each piece lives in PyTorch.

- **Rank.** The id of one worker process, numbered from 0, normally one process per GPU. `torch.distributed.get_rank()` returns it. In this document GPU 0 to GPU 3 are ranks 0 to 3.
- **World size.** The total number of ranks taking part, returned by `get_world_size()`. It is the N in the N − 1 steps per phase and the number DDP divides by (÷ 4 here).
- **Process group.** The set of ranks that run a collective together, plus the backend they use. `init_process_group(...)` creates the default group of all ranks, and `new_group(...)` makes a subset. Every collective takes a group, and the default is all ranks. In C++ it is the `ProcessGroup` class, which hands each call to a backend.
- **Backend.** The library that moves the data: NCCL for GPUs (`ProcessGroupNCCL`), Gloo for CPUs (`ProcessGroupGloo`), and MPI. The ring runs *inside* NCCL or Gloo. PyTorch does not code it by hand, it asks the backend for an all-reduce.
- **Ring topology.** The ranks are arranged in a loop. Each rank sends only to its right neighbour (r + 1) and receives only from its left neighbour (r − 1), so every link is busy in every step.
- **Collective operation.** One call that every rank in the group must make, such as `all_reduce`, `reduce_scatter_tensor` and `all_gather_into_tensor`. Ring all-reduce is built from the last two. The reduce operation is a `ReduceOp` such as SUM, MIN or MAX.
- **Where it lives in the codebase.** The Python API is `torch/distributed/distributed_c10d.py`. The C++ side, called c10d, is in `torch/csrc/distributed/c10d/` (`ProcessGroup.cpp`, `ProcessGroupNCCL.cpp`, `ProcessGroupGloo.cpp`). DDP's gradient bucketing and its all-reduce calls are in `reducer.cpp` in the same folder.
- **How it ties to the rest of this document.** Sections 2 to 13 describe what one `all_reduce(...)` call does on a group of 4 ranks, and one training step built around it.

## 2. All-reduce: the one function data parallelism depends on

### What it does

All-reduce takes one list of numbers from **every** GPU, combines them (usually by adding, here followed by dividing by the number of GPUs), and gives **every** GPU the same combined result. Before the call, the GPUs hold different lists. After it, they all hold the same one.

**Smallest possible example: four GPUs, each with two numbers**

|  | Before | After (sum) | After (average) |
| --- | --- | --- | --- |
| GPU 0 | [1, 2] | [16, 20] on every GPU<br>1+3+5+7 = 16<br>2+4+6+8 = 20 | [4, 5] on every GPU<br>16 ÷ 4 = 4<br>20 ÷ 4 = 5 |
| GPU 1 | [3, 4] | [16, 20] on every GPU<br>1+3+5+7 = 16<br>2+4+6+8 = 20 | [4, 5] on every GPU<br>16 ÷ 4 = 4<br>20 ÷ 4 = 5 |
| GPU 2 | [5, 6] | [16, 20] on every GPU<br>1+3+5+7 = 16<br>2+4+6+8 = 20 | [4, 5] on every GPU<br>16 ÷ 4 = 4<br>20 ÷ 4 = 5 |
| GPU 3 | [7, 8] | [16, 20] on every GPU<br>1+3+5+7 = 16<br>2+4+6+8 = 20 | [4, 5] on every GPU<br>16 ÷ 4 = 4<br>20 ÷ 4 = 5 |

### Why it matters for GPU data parallelism

- **Data parallelism** means every GPU keeps a full copy of the model and trains on a different slice of the batch. Each GPU therefore computes a different gradient.
- If each GPU updated its weights with only its own gradient, the copies would drift apart and you would be training four different models. All-reduce is what turns four different gradients into one shared gradient, so every copy takes the same update.
- It is **the only communication in a training step**. Forward, loss, backward and the optimizer update are all local to each GPU.
- It runs on **every step** and moves a full gradient each time. A model with 1 billion parameters in 16-bit numbers has 2 GB of gradients to combine per step. If all-reduce is slow, the GPUs wait, so its speed sets how well training scales across GPUs.
- The averaged gradient is exactly what a single GPU would compute on the whole batch, so four GPUs with a quarter of the batch each give the same update as one GPU with all of it (checked for the example below).
- **In PyTorch:** DistributedDataParallel (DDP) calls NCCL's all-reduce. It groups gradients into buckets and starts the all-reduce on early buckets while the backward pass is still computing later ones, which hides communication behind compute.

### The simple way, and why it is not used

One GPU could receive everything, add it up and send the result back. That GPU would receive 3 full gradients and send 3 full gradients while the other GPUs idle, and it gets worse with every GPU you add. The ring below spreads the work so that every link is busy equally.

## 3. Ring all-reduce on GPUs: six steps

This is the pattern NCCL uses by default for large gradients. It has two phases of three steps each, which is 2 × (4 − 1) = 6 steps for 4 GPUs.

### Reduce-scatter, defined

> **Reduce-scatter:** every rank (GPU) starts with its own full-length vector, cut into N chunks. The operation **adds the vectors element by element (reduce)** and **leaves each rank holding only one chunk of that sum (scatter)**, a different chunk on each rank. After it finishes, no rank has the whole result, but together the N ranks hold all of it exactly once.

- **Why it is phase one of ring all-reduce:** all-reduce means "every rank ends with the full sum". Reduce-scatter does the adding, so each chunk of the sum gets built in one place. The second phase, all-gather, then only copies finished chunks, so nothing is added twice. Reduce-scatter followed by all-gather is exactly an all-reduce.
- **Each rank sends to one neighbour and receives from the other, in the same step:** in the ring, rank r sends one chunk to rank r + 1 and receives one chunk from rank r − 1 (GPU 3 sends to GPU 0). The incoming chunk is **added** to the rank's own copy of that chunk. Every link carries one chunk per step, so none sits idle.
- **How the partial sums travel:** a chunk starts on the rank where the trip begins, is added to at every hop, and moves on one rank per step. After N − 1 = 3 steps it has visited all 4 ranks and holds the sum of all 4 contributions. In the example below, **row 1** goes GPU 0 → 1 (step 1), GPU 1 → 2 (step 2), GPU 2 → 3 (step 3), picking up one more GPU's row 1 each hop, so it is complete on GPU 3. The other three rows travel the same way, each starting one GPU further around, so the four trips never collide.
- **Where it ends:** after step 3 every GPU holds **exactly one fully reduced row** and three partial rows that are no longer needed.

**After reduce-scatter (3 steps): which GPU holds the finished (full-sum) copy of each row**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | partial | partial | partial | 🟩 full sum |
| row 2 | 🟩 full sum | partial | partial | partial |
| row 3 | partial | 🟩 full sum | partial | partial |
| row 4 | partial | partial | 🟩 full sum | partial |

### The ring

```mermaid
flowchart LR
    N0["GPU 0"]
    N1["GPU 1"]
    N2["GPU 2"]
    N3["GPU 3"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 -->|back to GPU 0| N0
```

Each GPU only ever sends to its right neighbour and receives from its left neighbour. All four links are used at the same time in every step.

### Chunks

Each GPU cuts its gradient into 4 equal chunks, one per GPU. In the example below the cut is by row: **chunk 1 is row 1, chunk 2 is row 2**, and so on, so each chunk holds 4 numbers. (Real DDP cuts a flat buffer of numbers into equal pieces. Rows are used here only so you can follow the values.)

### Phase 1: reduce-scatter (steps 1 to 3)

Each step, every GPU passes one chunk to its right neighbour, and the neighbour **adds** it to its own copy of that chunk. The chunk being passed is different on every GPU, so no chunk is sent twice. After 3 steps, each GPU holds **one chunk that is the full sum over all 4 GPUs**, and the other three chunks are partial sums.

### Phase 2: all-gather (steps 4 to 6)

Now each GPU passes a finished chunk to its right neighbour, and the neighbour **overwrites** its copy (no adding). After 3 steps, every GPU has all 4 finished chunks, which is the full sum.

### The exact schedule for 4 GPUs

**Who sends what to whom (4 GPUs, rows 1 to 4 of the gradient are the chunks)**

| Step | Phase | GPU 0 sends | GPU 1 sends | GPU 2 sends | GPU 3 sends | Receiver |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | reduce-scatter | row 1 → GPU 1 | row 2 → GPU 2 | row 3 → GPU 3 | row 4 → GPU 0 | adds it to its own copy |
| 2 | reduce-scatter | row 4 → GPU 1 | row 1 → GPU 2 | row 2 → GPU 3 | row 3 → GPU 0 | adds it to its own copy |
| 3 | reduce-scatter | row 3 → GPU 1 | row 4 → GPU 2 | row 1 → GPU 3 | row 2 → GPU 0 | adds it to its own copy |
| 4 | all-gather | row 2 → GPU 1 | row 3 → GPU 2 | row 4 → GPU 3 | row 1 → GPU 0 | overwrites its copy |
| 5 | all-gather | row 1 → GPU 1 | row 2 → GPU 2 | row 3 → GPU 3 | row 4 → GPU 0 | overwrites its copy |
| 6 | all-gather | row 4 → GPU 1 | row 1 → GPU 2 | row 2 → GPU 3 | row 3 → GPU 0 | overwrites its copy |

In this walkthrough the divide by 4 happens afterwards, locally on each GPU, with no communication.

### Cost

- **Steps:** 6 for 4 GPUs. More GPUs means more steps, which is the ring's one weakness (latency). For very large GPU counts NCCL can use a tree pattern instead, which has fewer steps and the same result.
- **Data sent per GPU:** 6 steps × 1 chunk. For a gradient of 16 numbers that is 24 numbers. In general it is 2 × (4 − 1) / 4 = 1.5 times the gradient size, and with more GPUs it approaches 2 times, but never more.
- **No bottleneck:** every GPU sends and receives the same amount on its own link.

## 4. Data parallelism recap: what happens around the all-reduce

- **The idea:** every GPU keeps a **full copy of the model** (here, the 4×4 weight matrix) and trains on a **different slice of the batch** (here, one row of the input per GPU).
- **Why it helps:** four GPUs process four times as much data per step. It speeds up training only when the whole model fits on one GPU. If it does not, you need model, tensor or pipeline parallelism instead.
- **Per step:** forward and backward run alone on each GPU, then the all-reduce from section 2 combines the gradients, then every GPU applies the same update.

> **Assumptions (made up for illustration):** target is zero, so the loss for one GPU is L = Σ Y² over its output row. Learning rate η = 0.1. DDP averages the gradients. To keep the walkthrough easy to follow, the sum is built first and the divide by 4 is shown afterwards, locally on each GPU. Real DDP divides each gradient by the world size before the sum all-reduce, and the average is the same either way (see the FAQ).

### The pipeline at a glance

```mermaid
flowchart LR
    N0["Batch X <br/> 4 rows"]
    N1["Split by row <br/> 1 row per GPU"]
    N2["Forward <br/> Y = xW, alone"]
    N3["Loss <br/> L = ΣY²"]
    N4["Backward <br/> G = 2xᵀY, alone"]
    N5["Ring all-reduce <br/> 6 steps, then ÷ 4"]
    N6["Update <br/> W ← W − η·Ḡ"]
    N0 --> N1
    N1 --> N2
    N2 --> N3
    N3 --> N4
    N4 --> N5
    N5 --> N6
```

Only the batch is split. Every GPU holds the complete W. The GPUs work separately through forward and backward, then communicate once, in the all-reduce.

## 5. Worked example: inputs and weights

- **GPU 0 gets row 1:** x₁ = [1, 0, 2, 1]
- **GPU 1 gets row 2:** x₂ = [0, 1, 1, 2]
- **GPU 2 gets row 3:** x₃ = [2, 1, 0, 1]
- **GPU 3 gets row 4:** x₄ = [1, 2, 1, 0]

**Full weight matrix W (identical copy on every GPU)**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| row 1 | 0.1 | 0.2 | 0.3 | 0.4 |
| row 2 | 0.5 | 0.6 | 0.7 | 0.8 |
| row 3 | 0.9 | 1.0 | 1.1 | 1.2 |
| row 4 | 1.3 | 1.4 | 1.5 | 1.6 |

## 6. Forward pass on each GPU

Each GPU computes its output row as y = x · W. That means the output is a weighted sum of W's rows, with x's entries as weights. Here are the four rows of W, labelled W₁ to W₄, then each GPU's combination.

### GPU 0: x₁ = [1, 0, 2, 1]

```text
y = 1·W₁ + 0·W₂ + 2·W₃ + 1·W₄
  = [0.1, 0.2, 0.3, 0.4] + [0, 0, 0, 0] + [1.8, 2.0, 2.2, 2.4] + [1.3, 1.4, 1.5, 1.6]
  = [3.2, 3.6, 4.0, 4.4]
```

### GPU 1: x₂ = [0, 1, 1, 2]

```text
y = 0·W₁ + 1·W₂ + 1·W₃ + 2·W₄
  = [0, 0, 0, 0] + [0.5, 0.6, 0.7, 0.8] + [0.9, 1.0, 1.1, 1.2] + [2.6, 2.8, 3.0, 3.2]
  = [4.0, 4.4, 4.8, 5.2]
```

### GPU 2: x₃ = [2, 1, 0, 1]

```text
y = 2·W₁ + 1·W₂ + 0·W₃ + 1·W₄
  = [0.2, 0.4, 0.6, 0.8] + [0.5, 0.6, 0.7, 0.8] + [0, 0, 0, 0] + [1.3, 1.4, 1.5, 1.6]
  = [2.0, 2.4, 2.8, 3.2]
```

### GPU 3: x₄ = [1, 2, 1, 0]

```text
y = 1·W₁ + 2·W₂ + 1·W₃ + 0·W₄
  = [0.1, 0.2, 0.3, 0.4] + [1.0, 1.2, 1.4, 1.6] + [0.9, 1.0, 1.1, 1.2] + [0, 0, 0, 0]
  = [2.0, 2.4, 2.8, 3.2]
```

## 7. Loss on each GPU

The loss is the sum of squares of that GPU's output row. Each GPU gets its own number.

```text
GPU 0:  3.2² + 3.6² + 4.0² + 4.4² = 10.24 + 12.96 + 16.00 + 19.36 = 58.56
GPU 1:  4.0² + 4.4² + 4.8² + 5.2² = 16.00 + 19.36 + 23.04 + 27.04 = 85.44
GPU 2:  2.0² + 2.4² + 2.8² + 3.2² = 4.00 + 5.76 + 7.84 + 10.24 = 27.84
GPU 3:  2.0² + 2.4² + 2.8² + 3.2² = 4.00 + 5.76 + 7.84 + 10.24 = 27.84

Sum of losses = 199.68      Average loss = 199.68 / 4 = 49.92
```

## 8. Backward pass on each GPU: the gradients that get all-reduced

For one row, the gradient of the loss with respect to W is the outer product of the input and the upstream gradient:

G = xᵀ · (dL/dy) = xᵀ · 2y

Entry (k, j) of G is 2 · xₖ · yⱼ. Each row k of G is x's k-th entry times the vector 2y. Rows where xₖ = 0 are all zeros.

### GPU 0: 2y = [6.4, 7.2, 8.0, 8.8], x = [1, 0, 2, 1]

**G₀ = x₁ᵀ · 2y₁**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| k=1 (x=1) | 6.4 | 7.2 | 8.0 | 8.8 |
| k=2 (x=0) | 0 | 0 | 0 | 0 |
| k=3 (x=2) | 12.8 | 14.4 | 16.0 | 17.6 |
| k=4 (x=1) | 6.4 | 7.2 | 8.0 | 8.8 |

### GPU 1: 2y = [8.0, 8.8, 9.6, 10.4], x = [0, 1, 1, 2]

**G₁ = x₂ᵀ · 2y₂**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| k=1 (x=0) | 0 | 0 | 0 | 0 |
| k=2 (x=1) | 8.0 | 8.8 | 9.6 | 10.4 |
| k=3 (x=1) | 8.0 | 8.8 | 9.6 | 10.4 |
| k=4 (x=2) | 16.0 | 17.6 | 19.2 | 20.8 |

### GPU 2: 2y = [4.0, 4.8, 5.6, 6.4], x = [2, 1, 0, 1]

**G₂ = x₃ᵀ · 2y₃**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| k=1 (x=2) | 8.0 | 9.6 | 11.2 | 12.8 |
| k=2 (x=1) | 4.0 | 4.8 | 5.6 | 6.4 |
| k=3 (x=0) | 0 | 0 | 0 | 0 |
| k=4 (x=1) | 4.0 | 4.8 | 5.6 | 6.4 |

### GPU 3: 2y = [4.0, 4.8, 5.6, 6.4], x = [1, 2, 1, 0]

**G₃ = x₄ᵀ · 2y₄**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| k=1 (x=1) | 4.0 | 4.8 | 5.6 | 6.4 |
| k=2 (x=2) | 8.0 | 9.6 | 11.2 | 12.8 |
| k=3 (x=1) | 4.0 | 4.8 | 5.6 | 6.4 |
| k=4 (x=0) | 0 | 0 | 0 | 0 |

Each GPU now holds a different 4×4 gradient. They differ because the inputs differ. Nothing has been communicated yet.

## 9. The ring all-reduce on the example numbers, step by step

The four gradient matrices from section 8 are now combined with the six steps from section 3. Read each line as: the receiving GPU's current numbers, plus the numbers it just received, equals its new numbers. All four lines in a step happen at the same time.

**Color key for the tables below:** 🟨 marks a chunk the receiver just *added* to (reduce-scatter, steps 1 to 3). 🟩 marks a chunk that is now a full sum, or that was just *received and copied* (steps 3 to 5, all-gather).

**Start: every GPU holds its own gradient, cut into four chunks (chunk k = row k). Columns are GPUs, rows are gradient rows.**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | [6.4, 7.2, 8.0, 8.8] | [0.0, 0.0, 0.0, 0.0] | [8.0, 9.6, 11.2, 12.8] | [4.0, 4.8, 5.6, 6.4] |
| row 2 | [0.0, 0.0, 0.0, 0.0] | [8.0, 8.8, 9.6, 10.4] | [4.0, 4.8, 5.6, 6.4] | [8.0, 9.6, 11.2, 12.8] |
| row 3 | [12.8, 14.4, 16.0, 17.6] | [8.0, 8.8, 9.6, 10.4] | [0.0, 0.0, 0.0, 0.0] | [4.0, 4.8, 5.6, 6.4] |
| row 4 | [6.4, 7.2, 8.0, 8.8] | [16.0, 17.6, 19.2, 20.8] | [4.0, 4.8, 5.6, 6.4] | [0.0, 0.0, 0.0, 0.0] |

### Phase 1: reduce-scatter

#### Step 1 of 6

```text
GPU 0→1  row 1:  [0.0, 0.0, 0.0, 0.0] + [6.4, 7.2, 8.0, 8.8] = [6.4, 7.2, 8.0, 8.8]
GPU 1→2  row 2:  [4.0, 4.8, 5.6, 6.4] + [8.0, 8.8, 9.6, 10.4] = [12.0, 13.6, 15.2, 16.8]
GPU 2→3  row 3:  [4.0, 4.8, 5.6, 6.4] + [0.0, 0.0, 0.0, 0.0] = [4.0, 4.8, 5.6, 6.4]
GPU 3→0  row 4:  [6.4, 7.2, 8.0, 8.8] + [0.0, 0.0, 0.0, 0.0] = [6.4, 7.2, 8.0, 8.8]
```

**After step 1 (🟨 = just updated)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | [6.4, 7.2, 8.0, 8.8] | 🟨 [6.4, 7.2, 8.0, 8.8] | [8.0, 9.6, 11.2, 12.8] | [4.0, 4.8, 5.6, 6.4] |
| row 2 | [0.0, 0.0, 0.0, 0.0] | [8.0, 8.8, 9.6, 10.4] | 🟨 [12.0, 13.6, 15.2, 16.8] | [8.0, 9.6, 11.2, 12.8] |
| row 3 | [12.8, 14.4, 16.0, 17.6] | [8.0, 8.8, 9.6, 10.4] | [0.0, 0.0, 0.0, 0.0] | 🟨 [4.0, 4.8, 5.6, 6.4] |
| row 4 | 🟨 [6.4, 7.2, 8.0, 8.8] | [16.0, 17.6, 19.2, 20.8] | [4.0, 4.8, 5.6, 6.4] | [0.0, 0.0, 0.0, 0.0] |

#### Step 2 of 6

```text
GPU 0→1  row 4:  [16.0, 17.6, 19.2, 20.8] + [6.4, 7.2, 8.0, 8.8] = [22.4, 24.8, 27.2, 29.6]
GPU 1→2  row 1:  [8.0, 9.6, 11.2, 12.8] + [6.4, 7.2, 8.0, 8.8] = [14.4, 16.8, 19.2, 21.6]
GPU 2→3  row 2:  [8.0, 9.6, 11.2, 12.8] + [12.0, 13.6, 15.2, 16.8] = [20.0, 23.2, 26.4, 29.6]
GPU 3→0  row 3:  [12.8, 14.4, 16.0, 17.6] + [4.0, 4.8, 5.6, 6.4] = [16.8, 19.2, 21.6, 24.0]
```

**After step 2 (🟨 = just updated)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | [6.4, 7.2, 8.0, 8.8] | [6.4, 7.2, 8.0, 8.8] | 🟨 [14.4, 16.8, 19.2, 21.6] | [4.0, 4.8, 5.6, 6.4] |
| row 2 | [0.0, 0.0, 0.0, 0.0] | [8.0, 8.8, 9.6, 10.4] | [12.0, 13.6, 15.2, 16.8] | 🟨 [20.0, 23.2, 26.4, 29.6] |
| row 3 | 🟨 [16.8, 19.2, 21.6, 24.0] | [8.0, 8.8, 9.6, 10.4] | [0.0, 0.0, 0.0, 0.0] | [4.0, 4.8, 5.6, 6.4] |
| row 4 | [6.4, 7.2, 8.0, 8.8] | 🟨 [22.4, 24.8, 27.2, 29.6] | [4.0, 4.8, 5.6, 6.4] | [0.0, 0.0, 0.0, 0.0] |

#### Step 3 of 6

```text
GPU 0→1  row 3:  [8.0, 8.8, 9.6, 10.4] + [16.8, 19.2, 21.6, 24.0] = [24.8, 28.0, 31.2, 34.4]
GPU 1→2  row 4:  [4.0, 4.8, 5.6, 6.4] + [22.4, 24.8, 27.2, 29.6] = [26.4, 29.6, 32.8, 36.0]
GPU 2→3  row 1:  [4.0, 4.8, 5.6, 6.4] + [14.4, 16.8, 19.2, 21.6] = [18.4, 21.6, 24.8, 28.0]
GPU 3→0  row 2:  [0.0, 0.0, 0.0, 0.0] + [20.0, 23.2, 26.4, 29.6] = [20.0, 23.2, 26.4, 29.6]
```

**After step 3 (🟨 = just updated; 🟩 = this chunk is now the full sum over all 4 GPUs)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | [6.4, 7.2, 8.0, 8.8] | [6.4, 7.2, 8.0, 8.8] | [14.4, 16.8, 19.2, 21.6] | 🟩 [18.4, 21.6, 24.8, 28.0] |
| row 2 | 🟩 [20.0, 23.2, 26.4, 29.6] | [8.0, 8.8, 9.6, 10.4] | [12.0, 13.6, 15.2, 16.8] | [20.0, 23.2, 26.4, 29.6] |
| row 3 | [16.8, 19.2, 21.6, 24.0] | 🟩 [24.8, 28.0, 31.2, 34.4] | [0.0, 0.0, 0.0, 0.0] | [4.0, 4.8, 5.6, 6.4] |
| row 4 | [6.4, 7.2, 8.0, 8.8] | [22.4, 24.8, 27.2, 29.6] | 🟩 [26.4, 29.6, 32.8, 36.0] | [0.0, 0.0, 0.0, 0.0] |

Each GPU now owns one finished chunk: GPU 0 has row 2, GPU 1 has row 3, GPU 2 has row 4, GPU 3 has row 1. Each equals the matching row of the full sum.

### Phase 2: all-gather

#### Step 4 of 6

```text
GPU 0→1  row 2:  stores [20.0, 23.2, 26.4, 29.6]
GPU 1→2  row 3:  stores [24.8, 28.0, 31.2, 34.4]
GPU 2→3  row 4:  stores [26.4, 29.6, 32.8, 36.0]
GPU 3→0  row 1:  stores [18.4, 21.6, 24.8, 28.0]
```

**After step 4 (🟩 = chunk just received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | 🟩 [18.4, 21.6, 24.8, 28.0] | [6.4, 7.2, 8.0, 8.8] | [14.4, 16.8, 19.2, 21.6] | [18.4, 21.6, 24.8, 28.0] |
| row 2 | [20.0, 23.2, 26.4, 29.6] | 🟩 [20.0, 23.2, 26.4, 29.6] | [12.0, 13.6, 15.2, 16.8] | [20.0, 23.2, 26.4, 29.6] |
| row 3 | [16.8, 19.2, 21.6, 24.0] | [24.8, 28.0, 31.2, 34.4] | 🟩 [24.8, 28.0, 31.2, 34.4] | [4.0, 4.8, 5.6, 6.4] |
| row 4 | [6.4, 7.2, 8.0, 8.8] | [22.4, 24.8, 27.2, 29.6] | [26.4, 29.6, 32.8, 36.0] | 🟩 [26.4, 29.6, 32.8, 36.0] |

#### Step 5 of 6

```text
GPU 0→1  row 1:  stores [18.4, 21.6, 24.8, 28.0]
GPU 1→2  row 2:  stores [20.0, 23.2, 26.4, 29.6]
GPU 2→3  row 3:  stores [24.8, 28.0, 31.2, 34.4]
GPU 3→0  row 4:  stores [26.4, 29.6, 32.8, 36.0]
```

**After step 5 (🟩 = chunk just received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | [18.4, 21.6, 24.8, 28.0] | 🟩 [18.4, 21.6, 24.8, 28.0] | [14.4, 16.8, 19.2, 21.6] | [18.4, 21.6, 24.8, 28.0] |
| row 2 | [20.0, 23.2, 26.4, 29.6] | [20.0, 23.2, 26.4, 29.6] | 🟩 [20.0, 23.2, 26.4, 29.6] | [20.0, 23.2, 26.4, 29.6] |
| row 3 | [16.8, 19.2, 21.6, 24.0] | [24.8, 28.0, 31.2, 34.4] | [24.8, 28.0, 31.2, 34.4] | 🟩 [24.8, 28.0, 31.2, 34.4] |
| row 4 | 🟩 [26.4, 29.6, 32.8, 36.0] | [22.4, 24.8, 27.2, 29.6] | [26.4, 29.6, 32.8, 36.0] | [26.4, 29.6, 32.8, 36.0] |

#### Step 6 of 6

```text
GPU 0→1  row 4:  stores [26.4, 29.6, 32.8, 36.0]
GPU 1→2  row 1:  stores [18.4, 21.6, 24.8, 28.0]
GPU 2→3  row 2:  stores [20.0, 23.2, 26.4, 29.6]
GPU 3→0  row 3:  stores [24.8, 28.0, 31.2, 34.4]
```

**After step 6: every GPU holds the full sum**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| row 1 | 🟩 [18.4, 21.6, 24.8, 28.0] | 🟩 [18.4, 21.6, 24.8, 28.0] | 🟩 [18.4, 21.6, 24.8, 28.0] | 🟩 [18.4, 21.6, 24.8, 28.0] |
| row 2 | 🟩 [20.0, 23.2, 26.4, 29.6] | 🟩 [20.0, 23.2, 26.4, 29.6] | 🟩 [20.0, 23.2, 26.4, 29.6] | 🟩 [20.0, 23.2, 26.4, 29.6] |
| row 3 | 🟩 [24.8, 28.0, 31.2, 34.4] | 🟩 [24.8, 28.0, 31.2, 34.4] | 🟩 [24.8, 28.0, 31.2, 34.4] | 🟩 [24.8, 28.0, 31.2, 34.4] |
| row 4 | 🟩 [26.4, 29.6, 32.8, 36.0] | 🟩 [26.4, 29.6, 32.8, 36.0] | 🟩 [26.4, 29.6, 32.8, 36.0] | 🟩 [26.4, 29.6, 32.8, 36.0] |

### Divide by 4 (local, no communication)

```text
row 1:  [18.4, 21.6, 24.8, 28.0] ÷ 4 = [4.6, 5.4, 6.2, 7.0]
row 2:  [20.0, 23.2, 26.4, 29.6] ÷ 4 = [5.0, 5.8, 6.6, 7.4]
row 3:  [24.8, 28.0, 31.2, 34.4] ÷ 4 = [6.2, 7.0, 7.8, 8.6]
row 4:  [26.4, 29.6, 32.8, 36.0] ÷ 4 = [6.6, 7.4, 8.2, 9.0]
```

## 10. Check the ring result two other ways

The ring should give the same answer as adding the four gradient matrices directly. It does.

```text
Sum S[k][j] = G₀[k][j] + G₁[k][j] + G₂[k][j] + G₃[k][j]

Row k=1:  [6.4, 7.2, 8.0, 8.8] + [0,0,0,0] + [8.0, 9.6, 11.2, 12.8] + [4.0, 4.8, 5.6, 6.4]  = [18.4, 21.6, 24.8, 28.0]
Row k=2:  [0,0,0,0] + [8.0, 8.8, 9.6, 10.4] + [4.0, 4.8, 5.6, 6.4] + [8.0, 9.6, 11.2, 12.8] = [20.0, 23.2, 26.4, 29.6]
Row k=3:  [12.8, 14.4, 16.0, 17.6] + [8.0, 8.8, 9.6, 10.4] + [0,0,0,0] + [4.0, 4.8, 5.6, 6.4] = [24.8, 28.0, 31.2, 34.4]
Row k=4:  [6.4, 7.2, 8.0, 8.8] + [16.0, 17.6, 19.2, 20.8] + [4.0, 4.8, 5.6, 6.4] + [0,0,0,0] = [26.4, 29.6, 32.8, 36.0]
```

```text
Average Ḡ = S ÷ 4

k=1:  [ 4.6,  5.4,  6.2,  7.0]
k=2:  [ 5.0,  5.8,  6.6,  7.4]
k=3:  [ 6.2,  7.0,  7.8,  8.6]
k=4:  [ 6.6,  7.4,  8.2,  9.0]
```

**Averaged gradient Ḡ (identical on all four GPUs)**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| row 1 | 🟨 4.6 | 🟨 5.4 | 🟨 6.2 | 🟨 7.0 |
| row 2 | 🟨 5.0 | 🟨 5.8 | 🟨 6.6 | 🟨 7.4 |
| row 3 | 🟨 6.2 | 🟨 7.0 | 🟨 7.8 | 🟨 8.6 |
| row 4 | 🟨 6.6 | 🟨 7.4 | 🟨 8.2 | 🟨 9.0 |

### Cross-check with a closed form

Because Y = XW, the sum of the four gradients is 2·XᵀX·W, so the average is ½·(XᵀX)·W. Here XᵀX is the 4×4 matrix of dot products between the columns of X, which I computed independently:

**XᵀX**

|  |  |  |  |
| --- | --- | --- | --- |
| 6 | 4 | 3 | 3 |
| 4 | 6 | 3 | 3 |
| 3 | 3 | 6 | 4 |
| 3 | 3 | 4 | 6 |

```text
Row 1 of (XᵀX)W = 6·W₁ + 4·W₂ + 3·W₃ + 3·W₄ = [9.2, 10.8, 12.4, 14.0]  →  half = [4.6, 5.4, 6.2, 7.0]  ✓
Row 2 = 4·W₁ + 6·W₂ + 3·W₃ + 3·W₄ = [10.0, 11.6, 13.2, 14.8]  →  half = [5.0, 5.8, 6.6, 7.4]  ✓
Row 3 = 3·W₁ + 3·W₂ + 6·W₃ + 4·W₄ = [12.4, 14.0, 15.6, 17.2]  →  half = [6.2, 7.0, 7.8, 8.6]  ✓
Row 4 = 3·W₁ + 3·W₂ + 4·W₃ + 6·W₄ = [13.2, 14.8, 16.4, 18.0]  →  half = [6.6, 7.4, 8.2, 9.0]  ✓
```

Both routes agree on every entry.

## 11. Optimizer step: every GPU does the same update

```text
W_new = W − η · Ḡ      with η = 0.1

Row 1:  [0.1 − 0.46, 0.2 − 0.54, 0.3 − 0.62, 0.4 − 0.70] = [−0.36, −0.34, −0.32, −0.30]
Row 2:  [0.5 − 0.50, 0.6 − 0.58, 0.7 − 0.66, 0.8 − 0.74] = [ 0.00,  0.02,  0.04,  0.06]
Row 3:  [0.9 − 0.62, 1.0 − 0.70, 1.1 − 0.78, 1.2 − 0.86] = [ 0.28,  0.30,  0.32,  0.34]
Row 4:  [1.3 − 0.66, 1.4 − 0.74, 1.5 − 0.82, 1.6 − 0.90] = [ 0.64,  0.66,  0.68,  0.70]
```

**Updated weight matrix W_new (same on all four GPUs)**

|  |  |  |  |  |
| --- | --- | --- | --- | --- |
| row 1 | 🟩 −0.36 | 🟩 −0.34 | 🟩 −0.32 | 🟩 −0.30 |
| row 2 | 🟩 0.00 | 🟩 0.02 | 🟩 0.04 | 🟩 0.06 |
| row 3 | 🟩 0.28 | 🟩 0.30 | 🟩 0.32 | 🟩 0.34 |
| row 4 | 🟩 0.64 | 🟩 0.66 | 🟩 0.68 | 🟩 0.70 |

## 12. Why the copies stay identical

- All four GPUs started with the same W.
- All four received the same Ḡ from the all-reduce.
- They apply the same update, so their W copies remain identical.

The next step starts again at section 4 with the same W on every GPU and a new batch.

## 13. Summary of what moved between GPUs

| What | Where | Communication? |
| --- | --- | --- |
| Batch rows x₁…x₄ | Each GPU keeps one row | Once, at the split |
| Weight W (4×4) | Full copy on every GPU | Once, at setup |
| Forward y = xW, loss | Local to each GPU | None |
| Backward G = 2xᵀy | Local to each GPU | None |
| Ring all-reduce (sum, then ÷ 4) | Around the ring: 6 steps, 24 numbers sent per GPU | **Yes, the only exchange** |
| Optimizer update | Local to each GPU, identical | None |

## 14. FAQ

**1. Is scatter-gather in `torch.nn.parallel` the same thing as reduce-scatter and all-gather?**  
No. `DataParallel` uses `scatter` to split each input batch across the GPUs and `gather` to collect the outputs back on one GPU. Reduce-scatter and all-gather are the gradient collectives that DistributedDataParallel (DDP) runs through `torch.distributed`. The names are similar, but they are different operations in different code paths.

**2. What does “reduce” mean, in one sentence?**  
Folding the values from every rank into one result with a single operation, such as adding them.

**3. Which reduce operations exist besides sum and mean?**  
`torch.distributed.ReduceOp` includes SUM, PRODUCT, MIN, MAX and the bitwise BAND, BOR and BXOR (the NCCL backend also offers AVG). The ring works the same way for each, because only the operation the receiver applies changes. DDP uses a sum and divides by the world size to get the average; real DDP does that divide on each gradient before the sum rather than after (see the last question).

**4. How many steps does ring all-reduce take in total?**  
2 × (N − 1): N − 1 reduce-scatter steps plus N − 1 all-gather steps. For 4 GPUs that is 3 + 3 = 6.

**5. Why does reduce-scatter take N − 1 steps and not N?**  
Each row starts on one GPU and needs the contributions of the other N − 1 GPUs, which is N − 1 additions, one per hop. After step 3 every GPU already holds one finished row. A 4th step would send a finished row on and add it into a copy that already contains it, which would count it twice.

**6. What is the rule for which row each GPU sends?**  
Count steps s from 1 to 2(N − 1), GPU ranks r from 0 and rows from 1. At step s, GPU r sends row ((r − s + 1) mod N) + 1 to GPU (r + 1) mod N:

```text
row_sent(r, s) = ((r - s + 1) mod N) + 1      # s = 1..2(N-1), r = 0..N-1, rows numbered from 1
receiver(r)    = (r + 1) mod N
```

In words: rank minus step plus one, wrapped modulo N, then shifted to count rows from 1. The same formula covers all six steps. In steps 1 to 3 the receiver adds the row, and in steps 4 to 6 the receiver overwrites its copy. For 4 GPUs, step 1 sends rows 1, 2, 3, 4 from GPUs 0, 1, 2, 3, and step 2 sends rows 4, 1, 2, 3.

**7. What is ring all-reduce, in one phrase?**  
Reduce-scatter followed by all-gather, run over a ring in which every GPU talks only to its two neighbours.

**8. Where does the final divide by the number of GPUs happen?**  
In this document's example it happens locally on each GPU after the all-gather, with no communication: each GPU divides its copy of the sum by 4. Real DDP reaches the same average slightly differently: it divides each gradient by the world size while copying it into the bucket, before the sum all-reduce (see `reducer.cpp`), so only the sum travels around the ring. The result is the same either way.

---

*All arithmetic in this document was recomputed by hand and cross-checked with the XᵀX identity. The ring walkthrough in section 9 was generated by simulating the exact sends and checking that every GPU ends with the section 10 sum. Values are illustrative, not from a real model.*

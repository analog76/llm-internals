# Tree All-Reduce: Reduce-Up / Broadcast-Down, Worked on 4 and 8 GPUs

*First the vocabulary and a naming warning (three different algorithms are all called "tree"), then a binomial-tree all-reduce in plain English with the parent-rank formula, then every number of a 4-GPU run and the same pattern on 8 GPUs, then the pairwise 0-1 / 2-3 then 0-2 / 1-3 exchange pattern (recursive halving / doubling), then how NCCL's actual Tree algorithm differs, then how this connects to DDP. Every table was printed by `simulate.py` and checked against a closed-form sum.*

## 1. Foundations: ranks, collectives and where this sits

The same vocabulary as the ring all-reduce walkthrough in [ring-all-reduce-data-parallelism.md](../data-parallel-4x4/ring-all-reduce-data-parallelism.md). A short recap, and what is different here.

- **Rank.** The id of one worker process, numbered from 0, normally one process per GPU. In this document GPU 0 to GPU 3 (or GPU 7) are ranks 0 to 3 (or 7).
- **World size N.** The number of ranks in the group. The tree algorithms in this document assume N is a power of two (4 or 8). That is a property of these textbook patterns, not of all-reduce in general.
- **Collective operation.** One call that every rank in the group must make. All-reduce is the collective DDP uses to sync gradients.
- **Backend.** PyTorch does not itself run a tree or a ring. It asks a backend (NCCL on NVIDIA GPUs) for an all-reduce. The algorithm lives inside that library.
- **What is different from the ring.** In a ring, each rank talks only to its two neighbours, and a value walks around the loop one hop per step. In the tree patterns below, ranks talk to a *parent* or a *partner at a growing distance*, and the number of steps grows like log₂ N rather than N.
- **How it ties to the rest of this document.** Sections 4 to 6 walk a binomial-tree all-reduce. Section 7 walks recursive halving / doubling, which is the pairwise-exchange pattern that is easy to confuse with a tree. Section 8 is NCCL's actual Tree algorithm, which is different from both.

## 2. All-reduce: the function being implemented

All-reduce takes one list of numbers from **every** GPU, combines them (here, by adding), and gives **every** GPU the same combined result. DDP then wants the average, so after the sum each GPU divides locally by the world size. Real DDP actually divides before the sum; the average is the same either way (section 9 and the FAQ).

**The 4-GPU toy used everywhere below.** GPU r starts with the four integers `[4r+1, 4r+2, 4r+3, 4r+4]`.

| GPU | e0 | e1 | e2 | e3 |
| --- | --- | --- | --- | --- |
| 0 | 1 | 2 | 3 | 4 |
| 1 | 5 | 6 | 7 | 8 |
| 2 | 9 | 10 | 11 | 12 |
| 3 | 13 | 14 | 15 | 16 |
| sum (target) | 28 | 32 | 36 | 40 |
| average (`÷ 4`) | 7 | 8 | 9 | 10 |

The 8-GPU tree example uses the same rule on eight ranks, so the sum is `[120, 128, 136, 144]`. Values are illustrative, not from a real model.

## 3. Three algorithms people call "tree"

This is the accuracy section. The request that led to this document mixed the names of two textbook algorithms, and NCCL's "Tree" is a third one. They all compute the same all-reduce result. They do **not** move data the same way.

| Name | Phases | Who talks, 4 GPUs | What this document does |
| --- | --- | --- | --- |
| **Binomial-tree reduce + broadcast** | Reduce **up** the tree (the root ends with the *full* vector), then broadcast **down** the same tree | Up: 1→0 and 3→2, then only 2→0. Down: 0→2, then 0→1 and 2→3. Rank 1 does **not** talk to rank 3 on the way up. | Sections 4–6. This is the "reduce up / broadcast down" tree. |
| **Recursive halving + recursive doubling** (butterfly, Rabenseifner's algorithm) | Reduce-scatter by recursive **halving**, then all-gather by recursive **doubling** | Pairs 0↔1 and 2↔3, then pairs 0↔2 and 1↔3, then the same pairs in reverse to copy finished slices. Every rank is busy every round. | Section 7. This is the pairwise exchange pattern. |
| **NCCL Tree** (since NCCL 2.4) | Pipelined reduce-up then broadcast-down on a **double binary tree**, mainly across nodes | Fixed parent/child neighbours (at most two children), two complementary trees each carrying half the data, chunks streamed so data is going up and down at once. Not log₂ N stages of shrinking slices. | Section 8. This is what `NCCL_ALGO=Tree` selects. |

**Two corrections, stated plainly.**

1. The up phase of a binomial tree is a **reduce**, not a reduce-scatter. After it, one rank (the root) holds the entire sum. Reduce-scatter would leave each rank holding only a *slice* of the sum. The phrase "reduce-scatter up" mixes the two. Recursive halving is the actual reduce-scatter.
2. The parent formula that matches the 0-1 / 2-3 first-round order is **rank XOR its lowest set bit**, which is the same as `rank & (rank - 1)` (clear the lowest set bit). "XOR the highest bit" is a different tree, whose first round would be the distance-`N/2` pairs (0-2 and 1-3 when N = 4). Section 4 works this out and pastes the script output.

**Java / Oracle analogy.** A binomial tree is a fork-join combine: worker results roll up a completion tree to one coordinator, and the agreed total is published back down. Recursive halving / doubling is more like a structured pairwise merge in which every worker is equally busy and ends up with a shard, then the shards are swapped until everyone has a copy. NCCL's double binary tree is closer to the fork-join picture, but with two overlapping trees and a pipeline so no one sits idle.

## 4. Binomial-tree all-reduce: reduce up, broadcast down

### Phase 1: reduce going up

Arrange the ranks as a binomial tree rooted at 0. In each up-round, every child whose lowest set bit equals the current distance sends its *current* vector to its parent, and the parent **adds**. After log₂ N rounds the root holds the full sum. Leaves then sit out later up-rounds: they have already handed their contribution to a parent.

### Phase 2: broadcast going down

The root sends the finished total back down the same edges, and each parent **overwrites** the child's vector (no adding, or the sum would be counted twice). After log₂ N down-rounds every rank holds the full sum.

### The parent-rank formula

For a binomial tree rooted at 0, the parent of rank `r > 0` is the rank with `r`'s **lowest set bit** cleared:

```text
parent(r) = r & (r - 1)          # clear the lowest set bit
          = r XOR lowest_set_bit(r)
lowest_set_bit(r) = r & -r
```

Worked for N = 4, from `simulate.py`:

| rank | binary | lowest set bit | rank & (rank-1) | rank XOR lowest set bit | highest set bit | rank XOR highest set bit |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 00 | — | root | root | — | root |
| 1 | 01 | 1 (01) | 0 | 0 | 1 (01) | 0 |
| 2 | 10 | 2 (10) | 0 | 0 | 2 (10) | 0 |
| 3 | 11 | 1 (01) | 2 | 2 | 2 (10) | 1 |

And for N = 8:

| rank | binary | lowest set bit | rank & (rank-1) | rank XOR lowest set bit | highest set bit | rank XOR highest set bit |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 000 | — | root | root | — | root |
| 1 | 001 | 1 (001) | 0 | 0 | 1 (001) | 0 |
| 2 | 010 | 2 (010) | 0 | 0 | 2 (010) | 0 |
| 3 | 011 | 1 (001) | 2 | 2 | 2 (010) | 1 |
| 4 | 100 | 4 (100) | 0 | 0 | 4 (100) | 0 |
| 5 | 101 | 1 (001) | 4 | 4 | 4 (100) | 1 |
| 6 | 110 | 2 (010) | 4 | 4 | 4 (100) | 2 |
| 7 | 111 | 1 (001) | 6 | 6 | 4 (100) | 3 |

The two lowest-bit methods agree for every rank. They disagree with "XOR highest bit" as soon as a rank has more than one bit set (3, 5, 6, 7, …). The script also printed the first-round pairs:

```text
Lowest-bit-first up-round 1 pairs,  N=4:  [(0, 1), (2, 3)]
Highest-bit-first up-round 1 pairs, N=4:  [(0, 2), (1, 3)]
Lowest-bit-first up-round 1 pairs,  N=8:  [(0, 1), (2, 3), (4, 5), (6, 7)]
Highest-bit-first up-round 1 pairs, N=8:  [(0, 4), (1, 5), (2, 6), (3, 7)]
```

The 0-1 and 2-3 first round in the worked example is lowest-bit first. "XOR highest bit" would start with 0-2 and 1-3 instead.

The tree those parents give, N = 4 (root 0 has children 1 and 2; 2 has child 3):

```mermaid
flowchart TB
    R0["GPU 0 (root)"]
    R1["GPU 1"]
    R2["GPU 2"]
    R3["GPU 3"]
    R0 --- R1
    R0 --- R2
    R2 --- R3
```

```text
  rank 0: parent=None, children=[1, 2]
  rank 1: parent=0, children=[]
  rank 2: parent=0, children=[3]
  rank 3: parent=2, children=[]
```

And N = 8 (root 0 has three children: 1, 2 and 4). A binomial tree is **not** a binary tree: the root's degree is log₂ N.

```mermaid
flowchart TB
    R0["GPU 0 (root)"]
    R1["GPU 1"]
    R2["GPU 2"]
    R3["GPU 3"]
    R4["GPU 4"]
    R5["GPU 5"]
    R6["GPU 6"]
    R7["GPU 7"]
    R0 --- R1
    R0 --- R2
    R0 --- R4
    R2 --- R3
    R4 --- R5
    R4 --- R6
    R6 --- R7
```

```text
  rank 0: parent=None, children=[1, 2, 4]
  rank 1: parent=0, children=[]
  rank 2: parent=0, children=[3]
  rank 3: parent=2, children=[]
  rank 4: parent=0, children=[5, 6]
  rank 5: parent=4, children=[]
  rank 6: parent=4, children=[7]
  rank 7: parent=6, children=[]
```

### The exact schedule for 4 GPUs

**Who sends what to whom.** Each send carries the whole 4-element vector. In reduce-up the receiver adds; in broadcast-down the receiver overwrites.

| Step | Phase | Who sends |
| --- | --- | --- |
| 1 | reduce-up | GPU 1→0, GPU 3→2 |
| 2 | reduce-up | GPU 2→0 |
| 3 | broadcast-down | GPU 0→2 |
| 4 | broadcast-down | GPU 0→1, GPU 2→3 |

Step 2 is only 2→0. There is no 1↔3 exchange on the way up. If you expected one, that is the recursive-halving schedule in section 7, not this tree.

### Cost

- **Steps:** 2 log₂ N. For 4 GPUs that is 4; for 8 GPUs, 6. A ring would take 2(N − 1): 6 and 14.
- **Data sent is uneven.** A leaf sends its vector once (up) and later receives the total once (down). The root of a binomial tree has log₂ N children, so it receives and then sends that many full vectors. The root is a bottleneck, which is one reason NCCL uses a *binary* tree (at most two children) and a *second* complementary tree (section 8).
- **Latency vs bandwidth.** Fewer steps help when the message is small or N is large (the latency term). For a large message inside a small node, a ring or Rabenseifner often uses the links more evenly.

## 5. The 4-GPU binomial tree, step by step

The four input vectors from section 2 are now combined with the four steps from section 4. Read each line as: the receiving GPU's current vector, plus (or overwritten by) the vector it just received, equals its new vector. Sends in the same step happen at the same time.

**Color key for the tables below:** 🟨 marks a vector the receiver just *added* to (reduce-up). 🟩 marks a vector that is now the full sum, or that was just *received and copied* (broadcast-down).

**Start: every GPU holds its own 4-element gradient.**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 1 | 5 | 9 | 13 |
| e1 | 2 | 6 | 10 | 14 |
| e2 | 3 | 7 | 11 | 15 |
| e3 | 4 | 8 | 12 | 16 |

### Phase 1: reduce-up

#### Step 1 of 4  (reduce-up 1 of 2)

```text
GPU 1→0  vec:  [1, 2, 3, 4] + [5, 6, 7, 8] = [6, 8, 10, 12]
GPU 3→2  vec:  [9, 10, 11, 12] + [13, 14, 15, 16] = [22, 24, 26, 28]
```

**After step 1 (🟨 = just added)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟨 6 | 5 | 🟨 22 | 13 |
| e1 | 🟨 8 | 6 | 🟨 24 | 14 |
| e2 | 🟨 10 | 7 | 🟨 26 | 15 |
| e3 | 🟨 12 | 8 | 🟨 28 | 16 |

GPU 0 now holds the sum of GPUs 0 and 1. GPU 2 holds the sum of GPUs 2 and 3. GPUs 1 and 3 have already contributed; their stored copies are stale and will be overwritten on the way down.

#### Step 2 of 4  (reduce-up 2 of 2)

```text
GPU 2→0  vec:  [6, 8, 10, 12] + [22, 24, 26, 28] = [28, 32, 36, 40]
```

**After step 2 (🟨 = just added; 🟩 = this GPU now holds the full sum)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟩 28 | 5 | 22 | 13 |
| e1 | 🟩 32 | 6 | 24 | 14 |
| e2 | 🟩 36 | 7 | 26 | 15 |
| e3 | 🟩 40 | 8 | 28 | 16 |

Only the root has the full sum. That is why this phase is a reduce, not a reduce-scatter.

### Phase 2: broadcast-down

#### Step 3 of 4  (broadcast-down 1 of 2)

```text
GPU 0→2  vec:  overwrite [22, 24, 26, 28] with [28, 32, 36, 40]
```

**After step 3 (🟩 = just received the full sum, or already held it)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟩 28 | 5 | 🟩 28 | 13 |
| e1 | 🟩 32 | 6 | 🟩 32 | 14 |
| e2 | 🟩 36 | 7 | 🟩 36 | 15 |
| e3 | 🟩 40 | 8 | 🟩 40 | 16 |

#### Step 4 of 4  (broadcast-down 2 of 2)

```text
GPU 0→1  vec:  overwrite [5, 6, 7, 8] with [28, 32, 36, 40]
GPU 2→3  vec:  overwrite [13, 14, 15, 16] with [28, 32, 36, 40]
```

**After step 4 (🟩 = just received the full sum, or already held it)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟩 28 | 🟩 28 | 🟩 28 | 🟩 28 |
| e1 | 🟩 32 | 🟩 32 | 🟩 32 | 🟩 32 |
| e2 | 🟩 36 | 🟩 36 | 🟩 36 | 🟩 36 |
| e3 | 🟩 40 | 🟩 40 | 🟩 40 | 🟩 40 |

### Divide by 4 (local, no communication)

Each GPU divides its copy of the sum by the world size. Every GPU now holds `[7, 8, 9, 10]`.

## 6. The same tree at 8 GPUs: 3 rounds up, 3 rounds down

The rule is unchanged: GPU r starts with `[4r+1, 4r+2, 4r+3, 4r+4]`. Three up-rounds (log₂ 8), then three down-rounds.

| GPU | e0 | e1 | e2 | e3 |
| --- | --- | --- | --- | --- |
| 0 | 1 | 2 | 3 | 4 |
| 1 | 5 | 6 | 7 | 8 |
| 2 | 9 | 10 | 11 | 12 |
| 3 | 13 | 14 | 15 | 16 |
| 4 | 17 | 18 | 19 | 20 |
| 5 | 21 | 22 | 23 | 24 |
| 6 | 25 | 26 | 27 | 28 |
| 7 | 29 | 30 | 31 | 32 |
| sum (target) | 120 | 128 | 136 | 144 |
| average (`÷ 8`) | 15 | 16 | 17 | 18 |

**Who sends what to whom**

| Step | Phase | Who sends |
| --- | --- | --- |
| 1 | reduce-up | GPU 1→0, GPU 3→2, GPU 5→4, GPU 7→6 |
| 2 | reduce-up | GPU 2→0, GPU 6→4 |
| 3 | reduce-up | GPU 4→0 |
| 4 | broadcast-down | GPU 0→4 |
| 5 | broadcast-down | GPU 0→2, GPU 4→6 |
| 6 | broadcast-down | GPU 0→1, GPU 2→3, GPU 4→5, GPU 6→7 |

**Color key:** the same as section 5.

**Start: every GPU holds its own 4-element gradient.**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 1 | 5 | 9 | 13 | 17 | 21 | 25 | 29 |
| e1 | 2 | 6 | 10 | 14 | 18 | 22 | 26 | 30 |
| e2 | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 |
| e3 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |

### Phase 1: reduce-up

#### Step 1 of 6  (reduce-up 1 of 3)

```text
GPU 1→0  vec:  [1, 2, 3, 4] + [5, 6, 7, 8] = [6, 8, 10, 12]
GPU 3→2  vec:  [9, 10, 11, 12] + [13, 14, 15, 16] = [22, 24, 26, 28]
GPU 5→4  vec:  [17, 18, 19, 20] + [21, 22, 23, 24] = [38, 40, 42, 44]
GPU 7→6  vec:  [25, 26, 27, 28] + [29, 30, 31, 32] = [54, 56, 58, 60]
```

**After step 1 (🟨 = just added)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟨 6 | 5 | 🟨 22 | 13 | 🟨 38 | 21 | 🟨 54 | 29 |
| e1 | 🟨 8 | 6 | 🟨 24 | 14 | 🟨 40 | 22 | 🟨 56 | 30 |
| e2 | 🟨 10 | 7 | 🟨 26 | 15 | 🟨 42 | 23 | 🟨 58 | 31 |
| e3 | 🟨 12 | 8 | 🟨 28 | 16 | 🟨 44 | 24 | 🟨 60 | 32 |

#### Step 2 of 6  (reduce-up 2 of 3)

```text
GPU 2→0  vec:  [6, 8, 10, 12] + [22, 24, 26, 28] = [28, 32, 36, 40]
GPU 6→4  vec:  [38, 40, 42, 44] + [54, 56, 58, 60] = [92, 96, 100, 104]
```

**After step 2 (🟨 = just added)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟨 28 | 5 | 22 | 13 | 🟨 92 | 21 | 54 | 29 |
| e1 | 🟨 32 | 6 | 24 | 14 | 🟨 96 | 22 | 56 | 30 |
| e2 | 🟨 36 | 7 | 26 | 15 | 🟨 100 | 23 | 58 | 31 |
| e3 | 🟨 40 | 8 | 28 | 16 | 🟨 104 | 24 | 60 | 32 |

GPU 0 now holds the sum of GPUs 0–3 (`[28, 32, 36, 40]`, which is also the 4-GPU total from section 5). GPU 4 holds the sum of GPUs 4–7.

#### Step 3 of 6  (reduce-up 3 of 3)

```text
GPU 4→0  vec:  [28, 32, 36, 40] + [92, 96, 100, 104] = [120, 128, 136, 144]
```

**After step 3 (🟨 = just added; 🟩 = this GPU now holds the full sum)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 120 | 5 | 22 | 13 | 92 | 21 | 54 | 29 |
| e1 | 🟩 128 | 6 | 24 | 14 | 96 | 22 | 56 | 30 |
| e2 | 🟩 136 | 7 | 26 | 15 | 100 | 23 | 58 | 31 |
| e3 | 🟩 144 | 8 | 28 | 16 | 104 | 24 | 60 | 32 |

### Phase 2: broadcast-down

#### Step 4 of 6  (broadcast-down 1 of 3)

```text
GPU 0→4  vec:  overwrite [92, 96, 100, 104] with [120, 128, 136, 144]
```

**After step 4 (🟩 = just received the full sum, or already held it)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 120 | 5 | 22 | 13 | 🟩 120 | 21 | 54 | 29 |
| e1 | 🟩 128 | 6 | 24 | 14 | 🟩 128 | 22 | 56 | 30 |
| e2 | 🟩 136 | 7 | 26 | 15 | 🟩 136 | 23 | 58 | 31 |
| e3 | 🟩 144 | 8 | 28 | 16 | 🟩 144 | 24 | 60 | 32 |

#### Step 5 of 6  (broadcast-down 2 of 3)

```text
GPU 0→2  vec:  overwrite [22, 24, 26, 28] with [120, 128, 136, 144]
GPU 4→6  vec:  overwrite [54, 56, 58, 60] with [120, 128, 136, 144]
```

**After step 5 (🟩 = just received the full sum, or already held it)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 120 | 5 | 🟩 120 | 13 | 🟩 120 | 21 | 🟩 120 | 29 |
| e1 | 🟩 128 | 6 | 🟩 128 | 14 | 🟩 128 | 22 | 🟩 128 | 30 |
| e2 | 🟩 136 | 7 | 🟩 136 | 15 | 🟩 136 | 23 | 🟩 136 | 31 |
| e3 | 🟩 144 | 8 | 🟩 144 | 16 | 🟩 144 | 24 | 🟩 144 | 32 |

#### Step 6 of 6  (broadcast-down 3 of 3)

```text
GPU 0→1  vec:  overwrite [5, 6, 7, 8] with [120, 128, 136, 144]
GPU 2→3  vec:  overwrite [13, 14, 15, 16] with [120, 128, 136, 144]
GPU 4→5  vec:  overwrite [21, 22, 23, 24] with [120, 128, 136, 144]
GPU 6→7  vec:  overwrite [29, 30, 31, 32] with [120, 128, 136, 144]
```

**After step 6 (🟩 = just received the full sum, or already held it)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 120 | 🟩 120 | 🟩 120 | 🟩 120 | 🟩 120 | 🟩 120 | 🟩 120 | 🟩 120 |
| e1 | 🟩 128 | 🟩 128 | 🟩 128 | 🟩 128 | 🟩 128 | 🟩 128 | 🟩 128 | 🟩 128 |
| e2 | 🟩 136 | 🟩 136 | 🟩 136 | 🟩 136 | 🟩 136 | 🟩 136 | 🟩 136 | 🟩 136 |
| e3 | 🟩 144 | 🟩 144 | 🟩 144 | 🟩 144 | 🟩 144 | 🟩 144 | 🟩 144 | 🟩 144 |

Local divide by 8 gives `[15, 16, 17, 18]` on every GPU.

## 7. Recursive halving / doubling: the 0-1 / 2-3 then 0-2 / 1-3 pattern

This is **not** the binomial tree. It is Rabenseifner's algorithm: reduce-scatter by recursive halving, then all-gather by recursive doubling. It is also called a butterfly. Every rank is busy every round, and after the first phase each rank holds only *one fully reduced slice*, not the whole sum.

The vector is split in half each up-style round. Rank `r` exchanges with partner `r XOR distance`, keeps one half, **adds** the incoming half, and drops the half it sent. Distance goes 1, 2, 4, … After log₂ N rounds the reduce-scatter is done. The second phase reverses the distances and **copies** finished slices (no adding) until everyone has the full sum.

That is why it is easy to hear "pairs, then a downward phase" and picture a tree. The downward phase here is an all-gather of slices, not a broadcast of a full vector from a root.

**Cost, briefly:** 2 log₂ N steps, same count as the binomial tree, but the message gets smaller then larger, and each GPU sends 2S(1 − 1/N) bytes, which is the same bandwidth-optimal volume as a ring. It wants a power-of-two process count (or extra remainder handling). Each rank talks to log₂ N different partners, not a fixed parent.

### The 4-GPU walkthrough (same numbers as section 5)

After reduce-scatter, the slice a rank owns is the **bit-reversal** of the rank, not "rank r owns element r":

| rank | binary | bit-reversal (chunk start) | owns elements |
| --- | --- | --- | --- |
| 0 | 00 | 0 | e0 |
| 1 | 01 | 2 | e2 |
| 2 | 10 | 1 | e1 |
| 3 | 11 | 3 | e3 |

**Who sends what to whom**

| Step | Phase | Pairs | What moves |
| --- | --- | --- | --- |
| 1 | reduce-scatter (recursive halving) | 0↔1, 2↔3 | GPU 0→1 e2..e3; GPU 1→0 e0..e1; GPU 2→3 e2..e3; GPU 3→2 e0..e1 |
| 2 | reduce-scatter (recursive halving) | 0↔2, 1↔3 | GPU 0→2 e1; GPU 1→3 e3; GPU 2→0 e0; GPU 3→1 e2 |
| 3 | all-gather (recursive doubling) | 0↔2, 1↔3 | GPU 0→2 e0; GPU 1→3 e2; GPU 2→0 e1; GPU 3→1 e3 |
| 4 | all-gather (recursive doubling) | 0↔1, 2↔3 | GPU 0→1 e0..e1; GPU 1→0 e2..e3; GPU 2→3 e0..e1; GPU 3→2 e2..e3 |

**Color key for the tables below:** 🟨 marks an element the receiver just *added* to. 🟩 marks an element that is now the full sum, or that was just *received and copied*. — means this element is no longer in that GPU's live block (stale after a send, or not yet received).

**Start: every GPU holds its own 4-element gradient.**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 1 | 5 | 9 | 13 |
| e1 | 2 | 6 | 10 | 14 |
| e2 | 3 | 7 | 11 | 15 |
| e3 | 4 | 8 | 12 | 16 |

### Phase 1: reduce-scatter (recursive halving)

#### Step 1 of 4  (reduce-scatter / recursive halving 1 of 2)

```text
GPU 0→1  e2..e3:  [7, 8] + [3, 4] = [10, 12]
GPU 1→0  e0..e1:  [1, 2] + [5, 6] = [6, 8]
GPU 2→3  e2..e3:  [15, 16] + [11, 12] = [26, 28]
GPU 3→2  e0..e1:  [9, 10] + [13, 14] = [22, 24]
```

**After step 1 (🟨 = just added; 🟩 = this element is now the full sum; — = half no longer in this GPU's live block)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟨 6 | — | 🟨 22 | — |
| e1 | 🟨 8 | — | 🟨 24 | — |
| e2 | — | 🟨 10 | — | 🟨 26 |
| e3 | — | 🟨 12 | — | 🟨 28 |

#### Step 2 of 4  (reduce-scatter / recursive halving 2 of 2)

```text
GPU 0→2  e1:  [24] + [8] = [32]
GPU 1→3  e3:  [28] + [12] = [40]
GPU 2→0  e0:  [6] + [22] = [28]
GPU 3→1  e2:  [10] + [26] = [36]
```

**After step 2 (🟨 = just added; 🟩 = this element is now the full sum; — = half no longer in this GPU's live block)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟩 28 | — | — | — |
| e1 | — | — | 🟩 32 | — |
| e2 | — | 🟩 36 | — | — |
| e3 | — | — | — | 🟩 40 |

This is a finished reduce-scatter: each of the four sum-elements lives on exactly one GPU. Compare step 2 of the binomial tree, where GPU 0 already held *all four* elements of the sum.

### Phase 2: all-gather (recursive doubling)

#### Step 3 of 4  (all-gather / recursive doubling 1 of 2)

```text
GPU 0→2  e0:  overwrite [—] with [28]
GPU 1→3  e2:  overwrite [—] with [36]
GPU 2→0  e1:  overwrite [—] with [32]
GPU 3→1  e3:  overwrite [—] with [40]
```

**After step 3 (🟩 = full-sum element just copied, or already held; — = not yet received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟩 28 | — | 🟩 28 | — |
| e1 | 🟩 32 | — | 🟩 32 | — |
| e2 | — | 🟩 36 | — | 🟩 36 |
| e3 | — | 🟩 40 | — | 🟩 40 |

#### Step 4 of 4  (all-gather / recursive doubling 2 of 2)

```text
GPU 0→1  e0..e1:  overwrite [—, —] with [28, 32]
GPU 1→0  e2..e3:  overwrite [—, —] with [36, 40]
GPU 2→3  e0..e1:  overwrite [—, —] with [28, 32]
GPU 3→2  e2..e3:  overwrite [—, —] with [36, 40]
```

**After step 4 (🟩 = full-sum element just copied, or already held; — = not yet received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | --- | --- | --- | --- |
| e0 | 🟩 28 | 🟩 28 | 🟩 28 | 🟩 28 |
| e1 | 🟩 32 | 🟩 32 | 🟩 32 | 🟩 32 |
| e2 | 🟩 36 | 🟩 36 | 🟩 36 | 🟩 36 |
| e3 | 🟩 40 | 🟩 40 | 🟩 40 | 🟩 40 |

Same final sum as the binomial tree, `[28, 32, 36, 40]`. Same local average, `[7, 8, 9, 10]`. Different movement.

### The same pattern at 8 GPUs: 3 + 3 rounds

Recursive halving needs the vector length to be divisible by N, so this example gives each GPU eight elements: GPU r starts with `[8r+1, …, 8r+8]`. The closed-form sum is `e_k = 232 + 8k` = `[232, 240, 248, 256, 264, 272, 280, 288]`.

Ownership after the three reduce-scatter rounds is again the bit-reversal of the rank:

| rank | binary | bit-reversal (chunk start) | owns elements |
| --- | --- | --- | --- |
| 0 | 000 | 0 | e0 |
| 1 | 001 | 4 | e4 |
| 2 | 010 | 2 | e2 |
| 3 | 011 | 6 | e6 |
| 4 | 100 | 1 | e1 |
| 5 | 101 | 5 | e5 |
| 6 | 110 | 3 | e3 |
| 7 | 111 | 7 | e7 |

**Who sends what to whom.** The pairs grow in distance: 0↔1, 2↔3, 4↔5, 6↔7, then 0↔2, 1↔3, 4↔6, 5↔7, then 0↔4, 1↔5, 2↔6, 3↔7, then those three pair-sets in reverse.

| Step | Phase | Pairs |
| --- | --- | --- |
| 1 | reduce-scatter (recursive halving) | 0↔1, 2↔3, 4↔5, 6↔7 |
| 2 | reduce-scatter (recursive halving) | 0↔2, 1↔3, 4↔6, 5↔7 |
| 3 | reduce-scatter (recursive halving) | 0↔4, 1↔5, 2↔6, 3↔7 |
| 4 | all-gather (recursive doubling) | 0↔4, 1↔5, 2↔6, 3↔7 |
| 5 | all-gather (recursive doubling) | 0↔2, 1↔3, 4↔6, 5↔7 |
| 6 | all-gather (recursive doubling) | 0↔1, 2↔3, 4↔5, 6↔7 |

The colour key is the same as the 4-GPU case. The start table and the six after-step tables below are the exact `simulate.py` output.

**Start: every GPU holds its own 8-element gradient.**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 1 | 9 | 17 | 25 | 33 | 41 | 49 | 57 |
| e1 | 2 | 10 | 18 | 26 | 34 | 42 | 50 | 58 |
| e2 | 3 | 11 | 19 | 27 | 35 | 43 | 51 | 59 |
| e3 | 4 | 12 | 20 | 28 | 36 | 44 | 52 | 60 |
| e4 | 5 | 13 | 21 | 29 | 37 | 45 | 53 | 61 |
| e5 | 6 | 14 | 22 | 30 | 38 | 46 | 54 | 62 |
| e6 | 7 | 15 | 23 | 31 | 39 | 47 | 55 | 63 |
| e7 | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 |

#### Step 1 of 6  (reduce-scatter / recursive halving 1 of 3)

```text
GPU 0→1  e4..e7:  [13, 14, 15, 16] + [5, 6, 7, 8] = [18, 20, 22, 24]
GPU 1→0  e0..e3:  [1, 2, 3, 4] + [9, 10, 11, 12] = [10, 12, 14, 16]
GPU 2→3  e4..e7:  [29, 30, 31, 32] + [21, 22, 23, 24] = [50, 52, 54, 56]
GPU 3→2  e0..e3:  [17, 18, 19, 20] + [25, 26, 27, 28] = [42, 44, 46, 48]
GPU 4→5  e4..e7:  [45, 46, 47, 48] + [37, 38, 39, 40] = [82, 84, 86, 88]
GPU 5→4  e0..e3:  [33, 34, 35, 36] + [41, 42, 43, 44] = [74, 76, 78, 80]
GPU 6→7  e4..e7:  [61, 62, 63, 64] + [53, 54, 55, 56] = [114, 116, 118, 120]
GPU 7→6  e0..e3:  [49, 50, 51, 52] + [57, 58, 59, 60] = [106, 108, 110, 112]
```

**After step 1 (🟨 = just added; 🟩 = this element is now the full sum; — = half no longer in this GPU's live block)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟨 10 | — | 🟨 42 | — | 🟨 74 | — | 🟨 106 | — |
| e1 | 🟨 12 | — | 🟨 44 | — | 🟨 76 | — | 🟨 108 | — |
| e2 | 🟨 14 | — | 🟨 46 | — | 🟨 78 | — | 🟨 110 | — |
| e3 | 🟨 16 | — | 🟨 48 | — | 🟨 80 | — | 🟨 112 | — |
| e4 | — | 🟨 18 | — | 🟨 50 | — | 🟨 82 | — | 🟨 114 |
| e5 | — | 🟨 20 | — | 🟨 52 | — | 🟨 84 | — | 🟨 116 |
| e6 | — | 🟨 22 | — | 🟨 54 | — | 🟨 86 | — | 🟨 118 |
| e7 | — | 🟨 24 | — | 🟨 56 | — | 🟨 88 | — | 🟨 120 |

#### Step 2 of 6  (reduce-scatter / recursive halving 2 of 3)

```text
GPU 0→2  e2..e3:  [46, 48] + [14, 16] = [60, 64]
GPU 1→3  e6..e7:  [54, 56] + [22, 24] = [76, 80]
GPU 2→0  e0..e1:  [10, 12] + [42, 44] = [52, 56]
GPU 3→1  e4..e5:  [18, 20] + [50, 52] = [68, 72]
GPU 4→6  e2..e3:  [110, 112] + [78, 80] = [188, 192]
GPU 5→7  e6..e7:  [118, 120] + [86, 88] = [204, 208]
GPU 6→4  e0..e1:  [74, 76] + [106, 108] = [180, 184]
GPU 7→5  e4..e5:  [82, 84] + [114, 116] = [196, 200]
```

**After step 2 (🟨 = just added; 🟩 = this element is now the full sum; — = half no longer in this GPU's live block)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟨 52 | — | — | — | 🟨 180 | — | — | — |
| e1 | 🟨 56 | — | — | — | 🟨 184 | — | — | — |
| e2 | — | — | 🟨 60 | — | — | — | 🟨 188 | — |
| e3 | — | — | 🟨 64 | — | — | — | 🟨 192 | — |
| e4 | — | 🟨 68 | — | — | — | 🟨 196 | — | — |
| e5 | — | 🟨 72 | — | — | — | 🟨 200 | — | — |
| e6 | — | — | — | 🟨 76 | — | — | — | 🟨 204 |
| e7 | — | — | — | 🟨 80 | — | — | — | 🟨 208 |

#### Step 3 of 6  (reduce-scatter / recursive halving 3 of 3)

```text
GPU 0→4  e1:  [184] + [56] = [240]
GPU 1→5  e5:  [200] + [72] = [272]
GPU 2→6  e3:  [192] + [64] = [256]
GPU 3→7  e7:  [208] + [80] = [288]
GPU 4→0  e0:  [52] + [180] = [232]
GPU 5→1  e4:  [68] + [196] = [264]
GPU 6→2  e2:  [60] + [188] = [248]
GPU 7→3  e6:  [76] + [204] = [280]
```

**After step 3 (🟨 = just added; 🟩 = this element is now the full sum; — = half no longer in this GPU's live block)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 232 | — | — | — | — | — | — | — |
| e1 | — | — | — | — | 🟩 240 | — | — | — |
| e2 | — | — | 🟩 248 | — | — | — | — | — |
| e3 | — | — | — | — | — | — | 🟩 256 | — |
| e4 | — | 🟩 264 | — | — | — | — | — | — |
| e5 | — | — | — | — | — | 🟩 272 | — | — |
| e6 | — | — | — | 🟩 280 | — | — | — | — |
| e7 | — | — | — | — | — | — | — | 🟩 288 |

#### Step 4 of 6  (all-gather / recursive doubling 1 of 3)

```text
GPU 0→4  e0:  overwrite [—] with [232]
GPU 1→5  e4:  overwrite [—] with [264]
GPU 2→6  e2:  overwrite [—] with [248]
GPU 3→7  e6:  overwrite [—] with [280]
GPU 4→0  e1:  overwrite [—] with [240]
GPU 5→1  e5:  overwrite [—] with [272]
GPU 6→2  e3:  overwrite [—] with [256]
GPU 7→3  e7:  overwrite [—] with [288]
```

**After step 4 (🟩 = full-sum element just copied, or already held; — = not yet received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 232 | — | — | — | 🟩 232 | — | — | — |
| e1 | 🟩 240 | — | — | — | 🟩 240 | — | — | — |
| e2 | — | — | 🟩 248 | — | — | — | 🟩 248 | — |
| e3 | — | — | 🟩 256 | — | — | — | 🟩 256 | — |
| e4 | — | 🟩 264 | — | — | — | 🟩 264 | — | — |
| e5 | — | 🟩 272 | — | — | — | 🟩 272 | — | — |
| e6 | — | — | — | 🟩 280 | — | — | — | 🟩 280 |
| e7 | — | — | — | 🟩 288 | — | — | — | 🟩 288 |

#### Step 5 of 6  (all-gather / recursive doubling 2 of 3)

```text
GPU 0→2  e0..e1:  overwrite [—, —] with [232, 240]
GPU 1→3  e4..e5:  overwrite [—, —] with [264, 272]
GPU 2→0  e2..e3:  overwrite [—, —] with [248, 256]
GPU 3→1  e6..e7:  overwrite [—, —] with [280, 288]
GPU 4→6  e0..e1:  overwrite [—, —] with [232, 240]
GPU 5→7  e4..e5:  overwrite [—, —] with [264, 272]
GPU 6→4  e2..e3:  overwrite [—, —] with [248, 256]
GPU 7→5  e6..e7:  overwrite [—, —] with [280, 288]
```

**After step 5 (🟩 = full-sum element just copied, or already held; — = not yet received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 232 | — | 🟩 232 | — | 🟩 232 | — | 🟩 232 | — |
| e1 | 🟩 240 | — | 🟩 240 | — | 🟩 240 | — | 🟩 240 | — |
| e2 | 🟩 248 | — | 🟩 248 | — | 🟩 248 | — | 🟩 248 | — |
| e3 | 🟩 256 | — | 🟩 256 | — | 🟩 256 | — | 🟩 256 | — |
| e4 | — | 🟩 264 | — | 🟩 264 | — | 🟩 264 | — | 🟩 264 |
| e5 | — | 🟩 272 | — | 🟩 272 | — | 🟩 272 | — | 🟩 272 |
| e6 | — | 🟩 280 | — | 🟩 280 | — | 🟩 280 | — | 🟩 280 |
| e7 | — | 🟩 288 | — | 🟩 288 | — | 🟩 288 | — | 🟩 288 |

#### Step 6 of 6  (all-gather / recursive doubling 3 of 3)

```text
GPU 0→1  e0..e3:  overwrite [—, —, —, —] with [232, 240, 248, 256]
GPU 1→0  e4..e7:  overwrite [—, —, —, —] with [264, 272, 280, 288]
GPU 2→3  e0..e3:  overwrite [—, —, —, —] with [232, 240, 248, 256]
GPU 3→2  e4..e7:  overwrite [—, —, —, —] with [264, 272, 280, 288]
GPU 4→5  e0..e3:  overwrite [—, —, —, —] with [232, 240, 248, 256]
GPU 5→4  e4..e7:  overwrite [—, —, —, —] with [264, 272, 280, 288]
GPU 6→7  e0..e3:  overwrite [—, —, —, —] with [232, 240, 248, 256]
GPU 7→6  e4..e7:  overwrite [—, —, —, —] with [264, 272, 280, 288]
```

**After step 6 (🟩 = full-sum element just copied, or already held; — = not yet received)**

|  | GPU 0 | GPU 1 | GPU 2 | GPU 3 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e0 | 🟩 232 | 🟩 232 | 🟩 232 | 🟩 232 | 🟩 232 | 🟩 232 | 🟩 232 | 🟩 232 |
| e1 | 🟩 240 | 🟩 240 | 🟩 240 | 🟩 240 | 🟩 240 | 🟩 240 | 🟩 240 | 🟩 240 |
| e2 | 🟩 248 | 🟩 248 | 🟩 248 | 🟩 248 | 🟩 248 | 🟩 248 | 🟩 248 | 🟩 248 |
| e3 | 🟩 256 | 🟩 256 | 🟩 256 | 🟩 256 | 🟩 256 | 🟩 256 | 🟩 256 | 🟩 256 |
| e4 | 🟩 264 | 🟩 264 | 🟩 264 | 🟩 264 | 🟩 264 | 🟩 264 | 🟩 264 | 🟩 264 |
| e5 | 🟩 272 | 🟩 272 | 🟩 272 | 🟩 272 | 🟩 272 | 🟩 272 | 🟩 272 | 🟩 272 |
| e6 | 🟩 280 | 🟩 280 | 🟩 280 | 🟩 280 | 🟩 280 | 🟩 280 | 🟩 280 | 🟩 280 |
| e7 | 🟩 288 | 🟩 288 | 🟩 288 | 🟩 288 | 🟩 288 | 🟩 288 | 🟩 288 | 🟩 288 |

Local divide by 8 gives `[29, 30, 31, 32, 33, 34, 35, 36]` on every GPU.

## 8. How NCCL's Tree actually differs

NCCL's algorithm named `Tree` is not the binomial tree in sections 4–6, and it is not recursive halving / doubling in section 7. It was added in **NCCL 2.4** (NVIDIA blog, February 2019, Sylvain Jeaugey): [Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/).

What that post, and a later maintainer comment, actually say:

- Rings reach full bandwidth, but their latency grows **linearly** with the GPU count, which hurts above hundreds of GPUs.
- NCCL 2.4 adds **double binary trees**. A reduce-up then a broadcast-down on a binary tree already has logarithmic latency. Two complementary binary trees, each carrying **half** the data, keep per-GPU traffic close to a ring (about 2S): each rank is an interior node in at most one tree and a leaf in the other. No rank is an interior node in both.
- Trees are built with a power-of-two pattern chosen for locality. The second tree is obtained by flipping / shifting so nodes and leaves swap roles.
- NCCL **pipelines** chunks through the tree: "We send the whole data through the trees (up then down), in a pipelined manner so that there is always data in and data out. It's not done through log₂(n) consecutive stages of different sizes." (Sylvain Jeaugey, [NCCL issue #457](https://github.com/NVIDIA/nccl/issues/457), July 2023.) That is the clearest published distinction from recursive halving.
- The same issue lists reasons NCCL preferred this over recursive doubling: a fixed number of peers (up to two down and one up), no need for a power-of-two rank count, and fewer fabric flows than algorithms in which N/2 ranks talk to N/2 ranks at each step.
- On very large GPU counts the blog reports much lower latency than rings (up to 180× at 24,576 GPUs in their Summit measurement) and says NCCL **automatically switches back to rings** when a ring would give greater bandwidth.

A 2025 research paper on NCCL internals ([Demystifying NCCL](https://arxiv.org/html/2507.04786v3)) adds that the branching tree is built **across nodes**, and that **inside a node** NCCL links local GPUs in a chain. That is a paper, not an NVIDIA doc. I did not read the NCCL source to confirm it.

The earlier overview [ring-tree-allreduce.md](../ring-tree-allreduce/ring-tree-allreduce.md) already has a Tree section (N = 8 diagram, double-binary-tree note) and a full `NCCL_ALGO` section. This document does not repeat that reference card. The short version, checked against the NCCL 2.32.3 environment-variable page, is:

- Unset `NCCL_ALGO` and NCCL picks among available algorithms from topology, architecture and (in current versions) an internal cost model over algorithm × protocol.
- Algorithms in the current docs table include Ring, Tree, CollnetChain, CollnetDirect, NVLS, NVLSTree and PAT (PAT, since 2.23, is aimed at ReduceScatter / AllGather, not at replacing Tree all-reduce). NVLS and NVLSTree are NVLink SHARP offload.
- Override with `NCCL_ALGO` (for experiments, not as a permanent production setting). See what was chosen with `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=INIT,TUNING`. I verified the variable names in the docs; I did not run NCCL here, so I have not seen the exact log lines.
- `NCCL_TREE_THRESHOLD` existed in 2.4 and was **removed in 2.5**. Do not rely on it.

Details, syntax since 2.24, the `^` exclusion form, and what PyTorch itself will set (`NCCL_ALGO=^NVLS` only when deterministic algorithms are on and the variable is not already set) are in [ring-tree-allreduce.md section 7](../ring-tree-allreduce/ring-tree-allreduce.md). Official env-var page: <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>.

## 9. How this connects to DDP gradient sync

DistributedDataParallel never asks for "a tree" or "a ring" by name. It launches an all-reduce on each **gradient bucket**; NCCL chooses the algorithm underneath.

The path, checked in the local PyTorch checkout (`torch/nn/parallel/distributed.py`, `torch/csrc/distributed/c10d/reducer.cpp`, `reducer.hpp`):

1. During backward, autograd finishes the gradient for one parameter.
2. A hook on the gradient accumulator (`reducer.cpp`) copies that gradient into a slot in a **bucket**, a flat buffer of several parameters packed back to back.
3. The default bucket cap is **25 MiB** (`_DEFAULT_BUCKET_CAP_MB = 25`). When defaults are used, the **first** bucket is smaller, **1 MiB** (`kDefaultFirstBucketBytes = 1024 * 1024` in `reducer.hpp`), so communication can start before a full 25 MiB has been produced.
4. When a bucket's pending count hits zero, the reducer launches an **asynchronous** `process_group_->allreduce(...)` on that bucket and backward continues on earlier layers. Communication overlaps the rest of backward.
5. `ProcessGroupNCCL` turns that into `ncclAllReduce`. Ring, Tree, NVLS and the rest run inside NCCL.
6. After the last bucket, DDP waits for the outstanding work and writes the results back into `.grad`.

**Averaging.** DDP wants the mean gradient, not the sum. In this document's examples the divide by N is shown *after* the sum, locally, with no communication, so the additions stay in small integers. Real DDP divides each gradient by the world size **while copying it into the bucket**, before the sum all-reduce (`reducer.cpp`). Only the already-scaled values travel. The numerical average is the same either way.

A worked ring on 4×4 matrices, including this divide, is in [ring-all-reduce-data-parallelism.md](../data-parallel-4x4/ring-all-reduce-data-parallelism.md). The bucket-handoff diagram and a longer DDP narrative are in [ring-tree-allreduce.md section 0 and section 2](../ring-tree-allreduce/ring-tree-allreduce.md).

## 10. Check the results two other ways

**Direct sum, no tree.** For the 4-GPU inputs, e0 is 1+5+9+13 = 28, e1 is 2+6+10+14 = 32, e2 is 3+7+11+15 = 36, e3 is 4+8+12+16 = 40. That is exactly what every GPU held after both the binomial tree and recursive halving / doubling.

**Closed form.** GPU r holds `[4r+1, 4r+2, 4r+3, 4r+4]`, so element k (counting from 0) is `sum_r (4r + (k+1)) = 4·(0+1+2+3) + 4(k+1) = 24 + 4(k+1) = [28, 32, 36, 40]`.

For the 8-GPU tree, `sum_r (4r + (k+1)) = 4·(0+…+7) + 8(k+1) = 112 + 8(k+1) = [120, 128, 136, 144]`.

For the 8-GPU recursive-halving example, GPU r holds `[8r+1, …, 8r+8]`, so `e_k = 8·(0+…+7) + 8(k+1) = 224 + 8k + 8 = 232 + 8k = [232, 240, 248, 256, 264, 272, 280, 288]`.

`simulate.py` asserts that every rank's final vector equals these sums and prints `ALL ASSERTIONS PASSED.`

## 11. Summary of what moved between GPUs

| What | Binomial tree (sections 4–6) | Recursive halving / doubling (section 7) |
| --- | --- | --- |
| Input | Each GPU's own gradient vector | Same |
| Phase 1 | Full vectors added up the tree; root ends with the **entire** sum | Halves of the vector exchanged and added; each GPU ends with **one** fully reduced slice |
| Phase 2 | Root broadcasts the full sum down the tree (overwrite) | Finished slices are copied with partners at decreasing distance until everyone has all slices |
| 4-GPU first round | 1→0 and 3→2 only | 0↔1 and 2↔3, both directions, on complementary halves |
| 4-GPU second up-style round | 2→0 only (no 1↔3) | 0↔2 and 1↔3 |
| Steps | 2 log₂ N | 2 log₂ N |
| Final result (4 GPU) | `[28, 32, 36, 40]` on every GPU, then ÷ 4 | The same |
| Divide by world size | Local, or (in real DDP) before the all-reduce | The same |
| NCCL's Tree | Neither of these exactly: pipelined double binary tree, section 8 | |

## 12. FAQ

**1. Is the up phase a reduce-scatter?**  
No, not in the binomial tree. Reduce-scatter *scatters* the finished sum so each rank keeps only a slice. The tree's up phase is a reduce: the root keeps the whole vector. Recursive halving (section 7) is a reduce-scatter.

**2. Why didn't GPU 1 talk to GPU 3 on the way up in section 5?**  
Because in the binomial tree, 1 is a leaf whose only parent is 0, and 3's only parent is 2. The 0↔2 and 1↔3 exchanges belong to recursive halving / doubling.

**3. Is "parent = rank XOR highest bit" wrong?**  
It is a valid parent function for a *different* tree. It is not the parent function of the tree whose first up-round is the 0-1 and 2-3 pairs. For that tree, parent = rank XOR **lowest** set bit = `rank & (rank - 1)`. The two agree on ranks that have only one bit set (1, 2, 4, 8, …) and disagree otherwise. Section 4 pastes the script output.

**4. Do I need a power of two GPUs?**  
The textbook binomial tree and recursive halving / doubling in this document do. NCCL's Tree is designed to work on any rank count (maintainer comment in issue #457).

**5. Which of these does PyTorch DDP run?**  
None of them by name. DDP calls `allreduce` on each bucket; on NVIDIA GPUs that is `ncclAllReduce`. NCCL may pick Tree, Ring, NVLS, or another algorithm. You can override with `NCCL_ALGO` and inspect with `NCCL_DEBUG=INFO`. See section 8 and the earlier `NCCL_ALGO` write-up.

**6. Where does the divide by the number of GPUs happen?**  
In this document, locally after the sum, so the walkthrough stays in integers. Real DDP divides each gradient by the world size while packing the bucket, before the sum all-reduce. Same average.

**7. What is ring all-reduce, in one phrase, for comparison?**  
Reduce-scatter followed by all-gather, run over a ring in which every GPU talks only to its two neighbours, in 2(N − 1) steps. Full walkthrough: [ring-all-reduce-data-parallelism.md](../data-parallel-4x4/ring-all-reduce-data-parallelism.md).

**8. What is tree all-reduce, in one phrase?**  
Reduce up a tree until one rank holds the sum, then broadcast that sum back down. NCCL implements a pipelined *double binary* tree, not the single binomial tree used for the arithmetic in sections 5 and 6.

## 13. Related

- [ring-all-reduce-data-parallelism.md](../data-parallel-4x4/ring-all-reduce-data-parallelism.md) — 4-GPU ring all-reduce with a full training-step worked example. This document mirrors that format.
- [ring-tree-allreduce.md](../ring-tree-allreduce/ring-tree-allreduce.md) — ring vs tree overview, N = 8 tree diagram, double-binary-tree note, cost-model numbers, and the `NCCL_ALGO` reference. Its `simulate.py` is a separate script; do not confuse it with the one in this folder.

Those two files were left unchanged.

**Sources for section 8**

- NVIDIA Technical Blog, "Massively Scale Your Deep Learning Training with NCCL 2.4": <https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>
- NCCL environment variables (2.32.3): <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- NCCL issue #457, "How does NCCL decide which algorithm to use?": <https://github.com/NVIDIA/nccl/issues/457>
- Research paper (intra-node chain claim; not an NVIDIA doc): <https://arxiv.org/html/2507.04786v3>

## 14. Files

- `simulate.py` — parent-formula check, binomial-tree runs (N = 4 and N = 8), recursive-halving / doubling runs (N = 4 and N = 8), and the closed-form cross-check. Every after-step table in this document was printed by this script.
- `simulate.out.txt` — the full run log from the same script, kept so you can diff it after a rerun.

```text
python3 simulate.py
```

It prints `ALL ASSERTIONS PASSED.` when every rank's final vector matches the closed-form sum.

---

*All arithmetic in this document was generated by `simulate.py` and cross-checked with the closed forms in section 10. Values are illustrative, not from a real model.*

# How a Transformer Runs During Inference — and Exactly What the KV Cache Saves


## Contents

- [0. The short version](#0-the-short-version)
- [1. The running example and the toy model](#1-the-running-example-and-the-toy-model)
- [2. The whole pass on one page (diagram a)](#2-the-whole-pass-on-one-page-diagram-a)
- [3. Prefill of "The cat sat" (building blocks, then "on")](#3-prefill-of-the-cat-sat-building-blocks-then-on)
- [3.7 Summary: how the "sat" row evolves into the prediction "on"](#37-summary-how-the-sat-row-evolves-into-the-prediction-on)
- [4. The KV cache: what it is and why it is safe](#4-the-kv-cache-what-it-is-and-why-it-is-safe)
- [5. Decode step 1: feeding "on" back in](#5-decode-step-1-feeding-on-back-in)
- [6. Decode step 2: feeding "the" back in](#6-decode-step-2-feeding-the-back-in)
- [7. Summary: sizes, reuse, and cost](#7-summary-sizes-reuse-and-cost)
- [8. KV-cache size math, worked example](#8-kv-cache-size-math-worked-example)
- [9. Next steps: PagedAttention and prefix caching](#9-next-steps-pagedattention-and-prefix-caching)
- [10. Glossary, self-check, and sources](#10-glossary-self-check-and-sources)

---

## 0. The short version

- A decoder-only LLM (Llama, Qwen, GPT) generates **one token at a time**. To produce each token it runs the new input through a stack of identical **layers**; each layer does *attention* (tokens look at earlier tokens) then a *feed-forward network* (each token is processed on its own).
- Attention needs, for **every earlier token**, two small vectors: a **Key (K)** and a **Value (V)**. They are made by multiplying that token's hidden vector by two learned **projection matrices**, `W_K` and `W_V`.
- Because of the causal rule ("a token never sees the future"), an old token's K and V **never change** once computed. So we store them: that store is the **KV cache**. Each layer has its own K and V rows per token.
- **Prefill** processes the whole prompt at once and fills the cache (3 rows in our example). Then each **decode step** takes only the **newest token**, pushes that single row through embedding → norm → `W_Q/W_K/W_V` → attention → `W_O` → norm → FFN, and produces the next token.
- **The cache update happens inside every layer, right after that layer projects the new token's K and V and *before* attention runs**, so the new token can also attend to itself. Cache length goes 3 → 4 → 5 in our example.
- **Saved by the cache:** re-projecting K and V for all old tokens, re-running old tokens through every norm/FFN/layer, and recomputing old attention rows. **Not saved:** the new token's own work, and the fact that attention must still **read every cached K and V row** each step. That read is why decode is **memory-bandwidth-bound**.
- **Q is not cached** because a query is only used once, by the token that created it. Nobody ever asks for an old Q again.
- KV cache size per token = `2 × layers × kv_heads × head_dim × bytes`. For Llama-3-8B in fp16 that is **128 KiB per token**; an 8K-token conversation holds **1 GiB**.

Analogy: the KV cache is a **memo table**, like a `HashMap<Token, KV>` you fill once and only read afterwards, or like Oracle's **buffer cache** holding blocks you would otherwise recompute. The twist is that the memo grows by one row every step and every step reads *all* of it.

---

## 1. The running example and the toy model

**Prompt:** `The cat sat` (3 tokens). The model will generate `on`, then `the`, then `mat`.

Real models split text into tokens (word pieces) and use numbers like `d_model = 4096`. To keep every number checkable by hand we shrink everything:

| Item | Real model (Llama-3-8B) | Our toy |
| --- | --- | --- |
| Hidden size `d_model` | 4096 | **4** |
| Layers | 32 | **1** (the logic is identical per layer) |
| Attention heads | 32 query heads, 8 KV heads | **1** head (`head_dim = 4`) |
| FFN inner size `d_ff` | 14336 | **8** |
| Input embeddings `E` | same ~128K vocab as the output | **5** rows, the tokens that run through the model: `The`, `cat`, `sat`, `on`, `the` |
| Output table `W_LM` | ~128,000 tokens | **10** candidate next-words: `on`, `the`, `mat`, `in`, `under`, `down`, `a`, `floor`, `rug`, `dog` |
| Position info | RoPE (rotates Q and K) | **left out** to keep numbers simple |

**Honest simplifications:**

- The toy weights are hand-picked small numbers, not trained. A random model would not say "on". So the **LM head** `W_LM` is a fixed `(4, 10)` table of one-decimal numbers, defined up front like the embedding table `E`, and chosen by hand so that greedy sampling picks `on`, then `the`, then `mat`. It is not computed from hidden states. In a real model the input and output vocabulary is the same full list (~128K tokens); this toy shows only 10 candidate output words to keep the tables small. Everything *before* the LM head is the model's usual arithmetic; only this last table was filled in so the example has a checkable winner.
- Numbers are rounded to 2 decimals for display. `kv-cache-images/toy.py` (next to this file) runs the full toy model, and it **asserts that decoding with the cache gives exactly the same numbers as recomputing the whole sequence from scratch**. That equality is the whole point of the cache: it is a pure optimization, not an approximation.

**Shape convention.** A matrix of `m` tokens with hidden size `d` is shape `(m, d)`: **one row per token**. Multiplying `(m, d) × (d, d')` gives `(m, d')`. Keep an eye on `m`: it is 3 in prefill and **1** in every decode step.

**Token embeddings.** The first thing the model does is look up each token's vector in an embedding table `E` (shape `(vocab, d_model)`). This is just an array index, like a dictionary lookup:

```text
E rows for the prompt, shape (3, 4)
The  [  1.00   0.00   0.50  -0.50 ]
cat  [  0.00   1.00  -0.50   0.50 ]
sat  [  0.50   0.50   1.00   0.00 ]
```

---

## 2. The whole pass on one page (diagram a)

![One decoder-only transformer pass: embedding, then N layers of RMSNorm, QKV projection, attention, W_O, residual, RMSNorm, FFN, residual, then LM head and sampling. The KV cache sits beside the attention box with a write arrow and a read arrow.](kv-cache-images/a-transformer-block-dataflow.png)

Read it top to bottom:

1. **Embedding lookup** turns a token id into a vector of length `d_model`.
2. **Inside each layer** (repeated `N` times): normalize → project to Q, K, V → attention → project back with `W_O` → **add** to the residual stream → normalize → feed-forward network → **add** to the residual stream.
3. After the last layer, a final norm and the **LM head** (`d_model × vocab`) turn the last row into one score (logit) per vocabulary word. **Sampling** (greedy, temperature, top-p) picks the next token.
4. The orange **KV cache** box is per layer. Two arrows touch it: ① **write** the new token's K and V row, then ② **read** all K and V rows into attention. The order matters, and Section 7 returns to the exact sequence.

The **residual stream** is the vector that flows down the left side and through the `+` boxes. Think of it as the token's running "working memory": every layer *adds* a correction to it instead of replacing it. This is what lets 32+ layers stack without the signal washing out.

---

## 3. Prefill of "The cat sat" (building blocks, then "on")

**Prefill** means: process the entire prompt in one pass, all 3 tokens in parallel as one `(3, 4)` matrix. We walk through each block with the toy numbers.

### 3.1 Projection matrices (W_Q, W_K, W_V, W_O)

A **projection matrix** is just a learned weight matrix that re-expresses a vector in a new "coordinate system". Multiply a hidden vector `(1, d_model)` by `W` of shape `(d_model, d_out)` and you get a new vector `(1, d_out)`. Nothing exotic: it is a linear map, `y = x · W`.

Attention uses four of them. Each token's normed hidden vector `x` is projected three ways:

| Matrix | Output | Plain-English role |
| --- | --- | --- |
| `W_Q` | **Query** `q = x · W_Q` | "What am I looking for?" |
| `W_K` | **Key** `k = x · W_K` | "What do I offer, as something to be matched?" |
| `W_V` | **Value** `v = x · W_V` | "What information do I hand over if I am matched?" |
| `W_O` | `ctx · W_O` | After attention mixes values, this maps the result back into the residual stream. |

Database analogy: a lookup has a **query**, each row has a **key** you match against, and a **value** you actually retrieve. Attention is a *soft* lookup: instead of one exact match, every key is scored, and you get a weighted blend of all the values.

In real models, `W_Q` is `(4096, 4096)` split into 32 heads of 128 dimensions each; `W_K` and `W_V` are `(4096, 1024)` because Llama-3 uses **grouped-query attention (GQA)** with only 8 key/value heads shared by the 32 query heads. That sharing is what makes the cache 4× smaller (see Section 8). Our toy has one head, so `W_Q`, `W_K`, `W_V`, `W_O` are plain `(4, 4)` matrices:

```text
W_Q (4x4)
[  1.0   0.0   0.5   0.0 ]
[  0.0   1.0   0.0  -0.5 ]
[  0.5   0.0   1.0   0.0 ]
[  0.0   0.5   0.0   1.0 ]
W_K (4x4)
[  1.0   0.5   0.0   0.0 ]
[  0.0   1.0   0.5   0.0 ]
[  0.0   0.0   1.0   0.5 ]
[  0.5   0.0   0.0   1.0 ]
W_V (4x4)
[  0.5   0.0   1.0   0.0 ]
[  0.0   1.0   0.0   0.5 ]
[  1.0   0.0   0.5   0.0 ]
[  0.0   0.5   0.0   1.0 ]
W_O (4x4)
[  1.0   0.0   0.0   0.5 ]
[  0.5   1.0   0.0   0.0 ]
[  0.0   0.5   1.0   0.0 ]
[  0.0   0.0   0.5   1.0 ]
```

### 3.2 Normalization before each block: LayerNorm and RMSNorm

Before attention and before the FFN, each row is **normalized** so its numbers stay in a sane range. Without this, values drift and blow up across dozens of layers, and training becomes unstable.

- **LayerNorm** (original Transformer, GPT-2): subtract the row's mean, divide by its standard deviation, then multiply by a learned scale and add a learned shift.
- **RMSNorm** (Llama, Qwen, Mistral): skip the mean and the shift. Just divide by the **root-mean-square** of the row and multiply by a learned scale `g`. It is cheaper and works just as well.

```text
RMSNorm(x) = x / sqrt( mean(x²) + ε ) · g        (ε ≈ 1e-5; g = learned, all 1.0 in our toy)
```

Worked example for the row `The = [1.00, 0.00, 0.50, -0.50]`:

- `mean(x²) = (1 + 0 + 0.25 + 0.25) / 4 = 0.375`, so `sqrt = 0.612`.
- Divide each entry by `0.612`: `[  1.63   0.00   0.82  -0.82 ]`

Each row is normalized **independently**: a token's norm never looks at other tokens. (That fact matters for the cache: norm is per-token work.)

```text
prefill: x (3x4) → RMSNorm → n1 (3x4)
The  [  1.00   0.00   0.50  -0.50 ]
cat  [  0.00   1.00  -0.50   0.50 ]
sat  [  0.50   0.50   1.00   0.00 ]
        ↓
The  [  1.63   0.00   0.82  -0.82 ]
cat  [  0.00   1.63  -0.82   0.82 ]
sat  [  0.82   0.82   1.63   0.00 ]
```

### 3.3 Computing Q, K, V for all three tokens

Multiply the normed `(3, 4)` matrix by each projection (`(3,4) × (4,4) → (3,4)`):

```text
Q = n1 · W_Q  (3x4)              
Q_The  [  2.04  -0.41   1.63  -0.82 ]
Q_cat  [ -0.41   2.04  -0.82   0.00 ]
Q_sat  [  1.63   0.82   2.04  -0.41 ]
K = n1 · W_K  (3x4)
K_The  [  1.22   0.82   0.82  -0.41 ]
K_cat  [  0.41   1.63   0.00   0.41 ]
K_sat  [  0.82   1.22   2.04   0.82 ]
V = n1 · W_V  (3x4)
V_The  [  1.63  -0.41   2.04  -0.82 ]
V_cat  [ -0.82   2.04  -0.41   1.63 ]
V_sat  [  2.04   0.82   1.63   0.41 ]
```

Row `i` of each matrix belongs to token `i`. **These K and V rows are what the cache will keep.** Q will be used now and thrown away.

### 3.4 The self-attention matrix

Attention answers, for each token: "how much should I read from each earlier token?" The recipe is `softmax( Q·Kᵀ / √d + mask ) · V`. Step by step:

**Step 1: scores.** `Q · Kᵀ` is `(3,4) × (4,3) = (3,3)`. Entry `(i, j)` is the dot product of token `i`'s query with token `j`'s key: bigger means "token `j` matches what token `i` is looking for".

```text
Q·Kᵀ  (3x3)
Q_The  [  3.83  -0.17   3.83 ]
Q_cat  [  0.50   3.17   0.50 ]
Q_sat  [  4.50   1.83   6.17 ]
```

**Step 2: scale by √d.** Divide by `√d_head = √4 = 2`. Dot products of length-`d` vectors grow with `d`; without scaling, softmax would be too peaky. (Real heads use `√128 ≈ 11.3`.)

```text
Q·Kᵀ / √d
Q_The  [  1.92  -0.08   1.92 ]
Q_cat  [  0.25   1.58   0.25 ]
Q_sat  [  2.25   0.92   3.08 ]
```

**Step 3: causal mask.** Token `i` may only look at tokens `j ≤ i` (itself and the past). Entries above the diagonal are set to `-inf`, which becomes 0 after softmax. This is what makes the model *decoder-only / autoregressive*: it cannot peek at the answer.

```text
after causal mask
Q_The  [  1.92   -inf   -inf ]
Q_cat  [  0.25   1.58   -inf ]
Q_sat  [  2.25   0.92   3.08 ]
```

**Step 4: softmax each row** so it sums to 1. That is the **attention matrix** (the "self-attention matrix"): row `i` says what fraction of attention token `i` pays to each visible token.

```text
A = softmax(rows)  (3x3, each row sums to 1)
Q_The  [  1.00   0.00   0.00 ]
Q_cat  [  0.21   0.79   0.00 ]
Q_sat  [  0.28   0.07   0.65 ]
```

Reading it: `The` can only see itself (1.00). `cat` splits attention 0.21 on `The` and 0.79 on itself. `sat` puts 0.65 on itself, 0.28 on `The`.

**Step 5: blend the values.** `ctx = A · V` is `(3,3) × (3,4) = (3,4)`: each token's new vector is the attention-weighted average of the Value rows it can see.

```text
ctx = A · V   (3x4)
The  [  1.63  -0.41   2.04  -0.82 ]
cat  [ -0.31   1.53   0.10   1.12 ]
sat  [  1.72   0.56   1.60   0.16 ]
```

**Step 6: output projection and residual add.** `ctx · W_O` maps back into the model's space, then it is **added** to the original `x` (the residual connection):

```text
attn_out = ctx · W_O   (3x4)
The  [  1.43   0.61   1.63   0.00 ]
cat  [  0.46   1.58   0.66   0.97 ]
sat  [  2.00   1.36   1.67   1.01 ]
h1 = x + attn_out      (3x4)   ← residual stream after attention
The  [  2.43   0.61   2.13  -0.50 ]
cat  [  0.46   2.58   0.16   1.47 ]
sat  [  2.50   1.86   2.67   1.01 ]
```

*(Real models run many heads in parallel, each with its own `W_Q/W_K/W_V` slice, concatenate their `ctx` outputs, and then apply `W_O`. That is the "multi-head" part. One head shows all the mechanics.)*

The same pipeline — all cells new, computed in parallel — is in figure (h3). Prefill Q, K, and V are each **3×4** (three prompt tokens, each of length `d_model = 4`): not 3×3, and not 4×4. Scores and attention weights `A` are **3×3** because they are token-to-token. `ctx` is **3×4**. Orange means **computed now** (here, everything is); hatched cells are the causal mask (a past token cannot see the future). Inference keeps the last ctx row and continues it through `W_O`, the residual, the FFN, and the LM head. After this pass the three K and V rows are stored in the cache and Q is discarded.

![Prefill pipeline, all cells new: Q (3 by 4) times K-transpose (4 by 3) gives a 3 by 3 causal score matrix, softmax gives weights A, times V (3 by 4) gives ctx (3 by 4). Inference keeps only the last ctx row and writes all three K and V rows to the cache.](kv-cache-images/h3-prefill-full-pipeline.png)

The later decode figures use the same colors: **orange** = computed now, **solid grey** = reused from the KV cache, **faded dashed** = not needed now (old Q, old scores, old ctx — drawn so you can see the full matrix on paper, but not formed at decode), **hatched** = causal mask.

### 3.5 Feed-forward network (MLP / SwiGLU) and the second residual

Attention moves information **between** tokens. The **feed-forward network (FFN)** then processes **each token on its own** with a small two-layer neural net: expand to a wider space, apply a non-linearity, shrink back. It is where much of the model's stored "knowledge" lives, and it is most of the weights (about 4/5 of each Llama-3-8B layer).

Classic MLP: `FFN(x) = W_down( ReLU( W_up · x ) )`. Modern Llama-style models use **SwiGLU**, which adds a gate:

```text
FFN(x) = ( SiLU(x · W_gate)  ⊙  (x · W_up) ) · W_down
          └── gate ──┘          └─ up ─┘       └ down-projection back to d_model
shapes (toy):  W_gate (4x8)   W_up (4x8)   W_down (8x4)      Llama-3-8B: 4096 → 14336 → 4096
```

`SiLU(z) = z · sigmoid(z)` is a smooth ReLU, and `⊙` multiplies element by element: one branch decides *how much* of the other passes. Like norm, the FFN is **row-independent**: token `i`'s output depends only on token `i`'s row.

Prefill continues: norm, FFN, second residual add.

```text
n2 = RMSNorm(h1)   (3x4)
The  [  1.46   0.37   1.28  -0.30 ]
cat  [  0.31   1.72   0.11   0.98 ]
sat  [  1.18   0.88   1.26   0.48 ]
ffn = FFN(n2)      (3x4)
The  [ -0.26   1.61  -0.20   2.08 ]
cat  [ -0.10  -1.01  -0.03  -0.21 ]
sat  [  0.22   0.38  -0.32   1.67 ]
h2 = h1 + ffn      (3x4)   ← this layer's output = next layer's input
The  [  2.17   2.22   1.93   1.58 ]
cat  [  0.36   1.57   0.13   1.26 ]
sat  [  2.72   2.24   2.35   2.69 ]
```

With 32 layers, `h2` goes into layer 2 as its `x`, and layer 2 computes its **own** `W_Q/W_K/W_V` projections and **its own** K/V rows. So each layer keeps a separate cache.

### 3.6 LM head and sampling (only the last row matters)

The stack of layers has finished. Section 3.5 left us a hidden vector for **every** prompt token: `h2` is still a **(3, 4)** matrix. To actually *pick the next word*, we first **select one row**, then turn that single vector into a probability over the vocabulary and sample it. This section walks through every arithmetic step, starting with that selection.

#### Step 0 — select the last row: (3, 4) becomes (1, 4)

Nothing in the residual add `h2 = h1 + FFN` dropped a row. The matrix that leaves Section 3.5 still has one row per prompt token:

```text
h2  after Section 3.5,  shape (3, 4)
The  [  2.1676   2.2191   1.9296   1.5752 ]
cat  [  0.3602   1.5748   0.1343   1.2590 ]
sat  [  2.7170   2.2383   2.3498   2.6863 ]  ←  keep this row only:  h2[-1]    shape (1, 4)
```

![Selecting the last row of h2: the (3, 4) matrix with The, cat, and sat, and only the highlighted sat row kept as a (1, 4) vector.](kv-cache-images/g-select-last-row.png)

The (3, 4) → (1, 4) change is **plain row indexing**, not a new neural-network layer. In NumPy or PyTorch it is `h2[-1]` (or `h2[2]`, the last of three rows). That gives a vector of length 4, which we treat as shape **(1, 4)**. The rows for `The` and `cat` are not deleted from memory for any deep reason here — we simply **do not send them** into the final RMSNorm and the LM head.

Why the last row is the right one:

- **The causal mask already did the mixing.** When attention ran, `sat` was allowed to look at `The`, `cat`, and itself. So the `sat` row is not "just the word *sat*": it has already absorbed the whole prompt. Taking `h2[-1]` is enough context to predict what comes next.
- **The other two rows would predict tokens we already know.** The `The` row is a prediction of the token after `The`, which is `cat` — already in the prompt. The `cat` row would predict `sat`, also already in the prompt. We do not need those distributions at inference time.
- **Training is different.** During training the loss is computed at every position, so **all three rows** go through the LM head (a `(3, 4) × (4, 10)` multiply, giving three logit vectors). Inference only asks "what comes after the prompt?", so only the last row is used. Step 5 comes back to this when we reach the LM head itself.

**Decode is already (1, 4).** In decode steps 1 and 2 only the new token (`on`, then `the`) is sent through the layer, so `h2` comes out as **(1, 4)** to begin with. There is no 3-row matrix to slice; the "last row" is the only row. The rest of this section shows prefill, where the slice is necessary.

The pipeline below starts from that selected (1, 4) row.

![From the last hidden row through final RMSNorm, the LM head, softmax and greedy sampling to the token "on".](kv-cache-images/f-lm-head-and-sampling.png)

#### Step 1 — final RMSNorm on the last hidden row

Every Llama-style model applies one last RMSNorm *after* the last layer, before the LM head, with the same formula as in Section 3.2. We start from the **(1, 4)** `sat` row selected in Step 0 (our toy has one layer, so this *is* the final hidden state). The scale `g` is all ones, as in the earlier norms:

```text
h2[sat] = h2[-1]   (1, 4)
[  2.7170   2.2383   2.3498   2.6863 ]
```

```text
RMSNorm(x) = x / sqrt( mean(x²) + ε ) · g ,     ε = 1e-5,  g = [1, 1, 1, 1]
```

- `mean(x²) = (2.7170² + 2.2383² + 2.3498² + 2.6863²) / 4 = (7.3820 + 5.0099 + 5.5217 + 7.2162) / 4 = 6.2824`
- `sqrt(mean(x²) + ε) = 2.5065`
- divide each entry by `2.5065`:

```text
h_final = RMSNorm(h2[sat])  (1, 4)
[  1.0840   0.8930   0.9375   1.0717 ]
```

(With `d_model = 4` and `g = 1`, RMSNorm happens to rescale a vector to length 2, because `||x|| / √4 = ||x|| / 2`. That is a quirk of our tiny width, not a general rule.)

#### Step 2 — the LM head: one score per vocabulary word

**What `W_LM` is (the output embedding table).** The **LM head** is one last weight matrix, of shape `(d_model, vocab)`. In Llama-3-8B that is `(4096, 128,256)`; in the toy it is **`(4, 10)`**. Think of it as a **master list with one vector per vocabulary word** — the output-side counterpart of the input embedding table `E`. `E` stores, for each word, the vector you *start* with; `W_LM` stores, for each word, the vector you *match against* at the end. To score a candidate word, you take the **dot product** of the current hidden state `h_final` with that word's column:

```text
logits  =  h_final · W_LM     shape: (1, 4) × (4, 10)  →  (1, 10)
logit_w  =  h_final · W_LM[:, w]     (how aligned the two vectors are)
```

If `h_final` points in a similar direction to a word's column, that word's logit is large; if they point in different directions, the logit is small or negative. In a real model those columns are **learned by training** on text. Some models go further and use **weight tying**: they reuse the input embedding table as the LM head, setting `W_LM = Eᵀ`. The toy keeps `E` and `W_LM` as two separate tables, which is also common. **In a real model the input and output vocabulary is the same full list (~128K tokens); this toy shows only 10 candidate output words to keep the tables small.**

The ten columns are **candidate next-words**, not the rest of the sentence. At every step the LM head scores every word in this list as a candidate for *this* next token (the word after `sat`). The prompt words `The`, `cat`, and `sat` are not in this table — they already appeared, and they still have rows in the input table `E`. `the` and `mat` *are* in the list because they are ordinary candidates (they will win at later steps, when the hidden state is different).

**The toy's table.** A randomly filled `W_LM` would not spell `on the mat`, and we are not training this model. So the values below were **chosen by hand**, just like the embedding table `E`, and are defined up front in `toy.py` as a fixed `(4, 10)` table of one-decimal numbers. They are not computed from `h_final` or from later decode steps. We picked them so that greedy sampling produces `on`, then `the`, then `mat`. A few plausible alternatives for "The cat sat ___" (`in`, `under`, `down`) get moderate scores at this step; the rest score lower. In a trained model the same role is played by learned weights.

```text
W_LM  (4 × 10)     one column per candidate next-word, fixed (not derived)
[     on     the     mat      in   under    down       a   floor     rug     dog ]
[    0.2    -1.0     2.4     0.9     0.7     0.6     0.2     0.3    -0.2     0.1 ]
[    2.0     1.5    -1.8     0.7     0.6     0.8     0.1    -0.2     0.3     0.0 ]
[    0.8    -1.0     0.8     0.8     0.5     0.4    -0.1     0.2     0.1     0.3 ]
[    1.2     2.6     0.5     0.7     0.9     0.6     0.3     0.1     0.2    -0.2 ]
```

Worked example, the logit for **`on`**, term by term. `h_final` is the `(1, 4)` vector from Step 1; the `on` column is `[0.2, 2.0, 0.8, 1.2]`:

```text
logit_on  =  h_final · W_LM[:, on]
          =  1.0840·0.2  +  0.8930·2.0  +  0.9375·0.8  +  1.0717·1.2
          =  0.2168  +  1.7860  +  0.7500  +  1.2861
          =  4.0389
```

The other nine logits are the same kind of dot product — one against each column:

```text
[     on     the     mat      in   under    down       a   floor     rug     dog ]
[ 4.0389  2.1045  2.2800  3.1009  2.7279  2.3828  0.5339  0.4413  0.3592  0.1753 ]
```

`on` is clearly ahead (4.04). The next-highest scores are plausible alternatives for "The cat sat ___": `in` (3.10), `under` (2.73), and `down` (2.38). The other words, including `the` (2.10) and `mat` (2.28), score lower at this step.

**Why `in`, `under`, and `down` score in the middle.** They are ordinary, plausible next words after "The cat sat". In this hand-chosen table their columns have a moderate overlap with the current `h_final`, so they get mid-range logits — still clearly below `on`. **That is just how this table was filled, not a rule of real models.** In a trained model most of the ~128,256 vocabulary words would get a low score here.

**Takeaway.** A logit is "how closely `h_final` points in that word's direction." In a real model those directions come from **training** (or, with weight tying, from the same vectors as the input embeddings). In this toy the directions are a fixed, hand-chosen table, so you can check every later arithmetic step against a known winner.

A logit is a *raw score*, not a probability: it can be any real number, it need not be positive, and the ten numbers do not add up to 1. Softmax is what turns them into a distribution.

#### Step 3 — softmax: scores become probabilities

The softmax formula, applied to logits `z_0 … z_9`, is:

```text
p_i  =  e^{z_i}  /  Σ_j e^{z_j}
```

Every probability is positive, and they sum to 1. Compute the ten numerators, then the shared denominator, then each division:

```text
  e^{4.0389}  =  56.7626     (on)
  e^{2.1045}  =  8.2032     (the)
  e^{2.2800}  =  9.7770     (mat)
  e^{3.1009}  =  22.2179     (in)
  e^{2.7279}  =  15.3007     (under)
  e^{2.3828}  =  10.8355     (down)
  e^{0.5339}  =  1.7055     (a)
  e^{0.4413}  =  1.5547     (floor)
  e^{0.3592}  =  1.4322     (rug)
  e^{0.1753}  =  1.1916     (dog)

sum  Σ e^{z_j}  =  128.9811
```

```text
  p(on)  =  56.7626 / 128.9811  =  0.4401
  p(the)  =  8.2032 / 128.9811  =  0.0636
  p(mat)  =  9.7770 / 128.9811  =  0.0758
  p(in)  =  22.2179 / 128.9811  =  0.1723
  p(under)  =  15.3007 / 128.9811  =  0.1186
  p(down)  =  10.8355 / 128.9811  =  0.0840
  p(a)  =  1.7055 / 128.9811  =  0.0132   ← looks like 0.01 at two decimals
  p(floor)  =  1.5547 / 128.9811  =  0.0121
  p(rug)  =  1.4322 / 128.9811  =  0.0111
  p(dog)  =  1.1916 / 128.9811  =  0.0092

[     on     the     mat      in   under    down       a   floor     rug     dog ]
[ 0.4401  0.0636  0.0758  0.1723  0.1186  0.0840  0.0132  0.0121  0.0111  0.0092 ]
```

Check: `0.4401 + 0.0636 + 0.0758 + 0.1723 + 0.1186 + 0.0840 + 0.0132 + 0.0121 + 0.0111 + 0.0092 = 1.0000` (any leftover vs 1.0000 is rounding to four decimals).

**Small logits are not probability 0.** Words such as `a`, `floor`, `rug`, and `dog` have small logits, so their `e^{z}` values are much smaller than `e^{4.04}` for `on`. Each still gets a slice of the pie (see the four-decimal probabilities above, around one percent). Printed to two decimals that looks like `0.01`. It is **tiny, not zero**.

The effect is more dramatic when the gap is larger. If three logits of 0 sat next to a winner of 10.03 (and 8.34, 9.64 for the runners-up), then `e^{10.03} ≈ 22,697.3` and the shared sum would be about `42,255.7`, so each zero-logit token would get `1 / 42,255.7 ≈ 0.000024`, which *does* print as `0.00` at two decimals. In a real 128,256-word vocabulary, thousands of mid-range logits can quietly steal a little mass each — which is why we keep four decimals here.

*(Numerical note: production code, and `toy.py`, subtract `max(z)` from every logit before taking `e^{z}` so the exponentials never overflow. The probabilities come out identical to the textbook formula above.)*

#### Step 4 — sampling: greedy, temperature, top-k, top-p

**Greedy** (also called argmax) picks the vocabulary word whose probability — equivalently, whose logit — is largest. Here that is **`on`** at 0.4401. That is what our toy uses at every step.

Greedy is deterministic and can sound repetitive. Three common knobs make sampling more interesting. All three start from the same logits and only change *which* distribution you draw from.

**Temperature `T`** divides every logit by `T` before softmax: you use `softmax(z / T)` instead of `softmax(z)`. `T = 1` is the table above. `T < 1` sharpens the distribution (more greedy); `T > 1` flattens it (more random); `T → 0` recovers greedy.

```text
T = 0.5,  z/T = [ 8.0778  4.2091  4.5601  6.2018  5.4558  4.7657  1.0677  0.8825  0.7184  0.3506 ]
         p    = [ 0.7601  0.0159  0.0226  0.1165  0.0552  0.0277  0.0007  0.0006  0.0005  0.0003 ]

T = 2,    z/T = [ 2.0194  1.0523  1.1400  1.5505  1.3640  1.1914  0.2669  0.2206  0.1796  0.0877 ]
         p    = [ 0.2488  0.0946  0.1033  0.1557  0.1292  0.1087  0.0431  0.0412  0.0395  0.0360 ]
```

| token | logit `z` | `T = 0.5` | `T = 1` (original) | `T = 2` |
| --- | ---: | ---: | ---: | ---: |
| **on** | 4.0389 | 0.7601 | 0.4401 | 0.2488 |
| the | 2.1045 | 0.0159 | 0.0636 | 0.0946 |
| mat | 2.2800 | 0.0226 | 0.0758 | 0.1033 |
| in | 3.1009 | 0.1165 | 0.1723 | 0.1557 |
| under | 2.7279 | 0.0552 | 0.1186 | 0.1292 |
| down | 2.3828 | 0.0277 | 0.0840 | 0.1087 |
| a | 0.5339 | 0.0007 | 0.0132 | 0.0431 |
| floor | 0.4413 | 0.0006 | 0.0121 | 0.0412 |
| rug | 0.3592 | 0.0005 | 0.0111 | 0.0395 |
| dog | 0.1753 | 0.0003 | 0.0092 | 0.0360 |

At `T = 0.5`, `on` rises from 0.4401 to 0.7601. At `T = 2` it falls to 0.2488, and the four low-scoring words (`a`, `floor`, `rug`, `dog`) together go from 0.0456 to 0.1599. Greedy (`T → 0`) would still pick `on` in every one of these cases, because `on` remains the peak.

**Top-k.** Keep only the `k` most likely tokens, set the rest to probability 0, and renormalize. With `k = 2` we keep on (0.4401), in (0.1723) and drop the other 8:

```text
p'(on)  =  0.4401 / 0.6123  =  0.7187
p'(in)  =  0.1723 / 0.6123  =  0.2813
p'(everything else)  =  0
```

A draw is now only between those two words. Any word outside the top two (including `the` at 0.0636 in the original distribution) cannot come out.

**Top-p (nucleus).** Sort tokens from most to least likely and keep the shortest prefix whose probabilities *sum* to at least `p`. That set is the "nucleus"; the rest are zeroed and the nucleus is renormalized.

- `p = 0.70`: running sum is `on` 0.4401, then `on` + `in` 0.6123, then `on` + `in` + `under` 0.7310 ≥ 0.70. Nucleus = {`on`, `in`, `under`}. After renormalizing: `on` 0.6021, `in` 0.2357, `under` 0.1623.
- `p = 0.90`: running sum `on` 0.4401, then `on` + `in` 0.6123, then `on` + `in` + `under` 0.7310, then `on` + `in` + `under` + `down` 0.8150, then `on` + `in` + `under` + `down` + `mat` 0.8908, then `on` + `in` + `under` + `down` + `mat` + `the` 0.9544 ≥ 0.90. Nucleus = {`on`, `in`, `under`, `down`, `mat`, `the`}. After renormalizing: `on` 0.4611, `in` 0.1805, `under` 0.1243, `down` 0.0880, `mat` 0.0794, `the` 0.0666.

Top-p therefore adapts how many tokens are allowed: a peaky distribution may keep one or two words, a flatter one may keep more, for the same `p`.

#### Step 5 — why only the last row goes through the LM head

- During **prefill**, the model already *knows* the next token of `The` and of `cat`: they are `cat` and `sat`, sitting later in the prompt. We do not need a probability distribution there. We only need a distribution for *what comes after the last prompt token*, `sat`. That is the same reason Step 0 kept only `h2[-1]`.
- So the LM head is applied to **one vector** of length `d_model`, not to the whole `(3, 4)` matrix. Real engines skip the final norm and the LM head for every non-last prefill position. (Training is different: the loss is computed at every position, so the LM head *is* applied to every row.)
- During **decode** there is only one row anyway (`h2` is already `(1, 4)`), so the same "last row only" rule is automatic.
- In **Llama-3-8B**, `W_LM` has shape **`(4096, 128,256)`**: a 4096-dimensional hidden state scored against a 128,256-word vocabulary. That is about 525 million parameters, roughly 1 GB in fp16 — a sizable slice of the 8-billion-parameter model — and it is still just one vector–matrix product per generated token.

#### End of prefill: what we kept vs what we discarded

We have now produced the first output token, `on`. Of everything computed in this pass, almost all of it can be thrown away. The KV cache is the exception.

| Kept after prefill | Discarded after prefill |
| --- | --- |
| **K and V rows** for `The`, `cat`, `sat` (this layer; a real model keeps one K/V pair *per layer*) | **Q** rows — used once, never needed again (Section 7) |
| The sampled token id `on`, which becomes the *input* of decode step 1 | Hidden states `h1`, `h2`, and `h_final` |
| | Attention scores and the weights `A`; intermediate FFN activations (gate, up, down); the logits and probability vector (we keep only the sampled id) |

Section 3.7 recaps the `sat` row through every step in one table. Section 4 then starts from those three cached K/V rows and the token `on`.

### 3.7 Summary: how the "sat" row evolves into the prediction "on"

This is the prefill walkthrough in one place, following **only the last prompt token's row** (`sat`). The other two rows of each `(3, 4)` matrix are computed in the same pass, but they are not used to pick the next word (Step 0 of Section 3.6). Every value is rounded to two decimals from `toy.py`; the 8-value FFN activation and the ten probabilities are written the same way, as a single vector, not split across columns.

| # | Step | Formula | Value of the "sat" row | What it means |
| ---: | --- | --- | --- | --- |
| 1 | Embedding | `x = E[sat]` | [0.50, 0.50, 1.00, 0.00] | Look up `sat` in the embedding table. Shape `(1, 4)`. |
| 2 | RMSNorm | `n1 = x / rms(x)`, `rms = 0.61` | [0.82, 0.82, 1.63, 0.00] | Rescale the row so later layers stay in range. |
| 3a | Query | `q = n1 · W_Q` | [1.63, 0.82, 2.04, -0.41] | What `sat` is looking for. Used once, then discarded. |
| 3b | Key (cached) | `k = n1 · W_K` | [0.82, 1.22, 2.04, 0.82] | What `sat` offers to later tokens. **Written to the KV cache.** |
| 3c | Value (cached) | `v = n1 · W_V` | [2.04, 0.82, 1.63, 0.41] | What `sat` will hand over if matched. **Written to the KV cache.** |
| 4 | Scores | `q · Kᵀ / √4` | [2.25, 0.92, 3.08] | Dot products against cached keys of `[The, cat, sat]`. |
| 5 | Softmax | `A = softmax(scores)` | [0.28, 0.07, 0.65] | Attention weights over `[The, cat, sat]`; the row sums to 1. |
| 6a | Blend | `ctx = A · V` | [1.72, 0.56, 1.60, 0.16] | Weighted mix of the cached values. |
| 6b | Output projection | `attn_out = ctx · W_O` | [2.00, 1.36, 1.67, 1.01] | Map the mix back into the residual stream. |
| 7 | Residual | `h1 = x + attn_out` | [2.50, 1.86, 2.67, 1.01] | Attention's correction, added to the original embedding. |
| 8 | RMSNorm | `n2 = h1 / rms(h1)`, `rms = 2.11` | [1.18, 0.88, 1.26, 0.48] | Rescale again before the FFN. |
| 9a | FFN up + gate | `act = SiLU(n2 · W_g) * (n2 · W_u)` (* = element-wise) | [0.40, -0.40, -0.23, 0.50, -0.25, -0.05, 0.05, 0.28] | Expand to 8 dimensions, gate, and combine. Token-local. |
| 9b | FFN down | `ffn = act · W_d` | [0.22, 0.38, -0.32, 1.67] | Project back to `d_model = 4`. |
| 10 | Residual | `h2 = h1 + ffn` | [2.72, 2.24, 2.35, 2.69] | This layer's output: the final hidden state of `sat`. |
| 11 | Final RMSNorm | `h_final = RMSNorm(h2)` | [1.08, 0.89, 0.94, 1.07] | One last rescale, after the last layer, before the LM head. |
| 12a | LM head | `logits = h_final · W_LM` | see subtable (also [4.04, 2.10, 2.28, 3.10, 2.73, 2.38, 0.53, 0.44, 0.36, 0.18]) | One raw score per vocabulary word — not per future token. |
| 12b | Softmax | `p_i = e^{z_i} / Σ e^{z_j}` | see subtable (also [0.4401, 0.0636, 0.0758, 0.1723, 0.1186, 0.0840, 0.0132, 0.0121, 0.0111, 0.0092]) | Scores become a probability distribution. |
| 13 | Greedy pick | `argmax(p)` | **`on`** | Highest probability wins. This token is the next input. |

**Step 12 — one score for every candidate next-word.** The LM head does not predict a sequence of future tokens at once. It scores *every word in the output table* as a candidate for the single next token (the word after `sat`). In a real model that table is the same ~128K-word vocabulary used on the input side; the toy shows only these 10 words to keep the table small:

| Vocab word | Logit (12a) | Probability (12b) |
| --- | ---: | ---: |
| **on** | **4.04** | **0.4401** ← picked |
| the | 2.10 | 0.0636 |
| mat | 2.28 | 0.0758 |
| in | 3.10 | 0.1723 |
| under | 2.73 | 0.1186 |
| down | 2.38 | 0.0840 |
| a | 0.53 | 0.0132 |
| floor | 0.44 | 0.0121 |
| rug | 0.36 | 0.0111 |
| dog | 0.18 | 0.0092 |

`on` is the winner. `in`, `under`, and `down` are plausible alternatives and get moderate scores. `the` and `mat` are ordinary candidates too — they are in the table because they might be picked later, not because the model is predicting the rest of the sentence now. In a real model most of the ~128K vocabulary would get a low score (Section 3.6).

**Only rows 3b and 3c (`k` and `v`) go into the KV cache.** Everything else in the table — `x`, `n1`, `q`, the scores, `A`, `ctx`, `attn_out`, `h1`, `n2`, the FFN activations, `h2`, `h_final`, the logits, and the probabilities — is discarded after this pass. We keep the sampled id `on`, which becomes the input of decode step 1.

**Is this the right mental model?** Yes. Each decode step computes **only the new token's row** through these same 13 steps. Earlier rows never change, because of the causal mask, which is why their K and V are cacheable. The new row still **reads all cached K and V** in steps 4 and 6: that read is the memory cost of decode, and it is why decode is memory-bandwidth-bound (Section 7).

**What comes next.** The sampled token `on` is fed back as the next input and goes through the same 13 steps, now using the three cached K/V rows from prefill (and appending its own). In a real model this stack is repeated **per layer**: `h2` of one layer is `x` of the next, and each layer has its own KV cache. Our toy has one layer, so the table above is the whole model.

---

## 4. The KV cache: what it is and why it is safe

![Prefill vs decode timeline: three rows. Prefill takes The cat sat and writes 3 cache rows, then samples "on". Decode step 1 takes "on" only, writes 1 new row (cache 4), samples "the". Decode step 2 takes "the", writes 1 row (cache 5), samples "mat". Red arrows show each sampled token looping back as the next input.](kv-cache-images/b-prefill-vs-decode-timeline.png)

### 4.1 Why we may reuse old K and V

Look at what token `j`'s K and V depend on in one layer: only token `j`'s own hidden vector (normed, then multiplied by `W_K` and `W_V`). And token `j`'s hidden vector at layer `l` depends only on tokens `≤ j`, because of the causal mask. So **appending token `j+1` cannot change anything about tokens `1..j`**. It is like an append-only log: old entries are immutable.

That property is exactly what makes a memo table valid. If the old tokens' values could change when a new token arrived, caching would be wrong. (For the same reason, bidirectional encoders like BERT cannot use this trick.)

### 4.2 The cache after prefill

For our one layer, the cache holds two `(3, 4)` matrices, K and V, with one row per token:

```text
K cache after prefill (3x4)       V cache after prefill (3x4)
K_The  [  1.22   0.82   0.82  -0.41 ]
K_cat  [  0.41   1.63   0.00   0.41 ]
K_sat  [  0.82   1.22   2.04   0.82 ]
V_The  [  1.63  -0.41   2.04  -0.82 ]
V_cat  [ -0.82   2.04  -0.41   1.63 ]
V_sat  [  2.04   0.82   1.63   0.41 ]
```

In a real model, there is one K tensor and one V tensor **per layer**, each of shape `(seq_len, n_kv_heads, head_dim)`, growing along `seq_len`.

### 4.3 The key subtlety: the newest sampled token is *not* in the cache yet

Prefill sampled `on` from the last position's logits. But `on` has never been run through the model as an input, so its K and V do not exist. The cache has 3 rows (`The`, `cat`, `sat`), not 4. Row 4 appears only when `on` is fed in as the **input** of decode step 1. The same holds at every step: **the token you just sampled is the next input, and its K/V enter the cache during the next pass.**

---

## 5. Decode step 1: feeding "on" back in

The sampled token `on` is now the input. **Only this one token goes through the model** (`m = 1`). The cache still has the three prefill rows (`The`, `cat`, `sat`); `on` is not in it yet (Section 4.3). The projection weights are the same 4×4 matrices used in prefill — they do not change shape. A table of every matrix size, at every phase, is in [Section 7](#7-summary-sizes-reuse-and-cost).

**(h1) From the new token to q, k, and v.** The input is the embedding we already have in the table: `x_on = E[on] = [-0.50, 1.00, 0.00, 1.00]` (shape **1×4**). RMSNorm divides that row by its root-mean-square:

```text
RMS(x_on)  =  √[ ((-0.50)² + 1.00² + 0.00² + 1.00²) / 4 ]
           =  √(2.25 / 4)  =  √0.5625  =  0.75
n1_on      =  x_on / 0.75  =  [-0.67, 1.33, 0.00, 1.33]     (still 1×4)
```

(The toy also adds a tiny `ε = 10^{-5}` under the square root; it does not change any two-decimal value.) That same `n1_on` is multiplied by each of the three fixed weights. The product with a single token is always `(1×4) × (4×4) = (1×4)`. The first entry of the query is the dot product of `n1_on` with **column 0** of `W_Q`:

```text
q_on[0]  =  n1_on · W_Q[:, 0]
         =  (-0.67)(1.0) + (1.33)(0.0) + (0.00)(0.5) + (1.33)(0.0)
         =  -0.67
```

The other three entries use columns 1, 2, and 3 the same way, giving `q_on = [-0.67, 2.00, -0.33, 0.67]`. `k_on` and `v_on` are the same kind of product with `W_K` and `W_V`. `q_on` is used in this step and then discarded; `k_on` and `v_on` are about to be appended to the cache.

![Decode step 1: x_on equals E[on]; RMSNorm gives n1_on with RMS 0.75 shown; n1_on is multiplied by the fixed 4 by 4 weights W_Q, W_K, W_V; one term q_on[0] is written out; shape is (1 by 4) times (4 by 4) equals (1 by 4).](kv-cache-images/h1-new-token-to-qkv.png)

**Append to the cache (the update point).** This happens **after** the new `k` and `v` exist and **before** attention, so the new token can attend to itself. K and V grow from 3 rows to 4. The first three rows are read back untouched from the cache (compare with Section 3.3: they are the same numbers):

```text
K cache now (4x4)                   V cache now (4x4)
K_The  [  1.22   0.82   0.82  -0.41 ]
K_cat  [  0.41   1.63   0.00   0.41 ]
K_sat  [  0.82   1.22   2.04   0.82 ]
K_on   [  0.00   1.00   0.67   1.33 ]
V_The  [  1.63  -0.41   2.04  -0.82 ]
V_cat  [ -0.82   2.04  -0.41   1.63 ]
V_sat  [  2.04   0.82   1.63   0.41 ]
V_on   [ -0.33   2.00  -0.67   2.00 ]
```

**(h2) Attention, only the last row (or column) new.** On paper you can draw a 4×4 Q, a 4×4 score matrix, and a 4×4 ctx — but the first three rows of those are faded: they were computed in prefill and are **not recomputed and not needed**. What we actually form is one new query row `q_on`, one new column of Kᵀ (`k_on`, orange; the other three columns are grey, from the cache), one new score row `q_on · Kᵀ / √4`, the softmax of that row, and one new ctx row. No causal mask is needed in decode: the query is the last position, so everything in the cache is in its past (or is itself). `ctx_on` is the row that continues to `W_O`, the residual, the FFN, and the LM head.

![Decode step 1 full matrices. Q (4 by 4) with faded unused old rows and an orange q_on, times K-transpose (4 by 4) with three grey cached columns and a new orange k_on, giving scores whose only new row is q_on K-transpose over square root of 4. Softmax weights times V (cached rows grey, new v_on orange) give ctx_on, which continues to W_O, residual, FFN, and the LM head.](kv-cache-images/h2-decode1-full-matrices.png)

**Worked example**, toy numbers rounded to two decimals:

```text
q_on  (1×4)  =  [-0.67, 2.00, -0.33, 0.67]     ← the only query this step

K cache (4×4): each row is one key. The first three are reused; K_on was just appended.
  K_The  [  1.22,   0.82,   0.82,  -0.41]     ← cache
  K_cat  [  0.41,   1.63,   0.00,   0.41]     ← cache
  K_sat  [  0.82,   1.22,   2.04,   0.82]     ← cache
  K_on   [  0.00,   1.00,   0.67,   1.33]     ← NEW

Dot products, then divide by √4 = 2:
  q_on · K_The  =  -0.67·1.22 + 2.00·0.82 + -0.33·0.82 + 0.67·(-0.41)
                 =  0.27     ÷ 2  =  0.14
  q_on · K_cat  =  -0.67·0.41 + 2.00·1.63 + -0.33·0.00 + 0.67·0.41
                 =  3.27     ÷ 2  =  1.63
  q_on · K_sat  =  -0.67·0.82 + 2.00·1.22 + -0.33·2.04 + 0.67·0.82
                 =  1.77     ÷ 2  =  0.88
  q_on · K_on   =  -0.67·0.00 + 2.00·1.00 + -0.33·0.67 + 0.67·1.33
                 =  2.67     ÷ 2  =  1.33

scores (1×4)  =  [0.14, 1.63, 0.88, 1.33]     (already ÷ √d)
softmax       =  [0.09, 0.41, 0.19, 0.30]     ← the new attention row; sums to 1

V cache (4×4): first three reused; V_on was just appended.
  V_The  [  1.63,  -0.41,   2.04,  -0.82]     ← cache
  V_cat  [ -0.82,   2.04,  -0.41,   1.63]     ← cache
  V_sat  [  2.04,   0.82,   1.63,   0.41]     ← cache
  V_on   [ -0.33,   2.00,  -0.67,   2.00]     ← NEW

ctx  =  0.09·V_The + 0.41·V_cat + 0.19·V_sat + 0.30·V_on
     =  [0.11, 1.57, 0.13, 1.28]     (1×4, the new context row)
```

**The same one row continues through the rest of the block** (each step is a 1-row calculation; `W_O` is another fixed 4×4):

```text
attn_out  =  ctx_on · W_O     (1×4) × (4×4) = (1×4)     [  0.89   1.63   0.78   1.34 ]
h1        =  x_on + attn_out                            [  0.39   2.63   0.78   2.34 ]
n2        =  RMSNorm(h1)                                [  0.22   1.45   0.43   1.29 ]
ffn       =  SwiGLU(n2)                                 [  0.23  -0.67  -0.37   0.42 ]
h2        =  h1 + ffn                                   [  0.62   1.96   0.41   2.76 ]
h_final   =  RMSNorm(h2)         (final norm, last row)  [  0.3597   1.1323   0.2346   1.5917 ]
logits [on the mat in under down a floor rug dog]   [  4.43   5.24  -0.19   2.42   2.48   2.17   0.64   0.09   0.61  -0.21 ]
probabilities                     [  0.27   0.61   0.00   0.04   0.04   0.03   0.01   0.00   0.01   0.00 ]
```

The LM head is the same 4×10 output table as in Section 3.6. Greedy picks **`the`**. It becomes the next input. The cache now has 4 rows.

---

## 6. Decode step 2: feeding "the" back in

Greedy sampling at the end of decode step 1 picked **`the`**. That token is fed back in, exactly as `on` was. Lowercase `the` is a different token from capital-T `The`, so it has its own embedding row. The cache already holds 4 K/V rows and will grow to 5. The weights `W_Q`, `W_K`, `W_V` are still 4×4 — they did not grow.

**(h5) The new token is projected.** Figure (h5) is the same recipe as (h1), now with `x_the = E[the] = [1.00, -0.50, 0.50, 0.00]`. The RMS is different because the embedding is different: `RMS(x_the) = √0.375 = 0.612`, so `n1_the = [1.63, -0.82, 0.82, 0.00]`. One term, for comparison with decode 1: `q_the[0] = n1_the · W_Q[:, 0] = (1.63)(1.0) + (-0.82)(0.0) + (0.82)(0.5) + (0.00)(0.0) = 2.04`. The full new rows are `q_the = [2.04, -0.82, 1.63, 0.41]`, `k_the = [1.63, 0.00, 0.41, 0.41]`, `v_the = [1.63, -0.82, 2.04, -0.41]`. `q_the` is used now and discarded; `k_the` and `v_the` are appended, so K and V become **5×4**.

![Decode step 2: x_the equals E[the]; RMSNorm gives n1_the with RMS 0.612 shown; the same fixed 4 by 4 W_Q, W_K, W_V produce q_the, k_the, v_the; one term q_the[0] equals 2.04 is written out; shape is still (1 by 4) times (4 by 4) equals (1 by 4).](kv-cache-images/h5-decode2-new-token-to-qkv.png)

**(h4) The full 5-row matrices, only the last row (or column) new.** Same pattern as (h2), one token later. On paper Q is 5×4, with the first four rows faded and `q_the` orange. Kᵀ is now **4×5** (four grey cached columns plus orange `k_the`). Only the last score row (length 5) is computed now; softmax is applied only to that row; V is **5×4** with a new last row; only `ctx_the` (1×4) is new and continues onward. K is 5×4 and Kᵀ is 4×5, while every W is still 4×4.

![Decode step 2 full matrices, now 5 by 5. Q has four faded unused rows and a new orange q_the; K-transpose is 4 by 5 with four grey cached columns and a new orange k_the; only the last score, softmax, and ctx rows are computed now; V is 5 by 4 with a new v_the. ctx_the continues to W_O, residual, FFN, and the LM head.](kv-cache-images/h4-decode2-full-matrices.png)

**Worked example**, toy numbers rounded to two decimals:

```text
q_the  (1×4)  =  [2.04, -0.82, 1.63, 0.41]     ← the only query this step

K cache (5×4): first four rows are reused; K_the was just appended.
  K_The  [  1.22,   0.82,   0.82,  -0.41]     ← cache
  K_cat  [  0.41,   1.63,   0.00,   0.41]     ← cache
  K_sat  [  0.82,   1.22,   2.04,   0.82]     ← cache
  K_on   [  0.00,   1.00,   0.67,   1.33]     ← cache
  K_the  [  1.63,   0.00,   0.41,   0.41]     ← NEW

Dot products, then divide by √4 = 2:
  q_the · K_The  =  2.04·1.22 + -0.82·0.82 + 1.63·0.82 + 0.41·(-0.41)
                  =  3.00     ÷ 2  =  1.50
  q_the · K_cat  =  2.04·0.41 + -0.82·1.63 + 1.63·0.00 + 0.41·0.41
                  =  -0.33     ÷ 2  =  -0.17
  q_the · K_sat  =  2.04·0.82 + -0.82·1.22 + 1.63·2.04 + 0.41·0.82
                  =  4.33     ÷ 2  =  2.17
  q_the · K_on   =  2.04·0.00 + -0.82·1.00 + 1.63·0.67 + 0.41·1.33
                  =  0.82     ÷ 2  =  0.41
  q_the · K_the  =  2.04·1.63 + -0.82·0.00 + 1.63·0.41 + 0.41·0.41
                  =  4.17     ÷ 2  =  2.08

scores (1×5)  =  [1.50, -0.17, 2.17, 0.41, 2.08]     (already ÷ √d)
softmax       =  [0.19, 0.04, 0.37, 0.06, 0.34]     ← the new attention row; sums to 1

V cache (5×4): first four reused; V_the was just appended.
  V_The  [  1.63,  -0.41,   2.04,  -0.82]     ← cache
  V_cat  [ -0.82,   2.04,  -0.41,   1.63]     ← cache
  V_sat  [  2.04,   0.82,   1.63,   0.41]     ← cache
  V_on   [ -0.33,   2.00,  -0.67,   2.00]     ← cache
  V_the  [  1.63,  -0.82,   2.04,  -0.41]     ← NEW

ctx  =  0.19·V_The + 0.04·V_cat + 0.37·V_sat + 0.06·V_on + 0.34·V_the
     =  [1.57, 0.15, 1.63, 0.04]     (1×4, the new context row)
```

**Then that one ctx row continues through the rest of the block**, just as in decode step 1:

```text
attn_out  =  ctx_the · W_O     (1×4) × (4×4) = (1×4)     [  1.64   0.96   1.65   0.83 ]
h1        =  x_the + attn_out                            [  2.64   0.46   2.15   0.83 ]
n2        =  RMSNorm(h1)                                 [  1.49   0.26   1.22   0.47 ]
ffn       =  SwiGLU(n2)                                  [  0.19   0.39  -0.19   1.42 ]
h2        =  h1 + ffn                                    [  2.83   0.85   1.96   2.25 ]
h_final   =  RMSNorm(h2)         (final norm, last row)  [  1.3496   0.4045   0.9321   1.0706 ]
```

The LM head is again the 4×10 output table from Section 3.6. The logit for a word is the dot product of `h_final` with that word's column. For **`mat`**, the column is `[2.4, -1.8, 0.8, 0.5]`:

```text
logit_mat  =  h_final · W_LM[:, mat]
           =  1.3496×2.4 + 0.4045×-1.8 + 0.9321×0.8 + 1.0706×0.5  =  3.79
```

The other nine logits are the same kind of dot product. Softmax turns them into a distribution over the 10 candidate next-words:

| Word | Logit | Probability |
| --- | ---: | ---: |
| on | 3.11 | 0.190 |
| the | 1.11 | 0.026 |
| **mat** | **3.79** | **0.376** |
| in | 2.99 | 0.169 |
| under | 2.62 | 0.116 |
| down | 2.15 | 0.073 |
| a | 0.54 | 0.015 |
| floor | 0.62 | 0.016 |
| rug | 0.16 | 0.010 |
| dog | 0.20 | 0.010 |

Greedy picks **`mat`** (logit 3.79, probability 0.376), ahead of `on` (3.11) and `in` (2.99). Final text: **The cat sat on the mat**. The cache stands at 5 rows (`mat` has not been fed back in, so it is not in the cache).

Notice what did **not** happen in this step: `The`, `cat`, `sat`, and `on` were not embedded again, not normalized again, not projected again, not pushed through the FFN again, and the K/V rows from earlier steps are bit-for-bit identical to the ones the cache already held. The toy script asserts this.

---

## 7. Summary: sizes, reuse, and cost

The three phases use the **same** projection weights. What changes is only the number of token rows (and, for `Kᵀ`, token columns).

| Phase | W_Q / W_K / W_V | Q | K | Kᵀ | V | scores | A | ctx |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prefill (`The cat sat`) | 4×4 | 3×4 | 3×4 | 4×3 | 3×4 | 3×3 | 3×3 | 3×4 |
| Decode 1 (`on`) | 4×4 | 1×4 (new row only) | 4×4 | 4×4 | 4×4 | 1×4 | 1×4 | 1×4 |
| Decode 2 (`the`) | 4×4 | 1×4 (new row only) | 5×4 | 4×5 | 5×4 | 1×5 | 1×5 | 1×4 |

**The weight matrices are fixed `d_model × d_model` and never grow.** Only the number of token rows in K and V grows (3 → 4 → 5). In decode 1, K and V happen to be 4×4: that is **4 tokens × 4 dims**, a coincidence of this toy, not because `W_Q` is 4×4. Decode 2 makes the difference obvious: K becomes **5×4** and Kᵀ becomes **4×5**, while every W is still 4×4. (Figures h2 and h4 also draw earlier Q / score / ctx rows faded, on paper, so you can see a full matrix; those faded rows are not formed at decode. The table lists what is actually computed or stored.)

**What is computed now, and what is reused**, per decode step, per layer, when the sequence has `t` tokens including the new one:

| Stage | Work for the **new** token | What about the **old** `t-1` tokens? | Verdict |
| --- | --- | --- | --- |
| Embedding lookup | 1 row | not looked up again | **new only** |
| RMSNorm (before attention) | 1 row | not recomputed | **new only** |
| `Q = x·W_Q` | 1 row, used once | not needed (old Qs have no consumer) | **new only, never cached** |
| `K = x·W_K`, `V = x·W_V` | 1 row each, **appended** to cache | **read from cache**; `W_K`/`W_V` are *not* re-applied | **new computed, old reused** |
| `Q·Kᵀ` scores | 1 row of `t` dot products | old rows are not recomputed; they aren't needed | **new row only** (but reads all `t` keys) |
| Scale, mask, softmax | 1 row of length `t` | old rows not recomputed | **new row only** |
| `A·V` | 1 weighted sum over `t` value rows | old tokens' outputs not recomputed | **new row only** (but reads all `t` values) |
| `W_O`, residuals, RMSNorm, FFN | 1 row each | not recomputed | **new only** |
| Hidden states `h` of old tokens | n/a | **not stored at all**: only their K and V are kept | **discarded** |
| Final norm, LM head, sampling | 1 row → one logit per vocab word | not computed | **new only** |
| **K and V of old tokens (all layers)** | n/a | **stored and read back every step** | **reused, and re-read in full** |

One-sentence summary: **all per-token work is done once, for the new token only; the only thing that scales with history is the attention read of the cached K and V.**

**Old Q rows are not cached and never used again. Only K and V are written to the cache.** K and V are looked up by *later* tokens: `K_cat` is used when `cat` is generated *and again* by `sat`, `on`, `the`, and every future token. Q is used exactly once, by the token that produced it. `Q_cat` is the question "what should `cat` look at?"; once `cat`'s attention output is computed, no later token ever asks for it. Caching Q would cost memory and save nothing. That is why there are "KV caches" and never "QKV caches" — the same idea as caching only the build side of a hash join: you keep the table every future probe will hit, not the probe rows that are consumed once.

**Exactly when the cache is updated.** Per layer, per decode step, in this order:

1. The layer receives the new token's hidden row `h` (embedding for layer 1, the previous layer's output for later layers).
2. Norm → project **q, k, v** from that single row.
3. **Append `k` and `v` to that layer's cache** ← *the update.*
4. Attention: `q` against the **whole** cache (old rows + the row you just appended).
5. `W_O`, residual, norm, FFN, residual → hidden row for the next layer.

```python
def decode_step(token_id, kv_cache):          # kv_cache[l] = (K_l, V_l), grows by 1 row per step
    h = embed[token_id]                       # (1, d_model)      <- only the NEW token
    for l, layer in enumerate(layers):
        a = rmsnorm(h, layer.attn_norm)       # (1, d_model)
        q = a @ layer.W_Q                     # (1, d_model)      (RoPE would rotate q and k here)
        k = a @ layer.W_K                     # (1, n_kv*d_head)
        v = a @ layer.W_V                     # (1, n_kv*d_head)
        kv_cache[l].K.append(k)               # <-- CACHE UPDATE: right after k,v exist,
        kv_cache[l].V.append(v)               #     BEFORE attention, in EVERY layer
        K_all, V_all = kv_cache[l].K, kv_cache[l].V   # (t, ...) old rows + the new row
        scores = softmax(q @ K_all.T / sqrt(d_head))  # (1, t): the one new attention row
        ctx = scores @ V_all                  # (1, d_model)
        h = h + ctx @ layer.W_O               # residual 1
        h = h + ffn(rmsnorm(h, layer.ffn_norm))       # residual 2
    logits = rmsnorm(h, final_norm) @ W_lm    # (1, vocab)
    return sample(logits)                     # this token is the NEXT call's token_id
```

Three details people often get wrong:

- **Append before attention.** The new token attends to itself too (look at `K_on` and the 0.30 in the `on` attention row of Section 5). If you attended first and appended after, the token would ignore itself.
- **There is a separate cache in every layer.** Layer 7's K/V come from layer 7's input hidden state, which is different from layer 3's. A 32-layer model appends 32 separate K rows and 32 separate V rows per generated token. (The cache holds *per-layer K and V*; it does **not** hold the hidden states.)
- **K is stored after any RoPE rotation**, so the position is baked in and a cached key is final. Q is rotated by its own current position, then discarded.

The cache is also updated once at the end of **prefill**, but there it is a bulk write: all 3 prompt rows are written at once (the prefill kernel computes K and V for all prompt tokens, then stores them).

**Cost: no cache vs cache.** Counting rows pushed through the layer in our toy:

| Pass | Sequence length `t` | Rows through embed/norm/QKV/FFN: **no cache** | **with cache** | Attention score entries needed: no cache | with cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 3 | 3 | 3 | 6 | 6 |
| Decode 1 | 4 | 4 | **1** | 10 | **4** |
| Decode 2 | 5 | 5 | **1** | 15 | **5** |
| **Total** | | 12 | **5** | 31 | **15** |

![Two line charts. Left: rows pushed through projections and FFN per decode step: no cache is a rising line equal to t, with cache is flat at 1. Right: attention score entries per step: no cache grows like t squared over 2, with cache grows like t.](kv-cache-images/d-recompute-cost-curves.png)

**Without a cache (naive decoding)**, each step re-runs the whole `t`-token sequence from scratch just to read off the last row:

- Projections, norms, FFN: `t` rows × the weights ⇒ **O(t)** rows through every matrix.
- Attention: a full `t × t` score matrix ⇒ **O(t²)** per head, per layer.
- Per step the attention work is therefore **O(t²)** (it dominates at long context), and generating `n` tokens costs **O(n³)** in attention overall (**O(n²)** in projections and FFN).

**With a cache**, each step is one row:

- Projections, norms, FFN: **O(1)** rows (always 1).
- Attention: one row of `t` dot products ⇒ **O(t)** per head, per layer.
- Per step: **O(t)**; generating `n` tokens costs **O(n²)** in attention overall and **O(n)** in projections and FFN.

So the cache turns the per-step cost from quadratic into linear in sequence length. It remains linear (not constant) because the new query must still be compared against every cached key and blended with every cached value.

Database analogy: re-running a full query plan every time one row is appended, versus an incrementally maintained materialized view whose maintenance cost is a single row plus one scan.

**Decode still reads the whole cache: memory-bound.** Attention in decode still **reads all `t` cached K rows and all `t` cached V rows, in every layer, every step.** The cache saves *compute*, not *reads*. Add the weights, which every decode step must also read:

- To produce one token, the GPU must stream **all model weights** (~16 GB for Llama-3-8B in 16-bit) plus **all KV cache rows** from memory. For a single sequence, that is only about **2 FLOPs per weight** (2 bytes each in 16-bit), roughly **1 FLOP per byte read**.
- A modern datacenter GPU needs hundreds of FLOPs per byte to stay busy (an H100 is on the order of ~300 FLOP/byte: roughly 1,000 TFLOPS of dense 16-bit math over roughly 3.35 TB/s of memory bandwidth). One-row decode is far below that, so the math units sit idle waiting on memory. That is **memory-bandwidth-bound**.
- **Prefill is the opposite:** `m = 3` (or 3,000) rows share one read of each weight matrix, so it is matrix × matrix math and typically **compute-bound**.
- Rule of thumb for a single stream: tokens/sec ≈ `memory bandwidth ÷ bytes read per token`. On your M4 Pro (about 273 GB/s) with a 16 GB model that is a ceiling of roughly 17 tokens/s; at 4-bit (~4.5 GB) it is roughly 60 tokens/s. Real numbers come in lower.
- **Why batching helps and the cache does not scale away:** serving many sequences at once lets them *share one read of the weights*, which raises arithmetic intensity. But each sequence has its **own** KV rows, and they are **not shared**, so the KV read grows with `batch × context`. At long contexts and large batches the KV read, not the weights, dominates, and the KV-cache *size* is what limits how many sequences fit. This is the pressure that PagedAttention, GQA, KV quantization, and disaggregated prefill/decode address.

In Oracle terms: the full scan is unavoidable, but the cache makes it a **sequential scan of one table** instead of recomputing the table every time.

---

## 8. KV-cache size math, worked example


Per token, per sequence:

```text
KV bytes per token = 2 × layers × kv_heads × head_dim × bytes_per_element
                     │
                     └── 2 = one K vector + one V vector
total = (bytes per token) × seq_len × batch
```

**Llama-3-8B, fp16/bf16 (2 bytes):** `layers = 32`, `kv_heads = 8` (GQA), `head_dim = 128` (4096 hidden ÷ 32 query heads).

```text
2 × 32 × 8 × 128 × 2 bytes = 131,072 bytes = 128 KiB per token
```

| Context | Batch 1 | Batch 8 | Batch 32 |
| ---: | ---: | ---: | ---: |
| 1,024 | 128 MiB | 1 GiB | 4 GiB |
| 8,192 | 1 GiB | 8 GiB | 32 GiB |
| 32,768 | 4 GiB | 32 GiB | 128 GiB |
| 131,072 (128K) | 16 GiB | 128 GiB | 512 GiB |

![KV-cache size versus context length for Llama-3-8B at batch 1, 8, 32 compared to a flat line for the 15 GiB model weights.](kv-cache-images/e-kv-cache-size-llama3-8b.png)

What to take from this:

- One 8K-token chat costs **1 GiB**, about 1/16 of the weights. A batch of 32 such chats costs **32 GiB**, twice the weights. KV cache, not weights, becomes the main memory consumer under load.
- **GQA matters:** if Llama-3-8B used full multi-head attention (32 KV heads instead of 8), the cache would be **4×** larger (512 KiB per token).
- **Our toy** in the same formula: `2 × 1 layer × 1 head × 4 dims × 2 bytes = 16 bytes` per token, 80 bytes at 5 tokens.
- Halve the bytes with an fp8 KV cache; double the usable context or batch for the same memory.

---

## 9. Next steps: PagedAttention and prefix caching

**What you now know:** the cache is a per-layer, per-sequence, append-only array of K and V rows. **The problem:** each sequence's array grows by one row per step and by an unpredictable total length. Allocating one big contiguous region per request wastes memory (reserved but unused slots, fragmentation).

- **PagedAttention** (vLLM): stop storing a sequence's KV as one contiguous array. Store it in fixed-size **blocks** (e.g., 16 tokens) anywhere in GPU memory and keep a per-sequence **block table** mapping logical position to physical block. The attention kernel follows the table. If you know virtual memory or Oracle's block/extent management, it is the same idea: logical-to-physical mapping removes fragmentation and lets blocks be shared and recycled. Paper: [Kwon et al., arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- **Prefix caching** (vLLM automatic prefix caching; SGLang RadixAttention): because K/V of a token depend only on that token and its predecessors, two requests that start with the same system prompt or document have **identical K/V for the shared prefix**. Hash the blocks, find the longest matching prefix, and skip that part of prefill entirely. It is the same "causal ⇒ immutable ⇒ shareable" argument from Section 4.1, applied *across* requests instead of across decode steps.
- Where to see it in code: Nano-vLLM's `block_manager.py` (block table plus prefix-hash reuse) and `attention.py`.

---

## 10. Glossary, self-check, and sources

**Glossary**

- **Token:** a word piece; the model's unit of input and output.
- **Hidden state / residual stream:** the per-token vector (length `d_model`) carried through layers.
- **Projection matrix:** a learned `(d_in, d_out)` weight matrix applied as `x · W`.
- **Q, K, V:** query, key, value vectors per token (per head).
- **Causal mask:** forbids a token from attending to later tokens.
- **Prefill:** one pass over the whole prompt; fills the cache; compute-bound.
- **Decode:** one token per pass, reading the cache; memory-bound.
- **GQA:** several query heads share one K/V head; shrinks the cache.
- **TTFT / TPOT:** time to first token (mostly prefill) / time per output token (mostly decode).

**Self-check questions** (answers are in the sections above)

1. During decode step 3, how many rows go through `W_Q`? Through `W_K`? How many rows does attention read from the K cache? *(1, 1, 6: `The cat sat on the mat`, counting the new token's own row.)*
2. If you appended after attention instead of before it, what would break? *(The new token would not attend to itself.)*
3. Why is the token you just sampled not yet in the cache? *(Its K/V come from running it as an input, which happens in the next pass.)*
4. Why does a 32-layer model need 32 caches? *(Each layer projects K/V from its own input hidden state.)*
5. For Llama-3-8B, how big is the cache for 16 chats at 4,096 tokens each in fp16? *(128 KiB × 4096 × 16 = 8 GiB.)*

**Hands-on:** run `python kv-cache-images/toy.py` (needs only NumPy) to print every matrix in this document, then change a weight or the prompt and watch the assertions confirm that cached decoding still equals full recompute. Run `kv-cache-images/diagrams.py` (needs matplotlib) to regenerate the figures.

**Sources and further reading**

- Vaswani et al., *Attention Is All You Need* (2017): [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019): [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- Shazeer, *GLU Variants Improve Transformer* (SwiGLU, 2020): [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- Su et al., *RoFormer: Rotary Position Embedding* (2021): [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Ainslie et al., *GQA: Grouped-Query Attention* (2023): [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (2023): [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Nano-vLLM: [github.com/GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)
- Hardware figures (H100 bandwidth/TFLOPS, M4 Pro bandwidth) are rounded vendor numbers for intuition, not benchmarks.

# How a Transformer Runs During Inference — and What the KV Cache Actually Saves

*The short version: skip the matrix arithmetic, see what happens to `"The cat sat"`, and understand the exact moment the KV cache gets written.*

![Transformer block dataflow](kv-cache-images/a-transformer-block-dataflow.png)

## Prefill: `"The cat sat"`

When a prompt arrives, the model doesn't read it word by word. It pushes all three tokens (`The`, `cat`, `sat`) through the layer together in one parallel pass.

**Projection matrices (`W_Q`, `W_K`, `W_V`, `W_O`).** A projection matrix is just a learned linear map that turns a token's vector into a specific role: `W_Q` asks what it's looking for (Query), `W_K` advertises what it offers (Key), `W_V` holds the payload it hands over if matched (Value), and `W_O` maps the result back into the residual stream.

**Normalize first.** Before attention and before the feed-forward block, every token row gets normalized (LayerNorm in older models, RMSNorm in Llama and Qwen) so numbers don't drift or blow up across dozens of layers.

**Compute `Q`, `K`, `V` together.** Multiply the three normed rows by `W_Q`, `W_K`, and `W_V` in one shot. You now have three `Q` rows, three `K` rows, and three `V` rows.

### Prefill: Self-Attention

Each token scores its `Q` against the `K` of every token up to itself (the causal mask hides the future), turns those scores into weights with softmax, and blends the `V` rows into a context vector. At the same time, **all three `K` and `V` rows land in this layer's KV cache**.

![Prefill pipeline (diagram h3)](kv-cache-images/h3-prefill-full-pipeline.png)

**Feed-forward network, then keep one row.** Attention mixes information *across* tokens. The feed-forward network (MLP / SwiGLU) then runs on each token row by itself and adds the second residual, giving `h2` — still three rows (`The`, `cat`, `sat`). To predict the next word, we don't need all three. We slice out the last row, `h2[-1]` (`sat`), turning a `(3, 4)` matrix into a single `(1, 4)` vector. Because causal attention already folded `The` and `cat` into `sat`, that one row carries the whole prompt.

![Selecting the last row of h2 (diagram g)](kv-cache-images/g-select-last-row.png)

**From the last hidden row to `"on"`.** That single `sat` row passes through one final RMSNorm, multiplies against the LM head to score every word in the vocabulary, goes through softmax, and sampling picks `"on"`.

![From the last hidden row to "on" (diagram f)](kv-cache-images/f-lm-head-and-sampling.png)

## The KV Cache: Why It's Safe and What's Inside

![Prefill vs decode timeline (diagram b)](kv-cache-images/b-prefill-vs-decode-timeline.png)

Because of the causal mask, token `j`'s `K` and `V` depend only on tokens `1..j`. Adding token `j+1` can never change them. That makes the KV cache an **append-only log** — old rows are immutable, so you compute them once and reuse them forever.

Right after prefill, our layer's cache holds two `(3, 4)` matrices — one `K` row and one `V` row per prompt token:

```text
K cache after prefill (3x4)       V cache after prefill (3x4)
K_The  [  1.22   0.82   0.82  -0.41 ]   V_The  [  1.63  -0.41   2.04  -0.82 ]
K_cat  [  0.41   1.63   0.00   0.41 ]   V_cat  [ -0.82   2.04  -0.41   1.63 ]
K_sat  [  0.82   1.22   2.04   0.82 ]   V_sat  [  2.04   0.82   1.63   0.41 ]
```

In a real model, every layer keeps its own `K` and `V` tensor of shape `(seq_len, n_kv_heads, head_dim)`, growing along `seq_len` one row per decode step.

**One catch people miss:** `"on"` is **not** in the cache yet. We just sampled it, so it has never run through the model as an input. The cache still has 3 rows (`The`, `cat`, `sat`). Row 4 only gets written when `"on"` comes back in as the input to decode step 1.

---

*Want every matrix multiply worked out by hand for prefill, decode step 1, decode step 2, and Llama-3-8B memory math? Read the full reference: **[How a Transformer Runs During Inference — and Exactly What the KV Cache Saves](LINK_TO_FULL_POST)**.*

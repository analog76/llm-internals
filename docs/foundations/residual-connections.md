# Residual connections in Transformers

A foundations page: why a Transformer keeps a clean copy of its input and only adds a short list of edits. The intuition comes from the [Medium post](https://medium.com/@analog76/residual-connections-in-transformers-6b5e87510dc1).

A residual connection keeps a clean copy of its input. The layer does not rewrite the whole note. It only writes a short list of edits, and those edits are added to the clean copy.

## Why do we need residual connection ?

Picture a note passed down a line of editors.

Without a clean copy, each editor must rewrite the whole note. By the tenth person, the original meaning is gone. When someone at the end says “this is wrong,” that complaint has to travel back through every rewrite. It arrives too faint to help the first editor. That faint complaint is a vanishing gradient.

With a clean copy, two things travel forward: the original note, unchanged, and a short list of edits from this person. The next person receives the original plus those edits. If an editor has nothing useful to add, they add nothing, and the note still arrives intact. A complaint can follow the clean copy backward and reach the early editors at full strength.

*A residual connection*

```mermaid
flowchart LR
    X["Input x"]
    L["Layer<br/>computes F(x)"]
    P(("+"))
    Y["Output<br/>y = x + F(x)"]

    X -->|"Clean copy of input x"| P
    X --> L
    L -->|"Update F(x)"| P
    P --> Y

    classDef io fill:#e8f0fe,stroke:#3b6fb6,color:#1a365d
    classDef layer fill:#ffe8d6,stroke:#e67e22,color:#1a365d
    classDef plus fill:#ffffff,stroke:#1a365d,color:#1a365d
    class X,Y io
    class L layer
    class P plus
```

$$y = x + F(x)$$

*The layer computes an update. A clean copy of the input travels to the addition.*

## What a Transformer does

A Transformer uses this after every major step.

1. Attention reads the sentence and writes a list of edits.
2. Those edits are added to the clean copy. Layer norm then smooths the result.
3. The feed-forward step writes another list of edits.
4. Those edits are added to the new clean copy, and layer norm smooths that too.

This pair of steps is called Add & Norm. Add means “put the edits on the clean copy.” Norm means “smooth the result.” The lists stay the same length, usually 512 numbers per word, because you can only add two lists that match.

*Transformer Block: Residual Connections (Add & Norm)*

```mermaid
flowchart LR
    X(("Input x<br/>d = 512"))
    MHA["Multi-Head Attention<br/>output still d = 512"]
    AN1["Add & Norm<br/>y = LayerNorm(x + Attention(x))"]
    FFN["Feed-Forward Network<br/>d = 512 in and out"]
    AN2["Add & Norm<br/>z = LayerNorm(y + FFN(y))"]
    Z(("Output z<br/>d = 512"))

    X --> MHA
    MHA --> AN1
    X -.->|"skip: x"| AN1
    AN1 --> FFN
    FFN --> AN2
    AN1 -.->|"skip: y"| AN2
    AN2 --> Z

    classDef attn fill:#cfe2f3,stroke:#4a86c8,color:#1a1a1a
    classDef addnorm fill:#d5c6e8,stroke:#8e7cc3,color:#1a1a1a
    classDef ffn fill:#d9ead3,stroke:#6aa84f,color:#1a1a1a
    classDef io fill:#ffffff,stroke:#333333,color:#1a1a1a
    class MHA attn
    class AN1,AN2 addnorm
    class FFN ffn
    class X,Z io
```

$$y = \mathrm{LayerNorm}\bigl(x + \mathrm{Attention}(x)\bigr)$$

$$z = \mathrm{LayerNorm}\bigl(y + \mathrm{FFN}(y)\bigr)$$

## What if residual connection doesn’t exists ?

Without a residual connection, there is no clean copy. Every layer has to rewrite the whole note.

Picture the same line of editors. Each person throws away the page they received and writes a new one from memory. By the tenth editor, the original meaning is blurred. A deep Transformer does the same thing to each word: attention and the feed-forward step replace the word’s numbers instead of adding a small change.

Training then fails in two ways.

- **The meaning gets lost on the way forward.** Early information has no protected path. Later layers never see a faithful copy of the input, so they cannot build on it. They only see a heavily rewritten version.
- **The correction gets lost on the way back.** A complaint about the final result must pass through every rewrite. Each pass multiplies it by small random weights, so it shrinks. By the time it reaches the first layers, it is nearly zero. Those layers stop learning. That is the vanishing gradient.

What you would see in practice:

- A shallow stack of 2 or 4 layers might still train, because the note has not been rewritten many times.
- A deep stack, the kind used in GPT, stalls. The loss stays high or blows up. Adding more layers makes the model worse, not better.
- The early layers barely change, because almost no correction reaches them.

The layer also cannot take the easy option, “change nothing.” With a clean copy, doing nothing is allowed: add an empty list of edits and the original note goes through. Without it, “change nothing” means the layer must perfectly reproduce its input. That is a hard thing to learn, so the network cannot fall back to a safe pass-through.

That is why every Transformer block adds the edits back onto a clean copy. Remove that add, and a deep model cannot keep the original signal or teach its early layers.

## Limitation

The clean copy and the list of edits must be the same length. If a later step needs a different length, the clean copy has to be resized first. Transformers avoid that. They keep one length all the way through the block.

## In one line

A residual connection is a clean copy of the input, kept beside the layer’s edits. The layer only has to say what should change, and a correction can still travel back along that clean copy.

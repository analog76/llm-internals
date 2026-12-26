# Regularization with Gradient descent

A foundations page: how L2 regularization changes the gradient-descent update so weights stay small and the model generalizes. The intuition and every worked example come from the [Medium post](https://medium.com/@analog76/regularization-with-gradient-descent-fbd6aaa4a6e3).

[Please read here the gradient descent — introduction](https://medium.com/@analog76/d38998c7ba41)

Here is the quick recap.

## 1. A quick primer: how a model learns (gradient descent)

A model is a function with adjustable numbers called **weights**. Training means finding the weights that make its predictions as accurate as possible.

**Step 1: measure how wrong the model is.** A **loss function** turns the error into one number. Lower is better.

**Step 2: find which direction is “downhill”.** The **slope** (gradient) tells us how the loss changes if we nudge a weight. In PyTorch, `loss.backward()` computes it for every weight.

**Step 3: take a small step downhill.**

$$w_{\text{new}} = w_{\text{old}} - \underbrace{lr}_{\text{step size}} \times \underbrace{\frac{d\,\text{loss}}{dw}}_{\text{slope}}$$

- **Positive slope:** increasing the weight raises the loss, so we decrease the weight.
- **Negative slope:** increasing the weight lowers the loss, so we increase the weight.
- **lr (learning rate)** controls the step size, typically small, e.g. `1e-3` = 0.001.

**Step 4: repeat** over many batches and **epochs** until the loss stops improving.

Gradient descent is very good at one thing: **making the training loss small.** And that’s exactly where the trouble starts.

## 2. Overfitting and underfitting: the classic problem

Minimizing training loss is not the real goal. The real goal is to do well on **new data the model has never seen**. Two things can go wrong.

### The classic example

Imagine 10 data points that roughly follow a gentle curve, plus a bit of random noise. We try three models:

| Model | What it does | Training error | Error on new data |
|---|---|---|---|
| **Straight line** | Too simple, misses the curve | High | High → **Underfitting** |
| **Smooth curve** | Captures the real trend | Low | Low → ✅ **Good fit** |
| **Wiggly high-degree polynomial** | Passes through every single point, noise included | ~Zero | High → **Overfitting** |

> 🎓 **Student analogy:**
>
> **Underfitter:** the underfitter didn’t study enough and fails both the practice test and the real exam.
>
> **Overfitter:** The overfitter **memorized the answer key** to the practice test, so they score 100% on practice but fail the real exam because the questions are slightly different.
>
> **Good fitter:** The good student learned the **concepts**.

### Why does underfitting happen?

- The model is **too simple** for the problem (e.g. a straight line for curved data).
- **Not trained long enough:** too few epochs, or a learning rate that’s too small.
- **Too much regularization:** weights are forced so small that the model can’t express the pattern.
- **Missing useful features:** the input doesn’t contain the information needed.

### Why does overfitting happen?

- The model is **too complex / too flexible** for the amount of data (many parameters, few examples).
- **Too little training data**, so noise looks like a pattern.
- **Trained too long:** after learning the real pattern, it starts memorizing the noise.
- **Noisy data:** random errors get learned as if they were real.
- A common fingerprint: **some weights grow very large** as the model bends itself to hit every point.

### How do we spot them?

Watch training loss and **validation loss** (loss on held-out data) after every epoch:

| Training loss | Validation loss | Diagnosis |
|---|---|---|
| High | High | **Underfitting** |
| Low | Low | ✅ **Good fit** |
| Low and still falling | **Rising** | ⚠️ **Overfitting** |

### How do we fix them?

| Fix underfitting | Fix overfitting |
|---|---|
| Use a bigger / more expressive model | Get **more training data** |
| Train longer (more epochs) | **Early stopping:** stop when validation loss stops improving |
| Tune the learning rate | **Data augmentation** (e.g. flips/crops for images) |
| Add better features | Use a simpler / smaller model |
| **Reduce** regularization | **Add regularization:** L2, L1, Dropout ← *this post* |

More data isn’t always available, and a smaller model may lose accuracy. **Regularization** is the tool that lets you keep a powerful model while stopping it from memorizing. That’s why it’s used in almost every modern neural network.

## 3. Why regularization is the answer

Recall the fingerprint of overfitting: **large weights.** The model leans too hard on a few features to fit every little bump in the training data.

Plain gradient descent has no reason to stop that. It only cares about training loss. So we change **what it’s minimizing**: fit the data **and** keep the weights small. That’s regularization.

## 4. What is regularization?

**Regularization** is any technique that discourages a model from becoming too complex, so it **generalizes** better to unseen data.

The most common form adds a **penalty** to the loss:

$$\text{total loss} = \underbrace{\text{data loss}}_{\text{how wrong the predictions are}} + \underbrace{\lambda \times \text{penalty}}_{\text{how complex the model is}}$$

- **λ (lambda)** controls the strength. λ = 0 means no regularization; a large λ means very strong regularization.
- λ is a **hyperparameter**: you choose it by checking performance on a **validation set**.

Popular regularizers: **L2 (Ridge)**, **L1 (Lasso)** and **Dropout**. This post covers **L2**.

## 5. Ridge “regression” or “regularization”? Getting the names right

These terms are mixed up all the time. Here’s the standard usage:

| Term | What it means | When to use it |
|---|---|---|
| **L2 regularization** | The **technique:** add $\lambda\cdot\Sigma w^2$ to the loss | ✅ The general, standard name |
| **Ridge regression** | **Linear regression** + L2 regularization | Only when the model *is* linear regression |
| **Weight decay** | The name in deep learning (PyTorch's `weight_decay=`) | Neural networks and optimizers |

**Regression** is a *task* (predicting a number). **Regularization** is a *tool* you can add to almost any model. “Ridge regression” is just the historical name for the combination of the two.

👉 **Say “L2 regularization”** in general, “ridge regression” only for linear regression, and “weight decay” when talking about PyTorch optimizers.

## 6. The L2 penalty

L2 penalizes the **sum of squared weights**:

$$\text{total loss} = \text{data loss} + \lambda \sum_i w_i^2$$

Squaring means **big weights are punished much more than small ones**: a weight of 10 costs 100, while a weight of 1 costs only 1. So the model is strongly pushed away from relying on a few huge weights.

## 7. Back to plain gradient descent: what is missing?

The update rule from section 1:

$$w_{\text{new}} = w_{\text{old}} - lr \times \underbrace{\frac{d\,\text{loss}}{dw}}_{\text{data slope (from backward)}}$$

**The problem:** this rule only cares about fitting the training data. If making a weight huge reduces training loss, even by fitting noise, gradient descent happily does it. Nothing pulls the weights back.

## 8. The total slope with L2

Take the derivative of the new total loss. The derivative of λw² is 2λw, so the slope now has **two parts**:

$$\text{total slope} = \underbrace{\frac{d\,\text{loss}}{dw}}_{\text{data slope (from backward)}} + \underbrace{2\lambda w}_{\text{L2 slope}}$$

- The **data slope** says “move to fit the data better.”
- The **L2 slope** says “move toward zero,” and it’s **proportional to the weight itself**, so the bigger the weight, the harder the pull.

## 9. The improved update rule

Plug the total slope into gradient descent:

$$w_{\text{new}} = w_{\text{old}} - lr \times \Big(\underbrace{\frac{d\,\text{loss}}{dw}}_{\text{data slope}} + \underbrace{2\lambda w_{\text{old}}}_{\text{L2 slope}}\Big)$$

Rearranged, it shows why it's called **weight decay**:

$$w_{\text{new}} = \underbrace{(1 - 2\cdot lr\cdot\lambda)\, w_{\text{old}}}_{\text{shrink the weight first}} \;-\; \underbrace{lr \times \frac{d\,\text{loss}}{dw}}_{\text{then the normal update}}$$

Every step, the weight is first **multiplied by a number slightly less than 1** (it decays), and then the normal gradient step is applied.

## 10. A worked example with numbers

Let **w = 7**, **lr = 0.1**, **λ = 0.5**, and suppose `backward()` gives a **data slope of 4**.

**Without L2:**

$$w_{\text{new}} = 7 - 0.1 \times \underbrace{4}_{\text{data}} = 6.6$$

**With L2:**

$$w_{\text{new}} = 7 - 0.1 \times \big(\underbrace{4}_{\text{data}} + \underbrace{2 \times 0.5 \times 7}_{=\,7}\big) = 7 - 0.1 \times 11 = 5.9$$

L2 pulled the weight down an **extra 0.7**. That’s exactly the decay factor at work: 2 × 0.1 × 0.5 = 0.1, and 10% of 7 = 0.7.

**GD vs GD + L2 on five weights** (same lr = 0.1, λ = 0.5, and the same data slope of 4 for each, to keep it simple):

| Weight | GD only | GD + L2 | Extra pulled by L2 |
|---|---|---|---|
| 7 | 6.6 | **5.9** | 0.7 |
| 6 | 5.6 | **5.0** | 0.6 |
| 3 | 2.6 | **2.3** | 0.3 |
| 1 | 0.6 | **0.5** | 0.1 |
| 5 | 4.6 | **4.1** | 0.5 |

- **GD only:** $w - 0.1 \times 4$
- **GD + L2:** $w - 0.1 \times (4 + 2 \times 0.5 \times w) = 0.9w - 0.4$

Two things to notice:

1. **Big weights lose the most:** L2 targets exactly the weights that cause overfitting.
2. **No weight ever reaches exactly zero:** multiplying by 0.9 only gets you closer. (That’s the key difference from L1, which can set weights to exactly zero.)

## 11. L2 in PyTorch

You don’t write the penalty by hand. Pass `weight_decay` to the optimizer:

```python
import torch
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.01)

for x, y in train_loader:
    optimizer.zero_grad()
    loss = loss_fn(model(x), y) # data loss only
    loss.backward() # computes the data slope
    optimizer.step() # adds the weight-decay slope, then updates
```

> 📝 **Two practical notes**
>
> - PyTorch’s `weight_decay=wd` adds `wd × w` to the gradient, which matches the formula above with `wd = 2λ`. Same idea, the constant just absorbs the 2.
> - With Adam, prefer `torch.optim.AdamW`, which applies weight decay the "decoupled" way and generally works better than `Adam(weight_decay=...)`.

## 12. How to choose λ

Use the **validation set**, never the test set:

1. Try a few values on a log scale, e.g. `1e-2`, `1e-3`, `1e-4` (0.01, 0.001, 0.0001).
2. Train with each and compare **validation loss**.
3. Pick the best, then evaluate **once** on the test set.

- λ too small: little effect, so overfitting remains.
- λ too large: weights are crushed toward zero, so the model **underfits**.

*Next in this series: **L1 regularization (Lasso)**, and why it can switch features off completely.*

---

*Source: [Regularization with Gradient descent](https://medium.com/@analog76/regularization-with-gradient-descent-fbd6aaa4a6e3) by Anandha L Ranganathan, 1 November 2026. Tables and formulas that were images in the Medium post have been rebuilt as Markdown and LaTeX. Arithmetic in the worked examples was checked in Python.*

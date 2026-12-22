# Scaling

## What scaling means

Scaling is the study of how a model gets better as you add more of three things: parameters, training data and compute. Compute is roughly parameters times training tokens. For many years, loss has fallen in a smooth, predictable way as these grow. These patterns are called scaling laws.

Scaling laws are useful because large runs are expensive. You train many small models, fit a curve to their results, and use the curve to predict what a larger model will do. This lets you choose the size of a big run before you pay for it.

## Key ideas

- **Power laws.** Loss falls roughly as a power of model size or data size. On a log-log plot, this looks like a straight line.
- **Compute-optimal training.** For a fixed compute budget, there is a best balance between model size and data. The Chinchilla paper found that many earlier models were too large for the data they were trained on. Later work explained why earlier studies reached different answers.
- **Training past the optimum.** Many models are trained on far more data than the compute-optimal amount. This costs more training compute, but it gives a smaller model that is cheaper to run.
- **Hyperparameter transfer.** The best learning rate often changes with model size. Methods such as µP (maximal update parametrization) aim to let you tune a small model and reuse its settings on a large one.
- **Parallelism.** Large models do not fit on one GPU. Training them means splitting the work across many GPUs, which is a field of its own.

## A worked example: counting compute

A common estimate for training compute is:

**compute ≈ 6 × parameters × training tokens**

The 6 comes from the work done for each parameter and each token: about 2 operations in the forward pass and about 4 in the backward pass. The result is measured in FLOPs (floating point operations).

Take the Shakespeare baseline from the [architectures exercise](architectures.md#exercise-1-beginner-deep-or-wide):

- Parameters: 10.65 million.
- Tokens: 5,000 steps × 16,384 tokens per step = 81.9 million tokens.
- Compute: 6 × 10.65 million × 81.9 million ≈ 5.2 × 10¹⁵ FLOPs.

Now compare with the Chinchilla rule of thumb of about 20 tokens per parameter. For 10.65 million parameters, that is about 213 million tokens. But the Shakespeare training set has only about 1 million tokens. So the baseline reads the same text about 82 times. That is why its validation loss starts to rise after step 1,750: the model runs out of new text and starts to memorise.

The same formula shows why large models are expensive. A 1 billion parameter model trained on 20 billion tokens needs 6 × 10⁹ × 2 × 10¹⁰ = 1.2 × 10²⁰ FLOPs. The [hardware page](hardware.md) turns that into GPU time.

## Common mistakes

- **Fitting a line to too few points.** Four points can look straight by chance. Use more sizes if you can.
- **Using one learning rate for every size.** The best learning rate usually changes with size. A fixed one can bend your curve.
- **Counting parameters differently.** Some papers leave out the embedding parameters. Say which count you use.
- **Mixing up overfitting and scaling.** If your largest model overfits a small dataset, its point measures the data limit, not the model.
- **Extrapolating too far.** A line fitted from 1 million to 10 million parameters says little about 10 billion.

## Resources

All links and licenses were checked on 22 December 2026.

### Model suites and code

| Resource | License | Why it is useful |
|---|---|---|
| [EleutherAI/pythia](https://github.com/EleutherAI/pythia) | Apache-2.0 | Models from 14M to 12B parameters, trained on the same data in the same order, each with 154 checkpoints. |
| [allenai/olmicro](https://github.com/allenai/olmicro) | Code and models: Apache-2.0. Data: ODC-By | Five models from 275M to 2.7B, with every checkpoint and the code and public data to reproduce pretraining. |
| [microsoft/mup](https://github.com/microsoft/mup) | MIT | A package for µP, with a "coord check" to test that you set it up correctly. The repository is archived but still readable. |
| [How To Scale Your Model](https://jax-ml.github.io/scaling-book/) | MIT ([repository](https://github.com/jax-ml/scaling-book)) | A short online book on how large models are split across many chips during training. |
| [huggingface/picotron](https://github.com/huggingface/picotron) | Apache-2.0 | Minimal, readable code for the main kinds of parallel training, made for learning. |

### Papers

| Resource | License | Why it is useful |
|---|---|---|
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020) | arXiv non-exclusive license (free to read, not openly licensed) | The first large study of how loss scales with model size, data and compute. |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022) | arXiv non-exclusive license (free to read, not openly licensed) | The "Chinchilla" paper, which found a new best balance of model size and data. |
| [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) (2024) | CC BY 4.0 | Explains why the two papers above disagree, and shows how small setup choices change scaling results. |
| [Pythia](https://arxiv.org/abs/2304.01373) (2023) | CC BY-SA 4.0 | Describes the Pythia suite and how to use it to study training. |
| [Tensor Programs V](https://arxiv.org/abs/2203.03466) (2022) | arXiv non-exclusive license (free to read, not openly licensed) | The paper behind µP and tuning hyperparameters on small models. |

## Exercises

### Exercise 1 (beginner): fit your own scaling curve

**Goal:** train four small models of different widths, plot their loss against their size, and fit a line.

**What you need:** one consumer GPU and Python. Set up nanoGPT and the Shakespeare data as in [architectures exercise 1](architectures.md#exercise-1-beginner-deep-or-wide).

Train four models with 4 layers and growing width. Keep everything else the same:

```
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --n_layer=4 --n_head=4 --n_embd=64 --out_dir=out-w64
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --n_layer=4 --n_head=4 --n_embd=128 --out_dir=out-w128
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --n_layer=4 --n_head=4 --n_embd=256 --out_dir=out-w256
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --n_layer=4 --n_head=4 --n_embd=384 --out_dir=out-w384
```

If `torch.compile` fails, add `--compile=False` to each command. On Windows it usually fails, because the Triton compiler it needs is not available there.

For each run, write down the parameter count that nanoGPT prints at the start and the best validation loss. Plot log(loss) against log(parameters), and fit a straight line, for example with `numpy.polyfit`.

**Questions to answer:**

1. Do your points lie close to a straight line?
2. Use the line to predict the loss of a model with width 512. Train it and check the prediction.
3. The Shakespeare data is only about 1 MB. Does the largest model start to overfit, with validation loss rising while training loss keeps falling? What does this tell you about data limits?

**A note on limits:** this exercise is far too small for real scaling laws. It teaches the method. Real studies use many more sizes, more data and a tuned learning rate for each size.

### Exercise 2 (beginner): scaling in real models

**Goal:** measure loss across real models of different sizes, and across one model's training, without training anything.

The Pythia models were all trained on the same data in the same order, and each has checkpoints from throughout training. This lets you see scaling in real models with only a GPU and some downloads.

**What you need:** one consumer GPU and about 4.5 GB of downloads. The text is nanoGPT's Shakespeare file (`data/shakespeare_char/input.txt`, from architectures exercise 1).

```
pip install torch transformers
```

Save this as `pythia.py` next to `input.txt` and run `python pythia.py`:

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

text = open("input.txt", encoding="utf-8").read()  # nanoGPT's Shakespeare file
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
ids = tok(text, return_tensors="pt").input_ids[0, : 8 * 2048].view(8, 2048).to("cuda")
n_bytes = len(tok.decode(ids.flatten()).encode("utf-8"))

def evaluate(size, step):
    name = f"EleutherAI/pythia-{size}"
    model = AutoModelForCausalLM.from_pretrained(name, revision=f"step{step}").to("cuda").eval()
    with torch.no_grad():
        loss = sum(model(row[None], labels=row[None]).loss.item() for row in ids) / len(ids)
    bpb = loss * ids[:, 1:].numel() / n_bytes / math.log(2)  # bits per byte
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{size:5} {params:6.0f}M params  step {step:6}  loss {loss:.3f}  bits/byte {bpb:.3f}")

for size in ("70m", "160m", "410m"):   # sizes, all fully trained
    evaluate(size, 143000)
for step in (1000, 8000, 33000):        # one size, earlier checkpoints
    evaluate("160m", step)
```

When we ran it, the models scored:

| Model | Step | Loss | Bits per byte |
|---|---|---|---|
| Pythia-70M | 143,000 (final) | 3.976 | 1.747 |
| Pythia-160M | 143,000 (final) | 3.631 | 1.596 |
| Pythia-410M | 143,000 (final) | 3.233 | 1.421 |
| Pythia-160M | 1,000 | 4.532 | 1.991 |
| Pythia-160M | 8,000 | 3.742 | 1.644 |
| Pythia-160M | 33,000 | 3.628 | 1.594 |

Each larger model is clearly better. The 160M model's loss had almost stopped improving on this text by step 33,000.

**Questions to answer:**

1. Plot log(loss) against log(parameters) for the three sizes. Is it close to a straight line?
2. How much of the final improvement had the 160M model made by step 8,000?
3. Pythia was trained on the Pile, which includes books. Could some of this Shakespeare text be in its training data? How would that change what you measured?
4. Compare the bits per byte with your Shakespeare model from architectures exercise 1. Why can you compare bits per byte across these models, but not their loss?

### Exercise 3 (advanced): tune a small model, reuse its settings

**Goal:** test whether the best learning rate stays the same as a model gets wider.

1. Take two widths from exercise 1, such as 128 and 384.
2. For each width, sweep the learning rate as in [optimizers exercise 1](optimizers.md#exercise-1-beginner-find-a-good-learning-rate).
3. Is the best learning rate the same for both? With nanoGPT's default setup, it usually is not.
4. Read the [µP repository](https://github.com/microsoft/mup) and its "coord check". Try applying µP to nanoGPT, then repeat the sweep. Does the best learning rate now stay closer?

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Measures what happens when you run out of unique data and repeat it. |
| [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Adds the cost of running the model to the scaling laws, which favours smaller models trained for longer. |
| [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) (2024) | CC BY 4.0 | Shows that scaling laws still work for models trained past the compute-optimal point. |
| [A Spectral Condition for Feature Learning](https://arxiv.org/abs/2310.17813) (2023) | CC BY 4.0 | A simpler explanation of how to scale settings with width, related to µP. |
| [OLMo 2](https://arxiv.org/abs/2501.00656) (2024) | CC BY 4.0 | A fully open model family, with training logs and checkpoints, and a detailed account of keeping training stable. |
| [PaLM](https://arxiv.org/abs/2204.02311) (2022) | CC BY 4.0 | Introduced the "model FLOPs utilisation" measure used on the hardware page, and describes training across thousands of chips. |
| [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Apache-2.0 | A long, illustrated guide to training across many GPUs, with experiments. |
| [Epoch AI: data on AI models](https://epoch.ai/data/ai-models) | CC BY 4.0 | A database of published models with their sizes, training data and compute. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

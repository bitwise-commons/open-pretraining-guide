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

## First exercise: fit your own scaling curve

**Goal:** train four small models of different widths, plot their loss against their size, and fit a line.

**What you need:** one consumer GPU and Python. Set up nanoGPT and the Shakespeare data as in the [architectures exercise](architectures.md#first-exercise-deep-or-wide).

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

**Next step:** nanoGPT uses the same learning rate for every width. Repeat the exercise with the learning rate tuned for each width, as in the [optimizers exercise](optimizers.md#first-exercise-find-a-good-learning-rate), and see whether your line changes.

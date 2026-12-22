# Optimizers

## What an optimizer does

Training adjusts the model's weights a little at a time. After each batch of text, the model measures how wrong its guesses were (the loss), and it computes a gradient: the direction that would reduce the loss. The optimizer decides how far to move each weight in that direction.

The simplest optimizer, stochastic gradient descent, moves every weight by the gradient times a fixed step size. Modern optimizers are smarter. They remember past gradients and give each weight its own step size.

## The optimizers you will meet

- **Adam** keeps a running average of each weight's gradient (momentum) and of its squared gradient. It uses these to scale each step.
- **AdamW** is Adam with "decoupled" weight decay, which gently pulls weights towards zero. It has been the default for LLM pretraining for years.
- **Muon** treats each weight matrix as a whole, not as separate numbers. It is used for the hidden layers, while AdamW still handles embeddings and the output layer. Several speed records for small GPTs use it.

## The settings that matter most

- **Learning rate.** The size of each step. Too high and training becomes unstable. Too low and it is slow. This is the first setting to tune.
- **Schedule.** The learning rate usually rises during a short warmup, then falls. A common choice is a cosine curve. Another is a constant rate followed by a short "cooldown" at the end.
- **Batch size.** How much text goes into each step. Larger batches give smoother gradients, but each step costs more.
- **Weight decay and gradient clipping.** Small settings that help keep training stable.

When you compare optimizers, tune each one fairly. A new optimizer can look better simply because its settings were tuned more carefully.

## Resources

All links and licenses were checked on 22 December 2026.

### Code and guides

| Resource | License | Why it is useful |
|---|---|---|
| [PyTorch AdamW documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) | BSD-style ([PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE)) | Shows the exact algorithm, step by step, that most training code runs. |
| [KellerJordan/Muon](https://github.com/KellerJordan/Muon) | MIT | A Muon implementation with clear instructions on which weights should use it. |
| [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | MIT | A speedrun of small GPT training, with logs showing how much each optimizer change helped. |
| [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) | CC BY 4.0 | A practical, step-by-step method for tuning learning rate, batch size and other settings. |

### Papers

| Resource | License | Why it is useful |
|---|---|---|
| [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (2014) | arXiv non-exclusive license (free to read, not openly licensed) | The original Adam paper. |
| [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (2017) | arXiv non-exclusive license (free to read, not openly licensed) | Introduces AdamW and explains why its weight decay works better. |
| [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025), with [code](https://github.com/MoonshotAI/Moonlight) | Paper: CC BY-NC-ND 4.0. Code: MIT | Describes the changes needed to use Muon for larger models. |
| [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046) (2025) | CC BY 4.0 | Compares ten optimizers with fair tuning, and finds that claimed speedups shrink at larger sizes. |
| [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) (2024) | CC BY-SA 4.0 | Shows that a constant learning rate with a cooldown works as well as a cosine schedule, and is easier to reuse. |

## First exercise: find a good learning rate

**Goal:** see how the learning rate and schedule change training, using a small GPT.

**What you need:** one consumer GPU and Python. Set up nanoGPT and the Shakespeare data as in the [architectures exercise](architectures.md#first-exercise-deep-or-wide).

Train with three learning rates. Each run is shortened to 2,000 steps to save time:

```
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --learning_rate=3e-4 --min_lr=3e-5 --out_dir=out-lr3e-4
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --learning_rate=1e-3 --min_lr=1e-4 --out_dir=out-lr1e-3
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --learning_rate=3e-3 --min_lr=3e-4 --out_dir=out-lr3e-3
```

Then repeat the best run with a constant learning rate, with no decay:

```
python train.py config/train_shakespeare_char.py --max_iters=2000 --decay_lr=False --learning_rate=1e-3 --out_dir=out-constant
```

If `torch.compile` fails, add `--compile=False` to each command. On Windows it usually fails, because the Triton compiler it needs is not available there.

**Questions to answer:**

1. nanoGPT prints the validation loss every 250 steps. Which learning rate gave the lowest final loss?
2. Did the highest learning rate make the loss jump around or stop falling?
3. How much did the decay schedule help, compared with a constant learning rate?

**Next step:** follow the [Muon README](https://github.com/KellerJordan/Muon) to use Muon for the hidden weight matrices in nanoGPT's `configure_optimizers`, and keep AdamW for the rest. Tune Muon's learning rate separately before you compare it with AdamW.

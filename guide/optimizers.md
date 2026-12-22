# Optimizers

## What an optimizer does

Training adjusts the model's weights a little at a time. After each batch of text, the model measures how wrong its guesses were (the loss), and it computes a gradient: the direction that would reduce the loss. The optimizer decides how far to move each weight in that direction.

The simplest optimizer, stochastic gradient descent, moves every weight by the gradient times a fixed step size. Modern optimizers are smarter. They remember past gradients and give each weight its own step size.

## The optimizers you will meet

- **Adam** keeps a running average of each weight's gradient (momentum) and of its squared gradient. It uses these to scale each step.
- **AdamW** is Adam with "decoupled" weight decay, which gently pulls weights towards zero. It has been the default for LLM pretraining for years.
- **Muon** treats each weight matrix as a whole, not as separate numbers. It is used for the hidden layers, while AdamW still handles embeddings and the output layer. Several speed records for small GPTs use it.

## How Adam works, in plain terms

Imagine walking downhill in fog. You can only feel the slope under your feet, and the ground is bumpy.

- **Momentum** means you keep moving in the direction you have been going, so one bump does not throw you off course. Adam keeps a running average of recent gradients for this.
- **Per-weight step sizes** mean you take small steps where the ground changes a lot, and bigger steps where it is smooth. Adam keeps a running average of each gradient's square, and divides each step by its square root.

The two "beta" settings (`beta1` and `beta2`) control how long these running averages remember. Values close to 1 mean a longer memory.

## The settings that matter most

- **Learning rate.** The size of each step. Too high and training becomes unstable. Too low and it is slow. This is the first setting to tune.
- **Schedule.** The learning rate usually rises during a short warmup, then falls. A common choice is a cosine curve. Another is a constant rate followed by a short "cooldown" at the end.
- **Batch size.** How much text goes into each step. Larger batches give smoother gradients, but each step costs more.
- **Weight decay and gradient clipping.** Small settings that help keep training stable. Gradient clipping limits how big one step can be, so one bad batch cannot wreck the model.

When you compare optimizers, tune each one fairly. A new optimizer can look better simply because its settings were tuned more carefully.

## A worked example: one learning-rate schedule

nanoGPT's Shakespeare setup uses a peak learning rate of 0.001, a warmup of 100 steps, then a cosine decay to 0.0001 at step 5,000. This is what its `get_lr` function returns:

| Step | Learning rate | What is happening |
|---|---|---|
| 0 | 0.00001 | Warmup starts very small |
| 50 | 0.000505 | Halfway through warmup |
| 100 | 0.001 | Peak |
| 1,000 | 0.000927 | Cosine decay begins slowly |
| 2,550 | 0.00055 | Halfway through the decay |
| 4,000 | 0.000189 | Falling faster |
| 5,000 | 0.0001 | Minimum, one tenth of the peak |

Why warm up? At the start, the weights are random and Adam's running averages are empty, so the first gradients are unreliable. Small first steps stop the model from jumping somewhere bad. Why decay? Near the end, smaller steps let the model settle into a low point instead of bouncing around it.

## A worked example: optimizer memory

Adam stores two extra numbers for every weight: the two running averages. Count the memory for the 10.65 million parameter model in the [architectures exercise](architectures.md), in 32-bit floats (4 bytes each):

| What | Bytes per parameter | Total |
|---|---|---|
| Weights | 4 | 43 MB |
| Gradients | 4 | 43 MB |
| Adam's two running averages | 8 | 85 MB |
| **Total** | **16** | **170 MB** |

That is small. But the same 16 bytes per parameter means a 1 billion parameter model needs 16 GB before counting anything else, which is more than most consumer GPUs have. This is one reason memory-saving optimizers and mixed precision matter.

## Common mistakes

- **Comparing optimizers with one learning rate.** Each optimizer has its own best learning rate. Sweep it for each one.
- **Forgetting warmup.** Without it, training is often unstable in the first few hundred steps, especially for larger models.
- **Changing the number of steps without changing the schedule.** In nanoGPT, if you change `--max_iters`, also change `--lr_decay_iters`, or the learning rate will not finish decaying.
- **Applying weight decay to everything.** Many setups skip weight decay for normalisation weights and biases. nanoGPT applies it only to weights with two or more dimensions.
- **Reading too much into the first few hundred steps.** An optimizer that is faster early is not always better at the end.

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

## Exercises

All three exercises use nanoGPT and the Shakespeare data. Set them up as in [architectures exercise 1](architectures.md#exercise-1-beginner-deep-or-wide). If `torch.compile` fails, add `--compile=False` to each command. On Windows it usually fails, because the Triton compiler it needs is not available there.

### Exercise 1 (beginner): find a good learning rate

**Goal:** see how the learning rate and schedule change training.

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

**Questions to answer:**

1. nanoGPT prints the validation loss every 250 steps. Which learning rate gave the lowest final loss?
2. Did the highest learning rate make the loss jump around or stop falling?
3. How much did the decay schedule help, compared with a constant learning rate?

### Exercise 2 (intermediate): try Muon

**Goal:** use Muon for the hidden weight matrices, keep AdamW for the rest, and compare with AdamW alone.

```
pip install git+https://github.com/KellerJordan/Muon
```

In nanoGPT's `model.py`, replace the whole `configure_optimizers` method of the `GPT` class with this:

```python
    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        from muon import SingleDeviceMuonWithAuxAdam
        # Muon for the 2D weight matrices inside the transformer blocks
        hidden = [p for n, p in self.named_parameters() if n.startswith("transformer.h.") and p.dim() >= 2]
        # AdamW for everything else: embeddings, output layer, norms
        other = [p for n, p in self.named_parameters() if not (n.startswith("transformer.h.") and p.dim() >= 2)]
        optimizer = SingleDeviceMuonWithAuxAdam([
            dict(params=hidden, use_muon=True, lr=0.02, weight_decay=0.01),
            dict(params=other, use_muon=False, lr=learning_rate, betas=betas, weight_decay=0.0),
        ])
        for group in optimizer.param_groups:
            group["peak_lr"] = group["lr"]  # each group keeps its own learning rate
        return optimizer
```

nanoGPT's `train.py` sets every group to the same learning rate at each step. Muon needs a much larger learning rate than AdamW, so change this line in `train.py`:

```python
        param_group['lr'] = lr
```

to this, which scales each group's own peak by the schedule:

```python
        param_group['lr'] = lr * param_group.get('peak_lr', learning_rate) / learning_rate
```

Train for 2,000 steps, and compare with the AdamW run at the same settings from exercise 1:

```
python train.py config/train_shakespeare_char.py --max_iters=2000 --lr_decay_iters=2000 --learning_rate=1e-3 --min_lr=1e-4 --out_dir=out-muon
```

When we ran both for 2,000 steps on an RTX 4070 Laptop GPU, these were the validation losses:

| Step | AdamW | Muon |
|---|---|---|
| 250 | 2.083 | 1.781 |
| 500 | 1.741 | 1.577 |
| 1,000 | 1.515 | 1.477 |
| 2,000 | 1.457 | 1.448 |

Muon was well ahead early, and slightly ahead at the end. Each Muon step took about 105 ms, against about 78 ms for AdamW, so over the full run AdamW was faster in wall-clock time (5 minutes against 7). We did not tune Muon's learning rate, so treat this as one data point.

**Questions to answer:**

1. Compare the validation loss at steps 250, 500 and 1,000. Is Muon ahead early, late or both?
2. Try Muon learning rates of 0.01 and 0.04. Is 0.02 a good choice here?
3. Does Muon make each step slower? By how much?

### Exercise 3 (advanced): warmup, stable, decay

**Goal:** replace the cosine schedule with a "warmup, stable, decay" (WSD) schedule, and test the claim that it works as well.

A WSD schedule warms up, holds the learning rate constant for most of training, then decays quickly over the last 10 to 20% of steps. Its advantage is that you can stop the stable phase at any point and run a short decay, so one long run gives you several finished models.

1. In nanoGPT's `train.py`, rewrite `get_lr` so that it holds `learning_rate` constant after warmup, then decays linearly to `min_lr` over the last 20% of `max_iters`.
2. Train for 2,000 steps and compare with the cosine run from exercise 1.
3. Now save a checkpoint at step 1,000 of the stable phase, and run a decay from there for 200 steps. How close does it get to a full 2,000-step run?

The MiniCPM and "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations" papers describe this schedule.

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [MiniCPM](https://arxiv.org/abs/2404.06395) (2024) | CC BY 4.0 | Introduces the warmup, stable, decay (WSD) schedule, and studies it on small models. |
| [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) (2018) | arXiv non-exclusive license (free to read, not openly licensed) | Explains how to choose a batch size, using the "gradient noise scale". |
| [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Introduces the Lion optimizer, found by an automated search. |
| [Shampoo](https://arxiv.org/abs/1802.09568) (2018) | arXiv non-exclusive license (free to read, not openly licensed) | An optimizer that, like Muon, treats weight matrices as a whole. |
| [SOAP: Improving and Stabilizing Shampoo using Adam](https://arxiv.org/abs/2409.11321) (2024) | arXiv non-exclusive license (free to read, not openly licensed) | Links Shampoo and Adam, and makes Shampoo easier to use. |
| [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Shows how to reproduce large-model training problems with small models, so you can study them cheaply. |
| [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017) | arXiv non-exclusive license (free to read, not openly licensed) | Explains how to train with 16-bit numbers without losing accuracy. |
| [A Spectral Condition for Feature Learning](https://arxiv.org/abs/2310.17813) (2023) | CC BY 4.0 | Explains how to scale step sizes as models get wider. Useful background for Muon. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

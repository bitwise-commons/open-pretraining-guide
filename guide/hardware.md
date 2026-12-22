# Hardware, cost and training in practice

## What limits you

On one GPU, two things limit what you can train:

- **Memory.** The model, its gradients, the optimizer's state and the in-between results (activations) must all fit in the GPU's memory. Running out of memory is the most common error.
- **Speed.** How many operations per second the GPU can do, and how much of that your code actually uses.

## Where memory goes

| What | Size |
|---|---|
| Weights | One number per parameter |
| Gradients | One number per parameter |
| Optimizer state | Two numbers per parameter for Adam (see the [optimizers page](optimizers.md#a-worked-example-optimizer-memory)) |
| Activations | Grows with batch size, sequence length, width and number of layers |

Weights, gradients and optimizer state depend only on the model size. Activations depend on how much text you put through at once, so they are the easiest part to shrink.

## Ways to fit a bigger model or batch

- **Mixed precision.** Do most of the maths in 16-bit numbers instead of 32-bit. This saves memory and is much faster on modern GPUs. bfloat16 is the usual choice when the GPU supports it, because it does not need extra tricks to avoid overflow.
- **Gradient accumulation.** Run several small batches, add up their gradients, then take one optimizer step. The result is the same as one large batch, but it needs only the memory of a small one.
- **Activation checkpointing.** Throw away some activations during the forward pass and recompute them during the backward pass. This trades extra compute for less memory.
- **A smaller model or shorter sequences.** Often the simplest fix.

## Speed and MFU

Model FLOPs utilisation (MFU) is the share of the GPU's peak speed that your training actually uses. It is calculated as the useful operations per second your training does, divided by the GPU's advertised peak. The PaLM paper reports 46% for its 540 billion parameter model, and lower figures for earlier large models. Small models on one GPU are usually much lower, because the GPU spends time waiting rather than computing.

## A worked example: how long would it take?

When we trained the Shakespeare baseline model on an RTX 4070 Laptop GPU, with nothing else running, a typical step took about 78 ms. Each step processes 16,384 tokens, so the GPU handled about 210,000 tokens per second.

nanoGPT prints an MFU figure, but it compares against the peak of an NVIDIA A100 (312 trillion operations per second in bfloat16), whatever GPU you use. Our run showed about 4.4%, which means about 4.4% × 312 ≈ 14 trillion useful operations per second. To get the MFU for your own GPU, divide that by your GPU's peak from its specification sheet.

Now use the compute formula from the [scaling page](scaling.md#a-worked-example-counting-compute). A 1 billion parameter model trained on 20 billion tokens needs about 1.2 × 10²⁰ operations. At 14 trillion per second:

1.2 × 10²⁰ ÷ 1.4 × 10¹³ ≈ 8.6 million seconds ≈ 100 days.

That model would also need about 16 GB just for weights, gradients and Adam's state, which is more than this GPU has. This is why single-GPU learning uses small models, and why large runs use many GPUs at once.

To estimate a cloud cost, work out the GPU hours, then multiply by the hourly price your provider lists. Prices change often, so this guide does not list them.

## Training in practice

- **Start small.** Get a tiny run working end to end before you scale up. Most bugs show up in the first minute.
- **Save checkpoints.** Save the model and optimizer state regularly, so a crash or power cut does not lose your work. Test that resuming actually works before you rely on it.
- **Watch the loss.** A sudden jump (a "loss spike") can mean the learning rate is too high or a batch was bad. Gradient clipping helps. Keep logs so you can look back.
- **Fix your seeds.** Set the random seed, so you can rerun an experiment and get the same result.
- **Keep a lab notebook.** Write down every run's settings and result. You will not remember them in a week.

## Common mistakes

- **Checking memory with the wrong batch.** Memory use can rise later in training, or at evaluation time. Run a few hundred steps before you trust a setting.
- **Never testing resume.** A checkpoint you cannot load is not a checkpoint.
- **Comparing speed with different settings.** Precision, `torch.compile` and batch size all change speed. So does anything else running on the computer: our first baseline run was about 17% slower per step than a later run of the same model, probably because other jobs were running at the same time. Change one thing at a time.
- **Trusting MFU from another GPU's peak.** As above, nanoGPT's MFU is measured against an A100.
- **Training for days before evaluating.** Evaluate early and often, as the [evaluation page](evaluation.md) explains.

## Resources

All links and licenses were checked on 22 December 2026.

### Guides

| Resource | License | Why it is useful |
|---|---|---|
| [Transformer Math 101](https://blog.eleuther.ai/transformer-math/) (EleutherAI) | CC BY 4.0 (site license) | Simple formulas for compute, memory and training time. |
| [stas00/ml-engineering](https://github.com/stas00/ml-engineering) | CC BY-SA 4.0 | An open book on the hardware and engineering side of training: GPUs, storage, networks, debugging. |
| [PyTorch automatic mixed precision recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html) | BSD-3-Clause ([tutorials repository](https://github.com/pytorch/tutorials)) | Shows how to add mixed precision to a PyTorch training loop. |
| [PyTorch saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) | BSD-3-Clause ([tutorials repository](https://github.com/pytorch/tutorials)) | How to save checkpoints, including optimizer state, and resume training. |
| [PyTorch performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) | BSD-3-Clause ([tutorials repository](https://github.com/pytorch/tutorials)) | A checklist of settings that make PyTorch training faster. |
| [Accelerate model memory estimator](https://huggingface.co/docs/accelerate/usage_guides/model_size_estimator) | Apache-2.0 ([repository](https://github.com/huggingface/accelerate)) | Estimates how much memory a model needs for training or inference. |

### Code

| Resource | License | Why it is useful |
|---|---|---|
| [karpathy/llm.c](https://github.com/karpathy/llm.c) | MIT | GPT-2 training in plain C and CUDA. Shows what the GPU actually does, with no framework in between. |
| [huggingface/nanotron](https://github.com/huggingface/nanotron) | Apache-2.0 | A small library for pretraining across many GPUs. |
| [huggingface/picotron](https://github.com/huggingface/picotron) | Apache-2.0 | Minimal code for the main kinds of parallel training, made for learning. |

## Exercises

These exercises use nanoGPT and the Shakespeare data, set up as in [architectures exercise 1](architectures.md#exercise-1-beginner-deep-or-wide). Add `--compile=False` if `torch.compile` fails, as it usually does on Windows.

### Exercise 1 (beginner): measure your GPU

**Goal:** measure your training speed and work out your real MFU.

1. Run the baseline and note the time per step (`time ... ms`) and the `mfu` value that nanoGPT prints every 10 steps.
2. Work out tokens per second: 16,384 tokens per step, divided by the time per step in seconds.
3. Multiply the MFU by 312 to get trillions of operations per second. Find your GPU's bfloat16 peak on its specification sheet, and divide to get your real MFU.
4. Use the worked example above to estimate how long your GPU would take to train a 100 million parameter model on 2 billion tokens.

### Exercise 2 (beginner): 32-bit or 16-bit?

**Goal:** see how number precision changes speed and memory.

Run 300 steps in each precision:

```
python train.py config/train_shakespeare_char.py --max_iters=300 --eval_interval=1000 --eval_iters=20 --dtype=float32 --out_dir=out-fp32
python train.py config/train_shakespeare_char.py --max_iters=300 --eval_interval=1000 --eval_iters=20 --dtype=bfloat16 --out_dir=out-bf16
```

If your GPU does not support bfloat16, try `--dtype=float16`. nanoGPT then adds a gradient scaler for you.

When we ran it on an RTX 4070 Laptop GPU:

| Precision | Time per step | Peak GPU memory | Loss at step 290 |
|---|---|---|---|
| float32 | about 140 ms | 2.8 GB | 1.945 |
| bfloat16 | about 78 ms | 1.7 GB | 1.927 |

bfloat16 was about 1.8 times faster, used about 40% less memory, and reached about the same loss. nanoGPT does not print peak memory: we measured it with `torch.cuda.max_memory_allocated()`.

**Questions to answer:**

1. How much faster is bfloat16 on your GPU?
2. Is the loss after 300 steps about the same in both runs?
3. Why might the speed-up be larger for a bigger model?

### Exercise 3 (intermediate): gradient accumulation and resuming

**Goal:** get the same training with less memory, and practise resuming.

1. Train with a quarter of the batch, but accumulate 4 batches per step:

   ```
   python train.py config/train_shakespeare_char.py --batch_size=16 --gradient_accumulation_steps=4 --max_iters=1000 --lr_decay_iters=1000 --out_dir=out-accum
   ```

   Each optimizer step still sees 64 sequences. Compare the loss curve and the time per step with a normal run of the same length.
2. Stop the run part way (press Ctrl+C after a checkpoint is saved). nanoGPT saves a checkpoint when the validation loss improves.
3. Resume it with the same command plus `--init_from=resume`. Does training continue from where it stopped?

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017) | arXiv non-exclusive license (free to read, not openly licensed) | The paper that showed how to train with 16-bit numbers without losing accuracy. |
| [PaLM](https://arxiv.org/abs/2204.02311) (2022) | CC BY 4.0 | Introduced the model FLOPs utilisation measure. |
| [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) (2021), with [code](https://github.com/NVIDIA/Megatron-LM) | Paper: arXiv non-exclusive license. Code: BSD-3-Clause style ([license](https://github.com/NVIDIA/Megatron-LM/blob/main/LICENSE)) | How to combine different kinds of parallelism to train very large models. |
| [PyTorch FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) | BSD-3-Clause ([tutorials repository](https://github.com/pytorch/tutorials)) | How to split a model's weights and optimizer state across several GPUs. |
| [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Apache-2.0 | A long, illustrated guide to training across many GPUs. |
| [How To Scale Your Model](https://jax-ml.github.io/scaling-book/) | MIT ([repository](https://github.com/jax-ml/scaling-book)) | A short online book on splitting models across many chips. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

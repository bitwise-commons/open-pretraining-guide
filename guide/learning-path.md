# Learning path

This page suggests an order for working through the guide, from no background to running your own small experiments. Go at your own pace. Each step lists what to read and what to do.

## Before you start

You will need:

- **Python.** You should be comfortable writing and running short scripts.
- **A little maths.** You do not need much. It helps to know what a vector and a matrix are, and to have a rough idea of what a derivative is.
- **A GPU, for most exercises.** One consumer GPU with 8 GB of memory is enough for every exercise in this guide. The tokenizer and deduplication exercises run on a CPU.

If you have never trained a neural network, start with one of these. All are free:

| Resource | License | Why it is useful |
|---|---|---|
| [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) | MIT | A video course with notebooks that builds up from a tiny neural network to a GPT, one step at a time. |
| [Dive into Deep Learning](https://d2l.ai/) | Text: CC BY-SA 4.0. Code: MIT-style ([repository](https://github.com/d2l-ai/d2l-en)) | A free online textbook with runnable code for every idea. |
| [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Apache-2.0 | Notebooks that build a GPT-style model from scratch, with clear explanations. |
| [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1) | Apache-2.0 ([course repository](https://github.com/huggingface/course)) | A practical course on using and training language models with Hugging Face tools. |

## Step 1: tokens

Read the [tokenizers page](tokenizers.md), including the worked example. Do exercises 1 and 2. Keep the TinyStories file: you will use it again.

**You are ready to move on when** you can explain why a tokenizer trained on English splits French into more tokens.

## Step 2: your first model

Read the [architectures page](architectures.md). Do exercise 1: set up nanoGPT, train the Shakespeare baseline and the deep and wide models. Generate samples from each.

**You are ready to move on when** you can predict a model's parameter count from its width and number of layers, and you have seen overfitting in a validation loss curve.

## Step 3: training settings

Read the [optimizers page](optimizers.md). Do exercise 1, the learning-rate sweep. Then read the [hardware page](hardware.md) and do exercises 1 and 2, to measure your own GPU.

**You are ready to move on when** you can explain what warmup and decay do, and estimate how long a training run would take on your GPU.

## Step 4: measuring

Read the [evaluation page](evaluation.md). Do exercise 1, your first benchmark run. Then read the [scaling page](scaling.md) and do exercises 1 and 2.

**You are ready to move on when** you can explain the difference between loss and benchmark accuracy, and why bits per byte is needed to compare models with different tokenizers.

## Step 5: data

Read the [data page](data.md). Do exercises 1 and 2. Read samples of what the quality filter keeps and removes.

**You are ready to move on when** you can describe each step of a web data pipeline, and you know how to test that a filter or deduplication step works.

## Step 6: your own experiments

Now try the intermediate and advanced exercises, in any order:

- [Swap in SwiGLU](architectures.md#exercise-2-beginner-swap-in-swiglu), then [rotary position embeddings](architectures.md#exercise-3-advanced-rotary-position-embeddings).
- [Try Muon](optimizers.md#exercise-2-intermediate-try-muon), then a [WSD schedule](optimizers.md#exercise-3-advanced-warmup-stable-decay).
- [Gradient accumulation and resuming](hardware.md#exercise-3-intermediate-gradient-accumulation-and-resuming).
- [When benchmarks start to move](evaluation.md#exercise-2-intermediate-when-do-benchmarks-start-to-move), and a [contamination check](evaluation.md#exercise-3-advanced-check-for-contamination).
- [Does filtering help a real model?](data.md#exercise-3-advanced-does-filtering-help-a-real-model) This brings data, training and evaluation together.
- [Reusing settings across sizes](scaling.md#exercise-3-advanced-tune-a-small-model-reuse-its-settings).

For each experiment, write down what you expect before you run it, change one thing at a time, and compare against a baseline.

## After this guide

- [Stanford CS336](https://github.com/stanford-cs336/assignment1-basics) has assignments that take you through building and training a language model in depth. Assignment 1 is MIT-licensed code.
- [karpathy/nanochat](https://github.com/karpathy/nanochat) (MIT) shows a complete, modern training setup, from tokenizer to chat model.
- Each topic page ends with further reading. [pretrain-index](https://github.com/Sudhendra/pretrain-index) (CC0 1.0) is a large index of techniques with primary sources.
- Share what you learn. See [CONTRIBUTING.md](../CONTRIBUTING.md) to add a resource or an exercise to this guide.

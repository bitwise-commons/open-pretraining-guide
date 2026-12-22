# Evaluation

## Why evaluation matters

Evaluation tells you whether a change helped. Without it, you cannot compare two data recipes, two architectures or two optimizers. Good evaluation is cheap, repeatable and measures what you care about.

There are two main kinds:

- **Loss on held-out text.** You measure how well the model predicts text it never trained on. This is cheap, smooth and works even for tiny models.
- **Benchmarks.** You give the model a set of questions or tasks and score its answers. These are closer to what people use models for, but they are noisy, and small models often score no better than chance.

## Loss, perplexity and bits per byte

**Loss** is the average of how surprised the model was by each correct next token. It is measured in "nats" (natural log units). Lower is better.

**Perplexity** is e raised to the loss. It has a simple meaning: the model is as uncertain as if it were choosing evenly among that many tokens.

**Bits per byte** divides the total loss by the number of bytes of text, and converts it to bits. Because it counts bytes, not tokens, you can use it to compare models with different tokenizers, with some limits (see the [tokenizers page](tokenizers.md#how-to-judge-a-tokenizer)).

## A worked example: reading the numbers

The Shakespeare baseline in [architectures exercise 1](architectures.md#exercise-1-beginner-deep-or-wide) reached a validation loss of 1.47.

- **Perplexity:** e^1.47 ≈ 4.3. At each character, the model is about as uncertain as if it were picking from 4 or 5 equally likely characters. A model that knew nothing would pick evenly from all 65 characters, a perplexity of 65.
- **Bits per byte:** this model reads one character at a time, and the text is almost all single-byte characters. So bits per byte is about 1.47 ÷ ln(2) ≈ 2.1.

Now a benchmark. HellaSwag gives the model the start of a sentence and four possible endings. The model scores each ending by how likely it thinks the ending is, and picks the most likely one. Random guessing gets 25%.

How much does the score move by chance? With n questions and accuracy p, the standard error is the square root of p × (1 − p) ÷ n. For 1,000 questions at 30% accuracy, that is about 1.4 percentage points. So a 1-point difference between two small models on 1,000 questions tells you very little.

## How benchmarks score answers

Most benchmarks for base models do not ask the model to write an answer. Instead:

1. The harness builds a prompt, sometimes with a few solved examples first ("few-shot").
2. For each possible answer, it computes how likely the model thinks that answer is.
3. The answer with the highest likelihood is the model's choice.

Longer answers get lower likelihoods simply because they have more tokens. So harnesses often report a length-normalised score too, such as `acc_norm` in lm-evaluation-harness.

Small details change results: the prompt wording, the number of examples, and how answers are normalised. That is why you should compare models only under the same setup, and why standards such as OLMES exist.

## Common mistakes

- **Using benchmarks that are too hard.** A small model scores near chance on MMLU, so changes do not show. Use held-out loss and easier tasks such as HellaSwag or LAMBADA for small models.
- **Ignoring noise.** Report the standard error, and run more than one seed when you can.
- **Comparing numbers from different setups.** A score from a paper and a score from your run may use different prompts or few-shot counts.
- **Contamination.** If benchmark questions are in your training data, your scores are too high. Check your data, as the [data page](data.md) explains.
- **Tuning on the test set.** If you pick settings by looking at test scores, those scores are no longer a fair test. Keep a separate validation set for decisions.

## Resources

All links and licenses were checked on 22 December 2026.

### Code

| Resource | License | Why it is useful |
|---|---|---|
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | MIT | The most widely used tool for running benchmarks on base models, with hundreds of tasks. |
| [huggingface/lighteval](https://github.com/huggingface/lighteval) | MIT | A fast, flexible evaluation toolkit from Hugging Face. |
| [allenai/olmes](https://github.com/allenai/olmes) | Apache-2.0 | Code for the OLMES evaluation standard below. |
| [stanford-crfm/helm](https://github.com/stanford-crfm/helm) | Apache-2.0 | A framework for broad, standardised evaluation across many scenarios. |

### Papers

| Resource | License | Why it is useful |
|---|---|---|
| [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782) (2024) | CC BY-SA 4.0 | Practical advice from the lm-evaluation-harness team on getting evaluation right. |
| [OLMES: A Standard for Language Model Evaluations](https://arxiv.org/abs/2406.08446) (2024) | CC BY 4.0 | A fully documented evaluation setup, so results can be compared across papers. |
| [HellaSwag](https://arxiv.org/abs/1905.07830) (2019) | arXiv non-exclusive license (free to read, not openly licensed) | A commonsense benchmark that small models can make progress on. |
| [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300) (2020) | arXiv non-exclusive license (free to read, not openly licensed) | The MMLU benchmark: multiple-choice questions on 57 subjects. |
| [Think you have Solved Question Answering? Try ARC](https://arxiv.org/abs/1803.05457) (2018) | arXiv non-exclusive license (free to read, not openly licensed) | The ARC benchmark of school science questions, with an easy and a challenge set. |
| [Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Shows that simple overlap checks miss rephrased test questions. |

## Exercises

### Exercise 1 (beginner): run your first benchmark

**Goal:** run two benchmarks on a small open model, and read the results.

**What you need:** one consumer GPU and Python. The model is [Pythia-160M](https://huggingface.co/EleutherAI/pythia-160m) (Apache-2.0).

```
pip install "lm_eval[hf]"
```

```
lm_eval --model hf --model_args pretrained=EleutherAI/pythia-160m,dtype=float --tasks lambada_openai,hellaswag --device cuda:0 --batch_size 16 --limit 1000
```

`--limit 1000` uses only the first 1,000 questions of each task, to save time. Remove it for the full benchmark.

On Windows, the command may crash at the end while printing its results table, with a `UnicodeEncodeError`. Turn on Python's UTF-8 mode first. In PowerShell, run `$env:PYTHONUTF8=1`, then run the command again.

When we ran it, it took about 80 seconds and printed:

| Task | Metric | Value | Standard error |
|---|---|---|---|
| HellaSwag | acc | 0.321 | 0.015 |
| HellaSwag | acc_norm | 0.380 | 0.015 |
| LAMBADA | acc | 0.350 | 0.015 |
| LAMBADA | perplexity | 37.1 | 3.1 |

**Questions to answer:**

1. HellaSwag reports `acc` and `acc_norm`. Which is higher, and why might length normalisation help?
2. Is the HellaSwag score clearly above chance (25%)? Use the standard error the harness prints.
3. LAMBADA asks the model to predict the last word of a passage. Why does it report both accuracy and perplexity?

### Exercise 2 (intermediate): when do benchmarks start to move?

**Goal:** see how benchmark scores change during training.

Pythia has checkpoints from throughout training. Add a `revision` to the model arguments to evaluate an earlier checkpoint:

```
lm_eval --model hf --model_args pretrained=EleutherAI/pythia-160m,revision=step1000,dtype=float --tasks lambada_openai,hellaswag --device cuda:0 --batch_size 16 --limit 1000
```

Repeat for `step8000`, `step33000` and `step143000` (the final checkpoint).

**Questions to answer:**

1. At which checkpoint does each benchmark rise clearly above chance?
2. Compare with the held-out loss from [scaling exercise 2](scaling.md#exercise-2-beginner-scaling-in-real-models). Which changes more smoothly: loss or benchmark accuracy?
3. If you could only afford one measurement during a small training run, which would you choose?

### Exercise 3 (advanced): check for contamination

**Goal:** check whether a benchmark's questions appear in a training dataset.

A simple method is n-gram overlap: if a long run of words (for example 13 words) from a test question also appears in the training data, the question may be contaminated.

1. Download the HellaSwag validation set from the [lm-evaluation-harness task files](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/hellaswag), which name the dataset they load.
2. Stream 100,000 pages of FineWeb, as in [data exercise 1](data.md#exercise-1-beginner-score-web-pages-for-quality).
3. Build a set of all 13-word sequences in the test questions. Count how many appear in the web pages.
4. Read the rephrasing paper above. What kinds of contamination would your check miss?

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [Pythia](https://arxiv.org/abs/2304.01373) (2023) | CC BY-SA 4.0 | Uses its checkpoints to study how memorisation, gender bias and few-shot learning change during training. |
| [OLMo 2](https://arxiv.org/abs/2501.00656) (2024) | CC BY 4.0 | A fully open model family whose report covers its training data, pretraining and evaluation in detail. |
| [DataComp-LM](https://arxiv.org/abs/2406.11794) (2024) | CC BY 4.0 | Picks a "CORE" set of 22 tasks that give a low-variance signal, so data recipes can be compared at small scale. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

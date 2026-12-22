# Data

## Why data matters

A language model learns only from its training text. With the same model and the same compute, better data gives a better model. Much of the work in pretraining is finding text, cleaning it and deciding how much of each kind to use.

Most open pretraining data starts from web pages collected by [Common Crawl](https://commoncrawl.org/). Raw web pages are noisy. They contain menus, adverts, spam, duplicates and text in many languages. A data pipeline turns this into clean text in a few steps.

## The usual steps

1. **Extract.** Pull the main text out of each web page and drop the HTML.
2. **Filter by language.** Keep the languages you want, using a language classifier.
3. **Filter by quality.** Remove pages that are too short, repeat themselves or look like spam. Simple rules catch a lot. Many recent datasets also use a small model to score pages and keep the best ones.
4. **Deduplicate.** Remove copies and near-copies. The web repeats itself a lot, and duplicates waste compute and make models memorise text.
5. **Mix.** Decide how much web text, code, books, papers and other sources go into the final dataset.
6. **Decontaminate.** Remove test questions from benchmarks you plan to use, so your scores mean something.

## A worked example: how much data do you need?

A common rule of thumb comes from the Chinchilla paper: for the best model at a fixed compute budget, train on about 20 tokens per parameter. The [Olmicro model card](https://huggingface.co/allenai/olmicro-2.7b-base) describes its own 2,000 tokens per parameter as "about 100 times the Chinchilla-optimal count", which matches this figure.

So a model with 100 million parameters needs about 2 billion tokens to be compute-optimal. The FineWeb-Edu sample called `sample-10BT` has about 10 billion tokens, which is more than enough. Many recent models train on far more tokens than this rule suggests, because a smaller model trained for longer is cheaper to run later. The [scaling page](scaling.md) explains why.

What if you do not have enough unique text? The "Scaling Data-Constrained Language Models" paper (in further reading below) found that repeating data for up to 4 epochs gave almost the same loss as using unique data. After that, repeating helps less and less.

## How quality filters work

A quality filter gives each document a score and keeps the ones above a threshold. There are two main kinds:

- **Rules.** For example: drop pages with fewer than 50 words, pages where most lines end without punctuation, or pages with many repeated lines. Rules are fast and easy to understand.
- **Classifiers.** A small model is trained to predict whether a page is useful. FineWeb-Edu used a large model to rate 500,000 pages for educational value, then trained a small classifier on those ratings and ran it on every page.

Filters have side effects. A filter that keeps text similar to Wikipedia may remove dialects and informal writing that are perfectly good. The FineWeb-Edu card says its authors avoided some filter types for this reason. Always read samples of what a filter removes, not only what it keeps.

## How deduplication works

**Exact deduplication** finds documents that are identical, often after small clean-ups such as lowercasing. You hash each document and drop any hash you have seen before.

**Near-duplicate detection** finds documents that are almost the same, such as one page copied with a different header. The usual method is MinHash:

1. Split each document into overlapping groups of words, called shingles. For example, groups of 5 words.
2. Compute a short "signature" of each document from its shingles. Documents that share many shingles get similar signatures.
3. Use a lookup structure (locality-sensitive hashing) to find pairs with similar signatures quickly, without comparing every pair.

## Licenses and rights

Datasets have licenses, and so does the text inside them. A dataset license such as ODC-By covers the collection, but the pages inside may have their own terms. If this matters for your project, look for datasets built only from openly licensed text, such as the Common Pile below.

## Common mistakes

- **Never reading the data.** Look at random samples at every step. Many bugs are obvious once you read 20 documents.
- **Benchmark contamination.** If test questions are in your training data, your scores are too high. Check before you train.
- **Filtering too hard.** A strict filter can remove useful text and whole groups of writers. Measure what you remove.
- **Testing a pipeline only on clean data.** If your deduplication finds nothing, check that it works by adding a known duplicate. Exercise 2 shows how.
- **Forgetting to shuffle.** If documents arrive in order, for example all of one website at once, the model sees an uneven stream. Shuffle before training.
- **Ignoring licenses.** Record where every source comes from and what its license allows.

## Resources

All links and licenses were checked on 22 December 2026.

### Datasets

| Resource | License | Why it is useful |
|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By | 1.3 trillion tokens of educational web pages, with small samples (such as `sample-10BT`) for experiments. |
| [Dolma](https://huggingface.co/datasets/allenai/dolma) and its [toolkit](https://github.com/allenai/dolma) | Data: ODC-By. Toolkit: Apache-2.0 | Data and tools Ai2 built for pretraining its OLMo models. |
| [DCLM-Baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | CC BY 4.0 | The baseline dataset from DataComp-LM, a benchmark for comparing data recipes. |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | CDLA-Sharing-1.0 | Short, simple stories. Small enough to train tiny models on one GPU. |

### Code

| Resource | License | Why it is useful |
|---|---|---|
| [huggingface/datatrove](https://github.com/huggingface/datatrove) | Apache-2.0 | Library to extract, filter and deduplicate text. Runs on one machine or a cluster. |
| [DataComp-LM code](https://github.com/mlfoundations/dclm) | MIT | Fixed training and evaluation setup, so you can test whether your data recipe beats others. |

### Papers

| Resource | License | Why it is useful |
|---|---|---|
| [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024) | CC BY 4.0 | Explains each step of a web data pipeline, with experiments that show what each step adds. |
| [DataComp-LM](https://arxiv.org/abs/2406.11794) (2024) | CC BY 4.0 | Compares many filtering methods under the same training setup. |
| [The Common Pile v0.1](https://arxiv.org/abs/2506.05209) (2025), with [code](https://github.com/r-three/common-pile) | Paper: CC BY 4.0. Code: MIT | An 8 TB dataset built only from public domain and openly licensed text. |
| [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) (2021) | arXiv non-exclusive license (free to read, not openly licensed) | Shows why deduplication matters. Its [code](https://github.com/google-research/deduplicate-text-datasets) (Apache-2.0) is archived but still readable. |

## Exercises

### Exercise 1 (beginner): score web pages for quality

**Goal:** use the FineWeb-Edu quality classifier to score web pages, and see what a quality filter keeps and removes.

**What you need:** one consumer GPU with CUDA, and Python. The classifier is small (about 110 million parameters). The script streams documents, so it does not download the full dataset. On an RTX 4070 Laptop GPU (8 GB), the script took about 2.5 minutes.

**Content warning:** raw web text includes adult, offensive and spam content. The script prints the lowest-scoring page, which may be explicit.

**Model:** [HuggingFaceFW/fineweb-edu-classifier](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier), licensed under Apache-2.0. It gives each page a score from 0 to 5. FineWeb-Edu kept pages with a rounded score of 3 or more.

```
pip install torch transformers datasets
```

Save this as `score.py` and run `python score.py`:

```python
import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = "HuggingFaceFW/fineweb-edu-classifier"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).to("cuda").eval()

docs = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
texts, scores = [], []
for doc in docs.take(2000):
    inputs = tok(doc["text"], return_tensors="pt", truncation=True).to("cuda")
    with torch.no_grad():
        scores.append(model(**inputs).logits.squeeze().item())
    texts.append(doc["text"])

kept = [s for s in scores if s >= 2.5]  # rounds to 3 or more
print(f"kept {len(kept)} of {len(scores)} pages")
order = sorted(range(len(scores)), key=scores.__getitem__)
print("LOWEST:\n", texts[order[0]][:500])
print("HIGHEST:\n", texts[order[-1]][:500])
```

When we ran it, the filter kept 108 of 2,000 pages, about 5%.

**Questions to answer:**

1. What share of pages did the filter keep? The FineWeb-Edu card says its filter removed 92% of FineWeb.
2. Read ten low-scoring pages. Are any of them useful text that the filter would wrongly remove?
3. Write one simple rule of your own, such as "remove pages under 100 words". How many pages does it remove, and does it agree with the classifier?

### Exercise 2 (beginner): find duplicates

**Goal:** find exact and near-duplicate documents with MinHash, and learn to test a pipeline before you trust it.

**What you need:** Python. No GPU. The data is the TinyStories validation file from [tokenizer exercise 1](tokenizers.md#exercise-1-beginner-compare-vocabulary-sizes). The script took about 75 seconds on a laptop.

**Library:** [datasketch](https://github.com/ekzhu/datasketch), licensed under MIT.

```
pip install datasketch
```

Save this as `dedup.py` next to the data file and run `python dedup.py`:

```python
import hashlib
from datasketch import MinHash, MinHashLSH

stories = [s.strip() for s in open("TinyStoriesV2-GPT4-valid.txt", encoding="utf-8").read().split("<|endoftext|>") if s.strip()]
stories.append(stories[0].replace("little", "small", 1))  # plant one near-copy to test the detector

# 1. Exact duplicates: same text after lowercasing and joining whitespace
seen, exact = set(), 0
for text in stories:
    key = hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()
    exact += key in seen
    seen.add(key)
print(f"exact duplicates: {exact} of {len(stories)}")

# 2. Near duplicates: MinHash over 5-word shingles
def shingles(text, n=5):
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}

lsh = MinHashLSH(threshold=0.8, num_perm=128)
pairs = []
for i, text in enumerate(stories):
    m = MinHash(num_perm=128)
    for s in shingles(text):
        m.update(s.encode("utf-8"))
    match = lsh.query(m)
    if match:
        pairs.append((i, int(match[0])))
    else:
        lsh.insert(str(i), m)
print(f"near duplicates: {len(pairs)} of {len(stories)}")
print("planted copy found:", any(i == len(stories) - 1 for i, _ in pairs))
for i, j in pairs[:2]:
    print("---\n", stories[i][:250], "\n~~~ looks like ~~~\n", stories[j][:250])
```

When we ran it, the script found no natural duplicates in 27,630 stories, and it found the planted copy.

**Questions to answer:**

1. Why might this file contain no duplicates? (Hint: how was it made?)
2. Remove the planted copy line. If the script had found nothing, how would you know whether the code or the data was the reason?
3. Change `threshold` to 0.5. What new pairs appear? Are they real duplicates, or just similar stories?

### Exercise 3 (advanced): does filtering help a real model?

**Goal:** train two small models, one on filtered data and one on unfiltered data, and compare them.

This exercise has no ready-made script. It brings together the data page and the [architectures exercise](architectures.md#exercise-1-beginner-deep-or-wide).

1. Stream 20,000 pages from FineWeb `sample-10BT`. Score them with the classifier from exercise 1.
2. Make two text files of the same size: one with random pages, one with only pages scoring 2.5 or more.
3. Turn each file into nanoGPT training data. Use nanoGPT's `data/shakespeare/prepare.py` as a template: it encodes text with the GPT-2 tokenizer and writes `train.bin` and `val.bin`.
4. Train the same small model on each, for the same number of steps.
5. Compare the two models on the same held-out text, for example a set of Wikipedia articles that neither training set contains.

Expect noisy results at this size. Train each model twice with different seeds to see how much the result changes by chance.

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/abs/2306.01116) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Argues that well-filtered web data alone can match curated datasets. |
| [Dolma](https://arxiv.org/abs/2402.00159) (2024) | CC BY 4.0 | Documents how a three-trillion-token open dataset was built. |
| [A Pretrainer's Guide to Training Data](https://arxiv.org/abs/2305.13169) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Trains 28 models to measure the effects of data age, quality and toxicity filters, and domain mix. |
| [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Measures how much repeating data costs, and when it stops helping. |
| [DoReMi](https://arxiv.org/abs/2305.10429) (2023) | arXiv non-exclusive license (free to read, not openly licensed) | Uses a small model to choose how much of each data source to use. |
| [Data Mixing Laws](https://arxiv.org/abs/2403.16952) (2024) | CC BY-NC-SA 4.0 | Predicts model quality from the data mix, so you can choose a mix before a big run. |
| [Scaling Laws for Data Filtering](https://arxiv.org/abs/2404.07177) (2024) | arXiv non-exclusive license (free to read, not openly licensed) | Shows that the best filter depends on your compute budget. It studies image-text data, but the idea applies to text. |
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | ODC-By | A multilingual version of FineWeb. |
| [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By | The training data mix behind the SmolLM models. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

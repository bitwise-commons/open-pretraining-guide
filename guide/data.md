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

## Licenses and rights

Datasets have licenses, and so does the text inside them. A dataset license such as ODC-By covers the collection, but the pages inside may have their own terms. If this matters for your project, look for datasets built only from openly licensed text, such as the Common Pile below.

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

## First exercise: score web pages for quality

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

**Questions to answer:**

1. What share of pages did the filter keep? The FineWeb-Edu card says its filter removed 92% of FineWeb.
2. Read ten low-scoring pages. Are any of them useful text that the filter would wrongly remove?
3. Write one simple rule of your own, such as "remove pages under 100 words". How many pages does it remove, and does it agree with the classifier?

**Next step:** read the deduplication examples in [datatrove](https://github.com/huggingface/datatrove), and run exact deduplication on your 2,000 pages.

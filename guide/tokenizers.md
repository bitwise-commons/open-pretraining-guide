# Tokenizers

## What a tokenizer does

A language model does not read letters or words. It reads a list of numbers called tokens. The tokenizer turns text into tokens before training, and turns tokens back into text after the model writes. You train the tokenizer once, before you train the model, and then it stays fixed.

Most tokenizers today use subwords. Common words become one token. Rare words are split into smaller pieces. This keeps the vocabulary small, and the model can still write any word.

The most common method is byte pair encoding (BPE). It starts with single bytes or characters. It then counts which pair of neighbouring tokens appears most often, and merges that pair into a new token. It repeats this until the vocabulary reaches the size you chose. Two other methods you will meet are WordPiece and Unigram. Unigram starts with a large vocabulary and removes tokens instead of adding them.

## Choices you will make

- **Bytes or characters.** A byte-level tokenizer starts from the 256 possible byte values. It can encode any text, including emoji and code, and never needs an "unknown" token.
- **Pre-tokenization.** Before BPE runs, text is usually split into chunks, for example on spaces and punctuation. Merges never cross these chunk borders.
- **Vocabulary size.** A larger vocabulary makes texts shorter, so training and generation need fewer steps. But each token gets fewer training examples, and the model's input and output layers grow.
- **Special tokens.** These mark things like the end of a document. They must never be split.
- **Training text.** The tokenizer learns from the text you give it. A tokenizer trained mostly on English will split other languages into many more tokens.

## How to judge a tokenizer

A simple measure is compression: how many bytes of text each token covers, on average. More bytes per token means shorter inputs. But better compression does not always mean a better model. Several papers below show that common tokenizer metrics only partly predict how well the trained model does. The only full test is to train small models with each tokenizer and compare them.

## Resources

All links and licenses were checked on 22 December 2026.

### Code

| Resource | License | Why it is useful |
|---|---|---|
| [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Fast library with Python bindings for training and using BPE, WordPiece and Unigram tokenizers. |
| [google/sentencepiece](https://github.com/google/sentencepiece) | Apache-2.0 | Trains BPE and Unigram tokenizers straight from raw text, with no language-specific rules. |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | MIT | Short, readable BPE code in Python, with a step-by-step exercise to build your own. |
| [openai/tiktoken](https://github.com/openai/tiktoken) | MIT | Fast BPE encoder. Useful for comparing your tokenizer with a widely used one. |

### Courses

| Resource | License | Why it is useful |
|---|---|---|
| [Hugging Face LLM Course, chapter 6](https://huggingface.co/learn/llm-course/chapter6/1) | Apache-2.0 ([course repository](https://github.com/huggingface/course)) | Explains BPE, WordPiece and Unigram, then builds a tokenizer piece by piece. |
| [Stanford CS336, assignment 1](https://github.com/stanford-cs336/assignment1-basics) | MIT (code repository) | You write byte-level BPE training yourself, and unit tests check your work. |

### Papers

| Resource | License | Why it is useful |
|---|---|---|
| [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (Sennrich et al., 2015) | CC BY 4.0 | The paper that brought BPE subword units to neural models. |
| [Tokenizer Choice For LLM Training: Negligible or Crucial?](https://arxiv.org/abs/2310.08754) (2023) | CC0 1.0 | Trains 24 models at 2.6B parameters and finds that tokenizer choice changes both quality and training cost. |
| [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (Petrov et al., 2023) | CC BY-NC-SA 4.0 | Shows the same text can need up to 15 times more tokens in some languages. |
| [Tokenizer Myths and Where To Find Them](https://arxiv.org/abs/2611.04215) (2026) | arXiv non-exclusive license (free to read, not openly licensed) | Warns that bits-per-byte comparisons across tokenizers can mislead. |

## First exercise: compare vocabulary sizes

**Goal:** train three byte-level BPE tokenizers and see how vocabulary size changes compression.

**What you need:** Python and about 25 MB of disk space. Tokenizer training runs on the CPU, so this step does not need a GPU.

**Data:** the TinyStories validation file, [TinyStoriesV2-GPT4-valid.txt](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt) (about 22.5 MB). The dataset is licensed under [CDLA-Sharing-1.0](https://huggingface.co/datasets/roneneldan/TinyStories). It is a set of short, simple stories, and `<|endoftext|>` separates them.

```
pip install tokenizers
```

Save this as `compare.py` next to the data file, then run `python compare.py`:

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
stories = open("TinyStoriesV2-GPT4-valid.txt", encoding="utf-8").read().split(EOT)
cut = int(len(stories) * 0.9)
train, test = stories[:cut], EOT.join(stories[cut:])  # hold out the last 10%

for vocab_size in (1_000, 4_000, 16_000):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[EOT],
    )
    tok.train_from_iterator(train, trainer)
    ids = tok.encode(test).ids
    assert tok.decode(ids, skip_special_tokens=False) == test  # nothing lost
    print(vocab_size, round(len(test.encode("utf-8")) / len(ids), 2), "bytes per token")
    tok.save(f"bpe-{vocab_size}.json")
```

**Questions to answer:**

1. How much does compression improve from 1,000 to 4,000 tokens? From 4,000 to 16,000?
2. Open `bpe-16000.json` and look at the last merges. Are they whole words, word pieces or something else?
3. Encode a sentence in another language. How many tokens does it need, compared with an English sentence of the same meaning?

**Next step:** write BPE training yourself. Follow the [minbpe exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md), or use the unit tests in [CS336 assignment 1](https://github.com/stanford-cs336/assignment1-basics).

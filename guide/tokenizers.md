# Tokenizers

## What a tokenizer does

A language model does not read letters or words. It reads a list of numbers called tokens. The tokenizer turns text into tokens before training, and turns tokens back into text after the model writes. You train the tokenizer once, before you train the model, and then it stays fixed.

Most tokenizers today use subwords. Common words become one token. Rare words are split into smaller pieces. This keeps the vocabulary small, and the model can still write any word.

The most common method is byte pair encoding (BPE). It starts with single bytes or characters. It then counts which pair of neighbouring tokens appears most often, and merges that pair into a new token. It repeats this until the vocabulary reaches the size you chose. Two other methods you will meet are WordPiece and Unigram. Unigram starts with a large vocabulary and removes tokens instead of adding them.

## A worked example of BPE

Say your training text has four words, with these counts: `low` (5 times), `lower` (2), `newest` (6) and `widest` (3). BPE starts with single letters and repeats one step: find the most common pair of neighbouring tokens, and merge it.

| Step | Most common pair | How often | Words after the merge |
|---|---|---|---|
| Start | | | `l o w`, `l o w e r`, `n e w e s t`, `w i d e s t` |
| 1 | `e` + `s` | 9 (6 in newest, 3 in widest) | `n e w es t`, `w i d es t` |
| 2 | `es` + `t` | 9 | `n e w est`, `w i d est` |
| 3 | `l` + `o` | 7 (5 in low, 2 in lower) | `lo w`, `lo w e r` |
| 4 | `lo` + `w` | 7 | `low`, `low e r` |
| 5 | `n` + `e` | 6 | `ne w est` |

After five merges, the vocabulary has learned `est` and `low`. These are pieces that appear in many words. To encode new text, the tokenizer applies the same merges in the same order. A word it never saw, such as `lowest`, still becomes known pieces: `low` and `est`.

In step 1, `e` + `s` and `s` + `t` were tied at 9. Real tokenizers break ties with a fixed rule, so the result is always the same.

## Choices you will make

- **Bytes or characters.** A byte-level tokenizer starts from the 256 possible byte values. It can encode any text, including emoji and code, and never needs an "unknown" token.
- **Pre-tokenization.** Before BPE runs, text is usually split into chunks, for example on spaces and punctuation. Merges never cross these chunk borders. This stops tokens like `dog.` and `dog!` from wasting space in the vocabulary.
- **Numbers.** Some tokenizers split numbers into single digits, or into groups of up to three. How numbers are split can affect how well a model does arithmetic.
- **Vocabulary size.** A larger vocabulary makes texts shorter, so training and generation need fewer steps. But each token gets fewer training examples, and the model's input and output layers grow.
- **Special tokens.** These mark things like the end of a document. They must never be split.
- **Training text.** The tokenizer learns from the text you give it. A tokenizer trained mostly on English will split other languages into many more tokens.

## How to judge a tokenizer

A simple measure is compression: how many bytes of text each token covers, on average. More bytes per token means shorter inputs. But better compression does not always mean a better model. Several papers below show that common tokenizer metrics only partly predict how well the trained model does. The only full test is to train small models with each tokenizer and compare them.

You cannot compare the loss of two models directly if they use different tokenizers, because loss is measured per token and their tokens differ. A common fix is to measure bits per byte instead. But even that measure favours some tokenizers over others, as the "Tokenizer Myths" paper below shows.

## Common mistakes

- **Training the tokenizer on the wrong text.** Train it on text that looks like your pretraining data, including code and other languages if your model will see them.
- **Changing the tokenizer after training starts.** The model's embeddings are tied to token numbers. A new tokenizer means a new model.
- **Losing special tokens.** If your training data puts a beginning-of-text token in front of each document, you must add it the same way when you use the model.
- **Comparing per-token loss across tokenizers.** Use bits per byte, and remember its limits.
- **Ignoring whitespace in code.** Indentation and line breaks carry meaning in code. Check how your tokenizer handles runs of spaces.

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

## Exercises

### Exercise 1 (beginner): compare vocabulary sizes

**Goal:** train three byte-level BPE tokenizers and see how vocabulary size changes compression.

**What you need:** Python and about 25 MB of disk space. Tokenizer training runs on the CPU, so this exercise does not need a GPU.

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

When we ran it, the script took about 10 seconds and printed 3.17, 3.97 and 4.12 bytes per token.

**Questions to answer:**

1. How much does compression improve from 1,000 to 4,000 tokens? From 4,000 to 16,000?
2. Open `bpe-16000.json` and look at the last merges. Are they whole words, word pieces or something else?
3. Encode a sentence in another language. How many tokens does it need, compared with an English sentence of the same meaning?

### Exercise 2 (beginner): how tokenizers treat languages

**Goal:** measure how many more tokens the same text needs in other languages, with three real tokenizers.

**What you need:** Python. No GPU. The text is Article 1 of the Universal Declaration of Human Rights in three languages.

```
pip install tiktoken
```

Save this as `langs.py` and run `python langs.py`:

```python
import tiktoken

# Article 1 of the Universal Declaration of Human Rights
texts = {
    "English": "All human beings are born free and equal in dignity and rights. They are endowed with reason and conscience and should act towards one another in a spirit of brotherhood.",
    "French": "Tous les êtres humains naissent libres et égaux en dignité et en droits. Ils sont doués de raison et de conscience et doivent agir les uns envers les autres dans un esprit de fraternité.",
    "German": "Alle Menschen sind frei und gleich an Würde und Rechten geboren. Sie sind mit Vernunft und Gewissen begabt und sollen einander im Geist der Brüderlichkeit begegnen.",
}

for name in ("gpt2", "cl100k_base", "o200k_base"):
    enc = tiktoken.get_encoding(name)
    english = len(enc.encode(texts["English"]))
    for lang, text in texts.items():
        n = len(enc.encode(text))
        print(f"{name:12} {lang:8} {n:3} tokens  {n / english:.2f}x English")
```

When we ran it, the oldest tokenizer (`gpt2`) needed 1.85 times as many tokens for French as for English. The newest (`o200k_base`) needed 1.24 times as many.

**Questions to answer:**

1. Add the same article in a language you know, especially one that does not use the Latin alphabet. How many times more tokens does it need?
2. More tokens means a shorter effective context and a higher cost per sentence. Who pays that cost?
3. The newer tokenizers have larger vocabularies. Is that the only reason they treat other languages better?

### Exercise 3 (advanced): write BPE yourself

**Goal:** understand BPE fully by writing the training code.

Follow the [minbpe exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md). It takes you from a basic tokenizer to one that matches a real tokenizer's output exactly. Or use the unit tests in [CS336 assignment 1](https://github.com/stanford-cs336/assignment1-basics), which check your code piece by piece. Start with the worked example above: your code should learn the same five merges.

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [SentencePiece](https://arxiv.org/abs/1808.06226) (2018) | arXiv non-exclusive license (free to read, not openly licensed) | The paper behind the SentencePiece library. |
| [Subword Regularization](https://arxiv.org/abs/1804.10959) (2018) | arXiv non-exclusive license (free to read, not openly licensed) | Introduces the Unigram method. |
| [SuperBPE](https://arxiv.org/abs/2503.13423) (2025), with [code](https://github.com/PythonNut/superbpe) | Paper: arXiv non-exclusive license. Code: MIT | Lets tokens cross spaces, and reports better models with fewer tokens. |
| [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) (2024), with [code](https://github.com/facebookresearch/blt) | Paper: CC BY 4.0. Code: CC BY-NC 4.0 | A model that reads raw bytes in groups instead of using a fixed vocabulary. |
| [Beyond Text Compression: Evaluating Tokenizers Across Scales](https://arxiv.org/abs/2506.03101) (2025) | CC BY 4.0 | Shows that small models can predict how tokenizer choice affects larger ones. |
| [Stop Taking Tokenizers for Granted](https://arxiv.org/abs/2601.13260) (2026) | CC BY 4.0 | Argues that the tokenizer should be designed together with the model. |
| [TokEval](https://arxiv.org/abs/2608.18062) (2026) | arXiv non-exclusive license (free to read, not openly licensed) | A set of tokenizer metrics, tested against real pretraining runs. |
| [Tokenizer ablations: 291 models](https://huggingface.co/cmeister/tokenizer-lm-ablations) | Apache-2.0 | Released models that differ only in their tokenizer, for your own comparisons. |
| [karpathy/rustbpe](https://github.com/karpathy/rustbpe) | MIT | Fast BPE training in Rust, with export to tiktoken. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

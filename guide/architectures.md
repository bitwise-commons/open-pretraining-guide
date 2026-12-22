# Architectures

## What the architecture is

The architecture is the shape of the model: which layers it has, in what order, and how they connect. Almost all LLMs today are based on the transformer, introduced in 2017.

A decoder-only transformer, the kind used for text generation, works like this:

1. **Embedding.** Each token number becomes a vector of numbers.
2. **Transformer blocks.** The vectors pass through a stack of identical blocks. Each block has two parts:
   - **Attention** lets each token look at earlier tokens and gather information from them.
   - **A feed-forward layer** (also called an MLP) transforms each token's vector on its own.
3. **Output.** A final layer turns each vector into a score for every token in the vocabulary. The highest scores are the model's guesses for the next token.

Each part also has a normalisation step and a "residual" connection that adds the input back to the output. These keep training stable.

## Common changes to the original design

Since 2017, many small changes have become common. You will see these names often:

- **Position encoding.** Attention does not know word order by itself. Rotary position embeddings (RoPE) are a common way to add it.
- **Gated feed-forward layers.** Variants such as SwiGLU often train better than the original feed-forward layer.
- **Normalisation.** Many models normalise before each part instead of after, and use RMSNorm instead of LayerNorm.
- **Mixture of experts (MoE).** The feed-forward layer is split into many "experts", and each token uses only a few. The model can have many parameters while each token uses only a small share of them.
- **Cheaper attention.** Standard attention gets slower as the text gets longer. Some newer models mix in other layer types, such as linear attention, to handle long texts more cheaply.

## Resources

All links and licenses were checked on 22 December 2026.

### Code

| Resource | License | Why it is useful |
|---|---|---|
| [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer) | MIT | Walks through the original transformer paper line by line, with working code. |
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | MIT | A small, readable GPT you can train on one GPU. The author now marks it as deprecated in favour of nanochat, but it is still a simple place to start. |
| [karpathy/nanochat](https://github.com/karpathy/nanochat) | MIT | A modern, minimal training setup covering every stage, from tokenizer to chat model. |
| [huggingface/transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Reference code for many open model architectures, useful for reading how real models are built. |
| [Stanford CS336, assignment 1](https://github.com/stanford-cs336/assignment1-basics) | MIT (code repository) | You build a transformer language model from scratch, with unit tests to check each part. |

### Papers

| Resource | License | Why it is useful |
|---|---|---|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) | arXiv non-exclusive license (free to read, not openly licensed) | The paper that introduced the transformer. |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021) | CC BY-NC-ND 4.0 | Introduces rotary position embeddings. |
| [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (2020) | arXiv non-exclusive license (free to read, not openly licensed) | Short paper that compares gated feed-forward layers, including SwiGLU. |
| [Switch Transformers](https://arxiv.org/abs/2101.03961) (2021) | arXiv non-exclusive license (free to read, not openly licensed) | A clear introduction to mixture-of-experts layers. |

## First exercise: deep or wide?

**Goal:** train three small GPTs with about the same number of parameters but different shapes, and compare them.

**What you need:** one consumer GPU and Python. The data is the works of Shakespeare (about 1 MB), modelled one character at a time.

Set up nanoGPT and prepare the data:

```
git clone https://github.com/karpathy/nanoGPT
cd nanoGPT
pip install torch numpy transformers datasets tiktoken wandb tqdm
python data/shakespeare_char/prepare.py
```

Train the baseline (6 layers, width 384). The nanoGPT README says this takes about 3 minutes on one A100, so expect longer on a consumer GPU:

```
python train.py config/train_shakespeare_char.py
```

Now train a deeper, narrower model and a shallower, wider one:

```
python train.py config/train_shakespeare_char.py --n_layer=12 --n_head=8 --n_embd=256 --out_dir=out-deep
python train.py config/train_shakespeare_char.py --n_layer=3 --n_head=8 --n_embd=512 --out_dir=out-wide
```

If `torch.compile` fails, add `--compile=False` to each command. On Windows it usually fails, because the Triton compiler it needs is not available there.

**Questions to answer:**

1. nanoGPT prints the number of parameters at the start. Are the three models close in size?
2. Which model reached the lowest validation loss? Which one trained fastest per step?
3. Run `python sample.py --out_dir=out-deep` and compare samples from each model.

**Next step:** replace the feed-forward layer in nanoGPT's `model.py` with a SwiGLU layer, as described in the GLU Variants paper. Keep the parameter count about the same, and compare validation loss with the baseline.

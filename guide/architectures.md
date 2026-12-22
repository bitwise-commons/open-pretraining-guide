# Architectures

## What the architecture is

The architecture is the shape of the model: which layers it has, in what order, and how they connect. Almost all LLMs today are based on the transformer, introduced in 2017.

A decoder-only transformer, the kind used for text generation, works like this:

1. **Embedding.** Each token number becomes a vector of numbers. The length of this vector is the model's width.
2. **Transformer blocks.** The vectors pass through a stack of identical blocks. Each block has two parts:
   - **Attention** lets each token look at earlier tokens and gather information from them.
   - **A feed-forward layer** (also called an MLP) transforms each token's vector on its own.
3. **Output.** A final layer turns each vector into a score for every token in the vocabulary. The highest scores are the model's guesses for the next token.

Each part also has a normalisation step and a "residual" connection that adds the input back to the output. These keep training stable.

## How attention works, in plain terms

For each token, attention makes three vectors: a query ("what am I looking for?"), a key ("what do I contain?") and a value ("what will I pass on?"). Each token compares its query with the keys of all earlier tokens. Tokens with a close match get a high weight. The token then takes a weighted average of their values.

A "causal mask" stops each token from looking at later tokens. Without it, the model could cheat during training by reading the answer.

Attention is split into several heads. Each head does its own comparison on a slice of the vector, so different heads can track different things, such as grammar or names.

## A worked example: counting parameters

You can count a transformer's size from its shape. Take the small model in exercise 1 below: 6 blocks, width 384, a vocabulary of 65 characters.

| Part | Weights | Count |
|---|---|---|
| Attention in one block | 4 matrices of 384 × 384 (query, key, value, output) | 589,824 |
| Feed-forward in one block | 2 matrices of 384 × 1,536 (the hidden layer is 4 times wider) | 1,179,648 |
| One block, total | about 12 × 384 × 384, plus small normalisation weights | 1,770,240 |
| Six blocks | 6 × 1,770,240 | 10,621,440 |
| Token embedding | 65 × 384 (shared with the output layer) | 24,960 |
| Final normalisation | 384 | 384 |
| **Total** | | **10,646,784** |

nanoGPT prints "number of parameters: 10.65M" for this model, which matches. (It leaves out the position embeddings, as many people do when they count.)

The rule to remember: **each block has about 12 × width² parameters.** Doubling the width makes each block four times larger. Doubling the number of blocks only doubles the size.

## Common changes to the original design

Since 2017, many small changes have become common. You will see these names often:

- **Position encoding.** Attention does not know word order by itself. Rotary position embeddings (RoPE) are a common way to add it.
- **Gated feed-forward layers.** Variants such as SwiGLU often train better than the original feed-forward layer.
- **Normalisation.** Many models normalise before each part instead of after, and use RMSNorm instead of LayerNorm.
- **Grouped-query attention (GQA).** Several query heads share one key and value head. This saves memory when generating text.
- **Mixture of experts (MoE).** The feed-forward layer is split into many "experts", and each token uses only a few. The model can have many parameters while each token uses only a small share of them.
- **Cheaper attention.** Standard attention gets slower as the text gets longer: doubling the length makes it four times as much work. Some newer models mix in other layer types, such as linear attention or state space layers, to handle long texts more cheaply.

## Common mistakes

- **Changing two things at once.** If you change the width and the learning rate together, you cannot tell which one helped.
- **Comparing models of different sizes.** A new layer that adds parameters may look better only because the model is bigger. Keep the parameter count about the same, as both exercises below do.
- **Width that does not divide into heads.** The width must divide evenly by the number of heads.
- **Forgetting the causal mask** in your own attention code. Training loss drops suspiciously fast, but the model writes nonsense.
- **Trusting one run.** Small models give noisy results. Run important comparisons more than once.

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

## Exercises

All three exercises use nanoGPT and the works of Shakespeare (about 1 MB), modelled one character at a time.

### Exercise 1 (beginner): deep or wide?

**Goal:** train three small GPTs with about the same number of parameters but different shapes, and compare them.

**What you need:** one consumer GPU and Python.

Set up nanoGPT and prepare the data:

```
git clone https://github.com/karpathy/nanoGPT
cd nanoGPT
pip install torch numpy transformers datasets tiktoken wandb tqdm
python data/shakespeare_char/prepare.py
```

Train the baseline (6 layers, width 384):

```
python train.py config/train_shakespeare_char.py
```

The nanoGPT README says this takes about 3 minutes on one A100. On an RTX 4070 Laptop GPU (8 GB), without `torch.compile`, it took about 18 minutes. The best validation loss was 1.47 at step 1,750. After that, validation loss rose while training loss kept falling: by step 5,000, validation loss was 1.72 and training loss was 0.62. The model had begun to memorise the small dataset.

Now train a deeper, narrower model and a shallower, wider one:

```
python train.py config/train_shakespeare_char.py --n_layer=12 --n_head=8 --n_embd=256 --out_dir=out-deep
python train.py config/train_shakespeare_char.py --n_layer=3 --n_head=8 --n_embd=512 --out_dir=out-wide
```

If `torch.compile` fails, add `--compile=False` to each command. On Windows it usually fails, because the Triton compiler it needs is not available there.

**Questions to answer:**

1. nanoGPT prints the number of parameters at the start. Use the 12 × width² rule to predict each number before you run.
2. Which model reached the lowest validation loss? Which one trained fastest per step?
3. Run `python sample.py --out_dir=out-deep` and compare samples from each model.

### Exercise 2 (beginner): swap in SwiGLU

**Goal:** replace the feed-forward layer with a SwiGLU layer of the same size, and see whether it trains better.

A SwiGLU layer makes two vectors instead of one. One goes through the SiLU function and then "gates" the other by multiplying them together. It has three weight matrices instead of two, so the hidden layer is made narrower (8/3 times the width instead of 4 times) to keep the parameter count the same.

In nanoGPT's `model.py`, replace the whole `MLP` class with this:

```python
class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        hidden = int(8 * config.n_embd / 3)  # keeps the parameter count about the same
        self.c_fc    = nn.Linear(config.n_embd, 2 * hidden, bias=config.bias)
        self.c_proj  = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        a, b = self.c_fc(x).chunk(2, dim=-1)
        x = self.c_proj(F.silu(a) * b)  # SwiGLU: one half gates the other
        x = self.dropout(x)
        return x
```

Then train with a new output folder:

```
python train.py config/train_shakespeare_char.py --out_dir=out-swiglu
```

When we ran it, the SwiGLU model had the same 10.65M parameters and took about 94 ms per step. The same baseline model took about 78 ms per step when nothing else was running, so SwiGLU was about 20% slower here. Its best validation loss was 1.486 at step 1,750, against 1.466 for the baseline. Its training loss was lower (1.046 against 1.100). So in this one small run, SwiGLU fit the training text better but did not generalise better. Small differences like this can change with the random seed, which is what question 2 asks you to check.

**Questions to answer:**

1. Check that the printed parameter count matches the baseline.
2. Compare the best validation loss with the baseline. Is the difference bigger than the change you get from rerunning the baseline with a different random seed? nanoGPT fixes its seed in `train.py`, in the line `torch.manual_seed(1337 + seed_offset)`. Change `1337` to another number to rerun with a new seed.
3. Does SwiGLU change how fast each step runs?

### Exercise 3 (advanced): rotary position embeddings

**Goal:** replace nanoGPT's learned position embeddings with rotary position embeddings (RoPE).

This exercise has no ready-made code. nanoGPT adds a learned position vector (`wpe`) to each token's embedding. RoPE instead rotates the query and key vectors inside attention by an angle that depends on the position.

1. Read section 3 of the [RoFormer paper](https://arxiv.org/abs/2104.09864).
2. Read how a real model applies it. Search for `apply_rotary_pos_emb` in the Llama code in [huggingface/transformers](https://github.com/huggingface/transformers).
3. Remove `wpe` from nanoGPT, and rotate `q` and `k` in `CausalSelfAttention` before attention is computed.
4. Compare with the baseline. Then try a longer `block_size` than you trained with when sampling, and see which version copes better.

## Further reading

| Resource | License | Why it is useful |
|---|---|---|
| [LLaMA](https://arxiv.org/abs/2302.13971) (2023) | CC BY 4.0 | A clear summary of the design changes most open models now use, including RMSNorm, SwiGLU and RoPE. |
| [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (2020) | arXiv non-exclusive license (free to read, not openly licensed) | Explains why normalising before each part makes training easier. |
| [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) (2019) | arXiv non-exclusive license (free to read, not openly licensed) | Introduces RMSNorm, a simpler form of normalisation. |
| [GQA](https://arxiv.org/abs/2305.13245) (2023) | CC BY 4.0 | Introduces grouped-query attention. |
| [FlashAttention](https://arxiv.org/abs/2205.14135) (2022), with [code](https://github.com/Dao-AILab/flash-attention) | Paper: arXiv non-exclusive license. Code: BSD-3-Clause | Computes exact attention faster by using GPU memory carefully. |
| [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024) | CC BY 4.0 | A readable description of a mixture-of-experts model where each token uses 2 of 8 experts. |
| [Mamba](https://arxiv.org/abs/2312.00752) (2023), with [code](https://github.com/state-spaces/mamba) | Paper: CC BY 4.0. Code: Apache-2.0 | A state space model that handles long sequences without standard attention. |
| [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024), with [code](https://github.com/fla-org/flash-linear-attention) | Paper: CC BY 4.0. Code: MIT | A linear attention layer used in recent hybrid models, such as Ai2's Olmicro. |
| [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) (2024) | arXiv non-exclusive license (free to read, not openly licensed) | Describes a large, modern mixture-of-experts design in detail. |
| [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Apache-2.0 | Code for building a GPT-style model step by step, in notebooks. |
| [pretrain-index](https://github.com/Sudhendra/pretrain-index) | CC0 1.0 | A large index of pretraining techniques with primary sources, for when you want to go deeper. |

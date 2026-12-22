# Glossary

Short, plain definitions of terms used in this guide. Each links to the page that explains it in more detail.

| Term | Meaning |
|---|---|
| **Activation** | An in-between result inside the model, kept during the forward pass for use in the backward pass. See [hardware](hardware.md#where-memory-goes). |
| **Activation checkpointing** | Throwing away some activations and recomputing them later, to save memory. See [hardware](hardware.md#ways-to-fit-a-bigger-model-or-batch). |
| **Adam, AdamW** | The most common optimizers for LLMs. They keep running averages of each weight's gradient. AdamW adds a better form of weight decay. See [optimizers](optimizers.md#how-adam-works-in-plain-terms). |
| **Attention** | The part of a transformer that lets each token gather information from earlier tokens. See [architectures](architectures.md#how-attention-works-in-plain-terms). |
| **Backward pass** | The step that computes gradients, working back from the loss through the model. |
| **Batch, batch size** | The group of text sequences processed in one training step, and how many there are. |
| **Benchmark** | A fixed set of questions or tasks used to score a model. See [evaluation](evaluation.md). |
| **bfloat16** | A 16-bit number format with the same range as 32-bit floats but less precision. The usual choice for mixed precision. See [hardware](hardware.md#ways-to-fit-a-bigger-model-or-batch). |
| **Bits per byte** | Loss measured per byte of text instead of per token, so models with different tokenizers can be compared. See [evaluation](evaluation.md#loss-perplexity-and-bits-per-byte). |
| **BPE (byte pair encoding)** | A way to build a tokenizer by repeatedly merging the most common pair of tokens. See [tokenizers](tokenizers.md#a-worked-example-of-bpe). |
| **Checkpoint** | A saved copy of the model (and usually the optimizer) during training. |
| **Chinchilla-optimal** | The best balance of model size and data for a fixed compute budget, about 20 tokens per parameter. See [scaling](scaling.md#a-worked-example-counting-compute). |
| **Common Crawl** | A public archive of web pages that most open pretraining data starts from. See [data](data.md). |
| **Compute** | The total number of operations used in training, often estimated as 6 × parameters × tokens. See [scaling](scaling.md#a-worked-example-counting-compute). |
| **Contamination** | When benchmark questions appear in the training data, making scores too high. See [evaluation](evaluation.md#exercise-3-advanced-check-for-contamination). |
| **Cooldown, decay** | The end of training, when the learning rate is lowered. See [optimizers](optimizers.md#a-worked-example-one-learning-rate-schedule). |
| **Deduplication** | Removing copies and near-copies from training data. See [data](data.md#how-deduplication-works). |
| **Embedding** | The vector of numbers that represents a token inside the model. |
| **Epoch** | One full pass through the training data. |
| **Feed-forward layer, MLP** | The part of each transformer block that transforms each token's vector on its own. See [architectures](architectures.md). |
| **Few-shot** | Giving the model a few solved examples in the prompt before the real question. See [evaluation](evaluation.md#how-benchmarks-score-answers). |
| **FLOPs** | Floating point operations: the unit for counting compute. |
| **Forward pass** | Running text through the model to get its predictions and the loss. |
| **Gradient** | For each weight, the direction and amount that would reduce the loss. |
| **Gradient accumulation** | Adding up gradients over several small batches before taking one step, to act like a larger batch. See [hardware](hardware.md#ways-to-fit-a-bigger-model-or-batch). |
| **Gradient clipping** | Limiting the size of the gradient, so one bad batch cannot cause a huge step. |
| **Head** | One of several parallel attention units in a layer. |
| **Held-out data, validation set** | Text the model does not train on, used to measure how well it generalises. |
| **Learning rate** | How big each training step is. The most important setting to tune. See [optimizers](optimizers.md). |
| **Loss** | A number that measures how wrong the model's predictions are. Lower is better. See [evaluation](evaluation.md#loss-perplexity-and-bits-per-byte). |
| **Mixed precision** | Doing most of the maths in 16-bit numbers to save memory and time. See [hardware](hardware.md#ways-to-fit-a-bigger-model-or-batch). |
| **Mixture of experts (MoE)** | A model where each token uses only a few of many feed-forward "experts". See [architectures](architectures.md#common-changes-to-the-original-design). |
| **MFU (model FLOPs utilisation)** | The share of a GPU's peak speed that training actually uses. See [hardware](hardware.md#speed-and-mfu). |
| **MinHash** | A fast way to find near-duplicate documents. See [data](data.md#how-deduplication-works). |
| **Muon** | An optimizer that treats each weight matrix as a whole. See [optimizers](optimizers.md#exercise-2-intermediate-try-muon). |
| **Overfitting** | When a model memorises its training data, so training loss keeps falling while validation loss rises. |
| **Parameter, weight** | One of the numbers the model learns during training. Model size is usually counted in parameters. |
| **Perplexity** | e raised to the loss. Roughly, how many tokens the model is choosing between. See [evaluation](evaluation.md#loss-perplexity-and-bits-per-byte). |
| **Pretraining** | The first and largest stage of training, where a model learns to predict the next token on a large amount of text. |
| **RMSNorm, LayerNorm** | Normalisation steps that keep the numbers inside the model in a stable range. |
| **RoPE (rotary position embeddings)** | A way to tell attention about word order by rotating vectors. See [architectures](architectures.md#exercise-3-advanced-rotary-position-embeddings). |
| **Scaling law** | A formula that predicts loss from model size, data and compute. See [scaling](scaling.md). |
| **Schedule** | How the learning rate changes during training. See [optimizers](optimizers.md#a-worked-example-one-learning-rate-schedule). |
| **Seed** | The starting number for random choices, set so runs can be repeated. |
| **SwiGLU** | A gated feed-forward layer used in many modern models. See [architectures](architectures.md#exercise-2-beginner-swap-in-swiglu). |
| **Token** | A piece of text, such as a word or part of a word, that the model reads as one number. See [tokenizers](tokenizers.md). |
| **Tokenizer** | The tool that turns text into tokens and back. See [tokenizers](tokenizers.md). |
| **Transformer** | The model design behind almost all LLMs. See [architectures](architectures.md). |
| **Vocabulary** | The full set of tokens a tokenizer knows. |
| **Warmup** | The start of training, when the learning rate rises from near zero. See [optimizers](optimizers.md#a-worked-example-one-learning-rate-schedule). |
| **Weight decay** | A small pull of each weight towards zero, which helps training stay stable. |
| **Width** | The length of the vector that represents each token inside the model. Also called the model or embedding dimension. |
| **WSD (warmup, stable, decay)** | A learning-rate schedule that holds the rate constant, then decays it quickly at the end. See [optimizers](optimizers.md#exercise-3-advanced-warmup-stable-decay). |

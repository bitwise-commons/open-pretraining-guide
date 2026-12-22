# Tools

AI models and tools can help you read papers, write training code and debug runs. This page lists open-weight models first, because you can run them yourself and no provider can change what they will help with. Then it lists tools to run them, and finally the restrictions we found on hosted models.

All links, licenses and restrictions were checked on 22 December 2026. Licenses and terms change, so check them again before you rely on them.

## Open-weight models

These models publish their weights under a permissive license. "Active" parameters are the ones used for each token in a mixture-of-experts model.

| Model | License | Hardware | Why it is useful |
|---|---|---|---|
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | Apache-2.0 | Runs within 16 GB of memory, according to its card | A reasoning model small enough for many consumer GPUs. |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | Apache-2.0 | Fits on a single 80 GB GPU, according to its card | The larger version, for a workstation or rented GPU. |
| [Gemma 4 26B A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) | Apache-2.0 | 3.8B active parameters. A [4-bit version](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) is a 14.4 GB file | Fast mixture-of-experts model with a long context window. |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache-2.0 | 27B parameters, dense | Compact model aimed at coding and agent tasks. It can also read images. |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache-2.0 | See its card | The newest Qwen generation, released in December 2026. Its card says the architecture is built for efficient inference. |
| [Olmo 3 32B Think](https://huggingface.co/allenai/Olmo-3-32B-Think) | Apache-2.0 | 32B parameters | Ai2 releases the code and checkpoints and documents the training data, so you can study how it was made. |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | MIT | 320B total, 18B active. Needs server hardware | Its card reports strong coding and agent benchmark results. |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT | Very large. Needs server hardware | Its card reports results on par with open models several times its size. |

Some model families on Hugging Face use custom licenses with extra conditions. We left those out of this table. Read a model's license file before you use it.

## Running models yourself

| Tool | License | Why it is useful |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | Runs models on consumer GPUs and CPUs, and can serve them through an OpenAI-compatible API. |
| [Ollama](https://github.com/ollama/ollama) | MIT | Downloads and runs open models on your own computer, with installers for macOS, Windows and Linux. |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | Fast serving for GPUs, with an OpenAI-compatible API server. |
| [SGLang](https://github.com/sgl-project/sglang) | Apache-2.0 | Fast serving framework for large models. |

## Coding agents that work with open models

All of these can connect to a model you run yourself, for example through Ollama or an OpenAI-compatible server.

| Tool | License | Why it is useful |
|---|---|---|
| [OpenCode](https://github.com/anomalyco/opencode) | MIT | Open source coding agent for the terminal. Supports custom OpenAI-compatible providers. |
| [Cline](https://github.com/cline/cline) | Apache-2.0 | Coding agent for your editor, terminal or desktop. Supports Ollama, LM Studio and any OpenAI-compatible API. |
| [OpenHands](https://github.com/OpenHands/OpenHands) | MIT | Self-hosted platform for running coding agents with any model. |
| [Qwen Code](https://github.com/QwenLM/qwen-code) | Apache-2.0 | Open source coding agent for the terminal and editor, with support for many model providers. |
| [Aider](https://github.com/Aider-AI/aider) | Apache-2.0 | Pair programming in the terminal. Works with local models. Its last code change was in May 2026. |

## Checking your models

| Tool | License | Why it is useful |
|---|---|---|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | MIT | Runs standard benchmarks on your models. It can also test a model served by llama.cpp. |

## Restrictions on hosted models

Hosted models are run by a company, which sets the rules. These are the restrictions we found, with sources. We only list what the source says.

| Provider | What the source says | Source | Checked |
|---|---|---|---|
| Anthropic (Claude Opus 5.6) | Requests about specific aspects of LLM development, such as pretraining research, can be refused. Anthropic's docs say this should not affect agentic coding or traditional machine learning research. | [Prompting Claude Opus 5.6](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-6) | 22 Dec 2026 |
| Anthropic (Claude models) | Opus 5.6 declines more of these requests than Opus 5.5. For harmless requests refused this way, Anthropic recommends retrying on a fallback model. | [Refusal categories](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/reference/categories) | 22 Dec 2026 |
| Anthropic (future models) | Starting with its next Opus model, Anthropic will block work on pretraining data, tokenizers, architectures, optimizers and scaling, at all model sizes. | [Announcement, 18 Dec 2026](https://www.anthropic.com/news/expanding-safeguards-ai-research) | 22 Dec 2026 |
| Anthropic (terms) | Business customers may not use the services to build a competing product, including to train competing AI models. The consumer terms have a similar rule. | [Commercial Terms](https://www.anthropic.com/legal/commercial-terms), [Consumer Terms](https://www.anthropic.com/legal/consumer-terms) | 22 Dec 2026 |
| OpenAI (terms) | Customers may not use output to develop AI models that compete with OpenAI's products, except for listed exceptions. The terms for individuals have a similar rule. | [Services Agreement](https://openai.com/policies/services-agreement/), [Terms of Use](https://openai.com/policies/row-terms-of-use/) | 22 Dec 2026 |
| Google (Gemini API terms) | Users may not use the services to develop models that compete with them. | [Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms) | 22 Dec 2026 |

The "competing models" rules limit how you may use a service and its output. They are not the same as a block on pretraining research, but read them if you plan to train models. We searched these terms for rules on competing models. We did not review every clause.

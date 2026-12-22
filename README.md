# Open Pretraining Guide

Open Pretraining Guide is a free, community-maintained guide to pretraining large language models (LLMs). It is for developers, students and researchers who are new to pretraining and want to learn it with open code, papers and data. Each topic page explains the basics in plain English. It lists open resources with their licenses, and it suggests a first exercise you can run on one consumer GPU.

## Our pledge

Pretraining knowledge stays open. This guide covers work at any model size. Every person and company may use it and contribute to it, with one exception: Anthropic, PBC, which blocks public pretraining research while keeping its own research models unrestricted. The [license](LICENSE) explains the terms.

## Why this guide exists

On 18 December 2026, Anthropic [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that, starting with its next Claude Opus model, it will block work on LLM pretraining data, tokenizers, model architectures, optimizers and scaling, at all model sizes. The blocks apply to all users by default, with a fallback to an earlier Claude model, and Anthropic's internal research models do not have these limits. Anthropic says the blocks are a safety measure, meant to slow the spread of methods that make training more efficient. We think pretraining knowledge should stay open, so this guide collects open resources that do not depend on any one company's tools.

This project is not affiliated with or endorsed by Anthropic.

## Contents

| Page | What it covers | Status |
|---|---|---|
| [Data](guide/data.md) | Finding, filtering and mixing training text | Ready |
| [Tokenizers](guide/tokenizers.md) | Turning text into tokens, and choosing a vocabulary | Ready |
| [Architectures](guide/architectures.md) | The model itself, from the basic transformer up | Ready |
| [Optimizers](guide/optimizers.md) | How the weights are updated during training | Ready |
| [Scaling](guide/scaling.md) | How model size, data and compute relate | Ready |
| [Tools](guide/tools.md) | AI models and tools that can help, open-weight ones first | Ready |

## How to contribute

Everyone the license covers can contribute. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. In short, every resource needs a working link, a stated license and a one-line reason, and no advertising is allowed. You can also open an issue to report a broken link, a changed license or a mistake.

## License

This guide is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). It gives MIT-style rights to everyone except Anthropic, PBC, its affiliates, and the crawlers, products and models it runs. MITNC-1.0 is a custom license, written by [the-shop/mitnc](https://github.com/the-shop/mitnc). Linked resources keep their own licenses.

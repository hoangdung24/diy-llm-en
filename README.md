# Diy-LLM (English Edition)

An English edition of [Diy-LLM](https://github.com/datawhalechina/diy-llm), a hands-on tutorial
about how to build a large language model. [Datawhale](https://github.com/datawhalechina) wrote
the original in Chinese, based on the [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)
course.

## Contents

| Chapter | File | Topic |
|---|---|---|
| Foreword | [`src/content/docs/foreword.md`](src/content/docs/foreword.md) | Background, learning path, and prerequisites |
| 1 | [`src/content/docs/chapter1-tooling.md`](src/content/docs/chapter1-tooling.md) | Experiment tracking with Weights & Biases |
| 2 | [`src/content/docs/chapter2-tokenizer.md`](src/content/docs/chapter2-tokenizer.md) | Tokenizers and the BPE algorithm |
| 3 | [`src/content/docs/chapter3-pytorch-and-resource-accounting.md`](src/content/docs/chapter3-pytorch-and-resource-accounting.md) | Mixed precision, gradient accumulation, FLOPs and memory |
| 4 | [`src/content/docs/chapter4-architecture-and-training-details.md`](src/content/docs/chapter4-architecture-and-training-details.md) | RoPE, RMSNorm, SwiGLU, AdamW, and schedules |
| 5 | [`src/content/docs/chapter5-mixture-of-experts.md`](src/content/docs/chapter5-mixture-of-experts.md) | Attention improvements and mixture of experts |
| 6 | [`src/content/docs/chapter6-gpu-and-optimization.md`](src/content/docs/chapter6-gpu-and-optimization.md) | GPUs, memory bandwidth, and Flash Attention |
| 7 | [`src/content/docs/chapter7-gpu-high-performance-programming.md`](src/content/docs/chapter7-gpu-high-performance-programming.md) | CUDA, tensor cores, and Triton |
| 8 | [`src/content/docs/chapter8-distributed-training.md`](src/content/docs/chapter8-distributed-training.md) | Data, tensor, and pipeline parallelism |
| 9 | [`src/content/docs/chapter9-scaling-laws.md`](src/content/docs/chapter9-scaling-laws.md) | Chinchilla, compute-optimal training, and schedules |
| 10 | [`src/content/docs/chapter10-inference.md`](src/content/docs/chapter10-inference.md) | KV cache, speculative decoding, and quantization |
| 11 | [`src/content/docs/chapter11-data-engineering.md`](src/content/docs/chapter11-data-engineering.md) | Filtering, deduplication, and data mixing |
| 12 | [`src/content/docs/chapter12-evaluation-and-benchmarks.md`](src/content/docs/chapter12-evaluation-and-benchmarks.md) | Benchmarks and leaderboards |
| 13 | [`src/content/docs/chapter13-training-pipeline.md`](src/content/docs/chapter13-training-pipeline.md) | Pretraining, SFT, DPO, and RLHF |
| 14 | [`src/content/docs/chapter14-rlvr.md`](src/content/docs/chapter14-rlvr.md) | GRPO and reinforcement learning with verifiable rewards |
| 15 | [`src/content/docs/chapter15-multimodal-models.md`](src/content/docs/chapter15-multimodal-models.md) | CLIP, SigLIP, LLaVA, and Qwen-VL |
| 16 | [`src/content/docs/chapter16-what-is-llm-reasoning.md`](src/content/docs/chapter16-what-is-llm-reasoning.md), [`src/content/docs/chapter16-llm-future-lecun.md`](src/content/docs/chapter16-llm-future-lecun.md) | Reasoning and world models |

## Website

The site uses [Astro](https://astro.build) and [Starlight](https://starlight.astro.build). It
publishes the chapters online and deploys to Cloudflare Workers as static assets.

```bash
npm install
npm run dev       # local dev server
npm run build     # build to dist/
npm run deploy    # build and deploy with wrangler
```

Math renders with KaTeX through `remark-math` and `rehype-katex`. All chapter images live in
`public/images/` with ASCII file names.

## Writing style

All prose uses the simple-english style (ASD-STE100 Plain mode): short sentences, active voice,
simple tenses, one word one meaning. Run `npm run lint:ste` to check the chapters.

## Notes on the edition

- Chapters 2 to 16 and the Foreword come from the upstream English translation. Chapter 1 was
  translated for this edition.
- Code blocks stay as they appear in the original.
- Chapter images were downloaded and renamed so the site does not depend on GitHub at runtime.
- Reference citations stay as they appear in the original.

## License

The original Diy-LLM tutorial is licensed under CC BY-NC-SA 4.0 by Datawhale. This edition
follows the same license. See [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/).

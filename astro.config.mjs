// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// https://astro.build/config
export default defineConfig({
	site: 'https://diy-llm-en.hoangdung24.workers.dev',
	markdown: {
		// Sätteri, Astro 7's default processor, has no remark/rehype hooks, so switch
		// to unified to get remark-math + rehype-katex for KaTeX math blocks.
		processor: unified({
			remarkPlugins: [remarkMath],
			rehypePlugins: [rehypeKatex],
		}),
	},
	build: {
		// Inline all page CSS into the HTML. The stylesheet is ~18KB of
		// render-blocking CSS on every page, so a request costs more than the bytes.
		inlineStylesheets: 'always',
	},
	integrations: [
		starlight({
			title: 'Diy-LLM',
			description: 'English edition of the Diy-LLM tutorial (datawhalechina/diy-llm)',
			customCss: ['./src/styles/custom.css'],
			components: {
				// Injects the font preload <link> into every page's <head>.
				Head: './src/components/Head.astro',
			},
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/datawhalechina/diy-llm' }],
			sidebar: [
				{
					label: 'Diy-LLM (English)',
					items: [
						{ label: 'Foreword', slug: 'foreword' },
						{ label: 'Ch 1: Tooling', slug: 'chapter1-tooling' },
						{ label: 'Ch 2: Tokenizer', slug: 'chapter2-tokenizer' },
						{ label: 'Ch 3: PyTorch and Resource Accounting', slug: 'chapter3-pytorch-and-resource-accounting' },
						{ label: 'Ch 4: Architecture and Training Details', slug: 'chapter4-architecture-and-training-details' },
						{ label: 'Ch 5: Attention Improvements and Mixture of Experts', slug: 'chapter5-mixture-of-experts' },
						{ label: 'Ch 6: GPU and Related Optimization', slug: 'chapter6-gpu-and-optimization' },
						{ label: 'Ch 7: GPU High Performance Programming', slug: 'chapter7-gpu-high-performance-programming' },
						{ label: 'Ch 8: Distributed Training', slug: 'chapter8-distributed-training' },
						{ label: 'Ch 9: Scaling Laws', slug: 'chapter9-scaling-laws' },
						{ label: 'Ch 10: Inference', slug: 'chapter10-inference' },
						{ label: 'Ch 11: Data Engineering', slug: 'chapter11-data-engineering' },
						{ label: 'Ch 12: Evaluation and Benchmarks', slug: 'chapter12-evaluation-and-benchmarks' },
						{ label: 'Ch 13: Basic Training Pipeline for LLMs', slug: 'chapter13-training-pipeline' },
						{ label: 'Ch 14: Reinforcement Learning with Verifiable Rewards', slug: 'chapter14-rlvr' },
						{ label: 'Ch 15: Multimodal Models', slug: 'chapter15-multimodal-models' },
						{
							label: 'Ch 16: Extended Content',
							items: [
								{ label: '1. What is LLM Reasoning?', slug: 'chapter16-what-is-llm-reasoning' },
								{ label: '2. LLM Future - LeCun', slug: 'chapter16-llm-future-lecun' },
							],
						},
					],
				},
			],
		}),
		sitemap(),
	],
});

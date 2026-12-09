---
title: "Foreword"
description: "Why this course exists, who it is for, and how to study it."
---

In late 2022, large language models entered the public eye. ChatGPT led the way and sped up the
pace of AI development. Since then, models such as GPT-4, DeepSeek-R1, and Qwen have continued
to expand what people believe AI can do. Large language models (LLMs) became the center of
research in natural language processing and in artificial intelligence. Academia, industry,
internet companies, and older sectors all use the technology. Large model technology changes
how people learn, work, and create.

LLMs did not appear in a vacuum. They rest on a long history of research. Natural language
processing passed through several stages: symbolism, statistical learning, and deep learning.
It then moved to pretrained language models such as BERT and GPT. Large-scale training on
unlabeled data gave those models strong language understanding. As parameters, data, and
compute grew, researchers found new training methods, including instruction fine-tuning and
reinforcement learning alignment. Models kept improving at understanding, reasoning, and
generation. This work started the current era of large language models.

The fast growth also brought new challenges. Building and training an LLM is harder than a
traditional machine learning task. It needs model architecture design and several complex
steps: data engineering, distributed training, GPU performance optimization, inference system
design, and model evaluation. Learners meet two problems. First, the theory base is large and
complex. Second, good practical learning paths are rare.

This course answers that gap. The original CS336 course is demanding, and many learners failed
to work through it. We built this course so a reader can understand the theory and also build
and train a model. We call it an "LLM Alchemy Workshop". Training a large model is often
compared to alchemy: the data is the raw material, the compute is the furnace, and the
hyperparameters come down to feel. Our goal is to separate each ingredient and each step, so
the folklore becomes principles that you can reproduce.

The course keeps the technical depth of the original. It also reorganizes the knowledge
framework. It covers core theory such as the Transformer architecture, scaling laws, training
workflows, and alignment methods. It also explores the main engineering problems: GPU
programming, high-performance optimization, and distributed training and inference. The course
adds real-world examples from the open-source model ecosystem and from common engineering
practice.

The course uses a code-driven method. Theory is the first step. The key to understanding large
models is hands-on practice. For that reason the course includes a series of progressive
assignments. You implement a tokenizer, build a language model architecture, then work on data
processing, system optimization, and model alignment. The assignments guide you through the
full training and evaluation process. After the course you will know what large language models
are and how to build them.

By the end you will have a full knowledge framework. You will understand the core principles of
LLMs and can take part in real large model engineering. You will cover data preparation, model
training, system optimization, evaluation, and deployment. These skills give you a solid
technical base for research or for industrial large model work.

## I. Course goals and audience

This course covers the core principles and the engineering practice of large language models.
The topics include model architecture, training methods, system optimization, data engineering,
and model evaluation. The course teaches both theory and engineering skills. The goal is to
help you master the large model technology stack and build and train a language model from
scratch.

The course suits learners with some technical background. Before you start, make sure that you
can write Python and handle basic software engineering: code organization, debugging, and
experiment management. You also need a basic understanding of deep learning: neural network
architectures, backpropagation, and optimization algorithms. If you know PyTorch and have a
foundation in linear algebra, probability and statistics, and calculus, the course is easier.
A basic knowledge of GPU computing or CUDA helps with the system optimization chapters. It is
not required. The course introduces each topic step by step.

## II. Course structure

Most tutorials stop at the basic components of a large model. They skip data processing,
resource estimation, GPU principles, distributed training, model evaluation, and reinforcement
learning. This course covers the full pipeline. That is its main difference.

The course follows the complete workflow of building a large model system. It has three layers.
The first layer covers the basic components: tokenizers, the Transformer architecture, and
training primitives. The second layer covers the system: mixture of experts (MoE),
high-performance GPU programming, distributed training, and scaling laws. The third layer
covers the full training pipeline: data engineering, the training workflow, alignment methods,
evaluation, and inference optimization. Each layer builds on the one before it.

## III. How to learn

Combine theory with practice. The best way to understand large models is not to read
documentation alone. Write code, run experiments, and analyze the results. The assignments start
with basic parts, such as a tokenizer and a language model from scratch. They then move to
system optimization, data processing, model tuning, and model evaluation. Complete each
assignment and try different configurations and parameters. This practice shows you how model
design relates to system implementation.

The field changes fast. New methods, architectures, and tools appear often. While you study the
course, keep up with new work. Read recent papers, follow open-source communities, and join
technical discussions. This keeps your knowledge current.

## IV. Conclusion

Keep patience and a spirit of exploration. Building a large model is complex and systematic. It
needs constant experimentation, debugging, and optimization. Difficulties are normal. They are
also how you learn the principles behind the technology. When you can build and train a language
model from scratch, you gain more than knowledge. You gain the ability to solve complex
engineering problems.

Large model technology still changes every year, in both architectures and methods. This course
helps you understand current technology and also build the skill to keep exploring.

Welcome to the ranks of large model developers. Use this course as a stepping stone into the
world of LLMs.

**Welcome to this "LLM Alchemy Workshop". Build the craft of large models step by step through
experimentation, debugging, and reflection.**

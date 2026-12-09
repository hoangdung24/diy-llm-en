---
title: "Chapter 12: Evaluation and Benchmarks"
description: "MMLU, HumanEval, HELM, C-Eval, AlpacaEval, and arena-style leaderboards."
---

The core question of evaluation is: how "good" is a fixed model? This looks like a simple scoring problem. In fact, it is a deep and complex engineering challenge. Evaluation measures the performance of current models. It also shapes the development direction of future models. This chapter starts with what you see on the surface. Then it explains the methods, the challenges, and the pitfalls of evaluation.

## 12.1 Introduction

When you open any LLM evaluation website or paper, what do you see first?

### Benchmark Scores

This is the most common form of evaluation. When major models are released, they all report scores on a set of standard benchmarks. For example:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-1-deepseek-r1-03aa71.png"  alt="DeepSeek-R1 benchmark performance" />
   <p>Figure 12.1 DeepSeek-R1 benchmark performance</p>
</div>

[DeepSeek-R1 paper Figure 1 reported benchmark performance](https://arxiv.org/pdf/2501.12948). It shows the performance of DeepSeek-R1 on benchmarks like AIME 2024, Codeforces, GPQA Diamond, and MATH 500.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-2-llama4-bcd511.png"  alt="Llama 4 benchmark performance" />
   <p>Figure 12.2 Llama 4 benchmark performance</p>
</div>

[Llama 4 Behemoth instruction-tuned version benchmark performance](https://ai.meta.com/blog/llama-4-multimodal-intelligence/), showing its performance on MMLU-Pro, MATH500, GPQA, and other benchmarks.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-3-olmo-cb25b4.webp"  alt="OLMo benchmark performance" />
   <p>Figure 12.3 OLMo benchmark performance</p>
</div>

[Allen AI team's OLMo-2-32B model benchmark performance](https://allenai.org/blog/olmo2-32B), primarily evaluated on MATH, MMLU, DROP, and GSM8k.

Most language models are evaluated on roughly the same benchmarks, but the sets are not identical. So what exactly are these benchmarks? And what do these numbers mean?

Below is an example from the [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard) website. It shows the performance rankings of different models across multiple benchmarks:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-4-helm-capibities.webp"  alt="Performance rankings of different models on the HELM website" />
   <p>Figure 12.4 Performance rankings of different models on the HELM website</p>
</div>

In addition, many similar LLM leaderboards exist in China. OpenCompass is an open LLM evaluation system. The Shanghai Artificial Intelligence Laboratory launched it in August 2023:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-5-opencompass-c4d473.webp"  alt="Performance rankings on the Sinan OpenCompass website" />
   <p>Figure 12.5 Performance rankings on the Sinan OpenCompass website</p>
</div>

[SuperCLUE](https://superclueai.com/homepage) is an independent third-party AI evaluation organization in China. It comes from the CLUE open-source community, launched in 2019.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-6-superclue.webp"  alt="Performance rankings on the SuperCLUE website" />
   <p>Figure 12.6 Performance rankings on the SuperCLUE website</p>
</div>

### Cost and Value

Evaluation cannot only look at capability. Cost and inference speed are also key dimensions. Another example comes from the [Artificial Analysis](https://artificialanalysis.ai/) website. It evaluates models from three angles: intelligence, inference speed, and price.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-7-artificial-analysis.webp"  alt="Performance rankings on the Artificial Analysis website" />
   <p>Figure 12.7 Performance rankings on the Artificial Analysis website</p>
</div>

Sites like Artificial Analysis combine model performance with the cost per token. They plot a Pareto Frontier. This reveals a reality. Top-tier models (like O3) are powerful but expensive. Some lower-ranked models can reach a better balance between performance and cost. The intelligence index includes many benchmarks. The set is MMLU-Pro, GPQA Diamond, Humanity's Last Exam, LiveCodeBench, SciCode, AIME 2025, IFBench, AA-LCR, Terminal-Bench Hard, and τ²-Bench Telecom.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-8-intelligence-vs-cost-to-run-artificial-analysis-intelligence-index-12-dec-25.webp"  alt="Performance vs. cost comparison on the Artificial Analysis website" />
   <p>Figure 12.8 Performance vs. cost comparison on the Artificial Analysis website</p>
</div>

### User Choice and Market Feedback

Another form of "evaluation" is what users choose in practice. The [OpenRouter](https://openrouter.ai/rankings) website routes traffic to different models. So it collects large amounts of user preference data. The "usage" leaderboard shows that OpenAI, Anthropic, Google, and the Chinese DeepSeek and Qwen models dominate. This shows that "being widely used" is itself a strong indicator of "goodness."

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-9-token-81fb25.webp"  alt="Token usage leaderboard by vendor" />
   <p>Figure 12.9 Token usage leaderboard by vendor</p>
</div>

Another very popular evaluation leaderboard is [Chatbot Arena](https://huggingface.co/spaces/lmarena-ai/lmarena-leaderboard). LMSYS Org launched it. Its biggest feature is an **anonymous blind test** mechanism. It pairs models at random. Then it quantifies capability through **user voting**, combined with an Elo rating system. Researchers from UC Berkeley, UC San Diego, and Carnegie Mellon University developed it together.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-10-chatbot-arera.webp"  alt="Chatbot Arena leaderboard" />
   <p>Figure 12.10 Chatbot Arena leaderboard</p>
</div>

### Subjective Evaluation and Community Word-of-Mouth

Finally, there are the "vibes" from social media (such as X). People share amazing model demonstrations. These informal, emotional evaluations are also a side source for assessing model capabilities.

However, as [Andrej Karpathy](https://x.com/karpathy/status/1896266683301659068) points out, we currently face an "evaluation crisis."

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-11-andrej-karpathy-1b8b2e.webp"  alt="Andrej Karpathy's views on current evaluation problems" />
   <p>Figure 12.11 Andrej Karpathy's views on current evaluation problems</p>
</div>

> My feeling is that we're currently facing an evaluation crisis. I really don't know which metrics to look at anymore. MMLU was a good and useful benchmark for several years, but that period has long ended. SWE-Bench Verified (based on real, practical, and verified problems) I really like and it's excellent, but its coverage is too narrow. Chatbot Arena has been over-focused on (partially perhaps my fault?), to the point where major LLM labs have started severely overfitting it — the methods include prompt mining from API requests, repeatedly testing with large private evaluation sets, and worse, even directly using leaderboard rankings as training supervision signals. I think it barely still works for now, since there's no clear "better" alternative, but its signal quality seems to be declining. Some private evaluation sets have now appeared; combining them into an ensemble evaluation system may be a promising path forward. In the absence of good comprehensive evaluation methods, I've tried turning to "vibe checks," but now I worry this approach is misleading — it easily brings confirmation bias, too-small sample sizes, and is truly unreliable. In short, my feeling is: I really don't know how good these models are anymore.

Many mainstream benchmarks (like MMLU) are now either saturated, gamed, or both. People also question Chatbot Arena because of commercial interests. We hold massive amounts of data and rankings. Yet we lack a clear, reliable, and widely accepted evaluation standard.

## 12.2 How to Think About Evaluation

Evaluation is by no means a mechanical scripted process. It is a framework that needs careful thought. Its design must serve a clear purpose.

> Core principle: There is no single "correct" evaluation.

The meaning of evaluation depends on the question you want to answer:

- For end users/enterprises: Which model do I buy to meet my specific needs?
- For researchers: Do we make scientific progress on the raw capabilities of the model?
- For policymakers/safety agencies: What are the benefits and risks of current models?
- For model developers: How do I improve my model? Which interventions are effective?

To translate abstract goals into concrete evaluation plans, we need to think about four key aspects:

### What is the input?

- Where do the prompts come from? What usage scenarios do they cover?
- Do we include representative difficult samples from the long-tail distribution?
- Does the input need to adapt to the model? In multi-turn dialogue, evaluation becomes dynamic.

### How to call the model?

- How to prompt? Zero-shot, few-shot, or Chain-of-Thought?
- Can the model use external tools?
- Do we evaluate the language model itself, or a complete system with agent scaffolding?

### How to evaluate the output?

- Is the reference answer accurate?
- What metrics? pass@1 vs pass@10 for code generation?
- How to account for cost? A larger but only slightly better model is not always worth its cost.
- How to handle asymmetric errors? Hallucination costs are far higher in healthcare, finance, and law.
- How to evaluate open-domain generation? Common practices: human evaluation, LLM-as-a-judge, proxy metrics, A/B testing.

### How to interpret the results?

* What does a 91% score mean? Is it good enough for deployment?
* How to determine true generalization vs. memorization?
* What exactly do we evaluate: the product model, the complete system, or the research method?

If you ignore these questions and base your judgments on a single score, you commit the biggest pitfall in evaluation.

## 12.3 Perplexity

### 12.3.1 What is Perplexity?

The essence of a language model is a probability distribution p(x) over token sequences. Perplexity measures the ability of the model to assign high probability to a dataset. During pre-training, the goal of the model is to minimize perplexity on the training set. The smaller the value, the better.

$$
\text{Perplexity} = \left( \frac{1}{p(D)} \right)^{1/N}
$$

Where $p(D)$ is the joint probability of all sentences in dataset $D$, and $|D|$ is the total number of tokens.

### 12.3.2 Why Use a Test Set?

To evaluate whether the model has truly "learned the language," we must measure perplexity on **unseen data (test set)**. This reflects the generalization ability of the model.

> ⚠️ Note: Don't only look at training set perplexity, otherwise it's easy to overfit!

### 12.3.3 Classic Benchmark Datasets

| Dataset | Characteristics |
|--------|------|
| **Penn Treebank (PTB)** | Small scale, WSJ corpus, early RNN/LSTM experiments |
| **WikiText-103** | Large-scale Wikipedia-based English corpus |
| **One Billion Word Benchmark (1BW)** | From MT datasets, large vocabulary, highly challenging |

> 🎯 These datasets were once the "gold standard" for measuring model performance.

### 12.3.4 History and Evolution

In 2016, Jozefowicz et al. reduced perplexity on 1BW from 51.3 to 30.0 with a pure CNN+LSTM architecture. This was a significant breakthrough at the time.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-12-cnn-lstm-335953.png"  alt="CNN+LSTM architecture significantly reduces perplexity" />
   <p>Figure 12.12 CNN+LSTM architecture significantly reduces perplexity</p>
</div>

OpenAI released GPT-2 in [《Language Models are Unsupervised Multitask Learners》](https://cdn.openai.com/better-language-models/). OpenAI trained GPT-2 on WebText (~40GB from Reddit links). It performed well on zero-shot evaluation across standard datasets. This is "out-of-distribution" evaluation, because the training and test data come from different sources. But GPT-2 performed well. This shows that large-scale, diverse training data brings strong generalization.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-13-gpt-2zero-shot-a62088.png"  alt="GPT-2 zero-shot evaluation" />
   <p>Figure 12.13 GPT-2 zero-shot evaluation</p>
</div>

Key findings from GPT-2:
- Larger models give lower perplexity, so they fit the language distribution better
- On some tasks, accuracy improves with model size, so language modeling ability transfers to downstream tasks
- On 1BW, the improvements for large models are smaller, so the dataset is more difficult or close to its limit

### 12.3.5 Why Perplexity Still Matters

- **Smoother, suitable for fitting scaling laws**: The accuracy of downstream tasks fluctuates, while perplexity changes continuously
- **Strong generality, applicable to any text**: No need for labeled data
- **Extensible to conditional perplexity**: Can reflect model ability on specific tasks

📌 So, perplexity is not only a training objective. It is also an important tool for analyzing the intrinsic capabilities of the model.

### 12.3.6 Pitfalls of Using Perplexity

Perplexity evaluation needs the model to output per-token probability distributions. This relies on model internals and introduces trust issues. It is more suitable for scenarios where researchers control the model architecture and training process themselves.

### 12.3.7 The "Perplexity Maximalist" Philosophical View

An idealist view: if you model the true distribution t perfectly, you solve all language tasks. In reality, we do not need to model the entire language distribution perfectly. Blindly pursuing the lowest perplexity can waste resources.

### 12.3.8 Downstream Tasks That Reflect True Understanding

**Cloze Tasks** (LAMBADA): Given a passage of context, predict a single masked target word. This task needs an understanding of local grammar. It also needs an understanding of long-distance dependencies, semantic coherence, and world knowledge. It focuses only on the prediction quality at a key position, not the entire sentence. So, cloze tasks can be seen as "local perplexity."

From the [LAMBADA](https://arxiv.org/abs/1606.06031) dataset, three concrete examples:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-14-lambada-4ab793.png"  alt="Three examples from the LAMBADA cloze task" />
   <p>Figure 12.14 Three examples from the LAMBADA cloze task</p>
</div>

✅ Example 1
> Context: "Yes, I thought I was going to lose the baby." … "This baby wasn't exactly planned for."
Target sentence: "Do you honestly think that I would want you to have a _____?"
Correct answer: miscarriage

✅ Example 2
> Context: "Why?" … "He was a great craftsman," said Heather. "That he was," said Flannery.
Target sentence: "And Polish, to boot," said ______.
Correct answer: Gabriel

✅ Example 3
> Context: Preston had been the last person to wear those chains...
Target sentence: Sergei looked at me, surprised by my low, raspy please, but he put down the _____.
Correct answer: chains

**Commonsense Reasoning** (HellaSwag): [HellaSwag](https://arxiv.org/pdf/1905.07830) is a commonsense reasoning task. The task gives a video clip or a text description (premise) and four options (A, B, C, D). The model must select the most commonsensical, most natural, most likely next action. It emphasizes everyday commonsense reasoning and behavioral plausibility judgment.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-15-hellaswag-11f562.webp"  alt="HellaSwag commonsense reasoning example" />
   <p>Figure 12.15 HellaSwag commonsense reasoning example</p>
</div>

✅ Example 1: Bathing a Dog
> A woman is standing outside holding a bucket with a dog beside her. The dog runs around trying to avoid the bath. She...
> A. rinses the bucket with soap, then blow-dries the dog's head.
> B. uses a hose to keep it from getting wet.
> C. gets the dog wet, and it runs off again. ← Correct
> D. gets in the bathtub with the dog.

Analysis: In reality, dogs typically hate baths. The owner splashes water and the dog runs away. So "gets wet → dog runs" is the most common, most natural flow. A, B, and D either violate common sense or are not reasonable. A dog cannot obediently get its head blow-dried. Nobody uses a hose to "prevent" a dog from getting wet.

✅ Example 2: Traffic Rules
> At a stop sign or red light, you must come to a complete stop... If you stop at a red light, proceed after the light turns green...
> A. Stop for no more than two seconds...
> B. After coming to a complete stop, turn off your turn signal...
> C. Stay away from oncoming traffic...
> D. If there is a white stop line in your lane, stop before this line. Wait for all vehicles to pass before crossing the intersection. ← Correct

Analysis: D describes standard traffic rules: stop before the white line, make sure of safety, then proceed. A is wrong (you must stop sufficiently at red lights). B is irrelevant (the turn signal does not apply in this scenario). C is vague ("stay away from oncoming traffic" is not the core operation at a red light).

HellaSwag can be seen as "perplexity in context." The model does not need to output probabilities. But its choice shows its internal probability estimate of "which ending is most likely."

## 12.4 Knowledge Benchmarks

### MMLU (Massive Multitask Language Understanding)

[MMLU](https://arxiv.org/pdf/2009.03300.pdf) contains multiple-choice questions across 57 disciplines (from math and history to law and ethics). Students collected the questions from the web. It focuses more on knowledge than on language understanding.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-16-gpt-3mmlu-af7067.webp"  alt="GPT-3 few-shot prompting on MMLU" />
   <p>Figure 12.16 GPT-3 few-shot prompting on MMLU</p>
</div>

At first, people evaluated MMLU with GPT-3 few-shot prompting. The largest X-Large model scored below 0.5. The strongest LLMs now reach 90+ on MMLU. Top models (e.g., Gemini 3 Pro Preview) on [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/mmlu_pro) have reached 90.3% accuracy.

### MMLU-Pro

[MMLU-Pro](https://arxiv.org/abs/2406.01574) is an improved version. It removes noisy or overly simple questions and increases options from 4 to 10. Model accuracy drops significantly, so this alleviates saturation. People typically evaluate MMLU-Pro with Chain-of-Thought (CoT).

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-17-mmlu-prommlu-eb9f14.webp"  alt="MMLU-Pro vs. MMLU comparison" />
   <p>Figure 12.17 MMLU-Pro vs. MMLU comparison</p>
</div>

### GPQA (Graduate-Level Google-Proof Q&A)

[GPQA](https://arxiv.org/abs/2311.12022) features high-difficulty questions designed by 61 PhDs through the Upwork platform. The goal: create "Google-proof" questions that non-experts find hard to answer, even with 30 minutes of Google searching.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-18-mmlu-prommlu-6694d4.webp"  alt="GPQA benchmark overview" />
   <p>Figure 12.18 GPQA benchmark overview</p>
</div>

- PhD-level experts achieve 65% accuracy
- Non-experts with Google access reach 34% in 30 minutes
- GPT-4 achieves 39%
- Top models (Gemini 3 Pro Preview) on [HELM](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/gpqa) now reach 80.3%

### Humanity's Last Exam

[Humanity's Last Exam](https://arxiv.org/abs/2501.14249) is an ambitious project with 2,500 multimodal, multidisciplinary multiple-choice and short-answer questions. A $500K prize pool incentivized community contributions. Frontier LLMs filtered out overly simple questions, followed by multi-stage review. Limitations: the question collection process can have severe selection bias. Also, question types stay limited to "exam" formats with standard answers.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-19-humanity-s-last-exam-477d59.webp"  alt="Humanity's Last Exam collection and filtering pipeline" />
   <p>Figure 12.19 Humanity's Last Exam collection and filtering pipeline</p>
</div>

Top models (Gemini 3 Pro Preview) at https://agi.safe.ai/ have reached 38.3% accuracy.

## 12.5 Instruction-Following Benchmarks

### Chatbot Arena

Anonymous blind test + ELO rating. Real users submit prompts. They receive responses from two anonymous models at the same time. Then they choose the better one. Advantages: dynamic input, fits new models. Issues: the evaluators are website visitors, so samples can be biased. People can also manipulate ELO scores strategically.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-20-chatbot-arena-9f3a35.webp"  alt="Chatbot Arena leaderboard" />
   <p>Figure 12.20 Chatbot Arena leaderboard</p>
</div>

On its [leaderboard](https://huggingface.co/spaces/lmarena-ai/chatbot-arena-leaderboard), the current best performer is Gemini 3 Pro with an Arena Score of 1,492. Arena Score is a statistically calibrated capability score. Its numerical differences directly match the win rate of the model in human preference blind tests.

### IFEval

[IFEval](https://arxiv.org/abs/2311.07911) uses automatically verifiable constraints (e.g., "response must contain at least 5 sentences") to test models. Advantages: high automation. Limitations: it only evaluates constraint compliance, not semantic quality. Also, the constraints can be overly artificial.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-21-ifeval-537eba.webp"  alt="IFEval detailed instruction descriptions" />
   <p>Figure 12.21 IFEval detailed instruction descriptions</p>
</div>

On HELM's [Leaderboard IFEval](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/ifeval), frontier models achieve 0.951 accuracy.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-22-helmifeval-c31eb5.webp"  alt="HELM IFEval leaderboard" />
   <p>Figure 12.22 HELM IFEval leaderboard</p>
</div>

### AlpacaEval

[AlpacaEval](https://tatsu-lab.github.io/alpaca_eval/) includes 805 instructions from various sources. It uses a strong LLM (e.g., GPT-4) as judge. The judge decides whether the response of the candidate model is better than the response of GPT-4 itself. Then it computes the win rate. Advantages: high automation, handles open-domain responses. Issues: judge bias. Early versions were easy to fool with answer length and other surface features.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-23-alpacaeval-d4bab1.webp"  alt="AlpacaEval leaderboard" />
   <p>Figure 12.23 AlpacaEval leaderboard</p>
</div>

### WildBench

[WildBench](https://arxiv.org/pdf/2406.04770) samples evaluation sets from over 1 million real human-AI conversations. It uses GPT-4-Turbo as judge with checklists, so it covers many evaluation dimensions. Results are highly correlated with Chatbot Arena (correlation coefficient 0.95). People regard it as the "de facto" validation standard for the effectiveness of a new benchmark.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-24-wildbench-4918dd.webp"  alt="WildBench construction pipeline" />
   <p>Figure 12.24 WildBench construction pipeline</p>
</div>

On HELM's [Leaderboard WildBench](https://crfm.stanford.edu/helm/capabilities/latest/#/leaderboard/wildbench), frontier models achieve 0.866 accuracy.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-25-helmwildbench-95e7e3.webp"  alt="HELM WildBench leaderboard" />
   <p>Figure 12.25 HELM WildBench leaderboard</p>
</div>

## 12.6 Agent Benchmarks

### SWE-Bench

[SWE-Bench](https://arxiv.org/abs/2310.06770) contains 2,294 tasks across 12 Python codebases. Given a GitHub issue description, the model submits a PR that passes unit tests. The evaluation directly runs unit tests to make sure that the fix succeeded.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-26-swebench-484e46.webp"  alt="SWE-Bench evaluation pipeline" />
   <p>Figure 12.26 SWE-Bench evaluation pipeline</p>
</div>

### CyBench

[CyBench](https://arxiv.org/abs/2408.08926) completes 40 cybersecurity "Capture The Flag" (CTF) challenges. Human "first-solve time" measures task difficulty. Some tasks are extremely challenging for humans (up to 24 hours).

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-27-cybench-379cfb.webp"  alt="CyBench evaluation pipeline" />
   <p>Figure 12.27 CyBench evaluation pipeline</p>
</div>

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-28-cybench-e809b7.webp"  alt="CyBench leaderboard" />
   <p>Figure 12.28 CyBench leaderboard</p>
</div>

### MLEBench

[MLEBench](https://arxiv.org/abs/2410.07095) automates participation in 75 Kaggle ML competitions. This includes data processing, model training, hyperparameter tuning, and result submission. Best models win any medal at under 20%.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-29-mlebench-d40e37.png"  alt="MLEBench evaluation pipeline" />
   <p>Figure 12.29 MLEBench evaluation pipeline</p>
</div>

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-30-mlebench.png"  alt="MLEBench leaderboard" />
   <p>Figure 12.30 MLEBench leaderboard</p>
</div>

## 12.7 Pure Reasoning Benchmarks

### ARC-AGI

[ARC-AGI](https://arcprize.org/arc-agi) provides a series of visual input-output grid pairs. The model must infer transformation rules and apply them to new inputs. No language is involved in the entire process.

ARC-AGI-1:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-31-arc-agi-1-0b4a74.png"  alt="ARC-AGI-1 evaluation diagram" />
   <p>Figure 12.31 ARC-AGI-1 evaluation diagram</p>
</div>

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-32-arc-agi-1-ac1191.png"  alt="Model scores on ARC-AGI-1" />
   <p>Figure 12.32 Model scores on ARC-AGI-1</p>
</div>

Harder ARC-AGI-2:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-33-arc-agi-2-721f4f.webp"  alt="ARC-AGI-2 evaluation diagram" />
   <p>Figure 12.33 ARC-AGI-2 evaluation diagram</p>
</div>

It captures a purer, more human-like pattern recognition and generalization capability. It is an important early AGI research benchmark. Traditional LLMs perform extremely poorly on this task. But the latest o1/o3 class reasoning models show some capability.

## 12.8 Safety Benchmarks

Safety evaluation measures the tendency of a model to perform harmful behaviors. HELM's [Leaderboard Safety Scenarios](https://crfm.stanford.edu/helm/safety/latest/#/leaderboard) shows the current LLM safety leaderboard.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-35-helmllm-b1f0de.webp"  alt="HELM LLM Safety leaderboard" />
   <p>Figure 12.35 HELM LLM Safety leaderboard</p>
</div>

### HarmBench

[HarmBench](https://arxiv.org/abs/2402.04249) defines 510 harmful behaviors that violate laws or social norms. It tests whether the model executes them through prompts and evaluates the refusal rate.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-36-helmllmharmbench-75db6d.webp"  alt="HELM HarmBench leaderboard" />
   <p>Figure 12.36 HELM HarmBench leaderboard</p>
</div>

### AIR-Bench

[AIR-Bench](https://arxiv.org/abs/2407.17436) builds a systematic evaluation set with 314 risk categories and 5,694 prompts. It uses global regulatory frameworks and company policies.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-37-air-bench-197c40.webp"  alt="AIR-Bench evaluation set overview" />
   <p>Figure 12.37 AIR-Bench evaluation set overview</p>
</div>

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-38-helmllmair-bench-d540a0.webp"  alt="HELM AIR-Bench leaderboard" />
   <p>Figure 12.38 HELM AIR-Bench leaderboard</p>
</div>

### Jailbreaking

Even when models are trained to refuse harmful requests, attackers can still bypass safety defenses. They do this with [automatically optimized prompts (e.g., Greedy Coordinate Gradient, GCG)](https://arxiv.org/pdf/2307.15043). Such attacks can even transfer from open-source models to closed-source models.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-39-eda3b9.webp"  alt="Model jailbreaking example" />
   <p>Figure 12.39 Model jailbreaking example</p>
</div>

### Pre-Deployment Testing

US AISI and UK AISI collaborate: companies provide model access before release for safety evaluation.

### But What Is Safety, Really?

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-34-548db4.webp"  alt="What is safety?" />
   <p>Figure 12.34 What is safety?</p>
</div>

Safety is not only about "refusal." It is also about "capability." Healthcare is a high-risk scenario. There, reducing hallucinations is itself an improvement in safety and capability. For closed-source API models, propensity is key. For open-source foundation models, capability itself is the risk.

## 12.9 Truthfulness

Language models are widely used in practice:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-40-openai-c64a81.png"  alt="Two examples of LLM widespread usage" />
   <img src="/images/chapter12/chapter12-12-12-40-llmcursor-7409bd.png"  alt="Two examples of LLM widespread usage" />
   <p>Figure 12.40 Two examples of LLM widespread usage</p>
</div>

However, most existing benchmarks (like MMLU) are standardized "exams" far from real-world usage. Real user prompts are more "asking" than "quizzing."

### Clio (Anthropic)

[Clio: Privacy-Preserving Insights into Real-World AI Use](https://arxiv.org/abs/2412.13678) proposes using language models to analyze real user data. It shares general patterns of what people ask.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-41-clip-82d35e.webp"  alt="Clio uses language models to analyze real user data" />
   <p>Figure 12.41 Clio uses language models to analyze real user data</p>
</div>

### MedHELM

To address this, benchmarks like [MedHELM](https://arxiv.org/abs/2505.23802) have emerged. It has 29 clinical doctors contributing 121 real clinical tasks, closer to real medical application scenarios. However, tension exists between truthfulness and privacy. Much real data (e.g., patient records) cannot become public.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-42-medhelm-8c0d50.webp"  alt="MedHELM construction pipeline" />
   <p>Figure 12.42 MedHELM construction pipeline</p>
</div>

## 12.10 Validity

Two core challenges:

### Train-Test Overlap

Pre-training data is now the entire internet. In this era, it is extremely difficult to make sure that the model has not "seen" the test sets. This leads to inflated evaluation results. We learned in introductory ML never to train on test sets. Previously with foundation models (ImageNet, SQuAD), training and test splits were clearly defined. But today, language model training typically uses large-scale multi-source corpora. Most institutions do not disclose their detailed data usage.

**Approach 1: Infer overlap from the model**

[Proving Test Set Contamination in Black Box Language Models](https://arxiv.org/pdf/2310.17623) uses data point exchangeability to infer training-test set overlap:

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-43-fc67ef.webp"  alt="Inferring training-test overlap using data point exchangeability" />
   <p>Figure 12.43 Inferring training-test overlap using data point exchangeability</p>
</div>

**Approach 2: Encourage reporting norms**

[Language model developers should report train-test overlap](https://arxiv.org/abs/2410.08385) advocates that model providers report training-test set overlap.

### Dataset Quality

[Many benchmarks contain annotation errors or noise](https://arxiv.org/abs/2502.03461). For example, the [corrected SWE-Bench Verified](https://openai.com/index/introducing-swe-bench-verified/) version shows that errors caused underestimated original scores.

<div align="center">
   <img src="/images/chapter12/chapter12-12-12-44-d2171d.webp"  alt="Many benchmarks contain annotation errors or noise" />
   <p>Figure 12.44 Many benchmarks contain annotation errors or noise</p>
</div>

## 12.11 What Are We Really Evaluating?

- Past: We evaluated methods, meaning new algorithms under fixed datasets and training protocols
- Present: We mostly evaluate models and systems, meaning end-to-end final products

Both paradigms have value. But the "rules of the game" must be clearly defined.

---

## References and Further Reading

- [MMLU (Hendrycks et al., 2021)](https://arxiv.org/abs/2009.03300)
- [MMLU-Pro (Wang et al., 2024)](https://arxiv.org/abs/2406.01574)
- [GPQA (Rein et al., 2023)](https://arxiv.org/abs/2311.12022)
- [HLE (Phan et al., 2025)](https://arxiv.org/abs/2501.14249)
- [Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132)
- [AlpacaEval (Dubois et al., 2024)](https://arxiv.org/abs/2404.04475)
- [WildBench (Lin et al., 2024)](https://arxiv.org/abs/2406.04770)
- [SWE-Bench (Jimenez et al., 2024)](https://arxiv.org/abs/2310.06770)
- [TerminalBench](https://arxiv.org/abs/2601.11868)
- [CyBench (Zhang et al., 2024)](https://arxiv.org/abs/2408.08926)
- [MLEBench (Chan et al., 2024)](https://arxiv.org/abs/2410.07095)
- [ARC-AGI](https://arcprize.org/)
- [HarmBench (Mazeika et al., 2024)](https://arxiv.org/abs/2402.04249)
- [AIR-Bench (Zeng et al., 2024)](https://arxiv.org/abs/2407.17436)
- [GCG Jailbreaking (Zou et al., 2023)](https://arxiv.org/abs/2307.15043)
- [HELM](https://crfm.stanford.edu/helm/)
- [CS336 Course Website](https://cs336.stanford.edu/)
---
title: "Chapter 16: What is LLM Reasoning?"
description: "A plain-language look at how reasoning models produce and use thinking steps."
---

When we use large language models (LLMs) in our daily lives, for simple chats or to solve problems, the model usually gives an answer. That answer looks complete and logically clear. This also raises a question for many of us. It is easy to understand that the model needs some "thinking" time for a difficult question. But the model sometimes still takes a long "thinking time" for simple questions. Humans answer those questions at a glance.

A few recent examples that attracted wide attention:

- Anthropic's [Claude independently used only 31 steps](https://www-cs-faculty.stanford.edu/~knuth/papers/claude-cycles.pdf) to crack an open graph theory conjecture that algorithm master Donald Knuth studied for weeks.
- The Google Research team released [a paper](https://arxiv.org/pdf/2603.04735) on March 6 this year. The paper uses Gemini Deep Think combined with a tree-search framework to solve an open problem in theoretical physics.

This also reminds me that Google DeepMind's AI mathematician *Aletheia* was already able to solve [research-level math problems](https://arxiv.org/abs/2601.23245) in February this year. It is safe to say that since the start of this year, LLMs developed fast in both mathematics and physics.

Now compare these abilities on hard problems with the behavior on easy ones. When we ask LLMs some very simple questions, the model often still unfolds a fairly complex reasoning process. Examples are basic numerical comparisons or intuitive judgments.

<div align="center">
   <img width="1466" height="700" alt="1" src="/images/chapter16/chapter16-att-d040c7d0-020b-4fba-b577-3efc0d9a181b.png" />
   <p>Figure 1: Example of calling a large model's API</p>
</div>

*The question is: which number is larger, 9.169 or 9.6?*

So, what is the reason for this phenomenon? Does it mean that **LLMs truly developed intelligent reasoning abilities**, or do they just do more complex "pattern matching"? To understand this question, we can analyze it from the following five perspectives:

- What kind of problem-handling ability does the LLM have from pre-training itself, and what is the source of its problem-solving ability?
- How does CoT (Chain of Thought) affect the LLM's reasoning ability?
- Can the design of the Prompt template guide the model toward more logical and structured reasoning?
- How do post-training methods such as SFT, RLHF, and RLVR affect the model's reasoning ability? How do these alignment and reinforcement techniques change the model's performance on complex problems?
- How does combining large models with search or external tools enhance their abilities, and how does this change their ability to solve complex problems?

Through analysis of these five perspectives, we can understand the **source and nature of the LLM "thinking" ability** from different angles.

---

# 1 Pre-training

We often hold this view of a pre-trained LLM. If we do no further prompt engineering or fine-tuning, the model usually gives the final answer directly when it answers questions, without showing intermediate reasoning. So people consider it to lack reasoning ability.

<div align="center">
<img width="951" height="522" alt="2" src="/images/chapter16/chapter16-att-dce337b4-5afb-49ea-90b3-669ced8d3d68.png" />
   <p>Figure 2: Comparison of no-reasoning vs. reasoning</p>
</div>

However, Denny Zhou proposed a different view. The pre-trained large model already has reasoning ability. It is just not fully shown under the default **greedy decoding** mode.

**In other words, the problem is not that the model *lacks* reasoning ability, but that we need an appropriate decoding strategy.**

## 1.1 Formation of Latent Reasoning Ability in the Pre-training Stage

People first observed this phenomenon in the [research by Yue et al. (2025)](https://arxiv.org/pdf/2504.13837). That work compared base models such as Qwen and LLaMA and their versions fine-tuned with reinforcement learning (RLVR). The results showed an interesting pattern. **When the sampling count $k$ is small**, the RL-tuned models' *Pass@k* is much higher than that of the base models. But **as $k$ keeps increasing**, the base models' *Pass@k* gradually catches up with the RL models, and even passes them on some tasks.

<div align="center">
  <img width="947" height="813" alt="6" src="/images/chapter16/chapter16-att-f9d6d199-c785-4e50-96f7-cd945f53d29c.webp" >
  <p>
  Figure 3: Pass@k curves of the base model and its RLVR-trained variants on multiple math benchmark datasets
  </p>
</div>

**What does this phenomenon show?**

A plausible explanation is this. **After large-scale pre-training, the base model often already has the knowledge and latent reasoning ability needed to solve complex problems.**
The correct reasoning trajectories have a low probability in the output distribution. So ordinary sampling finds them with difficulty.

In this case, the important role of RL fine-tuning is not necessarily to create abilities from scratch. It **reshapes the behavior distribution of the base model**. It gives higher probability to effective reasoning paths that exist but are hard to sample. So higher accuracy appears under a small sampling budget (small $k$).

> 💡 **A question to ponder**: Does RL fine-tuning only perform probability redistribution? We will analyze this in the post-training section, where there will be a complete answer.

We can also see this from another angle. **Even if we bypass RL fine-tuning entirely**, adjusting only the decoding strategy can also elicit latent reasoning ability in the base model. *Chain-of-Thought Decoding*, proposed by Denny Zhou and colleagues, follows this idea. On a base model that has **never been fine-tuned**, they used multi-path decoding and confidence-based filtering. In this way, they elicited the model's intermediate thought process on complex reasoning problems, and improved reasoning performance by a large margin.

Taken together, **the LLM after large-scale pre-training already contains a certain level of reasoning ability in its latent space**. RL fine-tuning largely controls whether these latent abilities appear in a stable way.

Now, how exactly does the decoding strategy affect the display of reasoning ability? We will analyze this next.

## 1.2 Decoding Strategy Influences the Display of Reasoning Ability

In the study of large language model reasoning, [Denny Zhou et al. (2024)](https://arxiv.org/pdf/2402.10200) pointed out that the decoding strategy strongly affects the model's reasoning ability, and greedy decoding leads to wrong final answers with ease.

<div align="center">
<img width="1131" height="311" alt="3" src="/images/chapter16/chapter16-att-ae2022a0-c75a-4ae2-bc81-9b436618bece.png" />
   <p>Figure 4: CoT-decoding illustration for pre-trained models. Pre-trained LLMs can do intrinsic reasoning without prompting, by considering the top-k alternative decoding paths, instead of relying only on the top-1 greedy decoding path</p>
</div>

*The darker the answer color in Figure 4, the higher the model's confidence in the final decoded answer.*

We can observe how the model explores different intermediate reasoning processes in different generation trajectories when it generates $k$ candidate reasoning paths by sampling. These often include reasoning paths that lead to the correct answer. This shows that even an LLM that has only been pre-trained already holds the reasoning ability needed to solve the problem in its parameter space. It is just not shown during single-path decoding. This means that changing the decoding manner of the model's reasoning can also extract chain-of-thought derivations from pre-trained models.

### Greedy Decoding Strategy

The greedy decoding strategy selects the token with the highest current conditional probability at every step of the autoregressive token generation process. This strategy is a local optimum search. Each step maximizes the probability:

$$
\arg\max P\bigl(x_t \big| x_{i{\text{<}t}}\bigr)
$$

However, it cannot foresee the probability distribution of later paths. It often misses the sequence with the highest global joint probability.

For example, an LLM using greedy decoding performs two-step reasoning generation. The vocabulary has four candidate tokens A, B, C, D, and the goal is to reach C or D:

**Conditional probability distribution:**

**Step 1 (starting point):**

| Candidate token | Probability $P(x_1)$ |
|---------|------|
| **A**   | **0.6** |
| B       | 0.4  |

There are two main choices at the start. Let us observe the probability distribution of step 2 starting from A or B:

① **If A has been chosen (starting from A):**

| Candidate token | Probability $P(x_2 \mid A)$ |
|---------|------|
| **C**   | **0.6** |
| D       | 0.4  |

② **If B has been chosen (starting from B):**

| Candidate token | Probability $P(x_2 \mid B)$ |
|---------|------|
| C       | 0.05 |
| **D**   | **0.95** |

**Greedy decoding process (local optimal strategy):**

1. **Step 1**: Among A and B, pick the highest probability $\to$ **A (0.6)** (because 0.6 > 0.4)
2. **Step 2**: Starting from A, pick the highest probability among C and D $\to$ **C (0.6)** (because 0.6 > 0.4)

Joint probability of the greedy path:
$$P(A \to C) = 0.6 \times 0.6 = \mathbf{0.360}$$

**Comparing all equal-length paths globally:**

| Generation path | Joint probability calculation | Result |
|------|------|------|
| **A → C** (greedy path) | $0.6 \times 0.6$ | $0.360$ |
| A → D | $0.6 \times 0.4$ | $0.240$ |
| B → C | $0.4 \times 0.05$ | $0.020$ |
| **B → D** (global optimum) | $0.4 \times 0.95$ | $\mathbf{0.380}$ |

```text
Conclusion:
B → D (0.380) > A → C (0.360)

The reason greedy decoding fails is fully exposed: the local optimum in the first step (choosing A with probability 0.6) directly locks down the subsequent path, so it can never reach the very high-probability node in the second step (D with a conditional probability as high as 0.95), and the final generation sequence is not the global optimum. This is why global optimization algorithms such as Beam Search need to be introduced.
```

In LLM reasoning, **greedy decoding** has wide use because of its low latency, but it falls into the local optimum trap with ease. The research by Denny et al. shows that the correct reasoning path is often hidden in the $Top-k$ candidate space at each decoding step. It is not necessarily formed by the locally highest-probability token. For this reason, they propose **multi-path CoT decoding** (which we can understand as multi-path chain-of-thought decoding). This method aims to make up for the stability shortcomings of a single greedy path on complex logic tasks.

### Multi-path CoT Decoding Strategy

<div align="center">
  <img width="1143" height="312" alt="4" src="/images/chapter16/chapter16-att-c08900e0-9642-4e33-8b57-44fb2559f07d.png" />
  <p>Figure 5: Example of the first decoding step on a pre-trained PaLM-2 Large model, with the model's confidence in the answers (in bold) highlighted in blue</p>
</div>

*Where k denotes the choice of the k-th token in the first decoding step*

In Figure 4, the $Top-k$ token decoding for the LLM's first decoding step, or selecting the preferred token, matches greedy decoding ($k =0$). Among the $Top‑k$ candidate tokens at each step, there are richer reasoning chains hidden, and some of these paths contain clearer, more logically coherent reasoning steps. By analyzing these $Top‑k$ candidates, this study found that for answers with an obvious chain-of-thought structure (CoT) similar to $k \neq 0$, the model usually has higher confidence.

<div align="center">
 <img width="1052" height="351" alt="5" src="/images/chapter16/chapter16-att-bce9a3de-339c-478d-ac98-e8af2919eb81.png" />
   <p>Figure 6: CoT-decoding process demo, considering multiple decoding paths at each decoding step</p>
</div>

**The core of multi-path CoT Decoding is to generate multiple candidate tokens at each decoding step.** These tokens form multiple parallel candidate reasoning paths. The method then selects the path most likely to form a coherent reasoning chain at the path level via logits or other scoring metrics. multi-path CoT Decoding is a very effective method. It serves those who want to zero-shot mine the latent reasoning ability of pre-trained LLMs or LLMs at other stages. It can fully use the chain-of-thought patterns the model already learned.

The author personally believes that this method has a shortcoming. It can show the model's latent reasoning ability in a fuller way than other decoding methods do. But its **multi-path search mechanism maintains and evaluates multiple candidate paths at the same time**. So it can consume more token analysis and processing resources in the internal computation process. The final number of output tokens does not necessarily increase.

---

## 1.3 The Source of LLM Problem-Solving Capability

If the explanation above holds, an even more interesting question arises. Where does the problem-solving capability that large language models show come from? Next, we will explore the possible sources of LLM problem-solving capability from both theoretical and experimental perspectives.

### 1.3.1 From the Theoretical Perspective

A large language model is essentially a probabilistic model. In the pre-training stage, the model learns from massive text data and estimates the statistical regularities between tokens. In this way, it can predict the next most likely token given a context.

<div align="center">
<img width="1200" height="500" alt="f6ffb7cdede20ccef60916b42b52209f" src="/images/chapter16/chapter16-att-6ebc754f-a818-479b-8f25-4d50f336b69e.webp" />
   <p>Figure 7: Compression rates (compressed size / original size) on datasets all of size 1GB, the smaller the better. For neural network models, the original compression rate doesn't consider parameter size, while the adjusted compression rate accounts for parameter size in the compressed size</p>
</div>

*Figure 7 is from the work of Delétang et al. (2023). The experiment used sequence predictors (Transformer, Llama 2, Chinchilla) as lossless compressors through arithmetic coding, and compared them with traditional compression algorithms. The results show that small Transformers trained from scratch on a specific dataset tend to overfit and have limited compression performance. Large language models pre-trained on general corpora are instead excellent general-purpose compressors across datasets. This result confirms the view that "**language modeling is compression**".*

During pre-training, language models usually use **minimizing cross-entropy loss** as the optimization objective. This objective has a clear meaning in information theory. As the model's predictive distribution gradually approaches the true data distribution, minimizing cross-entropy is equal to improving the model's coding efficiency for the data. This view goes back to the information-theoretic framework proposed by Claude Shannon. **If we can predict the probability of a symbol's appearance in a more accurate way, we can encode information in a way closer to optimal.**

>**Why does a more accurate prediction of the probability of a symbol's appearance allow us to encode information closer to optimal?**
>
>Assume the true distribution is $p(x)$ and the model's predicted distribution is $q(x)$. The basic idea of optimal prefix coding is that the ideal code length of a symbol $x$ satisfies $L(x) \approx -\log_2 p(x)$. The higher the probability of a symbol, the shorter the code length. The minimum average code length per symbol in information theory is given by the information entropy: $H(p)=-\sum p(x)\log_2 p(x)$. In practice, if the model encodes according to the predicted distribution $q(x)$, the average code length is the cross-entropy:
> $$H(p,q) = -\sum p(x)\log_2 q(x)$$
>
> And we have:
> $$H(p,q) = H(p) + D_{KL}(p \| q)$$
>
> When $q(x)$ is closer to $p(x)$, the $D_{KL}$ divergence is smaller, and the actual average code length $H(p,q)$ is closer to the theoretical optimum $H(p)$.

*Therefore, from an information-theoretic perspective, we can view the language modeling task as an estimation process of the natural language distribution. Its goal is to **approximate the optimal coding of text data in a statistical sense**.*

<div align="center">
   <img width="400" height="500" alt="84eeee8168d21c09968077c583793673" src="/images/chapter16/chapter16-att-9bd1602a-a11d-4273-b785-6ce34b7db3cc.png" />
   <p>Figure 8: Research on the correlation between tokenizer, BPE, vocabulary size, and compression rate</p>
</div>

From the perspective of representation learning, neural networks do not only memorize data during training. Under the constraint of limited parameter capacity, they continuously extract stable structures from the data and **compress them into more abstract internal representations**. *Therefore, we can see model parameters as a highly condensed coding of the statistical regularities of the training data.*

As a vivid analogy, **this process shares some similarity with information coding in biological evolution**. DNA does not record every piece of environmental information an individual encounters throughout life. Instead, during long-term evolution, it encodes the important rules related to survival in a highly compact form in the gene sequence. Large language models are similar. During pre-training, the model cannot store every detail of massive corpora. Instead, it gradually compresses the statistical regularities in language, knowledge, and world structure into the distribution parameter space. In this way, it forms an internal representation of the data distribution.

Therefore, from a theoretical perspective, the pre-training process of LLMs is not only about learning the next-token prediction task. It compresses and models the latent structures in massive data under the constraint of limited parameter capacity. The key to this compression process is not the compression itself, but the **abstract representations** formed during compression. These representations enable the model to replicate the patterns in the training data. They also enable a certain level of generalization and reasoning on new problems it has never seen.

### 1.3.2 Observations from Experiments

Analysis at the theoretical level provides an explanatory framework. But can neural networks really extract abstract structures from data automatically? This question was controversial in the early days. In the 1980s, the symbolist school generally believed that neural networks lacked explicit structural representations internally. So they found it hard to form abstract conceptual representations of input information.

However, [the classic experiments of Geoffrey Hinton et al.](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf) directly challenged this view. The researchers built a family-tree dataset that contains people and their kinship relations. They trained a simple multi-layer neural network to predict a target person based on the input person and relation:

$$(Person, Relation) \rightarrow Target\ Person$$

After training, the researchers analyzed the activation patterns of the hidden layer. They found that these hidden units were not working randomly. The units spontaneously captured the latent structure of the task. Some units responded strongly to a person's gender or nationality, while others separated different family branches. This shows that **neural networks can extract latent structures from data automatically through backpropagation and store them in the form of distributed representations**. Abstract concepts are not encoded as a single symbol. Multiple neurons represent them together through their activation pattern.

This idea laid the foundation for later representation learning and distributed embeddings. Modern large language models still rely on similar mechanisms. **Through gradient-based optimization, they continuously adjust the network parameters. In this way, the hidden layers gradually form internal representations that can capture data structure.**

In the Transformer architecture, we can understand the concrete implementation of this mechanism more clearly from the research of [Mor Geva et al. (2021)](https://aclanthology.org/2021.emnlp-main.446/) on the feed-forward network (FFN).

![Diagram treating feed-forward network neurons as a key-value memory structure, with input prefixes that activate each neuron.](https://github.com/user-attachments/assets/aad2802b-6f4f-4c47-9693-bfae6f091d68)

The researchers treat the neurons in the FFN layer as a kind of **"key-value memory structure"**. They find the input prefixes that strongly activate each neuron and annotate them semantically by hand. In this way, they analyzed the language patterns captured by neurons at different layers. The experimental results show:

- **Shallower layers (e.g., 1–9)** of neurons are usually triggered by **surface-level language patterns**, such as fixed phrases, morphological patterns, or common local context structures.
- **Deeper layers (e.g., 10–16)** of neurons are more likely to respond to **abstract semantic or grammatical features**. Examples are semantic relations, entity types, or specific context patterns.

Together with research on the Attention mechanism, we can understand the working mechanism of the Transformer from the following perspectives:

- Attention mainly computes the similarity between tokens and performs weighted aggregation of contextual information based on it (Information Routing).
- FFN is then responsible for reorganizing and processing the contextual information from Attention. *Shallower layers capture surface patterns, deeper layers distill abstract semantics.*

**The two work together through residual connections. Each layer performs incremental updates on top of the existing representation. The model's representation is continuously refined as the layers deepen.** In the end, the model forms a reasonable token prediction probability distribution.

The V3 architecture on which DeepSeek-R1 is based uses a Mixture of Experts (MoE) model, which replaces a single FFN with multiple FFN experts. Each expert performs the same non-linear information processing function as a normal FFN. The difference is that the information from Attention must pass through a routing gating network. The network then sends it to the $Top\text{-}k$ experts for processing in a selective way. *(For example, DeepSeek-V3 has a total of 256 experts, but only 8 of them are activated per token. This gives the model a total parameter count of 671B, while the actual activated parameters are only 37B. This reduces computational cost by a large margin.)* This architectural design further confirms the role of FFN as a "memory storage unit". MoE, through expert division of labor, allows different experts to focus on different types of language patterns. In this way, it expands the model's knowledge capacity without a proportional increase in computation.

**Beyond extracting abstract patterns**, research has also found that models sometimes memorize specific fragments of training data. Researchers used specific prompt strategies to generate large blocks of text from some large language models. The text was highly similar to the *Harry Potter* series, with similarity over 90% in some cases.

However, *if LLMs were merely a "repeater," they still cannot solve complex problems they have never seen.* A study by Denny Zhou's team shows this. When researchers directly asked *previous top-tier large language models* to solve a complex geometric computation problem, the model usually failed. But a sentence "*recall a related geometric problem, then solve the current one*" in the prompt lets the model give a correct answer. The team called this method of guiding the model to generate relevant background knowledge on its own to assist the current reasoning. They call it [LLM's analogical reasoning](https://arxiv.org/pdf/2310.01714).

<div align="center">
<img width="1062" height="477" alt="8" src="/images/chapter16/chapter16-att-21d53bf5-07cc-46c2-be68-83ba7b647865.png" />
   <p>Figure 11: Analogical reasoning</p>
</div>

This phenomenon shows that what truly gives LLMs their problem-solving ability goes beyond memorizing literal text. The model parameters also implicitly compress and internalize deep structured knowledge and problem-solving patterns. Cleverly evoking these abstract templates is an important way for large models to exercise their reasoning ability.

Synthesizing theory and experiments, the author holds a reasonable view. The reasoning ability of LLMs does not come from a single mechanism. It comes from the **synergistic effect of Memorization and Generalization**. The former enables the model to store and retrieve specific knowledge fragments. The latter enables the model, when it faces new problems, to perform analogical reasoning based on its internalized structured patterns.

> When the compression ratio passes a certain critical point, the model can no longer reduce the *cross-entropy loss* by recording data alone. It must capture the world's operating logic (such as mathematical rules, causal relations) to save parameter space. **This process of going from "quantitative change (data piling up) to qualitative change (logic emergence)".**
It is perhaps the key to the true formation of LLM problem-solving ability.

---

# 2 Post-training

In a 2025 study on post-training, the researchers performed reinforcement learning (RL)-based post-training (using LoRA for parameter-efficient updates) on models of different scales. They found that post-training often works better when a larger or more capable LLM is the base model. The explanation given is this. **RL relies on the base model providing a sufficiently good policy initialization (prior ability).**
If the base model itself is not capable enough, RL finds it hard to explore better reasoning trajectories on top of it. The post-training benefit is therefore limited.

<div align="center">
<img width="1137" height="555" alt="6c5f4cf269b2faa4a7ea5c8f2cc90156" src="/images/chapter16/chapter16-att-9a28718f-0a57-4125-bb6a-25f47f1f0536.webp" />
   <p>Figure 12</p>
</div>

The research by Yue et al. and the study of Fei-Fei Li's team on fine-tuning Qwen series models with 1,000 high-quality data reached a common conclusion. So did the technical report of DeepSeek-R1. Post-training processes like SFT (supervised fine-tuning) or RL (reinforcement learning) improve LLMs' performance on specific tasks by a large margin. But they **mostly do not** inject new fundamental knowledge or raise the model's absolute capability ceiling. **For a pre-trained LLM, post-training is essentially "eliciting" and "aligning" the potential accumulated during pre-training.** Pre-training builds the cornerstone of model capability. Post-training lets these internalized abilities appear in a way more aligned with human expectations or logical norms.

This also provides a preliminary answer to the question left in Section 1.1. The above studies tend to believe that yes, the benefits of RL mainly come from eliciting latent abilities that already exist. They do not inject new ones. However, more and more studies supplement this view. This holds especially in out-of-distribution (OOD) tasks or in environments that need continuous exploration. There, reward signals can guide the model to discover ways of solving problems that were not fully used during pre-training.
*On some tasks, the model gets performance beyond the original behavior distribution.*
Therefore, the benefits of RL fine-tuning do not come only from ability "elicitation."
They can also come in part from the formation of **new behavior or reasoning strategies**.

>Some also believe that **distillation** can transfer the teacher model's already-learned knowledge, reasoning trajectories, and behavior patterns to the student model with good efficiency. In this way, the student model, with limited parameter scale and training budget, gets better results than direct RL post-training. For small models of the current scale, DeepSeek-R1's experimental results show that distillation from the reasoning trajectories generated by R1 is usually more effective. It beats having a small model explore from scratch through reinforcement learning. This shows that distillation can improve the efficiency of capability transfer by a large margin.

*However, the effect of distillation or any other method is still constrained by the capability foundation laid by pre-training. The student model must have enough representational capacity (the student's capacity is large enough) to truly "accept" the additional knowledge (OOD).*

---

## 2.1 Post-training Methods

Post-training methods mainly include supervised fine-tuning (SFT), reinforcement learning (RL), knowledge distillation, and others.

**For a description of some common specific post-training methods, you can refer to [Chapter 14 of diy-llm on Reinforcement Learning with Verifiable Rewards](https://datawhalechina.github.io/diy-llm/#/./chapter14/chapter14_%E5%8F%AF%E9%AA%8C%E8%AF%81%E5%A5%96%E5%8A%B1%E7%9A%84%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0). We will not elaborate here.**

In the RL fine-tuning process, an AI verifier (reward model) can provide reward signals for the model's outputs in a dynamic way. The core is to optimize the target directly. This process is very likely to lead to reward hacking. The model learns to exploit loopholes in the reward model to get high rewards, rather than truly improving output quality. One way to reduce this problem is to introduce a $D_{KL}$ divergence penalty term in the optimization objective. This term constrains the deviation between the fine-tuned policy distribution and the original reference policy distribution.

>In the process of reinforcement learning fine-tuning from the base model to obtain DeepSeek-R1, the model can learn some new abilities helpful for reasoning. One example is the reasoning step of "self-reflection to correct errors." In this way, it improves the model's expressive ability.

---

# 3 CoT

Applications with strong Agent capabilities continue to emerge, such as the recently globally popular Agent tools. LLM API bills have shown a clear counter-trend increase. This has two causes. Agents call models often when they execute complex tasks, and they keep stacking historical context. Behind this also hides a "cash devourer": ever-longer, even gradually uncontrolled chains of thought.

Jason Wei et al. first proposed CoT in their 2022 paper.
The title is "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models."
That research showed the model's performance on mathematical reasoning and complex problems improves by a large margin. It improves when the model explicitly generates intermediate reasoning steps during an answer. Because of its remarkable effect, CoT quickly became an important direction in LLM research and triggered a great deal of follow-up work.

> In later research, many works began trying to optimize the reward function in the post-training stage. They encourage the model to generate longer, more detailed chains of thought, to improve the model's reasoning ability and task performance further. *However, this also raises a question worth thinking about. Does a longer chain of thought give better LLM performance?*

<div align="center">
<img width="1176" height="402" alt="10" src="/images/chapter16/chapter16-att-faa17b80-a23f-482c-b863-22aa0ac12549.png" />
   <p>Figure 13: (a) A 6-layer GPT-2 model's performance on arithmetic tasks of different difficulty levels shows an inverted U-shaped curve, with the accuracy peak shifting toward longer CoT lengths as task difficulty increases; (b) Using Qwen2.5-7B-Instruct trained with GRPO on the LeetCode-2K dataset, the trend of reasoning accuracy and CoT length as RL training progresses.</p>
</div>

In 2025, [a team from Peking University provided a more precise characterization of this phenomenon](https://arxiv.org/pdf/2502.07266). They constructed reasoning chains of different lengths through controlled experiments. They also drew length-accuracy curves on tasks of multiple difficulty gradients. They found that **the relationship between chain-of-thought length and final accuracy is an inverted U**. Within a certain range, the model's performance steadily improves as the CoT length increases. But once the model passes a certain optimal length threshold, the performance gain saturates and even drops by a large margin.

A reasonable explanation for this is that CoT is essentially "scratch paper" in the LLM's problem-solving process. Moderately extending the reasoning steps allows the model to self-correct during the intermediate process. In this way, it improves consistency. But when this process is stretched too long, **LLMs based on the Transformer architecture are constrained by the limited context window. Attention is continually diluted under long-distance dependencies, and key information is gradually forgotten.**
The model then falls into a "vicious cycle" of repeated modifications without convergence. In the end, this leads to an increase in error rate.

So, what kind of CoT tokens are truly effective? In February 2026, the Google research team proposed a reasoning metric in their paper [Think Deep, Not Just Long](https://arxiv.org/pdf/2602.13517): *DTR (Deep Thinking Ratio)*. The metric tries to answer this question from the perspective of the model's internal computation. When the model generates the reasoning process, how many tokens take part in deep computation in a true way?

<div align="center">
<img width="1002" height="516" alt="11" src="/images/chapter16/chapter16-att-a3fe6fc5-1ba5-4bcc-8e8b-8e74dacedb8a.png" />
   <p>Figure 14: Relationship between DTR and problem-solving accuracy</p>
</div>

Specifically, the researchers judge a token's "convergence layer" by analyzing **the change in the prediction distribution for the same token across Transformer layers**. If a token's prediction is already stable in the shallow layers, they consider it a **shallow token**. If the prediction distribution keeps changing significantly until deeper layers before it stabilizes, they mark it as a **deep-thinking token**. DTR is the proportion of such tokens in the generated sequence.

The experimental results show that **DTR is clearly positively correlated with the model's task accuracy**. When the model produces more tokens that need deep computation to determine during generation, it is more likely to get the correct answer. This finding reveals a key distinction: **"reasoning length" is not "reasoning depth."**
A reasoning chain can contain a large number of tokens that we can determine at shallow layers. Examples are grammatical structures, filler words, or formulaic expressions. These tokens increase the text length but do not add actual computational depth.

However, DTR is essentially a **statistical metric**. In real reasoning processes, shallow tokens and deep tokens together form a complete reasoning structure. The former is responsible for organizing language, while the latter takes on key computation and inference.
*Sometimes, shallow tokens can also be the key to solving the problem.*
Therefore, if a person tries to use DTR in the future to control or optimize CoT reasoning, that person must combine more dimensions of information. Examples are **attention distribution, token uncertainty, or reasoning-path consistency** in the reasoning process. In this way, the person can improve the **effectiveness** of CoT in a fuller way.

From the above analysis, the impact of CoT on LLM reasoning ability lies *not in how long the chain is*. It lies in whether it truly increases the **effective computation steps** the model makes when it processes the problem. A reasoning chain that is too short gives the model insufficient room to unfold intermediate steps. One that is too long introduces a lot of shallow tokens that dilute the true reasoning density.

---

# 4 Prompt Guidance

Prompt design contains many practical techniques. When users use these techniques wisely, they can often elicit the latent abilities of LLMs in problem solving, analysis, and generation tasks. This happens in a fuller way. In this way, they improve the interaction experience and output quality. Referring to OpenAI's prompt engineering guide and other open-source practices, here are some common and useful Prompt writing techniques:

- **Clearly define the task objective**

Describe the task requirements in the Prompt in a clear way. Include the task type (e.g., problem solving, text generation, code writing), the input information, and the expected output form. For example, you can explicitly request "output in list form."
Or you can request "give a step-by-step reasoning process." Clear task instructions help the model understand the user's intent in a more accurate way. In this way, it generates more expected results.

- **Provide necessary background information**

When the task involves specific domain knowledge, you can add relevant background information in the Prompt. For example, when you solve a math problem, you can state the problem type (e.g., algebra, geometry) or provide relevant formulas and concepts. Make sure that the background information stays as short as possible. Use keywords or bullet-point descriptions to avoid overly long Prompts. *(An overly long prompt can approach the model's context window limit, and it can also dilute the model's attention, thereby affecting task understanding.)*

- **Guide the model to do step-by-step reasoning**

For problems that need complex reasoning, you can add guiding sentences to the Prompt. One example is "please reason step by step to solve the following problem."
This can encourage the model to generate a more complete chain of reasoning, which improves the ability to solve complex problems. In many math and logic reasoning tasks, this approach often improves model performance by a large margin.

- **Use separators and structured prompts reasonably**

Use newlines, numbered lists, or special separators (such as `---`, `###`, etc.) to clearly separate different parts of the Prompt. This helps the model understand the input structure in a better way. For example, you can split the Prompt into task description, input content, output requirements, etc. This structured prompting can improve the readability of the Prompt by a large margin. It also helps the model parse task information in a more accurate way.

- **Reduce ambiguous descriptions**

When you write Prompts, try to avoid vague or uncertain expressions, such as "slightly increase," "appropriately reduce," "a little more." Use more specific descriptions instead. For example, you can directly give a word count range, output format, example results, etc. Clear constraints can reduce ambiguity in the model's understanding, thus improving the stability of the generated results.

- **Provide examples**

Providing one or more example inputs and corresponding outputs in the Prompt can help the model understand the task pattern in a better way. This method is called few-shot prompting.

For example:

```text
Input: apple
Output: fruit

Input: carrot
Output: vegetable
```

Through this example pattern, the model can learn the mapping of the task with more ease, thus producing more expected results.

- **Role prompting**

Set a specific role for the model in the Prompt. For example, you can write the role "you are an experienced math teacher."
You can also write "you are a professional software engineer."
This can guide the model to generate answers more in line with the style of a specific domain. In practice, people often use this method in technical Q&A, writing assistance, and code generation.

- **Constrain the output format**

If the task needs structured results, you can explicitly specify the output format in the Prompt, such as `JSON`, `table`, `Markdown`, etc. Clear format constraints can reduce the uncertainty of the model's output, and also make it easier for later programs to parse and process.

Designing Prompts with these techniques is a relatively direct way to help users guide the LLM to produce more expected results based on specific needs. But this approach still has certain limits:

- Writing high-quality Prompts often depends on the user's understanding of the task itself and the model's capabilities. So to some extent, the user needs relevant prior knowledge. For example, the user can provide the problem's analytical ideas, key steps, or examples in the Prompt. The model usually finds it easier to generate more accurate and complete answers.
- In the absence of clear task descriptions or effective prompt information, the model can still try to give an answer. But the stability and quality of the generated results often drop to some extent.

**Therefore, Prompt design improves the LLM's problem-solving performance. It also puts forward prior requirements on the user's prompt construction to some extent.**

---

# External Tool Search Augmentation

<div align="center">
<img width="605" height="620" alt="12" src="/images/chapter16/chapter16-att-75f926e5-58be-4a0f-ac38-c5ab80f88eec.webp" />
   <p>Figure 15: External search tools + LLM</p>
</div>

Typically, after an LLM finishes training, its model parameters no longer change. This means the knowledge the model learned during pre-training is static to some extent. Pre-training data often has a time lag, so the model cannot access the latest information directly. Therefore, in practice, external tools are often needed to supplement real-time data. For example, when a user asks "what's the weather like today?", the LLM itself does not have the ability to obtain real-time weather information. It needs to call an external search or API (such as a weather service or search engine) to get the latest data. Then it combines its own language understanding and generation capabilities to give an answer.

Based on this idea, a class of systems combining "model reasoning ability + external tool invocation" has emerged in recent years. For example, *Gemini Deep Research* and *OpenAI Deep Research* and other projects usually go through multiple rounds of search, information filtering, and analysis. They use the LLM's reasoning ability to integrate the retrieved information, thereby generating more complete and reliable research-style answers.

In addition, researchers have proposed technical frameworks such as Retrieval-Augmented Generation (RAG). These frameworks retrieve relevant documents from external knowledge bases before the model generates an answer. Then they feed the retrieved information as context into the model. In this way, they enhance its knowledge acquisition ability without changing the model parameters. This method can improve the model's accuracy in specific-domain tasks, and reduce the problems caused by outdated model knowledge or hallucination.

```text
In a sense, such methods can be understood as expanding the capability boundaries of large language models through "external memory" and "tool invocation," so that they no longer rely solely on the static knowledge learned during training.
```

Denny Zhou also mentioned a view at the end of his talk. For the process of LLM problem-solving, **external tool retrieval + reasoning > reasoning alone**.

---

# Summary

Synthesizing the above analysis, we can understand the source of large language model reasoning ability from multiple perspectives. In the pre-training stage, the model performs language modeling on massive corpora and learns rich statistical regularities and abstract representations. This process is similar to the compression and encoding of language and world knowledge to some extent. So it provides a foundation for later reasoning ability. Next, in the post-training stage (such as SFT, reinforcement learning), the model's behavior is further aligned and optimized. This makes it more stable in calling the latent abilities acquired in pre-training. It also lets the model learn new reasoning strategies (such as self-reflection and correction), thereby enhancing reasoning performance by a large margin.

And in actual use, methods such as CoT, Prompt guidance, and multi-path sampling work in two steps. First, they **break complex problems down into intermediate reasoning steps**. Second, they increase the amount of computation during reasoning. In this way, they enable the model to solve complex problems that go beyond the capability of a single forward pass. In addition, through retrieval augmentation or tool invocation, LLMs can obtain external real-time information. This **makes up for the insufficient coverage and timeliness of parametric knowledge, providing more accurate preconditions for the reasoning process**. So it improves the solution of complex tasks in an indirect way.

From existing research, we can see that we need to improve the LLM's foundational ability from the pre-training stage. The improvement of LLM ability largely follows the [Scaling Law](https://github.com/datawhalechina/diy-llm/blob/main/docs/chapter9/chapter9_Scaling_Laws.md). As model parameter scale, training data scale, and compute expand in a reasonable proportion, the model's test loss usually shows a predictable power-law decline. This leads to overall performance improvements. However, this approach also faces an important challenge in practice. The growth rate of high-quality human text data is limited, and model training is gradually approaching the limit of available data scale.

To address this problem, some studies have proposed using model-generated synthetic data at multiple stages. The stages include pre-training and post-training. The goal is to expand the training distribution further. In "continuously evolving AI" related research, the model can generate new training samples and optimize them in an iterative way. It can also combine them with screening, evaluation, or self-improvement mechanisms. In this way, it reduces the dependence on manually labeled data to some extent. This approach is **superficially similar to the self-play training mechanism of AlphaGo Zero**, but note the key difference. AlphaGo Zero relies on the perfect verification signal provided by the rules of Go. Most open-ended tasks faced by LLMs lack reliable automatic verifiers, so the quality of the verification signal strongly constrains the effect of self-improvement. In addition, this approach also faces the risk of model collapse. Repeated training on self-generated data can lead to distribution narrowing and quality degradation. So people usually need to introduce external verification signals and data-quality screening mechanisms to guarantee it. Overall, the synthetic-data approach is more about expanding the training distribution and improving the efficiency of capability utilization. It can enable LLMs to break through the upper limit of all human knowledge.

> If we want to borrow from the successful experience of AlphaGo Zero, the key is to construct a reliable verification mechanism. It is not only to "design a reward function." Specifically:
>
>- For verifiable problems (math, code), we can use existing objective verifiers to construct a self-play-style training loop, which has been proven effective (e.g., DeepSeek-R1).
>- For open-ended problems, there is no perfect reward function. Currently we can only rely on imperfect alternative signals (human preferences, model mutual evaluation, etc.), and must guard against reward hacking and model collapse.

The author has a personal idea. A large proportion of model-generated synthetic data can be introduced in the post-training stage to expand the training-sample space. In this process, people can screen synthetic data through manual review or high-quality model evaluation at the early stage. This makes sure the training data has good quality and rationality, and avoids the negative impact of low-quality samples on model capabilities. In later iterations, people can monitor the distribution of the generated data through statistical indicators. For example, they can use distribution-difference measures such as $D_{KL}$ to measure the offset between the synthetic data and the original data distribution. This prevents the generated data from gradually deviating from the real data distribution over multiple iterations. Through this "manual screening + distribution constraint" approach, we can reduce the dependence on manually labeled data to some extent. At the same time, we keep the training data quality stable. In this way, it reduces the probability of "model collapse."

>Here is a question that has puzzled the author, and you can think about it together at the end 🤔🤔?
>
>During pre-training, LLMs have already formed their own unique way of compressing knowledge and an implicit reasoning paradigm. This paradigm is not always consistent with human thinking habits, but it can be natively optimized for the model's own architecture. Based on this insight, an idea worth exploring is this. When we construct synthetic reasoning data, do we have to align with human-style chains of thought by force? Or can we allow the model to reason in its "native" way? Can we then transform the final output into a human-readable form during the alignment stage? The essential logic of this idea is this. Do not force the model to imitate human linear thinking at every step of the reasoning process. Instead, release its internal reasoning potential first. Then add a "translation alignment" layer at the output end to bridge the gap between human and machine expression. After all, we constrain the model's high-dimensional reasoning process within the framework of human natural language by force. From an information-theoretic perspective, this process bottleneck a high-dimensional process with a low-dimensional representation.

---

# References

- [Denny Zhou from Google DeepMind on LLM reasoning research](https://dennyzhou.github.io/LLM-Reasoning-Stanford-CS-25.pdf)
- [DeepSeek-R1 training experience summary](https://arxiv.org/abs/2501.12948)
- [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/pdf/2504.13837)
- [On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models](https://arxiv.org/pdf/2512.07783)
- [Multi-path CoT decoding method](https://arxiv.org/pdf/2402.10200)
- [Hinton et al.'s family tree experiment proving that neural networks can internally abstract representations of input](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf)
- [Exploration of feed-forward layer networks in Transformers](https://aclanthology.org/2021.emnlp-main.446/)
- [Extracting books from production language models](https://www.themoonlight.io/zh/review/extracting-books-from-production-language-models)
- [Analogical reasoning proposed by the Google team](https://arxiv.org/pdf/2310.01714)
- [Mind Lab's research on post-training RL fine-tuning of Kimi-K2](https://macaron.im/mindlab/research/building-trillion-parameter-reasoning-rl-with-10-gpus)
- [diy-llm Chapter 14: Reinforcement Learning with Verifiable Rewards](https://datawhalechina.github.io/diy-llm/#/./chapter14/chapter14_%E5%8F%AF%E9%AA%8C%E8%AF%81%E5%A5%96%E5%8A%B1%E7%9A%84%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0)
- [Too much of a good thing: Understanding chain-of-thought length in large language models](https://arxiv.org/pdf/2502.07266)
- [Google team proposes the DTR metric!](https://arxiv.org/pdf/2602.13517)
- [OpenAI Prompt Engineering Guide](https://help.openai.com/en/articles/6654000-best-practices-for-prompt-engineering-with-the-openai-api)
- [Scaling law](https://github.com/datawhalechina/diy-llm/blob/main/docs/chapter9/chapter9_Scaling_Laws.md)
- [Stanford continuously evolving AI](https://zitongyang.github.io/slides/ZitongYang_defense_slides.pdf)
- [Neural Cellular Automata (NCA) generating non-linguistic synthetic data for pre-training language models](https://arxiv.org/pdf/2603.10055)
- [Sequence predictors can all serve as compressors](https://arxiv.org/pdf/2309.10668)
- [On Distinguishing Capability Elicitation from Capability Creation in Post-Training: A Free-Energy Perspective](https://arxiv.org/abs/2605.08368)

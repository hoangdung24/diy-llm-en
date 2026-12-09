---
title: "Chapter 10: Inference"
description: "Prefill and decode, KV cache, quantization, speculative decoding, and continuous batching."
---

<div align="center">
<img width="936" height="306" alt="image" src="/images/chapter10/chapter10-att-80bde0f2-6a2e-4b4c-a146-3469135e50ae.png" />
   <p>Inference workflow diagram</p>
</div>

Inference is the core stage where large language models deliver value. Inference is the only pathway that turns knowledge from training into practical capability. Models use inference for question answering, text generation, code completion, search, and translation. Each task needs understanding, computation, and output.

Agents are growing fast. Next-generation AI development tools like Claude Code, Codex, and WorkBuddy build their core capabilities almost entirely on LLM inference. These tools can connect to different LLM APIs. **The actual user experience differs significantly.** Models with stronger performance usually have higher task completion rates. Their inference processes are more stable. Their code generation quality is better. High-quality output alone is not enough. In Agent scenarios, a complex task often needs many rounds of planning, tool calls, code execution, and reflection. Inference latency grows with each round. Therefore, model response speed, throughput, and inference cost are equally important factors. These factors affect overall development efficiency and user experience. **Modern LLM competition is not only about whether the answer is correct. It is also about whether the answer is fast enough and cheap enough.**

So, where do the bottlenecks in LLM inference come from? Which techniques has the industry adopted to improve inference speed and reduce inference cost? Before we analyze these optimization methods, we must establish basic metrics for inference performance. We must understand what makes a model fast at inference. We must find the key factors that affect inference efficiency. Next, we analyze LLM inference optimization techniques around these questions.

## Learning Objectives

After you read this chapter, you can give complete answers to the following questions:

1. How do you evaluate the inference performance of an LLM? What do TTFT, inter-token latency after the first token, and throughput each measure? Why can they not replace each other?

2. How do training and inference differ in input source, parallelism, memory footprint, and performance bottlenecks? Why can training process entire sequences in parallel, while autoregressive inference must generate token by token?

3. Why distinguish Prefill from Decode in inference? Which repetitive computation problem does KV Cache solve? Why does it become a memory and bandwidth burden for long-context Decode?

4. How do you use FLOPs, HBM data transfer volume, and arithmetic intensity? How do you find whether an inference stage is compute-bound or memory-bound? Why can a larger batch size, GQA/MQA, and quantization improve inference efficiency?

5. Which bottleneck does each current inference optimization technique address? Which trade-offs do SSM, diffusion models, speculative decoding, and MTP make among parallelism, context consistency, KV Cache, latency, and throughput?

*Let us continue the analysis with these questions in mind.*

The discussion in this chapter matches these questions one by one. First, we compare the basic mechanisms of training and inference. Then we introduce Transformer autoregressive inference, Prefill/Decode, and KV Cache. Next, we use arithmetic intensity to analyze Attention and MLP bottlenecks. We discuss latency, throughput, batching, and prompt compression. Finally, we turn to structural or system-level optimization methods such as SSM, diffusion models, speculative decoding, and MTP. This connects how the model generates tokens with why generation is fast or slow. It also connects with how to accelerate generation further. These ideas form one complete main line.

## 10.1 Inference and Training

Training and inference are each constrained by different bottlenecks. They are not independent stages. Training shapes capability, inference presents capability, and inference demands in turn affect training design. Together they form the complete system cycle of large-scale language model building.

### 10.1.1 Differences Between Inference and Training

In LLMs, training and inference both use model forward computation. Their goals, computation patterns, and resource bottlenecks differ fundamentally. For autoregressive inference or parallelized training, assume we must generate the $i$-th token. The conditional probability of the model at that position is:

$$
P(\text{token}_i \mid \text{token}_1, \text{token}_2, \dots, \text{token}_{i-1})
$$

>Training and inference are mathematically identical in single-step prediction. Both estimate probability distributions over the vocabulary and select from them. **The difference lies in where the preceding context for $\text{token}_i$ comes from (ground-truth vs. generated), whether the prediction result serves as subsequent input, and whether parallelization is possible.**

**Comparison of input sources for next-word prediction in training vs. inference**

| Stage     | Input Source for Predicting $\text{token}_i$                                                             |
| ------ | ---------------------------------------------------------------------- |
| **Training** | From ground-truth labels and their previous input sequence. The model can use the full sequence for parallel computation, while causal masking ensures each position only accesses preceding tokens. |
| **Inference** | From the model's previously predicted tokens and prior text. Each prediction step depends on the previous step's output, so generation must go step by step (autoregressive).           |

**1. Training Stage**

The main goal of the training stage is to **optimize model parameters**. Training requires complete forward and backward propagation. Training retains intermediate activations for gradient computation. Training also synchronizes gradients across multiple GPUs. Therefore, the training process depends heavily on compute. The bottlenecks come primarily from:

- **FLOPs** from large-scale matrix multiplications.
- **Cross-device and intra-device communication volume** from multi-GPU parallel execution.
- **Additional memory footprint** from activations, gradients, and optimizer states.

> Training stage memory footprint has four main parts: activations, gradients, optimizer states, and model parameters.

For autoregressive [Transformer](https://www.bilibili.com/video/BV1TZ421j7Ke/) training, we input the complete target sequence and use a **causal mask**. Each position can only access preceding tokens (ground-truth labels) and cannot see future tokens. The training input is a known complete sequence, so the model can treat the entire sequence as one large batch. It **computes all positions' forward representations in parallel** through one or a few large matrix multiplications. The causal mask ensures the sequential dependencies of self-attention. The model keeps intermediate activations for backpropagation and parameter updates. Self-attention computes attention between position pairs. Even so, training is still **highly parallel** in the time dimension. This is the key reason Transformers use GPUs efficiently in large-scale training.

**2. Inference Stage**

The goal of the inference stage is to **generate output sequences with fixed parameters**. Inference usually uses **autoregressive generation**. To generate each `token`, the model must read all previously predicted tokens. It reads the Key and Value (KV Cache) of each layer.

Think of LLM inference like writing an essay. Every word you write needs a look back at what you already wrote. As context length grows, these reference materials (KV Cache) also grow. They consume more memory. Each access takes time, like flipping through an increasingly thick notebook. Therefore, **inference speed is limited mainly not by compute power, but by memory capacity and memory bandwidth.**

**In summary: training is bottlenecked by compute, while inference is bottlenecked by memory and bandwidth.**

> Why does autoregressive LLM training usually use ground-truth preceding tokens as input (teacher-forcing), and not the model's previously predicted tokens?
>
> In the training stage, teacher-forcing has two main reasons. First, it gives stable and clear supervisory signals, which helps the model converge quickly. Second, it allows parallel computation over the entire sequence, which greatly improves training efficiency. If training used the model's previously predicted tokens as the next input, hidden states can accumulate prediction bias. Also, the sampling step (predicted token generation) is non-differentiable. It breaks standard maximum-likelihood per-position loss computation and backpropagation, and make training harder.

**Example: Training vs. Inference Parallelism Comparison**
```
Training Stage (full sequence parallelized, using ground-truth preceding context)
----------------------------------------------------
Input sequence:  x1            x2           x3            x4
Model forward:  ┌────┐      ┌────┐       ┌────┐         ┌────┐
                │f(x1)│     │f(x1,x2)│   │f(x1,x2,x3)│  │f(x1,x2,x3,x4)│
                └────┘      └────┘       └────┘         └────┘
Output sequence: y1           y2           y3             y4
Notes:
1. All token predictions y_i can be computed in parallel (one Transformer forward pass yields all y_i).
2. Position i's prediction is conditioned on ground-truth preceding context (x1...x{i-1}), as causal mask prevents seeing future tokens.
3. Predictions y_i are only used for computing training loss (e.g., cross-entropy), not as next input.
----------------------------------------------------
Inference Stage (autoregressive generation, token-by-token dependent on model-generated preceding context)
Initial input: x1  
Step 1:     y1 = f(x1)
Step 2:     y2 = f(x1, y1)
Step 3:     y3 = f(x1, y1, y2)
Step 4:     y4 = f(x1, y1, y2, y3)
Notes:
1. Each step must wait for the previous step to complete. No parallelization is possible.
2. Position i's preceding context is the model's own generated tokens (not ground-truth).
3. y_i serves as next input and continuously extends the sequence.

----------------------------------------------------

```

In the LLM inference stage, each token generation depends on all previously generated tokens. Token generation has strict order in the time dimension. It cannot output multiple tokens at once. However, computation inside inference can still be parallelized. At each step, new KV, attention weights, and feed-forward networks are large matrix operations. GPUs can parallelize these operations. **Therefore, the inference stage is sequential in the time dimension (autoregressive constraint). It is parallel in the computation dimension (matrix operation acceleration).**

Training processes the entire sequence in parallel. Inference processes generated tokens in order. The computation inside each token stays parallel.

We have now answered half of the second foundational question. Training and inference both perform forward computation. Training uses known complete sequences for time-dimension parallel computation. It saves a large amount of intermediate states for backpropagation. Inference uses the model's own generated preceding context. It obeys strict autoregressive dependencies. Next, we must explain how this sequential generation works in Transformers. We must also explain why KV Cache reduces repetitive computation yet brings new memory pressure.

### 10.1.2 Connections Between Training and Inference

Training and inference differ clearly in operational mechanisms, performance bottlenecks, and optimization directions. The two are closely connected through the model lifecycle:

- **The basic purpose of training is to optimize inference behavior.**
  Supervised learning, pretraining, supervised fine-tuning, and alignment methods all end in the inference stage. They set generation quality, stability, and consistency there. Inference is how models present their capabilities to users. Every design choice in training, such as data selection, loss functions, and regularization methods, affects inference performance.

- **Inference itself is a necessary part of the training process.**
  Model validation, capability evaluation, and instruction-following tests all depend on inference. During training, models generate responses through inference. The system then uses these responses to compute rewards or losses and update parameters. From a systems view, inference does not only appear in the deployment phase. It runs through the entire training cycle.

- **Structural design decisions during training set the optimization room for inference.**
  The inference stage is constrained by memory, KV Cache size, latency requirements, bandwidth, and other bottlenecks. Model structural design during training must support inference executability and performance.
  
    - **Structural design affects inference resource usage.**
    Transformer structure, attention complexity, parameter scale, MoE expert layout, and KV compression all set memory footprint and latency during inference. A poorly designed structure can perform well during training but cannot run efficiently during inference.
  
    - **Structural design affects the optimization potential for inference.**
    FlashAttention, long-context mechanisms, and inference acceleration strategies all need room in the model structure. An inference-friendly structure gives higher throughput, lower latency, and more scalability during deployment. These designs must usually be set before training. They cannot be repaired suddenly during inference. To improve model inference efficiency, we must add systematic structural design during the training stage.

>FlashAttention is still a global attention mechanism. It splits the large attention matrix that we originally computed and stored at once into multiple small blocks. The on-chip cache can process these blocks at high speed. Through tiled computation, it reduces memory read/write volume. This lowers memory access overhead and greatly improves inference and training efficiency.

## 10.2 Inference Principles Analysis

The training stage determines what the model learns. The inference stage determines whether these capabilities reach users at acceptable speed and cost. Below we enter the analysis of inference principles. First we state the performance metrics clearly. Then we follow a single request through Prefill and Decode. We locate where computation, memory, and bandwidth each become bottlenecks.

Training is a one-time cost. Inference runs again and again. Large models now land in many application scenarios, so inference scale grows fast. Sam Altman has said in public that OpenAI now generates over 100 billion words per day. Mature AI development tools like Cursor produce billions of lines of code daily that users adopt. These numbers show one fact. Inference has become the dominant cost in LLMs, not training. To understand inference efficiency clearly, we measure along several dimensions. These are Time To First Token, the inter-token interval during generation, total single-request time, and total system throughput.

  - **TTFT (Time To First Token)**: The time from user request to the first token. Request queuing and Prefill computation mainly set this value.
  - **ITL (Inter-Token Latency)**: The average interval between adjacent output tokens after the first token. It reflects the streaming output speed of the Decode stage.
  - **E2E Latency**: The total time from request arrival to the final token output. It is roughly the sum of queuing time, TTFT, and later token generation time.
  - **Throughput**: The number of tokens the system processes or generates per unit time. It usually measures the overall efficiency of multi-request serving.

>**High throughput does not equal low latency.** In large-scale inference systems, throughput can be very high (many tokens per second). A single conversation request can still have a long response time. The reasons include long context, few compute resources for that request, or the request waiting in scheduling queues. `Throughput` measures system-level efficiency. `Latency` focuses on the experience of one user or one conversation request, because users perceive the waiting.

Next, we start from one autoregressive inference step of a Transformer. We explain how a request goes through Prefill and Decode, and where KV Cache is generated and reused. We then convert these processes into FLOPs, HBM data transfer volumes, and arithmetic intensity. We explain why different stages show different performance bottlenecks. Finally, we discuss how to optimize against these bottlenecks with scheduling, input prompt compression, and model structural changes.

### 10.2.1 Transformer

<div align="center">
<img width="1260" height="500" alt="Transformer inference process" src="/images/chapter10/chapter10-att-3e0b268a-1700-4dcd-b7ef-aff88e3cd5c9.png" />
   <p>Figure 10.1 Transformer Inference Process</p>
</div>

In [autoregressive Transformer](https://jax-ml.github.io/scaling-book/inference/) LLM inference, a core optimization point is this. For existing context, we do not need to redo the complete forward computation for every new token. Therefore, inference is divided into two phases: **Prefill** and **Decode**.

<div align="center">
<img width="1200" height="600" alt="Autoregressive Transformer inference" src="/images/chapter10/chapter10-att-bc301529-045d-4b35-ad59-dc440eea09c4.webp" />
   <p>Figure 10.2 Autoregressive Transformer Inference</p>
</div>

- **Prefill Phase**: The model processes all user-input prompt tokens at once. At each layer and each attention head, it computes the Key and Value of these tokens, written as $K, V$. It then saves these vectors into the **KV Cache** structure. The purpose of saving KV is simple. To generate each new token later, we only need one linear projection on it. This gives its Query (Q). Then Q does dot products with all cached K. We use the existing V for weighted summation. We do not need to repeat linear mappings and matrix multiplications for old tokens. This avoids large amounts of redundant computation.

- **Decode Phase**: The model uses the new token embedding from the previous step to generate its Query and runs:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Here $(K,V)$ all come from the KV Cache. The output logits are the model's **unnormalized scores for each token in the vocabulary**. Softmax normalization turns them into the probability distribution of the vocabulary, used to sample the next token. The new $(K,V)$ of this new token at each layer is then appended to the cache. The loop runs until an end token or maximum length is reached.

>KV Cache occupies memory, roughly proportional to `token count × layer count × attention head count × hidden dimension`.

**KV Cache is suitable for autoregressive inference mode.** In autoregressive settings, future tokens do not change past tokens once computed. So their $(K,V)$ can be reused.

① Consider **bidirectional attention** (for example BERT, encoder-only). Consider also **scenarios with frequent input context modifications** (for example masked language models and text editors). In these cases, any token change affects other tokens' representations. It also changes the Query-Key relative relationships. This changes the attention weights $QK^\top$ and the $V$ to be weighted. In these non-autoregressive inference scenarios, cached $(K,V)$ cannot stay valid. After the sequence changes, the model must recompute all $(K,V)$. **KV Cache is not suitable.**

② In diffusion models, attention modules also compute Key and Value. Their meaning differs from KV Cache in autoregressive models. KV in diffusion models is generated in parallel for all spatial positions in one forward computation. The model usually recomputes it at each `diffusion step`. So it does not accumulate along the time dimension like autoregressive generation. Models sometimes introduce external conditions (for example text conditions). The condition encoder then produces KV that can be reused across multiple diffusion steps. This reuse reduces redundant computation. But this caching applies only to condition representations that do not change across diffusion steps. **It is not the same as the KV Cache in autoregressive models. That cache grows with sequence length** and holds memory through the whole generation process.

>Why do most current generative models (GPT series, LLaMA series, DeepSeek series, and others) use an autoregressive attention architecture? Why not bidirectional attention like BERT?
>
>1. Efficient stepwise generation: Autoregressive models predict the next token in order. They can use KV Cache for previously computed Key and Value. This avoids redundant computation and enables streaming generation and online interaction with efficient inference.
>2. Global consistency vs. computational overhead: Bidirectional attention can access both preceding and following context. It improves understanding and coherence. But it needs multiple full-sequence attention passes and iterative updates during generation. It has large computational and memory overhead and high interaction latency.
>3. Engineering trade-off and scalability: An autoregressive architecture is easy to scale in training. It gives up instant global modification, but it is the most practical compromise for large-scale deployment.

---

**Simple LLM Autoregressive Inference Code Implementation**
```python
import numpy as np
# Vocabulary
vocab = ["I", "love", "deep", "learning", "<EOS>"]
token2id = {w: i for i, w in enumerate(vocab)}
id2token = {i: w for i, w in enumerate(vocab)}
vocab_size = len(vocab)

# Embedding dimension
d_model = 8
np.random.seed(42)
E = np.random.randn(vocab_size, d_model)

# Per-token probability distribution for next token (row: current token, col: next token)
manual_logits = np.array([
    [0.0, 3.0, 0.0, 0.0, 0.0],   # I -> love
    [0.0, 0.0, 0.0, 3.0, 0.0],   # love -> learning
    [0.0, 3.0, 0.0, 0.0, 0.0],   # deep -> love
    [0.0, 0.0, 0.0, 0.0, 3.0],   # learning -> <EOS>
    [0.0, 0.0, 0.0, 0.0, 0.0],   # <EOS> -> nothing
])

# Softmax
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

# KV Cache + controlled generation
def generate_kv_readable(prefix, max_len=10, min_len=3):
    print(f"Input prefix: {prefix}")
    ids = [token2id[w] for w in prefix]

    K_cache = np.zeros((0, d_model))
    V_cache = np.zeros((0, d_model))

    for step in range(max_len):
        last_id = ids[-1]
        x = E[last_id]

        # Q, K, V
        q = x @ np.eye(d_model)  # Simplified: Q=K=V=embedding
        k = x
        v = x

        # Update KV Cache
        K_cache = np.vstack([K_cache, k])
        V_cache = np.vstack([V_cache, v])

        # Attention
        att_scores = K_cache @ q
        att_scores /= np.sqrt(d_model)
        att_weights = softmax(att_scores)
        context = att_weights @ V_cache

        # Use manual logits + softmax
        logits = manual_logits[last_id]
        probs = softmax(logits)

        # Use argmax to ensure controlled generation
        next_id = int(np.argmax(probs))
        next_token = id2token[next_id]

        print(f"Step {step+1} prediction → {next_token} (p={probs[next_id]:.2f})")
        print(f"  Attention weights: {np.round(att_weights, 2)}")

        # Minimum generation length control for <EOS>
        if next_token == "<EOS>" and step+1 < min_len:
            # Force selection of second-highest probability token
            sorted_ids = np.argsort(probs)[::-1]
            for sid in sorted_ids:
                if sid != token2id["<EOS>"]:
                    next_id = sid
                    next_token = id2token[next_id]
                    break

        if next_token == "<EOS>":
            ids.append(next_id)
            break
        ids.append(next_id)
    print("\nFinal generated sequence:", " ".join(id2token[i] for i in ids))

# Test
generate_kv_readable(["I"])
```
Input: ["I", "love", "deep", "learning", "`<EOS>`"], generate_kv_readable(["I", "deep"])

Output: Final generated sequence: I deep love learning `<EOS>`

**The output generation sequence problem is not caused by KV Cache or code logic itself. Random sampling + untrained parameter matrices cause it.**

Currently, mainstream LLM inference systems use decoder-only, autoregressive Transformers. This structure can use KV Cache during inference to reuse historical tokens' Key and Value. This avoids redundant computation. However, as context grows longer, KV Cache brings large memory and bandwidth overhead. So recent years saw many Transformer variants proposed to improve long-context inference efficiency or reduce KV burden. Examples include [GQA, MHA, MLA, sparse attention mechanisms, DSA, etc.](https://github.com/xuhu0115/CS336-Chinese-co-construction/blob/main/docs/chapter4/). MINMAX's hybrid attention mechanism clearly accelerates inference. Its architecture combines linear attention and Softmax attention in a structured pattern. After every 7 Transnormer layers using linear attention, it inserts one Transformer module using Softmax attention, for 80 layers total.

**MINMAX's Linear Attention + Local Attention Mechanism**

<div align="center">
<img width="800" height="700" alt="MINMAX hybrid attention" src="/images/chapter10/chapter10-att-bd75d146-3db9-4d37-b384-5aeb9728275f.png" />
   <p>Figure 10.3 MINMAX Hybrid Attention Mechanism</p>
</div>

Linear attention mechanisms linearize traditional dot-product Softmax attention. This gives efficient computation in sequence processing. During training, its complexity is $O(n d^2)$. During inference, it generates sequences efficiently with a recursive update of the cumulative term $\sum K^\top V$. Traditional Softmax attention still needs $O(n^2 d)$ computation during inference. Linear attention is very efficient compared to that.

<div align="center">
  <img width="720" height="600" alt="Inference time comparison" src="/images/chapter10/chapter10-att-307be2b9-6795-4198-9aba-da299c2b3886.png" />
  <p>Figure 10.4 Inference Time Comparison</p>
</div>

In autoregressive generation, we want the model to **only see previously generated words** when it generates each word. It must not "peek" at later words. If we directly use the $\phi(Q) (\sum K^\top V)$ method, we mix all words' key information at once before computing each word's output. The model then **accidentally sees future word information** when it computes the current word. That breaks the autoregressive rule. To avoid this, we must **accumulate step by step**. After the model generates each word, we add that word's `key, value` to the accumulator. To generate the next word, we use only the prefix information already accumulated. Each word's output then depends only on previously generated words and cannot see the future.

>The stepwise accumulation method **cannot compute all words at once in parallel like training or full-sequence parallelism**. It must generate word by word in order. So inference speed is slower than full-sequence parallelism. But compared to local attention mechanisms, linear attention still has clear computational advantages during inference. Its per-step computation grows linearly, not quadratically.

Linear attention was proposed nine years ago. Its design is relatively complex. So current mainstream open-source LLMs still have not adopted linear attention as the default scheme for autoregressive generation. These include LLaMA3, Qwen2.5, DeepSeekV3, and Mistral.

<div align="center">
<img width="1340" height="540" alt="Global vs Linear Attention" src="/images/chapter10/chapter10-att-13a43c6b-f5db-4b62-9a03-34a362e97e01.png" />
  <p>Figure 10.5 Global Attention vs. Linear Attention</p>
</div>

**Impact of Linear Attention on Generation Tasks**

```python
import numpy as np

# ---- Configuration ----
L = 5          # Sequence length
d = 2          # Feature dimension
np.random.seed(42)  # Set random seed for reproducibility

# Randomly generate Q, K, V matrices, all shaped (L, d)
Q = np.random.rand(L, d)
K = np.random.rand(L, d)
V = np.random.rand(L, d)

# Kernel mapping φ(x), here using ReLU activation as kernel function approximation.
# In linear attention, kernel functions approximate softmax,
# aiming to reduce the quadratic complexity O(L^2) of QK^T to O(L * d)
def phi(x):
    # ReLU
    return np.maximum(x, 0)

# ---- Wrong way: right-multiply K^T V (includes future info, non-causal) ----
# phi(K) is (L,d), phi(K).T is (d,L), V is (L,d)
KV_all = (phi(K).T @ V)

# Compute output Y
# Numerator: phi(Q) (L,d) × KV_all (d,d) → (L,d), the unnormalized Attention result.
Numerator = phi(Q) @ KV_all

# Compute global normalization factor Z
# phi(K).sum(axis=0, keepdims=True) sums K over sequence length L, obtaining (1, d)
# .T converts to (d, 1)
# This normalization factor Z is also computed globally, without considering causality.
Denominator = phi(Q) @ phi(K).sum(axis=0, keepdims=True).T

# Y_wrong: final result (L,d), each row Y_wrong[i] is influenced by the entire sequence's K and V
Y_wrong = Numerator / Denominator
print("Wrong way (includes future info):")
print(np.round(Y_wrong, 3))

# ---- Correct way: prefix accumulator (only prefix, causal computation) ----
# This is the linear attention computation method that autoregressive models should use during inference.
# S: accumulator for storing the prefix sum of K^T V, S is (d, d), accumulating K^T V products
S = np.zeros((d, d))
# Z: normalization factor accumulator, Z is (d, 1), accumulating K vector sums
Z = np.zeros((d, 1))
Y_correct = []

# Traverse each position i in the sequence
for i in range(L):
    # Take K, V, Q vectors at current position i and apply kernel mapping
    # ki, vi, qi are all (d, 1)
    ki, vi, qi = phi(K[i:i+1]).T, V[i:i+1].T, phi(Q[i:i+1]).T
    
    # Incrementally update S: S += K[i]^T @ V[i]
    # Accumulate all historical tokens' (Kᵢᵀ Vᵢ), building prefix information pool
    # Used to "read" needed content from all past information at current step
    S += ki @ vi.T
    
    # Incrementally update Z: Z += K[i]^T
    # Prefix accumulation of all K_i, serving as attention normalization factor;
    # Only contains all past information, ensuring current token won't see future content
    Z += ki
    
    # Compute output y_i at current position i
    # Numerator: qi^T @ S_i; Denominator: qi^T @ Z_i
    # y_i is (1, d), only depending on information before (inclusive) i
    y_i = (qi.T @ S) / (qi.T @ Z)
    
    Y_correct.append(y_i.flatten())

Y_correct = np.array(Y_correct)
print("\nCorrect way (prefix only):")
print(np.round(Y_correct, 3))

# ---- Compare differences ----
print("\nDifference (wrong - correct):")

# Theoretically, Y_wrong[i] should contain Y_correct[i] plus the influence of future information.
print(np.round(Y_wrong - Y_correct, 3))
```

Output (impact of linear attention):
>Difference (wrong without accumulation - correct with accumulation):
>
>    I -> [ 0.05  -0.196]
>
>   like -> [-0.097 -0.037]
>
>   deep -> [-0.058  0.028]
>
>   😄-> [-0. -0.]

This code shows that in autoregressive LLM inference, peeking at the future produces encoding bias. It also shows how **prefix accumulation** ensures causality. The difference vector (wrong without accumulation minus correct prefix accumulation) measures the impact of future information leakage on each token. The wrong approach uses one-shot global computation $K^T V$. It introduces future token information at each step's output. The results show:

  - **The first token "I"** is influenced by all 4 future tokens, with the largest deviation.
  - Later in the sequence, intermediate tokens are influenced by fewer future tokens, with the deviation progressively decreasing.
  - **The last token "😄"** has no future tokens, so correct and wrong outputs are identical with zero difference.

`Prefix accumulation` is the core technique of linear attention in autoregressive tasks. Through incremental updates, it keeps $O(L)$ computational complexity. It also enforces causality strictly. This prevents future information leakage. Each `token`'s representation then depends only on already-generated preceding context. Causal masking stops the model from seeing the future. The prediction task forces the model to infer the next token from preceding context. The attention mechanism helps the model extract key clues from preceding context. The three work together, so the model learns language patterns by itself and gives efficient and accurate autoregressive prediction.

Linear attention mechanisms are still in use today. Recent approaches like Kimi K3's KDA, mentioned in earlier chapters, are also in this area.

---

The previous Transformer mechanism explained why data is repeatedly computed or moved. Arithmetic intensity further answers whether these computations are sufficiently numerous relative to HBM data movement. Below, we no longer only describe the shapes of KV Cache and matrix multiplications. We use FLOPs/Byte to estimate the computational intensity of different `kernels`.

### 10.2.2 Arithmetic Intensity Analysis

**Notation Definitions**

- **B**: batch size, the number of text sequences processed at the same time (inference usually B=1).
- **D**: token embedding dimension, that is, hidden layer dimension.
- **T**: number of next tokens to output. In Prefill phase, this is the input processing sequence length. In Decode phase, it is 1.
- **S**: number of already-generated tokens (context used to generate the next tokens' input).
- **F**: intermediate dimension in feed-forward networks (usually about 4× D).
- **H**: number of attention heads (Q heads).
- **$H_{kv}$**: number of KV heads. For MHA, $H_{kv}$ = H. For GQA/MQA, $H_{kv}$ < H.

**Arithmetic Intensity (AI)**

Arithmetic Intensity is the core metric for measuring the computational intensity of `Kernel-level` computation tasks. We use it to predict whether a task's performance bottleneck is compute-bound or memory-bound.

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}}$$

- FLOPs: **Floating-point operation count**, the total number of additions, multiplications, and other operations in matrix multiplication. One addition or multiplication counts as `1 FLOP`. A single matrix operation simultaneously contains multiply-add operations, counted as `2 FLOPs`.
- Bytes Transferred: **Data transfer volume**, the **total data volume (bytes) that the Kernel needs to read from and write to HBM** when it runs the task.

The arithmetic intensity analysis below assumes the bf16 data type, that is, 2 bytes per element. A single Transformer layer has two main parts, Attention and MLP. We analyze their Arithmetic Intensity separately. For MLP and Attention, AI analysis essentially must consider data movement during computation. This includes loading input data and model weights from HBM, going through on-chip storage for data reuse, and writing output results back to HBM after computation.

>Consider optimization methods like FlashAttention. They *reduce the HBM read/write count of intermediate tensors through tiling, on-chip caching, and operator fusion*. So they reduce data transfer volume. FLOPs are almost unchanged, so Arithmetic Intensity improves.

To unify the analysis below, we assume each complete `kernel` includes the final output write-back to HBM. The **data flow process of each Transformer component can be abstracted as**:

```text
HBM → L2 Cache → L1 Cache / Shared Memory → Registers → Tensor Core
      ↑                                                    ↓
      └────── Data reuse in L2/L1/Shared Memory/Registers ────┘
Output: Registers → L1/L2 → HBM
```

The arrows above abstract the data path of a single matrix multiplication kernel. Tensor Cores usually fetch data from Registers. Accumulation results are also first saved in Registers, then written back to HBM through cache levels. Reuse in L2, Shared Memory, and Registers depends on specific tiling, operator fusion, and cache hits. Do not take this as all weights residing in L2. The formulas below treat HBM reads/writes as the primary data transfer volume. Actual HBM data traffic varies with the degree of operator fusion.

① **MLP Part**: The core operation is matrix multiplication. Input $x$ has shape $(B, T, D)$. We usually flatten the first two dimensions to $N=BT$, then compute GEMM of the form $XW$. Computation reads input and weight matrices from HBM. It completes the computation, then writes results back to HBM:

**a. SwiGLU Activation with 3 Weight Matrices**

$$\text{SwiGLU}(x) = \text{Swish}(xW_{\text{gate}}) \odot (xW_{\text{up}}), \quad \text{MLP}(x) = \text{SwiGLU}(x) \cdot W_{\text{down}}$$

Here the weight matrix shapes are: $W_{\text{gate}} \in \mathbb{R}^{D \times F}$, $W_{\text{up}} \in \mathbb{R}^{D \times F}$, $W_{\text{down}} \in \mathbb{R}^{F \times D}$. The computation has 3 matrix multiplications. Each has shape $(B, T, D) \times (D, F)$ or $(B, T, F) \times (F, D)$:

$$\text{FLOPs} = 3 \times 2BTDF = 6BDFT$$

**Data Transfer**: Read input $x$ (shape $BTD$). Read 3 weight matrices (all shape $DF$). Write back intermediate and final results. Two intermediate results $BTF$ element-wise multiplied produce $BTF$. The final output is $BTD$. Count only HBM-related matrix multiplication input/output:

$$\text{Bytes Transferred} = 2(BTD + 3DF + 2BTF + BTD) = 4BDT + 6DF + 4BFT$$

*✍️Note: Each term multiplied by 2 because bf16 is 2 bytes. $BTD$ appears twice. It corresponds to reading input and writing final output. $2BTF$ corresponds to gate and up two intermediate result write-backs. They are used for element-wise multiplication.*

$$\text{AI}_{\text{SwiGLU}} = \frac{6BDFT}{4BDT + 6DF + 4BFT}$$

**b. Other GLU Variant Activation Functions (also gated)**

All GLU-type activation functions have the structure $\text{GLU}(x) = \sigma(xW_{\text{gate}}) \odot (xW_{\text{up}})$, followed by $W_{\text{down}}$ down-projection. They also have 3 weight matrices and 3 matrix multiplications. Their FLOPs are identical to SwiGLU, and their Bytes Transferred are identical too.

**c. Standard FFN Activation (non-gated, 2 weight matrices)**

Computation principle: $\text{FFN}(x) = \text{ReLU}(xW_1) \cdot W_2$, with only 2 matrix multiplications and 2 matrices:

$$\text{FLOPs} = 2 \times 2BDFT = 4BDFT$$
$$\text{Bytes Transferred} = 2(BTD + 2DF + BTF + BTD) = 4BDT + 4DF + 2BFT$$

$$\text{AI}_{\text{FFN}} = \frac{4BDFT}{4BDT + 4DF + 2BFT}$$

**📖 Simplifying MLP Arithmetic Intensity**

Take SwiGLU as an example. Divide denominator terms by $2DF$:

$$\text{AI}_{\text{SwiGLU}} = \frac{3BDFT}{2BDT + 3DF + 2BFT}$$

When $D \gg B$ and $F \gg B$, the $3DF$ term in the denominator is far larger than terms containing $BFT, BDT$. Approximately:

$$\text{AI}_{\text{MLP}} \approx \frac{3BDFT}{3DF} = BT$$

Standard FFN is similar: $\text{AI} \approx 4BDFT / 4DF = BT$.

>**💡Conclusion**: When model dimensions are far larger than batch size, the arithmetic intensity of the MLP part is about $BT$.

---

The main reuse in MLP comes from input tokens reused across multiple output channels. Weight tiles are reused across multiple tokens. In Prefill, where $BT$ is large, matrix multiplication more easily achieves higher arithmetic intensity. In Decode, each step usually has only one new token. Matrix shapes are narrow. The fixed cost of weight reads/writes is hard to amortize fully. With this clear, we now analyze Attention. Besides Q/K/V and output projection, Attention must handle the core attention that grows with context length $S$.

② **Attention Part** has two types of computation. They are linear projections (computing Q/K/V and output projection) and core attention ($QK^T$ score computation + $\text{Attn} \times V$ weighted summation). Linear projection and core attention each have two cases: MHA and GQA/MQA.

**🌟 Linear Projection Part:**

**a. MHA Standard Multi-Head Attention, $H_{kv}$ = H**

Projection matrices $W_Q, W_K, W_V, W_{out}$ are all $D \times D$, 4 in total:

$$\text{FLOPs}_{\text{proj}} = 4 \times 2BTD^2 = 8BTD^2$$
$$\text{Bytes Transferred}_{\text{proj}} = 2(BTD + 4D^2 + BTD) = 4BDT + 8D^2$$

Reading input $x$ ($BTD$) + 4 weight matrices ($4D^2$) + writing back output ($BTD$):

$$\text{AI}_{\text{proj, MHA}} = \frac{8BTD^2}{4BDT + 8D^2} = \frac{2BTD}{BT + 2D}$$

When $D \gg BT$, $\text{AI} \approx BT$. When $BT \gg D$, $\text{AI} \approx 2D$.

**b. GQA/MQA Grouped Query, $H_{kv}$ < H**

K and V projection matrices become $D \times D_{\text{kv}}$, where $D_{\text{kv}} = (H_{\text{kv}} / H) \cdot D$. Q and O projections remain $D \times D$.

$$\text{FLOPs}_{\text{proj, GQA}} = 2 \times 2BTD^2 + 2 \times 2BTD \cdot D_{\text{kv}} \cdot H = 8BTD^2$$

$$\text{Bytes Transferred}_{\text{proj, GQA}} = 2(BDT + 2D^2 + 2DD_{kv} + BDT) = 4BDT + 4D(D + D_{kv})$$

$$\text{AI}_{\text{proj, GQA}} = \frac{8BTD^2}{4BDT + 4D(D + D_{kv})}$$

Weight parameter count is reduced, thereby **reducing the data volume of reading weights from HBM**. GQA's advantage mainly shows up in reducing KV Cache memory footprint and bandwidth consumption, **not in reducing FLOPs of the linear projection part**.

**🌟 Core Attention Part:**

The inputs are $Q$ shape $(B, H, T, d_h)$, $K$ shape $(B, H_{\text{kv}}, S, d_h)$, and $V$ shape $(B, H_{\text{kv}}, S, d_h)$, where $d_h = D/H$.

**a. MHA Impact on Core Attention**:

- $Q K^T$: $(B, H, T, d_h) \times (B, H, d_h, S) \to (B, H, T, S)$, $\text{FLOPs} = 2BHTSd_h = 2BTSD$.
- $\text{Attn} \times V$: $(B, H, T, S) \times (B, H, S, d_h) \to (B, H, T, d_h)$, $\text{FLOPs} = 2BHTSd_h = 2BTSD$.

$$\text{FLOPs}_{\text{core, MHA}} = 4BTSD$$

Data transfer (read Q/K/V from HBM, write back output):

$$\text{Bytes Transferred}_{\text{core}} = 2(BTD + BSD + BSD + BTD) = 4BDT + 4BDS$$

Reading Q ($BTD$) + reading K cache ($BSD$) + reading V cache ($BSD$) + writing back output ($BTD$).

$$\text{AI}_{\text{core, MHA}} = \frac{4BTSD}{4BDT + 4BDS} = \frac{TS}{T + S}$$

*✍️Note: The arithmetic intensity of the core attention part is independent of $D$, depending only on sequence length*.

**b. GQA/MQA Impact on Core Attention**:

Under GQA, KV Cache size shrinks to $(B, H_{\text{kv}}, S, d_h)$. **FLOPs unchanged because Q still has H heads**, but Bytes Transferred for reading KV Cache is reduced:

$$\text{Bytes Transferred}_{\text{core, GQA}} = 2(BTD + 2B \cdot H_{\text{kv}} \cdot S \cdot d_h + BTD) = 4BDT + 4B S D_{\text{kv}}$$

$$\text{AI}_{\text{core, GQA}} = \frac{4BTSD}{4BDT + 4BSD_{\text{kv}}} = \frac{TS}{T + S \cdot (D_{\text{kv}}/D)}$$

GQA reduces KV Cache transfer volume. This improves the arithmetic intensity of the core attention part. The Decode stage then comes closer to compute-bound.

**📖 Simplifying Attention Arithmetic Intensity**

Combine linear projection and core attention (use MHA as example):

$$\text{FLOPs} = 8BTD^2 + 4BTSD$$
$$\text{Bytes Transferred} = (4BDT + 8D^2) + (4BDT + 4BDS) = 8BDT + 8D^2 + 4BDS$$
$$\text{AI}_{\text{Attention}} = \frac{8BTD^2 + 4BTSD}{8BDT + 8D^2 + 4BDS}$$

---

The formulas above give approximate values for individual `kernels`. Actual inference also depends on the phase of the request. Prefill processes a known input segment at once. Decode processes only the newly generated token each time. The two have different $T$, $S$, matrix shapes, and data reuse patterns. So we must discuss them separately.

The key difference between the **Prefill and Decode** phases lies in the values of $T$ and $S$:

| Phase | Meaning of T | Meaning of S |
| ------------------- | --------------------------- |------------------------ |
| **Prefill** | Length of input Prompt | Equals T (self-attention, Q/K/V from unified input) |
| **Decode** | Number of tokens generated per step | Total length of already-generated context |

**Prefill Phase (T = S)**

When $D \gg B, F \gg B$:

MLP arithmetic intensity: $\text{AI}_{\text{MLP}} \approx BT = BS$

Attention core part arithmetic intensity for both cases, substituting $T = S$: $\text{AI}_{\text{core}} \approx \frac{S \cdot S}{S + S} = \frac{S}{2}$

Similarly, Attention linear projection part arithmetic intensity for both cases: $\text{AI}_{\text{proj}} \approx BT = BS$.

For long sequences S, arithmetic intensity is high. Attention counts as compute-bound too.

>💡Prefill Phase Conclusion: The batch size is sufficiently large, or the sequence is sufficiently long. Model computation dimensions are also far larger than batch size. In these conditions, the main performance bottleneck is compute-bound. This is why Prefill phase throughput is limited mainly by GPU compute power.

**Decode Phase (T = 1, considering only per-token generation)**

When $D \gg B, F \gg B$:

MLP arithmetic intensity: $\text{AI}_{\text{MLP}} \approx B \times 1 = B$

When B = 1, arithmetic intensity is only 1. This is far below the GPU's $\frac{\text{peak compute}}{\text{bandwidth ratio}}$, so it is memory-bound. A larger batch size can improve arithmetic intensity. This is one core motivation for continuous batching.

Attention core part arithmetic intensity for both cases, substituting $T = 1$: $\text{AI}_{\text{core}} = \frac{1 \times S}{1 + S} = \frac{S}{S + 1} \approx 1 \quad (\text{when } S \gg 1)$. Arithmetic intensity approaches 1. Each byte read gives about one floating-point operation, so it is memory-bound.

Attention linear projection part arithmetic intensity for both cases: $\text{AI}_{\text{proj}} \approx B$. This is similar to MLP, so it is memory-bound when B is small.

>💡Decode Phase Conclusion: In typical inference scenarios (B=1 or small), most performance bottlenecks are memory-bound. In the Decode phase, the performance bottleneck lies mainly in HBM bandwidth. The model must read all weight parameters and KV Cache from memory. It does only a very small amount of computation per read.

This is why the core directions of inference optimization include:
- A larger batch size (continuous batching): improves MLP and projection arithmetic intensity.
- GQA/MQA: reduces KV Cache read volume, improves core attention arithmetic intensity.
- Quantization (INT8/INT4): reduces weight and KV Cache byte count.
- Model parallelism: uses more aggregate HBM bandwidth.

---

*A thought-provoking question: why can a larger batch size usually improve arithmetic intensity, and thereby improve LLM compute throughput? Does this benefit have an upper bound, and which factors set that boundary?* We can analyze this from 3 perspectives:

① **Compute Saturation and the "Carpool Effect"**

A larger batch size $B$ is a key means of moving the GPU from idle to saturated. Think of GPU inference as a large bus. Model weights are the heavy vehicle body. Input data are passengers. If you carry one passenger per trip ($B=1$), you drag tens of GB of vehicle body each trip. That is wasteful. If you fill the bus with $B$ passengers in one trip, the fixed cost is amortized. At the lowest level, this means matrix operation parallelism is fully used. Arithmetic intensity increases clearly. Each data move from memory enables more computation. This uses the GPU parallel capability and improves overall throughput.

```
LLM Inference Stage (Autoregressive Generation + KV Cache)

          ┌─────────────┐
          │ Input Queue     ← Multiple requests
          └─────┬───────┘
                │  
        ┌───────┴─────────┐
        │ Batch requests   ← Improve overall throughput
        └───────┬─────────┘
                │
        ┌───────┴─────────┐
        │  GPU Compute    
        │  ┌─────────┐    
        │  │token_1  │<── K[K_1] V[V_1]
        │  └─────────┘  
        │  ┌─────────┐   
        │  │token_2  │<── Must wait for Token_1
        │  └─────────┘
        |       |
        |       ↓   KV Cache updated to K[K1,K2] V[V1,V2]
        │  ┌─────────┐
        │  │token_3  │<── Must wait for Token_2
        │  └─────────┘
        |       |
        |       ↓   KV Cache updated to K[K1,K2,K3] V[V1,V2,V3]
        |    ......
        └───────┬─────────┘
                │
        ┌───────┴─────────┐
        │   KV Cache       │  ← Stores key-value pairs of generated tokens
        │   token_1...N    │  ← Each generation step must access all history
        └───────┬─────────┘
                │
          Single request latency ↑
          (Serial generation + memory burden)

Notes:
1. Dynamic batching improves system throughput, but single-request latency remains limited by KV Cache access.
2. As sequence length grows, KV Cache gets larger, latency increases.
3. Each new token is generated by directly appending its KV (key-value pair) to the existing KV Cache without creating new caches.
```

② **Serial Curse and Memory Burden**

The autoregressive generation nature of LLMs means it cannot be fully parallelized like traditional neural networks. It also differs from the training stage, where tokens can be computed in parallel. The batch size does not change this. The generation process is like an idiom chain game. You must write the previous character before you decide the next. One more problem. To keep context coherence, the GPU must access all previous tokens' states each time it generates a token. KV Cache stores each generated token's key-value pairs for the next attention computation step. As sequence length increases, this memory bank grows larger. It turns originally light computation into frequent lookups of historical information. This severely impacts single-request latency.

③ **Memory Wall and Speed Bottleneck**

This leads to the ultimate inference bottleneck: the memory wall. During the decoding stage, GPU compute units often idle while they wait for memory to move large KV Cache data. The actual computation time is very short. Dynamic batching can improve overall throughput by processing multiple requests at the same time. This only means the bus carries more passengers per trip. It does not make the bus itself faster. For individual users, generation latency stays limited by memory bandwidth. If data read speed cannot keep up, generation speed cannot improve, no matter how strong GPU compute is.

*During the decoding stage, the model selects one token as the generation result. It picks from the output vocabulary probability distribution (for example maximum probability or sampling by distribution). It uses that token as next input to continue generating.*

>In summary, batch $B$ can greatly improve overall system throughput. But autoregressive generation and an ever-growing `KV Cache` mean that single-request latency is ultimately limited by memory bandwidth. As generation progresses, the system can still batch multiple requests together. Each single request's per-step decoding computation still processes only 1 `token`. As KV Cache grows larger, its arithmetic intensity keeps decreasing. Performance then gradually approaches the effective computation intensity of processing alone (that is, $B \approx 1$).

Arithmetic intensity analysis explains why different stages are constrained by different hardware resources. But the model performance we perceive must also be described through TTFT, ITL/E2E Latency, and Throughput. At the same time, scheduling strategies organize the Decode of a single request into system-level batch processing. Below, we connect kernel-level bottlenecks with service-level metrics.

### 10.2.3 Latency vs. Throughput

After the arithmetic intensity analysis, we must also understand its performance impact in actual LLM autoregressive generation inference. Latency and Throughput are two core metrics for LLM inference performance.

**Core Performance Metrics**

| Metric | Optimization Goal |
| ------------------- | --------------------------- |
| **Latency** | Reduce, to improve user interaction **smoothness** |
| **Throughput** | Increase, to improve system overall **processing capacity** and **resource utilization** |

Extreme latency usually targets single-request optimization. Extreme throughput tends to increase batch size. But batch size is not the only determinant of throughput or latency. Large batches do not always bring high throughput. Small batches do not always mean low latency. Actual results also depend on `GPU` utilization, request `length distribution`, `KV Cache efficiency`, and `scheduling strategy`, among other factors.

**Batch Processing**

KV Cache reduces computation and bandwidth pressure. Then GPU core utilization improves. Throughput can improve further with batch processing.

**Batch Processing Methods**

1. **Static Batching**: Pack a fixed number of requests or tokens.
2. **Dynamic/Continuous Batching**:
   - Immediately pack the next request while the system waits to generate new tokens.
   - **Multi-request batch assembly**: requests with different lengths and progress dynamically combined, improving GPU parallel utilization.

```text
Request 1: T1,T2,T3 | Request 2: T1,T2 -> Dynamically assembled into Batch -> GPU parallel computation
```

**Benefit**: Improves overall throughput. It is particularly suitable for online serving with varying request lengths.

**Trade-offs**

| Goal | Trade-off Point | Description |
| ------------ | ---------- | -------------------------------------- |
| **Latency vs. Throughput** | Batch size | Increasing batch size → throughput ↑, but single-request latency can ↑ |
| **Efficiency vs. Precision** | Optimization technique selection | KV Cache or quantization optimizations must maintain **autoregressive causality** and **semantic accuracy** |
| **Memory vs. Performance** | KV Cache usage | Grows linearly with sequence length, constraining maximum sequence length or batch size |

**Summary**:
1. KV Cache trades additional memory and bandwidth overhead for lower redundant computation cost. When its scale is too large, memory pressure offsets its benefits and instead reduces generation speed.
2. Batch processing improves overall throughput.
3. Combining both achieves engineering balance between high throughput and low latency.
4. Engineering optimization must consider practical factors like memory, sequence length, and request length distribution.

Batch processing mainly improves resource utilization during the generation stage. Input prompt length sets the Prefill workload and the initial KV Cache size. It also sets the historical length to read at each later step. So prompt compression becomes another optimization path that acts directly on input scale and KV Cache.

### 10.2.4 Prompt Compression

In autoregressive LLMs, user-input `prompts` are not free. The model first tokenizes the prompt and maps it to embeddings. It then computes the corresponding Key and Value at each layer. It stores these intermediate KVs in cache for later stepwise generation. So overly long or detailed prompts do two things. They occupy a large amount of memory (especially as context windows grow longer). They also increase per-token attention computation, thereby lengthening latency and reducing overall inference efficiency. Excessive, redundant, or irrelevant information can also dilute the model's attention allocation. Output quality then does not improve linearly with context length. It instead worsens. To shorten prompts while retaining key information, common prompt compression strategies fall into two categories:

**1. Hard Prompt Compression**

Hard prompt compression simplifies natural language prompts by `shortening length` or `reducing complexity`. It still guides the model to generate desired responses. Common methods include two types:

<div align="center">
<img width="1500" height="400" alt="Hard prompt compression" src="/images/chapter10/chapter10-att-22a311db-e9e8-4560-a1c5-faccc8e2fd15.png" />
  <p>Figure 10.6 Hard Prompt Compression</p>
</div>

- Selecting key content from `prompt`:
    - **Sentence/token relevance filtering**: Use sentence encoders or text embeddings to match prompt sentences or tokens with query content. Sort by relevance and remove low-relevance parts. For large LLMs, reduce token count to the model capacity limit. Keep the most semantically relevant tokens.
    - **Dynamic token count control**: Train a token controller with reinforcement learning. The controller adjusts prompt length with query difficulty. It balances efficiency and output quality.

- Rewriting and compressing prompts:
    - **Concise expression**: Compress lengthy prompts into shorter, clearer formulations. Obey generation length constraints and preserve the original sentence semantics.
    - **Preserving core context**: Use dynamic attention or document summarization strategies. Extract the most important content from large volumes of documents and merge it into simplified prompts.

**2. Soft Prompt Compression**

Soft prompts free themselves from dependence on discrete tokens. They learn a set of continuous vectors to replace or supplement natural language prompts. During `training`, these vectors are learnable parameters. Backpropagation guides them to produce desired outputs. During `inference`, these vectors can serve as prefixes for Transformer input. They can also be injected into the attention mechanism in specific ways. They do not need to map back to discrete tokens. They take part in computation directly in embedding form. Common soft prompt strategies fall into two categories:

<div align="center">
<img width="1300" height="600" alt="Soft prompt compression" src="/images/chapter10/chapter10-att-bacdfd83-ea04-4dc4-ab5b-3b325c27c816.png" />
  <p>Figure 10.7 Soft Prompt Compression</p>
</div>

- Methods with frozen LLM parameters: These methods `optimize input` representations while **keeping original LLM parameters frozen**. They give diverse prompt compression strategies. They greatly improve computational efficiency and memory utilization. LLMs then apply to a wide range of task scenarios more efficiently.
- Keypoint-token-based methods: These methods `transform context into compact and reusable tokens`. They **give a strong framework for input length reduction**. They bring large efficiency improvements. But they usually require updating LLM parameters to achieve effective compression and integration.

The advantages of soft prompts are **small parameter count and reusability**. They also give good performance **without fine-tuning the main weights of the model**. Note these points:

- **Inference overhead**: Soft prompts do not automatically reduce inference computation. They still take part in the entire model's forward propagation and attention computation.
- **Interpretability**: Soft prompts are continuous vectors. We optimize them to guide model generation of specific outputs while keeping the LLM body frozen. But the vectors do not correspond to any readable words or semantic concepts. Each vector lives in high-dimensional space. Combinations across dimensions jointly act on model behavior. So interpretability is low and unintuitive.
- **Generalization ability**: We usually learn soft prompts for specific tasks or training data. Their guiding effects are relatively sensitive to cases outside the training distribution. Their generalization ability is typically worse than explicit natural language prompts or fine-tuning of the model body. They are especially sensitive to `prompt` style variations.

>From an inference mechanism perspective, hard and soft prompts both extend input sequence length and take part in self-attention computation. The difference is this. Hard prompts come from mapping discrete tokens through embeddings. Soft prompts directly inject additional learned continuous vectors into the model input representation, without changing the original LLM structure.

**3. Visual-Level Prompt Compression**

<div align="center">
<img width="1470" height="450" alt="DeepSeek-OCR structure" src="/images/chapter10/chapter10-att-43b171ec-1332-44ed-9757-8bc933a627ec.png" />
  <p>Figure 10.8 DeepSeek-OCR Structure</p>
</div>

Visual-level prompt compression has three steps:

**Step 1 Text → Image**: Convert the original text prompt into an image. The image can be a text-rendered image or a specially visually-encoded image representation.

**Step 2 Model Reading**: Extract information from the image through `OCR` or visual encoding modules. These include `CLIP`'s text encoder and specialized image-text understanding modules.

**Step 3 Compression Effect**: Visual encoding compresses long text into fixed-dimension image representations. This reduces computation pressure from `sequence length` or `token count` on autoregressive models.

# 10.3 Related Research

The discussion so far centers on standard autoregressive Transformers. They use KV Cache to reduce redundant computation. They use GQA/MQA, operator fusion, batching, and prompt compression to reduce data movement or scheduling costs. But these methods mostly keep the basic paradigm of token-by-token generation. Next, we turn to model structure and the generation paradigm itself. We observe whether we can change bottlenecks through memory form, parallelism method, or large-small model collaboration.

This section has three threads. State Space Models replace explicit long KV Cache with continuous states. Diffusion Models relax token-level autoregressive constraints in exchange for intra-block parallelism. Draft models with Speculative Decoding keep the target model's autoregressive semantics. They amortize the large model's serial decoding cost through "small model drafts, large model verifies." All three pursue faster inference. They bear different costs in quality, training cost, and system complexity.

## 10.3.1 State Space Models

<div align="center">
<img width="1100" height="350" alt="State Space Model" src="/images/chapter10/chapter10-att-762ea6e1-4f6e-4399-8a71-729a4d328cdf.png" />
  <p>Figure 10.9 State Space Models</p>
</div>

State Space Models (SSM) are an extension of traditional `RNN`. They excel in signal processing and long sequence modeling. In recent years, research has tried to apply `SSM` to natural language context modeling. SSM has an advantage in capturing long-range dependencies. Autoregressive Transformers depend on explicit KV caching. SSM instead uses continuous updates of hidden states and weight matrices learned during training. This gives **modeling of long-term dependency information**. On long sequence processing, SSM's computational complexity is lower than standard autoregressive Transformers. So speed is usually faster.

However, some SSM implementations can still have trouble keeping long-term dependencies on extremely long sequences. During training, hidden state backpropagation can suffer gradient vanishing or explosion. This leads to long-term information attenuation, which affects overall model performance in certain text generation or understanding tasks. To improve SSM's capability in long-term dependency modeling, new linear attention mechanisms have appeared, such as:

- Mamba: It optimizes state matrices and numerical stability on top of standard SSM, improving long-sequence modeling capability.
- Other RNN-based methods (like LSTM): These are not direct SSM variants, but they solve long-term dependency problems through gating mechanisms.
- S5: Building on S4, S5 discretizes continuous-time state spaces so that convolution kernels can act on the entire sequence efficiently. This discretization method is very effective in NLP tasks. It also reduces, to some extent, the problem of long-term dependency information attenuation. It does this by adjusting output structure and state update methods.

SSM's core change is how to store history. It compresses historical information into recursively updated states, thereby eliminating dependence on explicit KV Cache. But it still must process sequential states (through stored hidden intermediate states). Next, we further change "how to generate." Diffusion models try to recover multiple tokens in parallel. They do this within the position dimension or within blocks. This reduces the serial waiting from strict token-by-token decoding.

## 10.3.2 Diffusion Models

<div align="center">
<img width="1200" height="230" alt="Diffusion Model" src="/images/chapter10/chapter10-att-a99d408f-3ae5-4605-a65f-62bb05af88dc.png" />
<p>Figure 10.10 Diffusion Models</p>
</div>

As mentioned in 10.2.1 Transformer, diffusion models can also store some KV state information. This information does not change across diffusion updates. Diffusion models can generate multiple tokens in parallel across spatial positions. So their inference speed is largely free of memory constraints. They have clear advantages in large-batch generation tasks.

However, diffusion model design excels at processing spatial dimension information. Natural language is essentially a time series with strict causal dependencies. This leads to problems for diffusion models when they generate long texts or content with logical dependencies. For example, generating a code snippet can be very fast, but it easily shows clear logical or syntactic errors. Research has found that diffusion language models preferentially commit **high-confidence tokens** during decoding. They systematically defer high-entropy **low-confidence tokens**, especially logical connectives (like "because," "therefore," "but"), to later stages. This confidence-sorted generation approach triggers two problems:

- **Confidence Shortcut**: Individual tokens appear highly reasonable in local context. But their true long-range dependencies are not resolved yet. So combinations produce logical errors. The model "sees locally correct shortcuts" and commits prematurely, ignoring global constraints.

- **Answer-First Reasoning**: The model tends to commit final answers before the reasoning chain has unfolded. Later generated reasoning processes then easily become post-hoc rationalization of existing answers, and not genuine logical derivation. This inverts cause and effect between the reasoning chain and the conclusion.

In other words, diffusion models have speed advantages in completing inference. But they can be worse than autoregressive models in ensuring context consistency and causal logic. Therefore, challenges in applying diffusion models to LLMs include:

1. **Insufficient Context Consistency**
   - Diffusion models are essentially non-autoregressive (NAR) parallel generation. They cannot strictly guarantee long sequence causal dependencies and global semantic coherence.
   - For LLM tasks, especially long text generation or complex reasoning, purely parallel-generated tokens easily appear logically or semantically inconsistent.

2. **Discrete Token Alignment Problem**
   - Traditional diffusion models predict noise or scores, then map back to discrete tokens. This introduces additional bias in token distribution space.
   - If we directly use diffusion-generated sequences as LLM input, we must handle token alignment and probability distribution matching.

3. **Inference Efficiency and KV Cache Scheduling**: Diffusion model parallel generation can reduce per-token forward computation. But when we combine it with autoregressive models, we must design appropriate proposal-verify flows. These flows must cut the KV Cache call count a lot. Otherwise high latency or memory pressure can still occur.

**LLaDA 2.0: First to Scale Diffusion Language Models to Hundred-Billion Scale — Development Process**

**1. Masked Denoising Language Models (MDLMs) Background**

Masked denoising language models give a new approach to text generation. Unlike AR models, MDLMs treat text generation as an **iterative denoising process**. In each forward pass, some tokens are randomly masked. The model's task is to recover the original tokens from the unmasked context.

This paradigm shift led researchers to try **training MDLMs from scratch**. For example, `LLaDA` showed that a fully from-scratch-trained 8B-scale MDLM can rival equivalently-sized autoregressive models in expressive capability. Further, `LLaDA-MoE` first introduced **Mixture of Experts architecture** into MDLM. Results show that MoE-based MDLMs outperform dense models in both efficiency and capability. They prove **MDLM compatibility and scalability with advanced MoE architectures.**

Note that `MDLM` and `AR` models differ fundamentally in training dynamics. training strategies and hyperparameters common in AR models often do not apply to MDLMs. For this reason, research works like Quakka and OpenMoE2 studied MDLM scaling characteristics and training strategies. They give systematic guidance for the emerging denoising generation paradigm.

**2. Initializing Denoising Models Using Autoregressive Models**

AR models have strong knowledge capacity and excellent performance. So recent research has tried to **initialize MDLMs or DLMs with pretrained AR models**. This reduces training cost and narrows performance gaps. For example:

- **DiffusionLLaMA** and **Dream-7B**:
  - During training, they adopt a **mask annealing strategy**, gradually transitioning causal attention to bidirectional attention.
  - They also combine CART-based loss reweighting schemes to balance token-level learning dynamics.

- **RND1**
  - At the initialization stage, it directly converts the AR model's causal attention to bidirectional attention.
  - To preserve the original AR model's knowledge-intensive capabilities, it restricts dense layer parameter updates during training to prevent catastrophic forgetting.

**3. Block Diffusion Language Models (BDLMs)**

Block diffusion language models give a **hybrid generation paradigm**. They combine diffusion modeling with autoregressive modeling:

- **Within blocks**: Recover masked tokens through diffusion processes.
- **Between blocks**: Generate in sequence, in autoregressive fashion.
- Advantages:
  - Support variable-length text generation.
  - Can reuse KV-cache, improving inference efficiency.

BDLMs initialized from AR models, such as **SDAR**, can reach performance comparable to AR base models. This holds under different block sizes and optimization strategies.

**Block Definition Explanation**

>In diffusion models introduced into LLMs, so-called "blocks" are strictly consecutive segments of tokens. They run along the position dimension of the text sequence. Their partitioning purpose is to introduce parallel denoising while keeping the language causal structure. This concept differs from Transformer blocks based on semantic similarity, structural information, or computational efficiency.

**Diffusion Block Partitioning Illustration**

```
token indices:  1    2    3    4    5    6    7    8    9    10   11
                │    │    │    │    │    │    │    │    │    │   │
segments:       x1   x2   x3   x4   x5   x6   x7   x8   x9  x10  x11
               └───────condition input (not part of diffusion)───────┘   └──── block ────┘
```
*Tokens within the same block are processed in parallel (simultaneously generated/modified).*

**4. Current Limitations**

Although these methods perform well at small to medium scales (7B~30B), several challenges remain:

- **Limited scalability**: The feasibility of training AR-initialized diffusion models at ultra-large scales has not been fully verified.
- **Low training efficiency**: Block diffusion training has many steps. This limits training efficiency for ultra-large models on large-scale corpora.

**5. LLaDA 2.0 Training Paradigm**

The research does not train diffusion models from scratch. It adopts diffusion-style input data during AR model training. This is AR transfer learning converted to diffusion models. The paradigm conversion has 3 stages. (1) Continued pretraining from AR to full-sequence masked diffusion models. (2) Block diffusion pretraining, which moves from token-level to block-level diffusion modeling. (3) Later supervised fine-tuning and direct preference optimization for alignment and task-specific optimization.

<div align="center">
  <img width="1300" height="560" alt="LLaDA 2.0 training process" src="/images/chapter10/chapter10-att-ebe6c0af-ed4f-4c90-a5e2-547b44d21dce.png" />
  <p>Figure 10.11 LLaDA 2.0 Training Process Diagram</p>
</div>

**Step 1: Progressive Block Size Warmup**

The core idea of the progressive block size warmup phase is this. **Guide the model to adapt gradually to larger-scale parallel denoising and context modeling. Do this by progressively increasing the generation block size**.

During early training, the model works in a **near-autoregressive** manner. The block size is small, in extreme cases equal to a single token. It mainly learns stable prediction under strict causal constraints (following time sequence). As training progresses, block size increases gradually. The model begins **predicting multiple tokens in parallel within blocks** while it still keeps **autoregressive order between blocks**. You can understand this process as:

- **Intra-block receptive field gradually expands**: As block size increases, the model must **jointly model multiple consecutive position tokens. They all sit within the same block**. During training, these tokens are usually in noise-perturbed, masked states. The model does **parallel prediction and consistency modeling** across multiple positions within a block in one forward pass. It is no longer limited to single-token stepwise generation.
- **Attention structure gradually transitions**: Early in training, the model mainly follows **strict token-level autoregressive causal attention**. As blocks expand, the model **allows non-causal (bidirectional) attention or denoising-style modeling within blocks**. It then uses intra-block context information fully for joint recovery. In addition, **autoregressive causal order is maintained between blocks**. This keeps long-range dependency modeling stable while it trains the model with *think-while-correcting* capability.

Through this progressive training strategy, the model does not face large-scale parallel denoising early. It instead **transitions smoothly from autoregressive modeling to diffusion, denoising-style representation learning**. This helps to:

- Stabilize the training process, avoiding optimization instability from large `block` sizes.
- Improve the model's modeling capability gradually for **long context, complex mask patterns, and intra-block joint consistency**.
- Make AR-initialized model weights adapt more naturally to later diffusion model generation paradigms.

>Tokens between different blocks can be semantically unrelated. But the attention mechanism still tries to assign weights. This creates a risk of spurious dependency relationships in `cross-block` modeling for diffusion models. It can cause semantic confusion and `bidirectional attention mechanism` training instability. To avoid this cross-block interference, we introduce document-level attention masking. It restricts self-attention to within individual blocks. This keeps context modeling consistency and training stability.

**Step 2: Stable Training of the Stage 1 Model**

After Stage 1's large-scale training, block size is fixed at 4096 and the model switches to MDLM mode. Each block then occupies a certain amount of `KV Cache`. At this point, we can mask information with low relevance to the current block in cross-block attention computation. This greatly reduces computational overhead and lets the system process data more efficiently under the MDLM paradigm.

The model adapts to this mode. The stable training phase's focus then shifts to extensive training on filtered large-scale corpora. The aim is **to further improve the Stage 1 model's diffusion representation capability**. In this phase, the system processes each input sequence as a single block, with block size fixed at 4096. Intra-block attention can then cover the entire sequence. This gives complete intra-block context modeling, equal to the classic MDLM setting.

**Step 3: Global Attention Transformed to Local Attention**

After the first two stages of large-scale `MDLM` training, the model has learned global context information. Next, block size shrinks gradually from 4096 to smaller values. The model moves progressively from global block conditioning to local block conditioning `BDLM` mode. A smaller block size means attention computation only happens within individual blocks. This greatly reduces memory consumption and speeds up inference. It keeps local intra-block context information for semantic understanding. To keep some long-distance dependencies, the model keeps some global attention during the decay. It can then capture cross-block relationships to some extent. This preserves long-distance text modeling capability while it improves efficiency.

>BDLM and MDLM are both attention strategies in diffusion language models. MDLM emphasizes capturing global dependencies. It supports intra-block and cross-block global attention for modeling long-range relationships. BDLM focuses on local context. It mainly restricts attention to within individual blocks. This greatly improves computational efficiency and reduces memory overhead under necessary causal constraints.

**LLaDA 2.0 Achievements**

In the larger model LLaDA2.0-flash, this potential is particularly clear. The model reaches an average score of 73.18, comparable to top AR models like Qwen3-30B-A3B-Instruct-2507 (73.60). More importantly, LLaDA2.0-flash outperforms comparable AR models in `complex generation tasks`, `coding capability`, `agent capability`, and advanced mathematics. This **shows the potential advantages of diffusion architectures**.

The `LLaDA2.0` series shows the enormous potential of diffusion-based language models. They can serve as scalable alternatives to AR, and they can also work with AR. The gap with traditional models is closing fast on some general tests. In complex, structured, agent tasks like code generation and tool use, diffusion models already show stronger capabilities. This means diffusion models are likely to become a very promising research direction. They will lead the language generation field in the future.

Diffusion and block diffusion illustrate a more radical direction. They relax token-level causal order in exchange for parallel efficiency. But this also brings problems like discrete token alignment, context consistency, and KV Cache scheduling. We want to keep the target model's autoregressive distribution and minimize the target model's per-token call count. So we naturally think of speculative decoding.

## 10.3.3 [Speculative Decoding](https://research.google/blog/speculative-cascades-a-hybrid-approach-for-smarter-faster-llm-inference)

<div align="center">
  <img width="1200" height="370" alt="Large-small model collaboration" src="/images/chapter10/chapter10-att-f212f5c3-411d-4420-8774-3b4b3f1212df.png" />
<p>Figure 10.12 Large and Small Model Collaboration</p>
</div>

Large language models achieve clear results on some text tasks at the cost of inference `latency`. So the idea of large-small model collaboration solves the latency problem while keeping capability as much as possible. Large-small model collaboration has two strategies. Both address the same problem, but they are fundamentally different:

 - **Speculative Decoding**: The small model autoregressively generates a segment of candidate token sequence at once. The large model performs parallel forward computation on this sequence and verifies its consistency with the target distribution. If inconsistency occurs at some position, the system accepts the consistent token prefix up to that point. It then `rollback`s from that position, and the large model takes over generation. This process repeats until the problem is complete.
 - **Cascade Decoding**: The small model performs one forward computation for the current generation step. It then uses its **predicted token distribution uncertainty (for example maximum probability or entropy)** before it generates the token. It decides whether the small model generates this step's token directly. If not, the large model generates it with a confidence level. The whole process is: **the small model predicts whether the relevant probability reaches a threshold. If it reaches the threshold, the small model continues to generate tokens by prediction. Otherwise, the large model responds again by computing and generating the token**. Repeat until the problem is complete.

>One-sentence summary. Speculative decoding reduces the large model's serial decoding steps. It does this through "parallel verification of generated token consistency." Cascade decoding reduces the large model's call frequency. It uses "risk-aware routing based on token distribution uncertainty."

![Animation comparing speculative cascade and speculative decoding on a GSM8K arithmetic problem. Draft tokens are yellow and verified tokens are red.](https://github.com/user-attachments/assets/e4354763-8790-4261-a85f-f26909d31d61)

*Animation demonstration: Compare speculative cascade and speculative decoding methods on an arithmetic problem. The problem comes from the GSM8K dataset ("Mary has 30 sheep total. She collects 1kg of milk daily from half of them and 2kg of milk from the other half. How much milk does she collect daily?"). Draft tokens shown in yellow, verified tokens in red. The speculative cascade method arrives at the correct answer faster than speculative decoding.*

Google's team analyzed both speculative decoding and cascade decoding strategies. They found this: speculative decoding lets the small model generate draft sequences that can deviate from the target distribution. The large model then performs parallel acceptability verification. This greatly reduces the large model's serial decoding overhead. Cascade decoding uses routing mechanisms. It decides before generation whether the current step needs the large model. This keeps final generation quality no lower than the large model itself. But this strategy adds extra decision and model switching processes. So it usually does not achieve as strong a latency optimization as speculative decoding.

<div align="center">
<img width="980" height="500" alt="Quality and rejection rate curves" src="/images/chapter10/chapter10-att-6eee5734-85aa-4e4d-a061-05461f253818.png" />
<p>Figure 10.13 Quality vs. Rejection Rate Curves for Gemma 2B and Gemma 27B (γ=1)</p>
</div>

Figure 10.13 shows this. The large model's consistency rejection rate for small-model-generated tokens is high. It is higher than the large model's confidence rejection rate for small-model-predicted token distributions. So the large model's probability gives a better acceptability judgment for small-model-generated blocks than a direct comparison of model distributions. It balances quality and latency better. Google's team analyzed the quality-cost trade-off between speculative decoding and cascade decoding. They then proposed **Speculative Cascades**. This method builds a cascade structure of multiple models of increasing scale. The small model autoregressively generates `draft blocks`. A larger model performs parallel acceptability verification on the block. If verification passes, the system accepts the block directly and the small model continues to generate later drafts. Otherwise, the system discards the block and upgrades to a larger model for regeneration. Through this approach, the largest model guarantees final output quality. The small model is used as much as possible to complete acceptable generation. This balances quality, cost, and latency in the inference stage.

*In speculative cascades, a block refers to a token sequence of length k. One model generates it continuously during one autoregressive drafting phase.*

>Speculative cascades and cascade decoding share similar ideas. The former processes `blocks` and the latter processes `tokens`.

**Example illustrating the use of speculative cascades**
Suppose the question is: **"When was Datawhale founded?"**

1. **Small model drafts first**: The small model quickly generates a candidate block. For example: `[Datawhale, was, founded, in, …]`. This is equal to one block as draft.
2. **Large model verifies**: The large model does forward computation on this block to judge its acceptability. It does not force token-by-token generation.
3. **Deferral rule decision**
   - **Accept**: The system treats the small model's generated block as reliable and continues generating the next block.
   - **Reject**: The system treats the small model's block as unreliable. The large model regenerates this block. The small model continues to generate later blocks. The large model continues to test them.
4. **Iterative generation**: This process loops continuously until a complete answer is generated. Final output is guaranteed by the large model, and the small model completes acceptable generation as much as possible.

> **Advantage explanation**: This "small model drafts + large model verifies + fallback" method is very flexible. You can customize deferral rules for different scenarios. For example, you can give priority to having important information reviewed by the large model. The small model directly generates non-critical positions. This **improves inference speed while it maintains answer quality**.

<div align="center">
  <img width="1300" height="390" alt="Large-small model collaboration effects" src="/images/chapter10/chapter10-att-30ecce55-25c9-46ab-b37d-91194cf3af61.png" />
<p>Figure 10.14 Large and Small Model Collaboration Effects</p>
</div>

*In Figure 10.14, speculative cascade variants (blue and orange) achieve better quality-latency trade-offs than standard speculative decoding (green star). They do this in mathematical reasoning and summarization tasks.*

From the figure above, we can analyze this. At the same token generation speed, large-small model collaboration methods are clearly better. They win on token prediction accuracy and content order consistency evaluation. This proves the method's effectiveness and gives a new approach for accelerating LLM inference.

> `Speculative Decoding` is an important optimization technique used by many current LLM inference frameworks, such as vLLM, DSpark, JetSpec, and others. A question worth asking. In the same inference scenario, why does a small model usually generate one token faster than a large model? Why is its computational cost lower? We can analyze this from **the computation and memory access overhead needed to generate one token**.
>
> During token generation, the model must pass through all Transformer Layers in sequence to complete one forward computation. So the larger the model scale, the higher the computation and memory access cost per generated token usually is. For easier understanding, let us estimate with a simplified model. Assume the model has **25 Transformer Layers** and hidden dimension **128**. It uses **16 Heads** (each Head dimension **8**), data type **FP8 (1 Byte)**. Then, considering only per-layer hidden state reads/writes, the memory overhead estimate is about:
>
> $$\text{Activation} = 25 \times 128 \times 1 = 3200 \text{ Bytes } (3.2 KB)$$
>
> In actual inference, each layer also must read a large amount of model weights. It reads them from Attention, MLP, and other modules, and it accesses KV Cache. So the real memory access volume is far higher than the Activation estimate above. *It also grows as the LLM model expands*.
>
> **From the computation perspective**, each Transformer Layer has two main parts, Attention and MLP, with computational complexity about:
>
> $$\text{Per Layer FLOPs} \approx 16d^2 + 2nd$$
>
> Here $d$ is hidden dimension and $n$ is current context length. So the computation for this model to generate one token is about:
>
> $$\text{Total FLOPs} \approx 25 \times (16 \times 128^2 + 2 \times n \times 128)$$
>
> From the simple estimate above (actual computation varies with standard FFN, SwiGLU, MLA, or other model structures), we see this. Even generating one token requires forward computation through all Transformer Layers in sequence. It also requires continuous reading of model weights, KV Cache access, and other data. As model parameter scale grows, the computation and memory access per token grow with it. So inference latency rises too. This is one important reason why large models usually generate tokens slower than small models on the same hardware.

# 10.4 MTP + Speculative Decoding

Whether the speculative decoding above achieves clear speedup depends on the draft model. The draft model must continuously propose relatively long token blocks that the target model easily accepts. This further prompts the question. Can we, during the training stage, let the model learn the continuous conditional dependencies of multiple future tokens? Those dependencies give better representation foundations for multi-token drafting during inference. MTP (Multi-Token Prediction) is precisely built around this question.

We must first distinguish two concepts. MTP is a prediction objective or structural design in the training stage. Speculative decoding is a proposal-verify algorithm in the inference stage. MTP can help speculative decoding, but MTP does not equal speculative decoding itself. MTP also does not automatically turn one forward pass into multiple tokens already verified by the target model.

## 10.4.1 DeepSeek MTP

**MTP vs. no MTP comparison:**

DeepSeek-V3's MTP is **not about using multiple independent output heads**. It does not predict future tokens in parallel from the same backbone hidden representation. It instead adopts a **chronologically-ordered, depth-progressive cascaded structure**. Later prediction depths are conditionally modeled on the stage representation evolved from the previous stage's prediction.

*📖Tip: This progressive process occurs in continuous hidden representation space. It does not explicitly feed previously generated `discrete tokens` back into the model for autoregressive rollout. So MTP keeps the conditional dependency relationships between prediction depths at multiple time steps in the hidden representation layer. It is not token-level rollout in the traditional autoregressive sampling sense.*

**DeepSeek MTP vs. Traditional Parallel MTP:**

```text
DeepSeek Sequential MTP              | Traditional Parallel MTP
h_t                                  | same hidden representation h_t
 ↓                                   |   ├── predict x_{t+1} (token1)
stage1 representation                |   ├── predict x_{t+2} (token1, token2)
 ↓ predict x_{t+1}                   |   ├── predict x_{t+3} (token1, token2, token3)
 ↓                                   |   └── ...
stage2 representation                |
 ↓ predict x_{t+2}                   |
 ↓                                   |
stage3 representation                |
 ↓ predict x_{t+3}                   |                           
...                                  |
```

<div align="center">
<img width="1392" height="651" alt="DeepSeek MTP" src="/images/chapter10/chapter10-att-94b66ee4-00ad-4ec0-8c8c-f01dd268d646.png" />
   <p>Figure 10.15 DeepSeek MTP</p>
</div>

>DeepSeek V3 report original text: *Our principle of maintaining the causal chain of predictions is similar to that of EAGLE, but its primary objective is speculative decoding, whereas we utilize MTP to improve training.*

**DeepSeek V3 MTP itself belongs to `training objective design`, while speculative decoding belongs to `inference-stage acceleration algorithms`. The former does not directly accelerate model training. But it can give more suitable representation learning foundations for later multi-token speculative decoding.**

## 10.4.2 Gemma 4 MTP

<div align="center">
<img width="500" height="700" alt="Gemma 4 inference acceleration design" src="/images/chapter10/chapter10-att-b0cfdbb7-e1c9-433c-9345-634b10015f9d.webp" />
   <p>Figure 10.16 Gemma 4 Inference Acceleration Design</p>
</div>

In May 2026, Google introduced a multi-token drafting structure in Gemma 4's inference system. It is based on a draft model and speculative decoding,to improve LLM inference speed. Gemma 4 and DeepSeek V3 both predict multiple future tokens, but *their goals and implementation methods are not completely identical*:

- DeepSeek V3 MTP belongs to a **training-stage multi-step prediction objective**. Its core purpose is **enhancing the model's modeling capability for future semantic evolution and multi-step generation consistency**.
- Gemma 4 combines `multi-token prediction` with `speculative decoding` in the **inference stage**. It reduces the inference overhead from target model token-by-token autoregressive decoding.

Their common point: neither is limited to the single-step conditional prediction objective of traditional single-step next-token prediction. They instead try **continuously and conditionally predicting multiple future tokens from intermediate states of the existing context**.

<div align="center">
<img width="500" height="520" alt="Draft model collaboration diagram" src="/images/chapter10/chapter10-att-bd1dde30-c7ee-4b51-b9a6-111e87dd387e.png" />
   <p>Figure 10.17 Draft Model Collaboration Diagram</p>
</div>

In Gemma 4, the draft model predicts multiple future tokens on its own. It uses the context state from the target model (such as a shared KV Cache or partial intermediate activation states). The target model then verifies these "draft" token sequences. The target model accepts the prefix consistent with its own predictions. If inconsistency occurs, it resumes normal autoregressive decoding from the first mismatching position.

Now consider KV Cache. A Transformer (with $N_{layers}$ layers) generates a single token. Its computational overhead is about proportional to layer count and hidden dimension ($d$). Its complexity is about:

$$O(N_{layers} \cdot d^2)$$

So we do not let the target model itself complete multiple token rollouts. Large-parameter models have higher computational cost for token-by-token generation. Some target models have more layers and larger hidden dimensions. For them, single-token inference cost is usually far higher than smaller draft models. With `speculative decoding + MTP`, Gemma 4 can greatly improve LLM overall inference speed.

When vocabulary weight scale is large, complete matrix multiplication operations and softmax computation bring high computational and memory bandwidth overhead. To reduce this cost further, Gemma 4's inference system combines optimization ideas based on vocabulary partitioning and candidate filtering. The core ideas include:

<div align="center">
<img width="400" height="420" alt="Draft model optimization" src="/images/chapter10/chapter10-att-9bd7674f-ba1d-4164-aefe-4bc82558a6e6.webp" />
   <p>Figure 10.18 Draft Model Optimization</p>
</div>

- Divide the large vocabulary into multiple candidate vocabulary partitions with clustering methods. Extract the corresponding embedding representations.
- Based on the current logits, compute candidate scores for different vocabulary partitions.
- Run later matrix multiplication and softmax computation only on higher-scoring candidate vocabulary partitions. This reduces overhead from complete vocabulary computation.

So Gemma 4's overall inference acceleration does not only depend on speculative decoding, the draft model, and KV Cache sharing. It also combines efficient vocabulary partitioning and candidate filtering optimization.

# 10.5 Summary

This chapter centers on one core question. Model capability is essentially set. Why does the same LLM show different speed and cost under different hardware, different request scales, and different generation stages? How do we optimize against bottlenecks? The answer can be summarized as one chain:

$$
\text{Training yields capability}
\rightarrow
\text{Autoregressive inference presents capability}
\rightarrow
\text{Prefill/Decode produce different data flows}
\rightarrow
\text{Arithmetic intensity determines hardware bottleneck}
\rightarrow
\text{Scheduling, caching, compression, and structural modifications optimize}
$$

**Review of Opening Questions**

| Opening Question | Chapter Conclusion |
| --- | --- |
| How to evaluate inference performance? | TTFT mainly reflects the wait from request entering the model to first token. ITL/TPOT reflects the adjacent token output interval during Decode. E2E Latency reflects single-request complete time. Throughput reflects the system unit-time processed token count. Low latency and high throughput are different goals, requiring scenario-specific evaluation. |
| Why are training and inference different? | Training uses known ground-truth preceding context and causal mask. This enables time-dimension parallel computation of entire sequences and saves activations for backpropagation. Inference uses model-generated preceding context. It must be serial between tokens. But per-step internal matrix operations can still be parallelized. |
| What problems do Prefill, Decode, and KV Cache solve? | Prefill processes the prompt once and builds historical KV. Decode processes one new token per step while it reads existing KV. KV Cache avoids redundant computation of old token K/V. But it grows with context length, which brings memory capacity and HBM bandwidth pressure. |
| How to judge compute-bound or memory-bound? | Divide FLOPs by HBM data transfer volume to get arithmetic intensity, then compare with the hardware's peak compute/bandwidth ratio. Prefill usually more easily improves reuse and approaches compute-bound due to more tokens. Small-batch Decode usually approaches memory-bound because weight and KV Cache moves dominate. |
| What bottlenecks do optimization methods each address? | FlashAttention, operator fusion, and tiling reduce intermediate tensor reads/writes. GQA/MQA reduce KV Cache. Quantization reduces weight and cache byte count. Continuous batching amortizes weight reads and improves throughput. Prompt compression reduces Prefill and initial cache scale. SSM and diffusion change memory or generation paradigms. Speculative decoding reduces target model serial decoding work. MTP gives a better training representation foundation for multi-token drafting. |

So the most important takeaway of this chapter is a habit, not a "universal acceleration method." Locate bottlenecks by stage. First distinguish Prefill from Decode. Then judge whether the problem comes mainly from computation volume, HBM traffic, KV Cache, request scheduling, or autoregressive serial dependency. Finally select the corresponding optimization. All methods have costs. Larger batches can increase single-request waiting. Cache compression can lose information. Non-autoregressive generation can weaken causal consistency. Draft models require additional models and verification flows. A truly effective inference system must make holistic trade-offs among quality, latency, throughput, memory, and cost.

## Reflection Questions

**Basic:**

1) What are the connections between training and inference?

2) How to obtain arithmetic intensity, and what can this metric be used for?

3) What are common inference acceleration methods and their corresponding core principles?

**Advanced:**

1) When we apply Diffusion Models (DMs) to LLM inference, they show non-autoregressive (NAR) parallel generation advantages. They reduce inference latency and KV Cache memory footprint effectively. But the NAR characteristic gives up strong sequential context dependency. Which approaches can combine the parallel efficiency of diffusion models with the context coherence of autoregressive models?

>Discrete diffusion models propose token candidates in parallel. Autoregressive models then perform context consistency verification. This greatly reduces inference latency and KV Cache overhead while it keeps generation quality. It also skips traditional noise prediction steps to align proposals with the AR target space.

*Diffusion model generated tokens serve as preselected sequences (proposals)*

2) In long-context inference, Transformer self-attention has $O(n^2)$ complexity, and KV Cache grows linearly with context length. To reduce inference memory footprint and ease the long-sequence "forgetting" problem, are there more efficient methods? These methods must reduce KV storage cost while they keep or even improve the model's long-range dependency modeling capability.

>Transformer self-attention has $O(n^2)$ computational complexity, and `KV Cache` grows linearly with context length in long-context inference. To solve this, we can explore a selective, hierarchical, prediction-driven KV Cache management framework. This framework introduces **learnable multi-layer parameter modules (similar to MoE)** in the Transformer. It extracts key information from `Prompt` during the encoding phase. This reduces redundant tokens entering KV Cache and lowers cache overhead from prompts. Meanwhile, gating mechanisms control information retention. The framework adopts multi-timescale hierarchical memory to separate short-term from long-term information. It also combines prediction needs for dynamic KV Cache addition and deletion. It greatly reduces inference memory footprint and computational cost. This method is also likely to maintain or even enhance the model's capability for long-distance text dependency modeling.

3) Autoregressive generation is a strict stepwise dependency mechanism. Once the model generates an erroneous token at some step, the error propagates to all later steps. The current model can only "continue generating" and cannot "backtrack to correct." Are there structural improvements? After the model finds local errors, can it modify only necessary preceding tokens and resume generation without starting from scratch?

>A possible improvement. Change bidirectional attention mechanisms, or build bidirectional + autoregressive hybrid architectures. This enables inference processes with backtrackable, correctable capability...

## References
- [Long-Context Language Modeling Survey](https://arxiv.org/abs/2503.17407)
- [LLaDA 2.0: First to Scale Diffusion Language Models to Hundred-Billion Scale](https://github.com/inclusionAI/LLaDA2.0/blob/main/tech_report.pdf)
- [Large-Small Model Collaboration](https://arxiv.org/pdf/2405.19261)
- [DeepSeek V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [Gemma 4 Inference Acceleration](https://x.com/googlegemma/status/2051694045869879749)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://docs.sglang.io/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/overview.html)
- https://arxiv.org/html/2608.05687
- https://arxiv.org/html/2605.29123v1
- https://github.com/vllm-project/speculators
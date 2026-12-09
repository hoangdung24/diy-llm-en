---
title: "Chapter 5: Attention Improvements and Mixture of Experts"
description: "Top-K routing, load balancing, expert parallelism, and the DeepSeekMoE design."
---

The paper "Attention Is All You Need" appeared in 2017. Since then, the Transformer became the core mechanism of modern LLMs. Parameter scale and context windows keep growing. The original Transformer architecture now meets more bottlenecks in computational complexity, memory overhead, and model capacity. Recent research focuses on two directions:

- **Extending context processing capability**: Handle longer sequences with limited resources. [FlashAttention optimizes attention kernels for GPU utilization. PagedAttention improves KV Cache memory management](ch6). MLA compresses Key-Value representations. Hybrid Attention balances computational efficiency with modeling capability.
- **Expanding model capacity**: Improve expressive power with about the same computation. MoE routes tokens dynamically, so the model activates only a small number of experts. This method expands parameter scale at nearly constant FLOPs. MoE is now a key architectural choice for mainstream LLMs.

Agents, long-context reasoning, and complex Tool Use need long-context modeling and efficient inference at the same time. These needs drive the evolution of both directions.

This chapter focuses on changes to the Attention mechanism, that is, Attention Alternatives. We start from classic attention. Then we introduce the design ideas and core principles of various attention variants. We compare them by computational efficiency, memory overhead, and applicable scenarios.

## Learning Objectives

1. At the LLM architecture level, which techniques extend context window length? Consider attention mechanism variants, position encoding improvements, and KV Cache optimization.
2. Explain MoE's basic concepts and mechanisms, including gating networks and sparse activation. Describe which bottlenecks in large model training and inference (for example, computational cost and model scalability) MoE addresses.
3. Why does the MoE architecture improve model performance in practice? What are the fundamental reasons behind its efficiency?

*Keep these questions in mind as we continue.*

## 5.1 Attention Improvement Methods

<div align="center">
<img width="470" height="447" alt="image" src="/images/chapter5/chapter5-att-58bd5958-ba12-4522-bc73-6c14911fae30.png" />
   <p>Relationship between Attention processing time and context length</p>
</div>

As context length increases, standard attention meets several bottlenecks:
- The computation and storage of the attention score matrix grow quadratically with sequence length (complexity $O(n^2 d)$). The KV Cache grows linearly with context. Both increase memory pressure and make computation speed drop sharply.
- Attention scores disperse over long distances. Position encoding also drifts during extrapolation. These effects make the model's long-text modeling ability decay slowly. This phenomenon is stronger in deeper models.

### 5.1.1 Hybrid Attention

We first analyze the root cause of quadratic growth in standard attention. Assume hidden dimension $d$ and sequence length $n$. For one Transformer layer, the computation flow is $\text{Softmax}(QK^\top/\sqrt{d})V$ → MLP. The time complexity is:

$$O(n^2 d + n^2 + n^2 d) \approx O(n^2 d)$$

Standard attention grows quadratically with context length. Linear attention mechanisms (for example, Mamba and RNN) compress history into a hidden state of fixed size:

$$S_t = S_{t-1} + k_t v_t^T, \quad y_t = W_t S_t$$

Inference complexity: $O(n d)$.

Compare the inference efficiency. Standard attention adds one KV pair for each new token, so the KV Cache grows linearly with context. This burden is heavy for very long sequences. Linear attention keeps a **hidden state of fixed size**, so the inference memory is **constant**. This property is friendly for long sequences.

Why do most LLMs still use standard attention?

- **Training efficiency**: Standard attention processes whole sequences in parallel through matrix operations. It uses hardware at high utilization. Linear attention also supports parallelism, but its throughput still lags on current hardware.
- **Expressive power**: Standard attention enables exact global interaction between any two tokens. Linear attention compresses history into fixed states. It loses fine-grained context, so it is weaker on complex reasoning and long-distance fact retrieval.

Hybrid Attention combines both methods. It uses standard attention in some layers to keep global interaction. It uses linear attention in other layers to reduce overall overhead.

**Nemotron 3 Super**: Alternating Mamba + standard attention. Mamba handles sequence modeling at linear complexity. Standard attention compensates for global interaction shortfalls.

<div align="center">
<img width="527" height="767" alt="image" src="/images/chapter5/chapter5-att-d6d19c2e-ae13-4494-8a58-69ae821c384b.png" />
   <p>Nemotron 3 Super (120B-A12B)</p>
</div>

**2. KDA**

Nemotron combines existing modules directly. The Kimi team chose a different path with KDA. KDA introduces $\text{Diag}(\alpha_t)$ into the linear attention recurrence. This term controls the decay of the hidden state in each dimension. The model then manages the retention and forgetting of historical information at a finer grain. It also becomes more sensitive to sequence position relationships.

<div align="center">
<img width="855" height="372" alt="KDA Architecture" src="/images/chapter5/chapter5-att-f33e459d-449b-487b-8bcc-192c9003d0b0.png" />
   <p>KDA</p>
</div>

The corresponding principle is expressed as:

$$S_t = (I - \beta k_t k_t^T) \text{Diag}(\alpha_t) S_{t-1} + \beta k_t v_t^T$$

<div align="center">
<img width="855" height="372" alt="KDA Formula Visualization" src="/images/chapter5/chapter5-att-6142dada-4d8f-48c8-bd2c-363197704722.png" />
   <p>KDA Formula Visualization</p>
</div>

KDA is a linear attention mechanism. Its core idea builds on Gated DeltaNet and adds a learnable forgetting mechanism for each hidden dimension ($\text{Diag}(\alpha_t)$). In GDN, all hidden dimensions share one learnable forgetting coefficient. All dimensions then decay historical information at the same rate. KDA extends this coefficient to a vector. Each hidden dimension learns an independent forgetting rate. Different dimensions then decide how much history to keep or forget, based on training data. This feature improves the flexibility of memory representation.

The Kimi team sees a link between this design and RoPE. RoPE does more than introduce rotary position encoding. Different hidden dimensions also map to different rotation frequencies. The model then represents position relationships at different time scales.

In the overall design of Kimi Linear, the team ran many experiments. Under their model configuration, a **~3:1 ratio of linear-to-standard attention layers** gives the best balance. That balance is between model performance and computational efficiency. However, model scale, network structure, training strategy, and hardware platform influence this ratio. The ratio is not a universal optimum for all models. Under different architectures or training conditions, you must adjust it from experiment results.

Models that use Hybrid Attention are not limited to the ones above. Many other models explore similar architectural approaches, along with other Attention improvement methods.

### 5.1.2 DeepSeek Sparse Attention (DSA)

Hybrid Attention replaces the attention mechanism in whole layers, which reduces overall complexity. The DeepSeek team chose a different approach. They introduce a lightweight indexer before standard attention. The indexer predicts the most relevant Key tokens for each Query. Attention then runs only on these candidate tokens. Computation drops from global $O(n^2)$ to about $O(n \cdot k)$ ($k \ll n$).

<div align="center">
<img width="1185" height="726" alt="image" src="/images/chapter5/chapter5-att-e4afd350-ef53-440c-a80c-d9b0eaa5a9bb.png" />
   <p>DSA</p>
</div>

For an input Query and Key, the lightweight indexer computes relevance scores first. Each score shows how relevant a Key token is to the Query:

$$S = f(Q, K)$$

Here $f(\cdot)$ is a lightweight indexing function. Its cost is far lower than standard attention. Then select the top-$k$ most relevant candidate tokens:

$$\mathcal{C} = \text{TopK}(S, k)$$

Finally, run standard Scaled Dot-Product Attention only on the candidate set $\mathcal{C}$:

$$\text{Attention}(Q, K_{\mathcal{C}}, V_{\mathcal{C}}) = \text{Softmax}\left(\frac{Q K_{\mathcal{C}}^T}{\sqrt{d}}\right) V_{\mathcal{C}}$$

Full attention runs only on a small number of candidate tokens. Computational complexity then drops sharply. The model keeps expressive power because it selects the most relevant tokens.

**Training strategy**: DSA uses two-stage training. ① Stage 1: pre-train with standard attention on shorter context. The model then learns basic language modeling. Stage 2: add the lightweight indexer on top of the Stage 1 parameters and switch to long context. The model slowly adapts to sparse attention computation and learns effective candidate token selection strategies.

② A randomly initialized indexer can hurt model performance. To reduce this effect, at the start of Stage 2, freeze the main model parameters and optimize only the indexer. *Use standard attention distributions as teacher signals*. Align the sparse and dense attention distributions with **KL divergence loss**:

$$\mathcal{L} = D_{KL}\left(P_{\text{Dense}} \parallel P_{\text{Sparse}}\right)$$

Here $P_{\text{Dense}}$ is the standard attention distribution. $P_{\text{Sparse}}$ is the sparse attention distribution. After the first indexer alignment, unfreeze the parameters and optimize the indexer and main model together. The model then keeps its original language modeling. It also improves the representation of sparse attention and its long-context modeling ability.

Why staged training and not direct joint training? Language modeling and sparse index learning are two different optimization objectives. If you optimize both from the start, a randomly initialized indexer can fail to filter candidate tokens well. It can then disrupt attention computation and basic language learning. Learn the language representations first. Then add and optimize the sparse indexer. This order reduces training difficulty, improves stability, and gives better final performance.

Beyond Attention optimization, researchers also study the FFN, another core Transformer component. Attention models interactions between tokens. The FFN mainly handles feature transformation and knowledge storage. Its parameter count usually holds a large share of the Transformer. In recent years, more LLMs use the MoE architecture. MoE replaces dense MLPs with sparsely activated expert networks. It expands the model parameter scale at about the same computational cost. Next, we analyze MoE's basic principles, core components, and its use in various LLMs.

## 5.2 MoE Principles

MoE is a sparse activation architecture. Its basic idea replaces the Transformer's single FFN with multiple expert networks that run in parallel. A router then decides which experts process each input token. During one forward pass, each token activates only a small number of experts (for example, Top-1 or Top-2). The other experts stay inactive. The model then holds a very large parameter count, but each computation activates only a fraction of it. This design gives large model capacity at a relatively low computational cost.

> **Note**: Most research shows MoE works best at large parameter scales with sufficient data and compute. At small scale or with limited resources, MoE can underperform an equivalent dense model. The result also depends on task type, data volume, and implementation details.

**An analogy**: An MoE model is like a large library (the expert collection). When a reader (the input data) arrives, the reader does not search all shelves. A librarian (the router) guides the reader to the relevant sections (sparse activation). The reader still reaches all the library's knowledge (the enormous parameter capacity), and the search stays fast.

### 5.2.1 Routing Mechanisms and Load Balancing

In MoE models, the routing mechanism (also called the gating mechanism) selects a few experts. It selects them from the full set for each forward pass. The current mainstream routing approach is **Top-K** routing, which uses learnable gating scores. Two execution strategies derive from it: **Token Choice (TC)** and **Expert Choice (EC)**. Both use learnable gating mechanisms and usually pair with load balancing strategies.

> Early attempts used reinforcement learning to optimize discrete routing. They treated routing as a policy learning problem. Gradient variance, training stability, and computational cost made this direction uncommon in large-scale MoE.

Assume $N$ experts, input $x$, gating function $G(\cdot)$ for the expert weights, and $E_i(\cdot)$ for the output of expert $i$. The core TC/EC formula is:

$$y = \sum_{i \in \mathcal{T}} G_i(x) E_i(x)$$

**The key is the set $\mathcal{T}$**. Sparsification comes from the **Top-k** selection. TC and EC share the same $G(x)$ computation, which has two steps:

- **Scoring**: Compute the routing scores $h(x) = x \cdot W_g$.
- **Sparsification**: Keep only the top $k$ experts and apply softmax normalization. The unselected $N-k$ expert weights become zero, so those experts *do not participate at all* in this forward pass. The model then keeps efficient FLOPs despite enormous parameters.

> $W_g$ is the router's learnable linear projection layer. It maps each token's features to a score vector (logits) with one entry per expert. The score shows the match between the token and each expert. The model then applies the top-k strategy to these scores. In TC mode, each token selects the experts that fit it best. In EC mode, each expert selects the tokens that fit it best.

*📖Tip: The key to learnable routing is not the specific routing form (TC and EC and others). **The key is whether the input representations already hold sufficient semantic structure.** That structure makes samples separable in representation space. Expert selection then stays stable and meaningful.*

<div align="center">
<img width="1000" height="520" alt="Token Choice Mode" src="/images/chapter5/chapter5-att-648d1892-b01e-4d40-9c2b-50478d2eeccf.png" />
   <p>Token Choice Mode</p>
</div>

In **TC mode**, the matrix $W_g$ acts as an expert specialty archive. It maps hidden features to the capability space of the expert set. Each token compares itself with each expert's "specialty archive." It then selects the Top-K experts that fit it best.

**Simple MoE Top-k Token Choice Implementation Steps**

Step 1: Define the Expert Network
```python
class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            # Dimension expansion
            nn.Linear(dim, dim * 4),
            # Non-linear activation to improve expressiveness
            nn.ReLU(),
            # Restore to original dimension
            nn.Linear(dim * 4, dim)  
        )

    def forward(self, x):
        return self.ffn(x)  # Forward propagation
```
Each expert network is composed of `Linear → ReLU → Linear`. It processes routed tokens in that expert's own feature subspace. The expert then gives a distinguishable semantic transformation. The combined Top-K output then becomes more expert-specific.

Step 2: Define the TC MoE Network
```python
class TC_MoE(nn.Module):
    def __init__(self, dim, num_experts, k):
        super().__init__()
        # Set number of experts
        self.num_experts = num_experts
        # Set number of experts each token selects
        self.k = k
        # Router: maps input to expert feature space
        self.router = nn.Linear(dim, num_experts)
        # Create list of expert modules (each expert is independent)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])
    def forward(self, x, tokens=None, verbose=False):
        # Get batch size and feature dimension
        B, D = x.shape
        # Compute each expert's score for each token, use softmax for probability distribution
        gate_scores = F.softmax(self.router(x), dim=-1)  # gate_scores: [B, E]

        # Token selects the top-k highest-scoring experts and their scores
        # topk_scores: [B, k] (selected expert probability values)
        # topk_idx:    [B, k] (selected expert indices)
        topk_scores, topk_idx = gate_scores.topk(self.k, dim=-1)
 
        # Initialize output tensor with same shape as input
        out = torch.zeros_like(x)

        # Process each token's corresponding top-k position separately (same token may be processed by different experts)
        for i in range(self.k):
            # B represents total number of processed tokens
            # expert_ids represents each token's i-th Top-K selected expert index, shape: [B]
            expert_ids = topk_idx[:, i]
            # expert_weight represents each token's weight for the i-th Top-K selected expert, shape: [B]
            expert_weight = topk_scores[:, i]

            # Used to accumulate outputs of all experts at the current i-th selection position
            expert_output = torch.zeros_like(x)

            # Iterate over all experts, let the corresponding expert process tokens assigned to it
            # e_id represents the expert index corresponding to the Top-K expert processing
            for e_id, expert in enumerate(self.experts):
                # Create mask: 1 when token's i-th selected expert index equals current expert e_id, else 0
                # mask shape: [B, 1], used to zero out tokens not belonging to this expert before expert computation
                mask = (expert_ids == e_id).float().unsqueeze(1)

                # mask.sum() represents the number of tokens belonging to this expert; if 0, this expert has no task this round
                if mask.sum() == 0:
                    continue

                # Only feed tokens belonging to this expert into this expert's feed-forward network
                # Note: using x * mask preserves tensor shape consistency and retains the backpropagation path
                expert_output += expert(x * mask)

            # Weight the i-th selected position's expert output by corresponding weight and accumulate into final out
            # expert_weight.unsqueeze(1) becomes [B, 1] for broadcasting multiply to [B, D]
            out += expert_output * expert_weight.unsqueeze(1)

        # out: weighted-aggregated vector representation of each token over Top-K experts
        return out
```
**The above demonstrates the key components of Top-K TC MoE. Runnable code at [Top-K TC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20TC.py).**

TC_MoE(dim=32, num_experts=10, k=2), input text:
>"MoE is a powerful mechanism!", "Mixture of experts models are very efficient."

Output:
>Byte-level tokenization gives 33 tokens. Expert load statistics cover experts 0 to 9. Total processed tokens: [13, 13, 16, 14, 9, 6, 20, 19, 18, 4]

<div align="center">
<img width="1000" height="773" alt="Expert Selection Mode" src="/images/chapter5/chapter5-att-d665c6bd-88be-4b35-9199-71dbfe74b9ba.png" />
   <p>Expert Selection Mode</p>
</div>  

- In **EC mode**, $W_g$ acts as a "semantic navigator." It maps a token's hidden features to each expert's semantic space. It then gives this navigation signal to all experts. Each expert reads this "navigation information" and selects the Top-K tokens that fit its capability range.

**Simple MoE Top-k Expert Choice Implementation Steps**

Step 1: Define the Expert Network
```python
class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
    def forward(self, x):
        return self.ffn(x)
```

Step 2: Define the EC MoE Network
```python
class EC_MoE(nn.Module):
    def __init__(self, dim, num_experts, k):
        super().__init__()
        # Total number of experts
        self.num_experts = num_experts
        # Maximum number of tokens each expert can select  
        self.k = k
        # Router for outputting E expert scores per token                
        self.router = nn.Linear(dim, num_experts)  
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])  
    def forward(self, x, tokens=None, verbose=False):
        # Get total number of input tokens B_total and dimension D
        # B_total represents the total number of all tokens (batch × token count)
        B_total, D = x.shape

        # Router computes matching scores for each token and each expert, output dimension: [B_total, num_experts]
        # softmax ensures all expert scores sum to 1
        gate_scores = F.softmax(self.router(x), dim=-1)

        # EC mode: "expert picks tokens"
        # Transpose to [num_experts, B_total]
        # scores_T[e][t] = score of expert e for token t
        scores_T = gate_scores.transpose(0, 1)

        # Each expert selects top-k most relevant tokens from all tokens
        # topk_idx: indices of Top-K tokens selected by each expert
        # topk_scores: corresponding routing scores
        # Dimensions: [num_experts, k]
        topk_scores, topk_idx = scores_T.topk(min(self.k, B_total), dim=-1)

        # dispatch_weights size: [B_total, num_experts]
        # Initialize dispatch_weights
        dispatch_weights = x.new_zeros((B_total, self.num_experts))

        # For each expert e, write the top-k token scores into corresponding positions
        for e in range(self.num_experts):
            # topk_idx[e] is a list of Top-K token indices
            # topk_scores[e] is the scores of Top-K tokens
            # Fill dispatch_weights: normalize each expert's scores over tokens
            for t_idx, s in zip(topk_idx[e].tolist(), topk_scores[e].tolist()):
                dispatch_weights[t_idx, e] = s

        # Initialize output out, same size as input x
        out = torch.zeros_like(x)

        # Forward computation for each expert
        for e_id, expert in enumerate(self.experts):

            # mask: whether this expert selected this token
            # mask[t] == 1 → token t was selected by this expert
            # Dimension: [B_total, 1]
            mask = (dispatch_weights[:, e_id] > 0).float().unsqueeze(1)

            # If expert selected no tokens, skip computation
            if mask.sum() == 0:
                continue

            # Ensure each expert only processes its selected Top-K tokens
            # mask zeros out tokens not belonging to this expert; different experts may process the same token
            expert_out = expert(x * mask)

            # Add expert output back to final output weighted by its dispatch weight
            # dispatch_weights[:, e_id] is each Top-K token's weight for this expert
            out += expert_out * dispatch_weights[:, e_id].unsqueeze(1)
        return out
```
**The above demonstrates the key components of Top-K EC MoE. Runnable code at [Top-K EC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20EC.py).**

EC_MoE(dim=32, num_experts=10, k=2), input text:
>"MoE is a powerful mechanism!", "Mixture of experts models are very efficient."

Output:
>Byte-level tokenization gives 33 tokens. Expert load statistics: each expert processes exactly 2 tokens. Some tokens were never processed at all, for example: `['混', '合', '模', '型'...]`.

In each forward pass, the model computes only on the expert subset $\mathcal{T}$ that the Top-K routing mechanism selects. This process gives sparse inference. The routing mechanism has two core jobs. **First, select the most suitable few experts for each input. Second, fuse the outputs of these activated experts with the routing weights**.

The routing mechanism bases its selection on the input hidden state. After embedding, position encoding, and preprocessing, the input tokens produce hidden states. These hidden states feed the router (usually a linear layer or a small MLP), which computes the expert scores. The row-column dimension distinction sets the granularity of sparsification:

- **TC mode**: For each token (each row of the matrix), select the Top-K experts. Select them on the expert dimension (the column dimension).
- **EC mode**: For each expert (each column of the matrix), select the Top-K tokens. Select them on the token dimension (the row dimension).

**TC vs EC**:

Run both code examples [Top-K EC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20EC.py) and [Top-K TC](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Top-K%20TC.py) to compare the two routing strategies directly.

1. **In TC mode**, each token selects its most suitable Top-K experts. This action is like "student finds advisor." Advantage: every token gets at least an attempted assignment. Semantic completeness is then high, and information loss risk drops. Disadvantage: expert **load imbalance**. A few "popular" experts handle the vast majority of tokens. They receive full training and clearly outperform the others. Many "cold" experts stay idle for a long time and their capability stalls. **This gap skews the model: strong in high-frequency domains, weak in low-frequency domains.**
2. **In EC mode**, each expert selects its most desired Top-K tokens from all tokens. This action is like "advisor picks students." The mechanism limits each expert's processing volume (an enrollment quota). It then lowers or removes expert load imbalance and supports balanced expert capability growth. The cost: some tokens go unselected by any expert (dropped). The model then loses semantic information or skips context segments. **This loss raises the risk of misinterpretation or errors during understanding and reasoning. It also lowers final LLM performance.**

**Conclusion**: TC gives high semantic completeness but tends to **polarize** expert capability. EC gives good load balancing but carries a potential semantic loss risk. The two modes represent the classic trade-off between information completeness and load balancing in sparse expert systems. Recent research also explores ways to settle this trade-off.

**Load Balancing Strategies:**

| Strategy | Core Idea | Explanation |
|----------|-----------|-------------|
| [Auxiliary load balancing loss](https://yangyutu.github.io/llm_book.github.io/docs/chapter_LLM_arch/LLM_moe_sparse_architectures.html) | Add a regularization term to the training loss. It pushes the token count and routing probability toward an even spread across experts. It stops a few experts from handling the vast majority of tokens. | The earliest and most classic method. `Switch Transformer` and many later MoE implementations use it. |
| [Capacity control + expert capacity + overflow mechanism](https://mljourney.com/mixture-of-experts-moe-routing-algorithms-for-sparse-llms) | Set a capacity limit for each expert. If tokens exceed the limit, they go to a fallback path (or dropout, or a backup expert). This limit prevents single-expert overload and neglect of "cold" experts. | Most MoE systems control per-expert load with a capacity factor plus expert capacity. They then manage overflow conditions. |
| [Dynamic, loss-free load balancing](https://www.emergentmind.com/papers/2408.15664) | Avoid extra training gradients. Adjust the routing scores dynamically with a per-expert bias, based on historical load statistics. This method stabilizes the routing distribution without an auxiliary loss. | The recent work "Loss-Free Balancing for MoE" proposes this approach. It is more stable than the traditional auxiliary loss and does not disrupt the original model optimization objective. |
| [Improved router, similarity-preserving routing](https://arxiv.org/abs/2506.14038) | Design the router so that semantically similar tokens receive a similar expert assignment. Keep an even spread across experts. Reduce redundant routing and expert load skew. | It improves convergence speed and load balancing. |
| [Improved expert structure, routing mechanism](https://arxiv.org/abs/2511.10971) | Change the expert parameterization (for example, use orthogonal bases). Or use more stable and interpretable routing scores instead of plain linear logits. This change improves routing stability and expert utilization. | This recent work lowers the traditional routing instability and expert idleness. It also gives a more even expert load. |
| [Hybrid shared + routed expert pools](https://arxiv.org/pdf/2401.06066) | Set some experts as shared experts that all tokens activate. Set the rest as routed experts. The shared experts cover all tokens even under extreme routing imbalance, which reduces token dropout and semantic loss. | In engineering practice, DeepSeekMoE uses this approach to balance semantic coverage and expert specialization training. |

Some MoE research does not need a complex intelligent router (such as Top-K learnable routing). **Hash routing** and other non-learning methods also exist:

- **Hash principle**: Fixed hash functions map input tokens to experts. This design gives good load balancing and a low-overhead implementation.
- **Hash limits**: Hash routing is generally weaker than learnable routing in semantic flexibility and fine-grained expert specialization. However, it still shows strong competitiveness in several benchmarks and engineering scenarios.

<div align="center">
<img width="800" height="480" alt="Hash Routing" src="/images/chapter5/chapter5-att-e5b160fb-1410-418d-aa48-f790095a5f01.png" />
   <p>Hash Routing</p>
</div>

Take [LSH](https://proceedings.neurips.cc/paper_files/paper/2024/file/61674667d642ae52f6bb281bea90ee29-Paper-Conference.pdf) as an example. It uses **fixed, non-trainable** hash functions. Each hash function projects the input token embedding $x \in \mathbb{R}^d$ onto a plane. A random vector $a_i \in \mathbb{R}^d$ and a random bias $b_i$ define the plane. The function then quantizes the result with bucket width $\epsilon$. This width controls the token capacity of each bucket indirectly. The function then maps $x$ to an integer hash bucket indexed by $i$ as $h_i(x)$.

$$
h_i(x) = \left\lfloor \frac{a_i^\top x + b_i}{\epsilon} \right\rfloor
$$

Here $D$ is the number of composite hash functions, that is, the random projection directions. This method does not optimize the hash parameters with gradients. The routing results still change dynamically as $x$ (the Token Embedding) evolves during training. LSH achieves load balancing **in a probabilistic way**. Its locality sensitivity also preserves weak locality, so similar tokens are more likely to fall into the same hash bucket. LSH thus acts as a "weak semantic" non-learnable routing.

*`Bucket width` $\epsilon$ is the quantization step size in the formula above. The model uses it to bucket continuous projection values, and wider buckets gather more vectors into the same bucket.*

> **Note:** The formula with $\epsilon$ above describes **random projection + scalar quantization** LSH. The example code below uses **random hyperplane sign hashing**. It takes the sign of the projections and encodes them as bit strings. Both belong to the LSH family but differ in implementation details. Do not map the formula parameters to the code line by line.

**Simple MoE Implementation Based on LSH Routing Mechanism:**
```python
import torch
import torch.nn as nn
# Simple character-level tokenizer
class CharTokenizer:
    def __init__(self):
        self.vocab = {}
        self.inv_vocab = {}
    def build_vocab(self, texts):
        chars = set("".join(texts))
        self.vocab = {c:i for i,c in enumerate(sorted(chars))}
        self.inv_vocab = {i:c for c,i in self.vocab.items()}
    def encode(self, text):
        return [self.vocab[c] for c in text]
    def decode(self, ids):
        return "".join([self.inv_vocab[i] for i in ids])

# Expert FFN
class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
    def forward(self, x):
        return self.ffn(x)

# LSH Router
class LSHRouter(nn.Module):
    def __init__(self, d_model, num_experts, n_hashes=8):
        super().__init__()
        self.num_experts = num_experts
        self.n_hashes = n_hashes
        self.register_buffer(
            "random_vectors",
            torch.randn(n_hashes, d_model)
        )
    def forward(self, x):
        projections = x @ self.random_vectors.T
        signs = (projections > 0).long()
        hashes = signs @ (1 << torch.arange(self.n_hashes, device=x.device))
        expert_ids = hashes % self.num_experts
        return hashes, expert_ids

# LSH-MoE
class LSH_MoE_Text(nn.Module):
    def __init__(self, dim, num_experts, n_hashes=8, vocab_size=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)  # Embedding layer
        self.dim = dim
        self.num_experts = num_experts
        self.router = LSHRouter(dim, num_experts, n_hashes)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])

    def forward(self, token_lists, verbose=True):
        """
        token_lists: list of LongTensor, each tensor is one text's token IDs
        """
        lengths = [t.size(0) for t in token_lists]
        total_tokens = sum(lengths)
        x_flat = torch.cat(token_lists, dim=0)  # [total_tokens]
        x_flat = self.embedding(x_flat)         # [total_tokens, D]

        hashes, expert_ids = self.router(x_flat)
        out_flat = torch.zeros_like(x_flat)

        expert_load = torch.zeros(self.num_experts, dtype=torch.long, device=x_flat.device)
        for e_id, expert in enumerate(self.experts):
            mask = (expert_ids == e_id).float().unsqueeze(1)
            n_tokens = int(mask.sum().item())
            expert_load[e_id] = n_tokens
            if n_tokens > 0:
                out_flat += expert(x_flat * mask) * mask

        # Split back to original sentences
        outputs = []
        start = 0
        for l in lengths:
            outputs.append(out_flat[start:start+l])
            start += l
        if verbose:
            print("\n========== LSH-MoE Token Hash Mapping ==========")
            start = 0
            for idx, l in enumerate(lengths):
                for j in range(l):
                    token_idx = start + j
                    print(f"Sentence {idx}, Char {j}: Hash={hashes[token_idx].item()} -> Expert {expert_ids[token_idx].item()}")
                start += l
            print("\n========== LSH-MoE Expert Load Statistics ==========")
            for e in range(self.num_experts):
                print(f"Expert {e}: {expert_load[e].item()} tokens")
            print("------------------------------------------------\n")

        return outputs

# Test
if __name__ == "__main__":
    sentences = ["你好世界", "今天天气很好"]
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(sentences)
    token_lists = [torch.tensor(tokenizer.encode(s), dtype=torch.long) for s in sentences]
    dim, num_experts = 16, 5    # Embedding dimension per token, number of experts
    moe_text = LSH_MoE_Text(dim=dim, num_experts=num_experts, vocab_size=len(tokenizer.vocab))
    outputs = moe_text(token_lists)
    for i, out in enumerate(outputs):
        print(f"Sentence {i} output shape: {out.shape}")

```
Input:
>dim, num_experts = 16, 5

Output:
>Per-sentence token hash mapping and LSH_MoE expert load statistics.

*Output results change dynamically as the embedding layer evolves.*

**MoE Routing Mechanism Comparison**

| Routing | Core Idea | Learnable? | Advantages | Disadvantages | Typical Use |
|----------|----------|------------|-----------|--------|-------------|
| **Top-K (TC/EC)** | The gating network computes token-expert scores. It selects the Top-K experts for computation | Yes | Semantically flexible, adapts to the data distribution. It can combine with load balancing loss and noisy gating. Good performance. | Needs training. Load skew risk at large scale. High communication overhead. | DeepSeek-MoE, GPT-MoE, Qwen, Switch Transformer |
| **Hash routing** | Fixed hash functions map the input to experts. Examples are LSH and random hash | No | Natural load balance. No router training. Very efficient. Low communication cost. | Weak semantic expressiveness. Cannot allocate experts dynamically from the task. | Large-scale inference, lightweight MoE, some sparse training experiments |

MoE appeared early, but widespread LLM use began after 2021 (Switch Transformer, GLaM). Recent models (for example, DeepSeek-R1) further show MoE's potential in high-performance inference tasks. Core challenges remain in training stability and optimization efficiency:

- **In shallow stages**, token representations evolve quickly. The input distributions show strong non-stationarity, and the semantic structures are not yet stable. The router then receives high-noise inputs. Expert assignment decisions then have high variance, and training convergence becomes harder.
- **Common load imbalance** gives different experts clearly uneven training samples. Some experts train fully. Others stay undertrained from a lack of activation, which can even produce "dead experts."

**Sparse learnable routing (for example, Top-K) adds discrete decision processes, so gradient estimation has high variance**. Expert networks also receive gradient updates only `when selected by routing`. The **routing network receives training signals from samples and `updates continuously`**. This **gradient asymmetry under conditional computation** makes different modules depend on different data distributions during optimization. It then becomes hard to coordinate the optimization steps, and training instability grows.

>**Learnable-routing MoE models optimize route-induced sub-objectives at different iteration steps**. The overall optimization process then shows `non-stationarity` and `path-dependence`, which raises training difficulty.

*📖Tip: In MoE architectures, gradient updates are conditional. Routing decisions set their update paths. When the routing network changes, the optimization objectives and the gradient paths for backpropagation also change. This effect appears as an optimization inconsistency problem from conditional computation.*

### 5.2.2 MoE Variants

In MoE models, each expert acts as a "teacher" that processes a portion of the input (tokens). In practice, two common problems stop experts from forming true "specialized domains":
1. **Knowledge mixing**: The tokens assigned to an expert can be diverse and cover many types of knowledge. This case is like a teacher asked to teach math, history, and art at the same time. The teacher then struggles to teach every subject thoroughly.
2. **Knowledge duplication**: The tokens processed by different experts can have overlapping knowledge needs. This case is like several teachers all preparing the same materials. Each teacher then does redundant work. No teacher can highlight a personal "specialty." The experts then lack a clear "professional division of labor."
These two problems together can stop MoE models from reaching their theoretical maximum. Experts then struggle to "each do their own job." These limits can inspire smarter routing strategies. Each expert can then focus on its own "domain." The sections below introduce two MoE variants. They address knowledge clutter and duplication.

**1. DeepSpeed-MoE** lowers MoE training costs across the full stack: model structure, training systems, and inference acceleration. Sparse expert models then beat equivalent-quality dense models in training cost, deployment efficiency, and real-time performance. This work pushes ultra-large-scale LLMs toward greater efficiency and practicality:

- **Parameter efficiency**: DeepSpeed-MoE proposes PR-MoE and its distilled compressed version MoS. PR-MoE uses a fixed MLP plus "expert residual correction" to reduce parameters and communication. It then uses "pyramid-shaped expert counts" to concentrate experts in deeper layers, which gives higher parameter efficiency. MoS compresses the model further with staged distillation. It keeps MoE performance and speeds up inference clearly.
- **Distillation compression for inference acceleration**: MoS compresses PR-MoE with "staged knowledge distillation." It uses a shallower sparse student model. The student replaces the original model and runs faster. Direct layer reduction degrades model capability. Teacher signals throughout training cause student underfitting. MoS then uses a "two-stage" approach. Early training uses distillation to learn the teacher distributions stably. Later training turns off distillation and optimizes only the language model loss, so the student develops its own generalization. In practice, MoS shrinks the model size by 3.7× and stays faster than an equivalent-quality dense model.
- **System optimization upgrades**: A system-level rewrite of MoE parallelism and communication makes MoE faster and more stable. This holds in real large-scale training and inference:
    - Different layers have inconsistent expert counts. The system then uses flexible combinations of expert parallelism, expert slicing, data parallelism, and tensor slicing. Each layer then gets the parallelization approach that fits it best.
    - This adaptive parallelism lets MoE scale stably across hundreds of GPUs. It also avoids load imbalance and memory waste.
    - For communication, DeepSpeed-MoE reduces All-to-All complexity from $O(p)$ to $O(p/L)$ with tensor slicing. It also uses hierarchical All-to-All to reduce cross-node latency. The core optimization rewrites MoE's sparse rearrangement as an explicit data layout transformation. It reduces key kernel latency by over 6× and speeds up inference clearly.

>Hierarchical All-to-All splits up the original one-shot, global, all-GPU token communication in MoE. It follows the hardware topology and uses multi-layer communication level by level. It first completes high-speed All-to-All within the same node, then exchanges the necessary data across different nodes. This method reduces cross-machine communication volume clearly.

**2. Switch Transformer** expands the model parameter count sharply without a large increase in per-sample FLOPs. Its core strategy replaces dense FFNs in standard Transformers with sparsely activated expert collections. Different inputs then activate different experts. Parameter capacity grows without a large increase in computational cost. Key techniques include auxiliary loss functions for load balancing. They also include low precision for intermediate transmission and medium precision for critical routing decisions:

- **Router computation**: The router computes logits for the token representations $x$. Usually a softmax on the logits gives the probability distribution $p_i(x)$ over the experts.
- **Actual routing decision**: It uses the Top-1 strategy. Each token goes to the single highest-scoring expert for FFN execution. The softmax probabilities serve mainly for statistics and the auxiliary loss. The actual forward computation uses only the selected expert (sparse activation). Top-1 routing is simpler than Top-k. It also reduces cross-device communication and the computation from experts called at the same time. Hardware and communication efficiency then improve.
- **Over-capacity handling**: If an expert receives more tokens than its capacity, the excess tokens **do not execute that expert's FFN**. They are "dropped" and pass only through the residual connections to the next layer. **The excess tokens then generate no gradients for that expert**.
- **Router Z-loss**: Routing logits can produce extreme values at low precision. To prevent this, the model adds a penalty term on the logit magnitude. This term reduces the softmax sensitivity to extreme inputs and improves training numerical stability.
- **Smaller initialization**: Random router initialization is difficult. The model then samples the weight matrices from truncated normal distributions with mean 0. A suitable reduction of the initialization scale of certain linear layers and FFNs lowers early-training gradient variance. It also reduces early instability and improves model capability.

<div align="center">
<img width="1200" height="600" alt="Switch Transformer" src="/images/chapter5/chapter5-att-33892936-0c5c-4743-8047-6e65d9d85401.png" />
   <p>Switch Transformer</p>
</div>

>Switch Transformer's sublayer order uses the **Self-Attention → FFN/MoE** structure. This order is key to efficient training and deep semantic modeling:
>
>① **Self-Attention first (establish global semantics)**:
>Compute the similarities and dependencies among all tokens. Self-Attention lets each token form weighted connections with all other tokens in the context. It then generates contextualized representations with rich context information. These representations keep the word's own semantic features. They also carry relational information from the whole sentence or a longer context. The model then understands each token's role, function, and context position in the global semantic structure.
>
>② **FFN/MoE later (expert feature enhancement)**:
>The later FFN or MoE layer takes Self-Attention's contextualized features and runs independent nonlinear semantic enhancement on each token. For MoE, the router can then use the rich context information. It then assigns tokens to the experts that match them best. Expert specialization then improves, and early-stage router instability drops.
>
>Switch Transformer's pipeline of "first acquire global relations, then enhance individual features" gives the highest semantic modeling efficiency in Transformers. A reversed order puts FFN/MoE on raw embeddings without context. This order weakens feature enhancement. It can also disrupt the original geometric relationships among tokens through nonlinear transformations. The Self-Attention similarity computation then loses accuracy. The model can then fail to capture dependencies, which lowers Transformer expressiveness and training efficiency.

>Switch Transformer emphasizes stability and simplified FLOPs. DeepSpeed-MoE emphasizes expert distribution and model distillation. Together they form two design ideas for modern MoE:
>
>① Precision-communication tiered design, which reduces training costs.
>
>② Dynamic constraints and structural adjustments, which improve training stability and expert specialization.

### 5.2.3 MoE vs. Dense Models

MoE beats traditional dense models because it **expands the model parameter scale while keeping computation about constant**. Model representational capacity and performance then improve clearly. MoE experts are also **sparsely activated**, so only a small number of experts join each computation. Each expert (usually a feed-forward network) can then exist as an independent module on a different device. The router sends the matching tokens to the right devices from the input. Each expert's device then completes its own computation. This natural structural partition gives MoE efficient **expert-level parallelism**. Expert parallelism is an essential strategy for ultra-large-scale models. It is also a foundation for modern LLMs. It lets them break capacity and performance bottlenecks in multi-machine, multi-GPU environments.

<div align="center">
   <img width="1000" height="560" alt="MoE vs Dense" src="/images/chapter5/chapter5-att-b9945e0c-9a88-4127-a267-2f1c0b62d132.png" />
   <p>Figure 5.7 MoE vs Dense Model</p>
</div>

The figure above shows that, under the experimental settings shown, MoE architectures converge faster and perform better than dense models. Specific conclusions depend on data scale, training recipe, and evaluation tasks.

MoE research has two common practice paths:

- **Dense → Sparse upgrade (Upcycling)**: Convert a trained dense model to MoE to reuse prior training results and weights.
- **From-scratch MoE training**: Start from a random or specialized initialization to train MoE, so experts and routers co-evolve from scratch.

Empirical results show these two paths diverge clearly under different settings. For example:

- OLMoE's experiments found that a TC-routing MoE trained from scratch catches up to upcycled models. It then passes them at around 500–600B tokens. This point equals about 25% of the original dense model's training data compute budget.
- Komatsuzaki et al. studied upcycling with EC routing. They reported a from-scratch MoE needs about 120% of the original dense training volume. At that volume, it catches up to the upcycled model. The differences come from variations in experimental paradigms and routing strategies.

OLMoE's experiments also mention that various parameters of the original dense model can place certain constraints on the upcycled model. OLMoE then chose to train the MoE model from scratch during the upgrade.

>OLMoE's experiments show one result. With limited data, the conversion of a trained dense model to MoE adds two structural factors. These factors hinder early learning stability:
>
>① The original dense model's weights already hold strong general capabilities. After MoE conversion, these parameters must partly "forget" past representations and reshape into expert-specialized capabilities. **However, gradient flow stays influenced by the old representations, so historical distributions easily disrupt new learning signals. This effect appears as a "forgetting and relearning difficulty."**
>
>② MoE routers usually start from a random initialization. **They then show a near-random or uniform allocation in early training. A clear expert division of labor is then hard to form in the first half of training.**
>**By the time the routers slowly stabilize, learning rates have often already decayed.**
>The router's "specialty" mapping of experts then stays "fuzzy." This effect is a "router learns too late" situation.

Successful upcycling cases also exist in engineering practice. For example, Qwen1.5-MoE in the Qwen series transformed an existing dense model into MoE. It kept or improved performance and clearly improved computational parameter efficiency. With fewer active parameters, it matched the performance of larger dense models.

>**Why such large differences like 25% vs 120%?**
>1. Routing strategy differences (TC vs EC): TC and EC differ fundamentally in several ways. The differences cover load balancing, expert differentiation speed, and early training dynamics. These differences strongly affect from-scratch convergence speed.
>2. Different model paradigms: Decoder and encoder architectures differ in training objectives and information flow. The upcycling benefit then varies by paradigm.

## 5.3 MoE Applications

MoE is not only a **Transformer** technique. It is a general "conditional computation framework" that fits many neural network architectures. Its core idea lets different experts handle different types of data or subtasks. MoE then has wide use beyond Transformers:
- In **CNNs** as dynamic convolutions to improve visual modeling variety.
- In **speech recognition** to let different experts focus on different phonemes or noise conditions.
- In **recommendation systems** to solve multi-task ranking problems.
- In **reinforcement learning** as multi-strategy, multi-skill experts.
- In **multimodal models** to give cross-modal expert collaboration.

MoE's structural independence and division-of-labor capability made it a foundational module in large models. It scales model parameters, improves representational capacity, and reduces computational cost. Next, we introduce MoE's use in LLMs.

### 5.3.1 MoE and LLMs

In LLMs, MoE usually adds a router. It then replaces or expands the single FFN module in Transformers into a sparse sub-network of multiple independent experts. Each token activates only a small number of experts during forward and backward propagation. The model then grows its parameter capacity and representational capability without a large increase in per-computation cost.

### 5.3.2 Mini LLM + MoE Implementation

**Step 1: Build a Byte-level Tokenizer**
```python
class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 259
        self.bos = 256 # Beginning of sequence — tells the LLM that an independent text segment or input sample starts here.
        self.eos = 257 # End of sequence — tells the LLM that a text segment ends here.
        self.pad = 258 # Padding — during model training or inference, multiple texts of varying lengths typically need to be grouped into a batch.
        # <pad> is appended to shorter sequences to make all sequences in the batch equal length, enabling efficient matrix operations.
```

This vocabulary has a total size of 256+3, composed of two parts:
 1. Basic byte encodings: 256 in total. They represent all possible single-byte values from 0 to 255 in computers. Any text, in any language or encoding, then encodes into a sequence of numeric Token IDs without loss.
 2. Special function tokens: 3 in total. They provide text structural information. The model can then process and understand text segment boundaries and batch alignment for computation.

```python
def encode(self, text, add_bos=True, add_eos=True):
    # Encode input text using UTF-8 charset to obtain byte sequence b
    # Each byte value 0-255 corresponds to one Token ID
    b = text.encode('utf-8', errors='surrogatepass')
    ids = list(b)   # Convert UTF-8 byte sequence to Token ID list
    if add_bos:
        # Mark text beginning, add <bos> Token ID
        ids = [self.bos] + ids 
    if add_eos:
        # Mark text ending, add <eos> Token ID
        ids = ids + [self.eos] 
    return ids # Return the final processed Token ID sequence
def batch_encode(self, texts, pad_to=None):
    # pad_to specifies the target length for each Token ID sequence in the batch (force alignment)
    encs = [self.encode(t) for t in texts] 
    # If pad_to is unspecified, use the longest sequence length in the current batch; otherwise use the specified pad_to length
    maxlen = max(len(x) for x in encs) if pad_to is None else pad_to
    pad = self.pad

    # Pad all sequences to maxlen length by appending [pad] at the end of each sequence, force-aligning into a regular tensor
    arr = [x + [pad] * (maxlen - len(x)) for x in encs] 
    
    # Record the true lengths of original sequences — this information will be used for Attention to prevent the model from attending to [pad] tokens
    lengths = torch.LongTensor([len(x) for x in encs])  

    # Return the padded-aligned Token ID tensor for model input, and the true sequence length tensor for Attention
    return torch.LongTensor(arr), lengths
```
*📖Tip: A character is the abstract unit with the smallest semantic function in human language. Examples are the letter `A`, the Chinese character `中`, and the symbol `+`. A byte is the smallest addressable physical unit for computer storage and data transmission. One or more bytes represent a character. This rule is the core mechanism of character encoding.*

The batch_encode stage returns both aligned tensors and unaligned sequence lengths for these reasons:
- Irregular tensors cannot feed directly into hardware (GPU, TPU) that is optimized for high-performance parallel computation. Alignment is a necessary preprocessing step for batching and hardware parallelism. This padding solves the parallel computation problem. It also adds computational redundancy (for example, the [pad] tokens here).
- The original sequence length information tells the model where the trailing [pad] starts. The Attention mechanism can then mask out these tokens. The model does not waste computational resources or attention on irrelevant data, so it focuses only on real input information.

**Step 2: Build the Self-Attention Layer**
```python
        self.qkv = nn.Linear(d_model, d_model * 3) 
        self.out = nn.Linear(d_model, d_model)
    def forward(self, x, mask=None):
        B, T, D = x.shape # Input tensor dimensions
        # Linear projection of Q, K, V
        qkv = self.qkv(x)  # Project input [B, T, D], obtaining a fused tensor of shape [B, T, 3*D]
        q, k, v = qkv.chunk(3, dim=-1) # Split into Q, K, V along the last dimension, each [B, T, D]

        # Multi-head splitting via view(): Q, K, V reshape [B, T, D] -> [B, T, nhead, d_k]
        # Transpose: Q, K, V reshape [B, T, nhead, d_k] -> [B, nhead, T, d_k]
        q = q.view(B, T, self.nhead, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.d_k).transpose(1, 2)

        # Compute Q-K inner product similarity, shape [B, nhead, T, T]
        # Divide by √d_k for scale normalization to prevent overly large dot products causing gradient vanishing after softmax
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Attention Mask operation
        if mask is not None:
            # mask is typically [B, T]; generate mask ~mask.bool() where positions to mask are 1
            # Multiply by -1e9 to set masked positions to extremely small negative values
            attn_mask = (~(mask.bool().unsqueeze(1).unsqueeze(2))) * -1e9
            scores = scores + attn_mask  # Apply mask to scores

        # Softmax normalization: convert scores to attention weights; extremely negative positions → weights near 0 (masked out)
        attn = F.softmax(scores, dim=-1) 
        # Attention-weighted sum: weights attn multiplied by Value, producing weighted-sum output [B, nhead, T, d_k]
        out = torch.matmul(attn, v)

        # Transpose back to [B, T, nhead, d_k], then use contiguous().view() to concatenate all heads back to original D dimension [B, T, D]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)
```

**Step 3: Build the MoE Layer**

The simplified MoE layer parameters:
   - d_model: input and output dimension, that is, the Transformer layer hidden size.
   - d_ff: the internal hidden dimension of the expert, the expanded dimension inside each expert FFN.
   - n_experts: the number of experts, the count of parallel FFN modules in the MoE layer.
   - k: the Top-K active experts. Each token routes to K experts for processing.
   - capacity_factor: the per-expert capacity coefficient. The model uses it to compute the maximum number of tokens each expert can receive for load balance.
   - B, T, D, N: batch size, maximum or fixed sequence length after padding, model feature dimension, and total token count.
   Batch size is the number of input samples per batch. Here d_model is each token's embedding dimension. The total token count in the batch is $B \times T$.

```python
class MoELayer(nn.Module):
    def __init__(self, d_model, d_ff, n_experts=4, k=1, capacity_factor=1.25, noisy_gating=True):
        super().__init__()
        assert k in (1,2) # Ensure K active experts is 1 or 2
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.k = k
        self.capacity_factor = capacity_factor
        self.noisy_gating = noisy_gating

        # Gating network: computes matching scores (logits) between each token and n_experts experts.
        self.w_gating = nn.Linear(d_model, n_experts, bias=False)
        if noisy_gating:
            # Noise network: introducing noise helps distribute tokens more evenly across experts during training, mitigating load imbalance.
            self.w_noise = nn.Linear(d_model, n_experts, bias=False)

        # Expert networks — each expert is an independent FFN
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(), # Using GELU activation function
                nn.Linear(d_ff, d_model)
            ) for _ in range(n_experts)
        ])

    def _noisy_logits(self, x):
        """
            x : Flattened input token vectors, shape [N, D] (N=B*T).
            Returns: Expert logits with noise, shape [N, E].
        """
        logits = self.w_gating(x)
        
        # Introduce random noise during training mode when noisy_gating is enabled
        if self.noisy_gating and self.training:
            # Use sigmoid to map w_noise output to [0, 1] as noise standard deviation
            noise_std = torch.sigmoid(self.w_noise(x))

            # Add normally-distributed noise — this enhances randomness, aiding load balancing during training
            logits = logits + torch.randn_like(logits) * noise_std
        return logits

    def forward(self, x, mask=None):
        B, T, D = x.shape
        N = B * T
        x_flat = x.view(N, D)  # [B, T, D] -> [N, D]

        logits = self._noisy_logits(x_flat)
        scores = F.softmax(logits, dim=-1) # Normalized expert selection weights, [N, E]

        if self.k == 1:
            top1 = torch.argmax(scores, dim=-1)  # Top-1 expert index selected per token, [N]
            # Dispatch Mask: [N, E], marks each token's selected Top-1 expert with 1
            dispatch_mask = F.one_hot(top1, num_classes=self.n_experts).to(x.dtype)
            # Extract each token's selected Top-1 expert score as final combination weight, [N]
            combine_weights = torch.gather(scores, 1, top1.unsqueeze(1)).squeeze(1)
            # Compute the maximum number of tokens each expert can process
            capacity = int((N/self.n_experts)*self.capacity_factor)+1

            expert_inputs = []
            expert_indices = []
            for e in range(self.n_experts):
                # Find original indices of tokens that expert e should process, [N]
                idx = torch.nonzero(dispatch_mask[:, e], as_tuple=False).squeeze(-1)
                if idx.numel() > capacity:
                    # Expert e capacity check — if exceeded, discard excess tokens
                    idx = idx[:capacity]
                # Save tokens that expert e needs to process
                expert_inputs.append(x_flat[idx])
                # Record original indices of tokens expert e needs to process
                expert_indices.append(idx)
            # Initialize output
            out_flat = torch.zeros_like(x_flat)

            # Iterate over each expert
            for e in range(self.n_experts):
                if expert_inputs[e].size(0)==0:
                    continue   # Expert e has no tokens to process
                # Expert e processes tokens
                y = self.experts[e](expert_inputs[e])
                out_flat[expert_indices[e]] = y  # Place expert e's output back at its original sequence position
            out_flat = out_flat * combine_weights.unsqueeze(1)  # Multiply all expert-processed results by combination weights
            return out_flat.view(B, T, D)
        else:
            # Top-2 simplified implementation
            # Each token selects Top-2 expert scores and indices, [N, 2]
            topk_vals, topk_idx = torch.topk(scores, k=2, dim=-1)
            # Compute max tokens per expert
            capacity = int((N/self.n_experts)*self.capacity_factor)+1
            expert_buckets = [[] for _ in range(self.n_experts)] # Initialize storage
            for i in range(N):
                for j in range(2):
                    e = int(topk_idx[i,j].item())      # Top-K expert index
                    w = float(topk_vals[i,j].item())   # Corresponding token combination weight
                    expert_buckets[e].append((i,w)) # Store: token original index, weight

            out_flat = torch.zeros_like(x_flat) # Initialize output
            for e in range(self.n_experts):
                bucket = expert_buckets[e]
                if len(bucket)==0:
                    continue
                if len(bucket) > capacity:
                    bucket = bucket[:capacity]  # Per expert: discard tokens exceeding capacity

                # Convert token original indices to tensor: [C] (C = count after capacity limit)
                idxs = torch.tensor([i for i,_ in bucket], device=x.device, dtype=torch.long)
                # Corresponding combination weights to tensor: [C]
                weights = torch.tensor([w for _,w in bucket], device=x.device, dtype=x.dtype)
                inp = x_flat[idxs]  # Get tokens expert e needs to process, [C, D]
                y = self.experts[e](inp)
                # Multiply expert output by weights, accumulate onto output tensor (Top-2 superposition); the same token may be processed by multiple experts
                out_flat[idxs] += y * weights.unsqueeze(1)
            return out_flat.view(B,T,D)
```

The MoE architecture above combines two strategies for load imbalance:
1. **Noisy Gating**
   - Principle: Add normally-distributed random noise to the router logits. A data-dependent standard deviation modulates the noise: $\sigma = \text{Sigmoid}(W_{\text{noise}}x)$.
   - Effect: During training, this noise slightly perturbs the Top-K selection results. The router then chooses different expert combinations for input tokens. This noise **improves expert diversity** and **reduces router determinism**, which spreads the load.

2. **Capacity Limiting**
   - Principle: Set a maximum capacity for each expert: $C_{expert} = \lceil (\frac{N}{E}) \times capacity\_{factor} \rceil$. If the tokens routed to an expert exceed $C_{expert}$, the model *discards* the excess tokens.
   - Effect: All experts then process only a limited number of tokens. A few experts cannot overwhelm the token resources. The computation time of the entire MoE layer then stays predictable and stable. However, discarded tokens lose part of their input semantic information. If a token passes through no expert at all, model convergence speed and final accuracy drop.

**Step 4: Build the Complete Transformer Block**

The model supports switching between a traditional FFN and MoE. One Transformer Block contains two sublayers in order: the Self-Attention layer, then the FFN or MoE. The Switch Transformer figure shows the structure.

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, d_ff, use_moe=False, moe_params=None, dropout=0.1):
        super().__init__()
        # First sublayer: Multi-head self-attention
        self.attn = SimpleSelfAttention(d_model, nhead) 
        
        # LayerNorm layer: LN1 before attention layer
        self.ln1 = nn.LayerNorm(d_model)
        # LayerNorm layer: LN2 before FFN/MoE layer
        self.ln2 = nn.LayerNorm(d_model) 
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        self.use_moe = use_moe
        
        # Second sublayer: use FFN or MoE based on use_moe
        if use_moe:
            assert moe_params is not None
            # Sparse MoE layer 
            self.moe = MoELayer(**moe_params)
        else:
            # Traditional Feed-Forward Network (FFN)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff), # Expand dimension
                nn.GELU(),                # Activation function
                nn.Linear(d_ff, d_model)  # Restore dimension
            )
            
    def forward(self, x, mask=None):
        # Transformer Block forward propagation
        # First sublayer: Self-attention module
        # 1. Layer Norm (LN1) -> 2. Attention -> 3. Dropout -> 4. Residual connection (+)
        attn_out = self.attn(self.ln1(x), mask=mask)
        x = x + self.dropout(attn_out)
        
        # Second sublayer: FFN / MoE module
        if self.use_moe:
            # MoE path: Layer Norm -> MoE -> Dropout -> Residual connection
            moe_out = self.moe(self.ln2(x), mask=mask)
            x = x + self.dropout(moe_out)
        else:
            # FFN path: Layer Norm -> FFN -> Dropout -> Residual connection 
            ffn_out = self.ffn(self.ln2(x))
            x = x + self.dropout(ffn_out)
        return x
```

**Step 5: Mini LLM + MoE Model**
```python
# Mini LLM + MoE model
class MiniMoELLModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, n_layers=4, d_ff=1024,
                 use_moe_layer_index=None, moe_params=None):
        """
        use_moe_layer_index: which layers use MoE, e.g. [1,3]
        moe_params: MoE parameter dictionary, automatically injects d_model and d_ff
        """
        super().__init__()
        self.vocab_size = vocab_size      # Vocabulary size — no need to consider special token prediction
        self.d_model = d_model            # Token Embedding dimension

        # Token + Position encoding
        self.tok_emb = nn.Embedding(vocab_size, d_model) # Token embedding layer
        self.pos_emb = nn.Embedding(4096, d_model)        # Learnable position encoding, max context window length limited to 4096

        # Transformer layers
        self.layers = nn.ModuleList()
        # Determine whether to use MoE
        if use_moe_layer_index is None:
            use_moe_layer_index = set() # Default: use standard FFN
        else:
            use_moe_layer_index = set(use_moe_layer_index)
        # Configure MoE-related parameters
        if moe_params is not None:
            moe_params = moe_params.copy()        # Copy parameters, inject LLM's d_model and d_ff
            moe_params.setdefault("d_model", d_model)
            moe_params.setdefault("d_ff", d_ff)

        for i in range(n_layers):
            use_moe = (i in use_moe_layer_index)  # Determine if current layer uses MoE module
            self.layers.append(
                TransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    d_ff=d_ff,
                    use_moe=use_moe,
                    moe_params=moe_params
                )
            )

        # LayerNorm + output layer, weight-tied with embedding
        self.ln_f = nn.LayerNorm(d_model) # Final Layer Normalization
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False) # Language model head, logits projection
        self.lm_head.weight = self.tok_emb.weight   # Weight tying

    def forward(self, idx, mask=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0) # Generate position indices [1, T]
        x = self.tok_emb(idx) + self.pos_emb(pos)      # Input embedding = Token Embedding + Position Embedding, [B, T, D]
        for blk in self.layers:
            x = blk(x, mask=mask)   # Pass through Transformer blocks containing Attention and FFN/MoE
        x = self.ln_f(x)            # Final Layer Normalization
        logits = self.lm_head(x)    # Project to vocabulary dimension, obtaining logits [B, T, vocab_size]
        return logits  # Return logits for loss computation or Softmax probability prediction
```
*Mini LLM = Token Embedding + Position Encoding + Transformer Layers + Output Projection*

>What is the role of LayerNorm before the output projection in the Mini LLM?
>
>Layer Normalization before the final prediction head (lm_head) is a standard step. Its core purpose is to stabilize and normalize the model's output hidden representation $x$. It runs independent per-sample normalization on each token embedding's d_model-dimensional features. The features $x$ that enter the final linear projection layer then have about the same scale and distribution. This normalization stabilizes the model training process, which allows higher learning rates and faster convergence. It also helps lm_head map uniformly-scaled features back to the vocabulary (logits) with better accuracy. LLM prediction accuracy then improves.

**The above demonstrates key module code for MoE in Mini LLM applications. Complete runnable code at [Mini LLM+MoE](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter5/Mini%20LLM%2BMoE.py)**

---

## 5.4 DeepSeek Innovations

### 5.4.1 DeepSeek V3 Key Innovations

DeepSeekMoE is a Mixture of Experts model that targets **extreme expert specialization**. It addresses the **knowledge mixing** and **knowledge duplication** problems in traditional MoE models. Model performance and parameter efficiency then improve sharply at a moderate computational cost. The `DeepSeekMoE` architecture reaches expert specialization mainly with two strategies:

<div align="center">
<img width="1350" height="600" alt="DeepSeekMoE" src="/images/chapter5/chapter5-fig-5-11-deepseek.png" />
   <p>DeepSeekMoE Structure</p>
</div>

- **Fine-grained expert segmentation**: Keep the total expert parameters constant. Then shrink the original "larger" FFN experts by a ratio. For example, each small expert holds 0.25× the standard FFN parameters. Split each original expert into several smaller experts and grow the total expert count. The model then expands $N$ experts into $mN$ small experts. Parameter density then shifts. It moves from "larger per expert" to "more but smaller experts." This shift gives experts a finer division of labor.

   - **Constant-compute activation strategy**: To keep $\frac{\text{activation computation}}{\text{activation parameters}}$ about constant, the model activates more `small experts` per forward pass. When each expert becomes smaller (fewer parameters), the router selects more experts to participate. For example, it expands the original Top-K activation to activate $mK$ small experts after segmentation. The model then keeps or improves representational capacity in parameter combinations and controls the per-forward-pass compute budget.
   
   - **Combination flexibility and exponential combination space growth**: After fine-graining, the number of selectable expert set combinations grows fast. It follows a factorial or combinatorial pattern. The router then has much more freedom and diversity. It can build `expert coalitions` for any input.
  
>For example, the original model has $N=16$ with Top-2 activation. The number of possible combinations is then $C_{16}^2=120$. If each original expert splits into 4 small experts, fine-graining gives 64 experts with 8 small experts activated: $C_{64}^8=4,426,165,368$ combinations. This count shows the massive expansion of the potential combination space.

- **Shared experts**: The model keeps several `shared experts` to capture common knowledge. This design reduces redundancy among routed experts and stabilizes training. The model keeps $K_s$ shared experts outside the routed experts as permanent receivers or compensation channels. This design works with fine-grained segmentation. Expert specialization then improves while coverage of common patterns stays.

<div align="center">
   <img width="1275" height="543" alt="Ablation" src="/images/chapter5/chapter5-att-d4f713ba-e9c5-4d57-95cd-82a914610828.png" />
   <p>Controlled experiment with equal total and active parameters</p>
</div>

In experiments that keep total parameters and activated parameters constant, splitting experts into smaller units does improve model performance. However, as experts become finer, the performance gains slowly drop. Engineering factors like communication overhead and routing stability then have a larger effect. The performance improvement is therefore not unbounded. The [paper](https://arxiv.org/pdf/2401.06066)'s ablation experiments also give an empirical finding. **Shared experts and activated specialized experts keep about a 1:3 ratio. At this ratio, benchmark task performance is best**.

In practice, you must trade off expert granularity, activation count, shared expert ratio, and communication and routing overhead. Find the best configuration for the current hardware and compute budget with ablation experiments.

- **Load balancing strategies**: Load imbalance can lead to routing collapse and computational bottlenecks. DeepSeekMoE adds auxiliary losses to reduce this risk. These losses evolved further in later DeepSeek-V3 versions.

   - Expert-level balance loss $L_{ExpBal}$: This loss minimizes the unevenness of token distribution across experts. Routing collapse risk then drops.
   - Device-level balance loss $L_{DevBal}$: Experts run across multiple devices (as in DeepSeek-V3). This loss keeps the computational load balanced across devices. Parallel computation efficiency then improves.

>In DeepSeek-V3, two steps reduce communication overhead. First, quantize the transmitted activations to FP8 format to reduce message bandwidth. Second, compress the gradients that correspond to the activations before they enter the MoE projections, which saves communication and memory. To protect training stability, the critical computation that "merges" the outputs of various experts still uses BF16 format. Precision then stays. **In short: use low precision for transmission (save bandwidth), and use medium precision for critical computation (keep stability).**

---

### 5.4.2 DeepSeek V4 Improvements

Training shallow MoE architectures is very unstable. DeepSeek V3, Mimo, and other open-source models then replace shallow layers with Dense FFN layers. This change gives stable input to the later learnable-routing MoE layers. Instead, [DeepSeek V4 directly introduces 3-layer Hash MoE (non-learnable routing) in shallow layers to replace the earlier Dense layers](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json). This change reduces the problem to some extent.

MoE training also suffers severe instability and recurrent loss spikes when the training data volume doubles. Simple `rollback mechanisms` no longer solve these problems. DeepSeek V4 introduced two methods:

- **Look-ahead routing**, which decouples the synchronized update process of the routing network and the backbone network. Its main ideas are:
    - Use **the previous step's** (that is, step $t - \Delta t$) routing parameters. **Pre-compute and cache the expert assignment results** for step $t$'s data.
    - Add an asynchronous automatic detection mechanism that triggers this look-ahead routing mode only when it detects loss spikes. The system rolls back and runs stably for a period, then switches back to the standard training flow.

*📖Tip: Look-ahead routing adds about 20% additional computational overhead. Pipelining with the computation process still removes the training instability from Loss Spikes without harm to final model performance.*

- **SwiGLU clamping**: During training, **the team found a useful constraint. Constraining the activation values of the SwiGLU activation function within a fixed range suppresses outlier generation**. Specifically, clamp the `SwiGLU linear component` to [-10, 10] and cap the `gating component` upper bound at 10.

>The DeepSeek team notes that techniques for MoE model training stability still lack a complete theoretical foundation. The team validated these methods only in practical application. The community can research these issues further.

## 5.5 MoE and Deep Learning

**Basic-level feature extraction and traditional specialization**

In deep learning, each layer of a neural network **extracts features layer by layer**. For example, convolutional neural networks start from low-level edge and texture information. They then build up to high-level object parts and abstract semantic features. Within one layer, different convolutional kernels **respond to the input in parallel**. Each kernel is sensitive to specific patterns. This behavior is **feature specialization**. This specialization is **implicit, fixed, and weakly parallel**. Weights and input data together set it.

**MoE's dynamic and sparse specialization**

Traditional convolutional kernels have fixed specialization. **Mixture of Experts** models add **conditional routing** (for example, **Top-k gating mechanisms**). They then activate only a **small number of expert modules** during forward computation. Each expert can focus on specific types of inputs or feature patterns. The model capacity then **grows sharply** while **FLOPs stay controllable**. MoE's specialization is **input-driven, dynamic, and sparse**. Traditional convolutional kernel specialization is operator-parallel and **fixed**.

**Engineering challenges**

Biological brains also show **localized or modular activation** during information processing. Visual, language, motor, and other brain regions "each do their own job." This behavior resembles MoE in two ways. Both show the value of **modularity and selective computation**.
*However, this is only a conceptual analogy. Engineering implementations and biological mechanisms do not match directly.*
In practical MoE systems, you must also consider **expert load balancing**, **router stability**, and **distributed communication overhead**. These are three real engineering challenges.

**Optimization approaches and methods for ultra-large-scale MoE**

On ultra-large-scale **MoE inference models**, researchers showed that efficient fine-tuning works with **LoRA + Reinforcement Learning**. LoRA adds low-rank adapters to the model's dense and expert layers, so fine-tuning updates only a small number of parameters. **RL** optimizes the model's behavioral policy.

**Introduce RL to large models during the fine-tuning stage**. Take `Kimi-K2` as an example (~`1.04T` total parameters, ~`32.6B` active parameters). **The research team combined hybrid parallelism with LoRA sharding.** This combination reached stable RL training. It reduced GPU cost to about 10% compared to full-parameter RL.

`Kimi-K2`'s comparative experiments show that `large base model + small-scale LoRA` RL clearly beats `small model full-parameter RL`. **The base model's `prior capability` limits the effectiveness of RL at this stage.** A strong base model can produce higher-quality training trajectories. RL's learning efficiency then improves. Ultra-large-scale `MoE` meets some special challenges, such as:

   - **Routing imbalance**: Some experts are over-invoked while others sit idle.
   - **Communication pressure**: Frequent data exchange between different GPUs and nodes.
   - **Complex parallel layout**: Combinations of tensor, pipeline, expert, and sequence parallelism are hard to optimize.
   - **Training-inference inconsistency**: This can cause a sudden imbalance in expert importance ratios.

To address these issues, the Kimi team proposed several engineering optimization methods:

1. **Hybrid parallel design**: Arrange different parallelization approaches to reduce communication overhead.
2. **Truncated importance sampling correction**: Prevent a few experts from becoming overloaded.
3. **Adaptive parallel scheduler**: Adjust tensor, pipeline, expert, and sequence parallelism strategies automatically from real-time metrics (GPU utilization, memory, step time).

> These conclusions come from Kimi-K2 and specific tasks, with dependencies on the engineering environment. In other models or tasks, the effects can differ. Reproduce them to make sure that they hold.

## 5.6 Summary

This section covered improvements to standard Attention, the core principles of MoE, and the mainstream routing mechanisms. It also analyzed the stability challenges in large-scale training. Combined with frontier LLM practice, we explored how architecture design improves MoE model training efficiency. The examples are DeepSeek V4's Hash MoE and look-ahead routing. The training strategy is SwiGLU clamping. MoE has since evolved further with Kimi K3 and Nemotron 3's LatentMoE.

## Reflection Questions

**Basic:**
1. What are the current standard Attention improvements and their principles?
2. What methods improve MoE load imbalance and training instability?
3. What are the differences between MoE and Dense models, and their applicable scenarios?

**Advanced:**
1. Router training usually faces non-differentiable optimization challenges and early instability. It is then prone to expert load imbalance. This imbalance affects training efficiency and stops each expert from forming stable, specialized functions. How do you stabilize router training so it separates each expert's "specialty" better? Is this a key research direction in the `MoE` architecture for model performance and resource utilization?

>Phase 1: Chaos Begins (Warm-up). Start training and let the router explore freely. Shared experts learn general knowledge, and specialized experts activate at random. **Goal: reduce early load imbalance and give every expert the chance to meet diverse inputs.**
>
>Phase 2: Career Planning. Pause LLM training with saved model state snapshots, or analyze expert activation patterns. Identify sensitive experts and label them or adjust the routing loss, so experts focus on specific input types. **Goal: help the router separate each expert's specialty quickly and stably, and form clear "expert-function" mappings.**
>
>Phase 3: Directed Deep Training. Shared experts keep learning general capabilities. Specialized experts activate and train only on key inputs. **Goal: keep general capability and let specialized experts reach deep specialization on specific tasks.**

## References
- [Trillion-Parameter MoE RL Tuning](https://macaron.im/mindlab/research/building-trillion-parameter-reasoning-rl-with-10-gpus)
- [DeepSeek-MoE](https://arxiv.org/pdf/2401.06066)
- [DeepSeek-V3](https://arxiv.org/pdf/2412.19437)
- [Kimi KDA Architecture](https://arxiv.org/pdf/2510.26692v2)
- [Nemotron 3 Super 120B A12B](https://arxiv.org/abs/2604.12374)
- [Kimi Linear 48B A3B](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/modeling_kimi.py)
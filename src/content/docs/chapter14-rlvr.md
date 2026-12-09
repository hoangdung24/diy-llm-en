---
title: "Chapter 14: RLVR and Verifiable Rewards"
description: "GRPO, rule-based verifiers, outcome and process rewards, and the R1 training recipe."
---

In previous courses, we discussed RLHF (Reinforcement Learning from Human Feedback). RLHF is key to making models follow instructions. But it faces large scalability problems. Human feedback is expensive, slow, and easy to "over-optimize" (Goodhart's Law).

In this chapter, we turn to the core technology behind reasoning models like **o1** and **DeepSeek R1**. That technology is **RLVR (Reinforcement Learning from Verifiable Rewards)**.

**Core objectives:**
1. **Algorithm evolution**: Understand the evolution from PPO to GRPO. Understand why GRPO is more suitable for reasoning training on large models.
2. **Engineering implementation**: Study the code of PPO and GRPO. Learn Advantage calculation and Loss design.
3. **Frontier cases**: Take apart the training pipelines of DeepSeek R1, Kimi k1.5, and Qwen 3. Learn the key roles of "cold-start data," "Chain of Thought (CoT)," and "length control."

### Abbreviation Quick Reference

| Abbreviation | Full name | Chinese name | What it means / does |
|--------------|-----------|--------------|----------------------|
| **RL** | Reinforcement Learning | 强化学习 | Optimizes a policy from reward signals. The model slowly learns behaviors that give higher returns. |
| **RLHF** | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 | Trains a reward model from human preference data. Then RL fine-tunes the LLM toward outputs that better match human values and expectations. |
| **RLVR** | Reinforcement Learning from Verifiable Rewards | 基于可验证奖励的强化学习 | Uses automatically verifiable signals as rewards, such as mathematical correctness or code execution results. This avoids human labeling and scales well to reasoning tasks. |
| **LLM** | Large Language Model | 大语言模型 | A model trained on large-scale text to understand and generate natural language. It is the main training subject in this chapter. |
| **LM** | Language Model | 语言模型 | Models the next token from context and generates a sequence. The Policy LM in this chapter is the policy being optimized. |
| **CoT** | Chain of Thought | 思维链 | Explicit intermediate reasoning steps that a model generates. These steps often improve performance on difficult math, coding, and logic tasks. |
| **SFT** | Supervised Fine-Tuning | 监督微调 | Supervised training on examples with target answers or demonstrations. It is commonly used as a cold-start stage before RL. |
| **DPO** | Direct Preference Optimization | 直接偏好优化 | An alignment method that optimizes a policy directly from preference data. It needs no explicit reward model and no online RL loop. |
| **RM** | Reward Model | 奖励模型 | Scores model outputs against task objectives or human preferences. It provides the reward signal for policy optimization. |
| **VM** | Value Model | 价值模型 | Estimates the future return from a state. PPO uses it to compute the advantage function. |
| **PPO** | Proximal Policy Optimization | 近端策略优化 | Limits policy updates by clipping the probability ratio. It balances training stability and sample efficiency. It is one of the most common algorithms in RLHF. |
| **TRPO** | Trust Region Policy Optimization | 信任域策略优化 | Constrains the KL divergence of a policy update. Each step stays inside a trust region. It is the more expensive predecessor of PPO. |
| **GRPO** | Group Relative Policy Optimization | 组相对策略优化 | A DeepSeek-proposed PPO variant. It removes the separate value network and normalizes rewards within a group. This cuts memory use and speeds up large-model training. |
| **GAE** | Generalized Advantage Estimation | 广义优势估计 | Estimates the advantage function from multi-step temporal-difference errors. It balances bias and variance to reduce policy-gradient variance. |
| **TD** | Temporal Difference | 时序差分 | Updates a value estimate from an immediate reward and the estimated value of the next state. It is a foundation of GAE and value-function methods. |
| **KL** | Kullback–Leibler Divergence | KL 散度 / 相对熵 | Measures the difference between probability distributions. PPO and RLHF use it to keep the policy close to a reference model. |
| **MSE** | Mean Squared Error | 均方误差 | A squared-error loss. This chapter uses it to train the value model. |
| **PRM** | Process Reward Model | 过程奖励模型 | Scores intermediate reasoning steps instead of only the final answer. It gives finer-grained process supervision. |
| **MCTS** | Monte Carlo Tree Search | 蒙特卡洛树搜索 | Searches a solution space through repeated simulation and expansion of candidate paths. Researchers explore it to improve test-time reasoning. |
| **RFT** | Reinforcement Fine-Tuning | 强化微调 | Fine-tunes a model with task rewards. In this chapter it usually means the basic method that rewards only final-answer correctness. |
| **PS** | Process Supervision | 过程监督 | Provides supervision for the reasoning process or intermediate steps, instead of only the final answer. |
| **OS** | Online Sampling | 在线采样 | Samples and updates training data during optimization. GRPO+OS denotes the standard online-sampling arrangement in this chapter. |
| **RMSD** | Root Mean Square Deviation | 均方根偏差 | Measures the difference between predicted and reference protein structures. It shows a verifiable objective in AlphaFold-like tasks. |
| **TTS** | Test-Time Scaling | 测试时扩展 | Increases or adjusts the inference-time compute budget. One example is the number of thinking tokens. |
| **GSM8K** | Grade School Math 8K | 小学数学应用题数据集 | A dataset of roughly 8.5K grade-school word problems. It is widely used to evaluate mathematical reasoning. |
| **MATH** | MATH benchmark | 数学推理基准 | A benchmark that spans competition-style mathematics and multiple difficulty levels. It tests advanced mathematical reasoning. |
| **AIME** | American Invitational Mathematics Examination | 美国数学邀请赛 | A challenging mathematics competition benchmark. It is often used to measure reasoning-model math ability. |
| **GPQA** | Graduate-Level Google-Proof Q&A | 研究生水平问答基准 | A domain-expert question-answering benchmark. It is designed to require deep reasoning rather than simple retrieval. |

## 14.1 Why Do We Need RLVR?

In fields like AlphaGo or AlphaFold, reinforcement learning has achieved great success. These systems have **perfect simulators** and **explicit reward functions**, such as win/loss or protein folding energy levels.

In language models, we can look for similar domains. In these domains, **answers are objective and verifiable**, for example math problems or code generation. There we can use large-scale computing resources instead of expensive human annotation. Then the model can evolve through reinforcement learning. This is the core vision of RLVR.

### 14.1.1 The Predicament of RLHF

Traditional RLHF relies on humans who make pairwise preference judgments on model outputs, for example "A is better than B". But this approach has three fundamental problems:

- High reward noise: Human judgments are subjective and inconsistent. Surface rhetoric easily misleads them.
- Difficult to scale: High-quality preference data annotation costs are extremely high. This cannot support trillion-token-level training.
- Over-optimization: The model learns to "please" the reward model. It generates outputs that seem reasonable but are hollow, verbose, or even hallucinatory.

> RLHF optimizes a proxy objective (human preferences), not the true objective (task correctness).

### 14.1.2 Lessons from Success Stories

Look at successful RL cases like AlphaGo and AlphaFold. Their common point is this: **the reward function is explicit, verifiable, and automatically computable.** For example:
- Go: Whether the game is ultimately won (0/1).
- Protein folding: The RMSD (Root Mean Square Deviation) distance between the predicted protein structure and the true structure.

In such tasks, the RL algorithm can optimize the **true objective** directly, without human intermediation. This inspires us: **Can RL enter the "verifiable tasks" of language models?**

### 14.1.3 The Positioning of RLVR

RLVR focuses on a special class of tasks: **outputs that programs can score automatically.** Typical scenarios include:
- **Mathematical reasoning**: Whether the answer matches the standard solution (e.g., GSM8K, MATH).
- **Code generation**: Whether the generated program passes all test cases.
- **Formal proofs**: Whether the proof steps are logically self-consistent.

In these scenarios, the reward function $R(z)$ can be defined as:

$$
R(z) = 
\begin{cases}
1 & \text{if } z \text{ is correct} \\
0 & \text{otherwise}
\end{cases}
$$

Or it can use more refined **process rewards**, such as a score per reasoning step. This reward has a **high signal-to-noise ratio and scales well**. It is exactly the stage for RL to shine.

> ✅ **The essence of RLVR**: In narrow-domain tasks where "right and wrong can be automatically determined," human preferences are bypassed. Formal verification mechanisms provide the RL reward signal directly. This achieves more reliable, scalable, and verifiable agent training.

Below is a simple comparison of RLHF and RLVR:

| Dimension | RLHF | RLVR |
|------|------|------|
| Reward source | Human preferences (e.g., ranking) | Automatic verification (e.g., tests, proofs, rules) |
| Task domain | General, open-domain (e.g., chat) | Narrow, structured (e.g., programming, math) |
| Reward quality | Subjective, noisy, expensive | Objective, precise, scalable |
| Alignment goal | "Makes people feel good" | "Correct in the formal sense" |

## 14.2 Algorithm Evolution: From PPO to GRPO

To understand the GRPO algorithm behind current reasoning models like DeepSeek-R1, we must first review its predecessor PPO. We must also understand why the field abandoned it.

### 14.2.1 PPO

#### Development Trajectory of Policy Optimization Methods in RL

The path goes from the original Policy Gradient to the more stable TRPO. It then goes to the more practical PPO (Proximal Policy Optimization).

In reinforcement learning, we have a **policy** $\pi_\theta(a|s)$. The parameters $\theta$ control how the agent chooses action $a$ given state $s$.  
The goal is to **maximize the expected return**:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right]
$$

Where $\tau = (s_1, a_1, s_2, a_2, ..., s_T)$ is a trajectory, and $R(\tau)$ is the total reward.

We must compute $\nabla_\theta J(\theta)$ to update $\theta$ through gradient ascent.

🔹 Attempt 1: Policy Gradient

With the **likelihood ratio trick**, we can derive:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \nabla_\theta \log \pi_\theta(\tau) \right]
$$

And $\pi_\theta(\tau) = p(s_1) \prod_{t=1}^T \pi_\theta(a_t|s_t) p(s_{t+1}|s_t, a_t)$, so $\nabla_\theta \log \pi_\theta(\tau) = \sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t|s_t)$

Thus we get the **REINFORCE** algorithm (the most basic policy gradient):

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \left( \sum_{t=1}^T R_t \right) \sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \right]
$$

Where $R_t = \sum_{k=t}^T \gamma^{k-t} r_k$ is the discounted return from time $t$.

What problems does policy gradient have:
- **High variance**: The total reward $R(\tau)$ of the entire trajectory is the "signal" for each action. But many actions are unrelated to the final result.
- **Unstable updates**: One update can be too large. That leads to policy collapse ("catastrophic collapse").

> ✅ So policy gradient is **theoretically correct, but practically difficult to use**.

🔹 Attempt 2: TRPO (Trust Region Policy Optimization)

Core idea: Do not use raw gradient updates directly. Instead, **allow the policy to change only a little each time**. Make sure that the new policy $\pi_{\theta_{\text{new}}}$ and the old policy $\pi_{\theta_{\text{old}}}$ are close enough.

Specific approach: Solve a **constrained optimization problem**:

$$
\max_\theta \quad \mathbb{E}_{s,a \sim \pi_{\theta_{\text{old}}}} \left[ \frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} A^{\pi_{\text{old}}}(s,a) \right] \\
\text{subject to} \quad \mathbb{E}_s \left[ D_{\text{KL}} \left( \pi_{\theta_{\text{old}}}(\cdot|s) \,\|\, \pi_\theta(\cdot|s) \right) \right] \leq \delta
$$

- This objective **approximately** improves the policy (using importance sampling and the advantage function $A$).
- The constraint limits KL divergence to no more than a small constant $\delta$.

TRPO features:
- ✅ Stable, with a theoretical guarantee of monotonic improvement.
- ❌ Extremely complex implementation: It requires conjugate gradient or second-order optimization. It is difficult to scale to large models, for example an LLM.

> So TRPO is the "ideal but cumbersome" method.

🔹 Attempt 3: PPO (Proximal Policy Optimization)

Motivation: Can we **use a simple method to approximate TRPO's "small-step update" idea** and avoid complex constrained optimization?

PPO's core innovation: **Clipped Probability Ratio**

Define the **probability ratio** (likelihood ratio):

$$
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}
$$

In TRPO, we want $r_t(\theta) \approx 1$ (that is, new and old policies output similar probabilities).

PPO's idea: **If $r_t(\theta)$ is too large or too small, "clip" it away**!

Thus the **clipped surrogate objective** is proposed:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) A_t, \ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \cdot A_t \right) \right]
$$

Intuitive explanation:
- If $A_t > 0$ (this action is good):
  - We want to increase $\pi_\theta(a_t|s_t)$, that is, make $r_t > 1$.
  - But if $r_t > 1+\epsilon$, the update is too large: clip it, and take only $1+\epsilon$.
- If $A_t < 0$ (this action is bad):
  - We want to decrease $\pi_\theta(a_t|s_t)$, that is, make $r_t < 1$.
  - But if $r_t < 1-\epsilon$, the penalty is too harsh: clip it to $1-\epsilon$.

> 🎯 In this way, PPO **automatically limits the step size of policy updates** without explicit KL constraints!

🔁 Summary of the Three

| Method | Core Idea | Whether to Constrain Update Step | Implementation Difficulty | Suitable for LLM? |
|------|--------|------------------|--------|-------------|
| **Policy Gradient** | Direct gradient ascent | ❌ No | Simple | ❌ (high variance) |
| **TRPO** | Constrain updates with KL divergence | ✅ Yes (hard constraint) | Extremely difficult | ❌ (high memory/computation) |
| **PPO** | Approximate small-step updates with clipping | ✅ Yes (soft constraint) | Moderate | ✅ (mainstream choice) |

#### PPO's Pain Points

The figure below shows the overall PPO training process for a language model in RLHF. RLHF means Reinforcement Learning from Human Feedback.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-0-ppo-flowchart.png"  alt="PPO algorithm flow chart" />
   <p>Figure 14.0 PPO algorithm flow chart</p>
</div>

The process starts with a user query $x$. The old policy model (**Policy LM**) generates a response sequence $y_1, y_2, ..., y_{t-1}$ based on the input $x$. Then $(x, y)$ is decomposed into **state-action pairs $(s_t, a_t)$**. In the language model:
- State $s_t$ = current context (for example, the partial tokens already generated)
- Action $a_t$ = the next token to generate

The `user question + model generated answer (x, y)` goes into the **Reward Model**, which outputs a scalar reward value $r(x, y)$. This value represents the quality of the answer (higher is better).

The **Value Model** takes the current state $s_t$ as input. It outputs $V(s_t)$, the estimate of the total return (Return) from that state.

The **Generalized Advantage Estimation (GAE)** module computes the advantage $A(s_t, a_t)$ and the estimated return $R̂_t$.

**Return**: $R̂_t = Â(s_t, a_t) + V(s_t)$

**Advantage Function**: $Â(s_t, a_t) = \sum (\gamma \lambda)^{l} \delta_{t+l}$, which is a weighted sum of TD errors over future time steps. Here $\lambda$ is a GAE parameter that controls the bias-variance trade-off.

**Temporal Difference Error (TD Error)**: $\delta_t = r(s_t, a_t) + \gamma V(s_{t+1}) - V(s_t)$, which measures the gap between the "actual return" and the "current value estimate".

- $r_t$: the **immediate reward** after the agent executes action $a_t$ in state $s_t$
- $\gamma \in [0,1]$: discount factor, usually taken as 0.95~1.0
- $V(s_t)$: the value network's estimate of state $s_t$

The **Experience Replay Buffer** stores data from each rollout. The data includes state-action pairs $(s_t, a_t)$, advantage function estimates $Â(s_t, a_t)$, and estimated returns $R̂_t$. It also includes the action probability under the old policy $\pi_\theta^{old}(a_t|s_t)$.

The **Policy Update Module** Policy LM $\pi_\theta^{RL}(a_t|s_t)$ is the policy model currently under optimization. It takes state $s_t$ as input and outputs the probability distribution of action $a_t$.

**PPO-clip Loss** is the core loss function of PPO. Its goal is to maximize the expected return, that is, the score from the Reward Model. At the same time it keeps policy updates stable.

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left( 
r_t(\theta) \cdot \hat{A}_t,\ 
\text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big) \cdot \hat{A}_t 
\right) \right]
$$

Where:
- $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$: **new-old policy probability ratio**
- $\hat{A}_t$: **advantage function** computed by GAE (from TD Error)
- $\epsilon$: hyperparameter (usually 0.1~0.2) that controls the update step size
- `clip`: clips the ratio to the interval $[1-\epsilon, 1+\epsilon]$

**LM Loss** is the standard autoregressive language modeling cross-entropy loss. It prevents the policy from "forgetting" how to speak human language (catastrophic forgetting) while the policy optimizes rewards.

**MSE Loss** is the learning objective of the value function. It lets the value network $V_\phi(s_t)$ **predict accurately** the **expected total return** starting from state $s_t$.

> PPO-clip Loss decides "where to go" (preference direction). LM Loss makes sure the model does not "go off track" (linguistic reasonableness). MSE Loss provides the "map" (value estimate). The three work together to let the LLM navigate steadily in the human preference space.

A complete training process has these phases:
- **Sampling phase**: Use $\pi_\theta^{old}$ to generate answer $y$ based on user input $x$. Then use the Reward Model to score $(x,y)$ as $r(x,y)$. Then use the Value Model and GAE to compute each token's advantage function $Â(s_t, a_t)$ and return $R̂_t$. Then store the data in the Experience Buffer.
- **Update phase**: Sample mini-batch data from the Buffer. Compute PPO-clip Loss, LM Loss, and MSE Loss. Backpropagate to update the Policy LM and the Value Model. The updated new policy becomes the next round's $\pi_\theta^{old}$.
- **Iteration loop**: Repeat sampling, compute reward and advantage, update strategy, then sample with the new strategy.

When we look at OpenAI's [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) algorithm documentation, it seems very simple:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-1-ppo-0c0063.png"  alt="PPO algorithm pseudocode" />
   <p>Figure 14.1 PPO algorithm pseudocode</p>
</div>

But in practice, the theory and the implementation of PPO are two completely different things. PPO theory is concise, but the actual tuning and implementation pitfalls are numerous. Examples include value function training, advantage estimation, KL control, and reward normalization. One blog even lists [37 PPO implementation details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/). It finds that different PPO variants show different scores in RL benchmarks.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-2-ppo-a10905.webp"  alt="Effect of PPO implementation details on performance" />
   <p>Figure 14.2 Effect of PPO implementation details on performance</p>
</div>

And one paper explores why details are so important for PPO. See [Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO](https://arxiv.org/abs/2005.12729). And if you mess them up, the effect is better even when you do not compute the policy gradient correctly. If you look at PPO's implementation details, you will find the situation is very complex. So we really do need to look at the specific implementation of PPO through code:

Refer to [the PPO implementation in alpaca_farm](https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py). It follows a typical on-policy RL loop. It implements the complete training loop of the PPO algorithm on language models (LLMs). The loop includes:
- Rollout (sampling): Use the current policy to generate responses
- Reward calculation and shaping (Reward Shaping): Combine task reward and KL penalty
- Advantage estimation (GAE)
- Loss calculation (Policy + Value Loss with Clipping): Use the PPO loss function. It optimizes the policy (Actor) and the value network (Critic)
- Logging and model saving

**Reward Shaping:** Combine the sparse task reward with the dense KL penalty. The task reward is only at the end of the sequence. The KL penalty is at every token.

```python
def _shape_reward(self, rewards, responses, logprobs, ref_logprobs):
    # Compute KL divergence: use only the positive part of (logp - ref_logp) (i.e., penalize only when the new policy is more "confident" than the reference policy)
    kl = torch.clamp(logprobs - ref_logprobs, min=0.0)

    # Non-task reward = -β * KL (β is controlled by self.kl_ctl, can be dynamically adjusted)
    non_score_rewards = -self.kl_ctl.value * kl

    # Initialize shaped rewards: first fill in KL penalty (every token has it)
    shaped_rewards = non_score_rewards.clone()

    # Find the position of the last non-padding token for each sequence (i.e., EOS or actual end)
    terminal_positions = (responses != self.tokenizer.pad_token_id).sum(dim=1) - 1

    # Add the task reward (e.g., whether the math problem is answered correctly) at the last token
    shaped_rewards[list(range(rewards.size(0))), terminal_positions] += rewards

    return dict(shaped_rewards=shaped_rewards, non_score_rewards=non_score_rewards, kl=kl)
```

**Generalized Advantage Estimation (GAE):** Use GAE to estimate each token's advantage function, which replaces the raw reward. This clearly reduces policy gradient variance.

```python
def _estimate_advantage(self, rewards, values):
    if self.args.whiten_rewards:
        rewards = torch_ops.whiten(rewards, shift_mean=False)  # Reward normalization (optional)

    lastgaelam = 0
    advantages_reversed = []
    gen_length = self.args.response_len  # Generation length (e.g., 128)

    # Compute GAE backward (reverse iteration through tokens)
    for t in reversed(range(gen_length)):
        nextvalues = values[:, t + 1] if t < gen_length - 1 else 0.0
        # TD error: δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
        delta = rewards[:, t] + self.args.gamma * nextvalues - values[:, t]
        # GAE: A_t = δ_t + γλ A_{t+1}
        lastgaelam = delta + self.args.gamma * self.args.lam * lastgaelam
        advantages_reversed.append(lastgaelam)

    advantages = torch.stack(advantages_reversed[::-1], dim=1)  # Reverse back to normal order
    returns = advantages + values  # Q(s,a) ≈ A(s,a) + V(s)

    # Advantage function normalization (subtract mean, divide by standard deviation) → reduce variance
    advantages = torch_ops.whiten(advantages, shift_mean=True)

    return dict(returns=returns, advantages=advantages)
```

**rollout (sampling trajectories):** Complete a full sampling, evaluation, reward calculation, and advantage estimation process. This prepares data for later PPO updates.

```python
@torch.inference_mode()
def rollout(self, queries_data):
    self.policy.eval()
    unwrapped_policy = self.accelerator.unwrap_model(self.policy, keep_fp32_wrapper=True)
    self.ref_policy.eval()
    self.reward_model.eval()

    rollouts = []
    for batch in tqdm.tqdm(queries_data, desc="rollout"):
        # 1. Generate responses from current policy
        queries, masks = batch['queries'], batch['query_attn_masks']
        responses = unwrapped_policy.respond(queries, masks, temperature=...)  # Generate

        # 2. Use current policy to compute logprobs and values (critic output)
        policy_outputs = self.policy(queries, masks, responses, ...)  # forward

        # 3. Use reference policy (SFT model) to compute ref_logprobs (for KL)
        ref_outputs = self.ref_policy(queries, masks, responses, ...)

        # 4. Convert response to text, then retokenize with reward tokenizer
        #    (because policy and reward model may have different tokenizers)
        text_queries = decode(queries); text_responses = decode(responses)
        text_sequences = [q + r for q, r in zip(text_queries, text_responses)]
        sequences = reward_tokenizer(text_sequences, ...)  # Retokenize

        # 5. Use reward model to compute task reward
        reward_outputs = self.reward_model(**sequences)
        reward_outputs = self.post_reward(reward_outputs, responses)  # Process abnormally ended sequences

        # 6. Reward shaping: add KL penalty
        shaped = self._shape_reward(rewards=reward_outputs['rewards'], ...)

        # 7. Save all data to rollouts
        rollouts_batch.update(policy_outputs, ref_outputs, reward_outputs, shaped)
        rollouts.append(rollouts_batch.cpu())

    # Merge all batches
    rollouts = common.merge_dict(rollouts, merge_fn=torch.cat)

    # 8. Unify GAE calculation (use entire rollout dataset, more stable)
    advantages = self._estimate_advantage(
        rewards=rollouts["shaped_rewards"].to(device),
        values=rollouts["values"].to(device),
    )

    return {**rollouts, **advantages}
```

**PPO loss calculation:** Use clipping mechanism to prevent policy updates that are too large

```python
def compute_loss(self, rollouts):
    # Extract old policy data (from rollout)
    values, old_logprob, returns, advantages, ... = rollouts

    # Recompute logprobs and values with current policy
    outputs = self.policy(queries, masks, responses, ...)
    vpred = outputs["values"]      # New value prediction
    logprob = outputs["logprobs"]  # New log prob

    # --- Value Loss (Critic) ---
    # Clip value predictions (similar to PPO clipping)
    vpredclipped = torch.clamp(vpred, values ± cliprange_value)
    vf_losses1 = (vpred - returns) ** 2
    vf_losses2 = (vpredclipped - returns) ** 2
    vf_loss = 0.5 * max(vf_losses1, vf_losses2).mean()  # PPO-style value loss

    # --- Policy Loss (Actor) ---
    ratio = exp(logprob - old_logprob)  # New-old policy probability ratio
    pg_losses = -advantages * ratio
    pg_losses2 = -advantages * clip(ratio, 1-ε, 1+ε)
    pg_loss = max(pg_losses, pg_losses2).mean()  # PPO clipped objective

    # Total loss = policy loss + vf_coef * value loss
    loss = pg_loss + self.args.vf_coef * vf_loss

    # Record statistics
    approxkl = 0.5 * ((logprob - old_logprob) ** 2).mean()
    entropy = outputs["entropies"].mean()

    return loss, stats
```

In the PPO training process of language models, what does a healthy, reasonable training curve look like?

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-3-ppo-601b12.webp"  alt="PPO training process curve" />
   <p>Figure 14.3 PPO training process curve</p>
 </div>

- Increasing overall rewards: Total reward rises. The name `kl_sum_seq` is somewhat misleading. It represents the sum of shaped rewards for each sequence. This "shaped reward" = task reward + KL penalty term (negative). The task reward is a high score for a correct math answer. It measures whether the model's overall performance is improving.
- Incl. reward model: Task reward rises. This metric measures the task reward the model gets directly from the reward model, without the KL penalty. It reflects the model's performance on core tasks, such as the accuracy of answers and the ability to follow instructions.
- Negative KL rewards: Negative KL reward. This metric is the KL penalty term, that is, the $-β * KL$ mentioned earlier. It shows that the model explores and improves, but not out of control. This embodies the "proximal" idea of the PPO algorithm: allow a certain degree of deviation, but limit its magnitude.

These three curves together depict a healthy PPO training process. Under the guidance of the reward model, the model slowly learns to generate better responses. The KL penalty keeps a certain stability and avoids excessive deviation from the initial good behavior.

### 14.2.2 Why Do We Need Another RL Algorithm?

**1. Why not directly use PPO?**

PPO is one of the most successful online RL algorithms today. It is widely used, especially in LLM alignment. But it has two main drawbacks:

- **Complicated implementation**: PPO is not a simple "out-of-the-box" algorithm. It includes multiple complex components, such as **Rollout sampling**, **reward shaping**, **advantage estimation**, and **loss calculation**. These steps need careful design and debugging. The threshold is high for novices or for researchers who want rapid iteration.

- **The burden of the Value Model**: PPO needs an additional **Value Model**. It estimates the value of states (`V(s)`). Then PPO computes the advantage function (`A = Q - V`).    - **Memory hungry**: The value network shares the backbone structure with the policy network. But it needs additional parameters and computational resources.
    - **Additional tuning**: The value network itself also needs training and optimization. This adds to the complexity of the whole system and the hyperparameter search space. You must tune the policy network and the value network at the same time, and keep them working together.

> ✅ **Summary**: PPO is powerful and effective. But its **engineering complexity is high, resource consumption is large, and tuning is difficult**. It appears cumbersome in low-resource or efficiency-focused development scenarios.

**2. Why not directly use DPO?**

DPO (Direct Preference Optimization) is a recent alternative. It bypasses the traditional RL framework and optimizes directly from human preference data. But it also has the following limits:

- **Data not inherently pairwise**: DPO's core idea is based on **pairwise comparison** data. Given a prompt, there are two different responses (response A and response B), with an annotation of which is better. But in many practical application scenarios, the data we have is not naturally pairwise. For example, in the field of "verifiable rewards," the data is usually a single sequence plus an objective score. A correct math answer gives 1, and a wrong one gives 0. This **scalar reward signal** cannot go directly into DPO.

- **Offline algorithm**: DPO is an **offline algorithm**. It performs one-time training on a fixed, pre-collected preference dataset. This is different from PPO's **online learning** nature. PPO can continuously generate new samples during training, get new feedback, and update the strategy in iterations. DPO "can theoretically be made online through iteration," but this adds complexity. It then loses its advantage as a simple offline method.

> ✅ **Summary**: DPO is very elegant and efficient for **human preference data**. But it **is not suitable for non-pairwise, verifiable scalar reward scenarios**. Its offline nature limits its use in tasks that need continuous exploration and online learning.

### 14.2.3 GRPO: PPO with the Value Function Removed

**GRPO (Group Relative Policy Optimization)** is an algorithm from the [DeepSeekMath](https://arxiv.org/pdf/2402.03300) paper. It came to prominence in [Deepseek-R1](https://arxiv.org/abs/2501.12948). GRPO removes the value function and advantage computation on top of PPO. This is the biggest change to PPO and the fundamental reason for its lightweight nature. GRPO also uses a completely new way to estimate "advantage," namely the "z-score within group."

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-4-ppogrpo-2e35f1.png"  alt="Comparison of PPO and GRPO" />
   <p>Figure 14.4 Comparison of PPO and GRPO</p>
 </div>

> ✅ In short, GRPO = PPO - Value Model + Group Z-Score Advantage.

#### GRPO's Objective Function

$$
\mathcal{J}_{GRPO}(\theta) = \mathbb{E} \left[ q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}(O|q) \right] \frac{1}{G} \sum_{i=1}^{G} \left( \min\left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)} A_i, \text{clip}\left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}, 1-\epsilon, 1+\epsilon \right) A_i \right) - \beta \mathbb{D}_{KL} \left( \pi_\theta || \pi_{ref} \right) \right)
$$

- The `min(...)` part: This is PPO's classic clipped objective function. It updates the policy $\pi_\theta$.
    - $\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}$ is the new-old policy probability ratio.
    - $A_i$ is the "advantage" of the $i$-th output $o_i$. This is GRPO's biggest innovation.
    - `clip(...)` is PPO's clipping mechanism. It prevents policy updates from being too large.
- The $-\beta D_{KL}(...)$ part: This is the KL divergence penalty term. It prevents the new policy $\pi_\theta$ from deviating too far from the reference policy $\pi_{ref}$, which keeps the generated results stable.
    - $\beta$ is the hyperparameter that controls the strength of the KL penalty.

PPO's objective function:

$$
\min \left( \frac{\pi_\theta(a|s)}{\pi_{\theta_k}(a|s)} A^{\pi_{\theta_k}}(s,a), \text{ clip} \left( \frac{\pi_\theta(a|s)}{\pi_{\theta_k}(a|s)}, 1-\epsilon, 1+\epsilon \right) A^{\pi_{\theta_k}}(s,a) \right)
$$

The structure of the GRPO and PPO objective functions is very similar. Both contain probability ratios and clipping. The core difference is the source of `A`:
- **PPO**: `A` is computed through the value network `V(s)` and GAE. This process is complex and resource-intensive.
- **GRPO**: `A` is computed through the within-group z-score. This process is simple and fast, and it needs no additional models.

#### KL Divergence Calculation

$$
\mathbb{D}_{KL} \left( \pi_\theta || \pi_{ref} \right) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1
$$

This is an approximate KL divergence formula. It is not in the standard integral form. Instead, it is approximated at each sampling point $o_i$. Its role is to measure the probability difference between the current policy and the reference policy. Here the output is a specific output $o_i$.

#### Within-Group z-score Advantage

$$
A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \cdots, r_G\})}{\text{std}(\{r_1, r_2, \cdots, r_G\})}
$$

This is the soul of GRPO. It completely abandons the complex GAE calculation in PPO.

**How to compute?**
- For each question $q$, **sample a group (G) of different responses** $\{o_1, o_2, ..., o_G\}$ from the old policy $\pi_{old}$.
- Use the reward model or verifiable rules to **score each response separately**. This gives a group of rewards $\{r_1, r_2, ..., r_G\}$.
- Calculate the **mean and standard deviation** of this group of rewards.
- Subtract the mean from the reward $r_i$ of each response $o_i$, and divide by the standard deviation, to get its $A_i$.

**Why is it called "z-score"?**

In statistics, a z-score represents how many standard deviations a data point is from the mean. Here, $A_i$ represents the "relative quality" of the reward for response $o_i$ within the group. If $A_i > 0$, the response is better than the group average. If $A_i < 0$, it is worse than average.

**Why is it effective?**

- **Simple and efficient**: It needs no additional value network and no complex GAE calculations.
- **Self-normalizing**: Through within-group comparison, the problem of inconsistent reward scales between different questions disappears automatically. For example, one math problem can have a maximum of 10 points, while another has a maximum of 5 points. Even so, the z-score can fairly reflect relative quality within the same group.
- **Suitable for verifiable rewards**: For a math problem, you can have the model generate multiple answers. Then a program can determine automatically whether each answer is correct (score 1 or 0). The z-score then distinguishes which answer is "better."

> In an online learning (sampling while updating) scenario, GRPO is essentially a policy gradient method that uses within-group normalized rewards.

#### 💻 Code Interpretation: A Minimalist GRPO Implementation

The implementation of GRPO is very simple, without complex GAE calculations. Below we analyze the key code from the GRPO implementation in the [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment/blob/main/nano_r1_script.py) project. The following compute_pg_loss is a typical GRPO loss calculation function:

```python
def compute_pg_loss(
    policy_model: Union[DeepSpeedEngine, PreTrainedModel], # Current language model to train
    batch: Dict[str, torch.Tensor], # A dictionary containing training data
    total_response_len: torch.Tensor, # Total number of valid tokens in the batch
    TEMPERATURE: float, # Temperature parameter during generation (affects log-prob calculation)
    KL_COEFFICIENT: float, # Hyperparameter controlling KL penalty strength
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute the policy gradient loss with KL penalty between policy and reference models.
    ...
    """
    # 1. Extract key tensors from batch
    input_ids = batch["input_ids"]  # [batch_size, seq_len], complete sequence (prompt + response)
    attention_mask = batch["attention_mask"]  # [batch_size, seq_len], indicates valid tokens
    labels = batch["labels"]  # [batch_size, seq_len], usually same as input_ids or shifted right by one
    labels_mask = batch["labels_mask"]  # [batch_size, seq_len], 1 indicates response token, 0 indicates prompt or padding
    advantages = batch["advantages"]  # [batch_size, seq_len], "advantage" value for each token (from within-group normalization)
    ref_logps = batch["ref_log_probs"]  # [batch_size, seq_len-1], log-prob of reference model on response tokens (length is one less than input_ids)

    # 2. Build model inputs
    model_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "labels_mask": labels_mask,
    }

    # 3. Calculate token log-probabilities of current policy
    logps = compute_token_log_probs(policy_model, model_inputs, TEMPERATURE)  # Forward pass policy_model on input_ids, get log-probability of each token, output shape [batch_size, seq_len-1] because the model predicts input_ids[1:]

    # 4. Align mask and compute KL penalty term
    labels_mask = labels_mask[..., 1:].to(logps.dtype)  # Also right-shift labels_mask by one, align with logps, only keep response token mask, output shape [batch_size, seq_len-1]
    
    # Direct KL calculation requires summing over the entire vocabulary (sum(p * log(p/q))), which is computationally expensive. We use an approximation of Bregman divergence, and this approximation only depends on logps and ref_logps (i.e., token-level log-prob), which is very efficient.
    ref_logratio = ref_logps - logps
    kl_penalty = torch.exp(ref_logratio) - 1 - ref_logratio  # [batch_size, seq_len-1]
    kl_penalty = kl_penalty * labels_mask  # [batch_size, seq_len-1], only compute KL penalty for response tokens, ignore prompts

    # 5. Calculate auxiliary statistics (not involved in gradient)
    with torch.no_grad():
        entropy = -logps.sum() / labels_mask.sum()  # scalar
        zero_advantages = close_to_zero(advantages[..., 1:], labels_mask)  # scalar

    # 6. Calculate policy gradient loss
    policy_loss = -logps * advantages[..., 1:]  # [batch_size, seq_len-1], advantages[..., 1:] takes advantage from the 2nd token, aligned with logps
    policy_loss = policy_loss * labels_mask  # [batch_size, seq_len-1]

    # 7. Combine total loss and normalize
    loss = (policy_loss + KL_COEFFICIENT * kl_penalty).sum() / total_response_len  # Weighted sum of policy loss and KL penalty, divide by total_response_len, normalize total loss to average loss per valid token, making loss values comparable across different batch sizes.

    # 8. Build returned metrics dictionary
    metrics = {
        "policy_loss": policy_loss.sum().item() / total_response_len.item(),
        "kl_penalty": kl_penalty.sum().item() / total_response_len.item(),
        "entropy": entropy.item() / total_response_len.item(),
        "zero_advantages_ratio": zero_advantages.item() / total_response_len.item(),
    }

    return loss, metrics
```

In GRPO, the advantage computation is extremely simple. Its core is "within-group z-score normalization." For numerical stability, the code adds a small constant of 1e-4. Below is its implementation code:

```python
# 1. Data validation and grouping

assert len(all_generations) == len(all_finish_reasons) # all_generations is all model-generated responses, all_finish_reasons is the end reason for each response (e.g., "stop" or "length"), samples is the original input samples
assert len(all_generations) == len(samples) * GENERATIONS_PER_SAMPLE # GENERATIONS_PER_SAMPLE is a hyperparameter indicating how many different responses to generate for each input sample (e.g., 3). So total responses = number of samples × number of generations per sample.

# Group all generated responses by sample. For example, if GENERATIONS_PER_SAMPLE=3, then groups = [[0,1,2], [3,4,5], ...], where [0,1,2] corresponds to the three responses generated for the first sample
groups = [
    list(range(i, i + GENERATIONS_PER_SAMPLE)) for i in range(0, len(all_generations), GENERATIONS_PER_SAMPLE)
]

# 2. Initialize storage variables

all_query_token_ids, all_responses_token_ids, all_samples, all_rewards = [], [], [], []
stats = { "response_lengths": [], "rewards": [], "non_stop_rate": [], }

# 3. Core loop: process each sample and its generated response group
# For current sample sample, get its corresponding group_indices (e.g., [0,1,2]), then extract the group's end reason, token ID, and decoded text
for sample, group_indices in zip(samples, groups):
    finish_reasons = [all_finish_reasons[i] for i in group_indices]
    response_token_ids = [all_generations[i] for i in group_indices]
    responses = tokenizer.batch_decode(response_token_ids, skip_special_tokens=False)

    # For each response resp in the group, call compute_reward function to calculate its reward score. compute_reward is your custom function, e.g., to determine if a math problem is answered correctly, whether code can run, etc.
    rewards_and_metrics = [compute_reward(resp, sample, EOS_TOKEN) for resp in responses]
    rewards, reward_metrics = zip(*rewards_and_metrics) # zip(*rewards_and_metrics) unpacks (reward, metrics) tuples into two lists: rewards and reward_metrics

    # 4. Key step: compute within-group normalized "advantage" (Advantages)
    rewards = np.array(rewards)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4) # rewards - rewards.mean(): calculate the deviation of each response's reward relative to the group mean; divide by group standard deviation to get z-score; when all rewards in the group are the same (standard deviation is 0), direct division by 0 causes NaN errors. Adding a tiny constant of 1e-4 can avoid this situation, ensuring computational stability

    # Expand each response's scalar advantage value resp_adv to a sequence of the same length as the response's tokens, so that the advantage signal can be aligned with each token's log-probability, thus computing the policy gradient loss
    per_token_advantages = [[adv] * len(resp) for adv, resp in zip(advantages, response_token_ids)]

    # 5. Collect final data and return
    # Append current group's data (rewards, samples, token IDs) to global lists for subsequent unified processing
    all_query_token_ids.extend([sample["input_ids"]] * GENERATIONS_PER_SAMPLE)
    all_responses_token_ids.extend(response_token_ids)
    all_advantages.extend(per_token_advantages)

    # Record some useful statistics, such as average reward, proportion of abnormal endings, response length, etc.
    stats["rewards"].extend(rewards)
    stats["non_stop_rate"].extend([fr != "stop" for fr in finish_reasons])
    stats["response_lengths"].extend([len(ids) for ids in response_token_ids])

    for rm in reward_metrics:
        for k, v in rm.items():
            stats.setdefault(f"reward_metrics/{k}", []).append(v)

# Package all data into a dictionary episodes for use by the subsequent compute_pg_loss function
episodes = {
        "all_query_token_ids": all_query_token_ids,
        "all_response_token_ids": all_responses_token_ids,
        "all_advantages": all_advantages,
    }

    return episodes, stats
```

#### GRPO's Actual Effects

How does GRPO perform in practice? The figure below shows model performance on two mathematical reasoning benchmarks:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-5-grpo-d1a1e1.png"  alt="Performance comparison of GRPO with other training methods on two mathematical reasoning benchmarks" />
   <p>Figure 14.5 Performance comparison of GRPO with other training methods on two mathematical reasoning benchmarks</p>
 </div>

The left figure GSM8K is an elementary school math word problem dataset. The right figure MATH is a more difficult high school math competition problem dataset. The Y-axis is accuracy (Acc %), and the X-axis is training steps. There are multiple curves in the figure, representing different training methods:

- RFT (Reinforcing Fine-Tuning): This is the most basic method. It rewards only "correct answers" and ignores the generation process. You can understand it as follows: "as long as the result is correct, despite the process." It is the purple line.
- Online RFT: This is the online version of RFT. It likely samples and updates dynamically during training, instead of using a fixed dataset. It is the green line in the figure.
- GRPO+OS (Group Relative Policy Optimization + Online Sampling): This is the standard GRPO method. It uses the "within-group z-score normalization" advantage calculation we discussed earlier. It is the orange line.
- GRPO+PS (Group Relative Policy Optimization + Process Supervision): This adds "process supervision" on top of GRPO. That means the model rewards not only the final answer, but also the correct problem-solving steps. It is the blue line in the figure.

From both figures, we can draw the following conclusions:

- GRPO clearly outperforms RFT: On both GSM8K and MATH, the orange line (GRPO+OS) and the blue line (GRPO+PS) are both clearly higher. This shows that the GRPO algorithm itself is effective. It helps the model learn better strategies and achieve higher accuracy.
- Process supervision (PS) brings additional gains: At most training steps, the blue line is slightly higher than the orange line. This shows that supervision signals about the "problem-solving process" improve the model further.
- GRPO's stability: The RFT and Online RFT curves are more volatile. The GRPO curve is relatively smoother, which reflects the stability of its algorithm design.

### 14.2.4 GRPO's Potential Flaw: Length Bias

GRPO is highly effective. But the academic community (such as the "Dr. GRPO" paper) points out that it has mathematical flaws.
#### 1. **Biased Gradient**

GRPO normalizes rewards or computes advantages through the "within-group z-score." This improves training stability without a value function. But the standard deviation (stdev) used in this z-score can depend on the observed samples. Those samples can relate to the output of the current policy. So the whole process is no longer a strict unbiased baseline subtraction. In theory, this can introduce slight bias.

What does an unbiased gradient version of GRPO look like?

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-6-dr-grpogrpo-733932.webp"  alt="Mathematical formula and performance comparison of Dr. GRPO and standard GRPO" />
   <p>Figure 14.6 Mathematical formula and performance comparison of Dr. GRPO and standard GRPO</p>
</div>

Dr. GRPO's core change removes $\frac{1}{|o_i|}$ (response length normalization) and $\frac{1}{\text{std}(\{R(q, o_1), \dots, R(q, o_G)\})}$ (standard deviation normalization) from the original GRPO. This corrects the response length bias and the problem difficulty bias in GRPO.

The right figure shows the relationship between reward and output length during training for GRPO and Dr. GRPO. By removing the bias, Dr. GRPO prevents the model from generating unnecessarily verbose responses (especially when it answers incorrectly). This improves token efficiency.

#### 2. **Length Bias**

The standard deviation is used to "upweight" those "too easy" or "too hard" questions.

This bias comes from the GRPO (Group Relative Policy Optimization) objective function. There the advantage function is divided by the response length $|o_i|$.

In the GRPO objective function, the gradient update portion for a single response $o_i$ at time step $t$ involves the following term:
\[ \dots \times \frac{\hat{A}_{i,t}}{|o_i|} \dots \]
Where:
*   $|o_i|$: represents the length of response $o_i$ (number of tokens).
*   $\hat{A}_{i,t}$: is the advantage function, calculated as $\hat{A}_{i,t} = R(q, o_i) - \text{mean}(\{R(q, o_1), \dots, R(q, o_G)\}) / \text{std}(\{R(q, o_1), \dots, R(q, o_G)\})$, where $R(q, o_i)$ is the return of response $o_i$.

**Impact on correct answers (positive advantage):** The advantage function $\hat{A}_{i,t}$ is positive ($\hat{A}_{i,t} > 0$, a correct answer). Then dividing $\hat{A}_{i,t}$ by a smaller response length $|o_i|$ yields a larger value. So the model gets a larger gradient update. That pushes the model to generate shorter correct answers, that is, to prefer conciseness.
**Impact on incorrect answers (negative advantage):** The advantage function $\hat{A}_{i,t}$ is negative ($\hat{A}_{i,t} < 0$, an incorrect answer). Then dividing $\hat{A}_{i,t}$ by a larger response length $|o_i|$ yields a relatively smaller penalty (less negative). So the model lessens the penalty for longer incorrect answers.

This mechanism makes the model generate longer responses when it generates incorrect answers. This is the "the more wrong, the longer" phenomenon.

## 14.3 Case Studies

Here we introduce three works on RLVR:
- Deepseek R1: The core of many recent RLVR works. It contains many interesting details.
- Kimi K1.5: Concurrent with R1. It provides complementary details to R1.
- Qwen 3: The latest open-source reasoning model attempt. It uses low-data RLVR.

### 14.3.1 DeepSeek R1

The [DeepSeek R1](https://arxiv.org/pdf/2501.12948) paper caused quite a sensation.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-7-deepseek-r1-3a2acf.png"  alt="DeepSeek-R1 attracts widespread attention" />
   <p>Figure 14.7 DeepSeek-R1 attracts widespread attention</p>
</div>

What's special about R1?

- Performance surpasses OpenAI O1
- Open RL recipe (and quite simple)
    - Ended speculation about the necessity of MCTS/PRM
- SFT insights (including R1-zero and distil-r1)

They follow the GRPO results from the DeepSeekMath paper.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-8-grpo-1d8ada.png"  alt="Comparison of GRPO and other algorithms" />
   <p>Figure 14.8 Comparison of GRPO and other algorithms</p>
</div>

The figure shows the changes in accuracy (Acc %) with training steps (Steps) for four algorithms. The four are RFT, Online RFT, GRPO+OS, and GRPO+PS. The results are on two datasets, GSM8K (left) and MATH (right).

The success of DeepSeek R1 proves the **huge potential of pure reinforcement learning** on reasoning tasks.

#### R1-Zero: Pure RL
*   **Configuration**: Run GRPO directly on the Base model (DeepSeek-V3).
*   **Reward**:
    *   **Accuracy reward**: Is the answer correct? (through rule matching or compiler validation).
    *   **Format reward**: Force the model to wrap its thinking process with `<think>` and `</think>` tags.
    - Data: Not disclosed

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-9-deepseek-r1-zeroopenai-o1-429aa3.png"  alt="Performance comparison of Deepseek-R1-Zero and OpenAI-o1 on related reasoning benchmarks" />
   <p>Figure 14.9 Performance comparison of Deepseek-R1-Zero and OpenAI-o1 on related reasoning benchmarks</p>
</div>

In most cases, DeepSeek-R1 performs comparably to or better than o1-mini. On several tasks it is comparable to o1-0912. But in the code domain, DeepSeek-R1's performance is not as good as the o1 model.

**Deepseek-R1-Zero produced an interesting phenomenon called Aha Moment (顿悟时刻)**: In the middle of training, the model began to learn self-reflection (Self-correction). An example is this quote: "wait, I calculated it wrong, I should try again...".
    
<div align="center">
   <img src="/images/chapter14/chapter14-14-14-10-deepseek-r1-zeroaime-a602b2.png"  alt="DeepSeek-R1-Zero's AIME accuracy and average response length on the training set during training" />
   <p>Figure 14.10 DeepSeek-R1-Zero's AIME accuracy and average response length on the training set during training</p>
</div>

The increase in thinking time promotes the autonomous development of complex behaviors. Specifically, DeepSeek-R1-Zero increasingly shows advanced reasoning strategies, such as reflective reasoning and systematic exploration of alternative solutions. This clearly improves its performance on verifiable tasks like math and coding. 

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-11-aha-moment-945571.png"  alt="Discovery of aha moment" />
   <p>Figure 14.11 Discovery of aha moment</p>
</div>

Notably, during the training process, DeepSeek-R1-Zero shows an "aha moment." This moment is a sudden increase in the word "wait" during reflection. This moment marks a significant change in reasoning patterns. It shows the self-evolution process of DeepSeek-R1-Zero.

##### But maybe a bit overstated?

GRPO uses a biased optimization objective. Sometimes the optimization objective (a reward model or DPO's loss function) is inadvertently biased toward outputs of a specific length. Then the model, in the process of maximizing this objective, shows a "length bias."

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-6-dr-grpogrpo-733932-2.webp"  alt="Mathematical formula and performance comparison of Dr. GRPO and standard GRPO" />
   <p>Figure 14.6 Mathematical formula and performance comparison of Dr. GRPO and standard GRPO</p>
</div>

The base model had already exhibited the "aha moment" phenomenon:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-12-deepseek-v3-baseaha-moment-e72abd.png"  alt="Case where DeepSeek-V3-Base had already exhibited the aha-moment phenomenon" />
   <p>Figure 14.12 Case where DeepSeek-V3-Base had already exhibited the aha-moment phenomenon</p>
</div>

#### DeepSeek-R1

Although DeepSeek-R1-Zero shows powerful reasoning capabilities, it also faces some problems. DeepSeek-R1-Zero has challenges in readability and language mixing, because DeepSeek-V3-Base is trained on multiple languages, especially English and Chinese. To address these issues, the Deepseek team developed DeepSeek-R1, whose process is shown in Figure 2.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-13-deepseek-r1-534890.webp"  alt="Deepseek-R1 development process" />
   <p>Figure 14.13 Deepseek-R1 development process</p>
</div>

##### Stage 1: DeepSeek-R1-Zero

Using DeepSeek-V3-Base as the base model, with complete reliance on reinforcement learning. The reward signal mainly comes from rule-based rewards, including accuracy and format rewards.

##### Stage 2: Data Collection

Using DeepSeek-V3-Base as the base model, using **cold-start long chain-of-thought data** for **SFT** training to obtain **DeepSeek-R1-Dev1**.

For the collection of cold-start long chain-of-thought data, the team first collected thousands of high-quality, diverse reasoning prompts. For each prompt, DeepSeek-R1-Zero generated multiple reasoning trajectories at a relatively high temperature of 1.0. Next, they filtered these generated contents. They kept only those with correct final answers and readable formats. For math output, they used sympy(https://www.sympy.org/) for parsing and expression comparison. For formatting, they applied rules such as duplicate detection and language mixing filtering. Finally, they prompted DeepSeek-V3 to refine the reasoning and summary for correct format and human-friendly expression. In particular, to address the language mixing issue, they instructed DeepSeek-V3: "Translate the thinking process to the same language as the question."
DeepSeek-R1-Zero's summary provides only the final answer. So they used the summary prompt in Listing 1. It generates a concise, human-readable solution. The solution outlines the reasoning steps and final results.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-14-b16084.png"  alt="Prompt for generating human-readable answers" />
   <p>Figure 14.14 Prompt for generating human-readable answers</p>
</div>

On the basis of DeepSeek-R1-Dev1, the reward signal uses rule-based rewards (accuracy and format) and language consistency rewards. RL training then produces **DeepSeek-R1-Dev2**.

##### Stage 3: Post-training

Using **DeepSeek-V3-Base** as the base model, with **800k** supervised data for **SFT** training to obtain **DeepSeek-R1-Dev3**. This data has 600k reasoning-related data and 200k non-reasoning data.

Reasoning trajectories are generated by rejection sampling from the DeepSeek-R1-Dev2 checkpoint. The team collects approximately 600k reasoning-related training samples.

For non-reasoning data, such as writing, factual QA, self-recognition, and translation, the DeepSeek-V3 pipeline is used. Part of the SFT dataset of DeepSeek-V3 is reused. Software engineering-related data, including program repair and front-end web development, is also added. This strengthens the model's ability to solve real-world problems. For some non-reasoning tasks, DeepSeek-V3 is called to generate potential chain-of-thought before it answers questions. But for simpler queries, such as "hello," they do not provide CoT as a response. Finally, they collected about 200k training samples unrelated to reasoning.

On DeepSeek-R1-Dev3, RL continues. For reasoning data, rule-based rewards are used. For general data, no explicit rule-based reward signal exists for right and wrong. So Reward Models are used to capture human preferences in complex and nuanced scenarios. They calculate rewards from both helpful and safety perspectives.

##### How does DeepSeek-R1 perform?

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-15-deepseek-r1-d33545.webp"  alt="Comparison of DeepSeek-R1 and other models" />
   <p>Figure 14.15 Comparison of DeepSeek-R1 and other models</p>
</div>

##### Distillation: Can we convert a non-reasoning model into a reasoning model?

Another huge contribution of R1 is the proof of a new idea. The reasoning ability of a large model can go into a small model. The 800k pieces of data generated by R1 fine-tune Qwen2.5. The student model (Qwen2.5) then learns the reasoning ability of the teacher model (R1)!

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-16-deepseek-r1-b7d688.webp"  alt="Comparison of Deepseek-R1 distilled models and other models" />
   <p>Figure 14.16 Comparison of Deepseek-R1 distilled models and other models</p>
</div>

##### Using a Small Number of High-Quality SFT Samples to Improve Math Reasoning

The Deepseek-R1 paradigm can yield a powerful reasoning model. We can also get a reasoning model with decent performance by using Base+SFT directly.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-17-s11k-06c650.webp"  alt="s1 uses 1k high-quality samples to improve math reasoning ability" />
   <p>Figure 14.17 s1 uses 1k high-quality samples to improve math reasoning ability</p>
</div>

The Li Fei-Fei team's article [s1: Simple test-time scaling](https://arxiv.org/pdf/2501.19393) uses 1k high-quality data with long chain-of-thought. It performs SFT on Qwen2.5-32B-Instruct to get strong math reasoning ability.

Shanghai Jiao Tong University's Liu Pengfei team also reached a similar conclusion in [LIMO: Less is More for Reasoning](https://arxiv.org/pdf/2502.03387). It uses 800 high-quality data with long chain-of-thought. SFT on Qwen2.5-32B-Instruct greatly improved the model's math reasoning ability.

<div align="center">
   <img src="/images/chapter14/chapter14-14-18-limo-800-0b5e2a.png"  alt="s1 uses 1k high-quality samples to improve math reasoning ability" />
   <p>Figure 14.18 s1 uses 1k high-quality samples to improve math reasoning ability</p>
</div>

> But note this: using a small number of samples to improve model reasoning ability needs a high-capability base model. The above results work well on Qwen2.5-32B-Instruct, but work poorly on Qwen2.5-7B-Instruct and Qwen2.5-3B-Instruct.

##### Using a Small Number of High-Quality Samples for RL to Improve Math Reasoning

Reasoning models can also come from the Base+RL route. Deepseek-R1-Zero is one example. Two works [LIMR](https://arxiv.org/abs/2502.11886) (Qwen2.5-Math-7B+PPO) and [Less is More: Improving LLM Alignment via Preference Data Selection](https://arxiv.org/abs/2502.14560) (llama3-8B+DPO) also prove the feasibility of this route.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-19-limr-dac1cf.png"  alt="Performance comparison of limr and other models" />
   <p>Figure 14.19 Performance comparison of limr and other models</p>
</div>

##### Unsuccessful Attempts

The Deepseek-R1 team also shared some unsuccessful attempts they made in the early stages of DeepSeek-R1 development:

**Process Reward Model (PRM)**: PRM attempts to rerank, guide search, or improve thinking by evaluating intermediate reasoning steps. But it has several problems in practical applications.
- Difficult to define fine-grained intermediate steps clearly. It is hard to give a general, automatically evaluable definition of "correct intermediate steps." This makes stepwise annotation difficult. It also makes the evaluation of intermediate processes difficult.
- The challenge of judging whether a current intermediate step is correct. Automatically annotating the correctness of an intermediate step is often unreliable. Manual annotation is difficult to scale. So this is hard to land in large-scale training.
- After the model is introduced, reward hacking behavior is easy to produce, and the cost is high. Once a model-based reward is introduced, the model can find cheating paths. These paths increase rewards and deviate from the true goal. Also, retraining the reward model needs additional computing power and data. This adds to the complexity and cost of the training pipeline.


 **Monte Carlo Tree Search (MCTS)**: Inspired by AlphaGo and AlphaZero, they explored MCTS. They wanted to enhance the scalability of test-time computation. This method breaks the answer into smaller parts. Then the model can systematically explore the solution space. To achieve this, the model is prompted to generate multiple labels. These labels correspond to the specific reasoning steps required for the search.

- Unlike chess, where the search space is relatively clear, token generation presents an exponentially larger search space. To solve this problem, they set a maximum expansion limit for each node. But this can make the model fall into local optima. 
- Second, the value model directly affects the generation quality, because it guides every step of the search process. Training a fine-grained value model is itself very difficult, which makes it difficult for the model to improve in iterations. The core success of AlphaGo depends on training a value model to improve its performance slowly. But due to the complexity of token generation, this principle is difficult to replicate in our current arrangement. 

In summary, MCTS can improve performance during inference when paired with a pre-trained value model. But improving model performance in iterations through self-search remains a significant challenge.


### 14.3.2 Kimi k1.5

#### Long Chain-of-Thought Reasoning Strategy

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-20-kimi-k1-5-f91748.png"  alt="Kimi-k1.5 long chain-of-thought results" />
   <p>Figure 14.20 Kimi-k1.5 long chain-of-thought results</p>
</div>

Key steps:
- Data construction (difficulty filtering)
- Long-CoT SFT
- RL (using their own policy gradient loss)

##### Data Management

The quality and diversity of the RL Prompt Set play a key role in the effectiveness of reinforcement learning. A carefully built prompt set can guide the model toward strong reasoning. It can also reduce the risk of reward hacking and overfitting to surface patterns. Specifically, three key attributes define a high-quality RL prompt set:

- Diverse coverage: Prompts must cover a wide range of disciplines, such as STEM, coding, and general reasoning. This improves the model's adaptability and ensures broad applicability across different fields. The kimi team developed a labeling system to classify prompts by domain and discipline. This keeps a balanced representation across different disciplines.
- Balanced difficulty: The prompt set must contain questions of varying difficulty, such as easy, medium, and hard. This range helps progressive learning and prevents overfitting to a specific level of complexity. The team adopted a model-based method that uses the model's own capabilities to evaluate the difficulty of each prompt adaptively. With this method, most very simple samples can be pre-filtered. Different sampling strategies can then be explored easily during RL training.
- Precise evaluability: Prompts must allow verifiers to perform objective and reliable evaluation, which ensures model properties. To avoid potential reward hacking, the reasoning process and final answer for each prompt must be accurately verifiable. Empirical observations show that some complex reasoning problems can have relatively simple and easily guessed answers. This can lead to false positive verifications. That means the model arrives at the correct answer through an incorrect reasoning process. To address this problem, the team excluded questions prone to such errors, such as multiple choice, true/false, and proof questions. In addition, for general Q&A tasks, they propose a simple but effective method. It identifies and removes prompts that are easy to hack. Specifically, they prompt the model to guess potential answers without any CoT reasoning steps. If the model predicts the correct answer within N attempts, the prompt is too easy to hack. It is removed. They found that setting N = 8 removes most prompts that are easy to hack.

##### Long Chain-of-Thought (Long-CoT) SFT

Before the model enters the complex reinforcement learning stage, supervised fine-tuning teaches it high-quality, human-like complex reasoning. This is like "warming up" the model. It makes sure that the model can better understand and use reward signals in later RL training. Then it can generate valuable reasoning processes.

Select questions from the refined RL prompt set. With "prompt engineering" techniques, construct a small but high-quality "long CoT reasoning path" for these questions. These paths contain precisely verified reasoning steps for text and image inputs. This is similar to rejection sampling (RS). But the focus is on carefully designed prompts. They "guide" the model to generate long CoT reasoning paths. That is different from only selecting the best results from many random generations. Through the above steps, the team built a dataset for SFT.

##### Kimi RL

We want to maximize the model's expected reward on the reference answer. We also want to keep the model close to its original behavior. The objective function is:

$$
\max_{\theta} \mathbb{E}_{(x,y^*) \sim \mathcal{D}} \left[ \mathbb{E}_{(y,z) \sim \pi_\theta} \left[ r(x, y, y^*) \right] - \tau \text{KL}(\pi_\theta(x) || \pi_{\theta_i}(x)) \right]
$$

This borrows from DPO's idea of reward-free preference optimization. Instead of designing a reward function directly, it defines a "pseudo-reward" indirectly. The pseudo-reward compares the current policy and the reference policy. Then it uses a squared loss to approximate it.

Here we assume an "ideal policy" $\pi^*$ exists. You can understand it as a human preference distribution or an expert strategy. Then, through DPO's idea, we link the reward function $r$ with the policy ratio. Specifically, **the reward minus a normalization constant is equal to $\tau$ times the log ratio**. The ratio is between the ideal policy and the reference policy. This derivation is based on the "non-parametric assumption." That means the reward function is not explicitly modeled. Instead, it is implicitly determined by policy differences (similar to the core idea of DPO). The final goal is to "solve for $r$," that is, express the reward function as a function of the policy.

$
r(x, y, y^*) - \tau \log Z = \tau \log \frac{\pi^*(y, z|x)}{\pi_{\theta_i}(y, z|x)}
$

Direct optimization of the original objective can be difficult. So a **squared error loss** is used here for approximate optimization. Its goal is to make the output of the current policy $\pi_\theta$ close to the reward expression. Here the expression is for the "ideal policy $\pi^*$." Note that sampling here is from the **reference policy $\pi_{\theta_i}$**, not the current policy $\pi_\theta$. This stabilizes training and avoids bias from bootstrapping. The final loss $L(\theta)$ is the squared error after expectations over all samples and sampling results.

$
L(\theta) = \mathbb{E}_{(x,y^*) \sim \mathcal{D}} \left[ \mathbb{E}_{(y,z) \sim \pi_{\theta_i}} \left[ \left( r(x, y, y^*) - \tau \log Z - \tau \log \frac{\pi_\theta(y, z|x)}{\pi_{\theta_i}(y, z|x)} \right)^2 \right) \right]
$

The final regularized baseline policy gradient for updating model parameters $\theta$:

$$
\frac{1}{k} \sum_{j=1}^{k} \left( \nabla_\theta \log \pi_\theta(y_j, z_j | x) \left( r(x, y_j, y^*) - \bar{r} \right) - \frac{\tau}{2} \nabla_\theta \left( \log \frac{\pi_\theta(y_j, z_j | x)}{\pi_{\theta_i}(y_j, z_j | x)} \right)^2 \right)
$$

For each sampled $(y_j, z_j)$, calculate its gradient contribution. The gradient has two parts: 1. Reward-driven policy improvement. 2. Regularization-driven behavior constraint. Finally, take the average ($\frac{1}{k} \sum$) to get the final update direction.

##### Length Control

The Kimi team observed an "overthinking" phenomenon. The length of model responses increased clearly during RL training.
This brings better performance. But overly long reasoning processes are costly during training and inference, and humans generally do not prefer overthinking. To address this, they introduced a length reward to curb the rapid growth of token length. This improves the model's token efficiency.

\[
\text{len\_reward}(i) = \begin{cases}
    \lambda & \text{If } r(x, y_i, y^*) = 1 \\
    \min(0, \lambda) & \text{If } r(x, y_i, y^*) = 0
\end{cases}\text{, where } \lambda = 0.5 - \frac{\text{len}(i) - \text{min\_len}}{\text{max\_len} - \text{min\_len}}.
\]

This length penalty mechanism pushes the model to generate concise responses while it gives correct answers. For incorrect answers, it never gives any positive length reward, and it imposes additional penalties on overly long incorrect answers.


#### Additional Details

Sampling strategy:
- Assign difficulty labels to the dataset, from easy to hard
- The sampling proportion of questions is proportional to (1-success_rate) to avoid repeating already solved problems

Rewards:
- For code, use problems with ground truth solutions to generate new test cases
- For math, use 800k samples to train a CoT reward model for answer equivalence checking

#### Scaling Results

Kimi-k1.5 is roughly comparable in performance to "o1," and possibly better:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-21-kimi-k1-5-957929.png"  alt="Kimi-k1.5 long chain-of-thought results" />
   <p>Figure 14.21 Kimi-k1.5 long chain-of-thought results</p>
</div>

Other interesting results:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-22-kimi-k1-5-7aba70.webp"  alt="Kimi-k1.5 long chain-of-thought results" />
   <p>Figure 14.22 Kimi-k1.5 long chain-of-thought results</p>
</div>

#### Ablation Experiments

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-23-kimi-k1-5rest-57ac47.webp"  alt="Comparison of Kimi-k1.5 and ReST for policy gradient optimization" />
   <p>Figure 14.23 Comparison of Kimi-k1.5 and ReST for policy gradient optimization</p>
</div>

> Note that the above scores come from an internal long-cot model. Its size is much smaller than the k1.5 long-CoT model.


### 14.3.3 Qwen 3: Thinking Mode Fusion

The largest model in the Qwen3 family, Qwen3-235B-A22B, outperforms OpenAI-o1 and Deepseek-R1. Qwen3-32B is even comparable to o1.

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-24-qwen3-66cabb.webp"  alt="Performance comparison of Qwen3 and other models" />
   <p>Figure 14.24 Performance comparison of Qwen3 and other models</p>
</div>

The Qwen3 post-training process is carefully designed with two core objectives:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-25-qwen3-8f2b7c.png"  alt="Post-training pipeline of Qwen3 series models" />
   <p>Figure 14.25 Post-training pipeline of Qwen3 series models</p>
</div>

- **Thinking control**: This involves the integration of two different modes, the "non-thinking" mode and the "thinking" mode. Users can choose flexibly whether the model reasons. They can also control the depth of thinking by specifying the token budget of the thinking process.
- **Strong-to-weak distillation**: This aims to simplify and optimize the post-training process for lightweight models. It uses the knowledge of large models to reduce greatly the computational cost and development effort for small models.

#### SFT + Reasoning Reinforcement Learning

We all know this routine now, and Qwen also uses a lot of it. 

- Filter by difficulty (through best-of-n, for example kimi)
    - Remove questions the model can answer correctly without CoT
    - Remove content too similar to validation data
- Manually filter the quality of CoT (guessing vs. correct answer)
- Use GRPO for RL on only 3995 examples

#### Qwen 3 Specific New Content

Thinking mode fusion controls the length of CoT.

1. Mix labeled non-thinking and thinking data

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-26-sft-fd1fb0.png"  alt="Example of SFT data in the thinking mode fusion stage" />
   <p>Figure 14.26 Example of SFT data in the thinking mode fusion stage</p>
</div>

2. Early stopping through special strings

Thinking mode fusion has an additional advantage. Once the model learns to respond in both non-thinking and thinking modes, it naturally develops a new ability. It handles intermediate cases, that is, it generates responses based on incomplete thinking. This capability lays the foundation for budget control over the model's thinking process. Specifically, the model's thinking length can reach a user-defined threshold. Then the process stops the thinking manually and inserts a stop thinking instruction. The instruction is: "Considering the user's limited time, I must directly provide a solution based on the thinking. \n`</think>`.\n\n". After this instruction, the model generates the final response based on the reasoning accumulated so far. Notably, this capability is not explicitly trained. It emerges naturally through the application of thinking mode fusion. "Considering the user's limited time, I must directly provide a solution based on the thinking. \n`</think>`.\n\n". After this instruction, the model generates the final response based on the reasoning accumulated so far. Notably, this capability is not explicitly trained. It emerges naturally through the application of thinking mode fusion.

#### Test Time Scaling (TTS)

This figure shows how model performance (Pass@1) varies with the "thinking budget" (in K tokens) in two modes. The modes are "thinking mode" and "non-thinking mode." The results are on different benchmarks (AIME'24, AIME'25, LiveCodeBench (v5), GPQA Diamond).

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-27-qwen3-235b-a22bthinking-budget-9625c2.png"  alt="Qwen3-235B-A22B performance with thinking budget" />
   <p>Figure 14.27 Qwen3-235B-A22B performance with thinking budget</p>
</div>

#### Composition of Different Stages

The figure below shows the performance changes of the Qwen3-32B model at different post-training stages:

<div align="center">
   <img src="/images/chapter14/chapter14-14-14-28-qwen3-32b-935a1a.png"  alt="Qwen3-32B performance at different stages" />
   <p>Figure 14.28 Qwen3-32B performance at different stages</p>
</div>

Note that general-purpose RLHF slightly decreases math/STEM capabilities.


Qwen 3 proposes **Thinking Mode Fusion**. It attempts to fuse "thinking" and "non-thinking" modes in one model:
*   **Training**: Mix data with `<think>` and data that outputs answers directly.
*   **Effect**: Users can control whether the model performs long reasoning through the Prompt.
*   **Test-time Compute**: The trade-off between computation amount and performance can be adjusted dynamically. The inference stage adjusts it by truncating the `<think>` process.

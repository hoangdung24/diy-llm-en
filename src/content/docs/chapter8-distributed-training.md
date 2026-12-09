---
title: "Chapter 8: Distributed Training"
description: "Data, tensor, and pipeline parallelism, ZeRO, FSDP, and collective communication."
---

## Learning Objectives

This section covers the parallel strategies and the system implementation for LLM distributed training:

1. [Understand why multi-GPU multi-machine parallel architectures are necessary. Learn collective communication operations (All-Reduce, Broadcast, All-Gather, Reduce-Scatter, and others), with their principles and cost models](#81-llm-networking-fundamentals)
2. [Analyze the core parallel strategies: Data Parallelism (including ZeRO/FSDP memory optimization) and Model Parallelism (Pipeline Parallelism and Tensor Parallelism). Learn their communication overhead, memory benefits, and applicable scenarios](#82-core-parallel-strategies)
3. [Learn distributed training with PyTorch + NCCL. This includes collective communication benchmarking, and the principles and implementation of Data, Tensor, and Pipeline Parallelism](#83-multi-gpu-parallel-optimization-and-distributed-training-system-practice)
4. [Understand the GPU hardware interconnect hierarchy (NVLink, NVSwitch, PCIe) and its effect on communication bandwidth](#84-hardware-architecture-and-communication-hierarchy)

This chapter focuses on **parallelism** across machines. The goal changes from single-GPU throughput to the complexity of training ultra-large models. A single GPU cannot hold a large model. We must split the model across machines, and use all server resources for fast training. We face compute and memory challenges. We also face heterogeneous communication between machines. GPUs have several levels of communication methods. These levels give rise to several parallelization paradigms. In practice, people combine several parallel strategies at the same time. We cover the most common approaches one by one. Then we discuss how to combine them for efficient training of very large models. Finally, practical cases show how large-scale distributed training applies these strategies. This chapter has three parts. First the networking fundamentals. Then the analysis of how network hardware maps to parallelization strategies. Finally the case studies that show the overall coordination mechanism.

## 8.1 LLM Networking Fundamentals

### 8.1.1 Background on GPU Scaling

<img src="/images/chapter8/chapter8-8-8-1-gpu-aa7efb.webp" width="800" alt="8-1-GPU compute growth curve">

The GPU chapter covered GPU compute growth curves. GPU compute grows fast. A single GPU cannot scale compute and memory fast enough, because LLM parameter counts grow extremely fast. For example, DeepSeek 671B needs **terabyte-level memory**, and its compute demand is enormous. A single card is not adequate. GPU memory also grows, but a single GPU device cannot hold such enormous models. **The figure below shows model size changes (as of 2022)**.

<img src="/images/chapter8/chapter8-8-781bc8.webp" width="800" alt="8-2-model size changes">

We need a **multi-machine parallel architecture**. It uses **multiple GPUs** to train models jointly. The **green curve** in the right chart of the first figure shows the fastest supercomputers. Their compute power reaches exaflop levels. Current cutting-edge LLM training relies on this infrastructure.

**From multi-machine scaling we expect linear memory scaling and linear compute scaling. Linear memory scaling means the maximum model parameters scale with GPU count. Linear compute scaling means model FLOPS scale linearly with GPU count**.

### 8.1.2 Multi-GPU, Multi-Machine Parallel Architecture

Multi-GPU multi-machine parallelism means one machine carries several GPUs, and several machines compute at the same time.

<img src="/images/chapter8/chapter8-8-d60972.webp" width="800" alt="8-3-multi-machine parallelism">

The figure above comes from the GPTNeoX paper. The example is older, but the principle applies to current H100 machines. One machine has several GPUs, and eight GPUs **connect to the CPU through high-speed interconnects**. At the bottom layer, **NVSwitch provides an extremely fast intra-machine interconnect**. Cross-machine communication must go through network switches (the purple HDR InfiniBand lines). That connection is clearly slower than NVLink. Its data throughput is roughly 8× slower. This hardware hierarchy directly influences the model parallelization strategies that we adopt. Remember: **intra-machine communication is extremely fast, while cross-machine communication has significant latency.**

When we span several machines, speed decreases. Depending on the hardware type, beyond (for example) 256 networked GPUs, even more severe slowdowns can occur. Many students who studied systems or networking courses know this. Still, let us review **collective communication operations**.

### 8.1.3 Collective Communication Operations

<img src="/images/chapter8/chapter8-8-1613cc.png" width="800" alt="8-4-collective communication operations">

#### 1. All-Reduce Operation

Suppose we have four machines (four nodes), and each one holds its own data. We need a reduction operation on each node (for example, a sum of all inputs). Then we **replicate the four results to every machine**. In short, the **total communication volume of All-Reduce is roughly twice the data volume**. Common All-Reduce implementations (like Ring All-Reduce) need $2(\Phi - \Phi/N)$ communication volume. That approximates $2\Phi$ (2× the parameter count) when N is large. Think of it this way: each GPU sends its own data out while it receives others' data for reduction. In the end it receives results back. So sending and receiving each happen once, and the total is approximately $2\Phi$.

The All-Reduce operation can be decomposed into Reduce-Scatter + All-Gather. The communication volumes of these two steps add up to exactly one All-Reduce (2× the parameter count). This equivalence is very important. It is the theoretical foundation that lets later ZeRO optimizers achieve "free" memory savings. We can split the single-step All-Reduce into two steps, and insert extra computation between them without extra total communication cost.

#### 2. Broadcast Operation

Take **node 2**'s single input as an example. Broadcast **replicates it to all other nodes. Communication cost is roughly proportional to the total output volume**.

#### 3. Reduce Operation

Reduce sums different inputs (four here) and **sends them only to one machine**.

#### 4. All-Gather Operation

All-Gather replicates one node's parameter sub-components **to all nodes**. Nodes 1, 2, and 3 perform the same operation. Each node processes different parameter partitions and replicates them to other machines. It concatenates all nodes' data chunks and replicates them completely to every node. Unlike All-Reduce's aggregation, All-Gather only collects. It does not compute.

#### 5. Reduce-Scatter

Reduce-Scatter sums data across rows and sends results only to node 0. It first performs the reduction on all nodes' data. Then it partitions the results, so each node receives only its own portion.

<img src="/images/chapter8/chapter8-8-e06912.png" width="800" alt="8-5-reduction operations">

All-Gather and Reduce-Scatter are important because they are the **foundational components** for many parallelization algorithms.

For example, take All-Reduce. Suppose different GPUs (A, B, C, D) process different data points. We must sum the gradients and send them back to all GPUs. This is a typical **four-GPU data parallel operation**. But two operations can replace it: Reduce-Scatter and All-Gather. Reduce-Scatter sums across rows and leaves results on GPUs A through D. All-Gather then replicates results to other GPUs. In bandwidth-constrained scenarios, this is the best approach. All-Reduce's peak performance is close to the bandwidth limit of Reduce-Scatter plus All-Gather. Compare the communication counts of the two operations to confirm this.

### 8.1.4 GPU and TPU

<img src="/images/chapter8/chapter8-8-8-6-gputpu-5290c5.webp" width="800" alt="8-6-GPU and TPU">

---

Now the differences between **GPU and TPU**.

GPU networking appears in the figure above. A single node contains 8 GPUs, and it achieves **high-speed interconnect through switches**. **Up to 256 GPUs can communicate at full interconnect speed**. Beyond this threshold (roughly one rack's capacity), communication must go through slower switches and spine switches.

Google's TPU uses a different networking approach. A single TPU chip communicates at extreme speed with **adjacent nodes**. This forms an easily scalable **torus mesh structure**. But it **supports only adjacent-node communication**.

We discuss this right after All-Reduce. On a torus mesh, collective communication (like All-Reduce or Reduce-Scatter) is comparable to fully interconnected solutions. If we optimize purely for collective communication, the TPU network architecture has advantages over GPU networks. Later we discuss a data center, not a single GPU.

**Fat Tree vs. Torus Mesh Differences**

GPU interconnect uses a "fat tree" topology. Within nodes, NVSwitch gives full interconnect. Between nodes, a spine switch extends the network. This suits random, unpredictable communication patterns (like MoE). TPU uses a 3D torus mesh. Each chip communicates only with neighbors. Boundaries wrap around. The topology is minimal, and it is extremely efficient for dense collective communication.

The two topologies are converging. Google's next-generation TPU (Trillium) moved to a tree topology to support the all-to-all communication that MoE needs. Model workloads are in turn defining the required network topology.

**Extreme Hardware Trade-off: Huawei Ascend 910**

Huawei Ascend 910's single-chip compute is far weaker than H200. But through fiber optic switches, 384 chips are fully interconnected. Huawei uses brute-force scaling to compensate for weak single-chip compute. The cost: power consumption reaches 4× that of equivalent NVIDIA systems. This is the extreme engineering trade-off of "trading power for communication." The logic resembles Groq building chips entirely from SRAM.

---

## 8.2 Core Parallel Strategies

We focus on **three parallel strategies**.

First is **Data Parallelism**. Its core idea is **replicating parameter copies across different GPUs**. It does not split parameters. Instead, it partitions the **training batch**, so different GPUs or machines process different slices of the data batch.

Second is **Model Parallelism**. As model scale grows, one GPU can hardly hold all model parameters. Therefore, we **partition the model**, so different GPUs handle different parts of the model.

Finally is **Activation Parallelism**. In daily development, we rarely think about activations, because PyTorch handles them transparently. But as model scale and sequence length grow, activation memory becomes a severe challenge. To train giant models with ultra-large batches, we must **manage the activation memory footprint**. So activations also need to be **partitioned**.

When these three parallel strategies work together, we can scale computation across vast machine clusters.

### 8.2.1 Data Parallelism

The core idea: replicate the model, shard the data batches.

Data parallelism starts from the most basic stochastic gradient descent (SGD).

$$
\theta_{t+1} = \theta_t - \eta \sum_{i=1}^{B} \nabla f(x_i)
$$

Where:
$\theta_{t+1}$ is the updated parameter,
$\theta_t$ is the current parameter,
$\eta$ is the learning rate,
$B$ is the batch size,
$\nabla f(x_i)$ is the gradient of function $f$ at $x_i$.

As the formula shows, we take batch size B, **accumulate all gradients, then update parameters**. The most basic data parallelism partitions batch B **across different machines**. Each machine computes **partial gradient sums**. Then **before each gradient update, synchronize all gradients**. First **exchange all gradients for synchronization, then execute the parameter update**.

Data parallelism works well. Each machine's GPU receives B/M samples. When the batch size is **sufficiently large**, each GPU gets a reasonably sized batch and can **fully saturate compute resources**. But each batch transmits **twice** the parameter count in data. **The communication cost of all-reduce approximately equals twice the data volume being reduced**. When **batch sizes are large**, this overhead is acceptable. The communication cost of frequent gradient synchronization can be **hidden**.

But this approach does not optimize memory. Each GPU needs a complete **copy of parameters and optimizer states**. That is very bad for memory scaling. In actual training, memory is always the bottleneck. We have all met PyTorch OOM errors when loading large models onto GPUs. Memory directly affects training effectiveness, so we want to save memory.

<img src="/images/chapter8/chapter8-8-53b4ba.png" width="800" alt="8-7-memory usage in naive data parallelism">

In naive data parallel memory usage, we store many model copies. Depending on training precision, each parameter needs approximately **16 bytes of storage**. **In practice, we hold about 5 weight copies**.

From the model parameter perspective alone, FP or BF16 storage needs only 2 bytes. We also store **gradients** (another 2 bytes at BF16 precision) and **optimizer states**. SGD cumulative updates need 4 bytes of master weights. Adam first-moment estimates need 4 (or 2) bytes, for recording historical gradients. Second-moment estimates (gradient variance) need another 4 (or 2) bytes.

#### ZeRO Solves DP (Data Parallelism) Memory Overhead

<img src="/images/chapter8/chapter8-8-8-8-zero-5cbed2.webp" width="800" alt="8-8-ZeRO diagram">

**The blue portion is parameter memory, orange is gradients, green is optimizer state memory**

The diagram shows that in parameter memory footprint, the **Adam optimizer state holds the majority**. So memory consumption depends mainly on the optimizer state byte count. That count typically even **exceeds the core parameter and gradient memory usage**.

Take a 7.5B parameter model distributed across 64 accelerators. Its memory footprint is enormous, and total memory grows linearly with GPU count. That is clearly unacceptable.

<img src="/images/chapter8/chapter8-8-ad0897.webp" width="800" alt="8-9-optimizer state sharding">

Parameter and gradient replication across devices is a necessary part of data parallelism. But **not all optimizer states need to exist on every machine**. We can shard optimizer states. The figure above shows that this technique drops the total memory footprint from **120 GB to 31.4 GB**. If we also shard gradients, memory usage compresses to 16.6 GB. When we also shard parameters, memory footprint can reach 1.9 GB. That is an ideal state, because now all needed optimizer states, parameters, and gradient memory are fully sharded.

<img src="/images/chapter8/chapter8-8-8-10-zero1-dddf79.webp" width="800" alt="8-10-ZeRO stage 1">

**Step 1**: Suppose each GPU gets different data points. Suppose GPUs 0 through 4, and each GPU processes a single sample. Each GPU computes complete gradients from its own sample.

**Step 2**: Execute the **gradient Reduce-Scatter** operation, and collect the gradients held by each GPU. Suppose GPU0 is responsible for the first quarter of the parameters. Through Reduce-Scatter, GPU0 obtains all gradient information from all other GPUs for its parameter subset. So it gathers gradient information from GPUs 1, 2, and 3, all reduced onto GPU0. Now GPU0 has all information needed to update its own parameters. It holds the optimizer states for the first portion of parameters. It also holds the complete aggregated gradients for that portion.

**Step 3**: Use the gradients and states to update this portion of parameters.

**Step 4**: GPU0 now has the fully updated version of this parameter subset. Finally, one All-Gather operation synchronizes all updated parameters back to all compute nodes.

The key here is the Reduce-Scatter and All-Gather. Reduce-Scatter plus All-Gather costs the same as All-Reduce. Earlier we did All-Reduce on all gradients to synchronize them, at a cost of 2× the parameter count. We can perform some computation between the Reduce-Scatter and All-Gather steps. That gives the same compute-communication cost, with more computation operations.

<img src="/images/chapter8/chapter8-8-8-11-zero2-a3c477.png" width="800" alt="8-11-ZeRO stage 2">

Next, expand the sharding scope to include gradients. Complete parameters + sharded gradients + sharded optimizer states.

<img src="/images/chapter8/chapter8-8-8-12-zero2-c9e364.webp" width="800" alt="8-12-ZeRO stage 2 workflow">

The specific process: during backward gradient computation, whenever a layer's gradient computation completes, **send it immediately to the corresponding GPU**. All compute nodes hold batch data components, and they compute backward along the computation graph step by step. Suppose we operate by layer, with each layer sharded atomically to different GPUs. After each layer's gradient computation in the backward graph completes, invoke the reduction operation at once. Send the gradient to the corresponding worker node. For example, if a layer belongs to GPU 2, we immediately execute the **reduction operation** and send to that node. At this point the gradient data no longer needs to be **retained**. So compute nodes 0, 1, and 3 do not store gradients. The gradients are **released from memory immediately**. The reason: a single GPU cannot cumulatively store all gradients.

This cycle repeats, and in the end all machines obtain **fully updated gradients**. Now each machine holds complete gradients for its parameter component, and complete optimizer states for that component. Each machine updates its own parameters, then combines the parameters via All-Gather. Communication volume appears to increase, because each layer needs a reduction operation. But these operations involve small parameter counts, because the parameters are already sharded. So total communication volume stays the same. ZeRO Stage 2 does add overhead, because it needs layer-by-layer synchronization for correct gradient delivery. But that overhead is very limited, and the implementation stays simple.

<img src="/images/chapter8/chapter8-8-8-13-zero3-77a2ac.png" width="800" alt="8-13-ZeRO stage 3">

Finally, ZeRO Stage 3. It is more complex but it gives greater benefits. Now **all components** (including parameters) can be **evenly divided** by GPU count, for maximum memory savings. FSDP (Fully Sharded Data Parallelism) is the concrete implementation of ZeRO Stage 3.

**The core idea** is to shard all components (including parameters). It follows ZeRO Stage 2's incremental communication-computation strategy and avoids storing enormous gradient vectors. When it traverses the computation graph (including forward and backward propagation), it sends and requests parameters on demand. The key is to minimize overhead as much as possible.

FSDP's most impressive feature is that it achieves this with relatively **low overhead**.

<img src="/images/chapter8/chapter8-8-8-14-fsdp-c4505d.webp" width="800" alt="8-14-FSDP principle">

The figure above shows the **overhead control** principle. We combine model weights dynamically through All-Gather operations. For each layer, no single GPU holds **all parameters**. Conventional approaches let GPU0 execute forward propagation directly. Here, suppose GPU0 holds only the bottom-layer parameters. After that layer's computation completes, it pauses and **requests parameters** from all other worker nodes. At this point it executes an All-Gather operation (the all-gather step labeled in the figure). It gathers all parameters and obtains the data needed for forward propagation. Then it continues forward computation for the layers it lacked. After completion, it releases the weight data immediately. Then it All-Gathers the next layer's parameters, executes forward propagation, and releases the weights. The cycle repeats. But activations must be retained. So activation memory grows continuously, and that eventually becomes a problem.

If we ignore activations for now, this pattern is ideal. Load single-layer parameters, execute forward propagation, release immediately. Memory overhead is very low. After forward propagation completes, backward propagation follows the same logic. Each time it computes backward in the neural network, it All-Gathers the needed parameters. It updates computed gradients via Reduce-Scatter. Then it releases the weights. In the end we can release both unneeded gradient data and parameters, and obtain a fully updated model.

Three core operations matter here: **two All-Gathers and one Reduce-Scatter**. They essentially complete model synchronization after the gradient update. Conceptually, this is one more operation than ZeRO Stage 2, but it does bring more overhead. Total communication cost is now higher. Before, communication volume was 2× the parameter count, which was almost zero-cost. Now it reaches 3× the parameter count, plus additional overhead from communication waiting.

FSDP's most delicate aspect is its unexpectedly low overhead. It continuously requests and transfers parameters. You can expect severe latency from that. But through the core design of overlapping communication and computation, the GPU works continuously while it communicates in the background. This is similar to a prefetch mechanism. When data is needed, it is already transferred and ready.

<img src="/images/chapter8/chapter8-8-8-15-fsdp-7570a8.webp" width="800" alt="8-15-FSDP actual operation">

As shown above: $(W_1 \cdot W_0 + W_2 \cdot W_0) x$ (assume the input is y). When FSDP runs, we get the communication-computation flow in the figure. **First, the CPU dispatches instructions**. It asks the GPU's communication unit to fetch parameters while it instructs the GPU to execute matrix multiplication. The CPU runs ahead of the GPU.

Now observe the communication and computation timing on the device. When it computes layer 1, the communication unit has already **prefetched** layer 2 parameters. When it computes layer 2, the communication unit has **prefetched** layer 3 parameters. This forms a **pipeline operation**. This design hides communication almost completely. The theory needs **3× communication volume**, but the actual efficiency loss is only **10%-20%**.

At the very beginning, every device must hold layer 0's weights, $W_0$ here. So we execute the all-gather 0 operation and wait for its completion. Once it completes, we can perform forward computation steps on W0, such as computing $x$ times $W_0$. At this moment, the all-gather 1 operation starts right when all-gather 0 ends. So while the matrix multiplication runs, we already start to load the next set of needed parameters. Communication speed is relatively slow, so there are some gaps. But the final completion time is **much faster** than the initial load. Now we can execute forward computation 1 (FWD1). In the background, we already load the second set of parameters. The yellow blocks here indicate that we release parameters related to forward computation 1. Another important point: $W_0$ is reused twice, so no re-communication is needed.

This process is very rapid. Before we need them, forward computation 2's required parameters are already **preloaded and completed**. There is no **idle period** here. Then we release the second set of parameters. At this point the complete forward propagation process ends. We can see the gaps here are relatively small. We completed a large number of loading operations before actual computation occurred. Through this preload weight request queue mechanism, we avoid a large amount of communication overhead. When forward computation 2 completes, forward propagation is entirely finished. We can release the second set of weights and begin backward propagation. The all-gather 2 operation needed for backward propagation was already completed long ago. So we can immediately start backward computation 2 and backward computation 0, with weight 0 already stored and ready.

The backward propagation phase shows higher overhead, because it needs operations like Reduce-Scatter and All-Gather. We adopt an extreme sharding strategy. Recall the earlier diagram: we fully shard parameters, gradients, and optimizer states. Even so, the total bandwidth needed is **3× rather than 2×**. That is not bad. The actual **gaps** are not severe. Communication resources are almost fully used, and computation stall time is very short. So we use available resources very efficiently.

**Where preloaded weights are stored**: GPU memory is full, so where do the preloaded weights go? We need a buffer to store them. Reading current-layer weights incurs some overhead. Another important factor: we did not discuss activations at all, and that portion occupies a large space. The entire model's activation collection needs to persist continuously.

Data parallelism's communication cost: 2× the parameter count.

#### ZeRO Analysis

**ZeRO**'s approach is how people **efficiently implement distributed data parallelism**. Stage 1 has **zero cost**. It adopts the same communication pattern as naive data parallelism but can also shard optimizer states. **ZeRO Stage 2**'s communication parameter count is **twice the original**, so total bandwidth consumption is the same. But **gradually releasing gradients during backward propagation brings additional overhead**. **ZeRO Stage 3** is more complex. Its program communication cost reaches 3×, but its actual performance is good. The earlier diagrams do show some overhead, but cleverly designed communication patterns give quite ideal results. So people use this type of data parallelism even with slower network connections. Another advantage of this method: data parallelism has almost no special architecture requirements. All details are highly abstracted. That also explains why FSDP is so popular. You write a wrapper to parallelize any neural network, without a deep understanding of the architecture's specific operational mechanisms.

<img src="/images/chapter8/chapter8-8-8-16-zero-eb820e.png" width="800" alt="8-16-ZeRO actual performance">

Here are some concrete cases. We can see the maximum model size on an 8×A100 80GB node. The baseline barely fits a 6B parameter model. ZeRO Stage 3 fits approximately a 50B parameter model. Intelligent memory optimization techniques like FSDP give a clear capability improvement for hosting larger models.

<img src="/images/chapter8/chapter8-8-8-17-a962c5.webp" width="800" alt="8-17-batch size diminishing returns">

Finally, the key to data parallelism: **batch size** is the core limiting factor. Each machine processes at most one sample instance, so the data parallelism degree cannot exceed the batch size. When the batch size reaches its upper limit, data parallelism cannot scale further. When the batch size **exceeds a certain critical point**, optimization returns show clear diminishing returns. Many papers cover this topic. OpenAI has an excellent paper on critical batch size. Their basic point: beyond a certain critical point, each training sample's contribution to optimization shows steep diminishing returns. Think of it this way. Below a certain batch size, gradient noise is large, so **reducing noise is very beneficial**. But at a certain point, the limiting factor becomes the **gradient update count rather than variance reduction**. So pure data parallelism cannot achieve arbitrary-scale parallelization. **Batch size** is a very important resource. We have a fixed maximum batch size ceiling, but we can allocate its usage in different ways. Other parallelization types also benefit from larger batch sizes. We must reasonably allocate batch size at specific stages. Data parallelism still has **inherent limitations**. ZeRO Stage 1 and 2 cannot scale memory. Stage 3 is theoretically good but **runs slowly**. More importantly, it cannot reduce **activation memory**.

The most ideal scenario is to partition the model into **independent parts**, so activation memory decreases accordingly. Therefore, we need **better model partitioning strategies** to fit ultra-large-scale models into GPU memory. This brings us to **Model Parallelism**. Our goal: expand memory capacity while keeping batch size unchanged, and find new dimensions that do not need large batches. The specific implementation distributes parameters across multiple GPUs. This is somewhat similar to ZeRO-3, but instead of passing parameters, we pass activations. This creates critical differences, because activations are sometimes much smaller than parameters. That is very favorable for us.

#### **Fundamental Limitation of Data Parallelism: Critical Batch Size**
Data parallelism consumes a key resource: the **global batch size**. If the global batch size is 8, the data parallelism degree can reach 8 at most, and cannot scale further.

Even if we increase batch size by force, the **Critical Batch Size** limitation exists. When the batch size exceeds a certain threshold, each new sample's optimization contribution drops sharply. At this point, the model performance constraint shifts from gradient noise to gradient update steps. Continuing to increase the batch size is not the same as adding more SGD steps.

Therefore, batch size is a **finite resource that several parallel strategies must share**. It cannot be allocated to data parallelism without limit.

---

### 8.2.2 Model Parallelism

The core idea of model parallelism is distributing parameters across multiple GPUs. This is similar to ZeRO-3, but what it communicates is activations rather than parameters.

We introduce two types of model parallelism. **Pipeline Parallelism** is conceptually simple but complex to implement. **Tensor Parallelism** is conceptually more subtle, but more elegant in implementation, and more widely applied. They correspond to **two different model partitioning approaches**.

#### 1. Pipeline Parallelism

<img src="/images/chapter8/chapter8-8-8-18-071a40.png" width="800" alt="8-18-layer-wise parallelism">

**Pipeline Parallelism** is perhaps the most intuitive way to partition neural networks. Deep neural networks consist of many layers, so it is natural to think of **cutting along layer boundaries**. Each GPU handles a subset of layers, and communication passes activations. In this case, each layer is exclusive to one GPU. GPUs forward-pass activations to each other, and during backward propagation gradients pass back from GPU 3 toward GPU 0. This method appears perfect, but most GPUs spend most of their time **idle**, at very **low** utilization. The reason: computation is layer-by-layer. The later layers' GPUs wait until the previous layer's activations are computed.

<img src="/images/chapter8/chapter8-8-8-19-3cb872.webp" width="800" alt="8-19-layer-wise parallelism problem">

Suppose each layer has forward computation and processes only a single sample. The timeline diagram shows this scene. Different rows represent different layers (different GPUs), and the horizontal axis is time. The leftmost computes **layer 1** first. Activations propagate to **layer 2, then GPU 2 begins working**, and so on. By the time backward propagation starts, there is an enormous "bubble". That blank period has no computation, and GPU effective working time is only 1/n. So this is the worst possible parallel method. It adds 4 GPUs, but the throughput is comparable to a single GPU.

<img src="/images/chapter8/chapter8-8-8-20-132d2c.webp" width="800" alt="8-20-pipeline architecture">

Therefore, we can adopt a more clever approach: build a pipeline architecture. Instead of splitting tasks by layer only, **create task sequences that each GPU processes in order**. Suppose we now have micro-batches, and each machine processes four samples. After the first data point's processing completes, we send its activations to the second GPU at once. Then we begin processing the second data point. This overlaps communication and computation. While the first GPU continues working, the second GPU can also begin working. By increasing the batch size, we shrink the idle periods (bubbles) in the pipeline. That also explains why we called batch size a resource. During pipeline parallelism with a fixed batch size, we can use it to shrink pipeline bubbles, or for data parallelism. A single batch size can be partitioned in multiple ways. Micro-batch size does control bubble duration. Specifically, the ratio of system overhead to effective computation equals (pipeline stage count)^(-1) divided by the micro-batch count. When the batch size is sufficiently large, pipeline parallelism can operate efficiently. But batch size has an upper limit, and we cannot expand it without limit.

Pipeline Parallelism (PP) is typically lower in parallel efficiency than DP and TP. For example, inter-stage dependencies create "bubbles" that reduce device utilization. But PP is still widely adopted in practical systems. The main reason is its trade-off between memory and communication:

- **In terms of memory**, PP partitions the model by layer across different devices. Each device stores only its own stage's parameters and activations, which reduces per-device memory pressure. This complements parameter sharding methods like DeepSpeed ZeRO. ZeRO mainly shards parameters and optimizer states, while PP reduces activation storage requirements through structural partitioning.
- **In communication patterns**, PP performs only point-to-point partial activation transfers between adjacent stages. It avoids the large-scale All-Reduce global synchronization communication that DP and TP use. Therefore, in cross-node or even cross-card scenarios with constrained global communication bandwidth or high latency, PP often scales better.

For TPUs (like Google TPU v4) with high-bandwidth ring or mesh interconnects, All-Reduce becomes more efficient in large clusters. Cross-device communication also becomes more efficient. So DP and TP scale efficiently in practice. But parallel strategy selection depends on more than model scale and memory constraints. Communication overhead (bandwidth and latency) also influences it strongly. **People use PP to partition models when a single device or tensor parallelism cannot hold the model. Its communication pattern is point-to-point transfers between adjacent stages. It is relatively insensitive to network topology (it applies to both TPU and GPU architectures).**

>In large-scale training systems like TPU and GPU clusters, GPU cluster interconnect bandwidth is typically lower than TPU Pods. Even so, PP is usually adopted as a supplementary method, combined with DP and TP. *For example, within nodes, high-speed interconnects primarily execute TP, while between nodes, PP reduces cross-node global communication overhead. This balances memory, communication, and parallel efficiency*. In contrast, PP partitions the model by layer into multiple stages and executes in a pipelined manner. Sequential dependencies between stages limit overall parallelism. The "bubble" phenomenon is the manifestation of these stage dependencies during execution.

<img src="/images/chapter8/chapter8-8-8-21-72c02d.webp" width="800" alt="8-21-batch size and utilization relationship">

The figure above is an example from an NVIDIA paper. When the batch size is 8, per-GPU utilization **drops sharply** as the number of pipeline-parallel devices increases. When the batch size reaches 128, even relatively large-scale pipeline parallelism keeps high utilization. This shows that **batch size is essential for hiding bubble duration**.

We can also adopt more advanced pipeline scheduling strategies. Subdivide the computation graph into **finer-grained stages**. Assign **different sublayers to different devices**. Execute **different computations at different time periods**. This achieves better **pipeline interleaving**.

##### **Zero-Bubble Pipeline Principle**

**Zero-bubble pipeline technology** is particularly important. DeepSpeed calls it **dual pipeline**. Its core technique: during backward propagation gradient computation, **decompose it into two components**. One component backpropagates activations along residual connections, which computes derivatives with respect to activations. The other computes weight gradients.

**1F1B Scheduling Strategy (One Forward, One Backward)**

<img src="/images/chapter8/chapter8-8-8-22-67716c.webp" width="800" alt="8-22-other pipeline strategies">

1F1B is one of the most classic scheduling strategies in pipeline parallelism. NVIDIA proposed it in Megatron-LM. 1F1B addresses two fatal flaws of naive pipeline parallelism (like GPipe). The first is **activation memory growing linearly with micro-batch count**. The second is **excessive pipeline bubbles**.

In GPipe scheduling, a device must first complete all micro-batches' forward propagation before it begins backward propagation. This brings two serious problems.

Backward propagation needs intermediate activations from forward computation. Backward starts only after all forwards complete, so all micro-batches' activations must stay in memory. With $M$ micro-batches, activation memory is $M$× that of a single micro-batch. When batches are large, memory overflows directly. This is a **memory explosion**. Meanwhile, during the **forward phase**, only downstream devices work while upstream waits, and the reverse holds during the backward phase. Device utilization is very low.

**1F1B's core idea** is to change the execution order, alternating forward and backward computation. Its key insight: **the earlier backward propagation starts, the earlier its needed forward activations are released**. This compresses both memory footprint and bubble time.

**Three-Phase Execution Process**

Assume $P$ pipeline stages (devices) and $M$ total micro-batches. Take device $i$ (0-indexed) as an example:

1.  **Warmup Phase**
    The device performs several consecutive forward computations to "fill" the pipeline with micro-batches. Device $i$ performs $(P - i - 1)$ forwards first. For example, the last device ($i = P-1$) has no warmup and enters steady state directly. The first device ($i = 0$) needs $P-1$ warmup forwards.

2.  **Steady Phase**
    After reaching stability, the device enters a steady rhythm. It does **"do one forward, immediately followed by one backward."** Each time a new micro-batch's forward completes, the device takes one cached forward result. It uses that result for backward computation. So each new activation produced consumes one old activation and releases its memory. **The number of activations on the device stays constant**, and no longer grows with $M$. This solves GPipe's memory explosion problem.

3.  **Cooldown Phase**
    After all forward tasks complete, the device executes only remaining backward propagation until the pipeline empties.

**Memory Savings Effect**

In GPipe, each device stores $M$ micro-batches' activations. In 1F1B, the number of micro-batches alive on the device is only $(P - i)$, independent of the total micro-batch count $M$. When $M$ is large, memory savings are very significant.

**Bubbles Compressed but Still Exist**

1F1B compresses bubbles from GPipe's "entire forward phase + entire backward phase" into fixed small bubbles. These bubbles sit at the pipeline's beginning and end. But forward and backward computation times are typically asymmetric (forward time is usually shorter than backward). The fixed alternating rhythm cannot remove the bubbles completely. This is the direction that **zero-bubble technology** continues to optimize. It splits backward into B (gradient propagation) and W (weight gradient computation), and deferrable W computations fill the residual bubbles.

##### Going Further

Traditional pipeline scheduling, even with 1F1B, still has bubbles. A further approach splits backward propagation into two parts:

**B (Backward)**: Compute the derivative of the loss with respect to activations. Propagate toward lower layers along the computation graph. This step has strict sequential dependencies and must execute in order.
**W (Weight gradient)**: Compute gradients of current-layer weights. This is leaf-node computation with no downstream dependencies. It **can be done at any time**.
Therefore, we can **quickly complete all B computations** while deferring W computations to idle periods where bubbles appear. Through this fine-grained scheduling, pipeline bubbles can be almost completely filled, for near-zero idle utilization. DeepSpeed's "dual pipeline" is based on this idea, but its implementation is extremely complex.

<img src="/images/chapter8/chapter8-8-8-23-51f639.webp" width="800" alt="8-23-zero-bubble pipeline technology">

The core idea starts from an optimized **1F-1B pipeline** (see Figure 2's 1F1B pipeline scheduling in the figure above). Then it decomposes into two parts. This allows W computations at positions where computation bubbles appear (those white idle regions). Through **precise analysis of sequential dependencies**, we achieve efficient utilization of GPU compute resources.

Look at **Figure 1: MLP Computation** in the bottom left of the figure above. In this diagram, you see the forward propagation process (first example, F). This is a simple MLP unit. We first do weight multiplication, then nonlinear transformation, and finally output the nonlinear transformation result. This is the most basic unit in an MLP. Now look at (second example, B) backward propagation. We get a derivative input with respect to the loss function. Then we compute how this derivative changes input x. This is equivalent to computing derivatives with respect to activations here. While we compute these derivatives, we can use them to calculate the gradients needed for weight updates.

But the key is the rightmost part (W), the step that computes gradients for weights. It can be done at any time because it has no dependencies. Therefore, we can reschedule this computation to any position in the computation graph. In specific operations, you can apply standard pipeline parallelism to parts with sequential dependencies. Any computation solely used for updating parameters can be rescheduled to arbitrary positions. So, once you understand what **F, B, W** mean, you can see the right-side portion.

Recently I heard an interesting anecdote. At a certain frontier lab that trains LLMs, only two people on the team understood the infrastructure for pipeline parallelism. After one person left, the entire training infrastructure had only one core person supporting it. Such situations do exist. Although it looks simple here, pipeline parallelism is very, very complex at the infrastructure level.

#### 2. Tensor Parallelism

Compared to pipeline parallelism, tensor parallelism is much simpler. Many frameworks can implement it. Even teams that train ultra-large-scale models rely mainly on this type of model parallelism.

Most of our operations are **matrix multiplications**. In large models, the vast majority of computation and parameters come from **matrix operations**. Therefore, if we can parallelize matrix multiplication, the results will be very good. The idea of tensor parallelism is to **decompose large matrix multiplications into several sub-matrices that can be computed in parallel**.

<img src="/images/chapter8/chapter8-8-8-24-b082e9.png" width="800" alt="8-24-matrix multiplication partitioning example">

For example, take the matrix multiplication $X \cdot A = Y$ at the top. I can split both $X$ and $A$ into two halves, compute sub-matrix products separately, then sum the results. Conceptually, pipeline parallelism partitions along the **network depth (layer dimension)**. Tensor parallelism partitions along the width dimension of matrix multiplication. So we decompose matrices into sub-matrices and perform partial summation.

<img src="/images/chapter8/chapter8-8-8-25-mlp-dd97d0.webp" width="800" alt="8-25-MLP example">

Above is an example in an MLP. Each GPU handles different sub-matrices of the large MLP matrix multiplication, then synchronizes activations via collective communication when needed.

The specific operation: above is an MLP structure. The upper and lower halves represent two different paths for **partitioning the matrix**. We need to compute $Y = GeLU(X \cdot A)$, partitioning matrix $A$ into $A_1$ and $A_2$. On the right, we need to compute $dropout(Y \cdot B)$, ultimately returning result $Z$. So we similarly partition matrix $B$.

In the left diagram, during forward propagation, input $X$ is replicated twice. Each GPU receives **identical** input data, and computes with $A_1$ and $A_2$ respectively. Matrix row dimensions are the same, so computation proceeds normally. Through $X \cdot A_1$ and $X \cdot A_2$, we get activations $Y_1$ and $Y_2$. These activations are input to $B_1$ and $B_2$, and finally **summed via All-Reduce**. This is exactly the schematic shown earlier: replicate data, execute All-Reduce, and obtain result $Z$. During backward propagation, as gradients propagate backward, the operation order reverses. Gradient $g$ maintains an identity relationship, so derivatives on both sides need replication, and backward operations execute throughout. At point $f$, an **All-Reduce** operation is needed, because both paths contribute derivatives that need re-aggregation.

The f and g here are **synchronization points**. **Forward propagation executes one All-Reduce, and backward propagation executes one All-Reduce**, just at different positions in the computation graph. From this example, we see that for any matrix multiplication operation, we can achieve cross-device parallel computation through matrix partitioning.

In tensor parallelism's forward and backward propagation, there are two key synchronization points f and g. They have a dual relationship:
**Forward propagation**: f is identity (directly copy input), g is All-Reduce (sum and aggregate each part's computation results).
**Backward propagation**: g becomes identity (gradient directly passes back), f becomes All-Reduce (sum local gradients from different devices).
Understanding this duality is key to correctly implementing tensor parallelism. It determines the specific position of All-Reduce operations in the computation graph.

<img src="/images/chapter8/chapter8-8-8-26-1fffa5.png" width="800" alt="8-26-tensor parallelism conditions">

**But note** that the **cost** of this method is relatively high, because every layer has a **synchronization** process. In a single forward-backward pass, we transmit twice the residual activation data volume. Therefore, this simple and direct tensor parallelism approach needs **high-speed interconnect devices**.

A rule of thumb: tensor parallelism is typically applied within a single node. For example, NVIDIA device boxes have 8 GPUs interconnected via high-speed links for fast communication. Using **high-bandwidth-demand** tensor parallelism schemes among these 8 devices is a reasonable choice. Tensor parallelism is typically deployed across 8 GPUs in a single machine, which minimizes performance loss. Hugging Face's parallelization tutorial example (figure above) shows that **as tensor parallelism degree increases, throughput progressively drops**. At 8 GPUs, there is roughly 10%-12% performance loss, still acceptable. Expanding to 16 devices causes a startling **42% performance degradation**. At 32 devices, throughput **drops another 65%**. The visualized data shows that tensor parallelism reaches its optimal balance point at 8 GPUs, set by hardware interconnect characteristics.

Compared to pipeline parallelism, tensor parallelism **does not need to handle the pipeline bubble issues mentioned earlier**. We do not need to **consume larger batch sizes to reduce bubbles**. The complexity of applying tensor parallelism is also relatively low. What we truly need to understand is where large matrix multiplications are. We also need to know whether they can be split and placed on different devices. Forward and backward operations stay the same.

The **disadvantage** is much higher communication overhead. In pipeline parallelism, each micro-batch has point-to-point communication of batch_size × sequence_length × residual_dimension. In tensor parallelism, each layer has 8× communication volume, plus All-Reduce communication. The communication volume to process can be very large. So we have a rule of thumb: tensor parallelism is used in **low-latency, high-bandwidth interconnect** scenarios. Depending on the machine type, in practice we see 2 to 16-way tensor parallelism.

We can also use both parallel strategies at the same time. In large-scale operations, **tensor parallelism** is often used, with **pipeline parallelism** typically used on top of that. The only example I know that uses only pipeline parallelism without tensor parallelism is DeepSeek V3. Suppose you have five different machines. Perhaps the first 20% of parameters are distributed within one machine's scope using tensor parallelism. Then pipeline parallelism moves to the second machine for the next step. In general, we use **tensor parallelism within machines** and **combine data and pipeline parallelism between machines**. Fundamentally, we use **pipeline parallelism** because the **model cannot completely fit in memory**. If the entire model fits in memory, we only need **data parallelism plus tensor parallelism**, or even just data parallelism.

#### 3. Expert Parallelism

##### Comparison with Tensor Parallelism

Expert Parallelism is conceptually similar to tensor parallelism. Both split MLPs across multiple devices and thus incur communication costs. But they have fundamental differences.

First is **partitioning granularity**. Tensor parallelism splits a single matrix multiplication across different devices. Matrices get smaller and smaller, which easily leads to GPU utilization degradation. Expert Parallelism keeps each expert's MLP intact. Matrix multiplication dimensions stay unchanged, which gives higher computational efficiency.

Second is **routing differences**. MoE layers route tokens to different experts. Using Expert Parallelism can route tokens directly to experts on target devices. This is far more natural than moving dense large activation matrices in tensor parallelism. It also makes it easier to skip unnecessary computation or overhead.

For this reason, **NVIDIA Megatron's official parallelism guide explicitly recommends: between EP and TP, prioritize Expert Parallelism (EP over TP).**

##### Communication Patterns

Expert Parallelism's communication pattern is **All-to-All**. Each MLP layer distributes tokens to experts on different devices based on routing results, and after computation sends results back. The entire process is extremely latency-sensitive, because all devices must wait for tokens to arrive before they begin computation.

This brings enormous engineering complexity. The industry developed specialized low-level communication libraries for it:

**DeepSeek DPP**: DeepSeek's expert-parallel routing and distribution library, developed for V3. It reaches deep into low-level GPU network primitives. It even uses **undocumented PTX instructions** (GPU machine code) to accelerate communication further, squeezing out every last bit of performance.
**NVIDIA Hybrid EP**: A similar low-level library developed by NVIDIA. It achieves efficient expert-parallel distribution at the hardware level.

##### DP and EP Replica Constraints

When combining Data Parallelism with Expert Parallelism, there is a constraint to note. Many older libraries use a naive approach: make data-parallel replicas completely overlap with expert-parallel shards. For example, with DP degree 8, place 8 experts on these 8 replicas respectively. Data is also sharded and routed across these 8 replicas. This is natural to do, but it **limits the maximum scale of Expert Parallelism**. It also constrains how DP and TP interact. Modern approaches often need more flexible decoupled designs.

##### Decoupled Parallelism for Attention and MLP
MoE replaces only MLP layers. Attention layers remain dense computation. This creates a contradiction. Attention needs a relatively high tensor parallelism degree to partition large matrices. But if MoE layers use high TP and high EP at the same time, matrices get extremely fragmented. This causes utilization collapse.

Therefore, in recent years, **decoupling strategies** have emerged. They configure different tensor parallelism degrees for attention layers and MoE layers. For example, attention layers keep relatively high TP, while MoE layers adopt lower TP or no TP at all (EP-dominant). This design is more complex, but it achieves an optimal balance among attention, MoE, and data parallelism. It is already applied in actual frontier models.

#### 4. Sequence Parallelism

<img src="/images/chapter8/chapter8-8-8-27-2caf1e.webp" width="800" alt="8-27-memory summary">

**Memory is a very important part of parallelization**. When we **train large models**, **activations** occupy a large portion of memory usage. In standard forward-backward passes, memory usage is very dynamic. The figure above shows that during training, memory always has **static parameters**, and this portion does not change. At iteration zero, there are no optimizer states yet, so that portion of memory usage does not exist. But during forward and backward passes, activation memory grows gradually, because activations accumulate. When the **backward pass begins**, activation memory decreases, because activations are used and released while gradients accumulate. So **gradient memory usage rises**. The **peak** occurs at a certain stage during the backward pass. At that stage, **not all activations are released while gradients are still accumulating**.

The meaning of this diagram: we considered all other parts. We considered **parameters**, **optimizer states**, and gradients. But we did not **deeply consider activations**.

<img src="/images/chapter8/chapter8-8-8-28-6d95d0.webp" width="800" alt="8-28-activation memory usage">

Tensor and pipeline parallelism can linearly reduce most things. But they **cannot reduce all activation memory usage**. The figure above comes from an NVIDIA paper about reducing activation memory. A very interesting point: reading left to right, models get larger and larger. With aggressive parallelization strategies, **parameter and optimizer state memory can stay constant**. But activation memory grows **continuously**, because certain portions **cannot reach complete parallelization**. No matter how many devices we add, the growth of activation memory on each device cannot be eliminated.

But with more clever methods (like recomputation, covered in the previous two chapters), activation memory can stay at lower levels. This is **essential for parallelizing certain ultra-large models**.

**We can compute per-layer activation memory using this convenient formula**:

$$ \text{Activations memory per layer} = sbh \left(34 + 5 \frac{as}{h}\right) $$

The $5 \frac{as}{h}$ term comes from quadratic attention terms including dropout.
As with FlashAttention, we can ignore this term through recomputation.

**Where**:
$a$ | number of attention heads
$b$ | micro-batch size
$h$ | hidden dimension size
$L$ | number of Transformer layers
$p$ | pipeline parallel size
$s$ | sequence length
$t$ | tensor parallel size
$v$ | vocabulary size

**Communication Duality of Sequence Parallelism**

Sequence parallelism shards activations of lightweight operations like LayerNorm and Dropout along the sequence dimension. Its communication pattern is similar to FSDP, also a "fetch on demand" approach:
- **Forward propagation**: Use **All-Gather** to assemble sharded activations into complete data for computation.
- **Backward propagation**: Use **Reduce-Scatter** to distribute gradients back to each device.

Combining tensor parallelism with activation recomputation reduces per-layer activation memory to the theoretical lower bound. For example, use FlashAttention to eliminate softmax storage:

$$
\text{Activations memory} = \frac{34 \cdot s \cdot b \cdot h}{t}
$$

This is a practical reference value when you manually calculate whether a model fits on a GPU.

$sbh \cdot 34 + 5as/h$ looks mysterious, but it is quite regular. The left term $sbh$ comes from MLP and other pointwise operations (hence $sbh \times 34$), and it depends on residual stream size h. The right term is $as^2b$ (h cancels out). It corresponds to the memory requirements of quadratic terms like $softmax$ in the attention mechanism. With FlashAttention and recomputation techniques, the second term's memory drops sharply.

$$
\text{Activations memory per layer} = sbh \left(10 + \frac{24}{t} + 5\frac{as}{ht}\right)
$$

Assume full implementation of tensor parallelism (including MLP, KQ computation, and attention operations). Per-layer activation memory divided by device count t shows a significant effect, but an $sbh \cdot 10$ residual term remains. These correspond to non-matrix-multiplication components like LayerNorm, Dropout, attention input, and MLP. These operations grow continuously with model scale and are difficult to parallelize.

<img src="/images/chapter8/chapter8-8-8-29-e56296.webp" width="800" alt="8-29-sequence parallelism">

Finally, we handle the previously unparallelized simple pointwise operations. Take layer normalization as an example. Normalization at different positions in the sequence does not interfere with other positions. Suppose sequence length is 1024. We can partition it and have different devices handle layer normalization or Dropout operations. These pointwise operations can now be completely partitioned along the sequence dimension. But they need synchronization mechanisms to aggregate parallel computation results. Forward propagation uses All-Gather, and gradient backward propagation uses Reduce-Scatter. The two form a dual relationship. The specific flow: during layer normalization, scatter data then reaggregate to execute standard computation. During Dropout, scatter again to parallel components. During backward propagation, execute in reverse order.

<img src="/images/chapter8/chapter8-8-8-30-2-2a3559.webp" width="800" alt="8-30-sequence parallelism 2">

This approach, called **Sequence Parallelism**, is the final optimization for previously unparallelized components. Now integrate all modules. Start from complete no-parallelism. First use tensor parallelism to divide all non-pointwise operation memory by t. Then apply the sequence parallelism concept to divide remaining component memory again by t. This reaches full optimization. Then we can do activation recomputation (FlashAttention's trick) to eliminate the second term. The minimum memory you can easily achieve is the formula at the bottom: $sbh \cdot 34$ divided by t. Suppose you look at different formulas for Transformer arithmetic. You wonder how much activation memory is used, and you often see expressions like $sbh \cdot 34$. If there are t tensor-parallel units, divide by t. It is the minimum value you can easily obtain for that type of memory.

### 8.2.3 Other Parallel Strategies

<img src="/images/chapter8/chapter8-8-8-31-d02127.webp" width="800" alt="8-31-other parallel strategies">

**Context Parallelism or Ring Attention**: This is a method for **splitting computation and activation costs** when computing very large attention. It passes keys and values between different machines. Each machine **is responsible for different queries Q**. Keys and values transfer between machines in a ring fashion to compute **KQV inner products**.

Context parallelism addresses the challenge of ultra-long sequence training. It splits queries Q across **different devices**. Keys K and values V pass sequentially between devices in a ring fashion. Each device **computes only a portion of attention scores**. This avoids instantiating the complete attention matrix on any device.
This is in line with FlashAttention's tiled computation philosophy, and it is commonly used for long-context extension training. For example, Llama 3 during the long-context fine-tuning phase increased context parallelism degree from 1 to 16. It reduced data parallelism degree at the same time to free up memory.

We did tiling in FlashAttention. So we know attention can be computed online, tile by tile.

### 8.2.4 Summary

<img src="/images/chapter8/chapter8-8-8-32-440f66.webp" width="800" alt="8-32-parallel strategy summary">

A brief review of everything we discussed. **We have DDP in ZeRO-1, which is somewhat like naive data parallelism**. Each batch has some overhead, no memory scaling, and reasonable bandwidth characteristics. But it requires consuming batch size, so we need **large batch sizes for large data parallelism**.

There is also **FSDP, which is a better version of ZeRO-1**. It achieves memory scaling, but it pays overhead between different layers. So it has higher communication cost and possibly synchronization barriers that cause low utilization.

FSDP's total communication reaches 3× the parameter count (one more All-Gather than DDP), but it can maintain near-single-card efficiency. The key is **communication-computation overlap**. The CPU scheduler pre-initiates All-Gather requests to prefetch the next layer's parameters. While the current layer computes, the next layer's data is already ready in the background. This multi-stream pipeline design hides the vast majority of communication latency beneath computation time. Actual performance loss is typically only 10%~20%.

Pipeline parallelism's advantage: we no longer depend on **batch size**, and we can achieve linear memory scaling. But we have another problem: it also consumes batch size, and it is very troublesome to set up and use. So if possible, many people prefer to avoid pipeline parallelism.

Tensor parallelism is very **expensive in terms of bandwidth and the amount of synchronization needed**. But it has one very nice property: **no effect on batch size**. So we can use this parallel strategy because it has no cost in terms of global batch size. We must balance limited resources: memory, bandwidth, and compute. Batch size is a **non-traditional and finite resource**.

<img src="/images/chapter8/chapter8-8-8-33-2a0f98.webp" width="800" alt="8-33-model and tensor parallelism">

The chart above shows that the key quantity is **batch size**. Based on the **ratio** of batch size to GPU count, different parallel strategies achieve **optimal effectiveness**. They compute communication volume and computation volume for each model type through specific formulas. This chart is generated from simplified formulas. We can clearly see that when **batch size is too small and GPU count too high**, system efficiency is low. A communication bottleneck limits it. This is the lower portion of the chart, where most time goes to communication. As batch size gradually increases, combining FSDP (ZeRO Stage 3) with tensor parallelism (MP) reaches a compute-bound state. At this point, compute units no longer **waste floating-point capability waiting for communication**. When batch size is sufficiently large, **pure data parallelism** alone suffices. Pure FSDP makes compute time significantly higher than communication time. This diagram illustrates the value of hybrid parallel strategies. It shows when to use hybridization, and why batch size belongs in the resource category.

<img src="/images/chapter8/chapter8-8-8-34-3d-898e34.webp" width="800" alt="8-34-3D parallelism">

When we integrate all parallel dimensions, we form a **3D or 4D parallel scheme** (5D parallel concepts emerged recently). Although the specific meaning of the fifth dimension still needs verification, existing dimension combinations already form practical rules of thumb. The primary principle: **make sure that memory can hold the model and activations**, because this is the prerequisite for training. When single-machine memory is insufficient, first adopt **tensor parallelism**. Within the range of single-machine GPU count, this is the most efficient scheme. Then adopt **ZeRO-3 or pipeline parallelism** across machines, based on pipeline parallelism applicability and bandwidth constraints. Continue until the model is fully loaded into memory.

Before GPU resources are exhausted, all remaining scaling occurs through data parallelism. This method adapts to low-bandwidth environments and is simple to implement. If batch size is small, gradient accumulation techniques can achieve effectively large batch processing. This improves communication efficiency, because it reduces inter-machine synchronization frequency. This methodology keeps model training at reasonable efficiency.

**To illustrate concretely, let us show a few typical cases**

<img src="/images/chapter8/chapter8-8-8-35-narayanan-fd25db.webp" width="800" alt="8-35-Narayanan paper">

This is visual evidence from a 2021 paper with extensive ablation experiments. It also includes practical data from some models from last year. This model training table spans 1.7B to 1T parameters. All approaches reached **40%-52% of theoretical peak floating-point utilization**.

<img src="/images/chapter8/chapter8-8-8-36-3d-ea2f43.webp" width="800" alt="8-36-3D parallelism benefits">

We can clearly see that tensor parallelism starts at 1, gradually increases to 8, then caps. Pipeline parallelism starts at 1 and increases gradually only as the model expands. Data parallelism scale starts at maximum and progressively decreases, because increasing pipeline parallelism consumes batch capacity. So if we use GPUs for pipeline parallelism, we cannot achieve such large batch sizes. Carefully designed **3D parallel strategies bring linear growth in aggregate floating-point operations**.

<img src="/images/chapter8/chapter8-8-8-37-ee2dd1.webp" width="800" alt="8-37-tensor parallelism optimal solution">

Through a finely tuned 3D parallel configuration, each GPU maintains very stable actual compute performance. This means adding GPUs achieves linear scaling of total throughput. Tensor parallelism set to **8 is typically the optimal solution**. Shown here is the correspondence between pipeline parallelism scale and tensor parallelism scale. When tensor parallelism is set to 8, a batch size of 128 gives the best results. Even with smaller batch sizes, **keeping the tensor parallelism dimension at 8 remains the optimal choice**.

<img src="/images/chapter8/chapter8-8-8-38-0bb213.webp" width="800" alt="8-38-activation recomputation">

**Activation recomputation technology supports larger batch sizes**. Larger batches in turn help hide pipeline parallelism overhead. So activation recomputation increases computation, but its benefits offset the costs. We witnessed this phenomenon in FlashAttention. Next, let us discuss practical approaches from recent LLMs.

Multiple papers reveal commonly used parallelization strategies in industry:
**OLMo and Dolma papers** describe using Fully Sharded Data Parallelism (FSDP) for their 7B parameter model. **DeepSeek's initial paper** uses ZeRO Stage 1 with tensor, sequence, and pipeline parallelism, exactly the basic scheme introduced earlier. The V3 version is slightly different. It adopts 16-way pipeline parallelism + 64-way expert parallelism. That is essentially a tensor parallelism variant. Its data parallelism uses ZeRO Stage 1. Another domestic model, Yi, again uses ZeRO Stage 1 with tensor/pipeline parallelism. Yi-lightning, a MoE model, replaces tensor parallelism with expert parallelism.

**Small-batch initial phase training** ensures stability and can also be ignored. By analyzing their parallel strategy design logic, you find it fully confirms our discussion. The order is **sorted by bandwidth requirements: TP -> CP -> Pipeline Parallelism -> DP**. Data parallelism comes last because it tolerates higher network latency and supports asynchronous fetching of sharded model parameters. They use this strategy suite to train certain top-tier models.

An interesting anecdote about Llama 3: during ultra-large-scale training, **GPU failures are frequent**. 148 training interruptions were caused by faulty GPUs, accounting for 30% of total interruptions. There were also 32 other types of unexpected situations like emergency machine maintenance. When training such enormous models, besides algorithm design, we also need to **build fault-tolerant architectures** to handle these challenges. But what is truly worrisome is not visible model failures. It is **silent data corruption**. GPUs can output garbage data without any warning, which destroys the entire training run.

In ultra-large-scale training, GPU hardware failures are the norm. According to Meta's report, during Llama 3 405B training, 148 GPU failures occurred, accounting for 30% of total interruptions. A more hidden threat is Silent Data Corruption. GPUs can output incorrect results without any error reporting, which damages the training process. So training systems must be fast at parallelism. They must also build in redundant fault tolerance and automatic recovery mechanisms. This is a major challenge at the distributed systems level.

Gemma 2 is also a typical TPU case. They adopt ZeRO Stage 3, which is close to FSDP, combining model parallelism with data parallelism. The TPU architecture allows greater degrees of model parallelism.

Overall, to achieve ultra-large-scale scaling, multi-GPU multi-node parallel schemes are essential. There is no single catch-all solution. We must combine three parallel approaches and use their respective strengths. In practice, simple and interpretable rules of thumb guide parallel strategy implementation.

**Parallel Configurations in Actual Training Cases**

| Model | Parallel Strategy Combination | Details |
|------|-------------|----------|
| **DeepSeek V1** | ZeRO-1 + TP + SP + PP | Standard dense model strategy |
| **DeepSeek V3** | ZeRO-1 + 16 PP + 64 EP | Large-scale EP replacing TP, MoE model |
| **Yi (dense)** | ZeRO-1 + TP + PP | Classic triple combo |
| **Yi-lightning (MoE)** | EP replacing TP | Strategy adjustment after MoE conversion |
| **Llama 3 405B** | Pretrain: TP=8, CP=1, PP=16, DP=128 | Long-context phase: CP→16, DP reduced |
| **Mixtral 8×22B** | EP=8, PP=4, TP=4 | TP for decoupled attention layers |
| **Gemma 2 (TPU)** | FSDP + TP + SP, no PP | Uses TPU mesh bandwidth, no pipeline needed |
| **Qwen 3** | EP=32, PP=8, TP=2 | Following DeepSeek's high EP route |
| **OLMo 7B** | Pure FSDP | Small model only needs FSDP |
---

## 8.3 Multi-GPU Parallel Optimization and Distributed Training System Practice

### 8.3.1 Fundamental Building Blocks

<img src="/images/chapter8/chapter8-8-8-39-gpu-af2b05.png" width="800" alt="8-39-multi-GPU architecture diagram">

We explore parallelization across multiple GPUs. You must have an **architecture diagram** like the one above in mind. It has multiple **nodes**, which are essentially **computers**, each equipped with several **GPUs**, typically 8. Each GPU internally contains **multiple Streaming Multiprocessors** (SMs), where actual computation work happens. The **green portions** in the diagram represent memory and communication components. Each SM internally has a minimal L1 cache. GPUs have larger-capacity High Bandwidth Memory (HBM). There are also **interconnect links connecting different GPUs (those green lines)**.

The core idea: **computation must occur on the Arithmetic Logic Units (ALUs) inside SMs**. The computation process reads inputs and writes outputs. Typically, input and output data can be located relatively far away. Ideally it is in **L1 cache**, and in **HBM** it is suboptimal. In the multi-GPU/multi-node training we discuss now, **needed data can be located on other GPUs**. Therefore, the key is how to **design computation structures to avoid data transfer bottlenecks**.

The core goal: **maintain high arithmetic intensity** and **keep GPUs fully loaded**. Data transfer is typically much slower, so it is the primary bottleneck. We previously learned GPU-internal optimization techniques (like operator fusion and memory tiling). **Their core idea is avoiding direct HBM reads and writes**. Instead they **load data into L1 cache (or equivalently fast shared memory)** and complete computation in local registers. Then they carefully write back to HBM. **This time, we focus on cross-GPU and cross-node communication, including model parameter replication and sharding, and state optimization**. These implementation approaches **directly determine communication costs**.

**Fastest and smallest** is single-GPU **L1 cache**. **Next is single-GPU HBM**. Then intra-node **GPU-to-GPU NVLink**. Finally **NVSwitch** (all of this belongs to the NVIDIA ecosystem). This time, we focus on concretizing theoretical concepts through code implementation. We outlined various parallelization approaches above. We attempt to anchor these concepts through code for a deeper understanding of implementation principles.

The first part explores fundamental building blocks: collective communication operations, including NCCL and PyTorch implementation approaches, with benchmarking. The second part studies data parallelism, tensor parallelism, and pipeline parallelism in distributed training.

### 8.3.2 Collective Communication Primitives

Now we start with collective communication operations. These **primitives** are widely used in distributed programming. "Collective" means involving multiple nodes. These concepts are very old, and they trace back at least to 1980s parallel programming literature. Compared to managing point-to-point communication yourself, they provide a more elegant abstraction, and they are time-tested reliable primitives.

First, clarify terminology:

**World size is the total device count**. **Rank** only indicates device number (distinguish it from the rank concept in linear algebra). With four devices, ranks are 0, 1, 2, 3 respectively.

**Collective communication** operations include:

<img src="/images/chapter8/chapter8-8-8-40-6c3953.png" width="800" alt="8-40-broadcast mechanism">

**Broadcast** means distributing tensor t0 from a certain rank to all ranks.

<img src="/images/chapter8/chapter8-8-8-41-f73e86.png" width="800" alt="8-41-scatter">

**Scatter** is similar but sends four different values to different ranks respectively. So each rank receives different values, not the same value.

<img src="/images/chapter8/chapter8-8-8-42-gather.png" width="800" alt="8-42-Gather">

**Gather** is the inverse of scatter. Each rank has different values, then gather them onto one rank.

<img src="/images/chapter8/chapter8-8-8-43-reduce.png" width="800" alt="8-43-Reduce">

**Reduce** is similar to gather, except that it sums values instead of concatenating them.

<img src="/images/chapter8/chapter8-8-8-44-allgather.png" width="800" alt="8-44-AllGather">

**All-Gather** is the same as gather, except it is executed for all target ranks.

**Gather** only targets rank 0, rank 1, rank 2, or any single rank.

**All-Gather** is executed for all ranks.

<img src="/images/chapter8/chapter8-8-8-45-reduce-scatter.png" width="800" alt="8-45-reduce_scatter">

**Reduce-Scatter**, reusing the earlier diagram, is similar to reduce. It takes a set of different values. It sums them or performs other associative operations, then places the result on one rank.

<img src="/images/chapter8/chapter8-8-8-46-all-reduce.png" width="800" alt="8-46-all_reduce">

**All-Reduce** is equivalent to reduce plus All-Gather.

**Reduce** only means you perform some associative and commutative operation like sum, min, max, or average. **Broadcast and scatter** are the inverse of gather. And "all" means the target is all devices. Hopefully, this is review of the content.

## 8.4 Hardware Architecture and Communication Hierarchy

### 8.4.1 GPU Hardware Architecture

<img src="/images/chapter8/chapter8-8-8-47-gpu-b69872.webp" width="800" alt="8-47-typical GPU hardware architecture">

Start with hardware. Above is a **typical GPU hardware architecture**. In a home environment, a computer has a CPU, and on the node, GPUs communicate via the PCI-E bus. If communication between different nodes is needed, it goes through Ethernet. GPUs on the same node communicate via the PCI(e) bus (v7.0, 16 lanes => 242 GB/s). GPUs on different nodes communicate via Ethernet (~200 MB/s). If we buy GPUs for gaming or other purposes, this is what our environment looks like.

PCI-E data still must pass through the CPU. PCI-E was developed for connecting other devices like sound cards, SSDs, or hard drives. So it was not specifically designed for GPUs. It is a general-purpose device communication bus.

But this is not ideal, because there is **a lot of overhead**. For instance, when data transfers **from GPU to GPU**, it must pass through the **kernel**. It is copied to **buffers**, then transmitted via Ethernet. This introduces lots of overhead. Therefore, in modern scientific computing and deep learning, we connect GPUs directly. We do this when we connect several GPUs to execute tasks jointly.

<img src="/images/chapter8/chapter8-8-8-48-a639fd.webp" width="800" alt="8-48-modern data center">

In the **NVIDIA ecosystem, NVLink connects GPUs directly**, thereby **bypassing the CPU**. There is no need to go through the host kernel. Even across nodes, we can directly connect GPUs via NVSwitch. This bypasses Ethernet, because Ethernet was developed long ago and was clearly not designed for these applications. So NVSwitch and NVLink skip all of this and optimize directly for the **workload types we care about**.

If you look at the H100, each GPU has 18 fourth-generation NVLinks. This provides a total of 900 GB of bandwidth. It is certainly much faster than PCI-E and Ethernet. But consider the **cost of reading from SM to High Bandwidth Memory**. HBM memory bandwidth is 3.9 TB/s, which is still about 4× faster. With the new Blackwells launching, it will increase by another 2-3×.

### 8.4.2 NCCL

NVLink still needs to communicate with the CPU. Each GPU pair has NV18 connections, plus network card components. Network cards essentially provide PCI-E connections and CPU components.

NVIDIA spent a lot of time developing excellent software on top of their excellent hardware. They developed a collective communication library called **NCCL**. It converts the collective operations discussed earlier (for example, All-Reduce) into low-level data packets that transfer between GPUs. This library does a lot of work. It lets programmers operate at the level of "I need this tensor to appear on all machines." Then it handles the transfer for them.

A brief explanation of its operational principle: **When you configure and launch NCCL, it activates a set of devices. The system probes the hardware topology through communication, and optimizes transfer paths between GPUs**. When you call these collective communication operations, it launches CUDA kernels to send and receive data.

It is provided as a library. But NCCL's usage level is still somewhat low, since most of our work is in Python. Therefore, PyTorch provides the `torch.distributed` library, which offers simple interfaces for these collective operations. You can easily write All-Gather and other operations in PyTorch programs. Tensors then appear across all processes of different ranks automatically. It also supports multiple hardware backends. Especially remember that NCCL is for GPU, but collective operations are not limited to GPU. They apply to any device collection. You can also run on CPU using the backend called gloo. For instance, when you debug assignments on a laptop, even without a GPU, it can run normally through gloo. This is another advantage of high-level primitives. They are more portable than solutions limited to GPU-specific functionality. Actual performance depends on hardware, but the code at least runs correctly at the logic level. The distributed library also supports other high-level features like FSDP (covered above).

#### Look at some practical examples of torch.distributed collective operations

```python
spawn(collective_operations_main, world_size=4)
```

The utility function above takes a function and launches four processes to execute it through a Python multiprocessing wrapper. When running this function, you must understand that there are `world_size` processes executing the same function. Their rank indices run from 0 to `world_size` minus 1.

```python

def setup(rank: int, world_size: int):
    # Specify where the master server is located (rank 0), used for coordination (actual data goes through NCCL)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"
    if torch.cuda.is_available():
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    torch.distributed.destroy_process_group()

def collective_operations_main(rank: int, world_size: int):
    """This function runs asynchronously for each process (rank = 0, ..., world_size - 1)."""
    setup(rank, world_size)
    
    # All-reduce
    dist.barrier()  # Waits for all processes to get to this point
    tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank  # Both input and output
    print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # Modifies tensor in place
    print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)
    
    # Reduce-scatter
    dist.barrier()
    input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank  # Input
    output = torch.empty(1, device=get_device(rank))  # Allocate output
    print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)
    
    # All-gather
    dist.barrier()
    input = output  # Input is the output of reduce-scatter
    output = torch.empty(world_size, device=get_device(rank))  # Allocate output
    print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
    print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)
    
    # Indeed, all-reduce = reduce-scatter + all-gather!
    cleanup()

```

#### All-Reduce

```python
    # All-reduce
    dist.barrier()
    tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank
    print(f"Rank {rank} [before all-reduce]: {tensor}", flush=True)
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after all-reduce]: {tensor}", flush=True)
```

In the typical flow, processes first initialize themselves. Multiple processes must discover each other. They connect to the **same host** to confirm each other's existence (using `setup`). Note that this is not the data transfer channel (data goes through NCCL). This is only the coordination mechanism. Since we have GPUs, we use the NCCL backend. Otherwise, we use gloo. After initialization completes, we begin actual operations.

There is a useful barrier function (`dist.barrier()`). It waits for all processes in the process group to **reach this synchronization point**. All **operations run asynchronously, so synchronization points must exist**. Barrier serves this purpose. Here, it **groups print statements** for display. We will see other use cases later.

`tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank` creates a tensor for each process group. Its content is 0123 plus the current rank value. Before executing the all-reduce operation, print each rank's tensor state.

Now showing results:

<img src="/images/chapter8/chapter8-8-8-49-all-reduce-fde74a.webp" width="800" alt="8-49-All_reduce print results">

Rank 0 shows 0123, rank 1 shows 1234, and so on. Note that because of **asynchronous execution**, the print order is **out of order**. Each rank has different tensors, then executes the all-reduce operation (`dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)`). This call passes in the tensor and specifies the sum operation. In this case, we do **not use asynchronous operations**. But **asynchronous mode** is available, and it is useful for overlapping communication and computation. After the all-reduce operation, as printed out, the first component (first four rows) sums to 6. The last four rows show sums of 10, 14, and 18. So after all-reduce, the corresponding sums overwrite this tensor. It is very simple and convenient to use.

#### Reduce-Scatter

```python

    # Reduce-scatter
    dist.barrier()
    input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank
    output = torch.empty(1, device=get_device(rank))
    print(f"Rank {rank} [before reduce-scatter]: input = {input}, output = {output}", flush=True)
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    print(f"Rank {rank} [after reduce-scatter]: input = {input}, output = {output}", flush=True)

```

Now demonstrate **reduce_scatter**. For reduce_scatter, create an input with dimension `world_size`, and here `world_size` is 4. Then allocate an output, because reduce_scatter does not **operate in place**. The output will be a scalar.

<img src="/images/chapter8/chapter8-8-8-49-reduce-scatter-20a478.webp" width="800" alt="8-49-reduce_scatter print results">

Before reduce_scatter, the data is the first four rows of the figure above. The input is the same as before, and the output happens to be 0. But since it is uninitialized, it can be any value. After executing reduce_scatter, when we pass input and output and perform summation, the result is the last four rows. For the first column, after summation, the result is placed on rank 0. The second column after summation is placed on rank 1, and so on. As you noticed, it performs exactly the same operation as all_reduce, except the output is scattered across all different ranks.

#### All-Gather

```python
    
    # All-gather
    dist.barrier()
    input = output  # Input is the output of reduce-scatter
    output = torch.empty(world_size, device=get_device(rank))
    print(f"Rank {rank} [before all-gather]: input = {input}, output = {output}", flush=True)
    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
    print(f"Rank {rank} [after all-gather]: input = {input}, output = {output}", flush=True)
    
```

Now let us demonstrate **all_gather**. We use reduce_scatter's **output as input** directly, then allocate an empty array for output.

<img src="/images/chapter8/chapter8-8-8-50-all-gather-21eb5c.webp" width="800" alt="8-50-all_gather print results">

Before all_gather (first four rows), output is an arbitrary value. After executing all_gather (last four rows), all these tensors appear on all devices. This is just an example. Hopefully, you are now fully convinced that reduce_scatter plus all_gather equals all_reduce. It computes exactly the same results as all_reduce.

Finally, when the process finishes running, perform cleanup.

## 8.5 Benchmarking

So far, we discussed these collective communication operations and their implementation in PyTorch, including **NCCL and PyTorch**. Now let us do some benchmarking.

```python

def all_reduce(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    # Create tensor
    tensor = torch.randn(num_elements, device=get_device(rank))
    # Warmup
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # Wait for CUDA kernel to complete
        dist.barrier()            # Wait for program to reach here
    # Perform all-reduce
    start_time = time.time()
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # Wait for CUDA kernel to complete
        dist.barrier()            # Wait for program to reach here
    end_time = time.time()
    duration = end_time - start_time
    print(f"[all_reduce] Rank {rank}: all_reduce(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # Measure bandwidth
    dist.barrier()
    size_bytes = tensor.element_size() * tensor.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x because send input and receive output
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

Take **all_reduce** as an example. Create a tensor with 100 million elements, and `world_size` is 4. First, allocate the tensor. Note that when benchmarking, you must carefully clean up the environment. Here, I warm up first. Run the operation once, then synchronize and execute `dist.barrier()`. This makes sure that all kernels are loaded and needed computation is complete.

Then start timing, execute all_reduce, synchronize again, then stop timing. Below, we can look at the time consumption.

<img src="/images/chapter8/chapter8-8-8-51-93836a.webp" width="800" alt="8-51-print time">

Use microseconds here, because milliseconds are not intuitive. But it executes very fast.

```python
    # Measure bandwidth
    dist.barrier()
    size_bytes = tensor.element_size() * tensor.numel()
    sent_bytes = size_bytes * 2 * (world_size - 1)  # 2x because send input and receive output
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[all_reduce] Rank {rank}: all_reduce measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

Now measure bandwidth, which is the total gigabytes transferred per second. The calculation method must consider the actual amount of data transferred. `size_bytes = tensor.element_size() * tensor.numel()` is this tensor's element count multiplied by each element's size (here float32, 4 bytes), giving total bytes.

Here is a detail: what is the actual number of bytes sent and received? Each rank's tensor size is `size_bytes`, and it must send to the other `world_size-1` ranks. But there is a factor of 2. During all_reduce, all different elements go to the same location for summation, then results return to all nodes. Each compute node first sends input, then receives output. This is why there is a factor of 2. Therefore, total duration is `world_size` multiplied by actual elapsed time.

<img src="/images/chapter8/chapter8-8-8-52-b98a1e.webp" width="800" alt="8-52-print bandwidth results">

Bandwidth is bytes divided by duration. Our result is approximately **277 GB/s**. Earlier, we mentioned that **H100** has bandwidth of approximately **900 GB/s**. Actual performance varies with **tensor size, device count, and various other factors**. So actual performance can differ. It is best to make sure of actual GB/s values through benchmarking.

```python
def reduce_scatter(rank: int, world_size: int, num_elements: int):
    setup(rank, world_size)
    # Create tensor
    input = torch.randn(world_size, num_elements, device=get_device(rank))  # Each rank has a matrix
    output = torch.empty(num_elements, device=get_device(rank))
    # Warmup
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        dist.barrier()
    # Perform reduce-scatter
    start_time = time.time()
    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        dist.barrier()
    end_time = time.time()
    duration = end_time - start_time
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter(world_size={world_size}, num_elements={num_elements}) took {render_duration(duration)}", flush=True)

    # Measure bandwidth
    dist.barrier()
    data_bytes = output.element_size() * output.numel()
    sent_bytes = data_bytes * (world_size - 1)
    total_duration = world_size * duration
    bandwidth = sent_bytes / total_duration
    print(f"[reduce_scatter] Rank {rank}: reduce_scatter measured bandwidth = {round(bandwidth / 1024**3)} GB/s", flush=True)
    cleanup()
```

The reduce_scatter operation is very similar. Let us go through it quickly. We create `world_size` times the element count as input, with each compute node owning this matrix. First warm up, then start timing, execute reduce_scatter, stop timing, and compute duration.

Let us look at the bandwidth calculation. Here, the sent bytes also have a factor of 2, because reduce_scatter essentially sends input to specified locations. If we consider only the reduce operation, all elements gather at one place. Scatter means different portions of the tensor go to different locations, but it is still essentially a reduce operation.

<img src="/images/chapter8/chapter8-8-8-53-2-9e1f9d.webp" width="800" alt="8-53-print bandwidth results 2">

Computing the same way, the result here is approximately 70. I am not sure why it is exactly 70 rather than some other value. Possibly all_reduce typically generates more communication traffic, and all_reduce has more optimization. NVIDIA hardware has acceleration technology that performs partial computation in the actual network, which saves half the time. But I am not sure whether this fully explains the difference here.

**NCCL internal implementation is complex, so precise performance deduction is difficult. Hence the need for benchmarking**. To be clear, we assume input data already exists on the device, so that time is not counted. Only the operations needed to execute reduce_scatter are computed.

By comparison, we can see that reduce_scatter and all_gather each do not contain the 2× factor individually. Only when combined do they produce the 2× factor, which confirms that all_reduce needs 2× communication volume. Detailed reference materials on benchmarking and collective operations are available for consultation.

## 8.6 Distributed Training

We demonstrate each strategy through a simple implementation of a deep MLP. Note that in Transformers, the MLP is typically the computational bottleneck rather than the attention mechanism. Therefore, despite the simple architecture, it represents the actual workload types well.

First, start with data parallelism. To clarify: data parallelism, tensor parallelism, and pipeline parallelism are different ways of partitioning the model or data. We visualize this shortly.

### 8.6.1 Data Parallelism in Practice

<img src="/images/chapter8/chapter8-8-8-54-6e4a66.png" width="200" alt="8-54-model with four layers">

In data parallelism, assume the model contains four layers, and each MLP layer is a matrix multiplication operation. Data is also in matrix form (batch dimension × hidden dimension). Data parallelism partitions data along the **batch dimension** into smaller shards, with each compute node receiving different data slices.

Let us illustrate through an example. Suppose my batch size is 128, hidden dimension is 1024, then randomly generate some data. Data dimensions are batch size × feature dimension. Next, I run this data parallelism algorithm (DDP).

```python
# Generate sample data
def generate_sample_data():
    batch_size = 128
    num_dim = 1024
    data = torch.randn(batch_size, num_dim)
    return data
```

```python
# Data parallelism
def data_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_steps: int):
    setup(rank, world_size)
    # Get the data slice corresponding to this rank
    batch_size = data.size(0)
    num_dim = data.size(1)
    local_batch_size = int_divide(batch_size, world_size)
    start_index = rank * local_batch_size
    end_index = start_index + local_batch_size
    data = data[start_index:end_index].to(get_device(rank))

    # Create MLP params[0], ..., params[num_layers - 1]
    params = [get_init_params(num_dim, num_dim, rank) for i in range(num_layers)]
    optimizer = torch.optim.AdamW(params, lr=1e-3)  # Each rank has its own optimizer state
    for step in range(num_steps):
        # Forward propagation
        x = data
        for param in params:
            x = x @ param
            x = F.gelu(x)
        loss = x.square().mean()
        # Backward propagation
        loss.backward()
        # Synchronize gradients across workers (the only difference between standard training and DDP)
        for param in params:
            dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)
        # Update parameters
        optimizer.step()
        print(f"[data_parallelism] Rank {rank}: step = {step}, loss = {loss.item()}, params = {[summarize_tensor(params[i]) for i in range(num_layers)]}", flush=True)
    cleanup()
```

Now we process incoming data, which contains **batch size and dimension information**. Dividing batch size by the global process count gives the local batch size. This value is the batch scale on a single compute node. Next, based on the current process number, compute the start and end indices to access. The index range corresponds to local batch size. Then extract the corresponding data subset. Essentially, extract corresponding data rows based on process number.

Then begin building the MLP, adopting the most basic implementation. When creating MLP parameters, each layer is essentially a matrix with dimensions 1024×1024 (num_dim is 1024).

The next step is initializing the optimizer. Note that this entire function runs asynchronously across all compute nodes. Four nodes execute the same code with numbers 0, 1, 2, and 3 respectively. Next, launch the training loop. Over multiple training steps, execute forward propagation: sequentially perform matrix multiplication, nonlinear activation, matrix multiplication, nonlinear activation (four layers total). Compute loss (the specific loss function does not matter, it is just an example), then execute backward propagation.

This is like a standard SGD implementation. The key difference in implementing DDP: insert one line of gradient synchronization code. Call the all_reduce operation for each network layer (`dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)`), which averages gradients across all worker nodes' parameters. This works like one control statement in standard SGD code: "Note: I will combine all gradients uniformly after backward propagation."

After completing gradient synchronization, update parameters as usual. From SGD's perspective, the entire process seems unchanged, but actual gradients have been mixed.

Now print output information:

<img src="/images/chapter8/chapter8-8-8-55-33d7fc.webp" width="800" alt="8-55-print output information">

In a data-parallel environment, each node's loss values are indeed different, because data distributions differ. But after the all_reduce operation, all parameters stay synchronized. This is a typical textbook application of the all_reduce operation in machine learning.

How do we make sure that all asynchronously running processes maintain a synchronized pace? All_reduce itself is a synchronization point. It blocks all processes until the reduction operation completes. Note: if a certain node is missing the all_reduce call, the entire system hangs. Other processes wait for that node continuously.

**Summarizing DDP characteristics**: each compute node's **loss values** are different, but **parameter synchronization is achieved through gradient reduction**. Essentially, this runs multiple SGD instances in parallel, and synchronization mechanisms make behavior consistent. You can compare it to activation checkpointing techniques, where we sometimes increase computation to reduce storage overhead. Similarly, we can transmit optimizer states, but directly updating optimizer states is far more efficient than transferring parameters.

### 8.6.2 Tensor Parallelism in Practice

Next, let us explain tensor parallelism. Here, the situation is: keep data unchanged, but cut the model along the hidden dimension. Each compute node receives **all layers**, but only **a portion of each layer**. Ultimately, we **transfer all data and activations**.

```python
def tensor_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int):
    setup(rank, world_size)
    data = data.to(get_device(rank))
    batch_size = data.size(0)
    num_dim = data.size(1)
    local_num_dim = int_divide(num_dim, world_size)  # Shard `num_dim`
    # Create model (each rank gets 1/world_size of parameters)
    params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]
    # Forward propagation
    x = data
    for i in range(num_layers):
        # Compute activations (batch_size x local_num_dim)
        x = x @ params[i]  # Note: this is only for one slice of parameters
        x = F.gelu(x)
        # Allocate memory for activations (world_size x batch_size x local_num_dim)
        activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
        # Send activations via all_gather
        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
        # Concatenate them to get batch_size x num_dim
        x = torch.cat(activations, dim=1)
    print(f"[tensor_parallelism] Rank {rank}: forward pass produced activations {summarize_tensor(x)}", flush=True)
    # Backward pass: homework exercise
    cleanup()
```

We generate the same sample data. Now look at tensor parallelism. Same as before: set batch size and dimension count.

Then cut the dimension count (previously we cut batch size). Local dimension count equals 1024 divided by total node count, which is 256. Each node receives a portion of the model, 1/total_node_count of the total parameters.

**We do parallelism because the model cannot fit on a single GPU**, so we shard it across multiple GPUs. Now the parameter matrix dimensions are 'total_dimension_count × local_dimension_count'. Here, we implement only forward propagation, not the complete training loop. Now begin processing layer by layer. First compute activations. This looks normal, but note: activations are 'batch_size × local_dimension_count' rather than 'total_dimension_count'. Each rank now holds only partial activations.

But after obtaining activations, **communication** is needed (`activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]`). Here, memory must be allocated for all activations. At this point, each node has x, but each x is a different activation portion. Now I allocate memory for 'batch_size × local_dimension_count' multiplied by total node count. Essentially, each node holds total_node_count matrices of 'batch_size × local_dimension_count'.

Then execute the All-Gather operation (`dist.all_gather(tensor_list=activations, tensor=x, async_op=False)`), sending all activations. This process is quite simple: x is 'batch_size × local_dimension_count' and each node's x is different.

After executing All-Gather, place it into the activations tensor, which contains total_node_count matrices of the same shape as x. Now each node has the same activations, which are the complete model's full activations. Finally, concatenate them to get x. Now x returns to 'batch_size × total_dimension_count' dimensions. This cycle repeats. We can see a lot of communication happens here. This is why we earlier said **tensor parallelism needs high-speed interconnects**, because these activations pass frequently. Subsequent layers repeat this process, with the same principle.

Now output print results:

<img src="/images/chapter8/chapter8-8-8-56-2-bd6d4c.webp" width="800" alt="8-56-print output information 2">

Tensor parallelism's forward propagation generates full-size activations, and ultimately all nodes have identical activations. I skip backward propagation for now, since the implementation is relatively tedious.

### 8.6.3 Pipeline Parallelism in Practice

Now look at pipeline parallelism. It cuts the model by layer. All ranks receive all data for that layer.

```python
def pipeline_parallelism_main(rank: int, world_size: int, data: torch.Tensor, num_layers: int, num_micro_batches: int):
    setup(rank, world_size)
    # Use all data
    data = data.to(get_device(rank))
    batch_size = data.size(0)
    num_dim = data.size(1)
    # Split layers
    local_num_layers = int_divide(num_layers, world_size)
    # Each rank gets a subset of layers
    local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]
    # Forward pass
    # Split into micro-batches to minimize bubbles
    micro_batch_size = int_divide(batch_size, num_micro_batches)
    if rank == 0:
        # The data
        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)
    else:
        # Allocate memory for activations
        micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank)) for _ in range(num_micro_batches)]
    for x in micro_batches:
        # Get activations from previous rank
        if rank - 1 >= 0:
            dist.recv(tensor=x, src=rank - 1)
        # Compute layers assigned to this rank
        for param in local_params:
            x = x @ param
            x = F.gelu(x)
        # Send to next rank
        if rank + 1 < world_size:
            print(f"[pipeline_parallelism] Rank {rank}: sending {summarize_tensor(x)} to rank {rank + 1}", flush=True)
            dist.send(tensor=x, dst=rank + 1)
    # Not handled: overlapping communication/computation to eliminate pipeline bubbles
    # Backward pass: homework exercise
    cleanup()

```

After sampling data, run this function for all ranks. Here, we compute the number of layers assigned per rank (`local_num_layers`). In this example, it is 2 layers. We have a four-layer network and two ranks, so each rank gets two layers.

When executing forward propagation, note that a naive implementation causes the **pipeline bubble problem** mentioned earlier, which needs further optimization. One method to mitigate this problem is **splitting the batch into micro-batches**. Here, we split this batch into batches of size 32, which is 4 batches of size 32. Then each compute rank waits for the previous rank to pass activations to it. It applies corresponding layer processing, then forwards to the next rank.

Starting from the base case: we start from rank 0 (`if rank == 0:`). We split data into several **micro-batches** (`micro_batches`), and process each micro-batch one by one.

First, **receive tensor** (using point-to-point communication primitives rather than collective communication primitives here), which receives tensor x. Then compute the layers assigned to this node (only two layers in this example). Next, send to the next rank (the send operation belongs to point-to-point communication). Subsequent batches repeat this flow, which we skip here.

This is the **basic implementation of pipeline parallelism**. At least its most naive version is conceptually simple. But this basic implementation is missing many elements. We did not implement communication-computation overlap at all. For example, receive and send are synchronous operations, but they must be asynchronous. The forward propagation execution order (here we demonstrate only forward propagation, without backward propagation) also needs optimization. When we introduce backward propagation, **we also must coordinate the alternating execution of forward and backward steps**.

**Regarding Asynchronous Implementation**

In actual operation, GPUs continuously listen for data passed from other nodes. But in the current implementation, processing begins only when the predecessor stage's transfer completes. This **strict lockstep execution mode is fundamentally different from event-driven approaches**. Event-driven approaches respond to random events (like mouse clicks or file readiness) through event handlers. The current implementation waits for predecessor node data, but it has deterministic data sources rather than arbitrary randomness. Asynchronous training was popular over a decade ago. It adopted a more event-driven pattern, like a server architecture where gradients upload when ready. But modern training, even at scale, generally adopts synchronous paradigms. Each node's processes run asynchronously, but the whole still runs through strict synchronization mechanisms.

**Improvement Approaches for Implementation**

For example, when executing send operations, there is no need to wait for data transfer completion. Trigger an asynchronous send immediately (non-blocking through GPU kernel launch), then continue processing the next micro-batch. Specifically, use asynchronous send functions that return handles, batch-initiate all send operations, and uniformly wait for completion. When we introduce backward propagation, scheduling optimization within this framework is also needed.

**Regarding Multi-Channel Communication Distinction**

Tensor names themselves are not important. The key is identifying message sources through source node identifiers. If the same node needs to initiate multiple sends, operations are placed in streams that maintain order. But cross-node send timing can interleave arbitrarily. If a send occurs without a receiver, the process enters a waiting state until timeout or connection establishment. The process can continue running the whole time.

**What Happens at the Final Stage**

At the final stage, the last stage has all activations. This equals the result of complete forward propagation. Then, if backward propagation is implemented, we compute gradients of the loss function. These then propagate back stage by stage, from stage n to stage n-1, and so on.

We introduced three simple parallelization examples: **data parallelism, tensor parallelism, and pipeline parallelism**. Of course, these are for simple MLP networks. In actual applications, you want to implement with more complex models (like Transformers). I argued earlier that at least the core concepts can be understood through MLP. But in real training scenarios, everyone needs to train Transformers rather than deep MLPs. Therefore, complete complex logic still needs implementation. Optimization of communication-computation overlap was not covered here, and the current implementation does not handle it carefully. Typically, more complex code is needed to maintain state records. I recommend Megatron-LM or PyTorch's FSDP implementation as references. These codes can be quite complex. Take FSDP as an example. To handle arbitrary architectures, you must parse parameters and maintain a large number of state records, plus determine layer structures. In the MLP case, we partitioned the model in a specific way.

## 8.7 Jax, TPU, and Summary

This course uses PyTorch throughout. But the entire technical ecosystem built around **Jax and TPU** is worth understanding. It has certain advantages in some aspects. Jax's core idea is: just **define the model and sharding strategy, and the compiler handles the rest automatically**. Stanford developed a toolkit called Levanter based on Jax. Through Jax, directly specify the dimensions to partition and their mapping to TPU. The compiler automatically compiles out the low-level primitives for handling data exchange. This is a higher abstraction level than directly manipulating collective communication.

The Jax ecosystem allows declarative model definition and is quite complete within Google's TPU system. DeepSeek, on the other hand, is at another extreme. It must optimize down to the NCCL level to compensate for insufficient GPU interconnect performance. The hardware utilization approach depends on the ecosystem you are in. Both PyTorch and Jax provide APIs to specify which portions need recomputation. After all, we neither want to recompute everything nor recompute nothing. Typically, set recomputation every few layers, such as after large matrix multiplications. If a certain computation result is easily reproduced, storing one version suffices. However, we stick with PyTorch because it reveals the underlying operational mechanisms. But in actual development, you clearly do not need to implement all these features from scratch.

In summary, we learned about various parallelization methods. Each method is a partition along some dimension. The dimension can be the data batch dimension, width dimension, depth dimension, or context length dimension. We also repeatedly saw computation strategy trade-offs. We can recompute. We can store in memory and bear transfer overhead. In multi-GPU and multi-node environments, we can even store data in other GPUs' memory (with slower communication). These **approaches need trade-offs**. Typically, recomputation is better, but clearly we cannot recompute everything. Actual scenarios are often **communication or memory constrained**.

Finally, note that hardware continuously upgrades, but do not think these techniques will become obsolete in five years. Even if L1 cache or HBM memory capacity grows, physical limits always exist. Model scale will always break hardware limits. This hierarchical structure accompanied us since the birth of computer systems, and it will continue to exist in the future.

**Will GPUs Be Replaced by Transformer-Specific Hardware**

Such trends already emerged in the inference domain. For example, Grok and Cerebras' specialized chips can perform inference and training. These hardware's main advantage is larger on-chip memory. For instance, Cerebras' giant L1 cache avoids data migration. GPUs were designed in an era that needed to handle branch operations. Deep learning does not need these redundant functions. So specialized hardware has optimization potential.

Regarding physical limits of model-specific hardware: GPUs cannot infinitely expand. Besides thermal issues, bandwidth also has bottlenecks. Cerebras achieves breakthroughs through chip-integrated memory manufacturing processes, although it sacrifices flexibility. More broadly, GPUs continue the CPU-era design philosophy centered on control flow, while deep learning is essentially data flow. The computation graph is static from the start. It can more intelligently plan computation without needing to handle temporary computation uncertainty.

**Can These Techniques Be Used for Incremental Training**

For example, take the case of new data, where we avoid full recomputation and not only fine-tuning. Yes, the basic unit we operate on is gradient updates. A half-trained model can continue training.

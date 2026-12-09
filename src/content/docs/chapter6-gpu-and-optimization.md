---
title: "Chapter 6: GPU and Related Optimization"
description: "Memory bandwidth, arithmetic intensity, Flash Attention, kernel fusion, and low precision."
---

## Learning Objectives

This section covers the hardware accelerators that LLM training and inference depend on:

1. [Understand GPU basic architecture, differences from CPU, and the evolution from graphics processor to AI engine](#61-gpu-origins-graphics-processor)
2. [Master GPU execution model (SM, Warp, Block, Thread) and hierarchical memory model (global memory, L2 cache, shared memory, registers, etc.)](#62-gpu-execution-model-sm-streaming-multiprocessor)
3. [Learn key GPU performance optimization techniques: avoiding serial execution, low-precision computation, operator fusion, recomputation, memory coalescing, tiling, etc.](#66-performance-optimization-techniques)
4. [Deeply understand FlashAttention (V1/V2/V3) and PagedAttention core principles and their improvements for long-sequence training and inference](#67-flash-attention)
5. [Understand domestic GPUs (Huawei Ascend, Baidu Kunlun, Haiguang, Moore Threads, Alibaba T-Head, etc.) product performance, software ecosystem, and market status](#69-domestic-gpu-overview)

After you complete this chapter, you will understand GPU hardware architecture and the execution model. You will master key performance tuning methods, from memory optimization to operator fusion. You will understand how FlashAttention and PagedAttention break the memory and computation bottlenecks. You will also understand the domestic AI chip market and its technology roadmap. These skills help you choose hardware and tune performance for real LLM training and inference tasks.

## 6.1 GPU Origins: Graphics Processor

Before deep learning became popular, ordinary people saw GPUs as **gaming graphics cards**, or graphics processors. This example shows the difference between a GPU and a CPU.

A 3D model in a game is made of many **small triangles**. Each triangle has three lines. To save storage space, we store only the three vertex coordinates of each triangle. The system does not store the pixel coordinates that form the lines. It computes them in real time.

<img src="/images/chapter6/chapter6-6-6-0-3d-c52b30.webp" width="800" alt="6-0-3D model and triangle computation">

Two points form a line, so a line stores only **two endpoint coordinates**. The system computes and renders the intermediate pixels in real time. From two vertex coordinates, the system calculates the slope and the intercept. Then it finds the positions of the points along the line. These steps are simple calculations. They need only many simple multiplications and additions. But CPUs are built for complex logic and compute only in sequence, so **computation takes a very long time**.

People then built computing units for **massively parallel simple multiplication and addition**. This unit is the GPU. Neither the CPU nor the GPU is better than the other. They are units built for different functions. The computing units in a GPU are called **CUDA Cores**.

### 6.1.1 CPU (Central Processing Unit) vs GPU (Graphics Processing Unit)

The CPU is the first execution model we met. Programs run in sequence, and a single thread executes instructions step by step. This execution model needs large control units and fast execution, because programs have many branches and conditional control structures. Therefore, CPUs give large chip area to branch prediction, as the figure below shows. The **core count is limited, but the execution speed is very fast**. In contrast, a GPU has massive numbers of **compute units** (ALUs), the little green squares. **Only a small part of the chip area holds control logic**. This minimal control logic coordinates massive parallel compute units. The design shows the different priorities of the CPU and the GPU.

The two units have different design goals. The CPU improves **latency** and aims at the **fastest completion of one task**. **The GPU improves throughput**. The GPU does not care about the latency of one task. It aims at the fastest overall completion of all tasks. To this end, the GPU holds many threads that sleep and wake quickly. A GPU has higher per-task latency, but it finishes all tasks faster than a CPU. The design goals differ. Therefore, the GPU runs many **Streaming Multiprocessors** (SMs).

The CPU minimizes single-task latency and answers complex logic quickly. Most of its transistors serve control logic and cache. The core count is usually 4 to 64, and the CPU can do out-of-order execution, branch prediction, and speculative execution.

The GPU maximizes data throughput and processes simple computations in batches. Most of its transistors serve Arithmetic Logic Units (ALUs). The cores are many but simple, in the tens of thousands. The GPU improves **throughput** and aims at the fastest overall completion of all tasks.

<img src="/images/chapter6/chapter6-6-6-1-gpucpu-f42cf0.png" width="800" alt="6-1-GPU vs CPU structure">

The figure above shows that the **CPU compute units** (the green part) are few. Most of the area serves **Control** and **Cache**. This design gives the CPU its ability for **complex logical operations**. The GPU differs. Its **control unit is small** (the yellow part), and most of the area holds **green compute units**. This design gives the GPU its ability for **massively parallel simple multiplication and addition**. It does not give the GPU an ability for complex logic or computation. The GPU improves **throughput** and aims at the fastest overall completion of all tasks. Control logic holds only a tiny part of the chip area, while the compute units (ALUs) hold most of it. So a GPU still needs **CPU scheduling**. A good GPU needs a good CPU to work well.

In the AI era, **matrices** in deep learning made GPUs important. The core of the AI era is **neural network** computation, which needs massive **matrix operations**. A matrix operation is a mass of **multiplication and addition**. This work suits the **simple and repetitive** computation style of a GPU. Around 2010, people started to use GPUs for AI computation.

### 6.1.2 GPU Evolution: From Graphics Chip to AI Engine

#### 1. The Dawn of Graphics Display (Pre-1980s)

**The era without a GPU**: Computer graphics relied fully on CPU computation. **1981**: The IBM PC CGA display card showed only 16 colors, like an "electronic photo frame". The CPU did all computation. **1987**: IBM introduced the VGA standard, which displays 256 colors. But the card still did only "display" work, with no compute ability.

**Key breakthrough**: In 1985, ATi was founded and started to use ASIC technology for graphics chips. In 1992, the ATi Mach32 graphics card first included **graphics acceleration**. This card was the "embryo" of the GPU.

---

#### 2. The 3D Accelerator Card Battleground (1990s)

The 1990s were the golden age of "graphics accelerators," but the formal name "GPU" did not exist yet.

**Milestone events**: In **1994**, 3DLabs released the Glint300SX, and **the first PC 3D acceleration chip** appeared. In **1996**, the 3dfx Voodoo chip let ordinary PCs run 3D games and started the consumer 3D era. In **1997**, Fujitsu released the first 3D geometry processor for personal computers. Mitsubishi introduced a chip with **Transform and Lighting (T&L)** support.

But standards were chaotic and mutually incompatible, and chips handled only specific 3D tasks with very "specialized" functions. People called them "3D accelerator cards" at the time, and the GPU concept did not exist yet.

---

#### 3. GPU Officially Born: NVIDIA's Counterattack (1999-2006)

In **1999**, NVIDIA released the GeForce 256 and **first proposed the "GPU" (Graphics Processing Unit) concept**. This name separated it from the traditional CPU. It declared that **graphics cards now have their own brain**.

The GeForce 256 was a major step. **Hardware T&L technology** moved **3D** graphics coordinate transformation and lighting computation off the CPU, so these tasks became GPU-specialized. The chip achieved **single-chip integration** and combined triangle assembly, clipping, texturing, and rendering. It also delivered a **performance leap** and reduced the CPU's 3D computation burden by more than 80%.

In 2000, a major market reshuffle occurred. After 2000, old players like 3dfx and Matrox left the market step by step. Only the NVIDIA GeForce and the ATI Radeon remained in a duopoly. AMD acquired ATI in 2006.

---

#### 4. The Programmable Era (2001-2012)

**Phase 1: Fixed Pipeline Shaders (2001-2006)**

In **2001**, Microsoft DirectX 8 introduced **vertex shaders** and **pixel shaders**, so GPUs ran simple programs. Before this, GPUs were like "screw-tightening workers" on a fixed assembly line. Now they became "small robots" that execute simple instructions.

**Phase 2: Unified Shader Architecture (2006-2012)**

In **2006**, NVIDIA released the GeForce 8800 GTX (G80 core), the **first unified shader architecture GPU**. Before this, vertex shaders and pixel shaders were separate specialists. Now they became general-purpose general practitioners. So the GPU allocated compute resources dynamically. Utilization rose from 50% to more than 90%. At the same time, **CUDA** technology appeared, and GPUs ran C language programs.

| Architecture Year | Core Breakthrough | Representative Product |
|------------|----------|----------|
| Tesla (2006) | Introduced CUDA, opened GPGPU era | GTX 280 |
| Fermi (2010) | Supported double-precision computation, ECC error correction | GTX 480 |
| Kepler (2012) | Dynamic parallelism, high energy efficiency | GTX 680 |

---

#### 5. General-Purpose Computing Era: GPU Transforms into "Supercomputing Core" (2012-2018)

**2012** was the turning point. AI researchers used GPUs to train deep neural networks, and the image recognition accuracy of AlexNet shocked the world. From then on, the GPU grew from a "gaming graphics card" into an "AI engine."

NVIDIA built the **NVIDIA CUDA ecosystem**, so programmers used GPU compute power with ease.

---

### 6.1.3 A100 GPU Core Architecture

<img src="/images/chapter6/chapter6-6-6-2-gpu-34d781.webp" width="800" alt="6-2-GPU structure">

The figure shows a cross-section of an NVIDIA GPU card. A graphics card holds **power supply, GPU core, video memory (VRAM), display interface, and PCIe connector (gold finger)**.

We mainly study the GPU core. The GPU core holds **CUDA cores, control units, and cache units**. The biggest difference between a CPU and a GPU is the work. Most GPU work is repetitive 3D modeling or rendering. The streaming processors handle vertex computation or pixel computation. The GPU allocates the number of streaming processors for vertex computation against pixel computation to use resources well.

**A100** is an NVIDIA pure-compute GPU for data centers, with no graphics output.

#### Layer 1: Product Form

**PCIe version** (common form factor)
**Dimensions**: dual-slot full-height, 267mm long. **Power**: 250W (40GB version) / 300W (80GB version). **Cooling**: **passive cooling**, fanless, and it relies on server airflow. **Interface**: PCIe 4.0 x16 gold finger plus NVLink bridge connector. **Weight**: about 1.4 kg.

---

#### Layer 2: PCB Board-Level Components

**GA100 GPU Core Chip**

**Package**: Massive BGA package, about 55mm×55mm. **Position**: center of the board, soldered to the PCB. 54.2 billion **transistors**, 7nm process, 826mm² area.

**HBM2e Memory Stacks** (Revolutionary Design)
Unlike the GDDR memory chips of a consumer-grade GPU, the A100 uses **3D stacking technology**:

```
┌───────────────────────────────────────────┐
│   HBM2e Memory Stack (8 layers)            │ ← Like a "chip skyscraper"
│  ┌───────┐┌───────┐┌───────┐               │
│  │ DRAM  ││ DRAM  ││ DRAM  │               │ ← 8Gb per layer
│  └───────┘└───────┘└───────┘               │
│      Through-Silicon Via (TSV) vertical     │
│                GPU SoC                     │
└───────────────────────────────────────────┘
```

---

#### Layer 3: GA100 GPU Core Architecture (Chip Internal Macro Structure)

<img src="/images/chapter6/chapter6-6-6-3-gpu-77ff5d.webp" width="800" alt="6-3-GPU core architecture">

Ampere architecture topology:

```
┌─────────────────────────────────────────────────────┐
│                    GA100 GPU Core                    │
│                                                      │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐              │
│  │  GPC 0  │  │  GPC 1  │  │  GPC 2  │              │
│  │ (12 TPC)│  │ (12 TPC)│  │ (12 TPC)│              │
│  └─────────┘  └─────────┘  └─────────┘              │
│                                                      │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐              │
│  │  GPC 3  │  │  GPC 4  │  │  GPC 5  │              │
│  │ (12 TPC)│  │ (12 TPC)│  │ (12 TPC)│              │
│  └─────────┘  └─────────┘  └─────────┘              │
│                                                      │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐              │
│  │  GPC 6  │  │  GPC 7  │  │  GPC 8  │              │
│  │ (12 TPC)│  │ (12 TPC)│  │ (12 TPC)│              │
│  └─────────┘  └─────────┘  └─────────┘              │
│                                                      │
│  HBM2e Controllers ×8    ┌──────────────────┐        │
└───────────────────────────│  PCIe 4.0 ×16     │────────┘
                            └──────────────────┘
```

The A100 has four levels of architectural topology. First, the **GPC (Graphics Processing Cluster)**: a GPU core has 8 GPCs, of which 7 to 8 are enabled. Each GPC has 12 **TPCs (Texture Processing Clusters)**, for 96 TPCs in total. Each TPC has 2 **SMs (Streaming Multiprocessors)**, for **192 SMs** in total, of which 108 are enabled. Each SM has 64 **CUDA Cores**, so 192 × 64 = **6,912 CUDA Cores** in total.

Then there are the **Tensor Cores**: each SM has 4, and 432 third-gen Tensor Cores are enabled.

---

#### Layer 4: SM (Streaming Multiprocessor) Internal Structure

The A100 SM is the Ampere architecture core, which is much stronger than the SM of a consumer-grade GPU:

<img src="/images/chapter6/chapter6-6-6-4-sm-b53d0e.webp" width="800" alt="6-4-SM architecture">

```
┌──────────────────────────────────────────────┐
│              SM (Streaming Multiprocessor)     │
│                                               │
│  ┌────────┐ ┌────────┐ ┌────────┐            │
│  │CUDA Core│ │CUDA Core│ │CUDA Core│           │
│  │  ×64   │ │  ×64   │ │  ×64   │ ← FP32/INT32│
│  └────────┘ └────────┘ └────────┘            │
│                                               │
│  ┌──────────────────────────┐                 │
│  │  3rd-Gen Tensor Core ×4  │ ← AI-specialized│
│  │  FP64/TF32/FP16/INT8     │   accelerator   │
│  └──────────────────────────┘                 │
│                                               │
│  ┌──────────────────────────┐                 │
│  │   Shared Memory / L1     │ ← 192KB         │
│  │        128KB             │                 │
│  └──────────────────────────┘                 │
│                                               │
│  ┌──────────────────────────┐                 │
│  │   Register File          │ ← 256KB         │
│  │        256KB             │                 │
│  └──────────────────────────┘                 │
└──────────────────────────────────────────────┘
```

**The CUDA Cores make the SM special**: 64 per group, and 4 groups give 256 CUDA Cores per SM. The actual configuration has 64 FP32 cores and 64 INT32 cores. The SM also has **3rd-gen Tensor Cores**. They support **structured sparsity** (2× performance) and **FP64 double precision**, which consumer GPUs do not have.

---

#### Layer 5: Tensor Core Performance

| Data Type | Performance (per GPU) | Use Case |
|-----------|----------------------|----------|
| **FP64** | 19.5 TFLOPS | Scientific computing, high-precision AI |
| **TF32** | 156 TFLOPS | Default AI training format |
| **FP16/BF16** | 312 TFLOPS | Mixed precision training |
| **INT8** | 624 TOPS | Inference acceleration |
| **INT4** | 1,248 TOPS | Extreme inference optimization |

**Core technologies**:

- **Structured Sparsity**: Automatically skips zero-value computation, 2× effective performance boost
- **Multi-Precision Fusion**: Processes different precision data within a single cycle

---

## 6.2 GPU Execution Model: SM (Streaming Multiprocessor)

### 6.2.1 Core Functions of SM

We can view the Streaming Multiprocessor as an **atomic unit (the smallest unit)**. When you program with tools like Triton, the operation level matches SMs. Each SM holds many **Streaming Processors** (SPs), and each streaming processor **executes massive numbers of threads in parallel**. The SM has a set of **control logic** that decides what to execute, such as **branch decisions**. The SPs apply the same instruction to different data segments. This design enables massive parallel computation. In this architecture, each **SM is the basic unit of control granularity**. Individual SPs can also complete large amounts of computation on their own. For example, the previous-generation GPU A100 has 108 SMs, which is far more than the core count of most CPUs. Each SM holds many SPs and dedicated matrix multiplication units. This layout is the basic form of the computation model. Each SM controls its dedicated components, such as Tensor Cores, for computation.

#### Thread Scheduling and Execution
The SM manages **thousands of threads** at the same time. It decides which thread uses which compute unit at which time. Unlike a CPU, it does not save large amounts of state per thread. It performs lightweight switching with near-zero overhead.

#### Instruction Pipeline
The SM holds **4 independent instruction pipelines**. It can issue 4 different instructions to different Warps in one clock cycle at the same time.

#### Data Caching and Sharing
The SM holds **192KB of L1 cache / shared memory** for fast data access. All CUDA cores in the SM use it. The latency is 100× lower than global memory.

---

### 6.2.2 Core Execution Model Concepts

<img src="/images/chapter6/chapter6-6-6-5-sm-43b677.webp" width="800" alt="6-5-SM execution">

In GPU execution, we think in three granularity levels: **Block, Warp, and Thread**, from coarse to fine. A Block is a large thread group, and **the GPU assigns each Block to one SM**. You can view each SM as an **independent** unit, and the Block is the **processing unit** assigned to it. Each Block holds **many threads**, and each thread is a task unit to execute. These threads run in groups during execution, and this group is a Warp. Each Warp has 32 consecutively numbered threads from the Block, and the Warp executes them in sync. The figure shows that the GPU assigns multiple Blocks to different SMs. Each Block holds multiple Warps, and each Warp holds many threads. All these threads execute the same instruction on different data. This design is the basic execution model.

<img src="/images/chapter6/chapter6-6-6-28-d13ccf.webp" width="800" alt="6-28-memory model">

#### 1. Warp (Thread Warp)

A **Warp** is a fixed group of 32 threads and the **minimum scheduling unit** of the SM. **A Warp is like a "bus"**: 32 passengers (threads) must **board and leave together** and execute exactly the same instruction. If one thread needs a different branch (if-else), the whole busload waits. This wait is called **Warp Divergence**.

An SM hosts **64 Warps** at the same time. 4 Warp schedulers each manage 16 Warps. The 32 threads in a Warp execute in sync on **SIMD units**.

#### 2. Block (Thread Block)

A Block is a programmer-specified thread group, and the GPU maps it to **1 SM** for execution. **A Block is like a "construction crew"**: the crew members can **share tools** (shared memory) and sync with signals.

Each Block occupies the **shared memory** and **register resources** of its SM. All threads in a Block must execute **in the same SM** and cannot cross SMs.

#### 3. Thread

A Thread is the **finest-granularity execution unit**. Each thread runs the same Kernel code but works on different data. A thread is like a "worker on the assembly line". Each worker handles one data element, such as one number in a vector.

Each thread has **private registers** (usually 256). The thread ID `threadIdx.x` decides which data the thread processes.

#### 4. SIMT (Single Instruction, Multiple Threads)

SIMT is a GPU execution model where multiple threads (a Warp) share the same instruction but work on different data. SIMT is like a "choir": the conductor (instruction) is one, but each person sings their own part (data).

---

## 6.3 GPU Memory Model

<img src="/images/chapter6/chapter6-6-6-6-gpu-6a97aa.webp" width="800" alt="6-6-GPU memory model">

**The closer memory is to the SM, the faster the access speed.** Therefore, **extremely high-speed memory types exist**. Take L1 cache and shared memory as examples. They sit inside the SM and have **extremely fast read and write speeds**. Place components that need frequent read and write, such as registers, in L1 and shared memory.

As the figure shows, the green regions are SM clusters. The **blue regions are the L2 cache next to the SMs**. This cache is not inside the SM, but it is still physically close. It has **reasonably fast speed**, though an order of magnitude slower than L1. Outside the chip, taking this 3090 or PCIe A100 as an example, **DRAM memory** sits beside the GPU chip. Data must **leave the chip through physical connections** for transfer. You can see these yellow connectors at the edges of the chip diagram. These are HBM connectors, and they connect to DRAM chips physically outside the GPU.

The left side of the figure shows the **speed** needed to access these storage levels. SM-internal storage access is much faster: the system gets data in about 20 clock cycles. Access to L2 cache or global memory needs 200 to 300 clock cycles. This **10× difference severely affects performance**. If a computation segment needs global memory access, your SM can have no work to do. The matrix multiplications are done, the tasks are finished, and the SM spins idle. This state gives **low utilization**. In some sense, this topic is the core theme for thinking about memory architecture. It is also the key to understanding how GPUs work.

Start with registers. **They are extremely fast storage units** that hold single numeric data values. Then come local memory, shared memory, and global memory. They rise in the memory hierarchy and get slower and slower.

**Code can write to global memory**, and it can also write to constant memory, though this is less common. Each thread can access **its own registers and shared memory**, but **information across thread blocks must go to global memory**. So when you write threads that execute tasks, make sure that they work on the same small batch of data. Then they do not cross threads. You can load this small batch into shared memory, where all threads access it with high speed. The task then completes after execution. This is the ideal execution pattern. In contrast, **if threads need data from everywhere**, they must access **global memory**, which is very, very slow.

---

### 6.3.1 Layer 1: Global Memory (HBM)

| Property | Parameter / Description |
|----------|-------------------------|
| **Physical Location** | HBM2e memory stacks outside GPU chip |
| **Capacity** | A100: 40GB/80GB |
| **Bandwidth** | **2,039 GB/s** (A100) |
| **Latency** | ~500 GPU cycles (~250ns) |
| **Programming Control** | **Manual** (`cudaMalloc`) |
| **Visibility** | All threads accessible |

Global memory stores all model weights, activations, and gradients, such as the 175 billion parameters of GPT-3. It also stores training data, intermediate results, and the final output, so data can persist. We copy data from host memory through PCIe, the **CPU-GPU transfer channel**.

Global memory provides **massive capacity** (80GB) and holds the large memory needs of big models. Its cost is relatively low. HBM2e is expensive, but it is 100× cheaper than SRAM. Global memory is the base of GPU storage.

---

### 6.3.2 Layer 2: L2 Cache (Level 2 Cache)

| Property | Parameter / Description |
|----------|-------------------------|
| **Physical Location** | **Inside GPU chip, shared by all SMs** |
| **Capacity** | **40MB** (A100) |
| **Bandwidth** | ~3TB/s |
| **Latency** | ~200 cycles (~100ns) |
| **Programming Control** | **Automatic** (hardware-controlled) |
| **Visibility** | All SMs, all threads |

The L2 cache speeds up **global data** by caching hot data from global memory, such as frequently accessed model weights. It is a **data sharing hub**. SMs exchange data through the L2 cache, which is 3× faster than going directly through HBM. It also gives a **data consistency guarantee**, because all SMs see consistent L2 data.

The L2 cache eases the **memory bandwidth bottleneck**. AI training spends 90% of its time on access to the same weights. L2 cache hits save 95% of HBM bandwidth. The hardware manages the cache **automatically**, so no programmer intervention is needed and programming complexity drops.

---

### 6.3.3 Layer 3: L1 Cache / Shared Memory

| Property | Parameter / Description |
|----------|-------------------------|
| **Physical Location** | **Inside each SM** |
| **Capacity** | **192KB/SM** (A100, size adjustable) |
| **Bandwidth** | **1TB/SM** |
| **Latency** | **20-40 cycles** (~10-20ns) |
| **Programming Control** | **Fully manual** (`__shared__`) |
| **Visibility** | **All threads within a Block** |

L1 cache and shared memory are a **workspace for thread collaboration**. Block threads exchange data through shared memory, such as tiling data for matrix multiplication. They also enable **manual performance optimization**: you can place hot data into shared memory for near-register speed. The **L1 cache function** works when you do not use shared memory by hand. Then the unit serves as an L1 cache for global memory data.

L1 **speed is 5× faster than L2**, and it is the core battlefield of GPU performance optimization. Its **flexibility** gives the programmer high control for complex algorithms, such as reduction, scan, and convolution. Its **cost-effectiveness** is good: 192KB/SM × 108 SM = **20MB total capacity**, which is cheaper than pure SRAM L2.

---

### 6.3.4 Layer 4: Constant Memory

| Property | Parameter / Description |
|----------|-------------------------|
| **Physical Location** | Dedicated cache inside chip |
| **Capacity** | **64KB** (global constant) |
| **Bandwidth** | Broadcast mechanism (1 read serves 32 threads) |
| **Latency** | ~5 cycles (cache hit) |
| **Programming Control** | Read-only, `__constant__` declaration |
| **Visibility** | **All GPU threads, read-only** |

Constant memory stores **broadcast data**. When all threads in a Warp read the same constant, such as the learning rate, the system needs only 1 access. It also stores **configuration parameters**, such as Kernel call parameters, lookup tables, and constant coefficients.

Its features are **extreme energy efficiency**, because broadcast saves 99% of bandwidth, and a **dedicated cache**. This cache does not consume L1 or L2 resources.

---

### 6.3.5 Layer 5: Register File

| Property | Parameter / Description |
|----------|-------------------------|
| **Physical Location** | **Inside SM, beside each CUDA core** |
| **Capacity** | **256KB/SM** (A100) |
| **Bandwidth** | **10TB/SM** (theoretical) |
| **Latency** | **1 cycle** (zero overhead) |
| **Programming Control** | **Fully automatic** (compiler-allocated) |
| **Visibility** | **Thread-private** |

The register file enables **zero-latency computation** and stores thread local variables and temporary results. It achieves **extreme parallelism**, with 255 registers per thread for deep pipelining.

The register file has these characteristics. Its **speed is fast**, with 1 cycle latency, but it is **expensive**, because the register file capacity is small. Its **capacity limit decides parallelism**: the fewer registers a thread uses, the more Warps an SM can host.

---

### 6.3.6 Why So Many Memory Layers in GPU?

**1. Speed and Capacity Cannot Coexist**

| Memory Type | Speed | Capacity | Cost ($/GB) (estimated) |
|-------------|-------|----------|------------------------|
| Registers | 1 cycle | 256KB/SM | $1,000,000 |
| Shared Memory | 20 cycles | 192KB/SM | $100,000 |
| L2 Cache | 200 cycles | 40MB | $10,000 |
| HBM2e VRAM | 500 cycles | 80GB | $100 |

If we used only registers, 80K units are not enough to build one card. If we used only VRAM, 90% of the compute power goes to waste. The hierarchical design is the **only economically viable solution**. It is a compromise among speed, capacity, and cost.

**2. Generality vs. Specialization Trade-off**

Global memory is a **general warehouse**: it stores everything but is slow. Shared memory is a **specialized warehouse**: programmers control it with precision at extremely fast speed. L1 and L2 are **automatic caches**: the hardware predicts with intelligence, and no programming is needed.

**3. Locality Principle and Parallel Computing**

Recently accessed data is likely to be accessed again, such as weights in a loop. Placing this data in global memory is very expensive. There is also **spatial locality**: adjacent data is likely accessed together, such as elements in the same matrix row.

**The GPU solution** is hierarchical. The **L2 cache** uses temporal locality and caches repeatedly accessed weights. **Shared memory** uses spatial locality and loads tiling data by hand. A **Warp** uses the broadcast feature of constant memory, so 1 read serves 32 threads. We cover more later.

---

### GPU Memory vs CPU Memory: Essential Differences

The table below shows the differences between a GPU and a CPU:

| Property | GPU (A100) | CPU (Xeon) |
|----------|------------|------------|
| **Main Memory Bandwidth** | 2TB/s | 100GB/s |
| **Cache Control** | Shared memory **manually controlled** | Cache fully automatic |
| **Thread Registers** | 255/thread | 16/thread (x86) |
| **Latency Tolerance** | Via Warp switching **hides latency** | Minimizing latency is paramount |
| **Memory Model** | **Shared memory explicit synchronization** | Cache coherence protocol |

**The essential difference between a CPU and a GPU** is the design goal. The GPU memory system is **built for throughput** and tolerates high latency. The CPU memory system is **built for latency** and cuts delay. This goal forces the GPU to need more hierarchical layers and manual control.

## 6.4 TPU Architecture (Tensor Processing Unit)

**TPU** is an ASIC chip (Application-Specific Integrated Circuit) that Google has developed since 2015. It is designed purely for neural network computation. The GPU is like a graphics computing king retrained for AI. The TPU is like a pure warrior born only for AI. So the TPU does only one thing from the first day of circuit design. It accelerates tensor operations.

<img src="/images/chapter6/chapter6-6-6-7-tpu-bd51f8.webp" width="800" alt="6-7-TPU abstract model">

### 6.4.1 Similarities Between TPU and GPU

A TPU holds **Tensor Cores**, which match the SMs of a GPU as independent atomic units. The **internal structure** of a TPU holds a scalar unit and a vector unit. The scalar unit holds control logic, like a CPU. The vector unit handles element-wise vector operations. It also holds the **MXU (Matrix Multiply Unit)**. The MXU holds the largest chip area and is dedicated to matrix multiplication. The structure holds vector memory plus SM memory (on-chip high-speed storage), and HBM (off-chip high-bandwidth memory).
The **essential difference** between a TPU and a GPU is the goal. A TPU **improves only matrix multiplication** and does not attempt general-purpose computation. So its architecture is simpler. A TPU has no Warps, only Blocks. It balances matrix multiplication against non-matrix multiplication.

**We can compare Tensor Cores to SMs (Streaming Multiprocessors).** Each Tensor Core is an **independent atomic unit** that processes data. It holds a **scalar unit (essentially a control unit)** that can also run arbitrary operations like a **CPU**. It also holds vector units for element-wise vector operations. The largest part of the chip is dedicated **MXU hardware for matrix multiplication**. The unit also holds extremely fast vector memory and SM memory, all on-chip, or Tensor Core memory.

Also, **high-bandwidth memory** sits off-chip. The similarity to an SM is this: slow memory outside, fast memory inside, and dedicated matrix multiplication hardware. The core structure is highly consistent, with differences in the accelerator interconnect methods. Tensor Cores are simple in some respects because they are optimized only for matrix multiplication. Unlike a GPU, **Tensor Cores attempt no tasks beyond matrix operations, so the design is architecturally simpler**. The concept is analogous though.

People call Tensor Cores tensor processors **because they can process tensors of arbitrary dimensions**. They can operate on arbitrary tensors and perform indexing operations. The core operation of the MXU is matrix multiplication, so it always looks like batch matrix multiplication on tensors. The unit processes tensors, but the actual execution is always matrix multiplication, not more complex tensor operations.

The success of the GPU lies in excellent **scalability**. **A higher SM count raises compute power** without the heat problem of higher clock frequencies. In programming, CUDA looks complex, but it is not frightening, because of its programming model design. Inside each SM, threads execute **the same instruction** on different data, and this concept is easy to understand. This clean model shines for simple matrix operations. Also, threads are very lightweight and can pause or start at any time. So a GPU reaches very high utilization inside each SM.

## 6.5 Performance Scaling Trends

### 6.5.1 We Want Matrix Operations Fast and Good

<img src="/images/chapter6/chapter6-6-bc613c.webp" width="800" alt="6-8-matrix operations speed across devices">

The figure above shows that the blue non-matrix operations and the yellow matrix operations diverged from the P100 onward. The main reason: GPU vendors added Tensor Cores on purpose, and these circuits are optimized for matrix multiplication.

### 6.5.2 Compute and Memory Scaling Imbalance

<img src="/images/chapter6/chapter6-6-0236eb.webp" width="800" alt="6-9-compute scales faster than memory">

From 1980 to 2000, **Dennard Scaling** held: transistors shrank, frequency rose, and power dropped. But the **current situation** is different. Single-thread performance **stopped rising after 2000**, and we cannot rely on frequency improvements. The **modern scaling approach** is **parallel scaling**, which raises the SM count. From K20 to H100, integer compute performance shows **super-exponential growth** (10,000-100,000× improvement).

But the **core contradiction** remains unresolved: **memory scaling is far slower than compute scaling.** Compute performance (gray line) improved 100,000×. Memory bandwidth (green line) improved about 100× (GDDR to HBM2e). Interconnect bandwidth (blue line) has the slowest growth.

<img src="/images/chapter6/chapter6-6-6-10-5cc35a.webp" width="800" alt="6-10-roofline model">

This chart is a Roofline Model. The horizontal axis is **Operational Intensity**, the ratio of computation to data movement. When operational intensity is high, the compute device does lots of computation with relatively little data movement. When it is low, data movement dominates. The vertical axis is **Throughput**, the number of floating-point operations the compute device can complete per second.

Different colored lines represent different memory structures:

1. **GPU registers (red line)**: Provides the highest throughput because register access is very fast, but capacity is limited.
2. **GPU shared memory (orange line)**: Second fastest, suitable for scenarios requiring data sharing among multiple threads.
3. **GPU main memory (yellow line)**: Slower but larger capacity, suitable for storing large amounts of data.
4. **CPU main memory (green line)**: Even slower, because CPU memory access speed is usually lower than GPU memory.

The roofs they hit (memory walls):

1. **GPU ALU throughput**: Represents the GPU's Arithmetic Logic Unit's maximum throughput under ideal conditions.
2. **CPU ALU throughput**: Represents the CPU's Arithmetic Logic Unit's maximum throughput under ideal conditions.

The chart shows that, as **operational intensity** rises, throughput at different memory levels also rises until it reaches a **ceiling**. The **bandwidth and latency characteristics** of the memory hierarchy set this ceiling. For example, GPU registers have **high-speed access characteristics**. So they reach high throughput at low operational intensity, but their **capacity is limited**. CPU main memory has slower access speed, so its throughput is relatively low even at high operational intensity.

Now we can see the **future trend**: **the memory wall problem will keep getting worse**. Algorithm design must be **memory-centric**, and not a single bit of precious memory can go to waste. We must understand changes in GPU memory structure, so computation stays fast without wasting memory.

When you examine throughput or utilization, two states exist. **The left region of the curve is memory-bound**, and **the right region is compute-bound**. From one point of view, the right region means the compute units are fully loaded. All matrix multiplication units compute without pause. The diagonal region has some memory bottleneck, and computational intensity (FLOPs per byte) limits the compute ability there. Therefore, we must avoid the left memory-bound region and stay in the **right region for full compute unit utilization**. In summary: the key is to avoid unnecessary memory access and reduce access to slow global memory.

## 6.6 Performance Optimization Techniques

### 6.6.1 Avoid Serial Execution (Branch Divergence)

Below is a simple **branch prediction** example:

```c
// Code example
if (x < 4) {
    A; // x < 4 executes
    B;
} else {
    X;  // x >= 4 executes
    Y;
}
Z; // Executes regardless of x
```

A GPU uses the SIMT (Single Instruction, Multiple Threads) execution architecture. **All threads in the same Warp must execute the same instruction in sync**, and they only work on different data. In modern GPUs, a Warp usually holds 32 threads (NVIDIA) or 64 threads (AMD).

When threads in a Warp meet a conditional branch, some threads satisfy `x < 4` and take the `if` path. Other threads satisfy `x >= 4` and take the `else` path. This split is **Branch Divergence**. At this point, the GPU uses **mask-based serialization**: it first executes the `if` branch, and threads on the `else` path stay masked. After `if` completes, it executes the `else` branch, and `if` threads stay masked. **The GPU executes the instructions of both paths**, but only some threads are active each time. So the execution time of the Warp is about the sum of both path durations, and **compute resource utilization drops**.

Therefore, the core optimization principle is this: **avoid thread divergence in the same Warp** and reduce conditional branches. If all threads in a Warp take the same path, the branch overhead is near zero. For example, all thread `x` values can be below 4. Also, divergence extends execution time and can break memory access coalescing, which cuts bandwidth efficiency further.

### 6.6.2 Low-Precision Accelerates Performance

**Precision raises GPU speed** by trading **precision** for faster **computation** and much smaller **bandwidth** needs. Three optimizations support this trade: simpler hardware circuits, less data storage, and dedicated acceleration units. The most visible effect is this. When the bit count of all elements drops, the number of bits that must move drops a lot. The elements include computation data and weights. Even for access to these bits from global memory, the impact becomes negligible.

<img src="/images/chapter6/chapter6-6-6-11-4560d0.webp" width="800" alt="6-11-low precision boosts speed">

#### I. Common Low-Precision Formats

| Precision | Bits | Range | Typical Scenario | Speedup |
|-----------|------|-------|-----------------|---------|
| **FP32** | 32-bit | 3.4×10³⁸ | Traditional training, precision-sensitive | Baseline |
| **FP16** | 16-bit | 6.5×10⁴ | General training/inference | **2-4×** |
| **BF16** | 16-bit | 3.8×10³⁸ | AI training preferred | **2-4×** |
| **TF32** | 19-bit | 3.4×10³⁸ | A100+ default format | **5-10×** |
| **INT8** | 8-bit | 2⁸ ≈ 256 | Quantized inference | **8-16×** |
| **INT4** | 4-bit | 2⁴ = 16 | Extreme inference | **16-32×** |
| **FP8** | 8-bit | Dynamic range | Hopper/Blackwell | **10-20×** |

---

#### II. Low-Precision Speedup Mechanism 1: Hardware Factors

We know that floating-point unit complexity grows with the square of bit width. That is, a larger bit count gives a larger and more complex floating-point unit. The transistor count of an FP16 multiplier is only **1/4** of an FP32 multiplier. So more low-precision floating-point units fit in the same area. More compute units give stronger compute ability.

FP16 data occupies only half the register space of FP32, so the same 256KB register file stores **twice the data**. Also, the 16-bit data bus needs half the bandwidth, so the same bandwidth carries **twice the data**. And the FP16 multiplier has lower latency, which allows higher frequency.

#### III. Low-Precision Speedup Mechanism 2: Memory Bandwidth Savings (50% Data Reduction)

We know that, at lower precision, model files with the same parameter count occupy less memory than at higher precision. For example, the **GPT-3 175B** parameters take FP32 = **700GB** and BF16 = **350GB**. **Activations**: the per-layer activation cache takes FP32 = 16GB and FP16 = **8GB**. **Gradients**: the backpropagation gradients take FP32 = 16GB and FP16 = **8GB**. Clearly, training memory at low precision is much lower than at high precision.

A simple **bandwidth calculation**: assume HBM2e bandwidth of 2TB/s. **FP32** transmits 50 billion parameters per second, and **BF16** transmits **100 billion parameters per second**, which is double.

So at low precision, weight loading time **drops multiplicatively**. The cache hit rate rises, because the same cache capacity holds more data. And VRAM can hold larger models, because 350GB of LLaMA-65B can run on 80GB of VRAM with BF16.

#### IV. Low-Precision Speedup Mechanism 3: Tensor Core Dedicated Acceleration

A Tensor Core is NVIDIA's **dedicated circuit** for low-precision matrix multiplication. It is not a scaled-down FP32, but a **rebuilt matrix engine**.

**Ampere Architecture Tensor Core Performance**:

| Precision | Peak Compute | Relative to FP32 CUDA Core |
|-----------|-------------|---------------------------|
| FP32 | 19.5 TFLOPS | 1× (baseline) |
| TF32 | 156 TFLOPS | **8×** |
| FP16 | 312 TFLOPS | **16×** |
| BF16 | 312 TFLOPS | **16×** |
| INT8 | 624 TOPS | **32×** |

Acceleration principles:

**Systolic Array**: Data flows through the array. Each unit completes 1 multiply-add per cycle. A 32×32 array completes 1024 operations per cycle.
**Weight Stationary**: Matrix weights preloaded into array registers, reducing data movement.
**Accumulator Optimization**: FP32 accumulator keeps precision, and inputs and outputs use low precision.

#### V. Speedup Mechanism 4: Parallelism Boost (Same Chip Area, Doubled Compute Units)

**Chip area optimization**: as mentioned earlier, higher-precision compute units are more complex. **1 FP32 CUDA Core** area ≈ 0.1 mm². **1 FP16 CUDA Core** area ≈ 0.05 mm² (50% saved). **1 INT8 CUDA Core** area ≈ 0.025 mm² (75% saved).

A unique **architecture design**: in the A100 SM, Tensor Cores reuse the register file. In **FP32 mode**, 64 CUDA Cores are active, at 64 FMA per cycle. In **FP16 mode**, 64 CUDA Cores plus **4 Tensor Cores are active**. They run 64 FMA plus **1024 matrix operations per cycle**.

In the same chip area, low precision integrates **4× compute units** and achieves **4× throughput**.

---

<img src="/images/chapter6/chapter6-6-6-12-6ac2ef.webp" width="800" alt="6-12-tensor core operations">

The key point: not all network components and training algorithms **suit low-precision processing**. Take matrix multiplication as an example. Mixed-precision matrix multiplication usually sets the inputs to 16-bit low precision, but the multiplication keeps **full 32-bit precision**. The reason: during **partial sum accumulation**, **intermediate computation needs a high-precision guarantee**, so the code uses FP32 accumulators. Tensor Cores output FP32 results at the end, and the code reduces them back to 16-bit when needed. So input data can use 16-bit storage, but accumulation needs 32-bit precision. Certain operations, such as exponential functions, need a larger dynamic range and suit the BF16 format. To keep model stability during low-precision training, you need extensive and careful engineering optimization. But when this is achievable and memory is the bottleneck, a switch from 32-bit to 16-bit directly doubles throughput.

### 6.6.3 Operator Fusion

Operator fusion achieves a 2-5× speedup by **removing intermediate result memory reads and writes and cutting Kernel launch overhead**.

<img src="/images/chapter6/chapter6-6-6-13-0408a3.webp" width="800" alt="6-13-operator fusion demo">

We can view **GPU compute units** as a factory: it takes square parts as input and outputs triangular parts. If compute ability rises but memory transfer bandwidth is limited, the new factory equipment cannot work at full load. This limitation acts like a conveyor belt with fixed capacity. The **memory-to-compute transfer rate** still limits overall performance.

Think of the left side of the left diagram as the **memory region**. Think of the right side as the **compute unit**. For an operation, we start with square data and move it from memory to the compute unit. We run operations to make a triangle, then move the triangle back to memory. Then we find that we need those triangle data again, so we feed them back into the compute unit. The triangle becomes a circle, and so on. Data shuttles back and forth between the compute unit and memory. This pattern appears when we do simple operations on a GPU one by one. We write each result back to global memory at once. Count the round trips for a single data block, and this approach is **extremely inefficient and generates enormous memory overhead**.

Now observe the **right-side** computation flow. These operations have no **dependencies**. So we directly transform square to triangle to circle to rectangle, then transfer the result back to **memory**. We keep all data resident in the compute unit the whole time.

This is the mental model of **kernel fusion**. When a series of operations processes the same data in sequence, do not write intermediate results back each time. Instead, complete all operations in one compute unit as much as possible, and transfer to memory **only when you must**. This is the **core idea of kernel fusion**.

<img src="/images/chapter6/chapter6-6-6-14-cfd50d.webp" width="800" alt="6-14-operator fusion example">

Suppose we write a neural network module: input $x$ and simultaneously output $\sin^2 x$ and $\cos^2 x$. The code is simple, but in PyTorch it generates this computation graph. First load $x$, then launch a CUDA kernel to compute $\sin x$. Then launch another to compute $\cos x$, then compute $\sin^2 x$ and $\cos^2 x$, and finally compute $\sin^2 x + \cos^2 x$. To complete these operations, data must transfer between memory and compute units many times. This is the left-side inefficient pattern in the figure above.

But these five operations have no complex dependencies and need only **small amounts of memory**. They can be completely **fused into a single operation**. They then complete all processing on a single GPU thread without writing **data back to global memory**.

**In essence**, operator fusion merges multiple consecutive operations **into a single CUDA kernel**. It also stops intermediate results from going to global memory.

### 6.6.4 Recomputation (Gradient Checkpointing)

**The core idea of recomputation is to use extra computation to avoid memory access.**

<img src="/images/chapter6/chapter6-6-6-15-550b9e.webp" width="800" alt="6-15-backpropagation algorithm">

We take the bottom-layer input data (yellow nodes), then propagate activations upward. These are also the yellow values on the tree. Then we backward-compute Jacobians. These are the green values on the edges. To compute gradients, we backpropagate, which needs multiplication operations. We combine the Jacobians with the activations and backpropagate the gradients. Think carefully: we must store those yellow values after forward propagation. After storage, the code fetches them from global memory and feeds them into the compute unit.

This process is inevitable. But it can cause massive memory I/O operations. However, we can avoid this.

<img src="/images/chapter6/chapter6-6-6-16-sigmoid-068389.webp" width="800" alt="6-16-three stacked sigmoids">

Suppose we stack three $sigmoid$ functions layer by layer. This is the **forward computation graph**. Compute the $sigmoid$ function, store the two $sigmoid$ activations S1 and S2, and obtain the output at the end. This is our **forward propagation process**. But the **backpropagation process** becomes tricky. When we build the backward computation graph, we call **S1 and S2** and receive gradients **back-propagated from the output end**. Then we push them through this backward computation process and obtain the gradient of $x$ at the end. To complete backpropagation, we need **three memory reads and one memory write**. In forward propagation, we need one read of $x$ and three memory writes for S1, S2, and the output. This step needs quite a number of **memory read and write operations**: **eight in total**.

**The core idea of recomputation is this**: do not store those activations in memory. Instead, **recompute them** during backpropagation. In the new forward propagation, **do not store S1 and S2**: input $x$, compute $sigmoid$, and obtain the output directly. Now we need only one memory read of $x$ (the input) and one memory write of the output. During backpropagation, no activations are ready. So we take the upstream signal $D_{out}$ and the input $x$ together for computation, which needs two memory reads. **Then we compute each $sigmoid$ function in the local memory of the streaming processor. We add them to the backward computation graph.**

Overall, this recomputation does not store S1 and S2, but recomputes them during backpropagation. This is a **trade-off between computation time cost and memory read and write time cost**. **Recomputation suits scenarios where computation cost is less than read and write cost**.

By recomputing S1, S2, and output values in real time in local memory, we avoid **global memory read operations**. We need only one memory write for dx at the end. We complete the same computation with only 5/8 of the memory accesses. The cost is that we **must recompute those three sigmoid functions**. But if **compute units were already idle because of memory bottlenecks**, this trade is worthwhile. It uses **surplus compute power to buy scarce memory bandwidth**.

### 6.6.5 Memory Coalescing

The **slow memory** in a GPU (global memory or DRAM) is extremely slow. To **improve speed, the hardware performs specific optimizations**.

<img src="/images/chapter6/chapter6-6-6-17-5cf62f.webp" width="800" alt="6-17-burst mode">

One DRAM hardware optimization: a memory read returns **the target value and an entire block of memory data**. This behavior is **burst mode**. Suppose you read the first value of a large memory block. Memory returns 0 and **all four values 0, 1, 2, 3 at the same time**.

The system divides each address space into burst segments. It returns the whole burst segment instead of only the target data. When the system addresses memory, data transfer to the amplifier is the most time-consuming step. The burst segment helps here: **once this step is complete, you can get large amounts of byte data without restriction**. Burst segment design exists to optimize this time-consuming data migration. **If memory access patterns are appropriate, memory access speeds up a lot**. For example, to read an entire data block, random access needs as many operations as the query length. But if you read the first value first, you get the entire burst segment at once. Then you read the 4th value and get the second burst segment at once. **Through carefully designed memory access strategies that extract only needed data from each burst segment, you reach 4× throughput in theory.** This is memory coalescing.
<img src="/images/chapter6/chapter6-6-6-18-af4ad5.webp" width="800" alt="6-18-coalescing memory access in same thread block">

When **all threads in a Warp are inside the same burst segment**, intelligent hardware and programming models group these queries. Then the system **stops querying 0,1,2,3 one by one**. A single query of 0 reads all four values from burst-mode DRAM at once. **Note that a Warp holds 32 ordered threads**, and these memory accesses occur in sync. Through optimization, the system gets all 4 bytes of data at once and raises **memory throughput by 4×**.

<img src="/images/chapter6/chapter6-6-6-19-8cfc68.webp" width="800" alt="6-19-matrix multiplication coalescing">

Take matrix multiplication as an example. Suppose there are two matrix access patterns. Row-major traversal means each thread processes one row. Column-major traversal means each thread processes one column. In practice, **the left-side column-major traversal pattern is very slow** because **the memory access cannot be coalesced**. In contrast, in the right-side row-major traversal the threads access consecutive memory addresses and enable **memory coalescing**.

The right side shows a matrix and its position in memory. Take matrix multiplication as an example and assume the matrix is stored in row-major order. Consider two thread access patterns:

**1) Each thread handles one entire row of the matrix**.
**2) Each thread handles one entire column of the matrix**.

When each thread handles one row, threads in the same Warp access memory addresses that are far apart. This access pattern cannot achieve memory coalescing, so memory bandwidth utilization is low and performance is poor. Each thread handles one column and accesses different column elements of the same row at the same time step. Then threads in the Warp access consecutive memory addresses. They achieve full memory coalescing and improve access efficiency a lot.

In memory layout terms, a group of threads sometimes accesses consecutive elements of the same row from left to right. These accesses all fall in the same memory burst segment or an adjacent one. So data loading needs only one or a few memory transactions.

But if thread access addresses are scattered across multiple non-consecutive memory burst segments, each access triggers an independent memory transaction. Then actual memory access speed falls far below theoretical bandwidth.

This difference in memory access order is a very low-level optimization detail, but it is very important in GPU programs. If the traversal order is wrong, performance often degrades by orders of magnitude.

### 6.6.6 Tiling

**The core idea of tiling is to reduce global memory access volume by grouping memory accesses.**

<img src="/images/chapter6/chapter6-6-6-20-edcb8e.webp" width="800" alt="6-20-matrix multiplication tiling">

Take the matrix multiplication example. **The original matrix multiplication algorithm has a serious problem**. Start from this simple matrix multiplication algorithm: the left side is the $M$ matrix, and the top is the $N$ matrix. To compute the matrix product, we traverse the rows of $M$ and the columns of $N$. We do inner product operations, and store the results in the $P$ matrix. The figure marks **the output storage position of each thread and its element access order**.

**Here the memory access is non-coalesced**: the **access order is non-consecutive** and includes **repeated** memory accesses. For example, the first thread accesses $M_{0,0}$, and then other threads access it again. $N_{1,0}$ is also read repeatedly across different threads. Multiple threads read these values from global memory again and again, which can cause severe performance degradation. The right-side table shows this.

The question is whether we can avoid excessive global memory reads and writes. The ideal approach: spend some time loading data blocks from global memory into fast shared memory. Then complete substantial computation in shared memory, and process the next data block. This approach reduces global memory access.

<img src="/images/chapter6/chapter6-6-6-21-tiling-c9578d.webp" width="800" alt="6-21-matrix multiplication tiled">

In matrix multiplication, we divide both the $M$ and $N$ **matrices into multiple tiles**, such as **2×2 sub-matrices**. First, load the top-left $M_{0,0}$ tile and $N_{0,0}$ tile into **shared memory** (both 2×2 small matrices) and compute a partial sum. After we process these two data tiles, we can load **new data tiles** here. Then we use the already-loaded $M_{0,2}$ and $N_{2,0}$ tiles in shared memory to repeat the computation and accumulate partial sums into $P$. We integrate and reduce global memory access volume. We load as much data as possible into shared memory at once. We perform all sub-matrix operations on a single data tile, then process the next data tile.

Another advantage: because we load **complete data tiles**, we can **traverse these sub-matrices in any order**. Take column-major or row-major as examples. We then achieve **memory access coalescing** when we load data tiles from global memory into shared memory. The tiling access strategy brings performance improvements in many ways.

<img src="/images/chapter6/chapter6-6-6-22-cbe276.webp" width="800" alt="6-22-matrix multiplication tiling mathematical analysis">

Now we can do mathematical analysis of tiled computation. Suppose matrices $A$, $B$, and $C$ are three $N×N$ square matrices, with tile size $T$. For N×N matrix multiplication with the non-tiled approach, the code reads each input element from **global memory** each time. So each element is read $N$ times. With tiled computation, global memory reads occur at **tile granularity**. Each input element's global memory reads drop to $N/T$ times, and within each tile, $T$ reads occur. **Although the total read count for matrix multiplication cannot drop, we move reads to high-speed shared memory. Then we match $T$ shared memory reads with $N/T$ global memory reads**. When shared memory can store larger tiles, this change reduces global memory data reads by a factor of $T$.
<img src="/images/chapter6/chapter6-6-6-23-tiling-e38e5e.webp" width="800" alt="6-23-tiling complexity">

The tiling strategy is very complex, and it is one root cause of confusing GPU and matrix multiplication performance behavior. Suppose we use a regular tile size of 128. When we process a complete 256-size matrix, it works well, and 2×2 tile data loads smoothly. But suppose we use a tile size of 257 in the column direction. Then **six tiles are needed to cover this matrix, and the two right-side tiles hold no data**. The problem is that the hardware assigns each tile to a **Streaming Multiprocessor (SM)**. Each tile matches a thread block, and **threads execute operations inside their own tiles**. So those two right-side tiles perform almost no computation, and the matching SMs stay essentially idle.

If we meet computation bottlenecks, we want to spread the load evenly across SMs. So we must **optimize tile sizes** to avoid such situations. But many complex factors set the tile size. We must achieve memory access coalescing without exceeding shared memory capacity, so tiles cannot be too large. We must partition the matrix dimensions, ideally evenly or near-evenly divisible, and avoid very low SM utilization.

Another deep and complex issue is the **interaction between tile partitioning and burst transfer segments**. Suppose the matrix layout is very regular and each **burst transfer segment** aligns perfectly with the tiles. To read this tile, the hardware fetches only **four different burst transfer segments to load the entire tile**. But if we add one element at the end, the matrix layout causes **burst transfer segment misalignment**.

For instance, in the figure above, the first row of a loaded tile still loads as one burst transfer segment. But the second row splits across two different burst transfer segments and needs **two reads**. So on. **One extra element at the end** doubles memory access volume, because the burst transfer segments fall out of alignment. In essence, if the tile or **matrix dimensions are not integer multiples of burst transfer segments**, this misalignment happens easily. Then memory access volume doubles. The solution is **padding** to make matrix dimensions regular, which realigns burst transfer segments with tile sizes. These are very low-level concerns, but to get full matrix multiplication performance, you must consider these details. If you ignore them, you can meet performance traps during real execution.

## 6.7 Flash Attention

<div align="center">
<img width="1188" height="438" alt="FlashAttention V1" src="/images/chapter6/chapter6-att-947f2883-e686-4b5e-afa5-90f8fa2caa95.png" />
   <p>Figure 6.24 FlashAttention V1 Schematic</p>
</div>

Standard Transformer Attention has $O(N^2)$ compute and memory complexity for sequence length $N$. The performance bottleneck usually comes from frequent access to High Bandwidth Memory (HBM), not from pure computation overhead. *Although some approximate attention methods improve performance by reducing theoretical complexity, GPU kernel scheduling overhead and irregular memory access block speedup. These methods often struggle to reach it.*

FlashAttention does not change the asymptotic computational complexity of Attention (FLOPs stay at $O(N^2)$). It uses a **tiling** strategy to complete tiled $QK^T$, online softmax, and $V$ accumulation fully in on-chip SRAM. It then **avoids writing the complete Attention matrix to HBM**. This method reduces HBM access count and improves data reuse, which raises computational density. In practice, it often moves Attention computation from bandwidth-bound to near compute-bound, with significant performance gains on real GPUs.

>FlashAttention is mathematically equivalent to standard attention, except for floating-point error. It is an exact rearrangement, not approximate computation. **Try running [FlashAttention.ipynb](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/zh/chapter6/Flashattention.ipynb) to compare FlashAttention and standard Attention computation results.**

<div align="center">
<img width="1080" height="370" alt="FlashAttention benchmarks" src="/images/chapter6/chapter6-att-bf311647-581d-4608-b357-1dd43d4d62d3.png" />
   <p>Figure 6.25 Left: Forward+Backward runtime. Right: Attention memory usage.</p>
</div>

The analysis in Figure 6.25 shows that different Attention implementations have similar runtimes. But the memory footprint of FlashAttention is clearly lower, at roughly half that of other implementations. Therefore, in long-sequence scenarios, FlashAttention has better scalability and higher resource utilization efficiency.

### 6.7.1 FlashAttention V1 Computation Principle

Here Q, K, and V are all $\in \mathbb{R}^{N \times d}$, where N rows are token structure and d columns are token feature attributes. Also, $i \in N, j \in d$. Below is the underlying computation process that supports causal modeling with a mask:

```text
# Initialization
m_i = -inf
l_i = 0
O_i = 0
for each Q block i:
    load Q_i
    m_i = -inf      
    l_i = 0         
    O_i = 0         

    for each K,V block j:
        if causal and j > i:
            continue

        load K_j, V_j
        S_{ij} = Q_i @ K_j^T      # (B_r, B_c)

        if causal and i == j:
            apply mask to S_{ij}

        # softmax accumulation → reduction
        update m_i, l_i, O_i (online softmax)

    write O_i to HBM
```

>Why does FlashAttention V1 need tiling (tile/block)?
>
>In a GPU, the main bottleneck of Attention computation is **cache (SRAM) capacity and compute bandwidth**. Direct computation of $Q K^T$ makes an $N \times N$ intermediate matrix. When $N$ is large, it cannot fit entirely in cache, and frequent HBM access raises cache pressure. The **core idea** of FlashAttention is this: through tiled computation, cut global memory access, improve cache utilization, and keep stability. The specific approach: process small tiles that fit in SRAM and perform softmax accumulation at the same time. This step reduces global memory access pressure a lot.

Concrete example:

- Suppose the Q, K shapes are $1024 \times 512$.
- Partition Q into 8 tiles by rows, each tile $128 \times 512$. Partition $K^T$ into 8 tiles by columns, each tile $512 \times 128$.
- Each time only compute a $128 \times 128$ sub-matrix in SRAM and accumulate results, until completing the entire $Q K^T$ and $Q K^T V$ computation.

### 6.7.2 Online Softmax

Online softmax is mathematically completely equivalent to standard softmax, and both need global normalization. The difference is that `online softmax` uses streaming computation. It updates the current maximum value and normalization factor (exponential sum) during traversal. So it does not need to store complete intermediate results. This streaming property enables natural integration with tiled computation. In FlashAttention, the code computes Attention scores tile by tile. Maximum values and normalization factors update across tiles for cross-tile global normalization.

**Online softmax's detailed role in FlashAttention V1 computation:**
```text
m_{ij} = rowmax(S_{ij})
m_new = max(m_i, m_{ij})

l_i = exp(m_i - m_new) * l_i 
  + sum(exp(S_ij - m_new), axis=1)

O_i = exp(m_i - m_new) * O_i 
  + exp(S_{ij} - m_new) @ V_j

m_i = m_new
O_i = O_i / l_i
```

*Thus, online softmax becomes the key component that enables FlashAttention V1 to complete exact Attention computation. It does not build the entire attention matrix explicitly.*

---

### 6.7.3 FlashAttention V2: Tensor Core-Oriented Parallel Optimization

FlashAttention V1 solved the attention computation memory bottleneck through tiling and online softmax. But its loop order and parallel strategy did not fully use the peak throughput of Tensor Core matrix multiplication in modern GPUs. This gap was largest on A100 and later architectures. V2 keeps V1's core ideas, but it restructures the algorithm deeply to achieve **more efficient parallelism** and **lower non-matrix-multiplication overhead**.

#### FlashAttention V2's Core Improvement: Tiled Parallelization of Q

In FlashAttention V1, computation uses an **outer loop over $Q$ tiles, inner loop over $K,V$ tiles** pattern. For each $Q_i$, the algorithm loads all $K_j, V_j$ tiles in sequence and accumulates attention results through the online softmax mechanism. This approach avoids explicitly building the complete attention matrix and reduces HBM access count, which improves `IO efficiency`. But the process includes **cross-tile online normalization and rescaling operations (max, exp, rescale)** that form a `data dependency chain`. So execution shows an alternating pattern of `matmul → reduction (normalization) & scalar update → matmul → reduction & scalar update...`. **These non-matmul operations cut Tensor Core utilization and limit operator fusion and parallel scheduling efficiency.**

FlashAttention V2 **does not change the basic data loading order of $Q$ outer, $K,V$ inner**. This statement holds from the computation point of view of a single thread block. Its optimization focus is to restructure the parallel strategy and reduction method. It also eases the performance problems caused by the `data dependency chain` above:

- It changes the original "one $Q_i$ matches one thread block that scans all $K,V$ in sequence" approach. It instead **partitions the same $Q_i$ across the $K,V$ dimension, processed in parallel by multiple thread blocks (split-KV parallelism)**.
- It keeps the mathematical form of online softmax, but through **tiled parallel computation and cross-thread-block reduction**. This turns the original "serial dependency processing" along the $K,V$ dimension into **parallel computation plus end-stage reduction**. That change raised parallelism and hardware utilization.

```text
for each Q block i in parallel:              # V2's core: Q dimension parallel
    load Q_i into SRAM                      

    # Initialize
    m_i = -inf                             
    l_i = 0                                
    O_i = 0                               

    for each K,V block j:
        load K_j, V_j into SRAM             

        S_ij = Q_i @ K_j^T                  # Tensor Core
        m_ij = rowmax(S_ij)                
        m_new = max(m_i, m_ij)
        
        # Rescale old accumulation
        alpha = exp(m_i - m_new)           
        P_ij = exp(S_ij - m_new[:, None])   
        l_ij = rowsum(P_ij)               

        # Update normalization factor
        l_new = alpha * l_i + l_ij         

        # Update output (core optimization point), online softmax accumulation
        O_i = (alpha[:, None] * O_i) + (P_ij @ V_j)
        m_i = m_new
        l_i = l_new

    # End-stage reduction
    O_i = O_i / l_i[:, None]
    write O_i back to HBM
```

**Reasons for the V1 to V2 performance improvement:**

(1). **Reduce non-matrix computation interference with execution (not reduce its total amount)**

In V1, each processed $K, V$ tile needs online updates to the current statistics ($m_i, l_i$) and rescaling of the accumulated output. These scalar and vector operations mix between matrix multiplications often, and they form a computation data dependency chain.

(2). **V2 does not reduce the mathematical count of these operations (still $T_q \times T_{kv}$ level)**

V2 turns the serial dependency along the $K,V$ dimension into parallel computation. *This change reduces the blocking of these non-matmul operations on execution scheduling and improves overall throughput*.

(3). **Improved Tensor Core utilization (from scheduling and parallel restructuring, not "batch submission")**

$Q_i K_j^T$ and the later $P_{ij} V_j$ are always matrix multiplications, and V1 and V2 do not change the operator level. Performance differences come mainly from execution patterns:

- In V1, **online softmax's per-tile dependency** makes matmul and scalar updates alternate. This limits the sustained working ability of the Tensor Core.
- V2, through **more parallel thread blocks (especially split-KV)**, lets more matmuls proceed at the same time across SMs. This raises **Tensor Core overall occupancy**.

>Note that **SM overall occupancy is not equivalent to compute unit utilization**. Even if thread blocks fill the SMs, Tensor Cores and other execution units can still idle. This idle state happens when synchronization waits exist between data loading and computation. FlashAttention V3 was proposed against this background. It **introduces asynchronous execution and pipeline mechanisms to improve computation and data transfer overlap and reduce hardware idle time**.

So the essence of V2's improvement is this: **more parallel matmul plus less serial dependency**. It is not "batch-submitted" matmul inside a single thread.

> One-sentence comparison of V1 and V2: FlashAttention V2's essence is not to reduce FLOPs. It rewrites "online softmax's temporal serial dependency" into "spatial parallelism."

#### Tile Size and Hardware Adaptation

V2 made fine adjustments to tile sizes to match GPU SRAM capacity and register resources. Take the A100 as an example: each SM has 192KB of shared memory. V2 selects $B_r$ ($Q$ tile rows) and $B_c$ ($K, V$ tile rows) so that $Q_i, K_j, V_j$ and intermediate statistics fit fully in shared memory. It leaves margin for register spilling. For typical configurations (sequence length 4096, head dimension 128), V2 sets $B_r$ to 128 and $B_c$ to 128. Each tile's computation matches the A100 Tensor Core instruction granularity exactly.

**Performance**

- **Speedup**: On the A100, for sequence lengths 512-16k, V2 averages **1.7~2.0×** acceleration vs V1. It reaches **8~10×** vs the PyTorch standard implementation.
- **Memory footprint**: Consistent with V1, still $O(N \cdot d)$, but the maximum supported sequence length expands because of the computational efficiency improvement. A single 40GB A100 can train a 32k length model with stability.
- **Hardware adaptability**: V2's optimization strategy is equally effective for Ampere and later architectures, like the H100. It lays the efficient parallelism foundation for the next version (V3).

FlashAttention V2 improves parallelism in the sequence dimension and optimizes computation scheduling. This raises Tensor Core utilization a lot while keeping V1's IO-awareness features. It **pushes the overall throughput of attention computation to higher levels**. This improvement makes long-context Transformer training and inference more efficient in single-card or resource-constrained environments. It is now an important optimization component in modern high-performance Transformer systems. Various LLM engineering implementations adopt or reference it, including Llama 2 and GPT-4.

---

### 6.7.4 FlashAttention V3: Asynchronous and Low-Precision Optimization

FlashAttention V2 approached the theoretical limits of the Tensor Core on the A100 and other Ampere-architecture GPUs. But the H100 (Hopper) architecture introduced new features. These are an **asynchronous execution model** that supports full overlap of computation and data movement. They also include the **WGMMA (Warpgroup Matrix Multiply-Accumulate) instruction** and **native FP8 support**. V3 is the product of deep optimization for these hardware features. It aims to make attention computation reach **near-peak throughput** on the H100. It also aims to use the compute dividend of low-precision formats fully.

#### FlashAttention V3's Core Improvement: Asynchronous WGMMA Pipeline

FlashAttention V3 **is not built on changes to the "Q outer, K/V inner" loop order**. Instead, on top of V2's existing parallel and reduction framework, it rebuilds the underlying execution mechanism. Its core improvement is the introduction of NVIDIA Hopper's asynchronous computation ability, for example on the H100. It organizes the computation flow as a **producer-consumer pipeline**.

The core idea uses the asynchronous instructions of the Hopper architecture, such as TMA data movement and WGMMA matrix multiplication. It achieves:

- Decoupling of data loading (global to shared memory) from the Tensor Core.
- **Cross-warp-group pipeline parallel execution**: while computing one block, prefetch data for the next block.

**This design cuts SM idle cycles caused by data waiting. It makes GPU execution cycles closer to the ideal sustained computation state.**

```text
# Initialize double buffer
buffer_K[2], buffer_V[2]

for each Q block i:
    load Q_i

    async_load(buffer_K[0], buffer_V[0])

    for j in range(num_blocks):

        curr = j % 2
        next = (j + 1) % 2

        # Producer, preload next block
        if j + 1 < num_blocks:
            async_load(buffer_K[next], buffer_V[next])

        # Consumer, compute using current buffer
        S_ij = wgmma(Q_i, buffer_K[curr])

        update m_i, l_i   # softmax reduce

        O_i += wgmma(P_ij, buffer_V[curr])

        # Only sync when necessary (avoid stall)
        wait_for(buffer_K[next])

    write O_i
```

**WGMMA (Warpgroup Matrix Multiply-Accumulate)** is a new instruction type that the H100 introduced. It organizes a group of warps (32 threads) into a warpgroup (4 warps, 128 threads in total). It also supports **asynchronous execution** at the hardware level. V3 splits the $Q_i K_j^T$ matrix multiplication into multiple WGMMA instructions. While these run in Tensor Cores, the CPU can keep issuing later data loading instructions. This achieves **full overlap** of computation and data transfer. Through carefully designed pipeline stages (usually 2-3 levels), V3 raises SM utilization from **about 60% in V2 to above 80%**.

#### H100's FP8 Low-Precision Support and Mixed Precision

The 4th-gen Tensor Core of the H100 has **theoretical FP8 throughput twice that of FP16**. For example, the H100 SXM FP8 peak is about 1979 TFLOPS vs 989 TFLOPS for FP16. V3 supports FP8 input natively, but it must solve **numerical stability** problems in attention computation, because softmax is precision-sensitive.

Therefore, V3 uses a **mixed precision strategy** to raise performance:

The matrix multiplication $QK^T$ uses FP8 execution and uses Tensor Core high throughput fully. The **accumulator** keeps FP16 or BF16 precision, which avoids precision loss from FP8 accumulation. The **Softmax computation** is promoted to FP32 to keep the numerical stability of exponential operations. Exponential and division in softmax overflow easily at low precision. Meanwhile, the output $PV$ can optionally convert to FP8 to match subsequent layers.

Also, V3 manages **dynamic scaling factor** values. FP8 has a limited representable range (E4M3 about -448 to 448, E5M2 about -57344 to 57344). So the code must set scaling factors from the input range before it computes $QK^T$ and prevent overflow. V3 computes scaling factors for each tile dynamically. It passes them through the pipeline and keeps FP8 computation precision equal to FP16.

#### Tile Layout and Register Optimization

Each H100 SM has 256KB of shared memory, more than the A100's 192KB. It has a more abundant register file as well. V3 readjusts tile sizes $B_r$ ($Q$ tile rows) and $B_c$ ($K, V$ tile rows) for H100's WGMMA instruction granularity and shared memory capacity. WGMMA requires matrix dimensions to be multiples of 64. Under a typical configuration (sequence length 8192, head dimension 128), $B_r$ is 128 and $B_c$ is 64. This setting aligns each warpgroup's matrix multiplication with shared memory banks exactly.

More importantly, V3 controls register usage with care to **avoid register spilling** to local memory (L1 cache). By keeping intermediate statistics ($m_i, l_i, O_i$ partial accumulation) resident in registers as much as possible, V3 reduces unnecessary memory access. This improves pipeline efficiency further.

**Performance: computational efficiency and speed, long-sequence capability all improved**

- **Computational efficiency**: On the H100 SXM with FP8, V3's TFLOPS utilization reaches **75%~80%**, which approaches the theoretical peak. This result means attention computation is almost no longer limited by memory bandwidth, but fully computation-driven.
- **Speedup**: Compared to V2's FP16 implementation on the H100, V3's FP8 version is about **1.5~2× faster**. Even at the same FP16 precision, V3's asynchronous optimization brings about **1.3×** acceleration.
- **Long-sequence capability**: On sequences of 128k and even 1M length, V3 keeps very high throughput. This result cuts the training and inference costs of ultra-long-context models a lot. A single H100 80GB card can train a 256k-length model with stability.

FlashAttention V3 is a paradigm of algorithm-hardware co-design. It decouples data loading and computation through an **asynchronous WGMMA pipeline**. It releases H100 low-precision compute power through **FP8 mixed precision**. It also removes memory bottlenecks through fine **tile layout and register optimization**. This series of improvements means attention computation is no longer a barrier to Transformer long-context scaling. It is now a "high-performance component" that uses hardware limits fully. V3 directly supports the engineering implementation of current industrial 100k to 1M context window LLMs.

>Summary of FlashAttention development:
>- V1 solved the IO bottleneck.
>- V2 solved parallel scheduling and GPU utilization.
>- V3 solved computation-memory-access overlap (SM work efficiency).
>
>In one sentence: from "reducing memory bandwidth bottleneck" to "improving parallel scheduling and GPU utilization" to "computation-memory-access overlap."

---

## 6.8 PagedAttention

<div align="center">
<img width="1362" height="276" alt="Traditional KV Cache Distribution" src="/images/chapter6/chapter6-att-3ba4f70d-6c25-4c31-b4a2-5de6da8570cd.png" />
   <p>Figure 6.26 Traditional KV Cache Distribution</p>
</div>

**In traditional KV Cache management, each request sequence is usually given a logically contiguous cache space**. The space holds its historically generated Key/Value states. The actual generation length is hard to predict though. So this static pre-allocation strategy causes memory utilization problems. When the reserved space exceeds the actual generation length, `internal fragmentation` occurs: allocated but unused memory space. At the same time, different requests have inconsistent lifecycles and release times. So memory can hold many scattered free blocks. At this point the total free capacity is sufficient, but it cannot provide a large enough contiguous cache block. So `external fragmentation` occurs for a new sequence.

<div align="center">
<img width="800" height="480" alt="Memory Footprint Analysis" src="/images/chapter6/chapter6-att-61ad87a3-7544-477e-84cc-2c385589f2e0.png" />
   <p>Figure 6.27 Memory Footprint Analysis</p>
</div>

The fragmentation problems above reduce the overall utilization efficiency of GPU High Bandwidth Memory (HBM) a lot. To **ease this problem at the system level**, PagedAttention uses operating system paging mechanisms. It splits the KV Cache into fixed-size pages and does indirect address mapping through a page table. Then a logically contiguous KV store no longer depends on physically contiguous memory, which reduces fragmentation and improves memory utilization.

### 6.8.1 PagedAttention Principle Analysis

In standard autoregressive (AR) inference, **each newly generated token produces corresponding K and V**. The system appends them to the KV cache in chronological order. Logical order matches temporal order strictly, while physical storage order depends on the implementation strategy. To **keep efficient GPU access and CUDA kernel memory access patterns (such as memory coalescing)**, implementations usually organize the KV cache as contiguous tensors. They pre-allocate based on a preset maximum sequence length upper bound. But **different requests have very different actual generation lengths, and GPU memory allocators do not support low-cost dynamic expansion**. So this maximum-length-based contiguous pre-allocation strategy produces internal and external fragmentation with ease.

Let us show the problems of contiguous physical memory in standard AR with an example. Suppose each request reserves contiguous KV cache physical space by a maximum length of 2048 tokens:

$$
[ K_1 | K_2 | K_3 | ... | K_{2048} ]
$$

Suppose multiple requests of different lengths exist at the same time. Say request A generates 128 tokens, request B 1024 tokens, and request C 300 tokens:

```
Request A: 128 tokens
Request B: 1024 tokens
Request C: 300 tokens
```

Then the problems become clear. **Internal fragmentation** appears as follows. Each request occupies 2048-length contiguous physical space in advance, but actual usage is far less. So a large amount of remaining space goes to waste, and request C wastes more than 1700 tokens of capacity. **External fragmentation** appears as follows. Memory holds many scattered small free blocks, but **no single contiguous region is available**. This problem is severe on a GPU. The system cannot allocate the fragmented free memory to new requests.

**PagedAttention**, proposed by vLLM, addresses these problems precisely. It stops static contiguous storage and starts dynamic paged management. **The core idea is to split the KV cache into fixed-size blocks (Pages)**. Each Page holds the KV storage for 16 tokens, for example. Through a Block Table, PagedAttention **maps the KV of logically contiguous tokens to physically possibly non-contiguous storage blocks**. This mapping raises memory space utilization as much as possible. For example, the system can map three logically contiguous token segments (1–16, 17–32, 33–48) through the page table. They go to the physical addresses Block7, Block2, and Block19, which are physically not adjacent.

**Why does this remove the need for contiguous physical space?** During Attention computation, the system reads KV block by block from the page table. **For each block, it first looks up the page table for the matching physical block, then does the read operation**. As long as the page table keeps the mapping correct, the read sequence logic stays correct. This holds even when physical addresses are non-contiguous. The whole flow becomes:

```
for each block:
    Look up page table
    Find corresponding physical block
    Read
```

More importantly, this memory allocation process is **on-demand and dynamic**. As the actual generated token count of a request grows, the system allocates new pages step by step. It does not reserve an entire block of space upfront.

PagedAttention moves memory management from **request-unit static reservation to token-unit dynamic allocation**. Through physical address non-contiguous mapping, it solves the severe internal fragmentation problem in standard AR that maximum-length reservation causes. Take the 300-token request example again, with each Page = 16 tokens:

- Required Page count: $300 / 16 = 18.75$, rounded up needs **19 Pages**.
- Allocated physical space: $19 \times 16 = 304$ tokens capacity.
- Waste: only $304 - 300 = 4$ tokens.

In contrast, standard AR reserving 2048 length wastes $2048 - 300 = 1748$ tokens. vLLM reduces memory waste from more than 1700 tokens to single digits. It achieves orders-of-magnitude improvement in concurrent throughput on the same GPU.

A simple dining analogy helps understanding. **Standard AR is like a "fixed-price full banquet"**. No matter how much you eat, you must reserve space for 2048 dishes. Eat 300 and leave, and the remaining 1748 can only go to waste. Memory stays occupied and cannot be reused. **PagedAttention is an "on-demand buffet"**. Every 16 tokens is one plate, and you finish one plate before you take the next. Empty plates can go to other diners at once, because memory is dynamically reclaimable and reusable.

So the waste scale of traditional AR is $O(\text{max\_seq\_len})$, while PagedAttention's waste stays at the $O(\text{page\_size})$ level. This improves memory utilization and concurrency capability a lot.

In summary, we can summarize PagedAttention's working principle as:

```
Virtual Address → Page Table → Physical Address
```

At the source code level of vLLM, its mapping logic is:

```
Request ID + Token Offset → Logical Block Index → Block Table Lookup → Physical Memory Base → Offset Read
```

### 6.8.2 FlashAttention vs. PagedAttention Comparison

PagedAttention and FlashAttention both aim to improve LLM inference performance, but their optimization dimensions are fundamentally different.

**FlashAttention mainly focuses on IO complexity within a single forward computation**, so it belongs to operator-level micro-optimization. Through tiled computation (tiling) and online Softmax (log-sum-exp streaming) techniques, it avoids explicitly building the complete $QK^T$ intermediate matrix. It then reduces data round-trips between HBM and SRAM a lot and lowers memory bandwidth pressure and access latency. In short, FlashAttention solves the **"compute faster"** problem.

**PagedAttention focuses on memory management efficiency across the entire generation lifecycle**, so it belongs to system-level macro-design. It does not change the mathematical computation formula of Attention. Instead, it organizes the KV Cache as fixed-size physical blocks (pages). It decouples logical order from physical order through a logical block table. This paging structure eases memory fragmentation, supports dynamic batching and long-context inference, and improves memory utilization and concurrent throughput. PagedAttention solves the **"store more efficiently"** problem.

Their differences become clearer across several key dimensions. In optimization target, FlashAttention **focuses on single forward-pass IO complexity**. PagedAttention **focuses on memory management across the entire generation lifecycle**. In time scale, the former is micro-level (operator-level) optimization, and the latter is macro-level (system-level) optimization. In impact scope, FlashAttention acts on the attention kernel itself, while PagedAttention manages the KV Cache lifecycle. Also, FlashAttention affects both training and inference, while PagedAttention applies only to inference. FlashAttention does not depend on decoder-only architecture, while PagedAttention has a strong dependency on it.

In actual inference frameworks, such as vLLM, people usually **use the two together**. This **improves single-request latency and overall throughput at the same time**. But note that PagedAttention introduces a non-contiguous physical layout of the KV cache through indirect addressing. This layout can break FlashAttention's assumptions about contiguous memory access and memory coalescing. So when people use the two together, FlashAttention kernels usually adapt with a page as the minimum streaming computation unit. They also make sure block_size is close to tile_size to keep shared memory utilization and memory access efficiency.

---

## 6.9 Domestic GPU Overview

Domestic GPU performance metrics are already quite impressive, especially in the FP16 compute power that AI training needs. Leading products reach or approach international mainstream levels there. More importantly, multiple real LLM training scenarios have tested these compute abilities. Domestically, there is still distance to cover at the top-tier compute card level, but self-sufficiency is achievable at mid-to-high-end tiers. Currently, domestic GPUs have developed mainly in the compute card direction. They invest relatively little in consumer graphics cards for PCs or gaming.

### 6.9.1 Muxi Technologies

Muxi Technologies is an important force in the domestic GPU space, with **2025 revenue exceeding 1.6 billion RMB**. It has moved from technology validation to scaled commercial deployment. The current main product is the **XiYun C Series** train-inference unified GPU, and next-generation products are already in the pipeline.

In the XiYun product line, the **XiYun C500 Series** has reached mass production. As the 2025 main product, it targets NVIDIA **A100** and is positioned for AI training and inference. The **XiYun C600 Series** has performance between the A100 and the **H100**. It entered risk production at the end of 2025, with formal mass production expected in H1 2026. The next-generation flagship **XiYun C700 Series** targets NVIDIA **H100** directly. It started in April 2025, with tape-out planned for H2 2026.

### 6.9.2 Baidu Kunlun Chip

The Baidu Kunlun Chip is one of the earliest players in the domestic AI chip space. Its predecessor was the Baidu internal Intelligent Chip and Architecture Department, established in 2011. So it is a "veteran" of domestic AI chips. Huawei Ascend uses a "system architecture compensating for individual process nodes" approach, and Biren focuses on GPGPU. Kunlun differs: its advantage is that **Baidu real business scenarios refined it**. It was also tested heavily internally before it entered the external market.

At the product level, the current main chip **Kunlun Chip P800** launched in 2024 and is heavily deployed. It uses a 7nm process, and **FP16 compute reaches 345 TFLOPS**, which is **2.3× that of NVIDIA H20**. In a single-machine 8-card configuration, the DeepSeek all-in-one machine delivers **2 PFLOPS (FP16)** peak compute. Looking forward, Kunlun has planned multiple new products. **Kunlun Chip M100** targets large-scale inference scenarios and emphasizes extreme cost-performance, and it launches in **2026**. **Kunlun Chip M300** targets ultra-large-scale multimodal model training and inference, planned for **2027**. Meanwhile, **Tianchi 256 Super Node** and **Tianchi 512 Super Node** (supporting 256-card and 512-card interconnect respectively) appear in **2026**. The 512-card super node can complete trillion-parameter training on a single node and achieve more than 50% overall performance improvement.

From market shipments, Kunlun has secured the #2 domestic position. According to the IDC **2024 China Accelerated Computing Chip Shipment Report**, NVIDIA holds 70% share with over 1.9 million units. Huawei Ascend shipped 640K units and ranked #1 domestically. **Kunlun shipped 69K units and ranked #2 domestically**, followed by Tianshu Zhixin (38K units) and Cambricon (26K units).

#### Software Ecosystem and Commercial Deployment

In the software stack, Kunlun supports mainstream AI frameworks deeply. Chips come with the **Baidu PaddlePaddle** framework pre-installed and also support **TensorFlow, PyTorch** seamless migration. They provide a "CUDA-like" programming environment, which reduces developer migration costs a lot.

In cluster capability, Baidu AI Cloud lit up a **30,000-card cluster** this year based on the Kunlun P800. It can support multiple hundred-billion-parameter LLM trainings at the same time. This cluster is an important milestone for domestic AI compute clusters. Future plans will expand the cluster scale from 30K cards to the **million-card level**.

In commercial deployment, Kunlun has moved from Baidu internal use to the external market and covers more than 100 customers. In the carrier sector, Kunlun won **billion-RMB-level orders** in China Mobile's 2025–2026 inference equipment procurement. It ranked first in all three bid packages. In finance, China Merchants Bank needed only 32 servers to complete full-parameter training of a hundred-billion-parameter model. Energy, manufacturing, and research sectors also have scaled applications. Typical customers include **China Southern Power Grid, Geely Auto, China Iron & Steel Research Institute, National Pipeline Network**, and others.

### 6.9.3 Haiguang (Hygon) Information

Haiguang Information is a domestic computing enterprise that **started with X86 CPUs and later rose with DCUs (Deep Computing Units)**. Its uniqueness is that both the CPU and DCU product lines reach market mainstream levels. This forms a "CPU+DCU" heterogeneous coordination competitiveness.

**Haiguang Information Technology Co., Ltd.** was established in 2014 and listed on the STAR Market in August 2022. It is headquartered in Tianjin and focuses on high-end processor R&D, design, and sales. Unlike many pure AI chip companies, Haiguang has two complete product lines. One line is based on the x86 architecture (**Haiguang CPU**). It is used mainly in servers and workstations, compatible with the vast x86 ecosystem. The other line is based on the GPGPU architecture (**Haiguang DCU**). It serves as deep computing units for AI training and high-performance computing. This "dual-core" layout covers both general-purpose computing markets and the AI computing track.

#### Core Product: DCU Series

The Haiguang DCU is its AI computing core, and it has completed three generations of product iteration. The first-generation **Shensuan No.1** used a 7nm process and had FP16 compute of about 90 TFLOPS with 32GB HBM2 memory. It reached commercial deployment in 2021. The second-generation **Shensuan No.2** used a 7nm+ process and improved FP16 compute to about 180 TFLOPS. It had 512GB memory capacity and 1.5TB/s bandwidth. When it released in 2023, its performance already matched 80% to 90% of the A100. The current flagship **Shensuan No.3 BW1000** uses a 5nm process and has FP16 compute above 400 TFLOPS. It has 64GB HBM2e memory. Its performance is about 50% of the H800. According to industry testing, the measured usable single-card performance of the BW1000 reaches about 87% of the targeted product. Even more impressive: in CAE simulation, 256 DCU cards achieved more than 700× acceleration compared to 4116 nodes and 130K CPU cores.

#### Software Ecosystem: CUDA-like and Seamless Migration

The software strategy of the Haiguang DCU is very pragmatic: **compatibility with existing ecosystems and lower migration costs**. The DCU uses the GPGPU architecture and is compatible with a "CUDA-like" programming environment. It supports mainstream AI frameworks like PyTorch and TensorFlow. It has already integrated more than 2000 operators, with **operator coverage above 99%** of CUDA. The self-developed DCU Toolkit supports HIP interface conversion. So CUDA code can move to the Haiguang platform with **migration cost reduced by more than 70%**. Meanwhile, the Haiguang DCU is fully adapted to major domestic and international LLMs. **On the day DeepSeek releases new models, the DCU can achieve adaptation and deep optimization**.

#### Real Application Cases

The Haiguang DCU has reached scaled deployment across multiple key industries. In finance, a national joint-stock bank used the Haiguang DCU for AI domestic technology transformation and intelligent document parsing. Its OCR recognition matches the comparable level of NVIDIA, with deployment in credit review, due diligence analysis, and other scenarios. Zhongke Jincai built an AI risk control system on the Haiguang DCU. It achieved real-time transaction analysis latency below 10ms, 15× faster than CPU solutions. In research, the Information Superhighway Platform was first to launch BW1000 computing clusters. It supports R&D of more than 50 industry LLMs. In aviation, Unisplendour delivered an all-in-one machine with a "Haiguang No.4 CPU + BW1000 GPU". This was the first aviation sector deployment. In intelligent manufacturing, PerfXLab used the Haiguang DCU for industrial defect detection. A single card can process 32 channels of 4K video streams in parallel at 99.5% detection accuracy.

### 6.9.4 Tianshu Zhixin

Tianshu Zhixin is the first domestic enterprise to reach mass production of general-purpose GPUs. Its products cover "cloud, edge, and endpoint" scenarios, and cumulative shipments exceed **52,000 units**.

#### 1. Core Products

Tianshu Zhixin currently has three major product series that cover cloud training, cloud inference, and edge computing scenarios.

The **Tiangang Series** targets AI training, and the **Tiangang 100** is the first domestically mass-produced training GPU. It uses a 7nm process, integrates 24 billion transistors, uses 2.5D CoWoS packaging, and has board-level power of 250W. It supports FP32, FP16, BF16, and INT8 multi-precision compute, with **FP16 compute 147 TFLOPS**, 32GB HBM2 memory, and a price near 50K RMB. The **Tiangang 150** is the performance upgrade. It has **FP16 compute improved to 192 TFLOPS**, memory doubled to 64GB HBM2, and a price of about 90K RMB. From the compute level, the Tiangang 100 is roughly 47% of the NVIDIA A100 (312 TFLOPS). The Tiangang 150 comes closer.

The **Zhikai Series** targets AI inference and emphasizes high cost-performance and low power. The **Zhikai 50** has board-level power of only 75W, INT8 compute of 192 TOPS, and 16GB HBM2e memory. Its price is near 15K RMB. The **Zhikai 100** is the main product of the series. It has **INT8 compute that reaches 384 TOPS**, 800GB/s peak bandwidth, 128-channel video decoding support, 32GB HBM2e memory, and a price near 23K RMB. It supports FP32, FP16, and INT8 multi-precision computation. The **Zhikai 150** provides 300 TOPS INT8 compute, with 32GB HBM2e memory, at a price of about 30K RMB.

The **Tongyang Series** targets edge computing scenarios and released in January 2026. It includes TY1000 through TY1200 models. Measured dense compute covers **100 to 300 TOPS** and performance is **above NVIDIA AGX Orin**. Pricing is not yet public.

#### 2. Shipments and Market Performance

As of the January 2026 listing disclosure, Tiangang series cumulative deliveries exceed **52,000 units**. H1 2025 shipments were 15,700 units, which is 2.3× year-over-year growth. From the product line point of view, training cards (Tiangang series) reach annual shipments near **20,000 units**. Inference cards (Zhikai series) grew fast. Their 2026 expected revenue contribution exceeds 70%, so they become the growth driver.

Company 2024 revenue exceeded 600 million RMB, with a 2026 target locked at **1 billion RMB**. On January 8, 2026, Tianshu Zhixin listed on the Hong Kong Stock Exchange (stock code: 9903.HK) and opened up 31.54%.

It currently serves **over 300 customers** and completed **over 1000 deployments**. Major customers include computing centers, carriers, the Big Four banks, China Life Insurance, and Luckin Coffee (thousands of stores). Deployment covers 20 vehicle-road coordination pilot cities.

### 6.9.5 Moore Threads

Moore Threads is China's first company to launch **full-function GPUs** and reach mass production. In December 2025, the company listed on the STAR Market. It is called "China's GPU First Stock," with current market cap above 280 billion RMB. Its founder and CEO Zhang Jianzhong previously served as NVIDIA Global Vice President with 15 years of GPU industry experience.

#### 1. Core Products and Performance Parameters

The main product of Moore Threads is the **MTT S5000**. It is a flagship AI train-inference unified intelligent computing card that launched in 2024. Its detailed parameters were published for the first time recently. In key compute metrics, the FP8 compute of the S5000 reaches **1000 TFLOPS** and enters the **PFLOPS level**. This result touches international top-tier thresholds for the first time. Memory spec: **80GB HBM2e**, bandwidth **1.6TB/s**, comparable to the NVIDIA H100. Inter-card interconnect bandwidth reaches **784GB/s** and supports efficient coordination of 10K-card clusters. In compute precision, the S5000 supports **full precision from FP8 to FP64**. It is one of the earliest domestic training GPUs to support FP8 natively.

From measured performance, the Beijing Academy of AI (BAAI) trained the brain model RoboBrain 2.5 on an S5000 thousand-card cluster. The training loss differed from an H100 cluster by only **0.62%**, and overall training effectiveness was even slightly above it. In internet company end-to-end task testing, S5000 performance is about **2.5× that of NVIDIA H20**. Single-card Prefill throughput is above **4000 tokens/s**, and Decode throughput is above **1000 tokens/s**. These results set new records for domestic GPU inference.

Moore Threads keeps a **one-generation-per-year architecture iteration** rhythm. In 2025, it launched the fifth-generation "Huagang" architecture, with compute density improved by 50% and energy efficiency improved by 10×. Chips based on this architecture, "Huashan" (AI training-inference) and "Lushan" (graphics rendering), are expected to appear in 2026.

#### 2. Market Performance and Shipments

In 2025, Moore Threads reached revenue of **1.5 billion RMB**, more than 2× year-over-year growth. Its net loss was about **1.07 billion RMB**, which narrowed by 37%, so the loss reduction trend is clear. Company overall gross margin reached **70.71%**, already above peers like Haiguang Information and Cambricon. Management expects **profitability in 2027** at the earliest.

#### 3. Software Ecosystem: MUSA Architecture

Unlike vendors that focus only on AI training, Moore Threads follows a **"full-function GPU" path**. A single chip supports AI computation, graphics rendering, physics simulation, and scientific computing at the same time. Its core technology is the self-developed **MUSA (Meta Unified System Architecture)**. It is compatible with the CUDA ecosystem and lets developers migrate existing code at low cost. Currently, TileLang native operator unit test coverage has **exceeded 80%**, which reduces porting costs a lot. The developer community approaches **200K people** and reaches more than 200 universities nationwide.

### 6.9.6 Alibaba T-Head

Alibaba T-Head is the chip design company of Alibaba Group. It is one of the **leading players in cumulative shipments** among the domestic AI chip camp. Its core characteristic is "**self-developed for self-use plus external output**". It supports Alibaba Cloud and Tongyi Qianwen LLMs, and it also gives computing power to more than 400 external enterprises.

#### 1. Core Products

The product matrix of T-Head covers domains from AI training and inference, general-purpose computing, to storage and IoT. In AI computing, **Zhenwu PPU** is the current main chip, positioned for AI training-inference unification. It is used mainly for LLM training and inference, autonomous driving, and other scenarios. Its performance is benchmarked against NVIDIA H20, and it is already deployed in multiple 10K-card clusters inside Alibaba Cloud. **Hanguang 800** is the first self-developed AI inference chip of T-Head, released in 2019. It was one of the world's strongest AI inference chips at the time. It was used mainly for search recommendation, image recognition, and other scenarios.

In general-purpose computing and storage, **Yitian 710** is an ARM-architecture-based server CPU that uses a 5nm process. It is one of the industry's strongest ARM server chips and serves mainly Alibaba Cloud data centers. **Zhenyue 510** is an enterprise-grade SSD controller chip for self-developed storage control, which hedges against storage chip price increase risks.

In IoT and edge, the **Yuzhen Series** RFID chips are deployed in scenarios like McDonald's. Cumulative shipments are in the hundreds of millions. **Xuantie Series** RISC-V processor IP targets edge computing and IoT devices and uses the open-source ecosystem. Cumulative licensing is above 4.5 billion units.

#### 2. Flagship Product: "Zhenwu" PPU

The Zhenwu PPU is the most watched AI chip of T-Head and the core support of its market position. The chip has **96GB HBM2e** memory, inter-chip interconnect bandwidth of **700 GB/s**, a PCIe 5.0 ×16 interface, and 400W power. Its overall performance **exceeds the NVIDIA A800** and mainstream domestic GPUs, and is **comparable to the NVIDIA H20**. It has special optimization for the Transformer architecture and a clear cost-performance advantage. Currently, the Zhenwu PPU has built **multiple 10K-card clusters** inside Alibaba Cloud. It supports **Tongyi Qianwen (Qwen)** LLM training and inference fully.

#### 3. Shipments and Customers

According to the official disclosure of T-Head in March 2026, AI chip cumulative scaled delivery reached **470K units** as of February 2026. **Over 60%** served external commercial customers, and the chips support the AI tasks of **400+** enterprise customers. According to the Q1 2026 standard of third-party organization IDC, cumulative shipments of T-Head have exceeded **600K units**. This total ranks **#2 among domestic AI chip vendors**, second only to Huawei Ascend.

From the customer composition, T-Head serves Alibaba itself (Tongyi Qianwen), Sina Weibo, and other internet enterprises. It also serves multiple top financial institutions for risk control model training, State Grid, the Chinese Academy of Sciences, and firms like XPeng Motors. These customers use it for algorithm iteration.

### 6.9.7 Huawei Ascend

The Huawei Ascend series is a self-developed AI processor from Huawei that uses the **DaVinci architecture**. It belongs to the NPU category. It is **currently the most widely deployed and most ecologically mature AI computing solution domestically**.

From the product line, the Ascend series covers full scenarios from edge to cloud. **Ascend 310** uses a 12nm process and has power of only 8W and FP16 compute of 8 TFLOPS. It is used mainly for security, industrial inspection, and other edge inference and low-power terminal scenarios. **Ascend 610** targets intelligent driving, uses a 7nm process, and reaches FP16 compute of 100 TFLOPS. It applies in the Huawei MDC intelligent driving platform. In cloud AI training and inference, **Ascend 910B** is the current main model. It uses a 7nm process and has FP16 compute of about 280–320 TFLOPS. It is benchmarked against the NVIDIA A100 and already heavily deployed. **Ascend 910C** is the current flagship product, uses dual-die packaging, and has FP16 compute of about 800 TFLOPS. Its energy efficiency is better than the H100.

Looking forward, Ascend has also published a clear roadmap. **Ascend 950PR/DT** launches in 2026 as next-generation inference and training chips. It debuts with Huawei self-developed HBM memory and an upgraded SIMT architecture, with FP8 compute that reaches **1 PFLOPS**. The planned **Ascend 960** flagship training chip will support the self-developed HiF4 format. Its FP8 compute rises to **2 PFLOPS**, which is double the 950 series. **Ascend 970** is the next-generation training chip. Its FP8 compute is expected to reach **4 PFLOPS**, planned for a 2028 launch.

On some computing platforms like AutoDL, users can rent 910B + Kunpeng 920 computing instances. According to measured performance data from the AutoDL platform, which the figure below shows, the Ascend 910B is easy to compare with the NVIDIA A100. The figures below show the data.

Ascend 910B measured data:

<img src="/images/chapter6/chapter6-6-6-29-910b-a53176.png" width="800" alt="6-29-Ascend 910B benchmark">

NVIDIA A100 measured data:

<img src="/images/chapter6/chapter6-6-6-30-a100-4cb8ef.png" width="800" alt="6-30-NVIDIA A100 benchmark">

#### 1. Software Ecosystem

The software ecosystem of Ascend relies on **CANN (Compute Architecture for Neural Networks)**, which equals NVIDIA CUDA. It is currently **fully open-sourced**, with full-stack tools from operator development to model optimization. In framework compatibility, **PyTorch 2.1 supports Ascend natively**, so developers can install it directly through `pip install` without complex adaptation. Also, Ascend is compatible with TensorFlow, PaddlePaddle, and the self-developed MindSpore framework of Huawei. Also, the **Transformers library of the HuggingFace community supports Ascend natively**, and models can run directly after download. The Ascend community ModelZoo 2.0 also provides hundreds of pretrained models, which lowers development barriers further.

#### 2. Shipments and Market Position

The shipment growth of Ascend is fast, and its market position keeps rising. According to IDC data, **2024 Huawei Ascend shipments reached 640K units**. This total makes it the only domestic vendor in China's AI chip market that can compete with NVIDIA. Mizuho Securities predicts 2025 shipments above 700K units, which shows strong demand and production resilience under external sanctions. Entering 2026, the industry predicts total shipments between 800K and 850K units. According to reports from Sing Tao Global Network and Bloomberg, the internal production plan targets of Huawei are more aggressive. This plan raises the total production of the Ascend product line (wafer-level) to 1.6 million units. It targets 600K units of the flagship 910C, about double that of 2025.

Behind the shipment growth is the rising position of Ascend in China's AI chip market. According to a forecast from the research institution **Bernstein Research**, the China AI chip market in 2026 will reverse fundamentally. **The market share of Huawei Ascend is expected to grow a lot to 50%**. This makes it the absolute leader in the Chinese market. The share of NVIDIA can also contract sharply from its 2025 high to 8% because of US sanction policies.

### 6.10 Ascend NPU Environment Configuration Guide, Deployment Steps, and Optimization Suggestions

The most likely hardware we can access now is the Huawei Ascend series cards. Here is a partner link:
[It collects LLM deployment tutorials tested and verified on the Ascend NPU platform](
https://github.com/datawhalechina/self-llm/blob/master/support_model_Ascend.md), for those who need it.

---

## 6.11 Key Takeaways

1. GPU architecture evolution: graphics → programmable shaders → general-purpose computing → AI acceleration
2. SM/Warp/Block/Thread hierarchy is fundamental to GPU programming
3. 6-layer memory hierarchy exists because speed and capacity cannot coexist. Hierarchical design is the only economically viable solution
4. Low precision (BF16) is the single most impactful optimization: 2× memory savings, 16× Tensor Core throughput. Four mechanisms work together: hardware simplification, bandwidth savings, dedicated Tensor Cores, and parallelism boost
5. Operator fusion, recomputation, memory coalescing, and tiling each attack different bottlenecks. Combined they can achieve order-of-magnitude speedups
6. FlashAttention V1→V2→V3: from solving IO bottleneck → parallel scheduling → computation-memory-access overlap, a paradigm of algorithm-hardware co-design
7. PagedAttention transforms KV Cache from "static contiguous storage" to "dynamic paged management," achieving orders-of-magnitude memory utilization improvement
8. Domestic GPUs are rising fast: Huawei Ascend leads deployments, while Baidu Kunlun, Haiguang, Moore Threads, Tianshu Zhixin, and Alibaba T-Head each have different positioning
9. Roofline model guides optimization: know whether you are memory-bound or compute-bound
10. GPU optimization is about managing the **compute-vs-memory gap**: compute grows 100,000× while memory grows 100×

## References

- [FlashAttention Paper](https://arxiv.org/pdf/2205.14135)
- [PagedAttention Paper](https://arxiv.org/pdf/2309.06180)

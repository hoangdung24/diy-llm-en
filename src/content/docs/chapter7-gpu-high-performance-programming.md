---
title: "Chapter 7: GPU High Performance Programming"
description: "The CUDA model, tensor cores, shared memory, profiling, and an introduction to Triton."
---

## Learning Objectives

Before we analyze specific topics, we must clarify the focus of this section. This section covers the core methods and practices of GPU high-performance programming:

1. [Review GPU hardware architecture (SM, Warp, Block, Thread) and the execution model. Understand arithmetic intensity, thread block scheduling, and other foundational concepts](#71-review-gpu-architecture-and-execution-model)
2. [Master benchmarking and profiling methods. Learn to use PyTorch's built-in profiler and professional tools like Nsight Systems to locate performance bottlenecks](#72-performance-analysis-methods)
3. [Deeply understand the principles of Kernel Fusion. Through hands-on CUDA kernel writing vs. Triton implementation, experience the performance improvements from manual optimization to high-level abstraction](#74-kernel-fusion)
4. [Learn to use Triton for writing efficient GPU kernels. Understand its block-centric programming model, and compare performance with native PyTorch and hand-written CUDA](#75-triton)
5. [Understand `torch.compile`'s automatic optimization capabilities and applicable scenarios. Clarify when it is worth hand-writing low-level kernels vs. relying on the compiler](#76-torchcompile)

After you complete this chapter, you will master the full workflow of GPU performance analysis and optimization. The workflow goes from benchmarking and profiling to kernel fusion and Triton programming. You will also implement efficient GPU kernels for simple operators on your own. You will also judge the right use cases for hand-written optimization and compiler automatic optimization. These skills improve computational efficiency in real LLM training and inference tasks.

## 7.1 Review: GPU Architecture and Execution Model

### 7.1.1 GPU Hardware Architecture (A100/H100 as Examples)

Take A100 or H100 as examples. A GPU contains many **Streaming Multiprocessors** (SMs). Each SM holds many processing units for computations, such as **Int32 or FP32 units**. Each SM launches large numbers of threads. The memory hierarchy contains **large-capacity but slow DRAM (global memory)**, plus faster caches. Pay special attention to the **register file**. This register file is extremely high-speed storage that each thread can access. We will use these registers heavily when we write high-performance GPU code in this chapter.

#### Basic Structure of the Execution Model

The previous chapter covered Blocks, Warps, and Threads, in order of finer granularity. A Block is a large thread group. **The system assigns each Block to one SM for processing**. You can think of **each SM as an independent working unit, and the Block as the assigned processing unit**. Inside each Block are **many threads**. **Each thread represents one task unit to execute**. These threads run in groups during execution. This grouping is called a Warp. Each Warp holds 32 consecutively numbered threads, taken from the Block for synchronous execution.

**Block**

**The scheduler assigns Thread Block collections to a single SM for execution**. This is the fundamental unit we must focus on when we program in **Triton** and similar frameworks. Each Block holds many **threads** that perform the actual computation. When we operate on vectors, each thread processes code for multiple elements at the same time. **All threads work together to complete the processing of the entire vector**. This is why we use Blocks and not a global context.

Blocks enable **efficient communication**, because threads inside a Block can **exchange data through the SM's high-speed shared memory**. For example, matrix multiplication needs data passing between threads. **Communication inside a Block is extremely fast (comparable to L1 cache speed). Communication across Blocks is very expensive**. Therefore, keep data inside the same thread Block (or same compute unit) when possible. This gives high-speed performance. Thread synchronization inside a Block is possible. Cross-Block synchronization is not possible, and precise execution flow control is also not possible. Therefore, we must avoid cross-Block communication.

**SM (Streaming Multiprocessor)**

Take NVIDIA GPUs as examples (A100/H100/B200). SM counts across generations range roughly from 100 to 200, with small variation. Each SM holds:

- **Register File**: Each SM on B200 has 65,536 registers, total capacity 256 KB. This count is stable across generations.
- **L1 Cache / Shared Memory**: Located inside the SM. Size is on the same order of magnitude as registers (several hundred KB). The programmer can control shared memory directly.
- **L2 Cache**: Shared at the chip level. Capacity is larger than L1 (tens of MB). All SMs can access it.
- **HBM (High Bandwidth Memory)**: Massive capacity (tens of GB). It grows fastest across generations, but has the highest access latency.

In terms of bandwidth, there is an **inverse relationship**: Registers > L1/Shared Memory > L2 > HBM. HBM bandwidth is the slowest, but it still reaches TB/s levels (e.g., 8 TB/s). Key conclusion: **Large-capacity memory (HBM) is slow but spacious. Small-capacity memory (Registers, L1) is fast but limited in size**.

The system divides shared memory into 32 banks, each bank 4 bytes wide. In the same clock cycle, **each bank can serve only one thread's access**. If multiple threads in the same Warp access different addresses in the same bank, a **bank conflict** occurs. The system then serializes the accesses. The worst case is a 32-way conflict (e.g., 32 threads access the same column of data at the same time). This causes severe performance degradation. Matrix multiplication data layouts need careful design to avoid this problem. Techniques like swizzling reduce it.

When 32 threads in a Warp access HBM, the system merges the requests into a single memory transaction. This merge happens if the access addresses are consecutive and within a 128-byte cache line. This is memory coalescing. Coalescing greatly improves bandwidth utilization. If thread access addresses are scattered (e.g., column-major access), the system triggers multiple unnecessary transactions, and effective bandwidth drops sharply. This concept is similar to bank conflicts, but it operates at the HBM level.

**Warp (Thread Warp)**

A Warp is a group of threads that execute together. Warps exist because these threads execute at the same time. There is no need for a separate control unit for each thread, just **one control unit per 32-thread block**. So compute units far outnumber Warp schedulers. This enables more parallel work without control overhead. This is one GPU vs. CPU trade-off. CPUs give more silicon area to control units and branch prediction. GPUs emphasize compute capability with simpler control mechanisms.

Each Warp contains 32 threads. All threads in the same Warp **must execute the same instruction in the same clock cycle** (lockstep execution). If the code contains branches (e.g., `if cond: A else: B`), different threads in the Warp can have different condition outcomes. Then these threads cannot execute A and B at the same time. The hardware serializes the two paths. First some threads execute A while the remaining threads wait. Then the remaining threads execute B. This **control divergence** sharply reduces parallel efficiency. Therefore, avoid branching in GPU programming when possible.

A Warp can execute a high-latency operation, such as a read from HBM that takes hundreds of cycles. Then the SM's Warp scheduler switches to another ready Warp with zero added overhead. This means **the SM can hide memory latency by running multiple Warps at the same time**. Compute units remain busy as long as enough Warps are available for switching. This is one fundamental reason GPUs need massive numbers of threads.

In actual execution, **the system groups threads into consecutive 32-thread units (Warps)**. These Warps execute in batches on SMs. Therefore, **we must try to keep** all Warps balanced in computational load. Ideally, **the number of thread Blocks must far exceed the number of SMs**. It must also be divisible by the SM count. Then **each Warp's workload is balanced**, and each SM has its own Blocks to process instead of idling. As a rule of thumb, the number of Blocks must be greater than 4× the number of SMs.

**Occupancy and Register Pressure**

Each thread can use at most 255 registers (hardware limit). The SM's total register count is fixed. So **the more registers one thread uses, the fewer threads/Warps the SM can host at the same time. Occupancy also drops.** The scheduler assigns Thread Blocks to SMs for execution. The SM count can fail to divide the total number of launched thread Blocks. Then some SMs will be idle in the last batch of scheduling (tail wave). This wastes compute resources. Ideally, the total thread Block count must be an integer multiple of the SM count. It can also be far greater than the SM count. This reduces the imbalance.

For example: a thread Block contains 128 threads, and each thread uses 160 registers. So each Block needs 128×160 = 20,480 registers. Each SM on B200 has 65,536 registers. That SM can host at most 65,536 / 20,480 ≈ 3 thread Blocks at the same time. That is 3 × (128/32) = 12 Warps. Each SM on B200 can host at most 64 Warps, so Warp occupancy is 12/64 ≈ 18.75%. Register pressure causes this low occupancy. But **high occupancy is not always optimal**. Sometimes you need a trade-off with computational efficiency.

Take extremely lightweight element-wise operations. If each thread processes only one element, it creates massive numbers of threads with very little work per thread. We can use **thread coarsening**. Each thread processes multiple elements (e.g., 8). This reduces the total thread count and raises the per-thread computational intensity. It also simplifies scheduling. The Triton compiler's PTX output often performs such optimizations automatically.

**Arithmetic Intensity**

We must also introduce the concept of **Arithmetic Intensity**: FLOPs / bytes. If arithmetic intensity is high, the operation is compute-bound (good performance). In the other case, it is memory-bound. We want to avoid memory-bound situations.

In the previous chapter, we discussed that chip compute capability scales far faster than memory speed. So computation becomes limited by memory bandwidth in the end. This prevents full use of compute performance. In general, matrix operations are compute-bound, and all other operations are memory-bound. **So in GPU programming, we must minimize the dependence of computation on memory as much as possible.**

---

## 7.2 Performance Analysis Methods

The high-level principle for writing high-performance code is this: you must first **benchmark and profile** the code. Students and developers often pick **some part as the bottleneck** by intuition. They then spend three hours optimizing it and find it was not the bottleneck at all. This wastes lots of time.

High-performance or fine-grained profilers allow accurate **identification of bottleneck locations and the machine's actual operational state**. With this information, we can focus our effort on optimizing the most critical parts of code execution. This is the value of this high-level principle. Specific methods about GPU execution details or how to write softmax kernels can keep changing. We can even rely directly on the Torch compiler's automatic JIT function. **But the value of profiling will never change with tool evolution.**

We hope everyone internalizes this concept: **To write high-performance code, you must continuously profile.**

### 7.2.1 Benchmarking

First we define an MLP model. Then we generate random Gaussian-distributed input. Then we run for 5 steps. Each step performs forward propagation and then backward propagation. In the end the code returns the mean of the MLP output. There is not even a loss function here. The code only runs MLP forward propagation and does mean pooling at the end.

```python

class MLP(nn.Module):
    """Simple MLP: linear -> GeLU -> linear -> GeLU -> ... -> linear -> GeLU and so on"""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
            x = torch.nn.functional.gelu(x)
        return x

def run_mlp(dim: int, num_layers: int, batch_size: int, num_steps: int) -> Callable:
    # Define a model with random weights
    model = MLP(dim, num_layers).to(get_device())
    # Random Gaussian-distributed input X
    x = torch.randn(batch_size, dim, device=get_device())
    def run():
        # Run model `num_steps` times (note: no optimizer updates)
        for step in range(num_steps):
            # Forward propagation
            y = model(x).mean()
            # Backward propagation
            y.backward()
    return run

```

We will run a simple **multi-layer perceptron**. It has **128** dimensions, 16 **network layers**, a specified batch size, and 5 training steps. Here we only execute **forward and backward propagation** 5 times each.

```python

# Pseudocode for benchmarking (measuring runtime) and profiling (exploring time distribution within functions)

def benchmarking_and_profiling():
    run_mlp(dim=128, num_layers=16, batch_size=128, num_steps=5)
    benchmarking()       # How long does it take?
    profiling()          # Where is time being spent?

```

Next, we must do two things: **benchmarking (measuring runtime) and profiling (exploring time distribution within functions)**.

We start with benchmarking. Benchmarking measures the actual wall-clock time to execute these operations. Here we only **need to focus on the end-to-end execution time of the MLP function**.

Our goal with benchmarking is to compare the performance of different implementations. We **compare the Triton implementation against hand-written C++, the PyTorch implementation, and Torch compilation**. We need to judge whether writing CUDA kernels is worthwhile. We also want to understand how much performance drops when matrix multiplication scale increases. Therefore, we need empirical benchmarking.

This chapter will use this benchmark function throughout. It contains: **the run function to test, several warmup iterations, and multiple real test iterations.**

#### Warmup

**The first run of PyTorch code is much slower than later iterations**. The first run involves initialization overhead, such as **compiling code and sending instructions to GPU**. Warmup makes sure that we measure **steady-state** speed and not startup speed. We run thousands or tens of thousands of iterations. Then we care about steady-state performance, not the speed of JIT-compiling CUDA code.

#### CUDA Synchronization

Another important point is the call to `torch.cuda.synchronize()`. The GPU and CPU are **two independent compute units** that can run in parallel. Our Python code runs on the CPU. When it **runs the relevant computations, it dispatches CUDA kernels to the GPU**. The CPU then continues to execute later code without waiting for GPU completion. This feature helps high-performance code, but it causes problems for **benchmarking**. If the GPU executes asynchronously while the CPU runs other tasks, we cannot measure GPU execution time accurately. The GPU computes offline, and **the CPU does not wait for the GPU but continues to execute code. This ends timing too early**.

The call to `torch.cuda.synchronize()` makes sure that the GPU and CPU reach a synchronized state. It flushes all queued tasks, so both are at the same code execution node. This lets us perform multiple timing measurements in a truly synchronized state.

```python
# Benchmarking code

def benchmark(description: str, run: Callable, num_warmups: int = 1, num_trials: int = 3):
    """Benchmark `func` by running it `num_trials`, and return all the times."""
    # Warmup: first run may be slower due to compilation and caching
    # We'll run the kernel multiple times because what matters is steady-state runtime.
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # Wait for CUDA threads to complete (very important!)
    # Now actually time!
    times: list[float] = []
    for trial in range(num_trials):  # Multiple repetitions
        start_time = time.time()
        run()  # Actually execute computation
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # Wait for CUDA threads to complete synchronization
        end_time = time.time()
        times.append((end_time - start_time) * 1000)
    mean_time = mean(times) # Average over multiple measurements
    return mean_time
```

Thus, if the CPU runs faster, it waits for GPU execution to complete, and vice versa. Now we measure **completion and take the average**. Single measurements can fluctuate because of GPU thermal characteristics and other factors. So we need **multiple repeated measurements**, and we return the average result.

This is our benchmarking code. Remember two key points: **perform warmup**, and **call CUDA synchronization**. If you forget these, you can get extremely anomalous data. For example, the data can show a large matrix multiplication completing instantly, which is clearly impossible.

### 7.2.2 Matrix Multiplication Benchmarking

Now we can benchmark matrix multiplication. I will show partial results step by step. We only use data to confirm known conclusions here. I hope the concrete demonstrations make sure of a shared understanding. We will run tests on the **A100 GPU** used in the course. We measure across **different sizes of matrix multiplication** and collect time consumption data across various dimensions.

```python

    # Matrix multiplication benchmarking code

    '''
    Benchmarking measures the actual wall-clock time to perform some operation.
    It only gives you end-to-end time, not where time is spent (that's profiling).
    Compare different implementations (which is faster?), and understand how performance scales (e.g., as dimensions increase).
    '''

    benchmark("sleep", lambda : time.sleep(50 / 1000)) # Using the benchmark function implemented above
    
    if torch.cuda.is_available():
        dims = (1024, 2048, 4096, 8192, 16384)  # Different dimensions
    else:
        dims = (1024, 2048)
    
    matmul_results = [] 
    for dim in dims:
        result = benchmark(f"matmul(dim={dim})", run_operation2(dim=dim, operation=lambda a, b: a @ b))
        matmul_results.append((dim, result))

```

<img src="/images/chapter7/chapter7-7-c444fb.png" width="800" alt="7-1-matrix operation time">

As expected, as matrix size increases, runtime shows **super-linear growth**. But at the smallest sizes (like 1024 and 2048), time consumption barely grows. Matrix multiplication has **fixed overhead**. The code must **transfer data from CPU to GPU**, and kernel launch also costs time. So the growth is not super-linear from absolute zero. But when matrices are large enough, we indeed observe the expected **scaling pattern**.

### 7.2.3 MLP Benchmarking

```python
def benchmarking():
    
    # Test our MLP

    dim = 256
    num_layers = 4
    batch_size = 256
    num_steps = 2
    mlp_base = benchmark("run_mlp", run_mlp(dim=dim, num_layers=num_layers, batch_size=batch_size, num_steps=num_steps))
    

    # Below are basic scaling tests


    # Scale number of steps
    step_results = []

    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x num_steps)", 
                         run_mlp(dim=dim, num_layers=num_layers, 
                                batch_size=batch_size, num_steps=scale * num_steps))
        step_results.append((scale, result))
    
    # Increase number of layers
    layer_results = []
    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x num_layers)", 
                         run_mlp(dim=dim, num_layers=scale * num_layers, 
                                batch_size=batch_size, num_steps=num_steps))
        layer_results.append((scale, result))
    
    # Increase batch size
    batch_results = []
    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x batch_size)", 
                         run_mlp(dim=dim, num_layers=num_layers, 
                                batch_size=scale * batch_size, num_steps=num_steps))
        batch_results.append((scale, result))
    
    # Scale dimensions
    dim_results = []
    for scale in (2, 3, 4, 5):
        result = benchmark(f"run_mlp({scale}x dim)", 
                         run_mlp(dim=scale * dim, num_layers=num_layers, 
                                batch_size=batch_size, num_steps=num_steps))
        dim_results.append((scale, result))

```

Now we try benchmarking the **MLP**. The specific test uses these values. Scale the MLP to 256 dimensions, set four network layers, batch size 256, and execute two training steps. The measured time is 6.2 seconds (mlp_base).

<img src="/images/chapter7/chapter7-7-e27475.png" width="800" alt="7-2-scaling parameter patterns">

Next, we can perform **basic scaling tests**. We gradually increase the training steps from 2 to 5 and benchmark each. Unlike matrix multiplication, when we increase the MLP forward and backward propagation count, runtime must grow linearly. The actual data confirms this. Each MLP execution takes about 5 seconds, and the overall runtime follows the n×5 seconds pattern in most cases. Similarly, as network layers increase from 2, 3, 4 to 5, runtime also increases. Again, the trend is linear. A single layer runs about 5 seconds (slightly less than 5), and total time is approximately 4× the layer count. Once again this confirms **linear scaling**.

This matches expectations. Training steps and network layers both have linear relationships with runtime. We will skip the batch size scaling test, because the tracked data volume is already somewhat excessive. So benchmarking stops here.

We created this benchmark function. It performs a small number of warmups, executes CUDA synchronization, and can measure the runtime of any code we want. We can measure the runtime of new architectures. **But benchmarking is a coarse-grained measurement tool**. It tells you that code runs slowly, but cannot point out **where time is spent**. Therefore, we prefer **profiling**, a more fine-grained measurement.

## 7.3 Profiling Tools

The profiling function structure is roughly as follows. First perform **warmup**, then execute Torch CUDA synchronization. Then invoke the profiler to track CPU and GPU time at the same time. Next, run the target code and synchronize again. Then output an average time table.

```python
def profile(description: str, run: Callable, num_warmups: int = 1, with_stack: bool = False):
    # Warmup
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # Wait for CUDA threads to end
    
    # Run code with profiler
    
    with torch.profiler.profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            # Output stack traces for visualization
            with_stack=with_stack,
            # Need to export stack traces for visualization
            experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True)) as prof:
        run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # Wait for CUDA threads to end
    # Print table
    table = prof.key_averages().table(sort_by="cuda_time_total",
                                      max_name_column_width=80,
                                      row_limit=10)
    # Write stack trace visualization
    if with_stack:
        text_path = f"var/stacks_{description}.txt"
        svg_path = f"var/stacks_{description}.svg"
        prof.export_stacks(text_path, "self_cuda_time_total")
    return table
```

Profiling is the more refined operation we need to perform. Profiling does more than identify which **function** holds time. We can also view call stacks. In general, we interact with the PyTorch interface layer, that is, we directly call PyTorch components. But **underneath PyTorch exists a complete CUDA invocation hierarchy**. When we run the profiler, we can trace all the way down to low-level calls. We see the actual code path being executed. This gives a more intuitive understanding of the program's real execution process on hardware. PyTorch has a very convenient built-in profiler tool. It lets us obtain clear output without leaving the Python or PyTorch environment. PyTorch has an excellent built-in profiler: https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html

### 7.3.1 Profiling a Sleep Function

We use this sleep function example, that sleep function.

```python 

def profiling():
    sleep_function = lambda : time.sleep(50 / 1000)
    sleep_profile = profile("sleep", sleep_function) 
```

<img src="/images/chapter7/chapter7-7-7-3-sheep-ce78b4.png" width="800" alt="7-3-sleep profiling">

We observe the run results. We see that 100% of time goes to the operation called CUDA device synchronization (`cudaDeviceSynchronize`). This happens because there are **no GPU compute tasks** in fact. We are profiling empty operations.

### 7.3.2 Profiling Matrix Addition

Now we look at the following example, which has actual meaning. This is a basic matrix addition operation. First, we define an add function that takes parameters A and B to perform matrix addition. This helper function creates two random Gaussian-distributed matrices and then calls the content in the operation parameter. It adds two 2048-dimensional matrices.

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    # Setup: create two random dim x dim matrices
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    # Return a function to perform the operation
    return lambda : operation(x, y)

def profiling():
    add_function = lambda a, b: a + b
    add_profile = profile("add", run_operation2(dim=2048, operation=add_function))

```
<img src="/images/chapter7/chapter7-7-7-4-add-0427d3.png" width="800" alt="7-4-add profiling">

Now we start profiling and call the profiler. We get output similar to the image above. This is what the profiler returns.

When we call the add function in Python, we interact with one thing directly: this add function, A plus B. But far more happens at the low level. The operation goes to the GPU for execution. First it goes through `aten:add` (PyTorch's C++ interface layer, the second row in the table). This wrapper is called to confirm the **addition operation** execution. This is the outermost invocation wrapper. Then it dispatches to the specific kernel function `vectorized_elementwise_kernel4` (third row in the table). This executes **vector addition** in `nativeCUDA`, where the actual addition happens. At the same time, CUDA kernel launch operations also consume time. CUDA kernel launch is essentially the CPU executing instructions and sending them to the GPU. This is **kernel launch overhead**. Finally, **CUDA device synchronization** must wait for the GPU to complete computation and return data. This stage also consumes time. The synchronization operation itself consumes some time. Our final total time is: 1.4ms on CPU, 17µs on CUDA.

We can see the GPU runs extremely fast while the CPU is slower. We look at **CPU time** (that is, self CPU time). We find that the C++ interface or C interface (like `aten:add`) consumes significant CPU time. These are overheads from transferring data to the GPU. This is the internal execution mechanism of the add function.

### 7.3.3 Matrix Multiplication Profiling

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    # Setup: create two random dim x dim matrices
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    # Return a function to perform the operation
    return lambda : operation(x, y)


def profiling():
    matmul_function = lambda a, b: a @ b
    matmul_profile = profile("matmul", run_operation2(dim=2048, operation=matmul_function))
```

Matrix multiplication is a similar case. Here I perform A times B matrix multiplication, again using 2048-dimensional matrices for profiling. Now we see the `aten:matmul` call, which indicates the low-level interface's matrix multiplication execution process. Then it calls `Cutlass`, NVIDIA's high-performance matrix multiplication CUDA library. This then dispatches to a specific Cutlass kernel that contains tiling size parameters. This points to parameterized configurations like specific tile sizes and thread block counts. These execute matrix multiplication. Again at the bottom we see two familiar items: kernel launch (`cuLaunchKernel`) and CUDA device synchronization (`cudaDeviceSynchronize`). We can once again observe the distribution of CPU time vs. CUDA time. **Matrix multiplication takes more time than vector addition, so the CUDA portion's time share increases significantly**.

<img src="/images/chapter7/chapter7-7-fd29ab.png" width="800" alt="7-5-matrix multiplication profiling">

**Here is another matrix multiplication example**

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    return lambda : operation(x, y)


def profiling():
    matmul_function_128 = lambda a, b: a @ b
    matmul_profile_128 = profile("matmul(dim=128)", run_operation2(dim=128, operation=matmul_function_128))   
```

Here we multiply 128-dimensional matrices. 128×128 is much smaller than above.

<img src="/images/chapter7/chapter7-7-7-6-2-7b313f.png" width="800" alt="7-6-matrix multiplication profiling 2">

Through the kernel names output by the PyTorch profiler, we can obtain much low-level implementation information. For example, the matrix multiplication kernel name `cutlass_80_simt_sgemm_64x64x16`:
- `cutlass` indicates use of NVIDIA's CUTLASS linear algebra library.
- `80` represents the SM architecture version (e.g., SM80 corresponds to A100).
- `sgemm` indicates single-precision general matrix multiplication.
- `64x64x16` is the tiling size.

For different matrix sizes, PyTorch can dispatch different kernels. For small sizes, it can directly use `xmma_gemm` and bypass CUTLASS. These names help you judge whether the optimal implementation is being used. They also let `torch.compile`'s auto-tuning feature select the best kernel for your model.

You will see it now directly executes this different command. From the line `sm80_xmma_gemm_f32f32_f32f32_f32_nn_n_tilesize32x32x8_stage3_warpsize1x2x1_ff`, we can see the difference from the matrix multiplication above. It executes `xmma_gemm`. GEMM is a type of matrix multiplication. Following is f32, that is, float32. From this kernel's naming, we can see what is happening in fact. This is a tiled matrix multiplication. It does not go through `Cutlass` but directly executes this specific command.

**For small matrix multiplication, we see that it now dispatches to a different kernel**. This shows the complexity of matrix multiplication. At this high level of abstraction, we treat matrix multiplication as a single thing. We call A times B and it is done. But at the low level, it dispatches to **completely different matrix multiplication primitives**. The kernel depends on the dimensions and hardware you have. This shows up as drastically different performance characteristics. An interesting trick is `torch.compile` (which we will cover later). It **has an option to macro-benchmark matrix multiplication performance on your hardware. Then it selects the highest-performing matrix multiplication subroutine for your model**. I have found that this can give a free 10% speedup. Optimizing these aspects gives free gains in reality.

The profiler's advancement over raw benchmarking is that we can now see which CUDA kernels are invoked. We can see that different matrix sizes lead to different CUDA kernels. We see `cutlass_80simtt_sgemm` from the `Cutlass` linear algebra library, which tells us tiling sizes and other information.

So far, these operations are relatively simple in some sense. Like matrix multiplication and addition. They are one-to-one in most cases. One operation on the CPU side translates to a GPU operation transferred over directly. We can do more complex operations.

### 7.3.4 Profiling torch.cdist: Complex Distance Computation

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    return lambda : operation(x, y)


def profiling():
    cdist_function = lambda a, b: torch.cdist(a, b)
    cdist_profile = profile("cdist", run_operation2(dim=2048, operation=cdist_function))
```

The operation called `torch.cdist` computes **pairwise Euclidean distances between vectors of two sets of matrices**. This will be the large distance matrix computation between A and B that I need. This is cdist. This is a more complex operation. Computing Euclidean distance requires **computing dot products and also computing square roots**.

<img src="/images/chapter7/chapter7-7-7-7-cdist-b97b27.png" width="800" alt="7-7-cdist profiling">

When we compute cdist, we see the image above. This is cdist's profiling output. We see this Torch Python command maps in the C interface to some lower-level cdist. The first row is `aten::cdist`, then it maps to `aten::euclidean_dist`. Next, this breaks into a whole set of operations: `aten::matmul`, `aten::pow`, and others. These are the basic primitives needed to compute Euclidean distances between all vectors.

When each matrix multiplication, concatenation, and power operation executes, there is a corresponding CUDA command called here. We have the familiar GEMM. This is matrix multiplication, and it occupies 78% of GPU computation time. Then array copy and concatenation occupy 6% of execution time. Then this vectorized element-wise kernel (performing power operations) takes 5% of GPU time, and 3% for summation. Now we get a detailed breakdown of GPU time allocation.

From this, we know where to spend optimization time. For example, we can optimize matrix multiplication since it occupies over 70% of GPU time.

### 7.3.5 GELU and Softmax Profiling

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    return lambda : operation(x, y)

def profiling():
    gelu_function = lambda a, b: torch.nn.functional.gelu(a + b)
    gelu_profile = profile("gelu", run_operation2(dim=2048, operation=gelu_function))
```

GELU is a nonlinear activation function. If you recall from Chapter 1, it is the Gaussian Error Linear Unit. It consists of products of tanh and exponential functions. We will perform various operations. First we execute A+B addition, then call the GELU function. This simulates the linear-plus-nonlinear structure we can have in an MLP.

<img src="/images/chapter7/chapter7-7-7-8-gelu-db020c.png" width="800" alt="7-8-gelu profiling">

We again observe the same operation mappings. For example, `aten::add` corresponds to the A+B operation. Then we see its CUDA equivalent implementation. Finally there is also a GELU function fully implemented in CUDA. It consumes about 33% of compute resources, a very reasonable proportion.

```python
def run_operation2(dim: int, operation: Callable) -> Callable:
    x = torch.randn(dim, dim, device=get_device())
    y = torch.randn(dim, dim, device=get_device())
    return lambda : operation(x, y)

def profiling():
    softmax_function = lambda a, b: torch.nn.functional.softmax(a + b, dim=-1)
    softmax_profile = profile("softmax", run_operation2(dim=2048, operation=softmax_function))
```

Next, we see the softmax operation. These operation patterns repeat, so I will not expand a detailed explanation for each one.

<img src="/images/chapter7/chapter7-7-7-9-softmax-db0d9e.png" width="800" alt="7-9-softmax profiling">

But here is a key subtlety worth emphasis. Core fundamental operators like softmax and GELU all have specially written kernel implementations. This means the GPU does not execute basic primitive operations. Instead, it completes all computation at once through **fused operators**. This completely avoids round-trip data transfers between CPU and GPU. This is the operator fusion discussed in the previous chapter, and we will also cover it later in this chapter.

Now we consider a more complex scenario. Take the MLP we first used for benchmarking as an example. Suppose we need to optimize this MLP for high-speed execution. Ideally, we need fine-grained profiling.

The Torch profiler produces results like this. Recall the MLP structure's stacked linear layers, including forward and backward propagation processes. We can observe backpropagation-related operations, including matrix multiplication, linear operations, and gradient accumulation operations. Shown here (top to bottom) are matrix multiplication kernel implementations. The interface limits display to only 10 entries. The profiling results are truncated, but we can still clearly see that most time goes to matrix multiplication operations.

However, in the self CUDA column, only 31% of time stays in the xmma module. Another 60% of time shows in `aten::mm` but without a corresponding kernel implementation. This appears somewhat mysterious. For complex modules, this kind of visualization is not ideal.

### 7.3.6 Professional Profiling Tool: Nsight Systems

Now we can use a truly professional-grade profiling tool: NVIDIA **Nsight Systems**. This is NVIDIA's **detailed GPU behavior and performance analysis solution. It lets us observe precisely what happens during MLP execution**.

<img src="/images/chapter7/chapter7-7-7-10-nsightsystems.webp" width="800" alt="7-10-Nsight Systems">

When we observe profiling results, we see several different components. In the top-left panel, we can see the CUDA hardware section (CUDA HW), and below that, the Threads section. The upper CUDA region displays work being executed by the GPU. In the Threads section, we see tasks being processed by the CPU.

<img src="/images/chapter7/chapter7-7-7-11-nsightsystems-1fabd3.webp" width="800" alt="7-11-Nsight Systems code">

We can annotate code using NVTX tools, as shown in the figure above. Then, when the profiler runs, it can recognize that this code segment belongs to a code block named `define_model` (`with nvtx.range("define_model"): model = MLP(dim, num_layers).to(get_device())`).

Before we invoke the profiler, we must have already added all these annotations in the code.

<img src="/images/chapter7/chapter7-7-7-12-nsightsystems2.webp" width="800" alt="7-12-Nsight Systems 2">

Operations like loading library files take much time. Just initializing everything took 7.5 seconds. Then on the GPU side, the program truly starts building the model only after about 7.5 seconds of runtime.

**The cooperation mechanism between CPU and GPU**: the execution model works like this. When PyTorch code is first called, it does not execute directly but instead compiles code in real time. Operations like module loading triggered at runtime are all overhead work. They come from initializing layers and computation, and from moving code fragments into the GPU. Hence they take much time.

We can use this tool to see what happens at each step for both CPU and GPU. We can also see which operations consume time.

This software's operation is very complex and difficult to explain thoroughly in text and images. Due to space limits, please refer to videos for learning.

---

## 7.4 Kernel Fusion

We introduced the concept of operator fusion in Chapter 6. Its **core concept** is to avoid round-trip data transfers **between DRAM and SM for every operation**. It merges multiple operations into a single kernel.

GPU computation is like a small factory. Each time an operation executes, data must move from warehouse to factory and back. If we execute a series of operations in sequence, it creates massive **transport overhead** from repeated warehouse trips. We want to build a factory that completes all operations at once, thereby avoiding data transport. Now we will implement the GELU activation function and write kernel programs for it. We will write this kernel in several different ways, then observe performance.

### 7.4.1 PyTorch and Manual Implementation of GELU Kernels

GELU's specific principles and details are in Chapter 4.

```python
# PyTorch implementation of GELU

def pytorch_gelu(x: torch.Tensor):
    # Use the tanh approximation to match our implementation
    return torch.nn.functional.gelu(x, approximate="tanh")

```

This is the PyTorch-implemented GELU function, code as above. It calls `torch.nn.functional.gelu` with `approximate=tanh` parameter. This keeps it completely consistent with the simple version we will implement next. Here, we do not directly multiply by the Gaussian cumulative distribution function. We use a more easily computable approximation.

Next, I will show the manual implementation.

```python
# Manual implementation

def manual_gelu(x: torch.Tensor):
    return 0.5 * x * (1 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
```

You can look at this code and say: this performance must be terrible. We implement GELU in PyTorch like this: $0.5 x \left(1 + \tanh\left(0.79788456 \left(x + 0.044715 x^3\right)\right)\right)$. This formula looks complex, but it approximates the GELU function. Implementing it this way involves many operations: hyperbolic tangent, cubic operations, constant multiplication, addition, and multiplication with 0.5 and x. **If these operations need to call multiple different CUDA kernels, execution efficiency will be low**. This is the **intuitive judgment** we can make from the fusion concept.

```python
# Run both implementations

    x = torch.tensor([1.])
    y1 = pytorch_gelu(x)
    y2 = manual_gelu(x)
    # Check if results match
    assert torch.allclose(y1, y2)
```

<img src="/images/chapter7/chapter7-7-7-13-gelu-2330dc.png" width="800" alt="7-13-two gelu computation results">

We can run the code and see the figure above. Both implementations produce **identical computation results**. If possible, you can make sure that this holds on random Gaussian distributions.

**Now benchmarking**:

```python
def run_operation1(dim: int, operation: Callable) -> Callable:
     # Create a dim x dim random matrix
    x = torch.randn(dim, dim, device=get_device())
    # Return a function to perform the operation
    return lambda : operation(x)

manual_time = benchmark("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
pytorch_time = benchmark("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))

```

<img src="/images/chapter7/chapter7-7-7-14-gelu-ae9a70.png" width="800" alt="7-14-two gelu times">

From the figure above, we see the manual implementation requires 8.1ms to process a very large data volume. The PyTorch native implementation needs only 1.1ms.

### 7.4.2 Profiling Both Implementations

```python
    # Profile both implementations

    manual_gelu_profile = profile("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
    pytorch_gelu_profile = profile("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
```

<img src="/images/chapter7/chapter7-7-7-15-gelu-9f829b.png" width="800" alt="7-15-manual gelu profiling">

Now we analyze the underlying execution mechanism. The manual GeLU performs many operations. Although vectorized, multiple CUDA kernels are launched here. **Note the right side shows this CUDA kernel was called three times. This happens because there are many floating-point multiplication operations, plus addition operations and hyperbolic tangent computation. Each operation can add latency (mostly communication overhead), and this creates a large time overhead in the end**.

<img src="/images/chapter7/chapter7-7-7-16-pytorchgelu-12b2a5.png" width="800" alt="7-16-pytorch gelu profiling">

Now observe the PyTorch GELU implementation. **Just one CUDA kernel launch handles the entire task**. This approach is very, very fast, **because it launches only one CUDA kernel**.

We want to find a way to use CUDA kernels directly to achieve this. You can think that the PyTorch team must have implemented this in the lowest-level language, so we must too. But we will not use the lowest-level language directly. However, we will use the C++ API to write CUDA kernels.

### 7.4.3 Writing Kernels Using the C++ API

When we mention CUDA, we refer to the C language API for interfacing with and programming GPUs. Based on the GPU logical model described earlier, we will write a function f. When we call this CUDA kernel, it automatically executes function f on all elements of a vector or matrix. This gives the parallel computation we need.

In terminology: we will have a grid, which is a collection of thread blocks. Think of it this way: there is a task, split into several blocks. In a 2D grid, there are row and column coordinates. These are very useful when processing matrices. Each block has its dimensions, that is, the number of thread blocks it contains. This is the block dimension. Each block holds a group of threads internally, forming a hierarchical structure: grid contains thread blocks, thread blocks contain threads.

Each function receives three parameters in general. The parameters are block index (which thread block it belongs to), block dimension information, and thread index. Through these parameters, we can determine our coordinates in the matrix or vector and execute the corresponding logic.

```cpp
// File saved as gelu.cu, C++ CUDA code
// The Python code below uses cuda_gelu_src = open("gelu.cu").read() to invoke this code
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>


// Part 1: Kernel
__global__ void gelu_kernel(float* in, float* out, int num_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elements) {
        out[i] = 0.5 * x * (1.0 + tanh(0.79788456 * (x + 0.044715 * x * x * x)));
    }
}

inline unsigned int cdiv(unsigned int a, unsigned int b) {
    return (a + b - 1) / b;
}

// Part 2: gelu function

torch::Tensor gelu(torch::Tensor x) {
    TORCH_CHECK(x.device().is_cuda());
    TORCH_CHECK(x.is_contiguous());
    torch::Tensor y = torch::empty_like(x);
    int num_elements = x.numel();
    int block_size = 1024;
    int num_blocks = cdiv(num_elements, block_size);
    
    // Launch kernel
    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), num_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

```

Now we look at the `GELU` C++ code. This code has two parts. Part 1 above is `gelu_kernel`, the actual kernel responsible for computation work. It goes to the GPU to execute computation and return results. Part 2 is the `gelu` function. It is a wrapper that runs on the CPU and coordinates kernel launch, while the kernel executes on GPU.

**Part 1**

Now we look at the kernel itself. It is defined via `__global__ void gelu_kernel(float* in, float* out, int num_elements)`, which passes input/output pointers and element count. The `__global__` keyword here identifies this as a CUDA kernel function.

Each thread must process a single element i, but the system does not directly tell the thread its coordinate position. So we must compute it ourselves: `int i = blockIdx.x * blockDim.x + threadIdx.x;`. First get the block index `blockIdx.x` (since this is 1D), and multiply by block size `blockDim.x`. This gives the current block's starting position. Then add thread index `threadIdx.x`. This gives the global coordinate i. This coordinate computation pattern is common across all CUDA code.

There is no built-in bounds checking mechanism, so we must manually make sure that processing stays within the valid range. We make sure that i is less than the total element count: `if (i < num_elements)`. This lets end-position threads in memory-out-of-bounds positions execute nothing.

We execute the computation. Specifically, I will do: `out[i] = 0.5 * x * (1.0 + tanh(0.79788456 * (x + 0.044715 * x * x * x)));`. Get input data and access the i-th element via index. Compute the gelu function the same way as before. Then assign the result to the i-th position of the output array. Done.

**Part 2**

In the gelu function, these two key steps must always be done in Triton or CUDA code. We must always make sure of two things: `TORCH_CHECK(x.device().is_cuda()); TORCH_CHECK(x.is_contiguous());`. First, **make sure that input x is on a GPU device**, for example some CUDA tensor. If not, problems arise because we cannot do any computation on GPU. Second, we must **make sure that x is contiguously stored**. When we index into x, we perform many indexing operations. The system defaults to x being stored in contiguous memory blocks. If this condition is not met, we cannot achieve general-purpose processing. It must reside in contiguous memory blocks.

When we compute gelu, we receive input x and need output y, so we must allocate output space. Through `torch::Tensor y = torch::empty_like(x)`, we create an output tensor space (or output tensor pointer) with the same dimensions as x. Note that we do not call zeros here. This avoids extra operations since we will overwrite this memory later, a small optimization worth implementing.

Next, we must compute parameters. `int num_elements = x.numel();` is the total element count. `int block_size = 1024;` is the size of each block, that is, how many threads per block. `int num_blocks = cdiv(num_elements, block_size);` is the total number of blocks needed.

When we compute block count, we call the `cdiv` function. It divides total elements by block size and rounds up. This makes sure that those final elements that cannot be evenly divided by block size still get computed.

After this groundwork, we can launch the kernel. Through angle brackets, we specify block count and block size: `<<<num_blocks, block_size>>>`. These parameters go to the kernel instructions. Then we pass x and y pointers plus total element count: `x.data_ptr<float>(), y.data_ptr<float>(), num_elements`. These will be used to compute the kernel's boundary conditions.

In practice, memory almost never fragments because the system allocates contiguous memory space. Unless you are doing very unusual operations (like transpose), non-contiguous situations do not arise. So when you code at higher levels, be aware of one case. If you transpose and then traverse something stored column-major, memory is no longer contiguous. There will be gaps between all elements during indexing. Block size depends on two things. The first is whether there are enough blocks to saturate the streaming multiprocessors. The second is whether each block has sufficient workload.

```python
# Compile and run in Python
# CUDA is a C/C++ extension with APIs for managing GPU.
# Write f(i), CUDA kernel computes f(i) for all i.

# Grid: collection of thread blocks: numBlocks = (2, 4), blockDim = (1, 8)
# Thread block: collection of threads: blockIdx = (0, 1)
# Thread: single operation unit: threadIdx = (0, 3).
# You write code for threads to execute, using (blockIdx, blockDim, threadIdx) to decide what to do.

import os
import torch
from torch.utils.cpp_extension import load_inline

# Set debug mode so that CUDA tells you what went wrong if errors occur.
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


def create_cuda_gelu():

    cuda_gelu_src = open("gelu.cu").read()
    # The C++ code defines the gelu function

    cpp_gelu_src = "torch::Tensor gelu(torch::Tensor x);"
    # Compile the CUDA code and bind it to a Python module.
    ensure_directory_exists("var/cuda_gelu")
    if not torch.cuda.is_available():
        return None
    
    # `load_inline` makes it convenient to write CUDA code and bind it to a Python module for immediate use.  
    module = load_inline(
        cuda_sources=[cuda_gelu_src],
        cpp_sources=[cpp_gelu_src],
        functions=["gelu"],
        extra_cflags=["-O2"],
        verbose=True,
        name="inline_gelu",
        build_directory="var/cuda_gelu",
    )
    cuda_gelu = getattr(module, "gelu")
    return cuda_gelu

```

When you debug CUDA, set `CUDA_LAUNCH_BLOCKING=1`. This sacrifices some runtime performance but gives error message feedback. Otherwise, writing and debugging CUDA code is very difficult.

Next, we can use `load_inline` to load our written CUDA gelu code directly. This compiles a Python module in the Python environment. Now that we have defined the CUDA function, we can call it directly in Python. We will use C bindings to call this function. The CUDA gelu call is complete. I can make sure that the manual gelu and CUDA gelu results are consistent.

Now we benchmark both versions.

```python
if cuda_gelu is not None:
    cuda_time = benchmark("cuda_gelu", run_operation1(dim=16384, operation=cuda_gelu))
    cuda_gelu_profile = profile("cuda_gelu", run_operation1(dim=16384, operation=cuda_gelu))
```

<img src="/images/chapter7/chapter7-7-7-17-cudagelu-4133ad.png" width="800" alt="7-17-cuda gelu profiling">

Here we record the time needed to run the PyTorch version, similar to the previous test result, approximately 1.1ms. The manual implementation time, remember, was 8.1ms.

Our CUDA version reduced the time to 1.8ms. It does not yet fully reach the PyTorch implementation's level, but it is very close. Improving from 8ms to 1.8ms is pretty good progress, considering that the C code was not complicated to write.

**Now we profile.**

<img src="/images/chapter7/chapter7-7-7-18-cudagelu2-695d2e.png" width="800" alt="7-18-cuda gelu profiling 2">

This shows the `gelu_kernel` kernel was called. This is the code sent to GPU for execution. Then `aten::empty_like` was called for initialization, followed by `aten::empty_strided`, then CUDA kernel launch and device synchronization operations.

In the Self CUDA column, this single CUDA kernel (`gelu_kernel`) occupies 100% of GPU time. This is the effect we want.

We fused all operators together, which nicely solved the kernel fusion problem, and the results are quite good. These types of element-wise operations are easy to implement in CUDA. If you need to implement some new nonlinear function, you can write the corresponding CUDA kernel yourself.

But more complex operations are slightly more complex. For example, reduction operations require reading multiple values. Implementing FlashAttention is harder in the same way.

Why is our manual implementation slower than writing a CUDA version? The CUDA version sends data from GPU back to CPU, then x will reside in GPU. In the manual version, we allocate it in GPU and process it similarly to the CUDA implementation. But it does not stay continuously in the streaming multiprocessor. So once we execute x squared, that is a CUDA kernel. This multiplication operation reads the vector from global memory into the streaming multiprocessor, executes computation, then writes back. So this is all DRAM-to-SM communication cost, not CPU-to-GPU communication cost. Of course, if it were a CPU device, there is CPU transfer cost in addition to DRAM transfer cost.

Of course, we have better Python abstractions for writing CUDA kernels, namely Triton.

## 7.5 Triton

Triton is a domain-specific language developed by OpenAI in 2021. It makes GPU programming more accessible because you do not need to manage all GPU details. We can write everything in Python and no longer need to think about threads. Instead, we think about thread blocks.

Triton manages many annoying but automatically optimizable things. It can manage memory coalescing. We covered burst mode in the previous chapter: you can fetch four adjacent values from DRAM at once. You can retrieve data from memory, but it is grouped into calls of four adjacent elements or more. In this case Triton handles it automatically.

When it manages memory written by multiple threads within a streaming multiprocessor, it handles shared memory management. Within each SM, we sometimes need to stop or start threads. Triton can manage this automatically, but cross-SM scheduling or different SM operations are manual. So when you use Triton, you will think in terms of streaming multiprocessors. The compiler will handle more low-level details.

A great aspect of Triton is that it can substantially outperform many PyTorch implementations. It is like writing CUDA directly within familiar Python territory. It is all in Python, and you can single-step debug.

### 7.5.1 Writing with Triton

#### Triton Implementation of Softmax (entire row fits in one block)

One row of a matrix can fail to exceed the thread block size. Then we can assign an entire row to one thread block. Triton code is almost identical to regular PyTorch, because intra-block operations automatically cover reduction and broadcasting.

```python
@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)          # Each block handles one row
    row_start = pid * n_cols        # Starting address of this row
    offsets = row_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < (pid + 1) * n_cols  # Ensure no out-of-bounds

    x = tl.load(x_ptr + offsets, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)       # Find max (numerical stability)
    x_exp = tl.exp(x - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    y = x_exp / x_sum
    tl.store(y_ptr + offsets, y, mask=mask)
```

At launch, grid size equals row count. Each thread block independently completes that row's softmax computation. **One read/write of HBM suffices**, and no cross-block communication is needed.

---

#### Triton Implementation of Row Sum (data exceeds block size, requires tiled loop reduction)

When row length exceeds thread block size, we must **loop over multiple tiles within the block**. Each thread keeps a local accumulator, with final cross-thread reduction.

```python
@triton.jit
def row_sum_kernel(x_ptr, y_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)          # Responsible for row pid
    row_start = pid * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)  # Local accumulator

    for start in range(0, N, BLOCK_SIZE):
        offsets = row_start + start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < row_start + N
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        acc += x                     # Accumulate current tile

    result = tl.sum(acc, axis=0)     # Cross-thread reduction sum
    tl.store(y_ptr + pid, result)    # Write scalar result back
```

Key points:
- The outer loop traverses tiles along the column direction, and each time loads one tile's data and accumulates.
- After the loop ends, use `tl.sum` to complete inter-thread reduction, obtaining the row's sum.
- This **intra-block loop + local accumulation + final reduction** pattern is the core method for large rows. It also handles more general large dimensions. It is also the foundation for subsequent matrix multiplication tiling.
---

#### Triton Implementation of Matrix Multiplication (2D Tiling)

This is the most core operation in deep learning and the key case that introduces **two-dimensional tiling**.

**Problem with the naive implementation**. Each thread computes one element of output matrix C. Then it must repeatedly read A's rows and B's columns from HBM. The read/write count is O(M×K×N), and arithmetic intensity is low. So the operation is limited by memory bandwidth.

**Solution**: Tile C. Each thread block is responsible for one C tile. The block loops along the K dimension, and loads corresponding A and B tiles into shared memory. It performs local matrix multiplication within the block and accumulates. This way, each element needs only one read from HBM, and arithmetic intensity rises to O(tile_size).

```python
@triton.jit
def matmul_kernel(A_ptr, B_ptr, C_ptr, M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Determine which C tile the current block is responsible for
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Starting position of C tile
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Accumulator, stored in shared memory / registers
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Loop along K direction, loading A, B tiles
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        # Load A tile [BLOCK_M, BLOCK_K], B tile [BLOCK_K, BLOCK_N]
        a = tl.load(A_ptr + offs_m[:, None] * K + offs_k[None, :])  # Need mask
        b = tl.load(B_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, b)   # Execute matrix multiplication within tile and accumulate

    # Optional: fuse activation function
    # acc = tl.maximum(acc, 0)  # relu

    # Write back C tile
    tl.store(C_ptr + offs_m[:, None] * N + offs_n[None, :], acc)
```

Key points:
- The grid is 2D, corresponding to C matrix's tile partition.
- Loop along the K dimension. Each time load a small block of A and B into shared memory (`tl.load` automatically uses shared memory).
- `tl.dot` executes efficient local matrix multiplication.
- Activation functions (like ReLU) can be fused before write-back, achieving operator fusion.
- Arithmetic intensity depends on `BLOCK_K` and `BLOCK_M/N`. Larger tiles mean higher reuse rates, but shared memory size limits them.

---

#### Implementing GELU

```python
@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    # Input at `x_ptr`, output at `y_ptr`
    #     |        Block 0            |          Block 1          |      ...      |
    #                            BLOCK_SIZE                                 num_elements
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    # Indices where this thread block should operate
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Handle boundary
    mask = offsets < num_elements
    # Read
    x = tl.load(x_ptr + offsets, mask=mask)
    # Approx gelu is 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # Compute (tl.tanh doesn't exist, use tanh(a) = (exp(2a) - 1) / (exp(2a) + 1)
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp = tl.exp(2 * a)
    tanh = (exp - 1) / (exp + 1)
    y = 0.5 * x * (1 + tanh)
    # Store
    tl.store(y_ptr + offsets, y, mask=mask)

def triton_gelu(x: torch.Tensor):
    assert x.is_cuda
    assert x.is_contiguous()
    # Allocate memory for output tensor
    y = torch.empty_like(x)
    # Determine grid (elements divided into blocks)
    num_elements = x.numel()
    block_size = 1024  # Number of threads
    num_blocks = triton.cdiv(num_elements, block_size)
    triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=block_size)
    return y


```

`triton_gelu` is the wrapper Triton GELU code. It receives x, and two assertions make sure that x is on GPU and contiguous. Then it uses `empty_like` to allocate an output tensor y. The call `triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=block_size)` passes the same information to my kernel in simple form.

Now the Triton kernel is `triton_gelu_kernel`. This implements the same functionality as our earlier CUDA code, but now written elegantly in Python.

Input `x_ptr` will be at the x pointer location. Y pointer `y_ptr` is the output vector. `BLOCK_SIZE` represents the size of each block. `num_elements` will be the end position of my array.

```python
pid = tl.program_id(axis=0)
block_start = pid * BLOCK_SIZE
offsets = block_start + tl.arange(0, BLOCK_SIZE)
```

These three lines compute indices. `block_start = pid * BLOCK_SIZE` computes the current block's starting position, block ID times block size. Then we need to know our position within the block, and `offsets` will be the offsets. But note one difference. What we get is not a single offset, because we are not programming threads, we are programming blocks. This means that my offset is a vector, **not a single value**. This is performing vectorized operations, and vectorized operations will be handled by different threads. So here `offsets = block_start + tl.arange(0, BLOCK_SIZE)`. The offsets are the block's starting position plus a vector, that is, this block_size offset range. In other words, my offset is the collection of all these coordinates within the block.

Of course, at the very end, we can exceed the boundary. So we need a mask to handle all cases outside the vector boundary: `mask = offsets < num_elements`.

Now, I will load all data at once through a single vectorized operation: `x = tl.load(x_ptr + offsets, mask=mask)`. So x pointer plus offsets gives the values I want to process. After mask processing, they are loaded into x. This is the internal value we need, that is, the internal temporary vector.

Using this temporary vector, I will execute exactly the same GELU computation as before.

```python
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp = tl.exp(2 * a)
    tanh = (exp - 1) / (exp + 1)
    y = 0.5 * x * (1 + tanh)
```

There is no tanh function here, so we must compute it manually. This formula is exactly the same as what we used before. Then y will be the result computed through the formula above. After the computation, we must write it back to the output buffer, that is, the output vector: `tl.store(y_ptr + offsets, y, mask=mask)`. So the computation target position is y pointer plus offsets in the parentheses, plus the temporary value y and mask. Then perform the store.

This is very, very similar to the earlier operations, but this is the vectorized version. We can operate on an entire block at once. So unlike thinking from a thread perspective, we now think from a block perspective, but the difference is not large.

### 7.5.2 Triton Testing

```python
    manual_time = benchmark("manual_gelu", run_operation1(dim=16384, operation=manual_gelu))
    pytorch_time = benchmark("pytorch_gelu", run_operation1(dim=16384, operation=pytorch_gelu))
    cuda_time = benchmark("cuda_gelu", run_operation1(dim=16384, operation=create_cuda_gelu()))
    triton_time = benchmark("triton_gelu", run_operation1(dim=16384, operation=triton_gelu))
    triton_gelu_profile = profile("triton_gelu", run_operation1(dim=16384, operation=triton_gelu))
```

<img src="/images/chapter7/chapter7-7-7-19-tritongelu-9f2d50.png" width="800" alt="7-19-triton gelu profiling">

Manual GELU takes 8.1ms, the PyTorch version 1.1ms, the CUDA version 1.84ms, and the Triton version 1.848ms. Speed has not improved, but writing Triton code is much easier. We write in Python, think about block operations, and can do vectorized addition. If we handle more complex tasks, Triton handles many memory operations for you. This is really nice.

<img src="/images/chapter7/chapter7-7-7-20-tritongelu2-2096a0.png" width="800" alt="7-20-triton gelu profiling 2">

Profiling again shows that a single kernel launch consumes all GPU time, exactly what we want.

## 7.6 torch.compile

```python
def pytorch_compilation():
    compiled_gelu = torch.compile(manual_gelu)
    check_equal(compiled_gelu, manual_gelu)
    if not torch.cuda.is_available():
        return
```

Writing CUDA kernels is nice, but we possibly do not need to, because the tool `torch.compile` can achieve automatic optimization. What we do is stuff the cubic and exponential operations into a single CUDA kernel (`compiled_gelu = torch.compile(manual_gelu)`). `torch.compile` **can take unoptimized PyTorch code and generate optimized versions. It attempts automatic kernel fusion and other optimizations. This compiled gelu produces results equivalent to the original**. It uses PyTorch's existing JIT compiler to optimize code automatically.

<img src="/images/chapter7/chapter7-7-7-21-compile-a1ed4d.png" width="800" alt="7-21-compile time consumption">

Now looking at runtimes: manual 8.1ms, PyTorch 1.1ms, CUDA 1.8ms, and torch.compile only needs 1.47ms.

<img src="/images/chapter7/chapter7-7-7-22-compilgelu-3da56d.png" width="800" alt="7-22-compile gelu profiling">

Modern JIT compilers are very powerful. They can achieve operator fusion and other optimizations without human intervention. They are even slightly more optimized than what we did. So its performance is even slightly better than our code. Thus, `torch.compile` is truly excellent.

As for when to use `torch.compile`, this is a key question. For simple operations, `torch.compile` can allocate the right kernels if it knows the matrix shapes. These operations include basic operator fusion and matrix multiplication optimization. In these aspects, it is already outstanding, and it is hard for humans to do better here.

But optimizations like FlashAttention 1, 2, 3 are quite complex. Nowadays, `torch.compile` and Jax's XLA compiler can indeed achieve these. But that is because we understood that these were the right optimization directions only after the fact. Some optimization strategies are not easy to find. **For example, FlashAttention 3 uses low-level optimizations for H100 hardware, which are not intuitive for JIT compilers. These are scenarios where torch.compile struggles but humans can optimize**.

However, the core point is this. We **must not think about hand-writing CUDA kernels for every module, because that is likely a waste of time. But consider the case where you develop new architectures and encounter complex modules. GPU utilization is not ideal there, but you believe there is optimization potential. That is when it is worth using Triton**.

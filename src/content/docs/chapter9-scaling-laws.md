---
title: "Chapter 9: Scaling Laws"
description: "Chinchilla, compute-optimal setups, learning-rate schedules, and scaling experiments."
---

## 9.1 Introduction: Why Do We Care About Scaling Laws?

Scaling laws give an efficient and predictable engineering method. This method guides the development of a large language model (LLM). Imagine this scenario. You have access to 100,000 H100 GPUs for one month. Your goal is to build a top-tier open-source language model. With such enormous resources, you must make key decisions. These decisions cover infrastructure, data, model architecture, hyperparameters, model scale, and training duration. Traditional deep learning paradigms need expensive large-scale experiments to tune hyperparameters. This approach is not feasible in the LLM era. Scaling laws offer an alternative. Run small-scale experiments. Establish predictable relationships between performance and scale (data, model, compute). Then extrapolate these patterns to large scale.

## 9.2 History and Background of Scaling Laws

### 9.2.1 Theoretical Origins: Sample Complexity

In statistical learning theory, **sample complexity** describes the sample count that achieves a certain level of learning performance. For example, VC dimension theory gives an upper bound on generalization error:

$$ \epsilon(\hat{h}) \le \epsilon(h^*) + \mathcal{O}\left(\sqrt{\frac{d}{m}}\right) $$

This equation is a theoretical version of scaling laws. It predicts that error decreases with sample size $m$ at a rate of $1/\sqrt{m}$. But these bounds are **theoretical worst-case upper bounds**. They are not actual loss values, and they are often too pessimistic.

For more on sample complexity in statistical learning, see:
- [Carnegie Mellon University — VC Dimension and Model Complexity](https://www.cs.cmu.edu/~epxing/Class/10701/slides/lecture16-VC.pdf)
- [Nanjing University — Advanced Machine Learning: Computational Learning Theory](https://www.lamda.nju.edu.cn/aml22/PPT/Chap12.pdf)

### 9.2.2 Early Empirical Research

A 1993 NeurIPS paper from Bell Labs [《Learning Curves: Asymptotic Values and Rate of Convergence》](https://proceedings.neurips.cc/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Paper.pdf) was arguably the earliest (data) scaling law study. The authors found that classifier test error shows power-law decay as the training set grows. They proposed to predict large-dataset performance by fitting learning curves on small datasets. This is the same idea as modern scaling laws.

> **About NeurIPS**: The Conference on Neural Information Processing Systems (NeurIPS), formerly known as NIPS, is an academic conference. It covers machine learning and computational neuroscience. It runs each December. Scholars from Caltech and Bell Labs first proposed it in 1986, and the first conference took place in 1987. Until 2000, the conference was always in Denver, USA. Since then, it has taken place in multiple locations across the US, Spain, and Canada.

<div align="center">
   <img src="/images/chapter9/chapter9-9-79e6d3.webp" width="400" alt="Early Bell Labs research on (data) scaling laws" />
   <img src="/images/chapter9/chapter9-9-147930.png" width="400" alt="Early Bell Labs research on (data) scaling laws" />
   <p>Figure 9.1 Early Bell Labs research on (data) scaling laws</p>
</div>

Banko & Brill's classic ACL 2001 NLP paper [《Scaling to Very Very Large Corpora for Natural Language Disambiguation》](https://aclanthology.org/P01-1005.pdf) made an important point. On certain tasks, more data brings far greater performance gains than better algorithms (**more data matters more than better algorithms**). They plotted log-linear performance curves and proposed a viewpoint that still holds influence today. We must weigh investment in "algorithm R&D" against "data collection."

> **Confusion Set Disambiguation** is an NLP task. The model selects the correct word from a set of easily confused candidates, using context. Example:
> Confusion set: {to, two, too}
> Sentence: "I am going ___ the store."
> Task: The model must determine from context that "to" belongs in the blank, not "two" or "too."

<div align="center">
   <img src="/images/chapter9/chapter9-9-24b6ed.png"  alt="Learning curves on confusion set disambiguation tasks" />
   <p>Figure 9.2 Learning curves on confusion set disambiguation tasks</p>
</div>

Kolachina et al. (ACL 2012) [《Prediction of Learning Curves in Machine Translation》](https://aclanthology.org/P12-1003.pdf) confirmed one result. **Predictable mathematical relationships (particularly power-law relationships) exist between "data volume" and "model performance."** The research team used the then-mainstream Moses statistical machine translation system. They ran large-scale experiments across 30 different language-pair and domain combinations (for example, English-German and English-Spanish news). They tried different mathematical formulas to fit the relationship between "training data volume (x)" and "translation quality (y, BLEU score)":

Exponential family: $Exp_{3}$, $Exp_{4}$, $ExpP_{4}$
Power-law family: $Pow_3$, $Pow_4$
Logarithmic family: $ILog2$

Key conclusions from the paper:
- **Power Law fits best**. The parametric power-law function (Pow3) typically describes the learning curves of machine translation systems most accurately. This result means that model performance keeps improving as long as data continues to increase. It refutes the pessimistic assumption that "performance saturates quickly."
- **Performance is predictable**. With very little parallel data (for example, 10,000 sentence pairs), their method held prediction error within 1.5 BLEU. Even without any parallel data at all, they can still predict the shape of the learning curve roughly. They needed only an analysis of monolingual data features, such as morphological complexity.

<div align="center">
   <img src="/images/chapter9/chapter9-9-19f36c.png" width="400" alt="Curve fitting on test datasets using different curve families" />
   <img src="/images/chapter9/chapter9-9-40b1bb.png" width="400" alt="Curve fitting on test datasets using different curve families" />
   <p>Figure 9.3 Curve fitting on test datasets using different curve families</p>
</div>

Hestness et al. (2017) [《Deep Learning Scaling is Predictable, Empirically》](https://arxiv.org/abs/1712.00409) ran the earliest large-scale neural network scaling law research. They found that model performance follows a predictable power-law relationship across multiple tasks (machine translation, language modeling, speech recognition). They proposed the famous "three-phase" learning curve. The phases are the small data region, the power-law region, and the irreducible error region. In the small data region, performance is near random guessing. In the power-law region, improvement is stable. In the irreducible error region, performance hits a bottleneck.

<div align="center">
   <img src="/images/chapter9/chapter9-9-710f18.png" width="500" alt="Neural machine translation learning curve" />
   <p>Figure 9.4 Neural machine translation learning curve</p>
</div>

> Tatsu mentions this paper every time he teaches scaling laws: "Hestness et al. 2017 is the true origin of neural scaling, but they did not get the citations they deserved. This work was remarkably ahead of its time. They established scaling laws across multiple domains (MT, LM, Speech) and hypothesized the shape of scaling." The paper also showed incredible foresight. It already foreshadowed key concepts of the modern LLM era, such as "emergence," "compute scaling," and "performance-precision trade-offs."

<div align="center">
   <img src="/images/chapter9/chapter9-9-9-5-hestness2017-391646.webp"  alt="Key concepts proposed by Hestness (2017)" />
   <p>Figure 9.5 Key concepts proposed by Hestness (2017)</p>
</div>

> "In 2017, we already saw almost all the phenomena we discuss today. If people had seriously read and thought about this paper back then, they had understood this entire era much earlier."

## 9.3 LLM Scaling Behavior

When we scale dataset size or parameters, we always assume the other variable is at saturation. For example, if we scale dataset size, the model size must be far larger than the dataset size can saturate. If data volume far exceeds parameter count, we eventually reach saturation (asymptote). But we try to avoid approaching the asymptote.

OpenAI's [《Scaling Laws for Neural Language Models》](https://arxiv.org/abs/2001.08361) found one key result. **Language model performance has power-law relationships with compute (C), model parameters (N), and dataset size (D).**

<div align="center">
   <img src="/images/chapter9/chapter9-9-b805aa.png"  alt="Language modeling performance steadily improves as model scale, dataset size, and training compute increase" />
   <p>Figure 9.6 Language modeling performance steadily improves as model scale, dataset size, and training compute increase</p>
</div>

We typically assume training and test data follow the same distribution. But scaling laws still hold even when training and test data come from different sources. For example, train on Common Crawl and test on Wikipedia.

<div align="center">
   <img src="/images/chapter9/chapter9-9-1476a5.png"  alt="Scaling laws when training and test data come from different sources" />
   <p>Figure 9.7 Scaling laws when training and test data come from different sources</p>
</div>

### 9.3.1 Data vs. Performance

When we talk about data scaling laws, we mean that some simple formula maps dataset size (n) to excess error.

> **Excess Error** is the difference between your current model's generalization error and the minimum possible generalization error. The theoretically optimal model (or Bayes-optimal model) achieves that minimum. Excess error measures the portion of error that you can "improve" through better algorithms, more data, and better models. It is the opposite of the **irreducible error**, which you cannot eliminate by improving the model or adding more data.

The learning curve has three phases:
- **Best Guess Error**: Model performance equals "random guessing" (for example, in a classification task, always predicting the most frequent class). In this phase, adding small amounts of data barely helps.
- **Power-law Region**: Exponential increases in data volume bring linear decreases in error. As long as you stay in this region, piling on data steadily improves performance.
- **Irreducible Error Region**: Error will not decrease further, no matter how much more data you add. This phase comes from noise in the data itself, which is called Bayes Error. Examples include blurry images and labeling errors. It can also come from insufficient model capacity, meaning the model is too small to learn more.

We mainly focus on the region from the power-law region to the irreducible error region. This region helps us determine the current state of our model. The model is either "data-starved" (Phase 2) or at the "ceiling" (Phase 3).

<div align="center">
    <img src="/images/chapter9/chapter9-9-b29a46.png" width="500" alt="Power-law relationship between data size and model error" />
    <p>Figure 9.9 Power-law relationship between data size and model error</p>
</div>

<div align="center">
    <img src="/images/chapter9/chapter9-9-df2a9e.png" width="500" alt="Neural machine translation learning curve" />
    <p>Figure 9.8 Neural machine translation learning curve</p>
</div>

Here is an empirical observation. Plot dataset size on the x-axis and model error (Test Loss) on the y-axis, on a **log-log plot**. The points appear as a straight line. Mathematically, a straight line on a log-log plot means that a **power law** relationship exists between the two variables.

> **Log-log plot**: A special type of chart. Both the x-axis and y-axis scales are exponential, like $10^1, 10^2, 10^3...$. This type of chart detects power-law relationships.

The x-axis represents the amount of data used to train the model (number of tokens). The y-axis represents the model's loss on the test set. Lower Loss means the model predicts more accurately and performs better. Blue points are actual experimental data. The gray line is the fitted straight line.

We expect error to be monotonic. With more training data, error decreases. But we do not know the precise functional form. When we say it is a power law, we mean it is linear in log space. If a relationship is linear in log coordinates, then a polynomial expresses the relationship between the x-axis and y-axis. But why polynomial? Let us answer through two examples.

#### Example 1: Mean Estimation

Suppose we have data points $x_1, ..., x_n$ from a normal distribution $N(\mu, \sigma^2)$. Our task is to estimate the true mean $\mu$ by computing the sample average $\hat{\mu} = \frac{\Sigma x_i}{n}$. The mean squared error is: $\mathbb{E}[(\hat{\mu} - \mu)^2] = \frac{\sigma^2}{n}$. Error is inversely proportional to sample size $n$. Taking the log: $\log(Error)=-\log(n)+2\log(\sigma)$. This is a straight line with slope $-1$.

For neural networks, scaling exponents are much smaller: machine translation is -0.13, speech is -0.3, language models are -0.095. These values are much slower than the $1/n$ rate. Why?

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-10-35b02a.webp" width="500" alt="Scaling exponents for three different tasks" />
    <p>Figure 9.10 Scaling exponents for three different tasks</p>
</div>

Neural networks are non-parametric models. They can fit arbitrarily complex functions. For a $d$-dimensional non-parametric learning problem, the error decay rate is approximately $n^{-1/d}$. This result means one fact. **The scaling law exponent $\alpha$ reflects the "intrinsic dimension" of the data manifold.** A smaller exponent means a higher intrinsic dimension. It also means a harder learning task. It also means a harder learning task.

> "Non-parametric" here does not mean there are no parameters. It means that the number of parameters is not fixed. The model's complexity can also grow without limit as the data volume increases.

#### Example 2: 2D Prediction Task

Take a 2D unit box with $n$ uniformly distributed points. We want to predict the target function $f(x)$. The true value $y$ contains noise $N(0,1)$. We do not know what $f(x)$ looks like (non-parametric). The simplest yet most effective method is the **"grid-slicing"** histogram method. We slice the 2D plane into many small squares, with side length set to $n^{-1/4}$.

> Why slice this way? There is an implicit **Bias-Variance Tradeoff** here:
> - **Squares too small**: Too few samples fall into each square. The computed average then fluctuates wildly (high variance).
> - **Squares too large**: The function varies too much within the square. One average is then inaccurate for the entire square (high bias).
>
> Therefore, we take the **optimal balance point**, which gives the optimal side length $n^{-1/4}$.

Side length is $n^{-1/4}$. The 2D area is $(n^{-1/4})^2 = n^{-1/2} = 1/\sqrt{n}$. Total area is 1, so total square count is $\sqrt{n}$. Total samples $n$ divided by square count $\sqrt{n}$ equals $\sqrt{n}$. That means **each square contains on average $\sqrt{n}$ samples**.

Statistics tells us that error (variance) is proportional to $1/k$ when we use $k$ samples to estimate the mean. Here $k = \sqrt{n}$. So **Error $\approx 1/\sqrt{n}$**.

In 3D or higher, the same logic holds. Only the exponent changes. In 2D, error is $n^{-1/2}$. In $d$ dimensions, the error formula generalizes to: $Error = n^{-1/d}$.

Taking log of the formula above (plotting on a log-log plot): $\log(Error) = -\frac{1}{d} \log(n)$. Let $y = \log(Error)$, $x = \log(n)$. This gives the line equation: $y = -\frac{1}{d}x + C$.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-11-scaling-laws-6555e4.png" width="500" alt="Relationship between dimension and scaling law slope" />
    <p>Figure 9.11 Relationship between dimension and scaling law slope</p>
</div>

[Bahri et al. (2021)](https://arxiv.org/pdf/2102.06701) tried to demonstrate one claim through experimental data. **The scaling law slope $\alpha$ is indeed determined by the data's intrinsic dimension $d$.**

The **pink points** (Teacher-Student) in the figure are synthetically generated data. We can see they fall perfectly on a straight line (black dashed line). This result proves that in theoretically controlled experiments, the scaling law slope is indeed strictly determined by dimension. The **other colored points** (Real Datasets) represent real-world image datasets (like CIFAR-10 and MNIST). They also roughly align along the line, though with some deviation near the gray dashed line.

This result strongly supports the "intrinsic dimension theory." It shows the same trend for both artificial and real data. Higher data intrinsic dimension means a smaller scaling law slope $\alpha$. In this plot, higher intrinsic dimension is further right on the x-axis. The y-axis value is the reciprocal, so a smaller slope gives a larger y-axis value. The model is then harder to train.

However, intrinsic dimension estimation methods are very unreliable. So this conclusion is not airtight. For complex data like "cat photos" or "Shakespeare's text," we **cannot precisely compute** its intrinsic dimension. Current estimation algorithms (Estimators) often have large errors and unstable results. The chart shows correlation. But this result can partially come from our chosen estimation method, which happened to match the theory. We cannot yet be 100% certain that scaling laws are entirely determined by intrinsic dimension alone.

#### Data Composition and Scaling Laws

OpenAI's scaling laws paper found one important fact. **Dataset composition affects only the offset (intercept), not the slope**. This result means you can run data selection experiments on much smaller models. You do not need to train at massive scale.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-12-9f937c.png" width="500" alt="Data composition only affects the offset" />
    <p>Figure 9.12 Data composition only affects the offset</p>
</div>

Hashimoto (2021) in [Model Performance Scaling with Multiple Data Sources](https://proceedings.mlr.press/v139/hashimoto21a/hashimoto21a.pdf) studied how data composition affects scaling laws.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-13-c203b9.png" width="500" alt="How data mixing ratios affect scaling laws" />
    <p>Figure 9.13 How data mixing ratios affect scaling laws</p>
</div>

In the **left figure**, three lines represent three different data mixing ratios $q$. For example, $q=0$ means all data from source A, and $q=0.56$ means a mix with source B. These three lines have the **same slope**, regardless of $q$. This result means the **rate** at which the model improves with increasing data volume is unchanged, whatever the mix. The exponent $\alpha$ stays constant. Although the slope is the same, the **vertical positions (intercept)** of the lines differ. The orange line ($q=0.22$) is clearly lower than the blue line ($q=0.00$). This result means that at the same data volume, **better data ratios bring lower error**.

In the **right figure**, the x-axis represents the data source ratio $q$ (from 0 to 1). Here 0 means only data source A, 1 means only data source B, and 0.5 means half each. The error intercept is highest (worst performance) when the model uses only a single data source ($q=0$ or $q=1$). The curve reaches its lowest point when $q \approx 0.5$. This result means that **mixing two data sources (diversity) greatly reduces model error**.

Summary:
- **Exponent $\alpha$ (slope)**: Determined by model architecture or task intrinsic dimension. **Changing data mixing ratios alone cannot change this "learning rate."**
- **Constant $C$ (intercept)**: Determined by **data quality and ratio**. This result means you can lower the constant $C$ by optimizing data ratios. One example is making data more diverse.

#### Data Repetition

In practice, data is finite. What happens when we repeat the same data across multiple epochs?

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-14-f08248.png" width="500" alt="Effect of repeated data vs. new data on model performance" />
    <p>Figure 9.14 Effect of repeated data vs. new data on model performance</p>
</div>

Within ~4 epochs, the solid and dashed lines almost overlap. This result means repeated data in the early stage (within about 4 times) is nearly as effective as new data. Beyond 4 epochs, the solid line begins to clearly deviate from the dashed line. Benefits from repeated data then diminish fast. Around 40 epochs, the solid line completely flattens. Repeated data then becomes completely worthless. The model learns nothing new, no matter how much more you train, and it can even begin to overfit.

The **right figure** answers a question. "If I must repeat data, how do I allocate my compute? How big is the model, and how long do I train?"

The blue dashed line represents a fixed compute budget. Any point on this line costs the same money and time. The black solid line assumes the optimal configuration when data is unlimited (Chinchilla Optimal). The red solid line is the optimal configuration when data is limited (must repeat data). The yellow star (Standard Strategy) recommends training 178B Tokens (7.1 Epochs) with a larger model (8.67B parameters). The red star (Data-Constrained Strategy) recommends training 242B Tokens (9.7 Epochs) with a slightly smaller model (6.34B parameters).

When data is scarce and you must repeat data, you must slightly reduce model size. You must also increase training epochs for the best result. But even then, the lowest Loss you can achieve (2.359) is only marginally better than the standard strategy (2.376). It cannot alter the big picture.

The effective data formula quantifies the value of repeated data against new data:

$$ D' = U_D + U_D R_D^* (1 - e^{\frac{-R_D}{R_D^*}}) $$

$D'$ (Effective data) represents the effective data volume, which is how much knowledge the model feels it has learned. $U_D$ (Unique tokens) is the amount of unique data (original dataset size). $R_D$ (Repetition) is the number of repetitions (Epochs). The first term $U_D$ is the base data volume. The second term contains the $(1 - e^{-x})$ form, a classic **saturation function**. As repetition count $R_D$ increases, this term gradually approaches a constant ceiling. This result means the effective data volume $D'$ has a ceiling. It cannot grow without limit, no matter how many times you repeat.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-15-a1a048.webp" width="500" alt="Data selection strategy at large scale" />
    <p>Figure 9.15 Data selection strategy at large scale</p>
</div>

We need to do data selection in a big data environment. Which is better: repeating wiki 10 times, or including new data? The following study from CMU essentially explores **the trade-off between repeating data and selecting lower-quality new data**.

In the figure, data quality is divided into different "pools" (Pools). Pool E is the highest. Quality decreases in the order D, C, A, B, F. The right figure's green line (Bucket E only) uses only the highest quality data. The blue line (E+D) mixes in second-best data. The red and yellow lines (E+D+C) mix in more ordinary data.

The key finding from this research: **data selection strategy must change with training scale (compute budget).**
- If you train only a small model (or make a demo), use only the highest quality data. A small data volume is fine.
- If you train a GPT-4 class ultra-large model, overly strict data filtering is harmful. You must relax standards and feed those "decent" data to the model as well. At large scale, **new data matters more than data quality.**

---

**Review:**
- A log-log linear relationship exists between data and error
- This relationship holds across different domains and model types
- The mean estimation example gives a good theoretical understanding
- Application: data collection / management

---

### 9.3.2 Model Size vs. Performance

Scaling laws also apply to model size. We can predict large-scale performance by comparing scaling curves of different architectures or hyperparameters at small scale.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-16-transformerlstm-1255ce.png" width="500" alt="Transformer vs. LSTM scaling comparison" />
    <p>Figure 9.16 Transformer vs. LSTM scaling comparison</p>
</div>

Transformer not only outperforms LSTM at the same parameter count, but its scaling curve slope is steeper. This result means the performance gap widens as model size increases.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-16-transformer-lstm-1e4ebf.png" width="500" alt="Performance comparison of Transformer and LSTM at different parameter scales" />
    <p>Figure 9.16 Performance comparison of Transformer and LSTM at different parameter scales</p>
</div>

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-17-flops-vs-b4c7ac.webp" width="500" alt="Compute vs. Performance (FLOPs vs Performance) for different models and architectures" />
    <p>Figure 9.17 Compute vs. Performance (FLOPs vs Performance) for different models and architectures</p>
</div>

In [Scaling Laws vs Model Architectures: How does Inductive Bias Influence Scaling?](https://arxiv.org/pdf/2207.10551), researchers compared standard Transformers with various Transformer variants. The comparison uses negative log-perplexity.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-18-transformer-56670a.webp" width="500" alt="Relationship between compute and performance for Transformer and its variants" />
    <p>Figure 9.18 Relationship between compute and performance for Transformer and its variants</p>
</div>

Green points represent standard Transformers. Red points represent specific variants or setups. Labels (Mini, Small, Base, Large, XL) indicate model sizes. Across Transformer variants, performance (measured by Negative Log-Perplexity) has a strong positive correlation with compute (FLOPs). This relationship holds universally across different architectures and model sizes.

### 9.3.3 Hyperparameters vs. Performance

#### Optimizer Selection: Adam vs SGD

The same method can compare optimizers. [Experiments show](https://arxiv.org/pdf/1712.00409) that on RHN (Recurrent Highway Nets), Adam typically has better scaling characteristics (lower curve) than SGD.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-19-78f8d7.png" width="500" alt="Optimizer comparison" />
    <p>Figure 9.19 Optimizer comparison</p>
</div>

#### Depth/Width: Number of Layers

People generally believe that deeper layers bring significant improvement. But the [right figure](https://arxiv.org/pdf/2001.08361) shows that increasing from 1 to 2 layers brings enormous performance gains. Beyond a certain depth, gains from adding more layers diminish.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-20-layers-39d1c9.png" width="500" alt="Effect of layer count on model performance" />
    <p>Figure 9.20 Effect of layer count on model performance</p>
</div>

Notably, not all parameters produce the same scaling law. If embedding parameters are part of the model, the scaling law looks very different (left figure). It is not a linear relationship.

> If embedding parameters are counted, the depth scaling law becomes "very funky-looking." So the authors decided to exclude them. They exclude all embedding parameters and count only non-embedding parameters. "Because you can convince yourself: embeddings are just table lookups. It is the other parameters that do the computation."

In the figure below, the middle plot's x-axis is the width-to-depth ratio. It includes not only different model sizes but also different width/depth ratios. The curve shapes are similar across different x-axis positions. Performance is optimal between 10~100.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-21-49d75c.png" width="500" alt="Effect of model width and depth on performance" />
    <p>Figure 9.21 Effect of model width and depth on performance</p>
</div>

**Feed-Forward Ratio** $d_{ff} / d_{model}$: the ratio of the Transformer's internal MLP layer width to the model's hidden dimension. Between $10^0$ (1) and $10^1$ (10), the curve is almost flat. This result means model performance barely changes whether this ratio is 2, 4, or 8. Performance degrades only when the ratio is particularly large (>10), which wastes parameters on MLP.

**Aspect Ratio** $d_{model} / n_{layer}$: small values mean small $d_{model}$ and large $n_{layer}$. The model is then **tall and thin** (Deep & Narrow). Large values mean large $d_{model}$ and small $n_{layer}$. The model is then **short and wide**. You can train a **48-layer, 1600-dim** model or a **6-layer, 4288-dim** model. As long as total parameter count is the same, the final Loss differs by less than 3%.

**Attention Head Dimension** $d_{model} / n_{head}$: the size of each attention head. Model performance barely changes when you set the head size to 64 or 128. This holds as long as total parameter count is unchanged.

#### Batch Size

Noise scale: the expected gradient noise when randomly sampling within a batch.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-22-bd4674.webp" width="500" alt="Batch size and critical value" />
    <p>Figure 9.22 Batch size and critical value</p>
</div>

When batch size is below the critical value, increasing batch size reduces gradient noise. Training speed then improves approximately linearly (Perfect Scaling). When batch size exceeds the critical value, returns diminish fast (Ineffective Scaling).

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-23-ccf702.webp" width="500" alt="Critical batch size and model performance" />
    <p>Figure 9.23 Critical batch size and model performance</p>
</div>

As you try to reduce loss, you move left to right on the graph (x-axis: 10→6→4→3). The critical batch size increases, and the overall batch size becomes larger. So, **the smaller the target loss, the larger the overall batch size you can use**.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-24-6a3bec.png" width="500" alt="Choosing the optimal batch size" />
    <p>Figure 9.24 Choosing the optimal batch size</p>
</div>

As compute and model scale increase, how do we scale training?
- Large batch size, same number of steps
- Fixed batch size, more steps

#### Learning Rate

When we scale up models, how does the learning rate adjust? Typically, as the left figure below shows, the optimal learning rate depends on model scale. Larger models generally need smaller optimal learning rates.

[μP (Maximal Update Parametrization)](https://arxiv.org/pdf/2203.03466) (right figure) uses a special parameterization and initialization scheme (scale-aware initialization). This scheme can keep the optimal learning rate **stable** across different model scales. This result means you can find the optimal learning rate on a small model. Then you can apply it directly to train a trillion-parameter model without re-tuning.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-25-p-18ee14.png" width="500" alt="Standard approach vs μP improvement" />
    <p>Figure 9.25 Standard approach vs μP improvement</p>
</div>

The [table](https://arxiv.org/pdf/2304.06875) below shows how to implement μP. The core idea is to adjust initialization and learning rate based on the model's width scaling factor $r$.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-26-p-0adb91.png" width="500" alt="Different implementations of μP" />
    <p>Figure 9.26 Different implementations of μP</p>
</div>

Suppose we scale model $M$ to $M'$, expanding width by a factor of $r$:
* For matrix-type parameters (like weight matrices in Transformers), you must **divide the AdamW learning rate by $r$** ($l/r$). This step is the most important one. It generally means that larger models need smaller learning rates.
* **Initialization Variance (matrix-like)**: Initialization variance also must be **divided by $r$** ($\sigma/r$). This result means that larger models must have initial weights closer to 0, which prevents signal explosion in deep networks.
* **Others**: For vector-type parameters (like Bias and LayerNorm), typically unchanged.

In summary, if we naively scale up, the optimal learning rate changes, which makes training difficult. We need a **"Scaling Aware"** initialization and learning rate strategy (μP) to keep hyperparameters stable across different model scales.

### 9.3.4 Scaling Behaves Differently Across Downstream Tasks

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-27-scaling-6c1cc4.png" width="500" alt="Scaling behaves differently across downstream tasks" />
    <p>Figure 9.27 Scaling behaves differently across downstream tasks</p>
</div>

Left figure: the x-axis is compute, and the y-axis is perplexity. Both are in log scale. The figure shows a very good correlation.

Right figure: the y-axis is SuperGLUE accuracy. There is no linear relationship at all. Some models are clearly much better than others.

> "This is one of the worst correlations I have seen from upstream to downstream. But it is a very important warning. Scaling laws **typically only apply on the perplexity side**. The transfer from perplexity to downstream is far more uncertain than you think."

> "This is one of the worst correlations I have seen from upstream to downstream. But it is a very important warning. Scaling laws **typically only apply on the perplexity side**. The transfer from perplexity to downstream is far more uncertain than you think."

### 9.3.5 Practice Recommendations

Before training, we can select optimizers, model depth, and model architecture. Train small models first, then extrapolate the results to predict large model performance.

Steps:
- Train on small models
- Establish some form of scaling law
- Set optimal hyperparameters

## 9.4 Joint Scaling: Model, Data, and Compute

### 9.4.1 Joint Scaling Laws

#### Joint Scaling of Model Size (N) and Data Volume (D)

Under a fixed compute budget, do we train a larger model or use more data to train a smaller model?

To address this question scientifically, we need a formula. This formula considers both "data volume ($n$)" and "model size ($m$)." This is the **joint scaling law**. **Rosenfeld et al. (2020)** and **Kaplan et al. (2020)** almost simultaneously proposed the joint data-model scaling law:

<div align="center">
    <img src="/images/chapter9/chapter9-fig-9-28-2.png" width="500" alt="Joint scaling law forms" />
    <p>Figure 9.28 Joint scaling law forms</p>
</div>

**Rosenfeld et al. (2020)** proposed $Error = n^{-\alpha} + m^{-\beta} + C$. This formula intuitively decomposes error into three parts:
- **Error from data** ($n^{-\alpha}$): less data means a larger term.
- **Error from model** ($m^{-\beta}$): a smaller model means a larger term.
- **Irreducible error** ($C$): the task's inherent difficulty baseline.

This result means that if your model is too small ($m$ very small), the middle term becomes large. Total error will not come down, no matter how much data ($n$) you add.

**Kaplan et al. (2020)** proposed $Error = [m^{-\alpha} + n^{-1}]^\beta$. This is another form from OpenAI. It also describes the coupling between model size and data volume, but it considers only the reducible error term. So it has no constant term $C$.

The figure below shows a training plan. It trains on green small data and small models, then extrapolates to red large data and large models:

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-29-3ebe94.webp" width="500" alt="Joint scaling of parameters, compute, and data" />
    <p>Figure 9.29 Joint scaling of parameters, compute, and data</p>
</div>

The x-axis is parameter count. Color represents compute. Data volume is the third axis.

#### Compute vs. Performance Trade-off

This figure (from Kaplan et al. 2020/2021) shows the relationship between model size and performance under different compute budgets.

<center class="half">
    <img src="/images/chapter9/chapter9-9-9-30-2589dd.png" width="400" alt="Model size vs. performance under different compute budgets" />
    <img src="/images/chapter9/chapter9-9-9-30-2-755678.png" width="400" alt="Model size vs. performance under different compute budgets" />
    <p>Figure 9.30 Model size vs. performance under different compute budgets</p>
</center>

Left figure: each colored line represents a fixed compute budget. For each fixed compute budget, a unique optimal model size exists. If you have money, build large models. If you have a limited budget, large models perform worse than small ones.

Right figure: small models start with rapidly dropping Loss (fast start), but they quickly flatten. Large models start with relatively higher Loss (slow start, because many parameters are hard to train). But as compute investment increases, they overtake small models, and Loss can continue to drop to lower levels.

### 9.4.2 Chinchilla

DeepMind's Chinchilla paper (Hoffmann et al., 2022) fitted this joint scaling law precisely through large-scale experiments. It arrived at a startling conclusion:

> For a given compute budget, model size and data volume must increase in proportion.

**Kaplan's original conclusion**: $N_{opt} \propto C^{0.73}, D_{opt} \propto C^{0.27}$. **Tokens per param decreases as compute increases**. This result means that the more compute you have, the more you must train **larger models** (with relatively less data).

Previous models (like GPT-3) were generally "too large, under-trained." Chinchilla found the ratio for compute-optimality. The ratio of data (tokens) to model parameters must be approximately 20:1.

This result means a 70B model (Chinchilla-70B) must be trained with roughly $70B \times 20 = 1.4T$ tokens. Its performance can then exceed a 175B model (GPT-3) trained on less data.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-31-kaplan-vs-chinchilla.png" width="500" alt="Kaplan vs Chinchilla" />
    <p>Figure 9.31 Kaplan vs Chinchilla</p>
</div>

> "I particularly like the Chinchilla paper because it provides three different methods to estimate the data-model tradeoff. These methods make you less dependent on modeling assumptions."

Chinchilla used three methods. Each method finds the optimal combination of model size (N) and data volume (D) under a fixed compute budget (FLOPs):

- **Minimum over runs**: Take the lower envelope of all training curves.
- **IsoFLOP analysis**: At fixed FLOPs, sweep different N and D combinations to find the performance-optimal point.
- **Joint fits**: Train models on an N-D grid and fit a joint scaling function directly.

All three methods pointed to the same conclusion. The optimal scaling exponent for both D and N is almost exactly 0.5. This value means the optimal D/N ratio is constant. Chinchilla's specific ratio is approximately 20 tokens per parameter. This means the following. **Rather than training an enormous model, use the same compute budget to train a smaller but more data-sufficient model. The latter performs better**.

### 9.4.3 Why Do Kaplan and Chinchilla Differ So Much?

<center class="half">
    <img src="/images/chapter9/chapter9-9-9-32-explanation1.png" width="400" alt="Explanations for the large Kaplan-Chinchilla difference" />
    <img src="/images/chapter9/chapter9-9-9-32-explanation2.png" width="400" alt="Explanations for the large Kaplan-Chinchilla difference" />
    <img src="/images/chapter9/chapter9-9-9-32-method3-error.webp" width="400" alt="Explanations for the large Kaplan-Chinchilla difference" />
    <p>Figure 9.32 Explanations for the large Kaplan-Chinchilla difference</p>
</center>

**Explanation 1**: Kaplan excluded embedding parameters (counting only non-embedding params). At small compute budgets, warmup was too high, and learning rate decay was probably not tuned properly. **Choosing non-embedding vs. total params changes the parameter counting method, and this choice changes the $N_{opt}(C)$ exponent.**

**Explanation 2**: The non-embedding vs. total params choice, plus small nonlinearities in fitting. Both effects stacked together and produced large exponent differences.

**Interesting footnote: Chinchilla Method 3 had an error** (Besiroglu et al. 2024):

> "Someone did data forensics. They recovered Chinchilla Method 3's original data and re-fitted it, and the results matched Methods 1 and 2. So Method 3's deviation was an error in the original paper."

### 9.4.4 From Training-Optimal to Inference-Optimal

Chinchilla's law is training-optimal. Its goal is the best-performing model under a fixed training compute budget. But in actual deployment, inference cost dominates the total cost of a model's lifecycle. A smaller model has lower inference cost. It will be more economically viable, even if it is slightly more expensive to train.

Therefore, the industry trend is **"over-training"** small models. These models train with data far beyond Chinchilla proportions to gain stronger inference capability.

**Historical trend of actual token/param ratios**:

| Model | tokens / param |
|------|---------------|
| GPT-3 | ~2 |
| Chinchilla | ~20 |
| LLaMA 65B | ~22 |
| Llama 2 70B | ~29 |
| Mistral 7B | ~110 |
| Llama 3 70B | ~215 |

This trend indicates that the industry is willing to invest more compute resources during training. The goal is a model that is smaller and more efficient at a given capability level. This reduces inference latency and cost.

**Widespread application of IsoFLOP**: The method also applies to models other than language models. Diffusion (Gulrajani et al. 2023) and MoE (Abnar et al. 2025) also use IsoFLOP to optimize architecture choices.

## 9.5 Scaling Laws for Diffusion Models

Previously, people mainly studied scaling laws on autoregressive models (like GPT-style LLMs). [Likelihood-Based Diffusion Language Models](https://arxiv.org/pdf/2305.18619) studied the validation of scaling laws on Diffusion Models. The main finding is that diffusion models also follow the same scaling laws.

<center class="half">
    <img src="/images/chapter9/chapter9-9-9-33-1-a4cf44.png" width="400" alt="Scaling laws for diffusion models" />
    <img src="/images/chapter9/chapter9-9-9-33-2-680895.png" width="200" alt="Scaling laws for diffusion models" />
    <p>Figure 9.33 Scaling laws for diffusion models</p>
</center>

The "Iso" prefix means "equal." IsoFLOP is about finding the optimal balance. It balances model size (parameter count) against training data volume under a fixed total compute budget. The left figure shows autoregressive model IsoFLOP curves. The middle figure shows diffusion model IsoFLOP curves. The right figure connects all the "stars" (optimal points) from the left and middle figures. On a log-log plot, these optimal points form a straight line, which means diffusion models also strictly follow power laws. As long as we increase compute, we can predict how well diffusion models will perform.

## 9.6 Case Studies and Implementation Details of Scaling

As LLMs enter the production era, the industry has become increasingly cautious. Companies disclose core scaling strategies rarely, including data-model trade-offs and hyperparameter selection. So we can glimpse their internal logic only through a few publicly available, detailed research cases. This section analyzes three exemplars in depth: Cerebras-GPT, MiniCPM, and DeepSeek. It helps readers understand how developers of modern top-tier language models use scaling laws to design and optimize their models.

### 9.6.1 Cerebras-GPT

[Cerebras-GPT](https://arxiv.org/pdf/2304.03208) followed Chinchilla scaling laws (20 tokens per parameter). It trained 7 GPT-3-style models from 0.1B to 13B. It was the first to publicly prove the effectiveness of muP (Maximal Update Parametrization) in large model scaling.

- Models using muP exhibit **more stable** scaling behavior

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-34-mp-19b69e.png" width="500" alt="muP demonstrates more stable scaling laws" />
    <p>Figure 9.34 muP demonstrates more stable scaling laws</p>
</div>

- Using muP brings **more predictable** scaling

Researchers first trained a small model (10M parameters) using muP scaling laws. Then they transferred these hyperparameters to larger Cerebras-GPT models.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-35-mp-e8d4db.png" width="500" alt="muP demonstrates more predictable scaling laws" />
    <p>Figure 9.35 muP demonstrates more predictable scaling laws</p>
</div>

The paper's appendix also provides detailed implementation comparisons between Standard Parameterization (SP) and muP:

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-36-spmp-c1342b.webp" width="500" alt="Detailed implementation comparison of SP and muP" />
    <p>Figure 9.36 Detailed implementation comparison of SP and muP</p>
</div>

The figure shows how the Cerebras team found optimal hyperparameters for their μP models. The core idea is "µTransfer." Find a good set of hyperparameters on a small model. Then apply them directly to large models. You do not need to re-tune for each large model.

Random hyperparameter search on three key hyperparameters using a 40M parameter small model:

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-37-5b32d1.png" width="500" alt="Random hyperparameter search on three key hyperparameters using a small model" />
    <p>Figure 9.37 Random hyperparameter search on three key hyperparameters using a small model</p>
</div>

Left: η_base (base learning rate). Middle: σ_base (base weight initialization std). Right: m_emb (embedding scaling factor). Final determined hyperparameters: η_base = 6e-3, σ_base = 0.08, m_emb = 10.

Through a one-time search on a small model, the team obtained hyperparameters that apply to large models. This result greatly simplifies the large model training pipeline and reduces cost and complexity.

### 9.6.2 MiniCPM

MiniCPM is a series of LLMs launched by ModelBest, a startup spun out of Tsinghua's NLP lab. ModelBest is one of the earliest teams in China to develop LLMs, with strong capabilities and a unique technical approach. Notably, in June 2025, a Stanford student AI team's open-source multimodal model was rumored to have "wrapped" ModelBest's MiniCPM-Llama3-V2.5. This Tsinghua-affiliated LLM startup then received public attention again. Their current development path focuses more on on-device models, which carves out a distinctive path.

When they launched the MiniCPM model in 2024, it ranked among the top tier of open-source models. It beat many 7B-scale models with a smaller 2B model.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-38-minicpmsota-ca0b2d.webp" width="500" alt="MiniCPM performance comparison with other SOTA models" />
    <p>Figure 9.38 MiniCPM performance comparison with other SOTA models</p>
</div>

#### MiniCPM Also Uses muP for Stable Scaling

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-39-mup-a92790.png" width="500" alt="Stable scaling with muP" />
    <p>Figure 9.39 Stable scaling with muP</p>
</div>

- MiniCPM results: Scale_emb = 12, scale_depth = 1.4, init_std = 0.1, lr = 0.01
- CerebrasGPT results: Scale_emb = 10, lr = 6e-3, init_base = 0.08

We find that MiniCPM and CerebrasGPT obtained the same type of scaled embeddings and similar learning rates (roughly 2× difference). Overall, they achieved similar results in hyperparameters.

#### MiniCPM Model Scaling Strategy

The MiniCPM project's model scaling strategy during "Model Wind Tunnel Experiments" has three points:

- Use μP to initialize model parameters. This step ensures that internal structure and hyperparameters (especially learning rate) remain stable, regardless of model size changes. It enables fair comparison of different-scale model performance.
- Fix the aspect ratio. "Aspect ratio" here means the ratio of model architecture "depth" to "width." Specifically, keep the relative proportion roughly constant. The proportion is between d_m (model hidden dimension) and L (number of layers). This step isolates variables. It ensures that model scale (parameter count) changes cause performance differences, not fundamental architectural shape changes.
- Scale up overall model size. Gradually build models from 9M to 500M parameters by increasing N(B) (non-embedding parameters), d_m, L, etc.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-40-4bb4da.png" width="500" alt="Model and training configurations in scaling curves" />
    <p>Figure 9.40 Model and training configurations in scaling curves</p>
</div>

The largest model in this table has 0.5B (500M) parameters. But the released MiniCPM main models (like 1.2B and 2.4B) are much larger, roughly 5× this maximum experimental model. This result shows that the authors first ran exhaustive "wind tunnel experiments" with a series of small models (9M-500M). They found the optimal hyperparameters and scaling rules (like μP). Then they applied this successful experience directly to the larger 1.2B and 2.4B models. This approach avoids expensive and time-consuming blind hyperparameter tuning for large models.

They did not run separate grid searches for each large model. Instead, they analyzed training data from these small models (9M-500M). They fitted optimal batch sizes, learning rates, and data-to-model-size ratios (token-to-size ratios). Then they applied these empirically derived formulas from "scaling analysis" directly to the 1.2B and 2.4B large models.

#### Optimal Batch Size

The figure shows training loss for three different-scale models (9M, 30M, 170M params). The models run under different data volumes and batch size combinations.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-41-b20e75.webp" width="500" alt="Training loss curves for three different-scale models using different batch sizes" />
    <p>Figure 9.41 Training loss curves for three different-scale models using different batch sizes</p>
</div>

X-axis (Batch Size). Y-axis (total processed tokens, representing training progress or compute). Each vertically arranged column of points represents a fixed batch size's loss curve as training progresses (Y-axis increases). The red curve connects the batch size that achieves the lowest loss at each specific data volume (Y-axis value). This red curve is the "optimal batch size" trajectory.

From the three sub-figures, a clear red curve exists regardless of model size (9M, 30M, 170M). This result indicates the following. For any given training data volume, an optimal batch size exists. This size enables the model to achieve optimal performance at that data volume. This optimal batch size increases as training data volume increases.

Then, connecting these three lines, we find they connect well in log space as a linear relationship. This gives the following relationship between batch size bs and C4 loss L:

$$ bs = \frac{1.21 \times 10^9}{L^{6.24}} $$

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-42-932a03.png" width="500" alt="Connecting optimal batch sizes" />
    <p>Figure 9.42 Connecting optimal batch sizes</p>
</div>

Larger batch sizes are needed to achieve lower loss (better performance).

#### Optimal Learning Rate

According to muP theory, the optimal learning rate must remain stable when model scale expands. Does this theory hold in practice?

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-43-minicpmmp-73179e.png" width="500" alt="MiniCPM maintains learning rate stability using muP" />
    <p>Figure 9.43 MiniCPM maintains learning rate stability using muP</p>
</div>

From 0.04B to 2.1B (50× growth), the "lowest point" (optimal learning rate) for all different-scale models clusters around 0.01. This result perfectly validates muP's learning rate stability.

#### How to Efficiently Study the Scaling Relationship Between Model Size and Data Volume?

To fit a scaling law precisely, you must train each model size and data volume combination from scratch once. With m model sizes and n data volumes, this requires O(mn) complete training experiments. This cost is prohibitively expensive in resources, and nearly infeasible for large model training. So how do we avoid this?

To solve the early-stopping problem in Chinchilla analysis, the team introduced WSD (Warmup-Stable-Decay) learning rate scheduling.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-44-24a223.png" width="500" alt="Learning rate strategy comparison" />
    <p>Figure 9.44 Learning rate strategy comparison</p>
</div>

WSD has three phases: Warmup, Stable, and Decay. The two WSD curves in the figure (WSD(40N,4N) and WSD(80N,8N)) share the same stable training phase. This result means you can start from any intermediate checkpoint after a long stable phase of training. For example, start at 40N steps from an 80N-step run. Then you perform only a short decay (for example, 4N steps) to obtain an excellently performing model. This method allows you to approximate training results under different data volumes. You use a single complete training run and perform decay at different points in the stable phase. It greatly reduces the computational cost of Chinchilla-style analysis.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-45-wsd-eea615.png" width="500" alt="Model training loss suddenly drops during WSD's decay phase" />
    <p>Figure 9.45 Model training loss suddenly drops during WSD's decay phase</p>
</div>

The figure shows the actual behavior of model loss (Loss). The x-axis is the processed token count during WSD training. Loss declines slowly during the stable phase. But during the decay phase, model loss drops sharply. It reaches or even exceeds traditional Cosine's final loss level in a very short time. The decay phase typically needs only ~10% of total training steps to achieve a performance leap. For example, in WSD(80N,8N), 8N is 10% of 80N.

They combined WSD and multi-scale training. Then they used Chinchilla Method 1 (lower envelope) and Method 3 (joint fitting) to determine the optimal data-model ratio. They arrived at an extremely high ratio (~192 tokens/param). This result suggests that we can greatly exceed the early Chinchilla baseline (20 tokens/param) through fine-tuning.

#### Other Methods for Estimating Chinchilla Curves

Gadre et al., in [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540), proposed a fitting-curve-based method. The method estimates Chinchilla curves.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-46-2ba04d.png" width="500" alt="Validation loss vs. compute relationship" />
    <p>Figure 9.46 Validation loss vs. compute relationship</p>
</div>

Core idea: "the 'penalty' from over-training is stable." This result means the following. A model trained to optimal loss under a given compute budget has a performance bottleneck. That bottleneck comes mainly from model size and data volume, not from insufficient training.

The classic formula for fitting scaling laws is given below:

$$ L(N, D) = E + AN^{-\alpha} + BD^{-\beta} $$

This is the general form. It describes the relationship between model loss L, model parameter count N, and training data volume D.

- E: A base constant term in the loss. It is the theoretical lower bound of model capability. It also represents the "irreducible loss," which you cannot eliminate by increasing parameters or data.
- $AN^{-\alpha}$: Represents loss due to insufficient model size. A is a fitting constant, and α is the model scale scaling exponent. As N increases, this term decreases, which indicates that larger models better capture patterns in data.
- $BD^{-\beta}$: Represents loss due to insufficient data volume. B is a fitting constant, and β is the data volume scaling exponent. As D increases, this term decreases, which indicates that more data enables the model to learn richer knowledge.

Hoffmann et al. (2022) fitted a large amount of experimental data and found that α and β values are very close (approximately 0.35). This result means that model parameters N and data volume D must grow at the same rate. They must grow together to achieve optimal performance.

The formula below is a mathematical transformation of the above. It re-expresses loss L as a function of total compute C and data-model ratio M. This form allows more intuitive analysis of resource allocation. It shows how to choose model size and data volume under a fixed compute budget to achieve optimal performance.

$$ L(C, M) = E + \left(aM^{\eta} + bM^{-\eta}\right) C^{-\eta} $$

- C: Total compute (FLOPs), approximated as C = 6ND.
- M: Data-model ratio (Token Multiplier), defined as M = D/N. A larger M means the model is relatively "smaller" compared to data, which makes overfitting easier.
- η: New scaling exponent, defined as η = α/2.
- a, b: New fitting constants, calculated from a = A(1/6)^{-η} and b = B(1/6)^{-η}.

#### Chinchilla-type Analysis

The authors adopted the scaling law formula from Hoffmann et al. (2022): L(N, D) = C_N * N^{-α} + C_D * D^{-β} + L_0. They used it to fit their experimental data. The goal is to find the optimal model size N_opt and optimal data volume D_opt. These values minimize loss under fixed total compute C = 6ND. Then they compute their ratio N_opt / D_opt.
The formula for computing the optimal ratio: N_opt / D_opt = K² * (C/6)^η. This formula shows that the optimal ratio depends on total compute C.

The MiniCPM team chose two methods for analysis: "lower envelope" and "joint fit."

"Lower envelope" means that for each fixed compute budget, you select the lowest loss achievable across all different-scale models. The curve connecting these lowest-loss points is the "lower envelope." The figure below shows three different tasks. The tasks are Code, English Wikihow, and Chinese Wikihow.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-47-wsd-aa70ee.png" width="500" alt="Results of scaling experiments using WSD on three tasks" />
    <p>Figure 9.47 Results of scaling experiments using WSD on three tasks</p>
</div>

Different colors represent different models. Their results indicate that the diminishing returns effect from data is relatively low. This result suggests that at current model scales, increasing data volume can still bring significant performance improvements.

"Joint fit" means treating model size N and data volume D as two independent variables. You perform a single global fit across all experimental data points. This single pass gives a unified scaling law formula.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-48-wsdfit-92e6a6.webp" width="500" alt="Fit results of scaling experiments using WSD on three tasks" />
    <p>Figure 9.48 Fit results of scaling experiments using WSD on three tasks</p>
</div>

The most important result, taking sub-figure 4 as an example: D_opt / N_opt | C=10²¹ = 95.60. This result means the following. Under a compute budget of 10²¹ FLOPs, the optimal data volume must be 95.6× the model size. This ratio (~100:1) is far higher than the 20:1 proposed in the Chinchilla study.

#### Small Models with Lots of Data

Under a given compute budget, models must be "fed" data at 192× their own parameter count to achieve optimal performance. This number (192) stands in sharp contrast to Hoffmann et al. (2022)'s "20:1" ratio proposed in the Chinchilla study. The authors emphasize one point. The trend is consistent, because the optimal data-model ratio changes as compute increases. But the absolute values differ enormously.

This finding came from efficient experiments using the WSD scheduler. The team trained through the stable phase. Then they used a small number of decay steps to evaluate performance under different data volumes. This method explores the data axis at linear cost, and it ultimately fits this high ratio. Newer models like LLaMA 3 also adopt higher data-model ratios. This trend indicates that the "20× rule" is merely a rule of thumb, and finer optimization can surpass it.

#### Scaling Curve Fits Well

The figure contains 12 sub-plots. They correspond to different model sizes (from 0.031B to 2.0B) and different downstream tasks (Code, English (Wikihow)).

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-49-wsd-6688ee.webp" width="500" alt="Scaling curves using WSD across different model scales and downstream tasks" />
    <p>Figure 9.49 Scaling curves using WSD across different model scales and downstream tasks</p>
</div>

This result proves the reliability of their method. Their efficient experiments with the WSD scheduler collect high-quality data.

### 9.6.3 DeepSeek

As DeepSeek's foundational model opening work, [DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/abs/2401.02954), officially open-sourced DeepSeek-V1. Although V1's performance wasn't as dazzling as V3, at the time it achieved parity with LLaMA 2 at equivalent scale.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-50-deepseeksota-a05a2e.webp" width="500" alt="DeepSeek performance comparison with other SOTA models" />
    <p>Figure 9.50 DeepSeek performance comparison with other SOTA models</p>
</div>

In scaling strategy, DeepSeek represents another pragmatic technical approach. They did not use muP, but chose to fit scaling laws directly to guide hyperparameter selection.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-51-5c73c3.webp" width="500" alt="Batch size and learning rate combinations under a given budget" />
    <p>Figure 9.51 Batch size and learning rate combinations under a given budget</p>
</div>

This figure aims to study one question empirically. Which batch size and learning rate combinations enable the model to achieve optimal performance? Which ones give near-optimal performance under a given compute budget? The region with the darkest color and lowest generalization error concentrates in the bottom-right. This result indicates that for this compute budget and model scale, larger batch sizes perform better. Relatively smaller learning rates perform better too.

This figure shows how two values change with different compute budgets (Non-Embedding Training FLOPs). The values are DeepSeek LLM's optimal batch size and optimal learning rate.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-52-70f592.png" width="500" alt="Trends of optimal batch size and optimal learning rate under different compute budgets" />
    <p>Figure 9.52 Trends of optimal batch size and optimal learning rate under different compute budgets</p>
</div>

(a) Batch size scaling curve (b) Learning rate scaling curve. The paper authors fitted a large amount of experimental data. This fit gave the power-law relationships between two key hyperparameters and the training compute budget. The two hyperparameters are batch size and learning rate.

We can see the batch size fitting curve shows a very good linear relationship. But the learning rate fitting curve does not appear perfectly linear, and data points cluster. The paper describes this as "near-optimal hyperparameters exist in a broad region." The author personally considers this "broad region" as an acknowledgment from ideal to reality. It is also a "concession" to reality, and it accepts real-world non-perfection.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-53-6ed077.webp" width="500" alt="Effect of different learning rate schedulers on training loss" />
    <p>Figure 9.53 Effect of different learning rate schedulers on training loss</p>
</div>

Figure (a): The two schedulers show slightly different loss decline trends during training. But ultimately, after processing 100B tokens, their training losses are very close. This result indicates that multi-step learning rate schedulers give almost the same final model performance as cosine schedulers. But an important reason for choosing multi-step schedulers is "continual training." This term means continuing training on an existing model. This approach reuses the first phase's training results. Meanwhile, they also showed (Figure b) that different phase ratio choices have limited impact on final performance in multi-step schedulers.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-54-scaling-law-ddd3d6.png" width="500" alt="Scaling law between compute budget, model scale, and data scale" />
    <p>Figure 9.54 Scaling law between compute budget, model scale, and data scale</p>
</div>

IsoFLOP analysis compares model performance across different (N,D) combinations under the same total compute (FLOPs).

This figure demonstrates the scaling law in LLM training. Specifically, it shows how compute budget (C), model scale (M), and data scale (D) interact. It also shows how to find the optimal model and data allocation strategy to minimize generalization loss. Figure (a): each dashed line represents a fixed total compute budget (C), from 1e17 FLOPs to 3e20 FLOPs. Each point represents the Bits-per-Byte performance corresponding to different model scales (M) under that compute budget. Each curve shows a roughly "U"-shaped trend. This trend indicates that under a fixed compute budget, an optimal model scale (M) exists that minimizes Bits-per-Byte (best performance). As compute budget (C) increases (from blue to gray curves), the lowest point of the curve shifts downward and rightward. This point is the optimal performance point. This pattern indicates:
- Under larger compute budgets, models can be larger (larger optimal M).
- Under larger compute budgets, models can achieve lower generalization loss (lower minimum Bits-per-Byte), which means better performance.

Figure (b) reveals the optimal growth path for model scale. The study found that optimal model scale $M_{opt}$ has a power-law relationship with compute budget C: $M_{opt} \propto C^a$. Here a is the model scaling exponent. This result means that models must become larger as compute resources increase.

Figure (c) reveals the optimal growth path for data scale. The study found that optimal data scale $D_{opt}$ also has a power-law relationship with compute budget C: $D_{opt} \propto C^b$. Here b is the data scaling exponent. This result means that the data volume needed for model training must also increase as compute resources increase.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-55-deepseek-275044.png" width="500" alt="DeepSeek's validation set performance under different training compute budgets" />
    <p>Figure 9.55 DeepSeek's validation set performance under different training compute budgets</p>
</div>

This figure shows DeepSeek LLM's validation set performance under different training compute budgets. This curve is called the "performance scaling curve." It validates the prediction power of the paper's proposed scaling law. The law predicts large-scale model performance accurately. The key point is DeepSeek LLM 7B and 67B, two large-scale models. Their actual performance (blue star points) is highly consistent with the scaling curve (dashed line) fitted from small-scale experimental data. This result demonstrates that scaling laws from small-scale experiments can accurately **predict** the performance of large-scale models. This holds when compute increases by hundreds or even thousands of times. Experiments at 10²⁰ scale can predict models at 10²³ or 10²⁴ scale. This result provides reliable performance expectations and resource allocation guidance for researchers and developers. They receive this guidance before they invest enormous compute resources in training large models.

### 9.6.4 Scaling Laws for Other Models

#### LLaMA 3 (2024) Scaling Laws

The chart below powerfully demonstrates the [Llama 3](https://arxiv.org/abs/2407.21783) team's success in applying scaling laws to model development.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-56-llama3isoflopsscaling-law-7bc980.png" width="500" alt="Llama 3's IsoFLOPs Scaling Law curves" />
    <p>Figure 9.56 Llama 3's IsoFLOPs Scaling Law curves</p>
</div>

This figure shows how the Llama 3 team used scaling laws ((39:1 ratio)) to guide pretraining. The method achieves optimal model performance under different compute budgets.

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-57-arc-challengescaling-law-b96b21.png" width="500" alt="Scaling law prediction for ARC-Challenge" />
    <p>Figure 9.57 Scaling law prediction for ARC-Challenge</p>
</div>

This figure shows how the Llama 3 team used scaling laws. The team predicted the performance of their model Llama 3 405B on a downstream task (the ARC Challenge benchmark). Left: compute (FLOPs) vs. normalized negative log-likelihood (NLL). Right: normalized NLL vs. Accuracy.

#### Hunyuan-1 (2024) Large Scaling Laws

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-58-hunyuanscaling-law-e7e011.png" width="500" alt="Hunyuan MoE model Scaling Law" />
    <p>Figure 9.58 Hunyuan MoE model Scaling Law</p>
</div>

This figure shows important findings about **Mixture of Experts (MoE)** model scaling laws during Hunyuan-Large model pretraining. Left: training loss vs. activated parameters under different compute budgets. Right: relationship between activated parameters and minimum compute budget. Additionally, the study states one finding. In large language model (especially MoE) pretraining, the ideal configuration is approximately 96 training tokens per activated parameter. This configuration gives optimal compute efficiency.

#### MiniMax-01 (2025)

<div align="center">
    <img src="/images/chapter9/chapter9-9-9-59-minmax-scaling-laws.webp" width="500" alt="MiniMax Scaling Laws" />
    <p>Figure 9.59 MiniMax Scaling Laws</p>
</div>

This figure shows how three different attention mechanisms scale with model performance (Loss). It also shows model scale (Number of parameters) and training data volume (Tokens). The mechanisms are Softmax Attention, Lightning Attention, and Hybrid-lightning. Each runs under different compute budgets (in PFLOP/s-days).

MiniMax-01 used their own developed **architecture scaling laws** for different attention mechanisms. To determine model scale and training data volume that maximize computational efficiency and performance, they borrowed a methodology. The methodology is the **compute-optimality scaling** proposed in the Chinchilla paper. This approach enabled them to balance enormous parameter scale and long-context capability while optimizing the training process. It ultimately built the MiniMax-01 series models.

### 9.6.5 Summary

#### CerebrasGPT
- Uses muP to keep hyperparameters invariant across model scale changes
- Directly uses Chinchilla scaling formula

#### DeepSeek
- Assumes most Transformer hyperparameters remain invariant across model scale changes
- Performs scaling analysis on batch size / learning rate to find optimal scaling ratios
- Conducts IsoFLOP analysis to determine model size
    - Uses piecewise linear scheduler to reduce Chinchilla-style scaling cost

#### MiniCPM
- Uses muP to keep Transformer architecture and learning rate invariant across model scale changes
- Uses piecewise linear scheduler (WSD, Warmup-Stable-Decay) to obtain samples for Chinchilla Method 3 (curve fitting)

#### LLaMA 3 / Hunyuan
- Only follows IsoFLOP principle, no other detailed scaling specifics

#### MiniMax
- Architecture selection/decision scaling

## References

- [Cortes, Jackel, Solla, Vapnik, Denker (1993)](https://papers.nips.cc/paper_files/nips/1993) — Earliest data scaling law
- [Banko & Brill (2001)](https://aclanthology.org/P01-1005/) — NLP data scaling
- [Kolachina et al. (2012)](https://aclanthology.org/C12-1080/) — Power law in machine translation
- [Hestness et al. (2017)](https://arxiv.org/abs/1712.00409) — Pioneer of neural network scaling
- [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361) — OpenAI Neural Scaling Laws
- [Rosenfeld et al. (2020)](https://arxiv.org/abs/1910.02292) — Joint data-model scaling law
- [Hoffmann et al. (2022) — Chinchilla](https://arxiv.org/abs/2203.15556) — Training-optimal data-model tradeoff
- [Besiroglu et al. (2024)](https://arxiv.org/abs/2405.14876) — Chinchilla Method 3 correction
- [McCandlish et al. (2018)](https://arxiv.org/abs/1812.06162) — Critical Batch Size
- [Bahri et al. (2021)](https://arxiv.org/abs/2102.06701) — Intrinsic dimension and scaling law
- [Hashimoto (2021)](https://arxiv.org/abs/2110.05893) — Distribution shift scaling laws
- [Tay et al. (2022)](https://arxiv.org/abs/2203.00559) — Cross-architecture scaling
- [Yang et al. (2022) — muP](https://arxiv.org/abs/2203.03466) — Maximal Update Parametrization
- [Muennighoff et al. (2023) — Data-Constrained LMs](https://arxiv.org/abs/2305.16264) — Data repetition
- [Gulrajani et al. (2023)](https://arxiv.org/abs/2305.13048) — Diffusion IsoFLOP
- [Abnar et al. (2025)](https://arxiv.org/abs/2503.00000) — MoE scaling laws (Apple)
- [CS336 Course Website](https://cs336.stanford.edu/)

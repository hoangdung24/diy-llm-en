---
title: "Chapter 11: Data Engineering"
description: "Quality filters, MinHash deduplication, PII removal, data mixing, and curriculum."
---

<div align="center">
<img width="980" height="470" alt="Data Engineering and LLM Training" src="/images/chapter11/chapter11-att-b1a0f623-9aad-497d-a804-d1b5212fa5c6.png" />
   <p>Figure 11.1 Data Engineering and LLM Training</p>
</div>

In previous chapters, we discussed how to train stronger models through architecture design, optimization methods, tokenization, and scaling. We assumed that the training data was already given. From this chapter onward, we turn to a more fundamental question: what data must language models be trained on? Real-world LLM development shows that data is often more critical than the model structure itself. Mainstream foundation models almost always publish their complete architecture and training processes. Yet they stay highly vague about the specific composition of training data. This shows that data is the hardest part to replicate and the most competitively valuable part. Even after self-supervised learning became mainstream, data engineering runs through the entire training process. How data is collected, cleaned, filtered, and combined directly determines what the model can and cannot learn. Data has a clear long-tail shape. The model's capability boundaries in the real world are ultimately defined by the coverage scope of the training data.

> The long-tail nature of data means common samples appear very often in training data. Specialized domain data or rare scenario data appears only a few times per category. However, the number of such rare sample types is extremely large. Together they define the coverage scope and generalization boundaries of LLM capabilities.

## 11.1 Data Acquisition

**Llama 3** and **DeepSeek** open-source their weights and share architectural details. Yet they stay silent on data. Beyond trade secrets and legal risks, another reason applies. Data cleaning and data formulation are the core of modern LLMs.

To understand the role of data in LLMs, we need to grasp the overall lifecycle of large model training. The early paradigm used end-to-end one-shot training. Modern LLM construction shows a clearly phased character. In general, the training pipeline divides into three connected stages with distinct goals: `Pre-training`, `Mid-training`, and `Post-training`. Different stages have very different requirements for data type, scale, and quality. Together they define the model's general capability, domain adaptability, and final usability.

- **Pre-training**: Data comes mainly from large-scale raw corpora. Examples are web crawl data (Common Crawl), books, and Wikipedia. The scale is typically the **trillion-token scale (~3T–15T)**. The core goal of this stage is for the model to learn natural language patterns, grammar, and broad world knowledge. This builds the foundational general language modeling capability. This tutorial focuses primarily on this stage.

- **Mid-training**: Data comes from rigorously filtered high-quality text. It especially emphasizes **STEM data** (math, code) and **long-context documents**. The scale is typically the **10B–100B token scale**. This stage mainly strengthens the model's capabilities in reasoning, math, code generation, and long-text understanding, while keeping general ability. It acts as a bridge that connects pre-training and later alignment training.

- **Post-training**: Data is primarily **human-constructed or human-annotated**. It includes instruction data (SFT), multi-turn dialogue data, and human preference feedback data (RLHF). The goal of this stage is not to expand the knowledge scale. It guides the model to follow instructions. It also teaches safe and helpful interactions and behavior that matches human values and usage expectations.

### 11.1.1 Training Data

Today's widely adopted data and training standards did not emerge from thin air. They evolved gradually through long-term practice and continuous trial and error.

**1. BERT**

BERT's pre-training was not only about piling up data volume. It had clear data structure assumptions. Its training corpus came from BooksCorpus (~800M words) and English Wikipedia (~2.5B words). Both share the trait of **containing many long, continuous, naturally-formed document-level passages of text**. In Wikipedia, the authors used only body paragraphs. They deliberately excluded structured content like lists, tables, and headers. This avoids interfering with the natural contextual flow of language. This choice directly served BERT's core objective: learning cross-sentence and even cross-paragraph semantic dependency relationships.

>Why did BERT's pre-training emphasize document-level corpora rather than corpora made of randomly shuffled sentence-level independent samples?
>
>Corpora like the Billion Word Benchmark shuffle sentence-level independent samples at random. They are massive in scale, but they cannot meet BERT's bidirectional Transformer needs. Document-level text is needed to use contextual information fully. Short sentences or shuffled sentences weaken the model's ability to learn cross-sentence dependencies and semantic representations.

**2. GPT-2: "Mining Gold" from Web Pages**

Early language model training mostly relied on **single, high-quality but limited-scale corpora**, such as books and Wikipedia. Web data has broad coverage, but severe noise makes direct use harmful to model performance. To address this, OpenAI proposed a clever **heuristic data filtering method**:

- WebText dataset construction: The team did not crawl the entire web directly. They curated external links from the **Reddit** community.
- Filtering criterion: They included only pages from links that appear in posts with at least **3 upvotes**.
- Design logic: If at least 3 users found the link valuable, the webpage had a certain level of credibility. This effectively removed a large amount of junk ads and low-quality content.

>This strategy improved data quality while keeping web data scale. It laid early empirical foundations for large-scale language model training.

**3. GPT-3: Scale and Diversity**

As model scale kept expanding, single data sources no longer met training demands. GPT-3 introduced **larger-scale, more complex data strategies**:

- **Introduction of Common Crawl**: Common Crawl crawls web pages across the entire internet. It provides massive raw text for language models. The coverage is broad, but it contains a large amount of noise.

- **GPT-3's Quality Control Strategy**: To extract high-value corpora from vast web crawl data, OpenAI performed systematic **data cleaning and preprocessing**:
  - **Deduplication**: Remove duplicate content to prevent the model from over-memorizing single texts.
  - **HTML tag removal**: Strip web markup, ad scripts, and other non-text information.
  - **Non-text content cleaning**: Remove garbled text, low-quality text, or non-natural-language data.

>This processing strategy improved corpus quality while **keeping massive data scale**. It reduced noise interference with model training, and it laid the foundation for GPT-3's high performance and strong generalization capability.

- **The Pile Open-Source Diverse Corpus**: The EleutherAI community proposed The Pile. It further enhances training data diversity:
  - Data covers 22 high-quality domains, including ArXiv research papers, GitHub code, StackExchange Q&A, and technical mailing list data.
  - This approach kept the scale advantage of web text. It also added academic, professional, and conversational text. This improves the model's adaptability to different tasks and domains.

>GPT-3's experience shows that data scale alone is not sufficient for training high-performance models. **Quality control and diversity coverage** are equally critical. This is an important lesson for modern LLM data strategy design.

**4. Recent LLM Training Data Sources**

- **OLMo 2 Training Data**

<div align="center">
<img width="800" height="390" alt="Pre-training data sources" src="/images/chapter11/chapter11-att-26b31982-662a-4806-9287-f50afa600f1d.png" />
   <p>Figure 11.2 Pre-training Data Sources</p>
</div>

**1) Pre-training Stage**: Contains a large amount of general text. The purpose of this stage is to build the model's general language understanding and foundational knowledge capabilities.
  - **Data proportion**: Accounts for **90%–95%** of total training compute.
  - **Data composition**: Approximately **3.9 trillion tokens**, with over 95% from web text.
    - **DCLM-Baseline**: Provides foundational web text, and accounts for the majority.
    - **StarCoder**: Provides high-quality code data, and excludes low-star projects and non-text files.
    - **Other sources**: Including academic papers, arXiv (STEM papers), OpenWebMath and Algebraic Stack (math and proofs), and Wikipedia (encyclopedic knowledge).

**2) Mid-training Stage**: Data proportion is **5%–10%** of total training compute. **Data composition**: injects specific domain knowledge and reinforces math capability. The purpose is to improve the model's reasoning, math, and professional capabilities in specific domains.

<div align="center">
<img width="730" height="720" alt="Mid-training data sources" src="/images/chapter11/chapter11-att-87e2d131-71b1-4512-8159-e34ca5e2d401.png" />
   <p>Figure 11.3 Mid-training Data Sources</p>
</div>

  - **High-quality web**: Top 7% scoring data filtered from DCLM, plus content with high FineWeb metrics.
  - **Curriculum data**: Including FLAN instruction data, Stack Exchange Q&A data, academic papers, and Wikipedia.
  - **Math enhancement**: Approximately 10.7B tokens, including TuluMath (synthetic math problems), TinyGSM-MIND (synthetic math dialogues), and MathCoder2 (synthetic books).

**3) Post-training Stage**

<div align="center">
  <img width="970" height="800" alt="Post-training data sources" src="/images/chapter11/chapter11-att-6721e7d6-4b2e-4b85-bca4-181603df027e.webp" />
   <p>Figure 11.4 Post-training Data Sources</p>
</div>

The goal of this stage is to improve OLMo 2's performance in real interaction scenarios. It focuses on instruction-following capability, human preference alignment capability, and stability and correctness on high-reliability tasks like mathematical reasoning. The team adopted a multi-strategy alignment training pipeline under the **Tülu 3 framework**. First, through SFT (Supervised Fine-Tuning), the team used large-scale synthetic instruction data (~866K entries) generated via the PersonaHub method. They mixed it with real conversation data like WildChat. This lets the model learn to respond to various instructions in a standard way. Next, through DPO (Direct Preference Optimization), the team sampled candidate responses from 20 different model families. GPT-4o performed preference evaluation to build the UltraFeedback preference dataset. This aligns model outputs with human preferences. Finally, through RLVR (Reinforcement Learning with Verifiable Rewards), the team performed reinforcement training on math tasks with objectively correct answers. They used datasets such as GSM8K and MATH. This significantly improves the reliability of model reasoning results.

- **Qwen-3 Training Dataset**

**1) Pre-training Stage**: In this stage, the Qwen-3 large-scale pre-training corpus mainly consists of general web text and multilingual content. It reaches approximately **36 trillion tokens**, almost double Qwen2.5, and covers **119 languages and dialects**. To build a high-quality and diverse foundational corpus, the team collected internet text. They also extracted structured text from many PDF documents. The extraction process used fine-tuned **Qwen2.5-VL**, a vision-language model, to recognize embedded text in PDFs. The team then cleaned the text and improved its quality with the Qwen2.5 base model to obtain high-quality training `tokens`. The core goal of this stage is for the model to build **solid general language capability and world knowledge foundations**.

**2) Mid-training Stage**: The focus of the second stage shifts to **high-quality knowledge-intensive content**. It significantly increases the proportion of STEM, logical reasoning, and programming data. In this stage, beyond introducing curated real corpora, **domain-specific expert models** synthesize training data:
  - Using `Qwen2.5-Math` to generate math problems and analysis corpora.
  - Using `Qwen2.5-Coder` to generate code examples and program corpora.
  - Also potentially generating rich content like textbook-style text and Q&A pairs.
  The second stage additionally adds approximately 5 trillion high-quality tokens. This enhances the model's professional reasoning and problem-solving capabilities.

**3) Post-training Stage**: In the Qwen-3 final training stage, the model's focus is on **handling long-text capability**. Training used a large amount of **long-context corpora**. The team extended the model's maximum context length from 4,096 tokens to 32,768 tokens. This enables the model to understand longer documents, conversations, or complex content. To obtain enough training samples, some text was `synthetic data` generated by large models. Qwen-3 also performed **instruction fine-tuning and alignment operations** in this stage:
  - Using synthetic data to train the model how to understand and execute instructions.
  - Teaching the model multi-step reasoning and aligning with human preferences.

**Summary**: The Qwen-3 post-training combines real and synthetic data. Real data lays the foundation. Synthetic data efficiently enhances the model's capability in long-text understanding and instruction execution. This makes the model more stable and intelligent when handling ultra-long content.

**Synthetic data is now an important means of accelerating model training and enhancing generalization to scarce and long-tail scenarios**. Its role is close to students' practice problems. Teachers or expert systems design the questions with care. The questions are not completely equal to real exam situations. Yet they systematically train logical reasoning ability and problem-solving skills in a controlled, safe environment. In recent years, LLM training paradigms show a clear division of data functions:

- The **Basic pre-training stage** mainly relies on large-scale real-world text to learn language structure, world knowledge, and statistical co-occurrence patterns.
- The **Instruction alignment and post-training stage** highly depends on synthetic data. It generates high-quality instruction-response samples through expert models or rule systems. This systematically teaches the model how to follow instructions, perform multi-step reasoning, and align with human preferences and value constraints.

**This "real data lays the foundation, synthetic data refines" paradigm has become a key part of current LLM training workflows.**

>**Why is it popular to use one large model's generated data to train another model?**
>
>Different LLMs show similar patterns or "ways of thinking" when they process language and reasoning tasks. This does not mean models think. They learn `language patterns` and `logical relationships` in very similar ways. Using an already well-trained LLM to generate training data is like giving a new model a set of demonstration answers. It shows the new model "how it must be done." This approach has two clear benefits:
>
>1. **Provides high-quality examples**: Data generated by large models is typically logically clear and linguistically natural. It is more suitable than randomly crawled or manually assembled data for training models in reasoning and question-answering capabilities.
>2. **Saves human annotation costs**: Teams obtain rich and diverse training samples without much human labor.
>
>In other words, this uses an "experienced teacher" (large model) to guide a "new student" (new model) in learning. This lets the new model master complex tasks faster and more stably, while reducing cost and time consumption.

### 11.1.2 Specialized Domain Data

General web text includes Wikipedia, news, and social platform exchanges. It can only enable models to grasp basic common sense and everyday language patterns. To make models truly "intelligent," capable of solving complex problems or mastering professional knowledge, we need high-quality specialized data sources. These sources cover domains like logical reasoning, science, programming, and math.

**1. Code**

**Sources and Characteristics**: GitHub is currently the largest open-source code platform. It contains various programming languages, project types, and application scenarios. However, directly cloning entire repositories is the wrong method. A large amount of non-code files (documentation, images) add noise. Duplicate content or template code can affect model diversity learning. Auto-generated code and low-quality repositories can introduce erroneous patterns.

**Processing Methods**:
- **Deduplication**: Remove duplicate code snippets or similar repositories to make sure that the data stays diverse.
- **License filtering**: Parse each repository's License to avoid training on unauthorized code.
- **Quality filtering**: Exclude auto-generated code, empty repositories, or low-quality projects without READMEs.

**Role and Significance**:
- **Code writing capability**: Models can generate, complete, debug, and optimize code.
- **Logical reasoning capability**: Research shows that models trained on code show enhanced multi-step reasoning, problem decomposition, and abstract thinking abilities.
- **Examples**: Python algorithm implementation, SQL query optimization, and mathematical formula computation can all learn patterns and structures from code data.

**2. Books**

**Significance**:
- Books typically provide longer context than web pages, with coherent narrative and complete structure.
- Helps models learn:
  - **Long-text understanding**: Tracking plot, reasoning about character motivations or logical relationships.
  - **Story logic**: Understanding event sequence, causal relationships, and argument chains.

**Copyright**:
- Public domain books: Classic books provided by Project Gutenberg, with clear copyright and safe usability.
- Non-public-domain books: Datasets like Books3, potentially sourced from shadow libraries, carry copyright risks.

**Usage Tips**:
- **Prioritize public domain or authorized books** to make sure of legal compliance and high-quality text.
- Books can be **chapter-split and paragraph-annotated** to help the model learn contextual relationships.
- Examples: Novels, popular science books, and professional textbooks are especially suitable for training long-context understanding and narrative generation capabilities.

**3. Math and Science**

**ArXiv Papers**: Provide high-density scientific text after LaTeX conversion. This includes formulas, charts, and structured reasoning content, suitable for training model:
  - **Scientific understanding capability**: Learning terminology, concepts, and reasoning methods.
  - **Professional Q&A capability**: Solving STEM problems.

**StackExchange Q&A**:
- Q&A format is naturally suitable for **instruction-following training**.
- Each question typically comes with best answers, comments, and multi-step reasoning processes. This helps models:
  - Learn problem decomposition and reasoning workflows.
  - Improve the ability to generate accurate, clear answers.

**Usage Notes**: For scientific data, perform **formula parsing, text cleaning, and question-answer alignment** to improve training effectiveness. You can combine ArXiv with StackExchange to enable models to grasp both **theoretical knowledge** and **practical problem-solving capability**.

**Summary**:

| Data Type | Source | Core Value | Notes |
| ----- | ------------------- | --------------------- | --------------------- |
| Code | GitHub | Logical reasoning, multi-step handling, code generation | Deduplication, license parsing, low-quality repo removal |
| Books | Gutenberg, public domain | Long-text understanding, story logic, narrative | Avoid copyright risk, prefer authorized works |
| Math & Science | ArXiv, StackExchange | Domain knowledge, reasoning, instructions | Parse formulas, clean text, align Q&A |

> One-sentence summary: An LLM initially knows nothing, like a child who does not understand the world very well. General text teaches it how to "see the world," that is, to recognize various things and everyday common sense. Specialized domain data teaches it how to "understand the world," that is, to analyze problems and to reason. The combination of both gradually enables the model to think independently and to make smarter decisions on complex tasks.

### 11.1.3 Data Security Issues

In LLM data engineering, **security issues are unavoidable minefields**. Not handling these properly can lead to legal risks, model bias, and even exploitation by attackers.

**1. Copyright Predicament**

**Current situation**: Almost all internet content is protected by default, even without an explicit copyright declaration. This includes blogs, news, books, and code. Using such content for training large models can involve copyright issues.

**Fair use**: AI companies typically offer some reasonable explanations. Models do not only copy content. They learn **statistical patterns and language patterns** from a large amount of text. The output is generated text, not a direct reproduction of the training data original. For example, OpenAI and other large model companies argue in court that training is part of fair use.

**Risks**:
- Major news organizations like the New York Times are filing copyright lawsuits against OpenAI. If they lose, AI training can require the purchase of a large number of copyright licenses, which significantly increases costs.
- Lesson for developers: When you use copyrighted data for training or fine-tuning, pay special attention to authorization. Prioritize public domain, open-source, or proprietary data.

**2. Data Poisoning**

**Concept**: Data poisoning means attackers inject specific "malicious trigger patterns" or false information into public data sources. When such data is crawled and used for training, models can learn incorrect behaviors or generate unsafe outputs.

**Examples**:
- On Wikipedia or forum posts, attackers can insert malicious text or false information.
- Even with data rollback mechanisms, crawlers like CommonCrawl already captured some malicious content, and it entered training sets.

**Impact**: Models can generate biased or erroneous responses. This can lead to severe consequences in high-risk domains (for example, healthcare, finance, and law).

**Mitigation strategies**:
- Data cleaning and filtering: Remove clearly abnormal or malicious content.
- Data validation: Conduct manual or semi-automated review of critical domain data.
- Continuous monitoring: Perform safety evaluation of model outputs after training.

>In summary, security issues in LLM training mainly include **copyright risks, data poisoning, and crawler protocol compliance**.

### 11.1.4 Internet Data Cleaning

Common data cleaning methods for internet data include:

- **Heuristic (Rule-based)**: Filter web text through manually designed simple rules (for example, the C4 dataset cleaning strategy). The method is primarily based on text surface features. This method is simple to implement and computationally efficient. It can rapidly remove clear noise in large-scale data processing. It is suitable for early preprocessing stages of data cleaning. However, rule coverage is limited. Heuristic methods easily remove code, poetry, and other atypical text by mistake. This limits their effectiveness in high-quality corpus filtering.

**Heuristic Cleaning Implementation Based on Code**

- **Synthetic data complements real data**: Using expert models to generate training data is now standard practice

```python
import re
from bs4 import BeautifulSoup

def clean_web_text_strict(html_text):
    """
    Heuristic web text cleaning (referencing partial C4 principles):
    """
    # Parse HTML content using BeautifulSoup
    soup = BeautifulSoup(html_text, 'html.parser')

    # Remove non-body HTML tags
    # table: tables, pre/code: code blocks, ul/ol/li: lists
    # blockquote: quoted footnotes or superscripts/subscripts
    for tag in ['table', 'pre', 'code', 'ul', 'ol', 'li', 'blockquote', 'sup', 'sub']:
        for element in soup.find_all(tag):
            element.decompose()  # Completely delete this element and its children

    # Get plain text, separator='\n' ensures line breaks between block elements to avoid text sticking together
    text = soup.get_text(separator='\n')

    # Split by line, strip whitespace from each line, filter out empty lines
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

    filtered_paragraphs = []
    for para in paragraphs:
        # Filter Rule A: Delete paragraphs not ending with punctuation
        # This regex matches Chinese 。！？ and English .!?
        # If the paragraph doesn't end with these symbols, it's typically considered incomplete sentence or navigation/title
        if not re.search(r'[。！？\.!?]$', para):
            continue

        # Filter Rule B: Delete paragraphs with fewer than 3 sentences
        # Estimate sentence count by counting terminating punctuation occurrences in the paragraph
        sentence_count = len(re.findall(r'[。！？\.!?]', para))
        if sentence_count < 3:
            continue

        # After layered filtering, retain high-quality paragraphs (satisfying both A and B rules)
        filtered_paragraphs.append(para)

    # Post-processing: merge paragraphs, join all retained paragraphs with single newline
    cleaned_text = '\n'.join(filtered_paragraphs)

    # Regex replacement: replace 2+ consecutive newlines with single newline for clean output format
    cleaned_text = re.sub(r'\n{2,}', '\n', cleaned_text)

    return cleaned_text


# --- Test Area ---
html_example = """
<html>
<body>
    <h1>Webpage Title</h1> 
    <p>This is the first paragraph, content complete. Second sentence. Third sentence.</p> 
    <p>Short paragraph. Only two sentences, not retained.</p> 
    <pre>Code block content, not retained</pre> 
    <table><tr><td>Table content</td></tr></table>
    <ul><li>List content, not retained</li></ul>
    <blockquote>Quoted content, not retained</blockquote> 
    <p>Another natural language paragraph. Second sentence. Third sentence.</p> 
    <p>Third paragraph, retained. Second sentence. Third sentence.</p>
</body>
</html>
"""

# Execute cleaning and print results
cleaned_text = clean_web_text_strict(html_example)
print("--- Cleaned Text ---")
print(cleaned_text)
```

- **Model Perplexity-Based Text Quality Cleaning**

A commonly used text quality filtering method uses **n-gram models or pretrained language models** to compute text **Perplexity (PPL)**. The core idea is:

- **Low-perplexity text** typically has correct grammar and reasonable semantics. Its quality is close to encyclopedia level, which helps reduce training noise.
- **High-perplexity text** can contain garbled text, grammatical errors, or incoherent content.

**Advantages**: Improves corpus quality and reduces noise in model training. It keeps standard written language, suitable for scenarios with high text quality requirements.

**Disadvantages**: Can lose long-tail, colloquial, or innovative expressions, and reduces data diversity.

**Practice**: CCNet uses language model perplexity for automatic text quality assessment. It uses the trait that low-perplexity text conforms better to natural language distribution. This achieves large-scale multilingual text cleaning without manual rules.
- [CCNet research](https://arxiv.org/pdf/1911.00359) found that perplexity distributions differ significantly across languages:
  - Some languages have very high perplexity distribution peaks, while others have dispersed distributions.
  - This difference is mainly related to the amount of Wikipedia corpus used when training the language model. It is not caused by insufficient high-quality content.

Therefore, for multilingual corpora, **different perplexity thresholds need to be set for each language**. Threshold selection can adopt a quantile strategy. One example divides the corpus into three equal parts by perplexity and keeps only the middle portion. This balances text quality and coverage.

<div align="center">
<img width="1100" height="500" alt="CCNet Working Principle" src="/images/chapter11/chapter11-att-06d39c85-2911-48a7-8107-9e07fcde5fc7.png" />
   <p>Figure 11.6 CCNet Working Principle</p>
</div>

**Simple CCNet Implementation**
```python
import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import List

class AutoPerplexityFilter:
    def __init__(self, model_name='distilgpt2'):
        """
        Initialization: distilgpt2 is a distilled version of GPT-2, smaller and faster.
        """
        print(f"Loading language model: {model_name}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        # Language model: computes text probability distribution
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        # Enable explicit Loss computation mode
        self.model.config.loss_type = "ForCausalLMLoss"
        # Set to evaluation mode
        self.model.eval()

        # For storing calibration thresholds for different languages (dictionary structure)
        self.thresholds = {}

    def calculate_score(self, text: str) -> float:
        """
        Core mathematical computation: automatically calculates Perplexity (PPL) for a text segment.
        Formula: PPL = exp(Cross-Entropy-Loss)
        """
        # Encode text and convert to PyTorch tensor
        inputs = self.tokenizer(text, return_tensors="pt")

        # If text is too short (token count ≤ 1), model cannot compute prediction probability, return max perplexity
        if inputs['input_ids'].size(1) <= 1:
            return 999.9

        # Disable gradient computation to save memory and speed up
        with torch.no_grad():
            # labels=inputs["input_ids"] tells the model to predict next word based on current word
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            # loss is cross-entropy loss
            loss = outputs.loss
            # Perplexity is the exponential form of Loss, reflecting the model's "degree of confusion" about this text
            ppl = torch.exp(loss).item()
        return ppl

    def calibrate(self, lang: str, sample_texts: List[str]):
        """
        CCNet core calibration: set dynamic thresholds for this language.
        Even if the model is naturally unfamiliar with a language (causing generally high PPL),
        through quantile methods, we can still pick out the "relatively better" parts in that language.
        """
        print(f"Calibrating for [{lang}] language...")
        # Compute PPL for each text in this language's sample set
        scores = [self.calculate_score(t) for t in sample_texts]

        # Sort samples by PPL ascending, extract values at 33% and 66% positions
        # t1 (33.33%): quality boundary, values below this are the most natural-language-like parts in this language
        t1 = np.percentile(scores, 33.33)
        # t2 (66.66%): noise boundary, values above this are typically considered format confusion or garbled
        t2 = np.percentile(scores, 66.66)

        self.thresholds[lang] = (t1, t2)
        print(f"[{lang}] Calibration complete -> Quality boundary: {t1:.2f}, Noise boundary: {t2:.2f}")

    def filter_text(self, lang: str, text: str) -> str:
        """
        Execute classification: compare computed PPL against calibration thresholds.
        """
        score = self.calculate_score(text)

        # Fault tolerance: if this language hasn't been calibrated, cannot classify
        if lang not in self.thresholds:
            return f"PPL={score:.1f} (Threshold standard not yet built for this language)"

        t1, t2 = self.thresholds[lang]

        # Classification logic
        if score <= t1:
            return f"PPL={score:.1f} -> [High Quality] (Premium corpus conforming to model distribution)"
        elif score <= t2:
            return f"PPL={score:.1f} -> [Medium] (Average natural language)"
        else:
            return f"PPL={score:.1f} -> [Noise] (Garbled text, ads, or atypical text)"


# Simulate CCNet execution pipeline
# Provide "golden reference data" (typically sampled from Wikipedia), used to tell the model: what kind of text is "normal" in this language.
zh_reference = [
    "人工智能是计算机科学的一个分支，旨在模拟人类智能。",
    "今天北京的天气非常晴朗，适合户外运动。",
    "深度学习模型需要大量的高质量标注数据进行训练。",
    "故宫是中国古代宫廷建筑的精华，每年吸引大量游客。",
    "Python 是一种广泛应用于数据分析和机器学习的编程语言。"
]

en_reference = [
    "Machine learning is the study of computer algorithms that improve automatically.",
    "The capital of France is Paris, known for its iconic Eiffel Tower.",
    "Quantum computing is a type of computation that harnesses collective properties.",
    "Healthy eating and regular exercise are key to a long life.",
    "Open-source software allows anyone to inspect, modify, and enhance the code."
]

# Initialize automatic filter (this will download/load the model, may take a few minutes depending on network)
cleaner = AutoPerplexityFilter()

# Calibrate thresholds — the essence of CCNet: "adapt to local conditions"
cleaner.calibrate("zh", zh_reference)
cleaner.calibrate("en", en_reference)

# Test actual crawled web data
print("\n" + "=" * 60)
print(f"{'Lang':<4} | {'Text Fragment':<25} | {'Detection Result'}")
print("-" * 60)

test_data = [
    ("zh", "机器学习是研究计算机如何模拟人类学习行为的科学。"),
    ("zh", "123 !! #￥%…… garbled test 456"),
    ("en", "Machine learning is the cornerstone of artificial intelligence."),
    ("en", "asdfghjkl qwert yuiop zxcvbnm"),
]

for lang, text in test_data:
    result = cleaner.filter_text(lang, text)
    # Truncate to first 20 characters for display
    short_text = text[:20] + "..." if len(text) > 20 else text
    print(f"{lang:<6} | {short_text:<28} | {result}")
```

The simple CCNet code above uses this principle. High-quality natural language text conforms to grammar and meaning patterns. Language model predictions become relatively easy, so perplexity is lower. Garbled text, ad text, or non-natural-language content often deviates from natural language distribution. Model prediction becomes more difficult, which corresponds to higher perplexity.

>The reason to select a lightweight GPT-2 model for language distribution computation: a lightweight GPT-2 model supports fast perplexity computation. Its principle is to measure corpus quality based on the language model's prediction difficulty for text sequences. GPT-2's absolute perplexity for Chinese is not fully precise. Yet within the simple CCNet intra-language calibration framework, perplexity can still distinguish natural language text from clear noise text. So this model can serve for method principle demonstration and concept validation.

## 11.2 Data Intelligent Filtering

This section studies various model-based data filtering algorithms. It intelligently filters data by training classifiers or other predictive models. It shows the broad application of these foundational methods across different filtering tasks and explores several efficient strategies.

<div align="center">
<img width="1010" height="540" alt="Raw vs Processed Data Relationship" src="/images/chapter11/chapter11-att-7659edb9-d93b-4162-863d-e0b5cfa86907.png" />
   <p>Figure 11.7 Relationship Between Raw Data and Processed Data</p>
</div>

Given certain target data $T$ and a large amount of raw data $R$, find a subset $T'$ of $R$. The subset must be similar to $T$.

### 11.2.1 Data Filtering

Raw data volume is large (for example, Common Crawl web data). We want both high-quality information and processing speed. Using large models directly is not cost-effective. Below we introduce 3 efficient data processing methods:

**1. KenLM**

Kneser-Ney smoothing is a commonly used `n-gram` smoothing method. It effectively improves language model probability estimation accuracy for low-frequency or unseen n-grams. Its core idea is to use low-order n-gram distribution information to adjust high-order n-grams through interpolation and probability redistribution. This mitigates the zero-probability problem and improves long-tail n-gram estimation.

In n-gram model training, the method typically uses maximum likelihood estimation first to count corpus data. It computes the occurrence frequency of each `token` in each n-gram. Then it estimates the conditional probability of the next token given context. From these conditional probabilities, the method can compute sentence perplexity. Lower perplexity indicates more reliable model predictions for that sentence. Therefore, during corpus cleaning or filtering, sentences with lower perplexity can be prioritized for retention. This improves overall training data quality. In terms of open-source tools, KenLM is a classic implementation for building and querying large-scale n-gram models. It supports efficient model training, querying, and perplexity computation. You can use it for corpus quality assessment and filtering.

>n-gram model's disadvantage: certain n-token combinations can appear very rarely or never in the corpus. This leads to unreliable probability estimates. Also, as n increases, the number of n-grams the model must store and compute grows exponentially. The model faces the curse of dimensionality.

**2. FastText**

FastText is a text linear classifier. It significantly reduces model parameters and accelerates computation through text embedding and dimensionality reduction. It enhances text representation via `n-gram bag-of-words`. To avoid storage and computation overhead from excessive n-gram counts, it uses `hash mapping` for efficient processing.

>FastText processing flow: text → n-gram → hash bucket (index mapped to embedding) → embedding → average → classification.

**n-gram Bag-of-Words and Hash Mapping Explanation**

**n-gram splits text into consecutive groups of n words.**

Example text: "I like AI"

- **1-gram**: ["I", "like", "AI"]
- **2-gram**: ["I like", "like AI"]
- **3-gram**: ["I like AI"]

**n-gram bag-of-words** treats these n-grams as feature vectors, counting their occurrence frequency in the text:

| n-gram    | Occurrence Count |
| --------- | ---- |
| "I"       | 1    |
| "like"    | 1    |
| "AI"      | 1    |
| "I like"  | 1    |
| "like AI" | 1    |
|"I like AI"| 1    |

**Each dimension corresponds to one n-gram.**

When text is large, the n-gram count can explode, because storing each n-gram wastes a large amount of memory. The **hash mapping** idea:

- Do not store complete n-gram vocabulary. Instead, use a hash function to map n-grams to a fixed number of bins.
- Different n-grams can map to the same bin. Hash collisions are acceptable, because the LLM can still learn patterns.

Example: suppose we prepare only **8 bins (0~7)**, using simple hash mapping:

```python
n_grams = ["I like", "like AI", "I", "like", "AI"]
num_bins = 8 
hashed = [hash(g) % num_bins for g in n_grams]
print(hashed)  # Might output: [3, 1, 4, 2, 7]
```

>Even if different n-grams (single tokens or consecutive token feature vectors) map to the same bucket, model learning stays unaffected.

**FastText Key Functional Code**
```python
# Bag-of-words n-gram generation function
def get_ngrams(tokens, n):
    """
    Generate n-gram word groups — this is the key to FastText capturing word order.
    """
    ngrams = []
    for i in range(len(tokens)):
        for j in range(1, n + 1): # Loop to generate 1-gram through n-gram
            if i + j <= len(tokens):
                # Concatenate word group as string, serving as feature
                ngrams.append(" ".join(tokens[i:i + j]))
    return ngrams

def hash_ngrams(tokens, num_buckets, ngram):
    """
    Hash mapping
    """
    ngrams = get_ngrams(tokens, ngram)
    # Hash each generated feature and take modulo, obtaining corresponding Embedding index
    return torch.tensor([hash(g) % num_buckets for g in ngrams], dtype=torch.long)

class TextDataset(Dataset):
    """
    Data encapsulation: convert raw text into hash index sequences.
    """
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Preprocessing: uniformly lowercase and split by whitespace
        tokens = self.texts[idx].lower().split()
        # Map words and n-grams to hash bucket indices
        hashed_ids = hash_ngrams(tokens, num_buckets, ngram)
        label = self.labels[idx]
        return hashed_ids, label

def collate_fn(batch):
    """
    Collate function: since each sentence contains different numbers of n-grams, need to align lengths for batch training.
    """
    # Find the longest sequence length in current batch
    max_len = max(len(x[0]) for x in batch)
    padded = []
    labels = []

    for hashed_ids, label in batch:
        # Compute padding length needed
        pad_len = max_len - len(hashed_ids)
        # Pad 0 at end of sequence
        padded_ids = F.pad(hashed_ids, (0, pad_len), value=0)
        padded.append(padded_ids)
        labels.append(label)
    # Stack [Batch_Size, Max_Len] shaped tensor
    return torch.stack(padded), torch.tensor(labels)

class FastTextClassifier(nn.Module):
    def __init__(self, num_buckets, embed_dim, num_classes):
        super().__init__()
        # Embedding layer: word vector matrix containing all hash buckets, randomly initialized and learned during training
        self.embedding = nn.Embedding(num_buckets, embed_dim)
        
        # Fully connected layer: directly map averaged embedding vectors to class probabilities (linear classification)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # Table lookup: [Batch_Size, Seq_Len] -> [Batch_Size, Seq_Len, Embed_Dim]
        # Convert each hash index into a feature vector
        embedded = self.embedding(x)          
        
        # Average pooling: average all word and n-gram vectors in the sentence to get sentence global representation
        # This approach ignores long-distance word order but is extremely efficient in text classification tasks
        avg_embedded = embedded.mean(dim=1)   # [Batch_Size, Embed_Dim]
        
        # Output layer: compute scores (Logits) for each class
        logits = self.fc(avg_embedded)        
        return logits
```

**Complete runnable [FastText](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter11/FastText.py)**

Output example:
>Input text: I hate this product
>
>Predicted probabilities: Positive=0.0034, Negative=0.9966
>
>Predicted class: Negative

Here, the training text sample scale is small. Model parameter initialization, random hash mapping, and sample ordering during training all introduce strong randomness. `FastText` fails to form stable and effective discriminative rules, which leads to inconsistent results across multiple training runs.

**3. DSIR**

<div align="center">
<img width="920" height="500" alt="DSIR Processing" src="/images/chapter11/chapter11-att-0cdd6689-5747-4a81-bffc-5f3923b346ab.png" />
   <p>Figure 11.8 DSIR Processing</p>
</div>

This method uses low-cost statistical features to approximate language distributions. It achieves distribution alignment of large-scale corpora through importance resampling. It is an unsupervised data selection method.

- **Target dataset $D_p$**: Small-scale but high-quality dataset (for example, Wikipedia). It characterizes the target distribution $\tilde{p}(x)$ that we want the language model to learn ultimately.
- **Candidate data pool $D_q$**: Massive-scale, broadly-sourced but quality-uneven data collection (for example, web crawl text). It approximately follows candidate distribution $\tilde{q}(x)$.
- **Core objective: Importance Resampling**: For each sample $x \in D_q$ in the candidate pool, estimate its approximate density ratio under target vs. candidate distributions: $w(x) = \frac{\tilde{p}(x)}{\tilde{q}(x)}$, where $w(x)$ measures sample $x$'s "similarity" to the target distribution.
   - $w(x)$ large: Sample relatively common in target distribution but rare in candidate distribution → **more worth retaining**.
   - $w(x)$ small: Sample deviates from target distribution or is common in candidate data → **reduce sampling probability or discard**.

> **DSIR's essence: Use a small, clean dataset to say what good text looks like. Then pick such texts from raw data.**

```python
import numpy as np
from collections import Counter
def dsir_main(n):
    # n: n-gram size
    # Feature construction - Hashed n-grams
    training_text = "the cat in the hat"  # Simulate target dataset D_p
    num_bins = 4  # Hash bucket count (typically 1e4 ~ 1e6 in real scenarios)

    def get_hashed_ngrams(text: str, n: int):
        # Convert text to n-grams and map to fixed hash space
        tokens = text.lower().split()
        # Construct n-grams
        ngrams = [
            " ".join(tokens[i:i+n])
            for i in range(len(tokens) - n + 1)
        ]
        # Hash map to [0, num_bins)
        return [hash(ngram) % num_bins for ngram in ngrams]
    # Target data D_p features
    training_hashed_ngrams = get_hashed_ngrams(training_text, n)
    print(f"Target data hash indices D_p (n={n}):", training_hashed_ngrams)
    # Distribution modeling - estimate p_hat
    counter = Counter(training_hashed_ngrams)
    total = len(training_hashed_ngrams)
    probs = np.array([counter[i] / total for i in range(num_bins)])
    print("Learned target distribution p_hat:", probs)

    # Sample scoring - Candidate data D_q
    test_text = "the cat"
    hashed_ngrams = get_hashed_ngrams(test_text, n)
    print(f"Test text '{test_text}' hash indices:", hashed_ngrams)
    eps = 1e-8
    prob = np.prod([probs[x] + eps for x in hashed_ngrams])
    print(f"Text '{test_text}' estimated probability under target distribution:", prob)
if __name__ == "__main__":
    # Default n=1 (unigram)
    dsir_main(n=1)
    print("\n--- Using 2-gram ---")
    dsir_main(n=2)
```

>The target data scale in the code is extremely small, and hash mapping itself introduces randomness. So this example is in the extreme small-sample degenerate case of DSIR (typically suitable for large-scale samples). Multiple runs can produce different results. Therefore, the probability values given in the example do not have actual statistical significance. They only serve to illustrate the DSIR computation flow.

### 11.2.2 Data Deduplication

In large-scale language model data engineering, raw corpora typically require systematic deduplication processing. [Google research team's work](https://arxiv.org/pdf/2202.06539) points out that large-scale training raw data commonly holds many duplicate or near-duplicate texts. High-frequency duplicate samples easily cause models to develop mechanical memorization. This reduces their ability to generalize language patterns and adds privacy risk. Therefore, removing duplicate data helps guide models from "rote memorization" toward true learning of statistical patterns and structural knowledge. [Further research shows](https://arxiv.org/pdf/2107.06499) that at the same or lower training computation, deduplicated data yields better or non-degraded model perplexity. This shows that data deduplication can improve model training efficiency and generalization capability.

**In large-scale data processing**, engineers often use `hash functions` as an efficient indexing and feature compression method. By mapping high-dimensional or high-cardinality discrete features to a fixed-size hash space, the method lowers storage and computation costs. This improves overall data processing efficiency. Hash mapping inevitably produces `hash collisions` (multiple different features mapped to the same hash bucket). However, such collisions do not systematically introduce bias. They mix different feature statistics together in an approximately random manner. So they show as noise rather than deterministic error in the statistical sense. Therefore, in practical applications, engineers typically make trade-offs among hash space size, storage overhead, and statistical precision. They reasonably select hash functions and bucket counts to balance computational efficiency and modeling accuracy.

Below we introduce 3 deduplication algorithms:

**1. Exact Deduplication**

Exact deduplication is based on the fully matching principle. For each data sample (for example, a text), compute a deterministic identifier (for example, the string or its hash). Then determine whether samples are fully equal by comparing identifiers (for example, "hi" and "hi" produce the same identifier). For samples with identical identifiers, keep only one and remove the rest. This method is simple to implement and computationally efficient. It can effectively eliminate completely duplicate data samples. But it cannot identify semantically identical or highly similar duplicate content (for example, slightly rewritten, format-changed, or locally modified text).

```python
import mmh3
def exact_deduplication():
    # Raw data
    items = ["Hello", "hello", "hello there", "hello", "hi", "bye", "🤔", "🤔"]
    print("Raw data:")
    print(items)

    # Use hash for exact deduplication
    seen_hashes = set()
    deduped_items = []
    for item in items:
        h = mmh3.hash(item)
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped_items.append(item)
    print("\nAfter deduplication:")
    print(deduped_items)
if __name__ == "__main__":
    exact_deduplication()
```

**2. [Bloom Filter](https://en.wikipedia.org/wiki/Bloom_filter)**

<div align="center">
<img width="1300" height="500" alt="Bloom Filter Diagram" src="/images/chapter11/chapter11-att-79682269-46cd-476a-9f0f-6ff2e877847d.png" />
   <p>Figure 11.9 Bloom Filter Diagram</p>
</div>

`Bloom Filter` maps objects to bit array positions via hash functions and sets bits. It determines whether an object has appeared before. It does not store the object itself. It records only the sample's occurrence trace. Using multiple hash functions maps the object to multiple positions. During querying, all positions must be 1 to decide that the object appeared before. In large-scale data processing, this design reduces the false positive probability caused by hash collisions. It does not eliminate randomness. However, in small samples or with a very small bit array, more hash functions can set more positions to 1. This instead increases misjudgment probability and reduces Bloom Filter query accuracy.

**Example Analysis: Determining Whether a Word Has Appeared**

Suppose we have a set of words:

```text
items = ["cat", "dog"]
```

And prepare a **length-8 bit array**:

>bit_array = [0, 0, 0, 0, 0, 0, 0, 0]

Using **two simple hash functions**:

- hash1(word) = len(word) % 8
- hash2(word) = (sum(ord(c) for c in word)) % 8

Step 1: Represent word "cat"

- hash1("cat") = 3 % 8 = 3 → set `bit_array[3] = 1`
- hash2("cat") = (99+97+116) % 8 = 312 % 8 = 0 → set `bit_array[0] = 1`

>bit_array = [1, 0, 0, 1, 0, 0, 0, 0]

Step 2: Represent word "dog"

- hash1("dog") = 3 % 8 = 3 → `bit_array[3]` already 1, unchanged
- hash2("dog") = (100+111+103) % 8 = 314 % 8 = 2 → set `bit_array[2] = 1`

>bit_array = [1, 0, 1, 1, 0, 0, 0, 0]

Step 3: Query new word "bird"

- hash1("bird") = 4 % 8 = 4 → query `bit_array[4] = 0`
- hash2("bird") = (98+105+114+100) % 8 = 417 % 8 = 1 → query `bit_array[1] = 0`

>Since **at least one position is 0**, Bloom Filter can decide that "bird" **definitely has not appeared**. This is the "one-vote veto" characteristic.

Step 4: Query another new word "god"

- hash1("god") = 3 % 8 = 3 → query `bit_array[3] = 1`
- hash2("god") = (103+111+100) % 8 = 314 % 8 = 2 → query `bit_array[2] = 1`

>Both positions are 1, so Bloom Filter decides that "god" **possibly appeared**. In fact, "god" was not in items = ["cat", "dog"]. This is a **false positive** (misjudgment).

*Runnable code: [Bloom Filter Simplified Implementation](https://github.com/1iyouzhen/CS336-Chinese-co-construction/blob/main/docs/chapter11/bloom%20Filter%E7%AE%80%E5%8C%96%E5%AE%9E%E7%8E%B0).*

**3. Locality-Sensitive Hashing (LSH)**

LSH's core objective is this: **in large-scale text collections, quickly identify similar documents without computing pairwise similarity for all documents**. The process divides into three core steps:

**Step 1: Feature Extraction, From Text to Set**

To compute similarity, we first need to quantify text as sets via `k-Shingling`:

  - Split text into consecutive segments of length k. For example, text `"今天天气很好"` splits into consecutive two-word groups: `{"今天", "天天", "天气", "气很", "很好"}`.
  - **Principle**: If two texts are similar, they share many identical word groups.
  - **Mathematical representation**: Document A → set $S_A$, Document B → set $S_B$. Similarity measured by **Jaccard similarity**:
    $$
    J(A,B) = \frac{|S_A \cap S_B|}{|S_A \cup S_B|}
    $$
    It measures the degree of overlap between two sets, with range [0, 1].

**Step 2: MinHash Dimensionality Reduction, Generate Signatures**

When processed sets are too large for direct comparison to be efficient, "MinHash signatures" can replace the original sets. MinHash signatures convert text element sets obtained through k-shingling into fixed-length numeric vectors via multiple hash functions. Each number corresponds to the set's minimum value under that hash. The signatures approximate text similarity. **Each shingle element represents a small segment of text content.** So MinHash signatures are essentially the text's "feature vectors."

>Core property: Probability that two sets' MinHash values are equal ≈ their Jaccard similarity

1). **Random permutation**: Randomly sort all possible terms.
2). **Take minimum**: For terms in set $S$, find the element with the smallest ordinal in the random permutation. Its ordinal or hash value is the MinHash value.
3). **Generate "signature vector"**: Using $n$ different random permutations (or different hash functions), obtain a signature vector of length $n$:
   $$
   \text{Signature}(S) = [h_1(S), h_2(S), ..., h_n(S)]
   $$

> Advantage: Comparing two signature vectors of length 100 is much faster than comparing sets of 100K terms.

**Step 3: LSH Bucketing for Filtering**

Even with "signature vectors," pairwise comparison across millions of documents stays slow. LSH uses a **bucketing strategy** to accelerate further.

**Core idea**: Split the "signature vector" into $b$ **bands**, each band containing $r$ rows.
Rule: **As long as two documents match fully in any one band, place them in the same "bucket."**

Suppose the Jaccard similarity of two documents' corresponding sets is $s$. According to MinHash properties, the probability that any single hash function produces equal values for both documents is $s$. Dividing the MinHash signature into $b$ bands, each band containing $r$ rows:

1). Probability of one band fully matching: $P_\text{band} = s^r$.
2). Probability of one band not matching: $1 - s^r$.
3). Probability of all b bands not matching: $(1 - s^r)^b$.
4). **Probability of at least one band matching (candidate similar pair)**: $P_\text{collision} = 1 - (1 - s^r)^b$.

The band-level matching probability in LSH does not use a new similarity metric. It uses the probability of overall similarity $s$. Matching events between different bands are mutually independent. These formulas describe the typical S-shaped collision probability curve in LSH. The curve distinguishes high-similarity from low-similarity documents.

> This is LSH's **S-curve effect**:
>
> - **Low-similarity documents**: Almost never collide.
> - **High-similarity documents**: Collision probability close to 1.

**Adjusting Thresholds**

<div align="center">
<img width="980" height="570" alt="Band and Similarity Relationship" src="/images/chapter11/chapter11-att-ec47a2fb-dc47-4d9c-9598-6b9452921fd9.webp" />
   <p>Figure 11.10 Band vs. Similarity Relationship</p>
</div>

- **Increase r**: Raises the complete-match threshold for individual bands, so only high-similarity documents can possibly collide. The threshold shifts right.
- **Increase b**: Increases the number of "attempts" for collision, so lower-similarity documents can also become candidates. The threshold shifts left.

**Three-Step Division of Labor**

| Stage | Problem Solved | Core Cost |
| ------------- | -------------- | -------------------- |
| **Feature Extraction** | Text → Mathematical Set | Large space footprint |
| **MinHash** | Compress sets while preserving similarity | Estimation error |
| **LSH** | Avoid exhaustive comparison, achieve sublinear search | Minor missed detections |

> **Feature extraction builds sets, MinHash compresses sets, LSH rapidly filters candidate similar pairs.**

```python
import mmh3
from typing import List, Set

# Text → k-Shingling
def text_to_set(text: str, k=2):
    """
    k-shingling: convert text to set
    """
    return {text[i:i+k] for i in range(len(text) - k + 1)}

def jaccard(A: Set[str], B: Set[str]):
    return len(A & B) / len(A | B)

# Example texts
text1 = "今天天气真好，我很想出去散步"
text2 = "今天天气很好，我想去散步"
A = text_to_set(text1)
B = text_to_set(text2)
print("True Jaccard similarity:", jaccard(A, B))

# MinHash
def minhash_signature(S: Set[str], n_hash: int):
    """
    Generate MinHash signature for a set
    """
    sig = []
    for seed in range(n_hash):
        sig.append(min(mmh3.hash(x, seed) for x in S))
    return sig

# Parameters
b = 30
r = 2
n_hash = b * r
sigA = minhash_signature(A, n_hash)
sigB = minhash_signature(B, n_hash)

# LSH Band partitioning + exact match
def lsh_candidate(sigA, sigB, b, r) -> bool:
    """
    Determine whether two signatures become LSH candidate pairs
    """
    for i in range(b):
        start = i * r
        end = start + r
        bandA = sigA[start:end]
        bandB = sigB[start:end]

        # Band-level exact match
        if bandA == bandB:
            print(f"Band hit: {i}")
            return True
    return False

is_candidate = lsh_candidate(sigA, sigB, b, r)
print("Became LSH candidate similar pair:", is_candidate)
# "Became LSH candidate similar pair" means whether two documents, after passing through the LSH filter, need to enter the precise similarity computation stage.
```

In large-scale data processing, LSH can rapidly filter similar documents.

## 11.3 Data-Related Research

**Training Data Security**

This [latest research](https://www.pcgamer.com/software/ai/anthropic-reveals-that-as-few-as-250-malicious-documents-are-all-it-takes-to-poison-an-llms-training-data-regardless-of-model-size) comes from Anthropic (Claude's creator) and the UK AI Safety Institute. It reveals the vulnerability of LLMs in data security: **the "model poisoning" threshold is far lower than expected**. The study found that model scale and training data volume do not matter. Merely **250 malicious documents** are enough to implant "backdoor" vulnerabilities in a model. This means malicious actors do not need to control large-scale data. Merely implanting specific trigger words (such as gibberish or hidden instructions) can trigger errors in model outputs. It can also open channels for stealing sensitive data. **This finding emphasizes the extreme importance of strict auditing of data sources and defensive filtering during the LLM training stage.**

**Data Usability**

In the new paradigm of [`LLM`-driven scientific research](https://www.weforum.org/stories/2025/12/data-ai-training-synthetic), data is no longer a passive record of the past. It is evolving into a research resource that teams can actively design, generate, and test. Researchers use automated physical experiment platforms. They also use simulated systems constrained by physical laws (such as Large Quantitative Models, LQM). With these tools, they can construct synthetic data spaces. These spaces have causal credibility and full-process traceability. This architecture centers on data generation capability. It relies on digital twins and virtual experiments (virtual patients, molecular simulations, and complex system simulations). This breaks structural bottlenecks in traditional R&D. So the center of gravity of scientific research and industrial competition is shifting. It moves from "who owns more existing data" to "who can reliably generate high-value synthetic data". That shift drives paradigm-level transitions in life sciences and financial system modeling.

**Data Evaluation and LLM Memorization Behavior**

<div align="center">
<img width="700" height="700" alt="Data Evaluation of LLM Memorization" src="/images/chapter11/chapter11-att-44b41dd6-c0c0-4adf-9c73-368a6e1bb863.png" />
   <p>Figure 11.11 Data Evaluation of LLM Memorization Behavior</p>
</div>

In the latest [LLM data evaluation research](https://arxiv.org/abs/2503.12072), LLM training data is not transparent enough. Information-Guided Probes propose an efficient "black-box" auditing method. The method requires no access to model internal weights or output probability distributions. It is based on `Shannon information theory`:

$$
\mathrm{Surprisal}(w_t)
= -\log P(w_t \mid h_t)
$$

Where:

- $h_t$ represents the contextual information input to the language model, represented by the LLM's hidden states.
- $w_t$ represents **key tokens that are artificially removed** from the context, such as person names or specialized terms.
- $\mathrm{Surprisal}(w_t)$ represents, **under the Shannon information theory framework**, the information carried by token $w_t$ given context $h_t$. This value expresses the LLM's "degree of surprise" toward $w_t$. Larger values indicate lower model prediction probability for that token. So the token carries higher information content in the current context.

>The information content of a `token` is the model's prediction difficulty for that token given context. Person names, proper nouns, and domain terms typically reside in the long-tail region of language distributions. They have large candidate spaces and are difficult to compress through context, so they have low prior prediction probability. They are difficult to predict before their appearance. Yet once generated, they often reduce sentence-level semantic uncertainty. So they bear the primary information load in language modeling. **In other words, models can judge which type of information must appear here, but not which specific one**. High-information-content tokens help the model settle the type.

First, the method identifies and removes tokens with high Surprisal values from input text to construct perturbed contexts. Then it observes whether the model can reconstruct these contents during free generation. The success rate must beat random or language prior levels. This gives **a statistical evaluation of whether training data memorization traces exist in the model**. **Experimental results show** that this method beats traditional prefix completion strategies. The tested tasks are copyright content identification (novels and news text) and data contamination detection (benchmark leakage). It shows higher discriminative precision and stronger robustness to filtering and safety mechanisms. It provides critical technical support for model compliance auditing, author rights protection, and benchmark result authenticity verification.

>Note that **Information-Guided Probes do not directly prove that models store complete training samples. They provide statistical evidence for detecting anomalous memorization behavior under "black-box" conditions.**

## Reflection Questions

1) Although we have concepts about quality data, we have not specifically discussed its actual form. For example, what characteristics must quality documents possess?

2) How can data deduplication be performed at the semantic level?

## References
- [Google Research Team's Data Work](https://arxiv.org/pdf/2202.06539)
- [Benefits of Training with Deduplicated Data](https://arxiv.org/pdf/2107.06499)
- [LSH Data Deduplication](http://infolab.stanford.edu/~ullman/mmds/ch3n.pdf)
- **Synthetic data complements real data**: Using expert models to generate training data is now standard practice

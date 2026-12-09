---
title: "Chapter 2: Tokenizer"
description: "How a tokenizer splits text and why BPE, WordPiece, and Unigram shape model quality."
---

A tokenizer is a module that splits text into tokens. People often call it part of a large language model (LLM). In practice, you design and train it on its own.

Here is an easy way to see the job. The model does not "read text." It only processes numbers. The tokenizer splits raw text into tokens. Then it maps each token to a numeric ID. The model uses these IDs for all later computation. Think of a delivery pipeline:

The model is an automated sorting pipeline. The tokenizer is a packaging center that knows the common items. Suppose that we ship a parcel with many repeating combinations. In language, these combinations are frequent words, roots, and subwords. The transport system (the LLM) has one limit. It does not understand items. It only reads ID numbers, and it prefers standard objects (tokens). So the packaging center (the tokenizer) breaks the repeating combinations into ID sequences that the system recognizes:

- **Splitting items (text segmentation):** The split is not random. The tokenizer finds combinations that occur together often. For example, it keeps "火锅" as one item. It does not split the phrase into "火 + 锅".
- **Reusing existing packaging (subword modeling):** If a large and rare item appears, the tokenizer splits it into common smaller parts. For example, "超导材料" becomes "超导 + 材料".
- **Deciding granularity (key point):** `Common combinations → one unit; rare combinations → many small pieces`. BPE, WordPiece, and other tokenizers work this way.
- **Unified numbering (token ID):** The tokenizer gives each standard item a fixed number.
- **Output numeric sequence (token sequence):** The model receives a sequence of numbers. It never receives the first text.

**💡 The key points behind the analogy:**

- **Tokenization algorithms differ**: BPE and WordPiece produce different splits for the same text.
- **The tokenizer changes model capability**: Tokens that are too "fragmented" or too "coarse" change expression efficiency and generalization.
- **You optimize the tokenizer on its own**: You train the vocabulary (vocab) on large-scale text first. Then you fix the vocabulary for the model.

*📖 Tip: Look at the split of `incredible`. The split `['i','n','cr','e','dible']` is too fragmented. The split `['incredible']` is too coarse. The ideal split is `['in','credible']`. The model reuses these parts across different words. The split also controls the total token count and improves the embedding mapping.*

> In one sentence: **the LLM understands and generates text. The tokenizer turns language into structures that the model understands and reuses.**

<div align="center">
   <img width="1000" height="600" alt="1" src="/images/chapter2/chapter2-att-bc838c76-7eff-4479-a760-ef404fc48e89.webp" />
   <p>Figure 2.1 Tokenizer and LLM</p>
</div>

> This process is more than an encoding conversion. It also encodes the "world segmentation" strategy of the model. The basic units that the model sees can be characters, words, or subword fragments. This representation controls sequence length, information density, and semantic composition. These factors change training efficiency and model performance.

---

## Learning Objectives

This section covers the tokenizer, a module with a strong effect on LLM behavior:

1. [Understand the basic principles and training processes of 4 tokenization algorithms (BPE, WordPiece, Unigram, SentencePiece)](#21-training-a-tokenizer)
2. [Analyze the differences between tokenizer implementations based on different algorithms, and why BPE is popular](#22-common-tokenizers)
3. [Hands-on practice with actual tools (e.g., DeepSeek's tokenizer implementation)](#23-analyzing-deepseeks-tokenizer)

This section is not only about the use of the tools. It studies a more basic question:

> **What problem does the tokenizer solve? How do we design a *good* tokenizer?**

The following layers answer this question step by step:
- How does the tokenizer learn from data? What are the core ideas of different tokenization algorithms (BPE, Unigram LM, etc.)?
- How do different tokenization strategies (different splitting approaches) change model capability and semantic composition?
- How do you implement the tokenizer in a real project?

*Before you start, try 👉 [tiktokenizer](https://tiktokenizer.vercel.app/?model=gpt-4-1106-preview). Then let us begin!*

## 2.1 Training a Tokenizer

People often treat the tokenizer as part of the model. In practice, you prepare it in advance on its own. First you clean and organize the raw text. Then you use statistical methods or subword rules. From these, you build a mapping table from `token` to numeric ID. This table is the vocabulary, or vocab. After that, the tokenizer converts any input text into discrete numeric sequences, not human-readable text.

```
Training a tokenizer for modern LLMs can be broken into four steps: Prepare Corpus → Initialize Base Units (varies by algorithm, may be optional) → Statistics and Iterative Merging → Output Artifacts for Encoding and Decoding.
```

<div align="center">
<img src="/images/chapter2/chapter2-att-14b349a5-167d-4f66-825b-2951e87d0dc6.jpg" alt="Tokenizer Training Process" />
   <p>Figure 2.2 Tokenizer Training Process</p>
</div>

### 2.1.1 Preparing the Corpus

**Step 1**: Collect different text types that cover the target applications. The trained vocabulary then has good generalization for downstream tasks:

- Prepare different types of text, such as novels, essays, poetry, and other descriptive styles.
- Prepare text in many languages, such as Chinese, English, Korean, and French.

In multilingual or mixed-corpus projects, count the proportion of each language. Then decide whether to oversample or keep low-resource languages. This step stops high-frequency languages from dominating the vocabulary. Uneven corpus types and language distribution increase token fragmentation for low-resource languages. This fragmentation can degrade their task performance. For example, suppose that we want a tokenizer that supports four languages. The raw unprocessed corpus has these proportions:

| Language | Corpus Size |
| :--- | ---: |
| Chinese | 200 GB |
| English | 150 GB |
| French | 10 GB |
| Korean | 5 GB |

> This is a typical case of multilingual corpus imbalance. Suppose that you mix this corpus directly, with no adjustment for tokenizer training. Then Chinese and English will dominate the statistical process. The common French and Korean character strings will not enter the high-frequency statistics during the merging stage. They occupy too little vocabulary space. In the end, French and Korean get many over-split tokens in the vocab, with severe fragmentation. The downstream LLM performance on French and Korean tasks drops sharply.

So when you prepare the corpus, first count corpus proportions by language. Then set a sampling strategy that matches the target capabilities. For example, adjust the ratio to `Chinese:English:French:Korean = 4:4:1:1` or `using a fully balanced strategy`. Downsample high-resource languages, and oversample and augment low-resource languages. This step produces a training corpus that is closer to the target distribution.

**Step 2**: Clean and normalize the raw text. This step is necessary. It includes these tasks. Remove or mask irrelevant metadata. Repair or delete garbled and invalid characters. Standardize character encoding. Pre-process sensitive or private information for anonymization and compliance. Identify which information you cannot use for training. Record the data sources and licenses.

**Example of NER-based data anonymization output analysis:**

Before: `小明的邮箱是test111@gmail.com，电话是13312311111，现在居住于重庆两江新区的xxx小区。`
After: `[NAME]的邮箱是[EMAIL]，电话是[PHONE]，现在居住于[PLACE]。`

If a sentence holds sensitive information such as a name, a phone number, or an address, anonymize it. In most data processing pipelines, the process handles high-certainty information first, such as phone numbers and emails. This order removes interference. Then it handles less standard information, such as names. This order lowers the missed-detection risk from non-standard expressions and varied formats.

Data anonymization protects privacy and compliance. It also improves the stability of downstream text modeling and tokenization. High-cardinality information, such as names, phone numbers, and ID numbers, is nearly unique for each instance. Suppose that you keep this information in the corpus. Then it acts as low-frequency or single-occurrence noise. This noise reduces the statistical efficiency of the tokenization algorithms (BPE, Unigram) as they learn high-frequency token structures.

> This step **removes meaningless diversity from the corpus**. The tokenizer then focuses on language structures with statistical patterns. This focus improves vocabulary use and consistency. *From the information theory view of Shannon, data anonymization is a structured denoising process. It compresses or reduces high-entropy signals with low semantic value, such as specific identity information. This step raises the proportion of effective signal in the corpus. The LLM in later training then learns reusable semantic structures more easily. It does not memorize incidental instance details.*

*📖Tip: High entropy means that under given context conditions, the probability distribution is spread out. The result is higher uncertainty and a harder prediction.*

Downstream tasks sometimes must recognize real entities, such as in information extraction. Too much anonymization then weakens the training signal. So you must find a balance between **privacy protection** and **key semantic information**.

**Step 3**: Keep a small part of the corpus for validation, with no tokenization. For example, use a 99:1 train-validation split. During training, you use this part to measure the encoding efficiency of the tokenizer. You also measure statistics such as average token length on real text.

### 2.1.2 Pre-tokenization Stage

**Step 1**: The pre-tokenization stage splits raw text into statistical, mergeable basic units, such as characters, bytes, or Unicode segments. Common strategies are whitespace and punctuation splitting, splitting by Unicode category, and direct byte-level splitting. Not every tokenizer needs an explicit pre-tokenization step from the user. *For example, SentencePiece tokenizers have built-in normalization and pre-tokenization logic. They need no extra external pre-tokenization step.*

**Whitespace and punctuation-based splitting strategy**: In a sentence, whitespace or punctuation (.,!?[]{}...) can mark an independent token. This method is correct for most pre-tokenization processing.

```python
import re
def part(text):
    text = re.sub(r'([.,!?;:()"\'\[\]{}])', r' \1 ', text)
    tokens = text.split()
    return tokens
s = "I like Datawhale."
print(part(s))  # ['I', 'like', 'Datawhale', '.']
```

**Unicode category-based splitting strategy**: This strategy splits text by the Unicode category of each character. The categories are letters, digits, punctuation, Chinese, and special characters. Different categories enter different token chunks. *In one sentence, character types within the same token are all consistent.* This method suits multilingual mixed text. It also gives a reliable baseline segmentation result.

Input: `Hello👋👋，Datawhale成立于2018年！！！`
Output: `['Hello', '👋👋', '，', 'Datawhale', '成立于', '2018', '年', '！！！']`

**Byte-level splitting strategy**: First split each character into UTF-8 byte sequences. This step does not depend on the language type or the character. Each single byte sequence becomes one independent token.

```python
def tokenize_byte_level(text):
    tokens = []
    for ch in text:
        utf8_bytes = ch.encode("utf-8")
        hex_bytes = [f"{b:02X}" for b in utf8_bytes]
        tokens.extend(hex_bytes)
    return tokens
s = "All for learners！"
print(tokenize_byte_level(s))
# ['41', '6C', '6C', '20', '66', '6F', '72', ..., 'EF', 'BC', '81']
```

*English characters and spaces are ASCII, 1 byte each in UTF-8. The fullwidth exclamation mark `！` is not ASCII. It needs 3 bytes in UTF-8 (`！ -> EF BC 81`)*

**The relationship between Unicode and UTF-8:**

`Unicode` is like the "ID card" for every character worldwide. English A, Chinese 中, and emoji 😄 all have a unique number in Unicode. But the "ID number" is only an abstract number. A computer cannot store it directly.

`UTF-8` is the way to write this "ID number" into computer storage. It gives the number of bytes and the write rules. Common English characters need only 1 byte in UTF-8. Chinese characters usually need 3 bytes. Unicode and UTF-8 both represent different categories of characters. Together they let a computer store, transmit, and parse natural language with accuracy. They act as the "bridge" for human-computer interaction.

> Unicode is the "encoding standard" that gives a unique code point to each character. UTF-8 is the "encoding format" that converts code points to byte sequences. **A major advantage of UTF-8: ASCII characters (0-127) in UTF-8 have the same encoding as ASCII. They occupy only 1 byte. This backward compatibility makes UTF-8 more common than UTF-16, UTF-32, and other encoding methods.**

**In LLM token segmentation, common strategies include:**
(1) Rule-based pre-tokenization, such as splitting by whitespace and punctuation.
(2) Unicode category-based segmentation, such as continuous Chinese characters, or continuous Latin letters and digits.
(3) Lower-level UTF-8 byte-level splitting.

Methods (1) and (2) have limits when text has no clear delimiters or holds long stretches of one character category. In these cases, the pre-processing stage struggles to split sentences with efficiency. To keep the text encodable, the code falls back to a finer granularity (near character-level splitting). In contrast, the UTF-8 byte-level strategy has the strongest generality. It splits any text into byte sequences in one way. This step reduces out-of-vocabulary (OOV) problems and covers arbitrary character sets. But it starts at the finest granularity. Training then needs more rounds of co-occurrence statistics and merging. These rounds compress scattered bytes into compact tokens with meaning. The result balances Transformer computational efficiency and semantic representation.

*📖Tip: OOV (Out-of-Vocabulary) occurs when an LLM processes new text from the real world. It finds a token outside its vocabulary, and the model treats that token as OOV.*

<div align="center">
<img width="1200" height="612" alt="attention impact" src="/images/chapter2/chapter2-att-97e514fd-5def-405d-95c2-9a9208d6f067.webp" />
   <p>Figure 2.3 Impact of token sequence length on attention mechanism</p>
</div>

From Figure 2.3, the token count affects the attention mechanism in two ways:
- The computational complexity grows at $O(N^2)$.
- The context window capacity limits the token count.

When tokens are more fragmented (that is, the total token count is higher), attention mechanism efficiency decreases.

**Step 2**: For most languages with whitespace word boundaries, **split by word boundaries and punctuation using regular expressions** first. For Chinese, Japanese, and other languages with no whitespace word boundaries, use character-by-character or character-based initial units for coverage.

**Step 3**: The basic unit sequence from pre-tokenization is the input for the later statistical merging. You must save this sequence and the position information. Training then updates it with efficiency many times.

```python
def btp_hex_list(text):
    """UTF-8 byte-level pre-tokenization, returns tokens with position info and hex string list"""
    tokens = []
    t = []
    for idx, char in enumerate(text):
        utf8_bytes = char.encode('utf-8')
        hex_bytes = ' '.join(f"{b:02X}" for b in utf8_bytes)
        tokens.append({'char': char, 'bytes': hex_bytes, 'start': idx, 'end': idx + 1})
        t.extend([f"{b:02X}" for b in utf8_bytes])
    return tokens, t

text = "Hi，你好🐋"
tokens, t = btp_hex_list(text)
print(t)  # ['48', '69', 'EF', 'BC', '8C', 'E4', 'BD', 'A0', 'E5', 'A5', 'BD', 'F0', '9F', '90', '8B']
```

### 2.1.3 Statistics and Iterative Merging

**Step 1**: Subword candidate statistics: Walk through the corpus and collect statistics for the later decisions. The exact method depends on the algorithm:

- **BPE**: Count the frequency of adjacent pairs in the current character or subword sequence. Merge the highest-frequency adjacent pair each time. This step builds the vocabulary step by step. All decisions depend on frequency only.
- **WordPiece**: Measure the contribution of a merge. The measure uses the corpus likelihood (that is, the language model performance). Then choose the merge operations that improve the corpus fit the most.
- **Unigram**: Start from an oversized seed vocabulary and set the probability of each token.
- **SentencePiece**: A language-agnostic subword tokenization framework that gives one training and encoding pipeline. It supports multiple algorithms (BPE and Unigram). These algorithms work on their own inside the same framework. The framework does not fuse them. Their complementarity comes from different applicability across tasks and data conditions.

*📖Tip: Tokenization algorithms set the token splitting strategy. The tokenizer combines the algorithm with the vocabulary, the encoding mechanism, and other parts. The result is a full processing pipeline that turns raw text into model input sequences. Here we can think: what are the differences between these tokenization algorithms?*

| Algorithm | Use Case | Common Implementation | Typical LLMs / Models |
|-----------|----------|---------------------|----------------------|
| [BPE](https://arxiv.org/pdf/1508.07909) | Simple, efficient; good for large corpora; high compression for frequent subwords | Byte-level BPE, codepoint BPE | GPT-2/3/4 (tiktoken), LLaMA (improved BPE), RoBERTa |
| [WordPiece](https://huggingface.co/learn/llm-course/en/chapter6/6) | Vocabulary size control; reduces OOV; suitable for MLM models | Character-level, codepoint-level | BERT (original), DistilBERT, early RoBERTa (compatible) |
| [Unigram LM](https://arxiv.org/abs/1808.06226) | Probabilistic subword modeling; friendly to low-frequency words; strong multilingual adaptation | SentencePiece (Unigram mode), byte-fallback support | T5, mT5, UL2, Gemma (Google family) |
| [SentencePiece (framework)](https://arxiv.org/pdf/1804.10959) | Language-agnostic; end-to-end tokenizer training; suitable for multilingual | **BPE or Unigram training framework** (not a new algorithm), byte-fallback support | LLaMA (using SP-BPE), DeepSeek series |

*Overall, these four subword tokenization algorithms each have their own traits. No single one is the best for every case. Base the choice of an algorithm on the text content and the task type (understanding or generation). Also use the vocabulary size and the need for multilingual processing. This choice lets the trained LLM model perform at its best.*

>[T5](https://ai.younglimit.com/deep-learning/nlp-pretraining/encoder-decoder-bart-and-t5/t5) (Text-to-Text Transfer Transformer) is a Transformer-based pretrained language model framework from Google in 2019. Its core idea unifies all NLP tasks into a "text-to-text" format. This format gives unified multi-task modeling. Google then proposed a set of extended models, including:
>- mT5: A T5 extension pretrained on multilingual corpora, with support for cross-lingual tasks.
>- UL2: A unified pretraining paradigm that mixes multiple denoising objectives (similar to the objectives of BERT and T5). It improves the generalization ability of the model across different downstream tasks.
>
>The path starts with the task representation unification of T5. Then come the cross-lingual extension of mT5 and the **unified joint optimization** of multiple denoising objectives in UL2 during pretraining. This path upgrades the paradigm step by step. It moves from **"task-level unification" to "data distribution expansion" to "training signal unification"**. Language models then **learn more universal conditional distributions in a shared parameter space**. Their cross-task and cross-distribution generalization improves by a wide margin.
>*👉 The improvement of LLM capabilities is like a process of "ever-increasing unification"*

**Step 2**: Iterative updating of subword candidate statistics:

A brief analysis of the four iterative algorithms, BPE, WordPiece, Unigram, and SentencePiece:

- **BPE algorithm**: Uses the subword candidate statistics from Step 1 as initialization data. It performs single-token merges to form new tokens. Then it counts co-occurrence frequencies again over multiple iterations to get new tokens.
- **WordPiece algorithm**: Counts the occurrence of all adjacent subword pairs in the current vocabulary during each iteration. The key is not the merge of the highest-frequency pair. The algorithm selects the subword pair that improves the overall corpus likelihood the most. This pair forms tokens with more meaning in the representation. A common approximate score:

$$\text{score}(A,B)=\frac{P(A,B)}{P(A) \times P(B)}$$

> This ratio measures whether the "association" between A and B is stronger than expected for independent appearance. If score > 1, the combination of A and B is more meaningful than a random independent appearance. WordPiece then merges it with higher probability. [Google has not publicly disclosed WordPiece algorithm details. This text references the related principle introduction from HuggingFace](https://huggingface.co/learn/llm-course/en/chapter6/6)

- **Unigram algorithm**: This algorithm is based on a subword probabilistic language model. It defines the probability of a sentence as the sum of the probabilities of all its possible tokenization paths. The core idea optimizes subword probabilities through iteration to maximize the overall corpus likelihood. The algorithm uses the Expectation-Maximization (EM) method. It has two main steps:

 ① **E-step (Expectation step)**: Use the current vocabulary and subword probabilities. Compute the most likely tokenization or the top-n high-probability tokenizations for each sentence in the corpus. From these, estimate the expected usage count of each subword in the corpus.

 ② **M-step (Maximization step)**: Use the E-step statistical results to update the probability of each subword. This update maximizes the overall corpus likelihood.

 ③ In each iteration, the model prunes (removes) lower-probability tokens. For example, it discards the bottom 10%-20%. The vocabulary then converges step by step to a smaller optimized set, until it reaches the preset target vocabulary size. This method relies more on probabilistic modeling than BPE or WordPiece. It handles subwords of different lengths in a flexible way. It also keeps the high-frequency segments that explain the corpus the best.

*📖Tip: "Maximizing corpus likelihood" means this. During tokenizer training, the process learns a set of token segmentation methods and a vocabulary. This set maximizes the overall probability of the training corpus. Character sequences in the corpus then use token combinations with higher probability and more common forms. In plain words, "cut text into the smoothest segments that match the statistical patterns of the language. Then the same sentence splits into the same token sequence in different contexts in a stable and compact way."*

- **SentencePiece algorithm**: An independent tokenization tool and implementation library. It trains subword models directly from raw text. So users do not need an explicit external [pre-tokenization step](#212-pre-tokenization-stage). Internally, it encodes whitespace, word boundaries, and other information as special characters. The common `▁` in training output marks a word-initial space. This step makes whitespace an object of vocabulary construction. It then applies BPE or Unigram algorithms on these initial tokens to produce the final token vocabulary and mapping.

Special control tokens must stay during the whole iterative process. Examples are `<PAD>`, `<UNK>`, `<CLS>`, and `<MASK>`. These tokens must not change during tokenizer iterative updates. Their word-number mapping then stays fixed. Encoded discrete numeric sequences can then return to the original text with accuracy. These tokens are not split or overwritten during statistical merging or probability optimization. This rule reduces the appearance of fragmented tokens. It applies to BPE, WordPiece, SentencePiece, and Unigram. It protects the integrity of key tokens and keeps model training and inference consistent.

> 💡 Note: The tokenizer optimizes the *representation* of input. It does not itself enable the model to "understand" natural language. True "language understanding" comes during later Transformer training. But more reasonable token segmentation makes input distributions clearer and more consistent. This effect improves model training efficiency and final performance in an indirect way.

**Summary**: Tokenizer training has three core steps. They are <ins>iteratively updating candidate subwords → controlling vocabulary size or convergence criteria → monitoring quality indicators</ins>. Different algorithms differ only in the candidate generation method and the iterative update strategy.

### 2.1.4 Output Artifacts for Encoding and Decoding

**Step 1**: Export core artifacts. Whatever the tokenization algorithm, you must export at least two key files after training:

<div align="center">
   <img width="1000" height="500" alt="vocab and merges files" src="/images/chapter2/chapter2-att-1ea639e8-81f9-49a5-b5d7-3df32fe129a2.webp" />
   <p>Figure 2.4 Example of vocab and merges files</p>
</div>

- **vocab file**: Records all tokens and their IDs. This file is the core index for the encoder and the decoder.
- **merges file**: Records all subword merge rules or probability models in order. Together, these two files set the encoding and decoding logic of the tokenizer. They also make the encoding reversible.

**Step 2**: Evaluate the results before the later use:

After you apply the tokenizer to a part of the validation set, collect these key metrics:
- `Average token count and maximum length distribution`: This metric affects memory use, training speed, and inference efficiency.
- `Fragmentation status`: Make sure that key entities and specialized terms are not over-split. Over-splitting hurts model understanding.
- `Cross-language token balance`: In multilingual tasks, make sure that common patterns in different languages get enough token support.

> If you need a vocabulary expansion later, prefer these approaches over complete tokenizer retraining. Examples of such an expansion are new domain terms, specialized words, and brand names. The approaches are **incremental training**, **adding new merge entries**, and **cleaning extremely low-frequency tokens**.
>
> After a vocabulary expansion, run a **regression test**. Make sure that the old model stays compatible and that the encoded digital representations return to the original input text. Make sure that no token allocation conflicts and no token exhaustion occur.

*With this background, we can answer the first question: how to evaluate a good tokenizer.*

---

## 2.2 Common Tokenizers

The previous section covered the tokenizer training process. Next, we introduce several common tokenizer types and analyze their core ideas and characteristics.

### 2.2.1 Character Tokenizer

**Principle introduction**: This is the most intuitive and simplest tokenization method. It splits text into the smallest character units. In English, these units are letters (a, b, c). In Chinese, they are single characters (你, 好).

- **Advantages**:
  - **Extremely small vocabulary**: English needs only 26 letters and symbols. Chinese needs only common characters (several thousand).
  - **No OOV problem**: A rare word is made of basic characters. "Unknown words" do not appear.
- **Disadvantages**:
  - **Overly long sequences**: After the conversion to characters, sentence length increases several times. This length consumes the precious context window of the LLM and increases Transformer computation and memory consumption.
  - **Semantic sparsity**: A single character (such as 't') usually has no meaning on its own. The model needs deeper network layers to compose meaning.

**Character tokenizer code output analysis:**
Input: `hi，很好的，terrific！🐋`
Output: encoded IDs and compression ratio of ~0.47

### 2.2.2 Byte Tokenizer

**Principle introduction**: At the lowest level, a computer stores text as **bytes**. In UTF-8 encoding, English usually occupies 1 byte, and Chinese characters usually need 3 bytes. The byte tokenizer works directly on binary bytes.

- **Core logic**: It no longer keeps a "character" vocabulary. It keeps a base vocabulary of size 256 (0x00 to 0xFF).
- **Application**: Modern LLMs such as GPT-4 and Llama usually do not use pure byte tokenization alone. They use bytes as the base unit of BPE (BBPE). This step solves cross-language and special character (emoji, and so on) encoding issues.

**Comparison of BPE, character-level, and byte-level tokenizer effects:**
Input: `Hello, 🌍! 你好!`
Output: byte-level: 20 tokens, character-level: 13 tokens, BPE: 11 tokens. Compression ratios: byte=1.00, char=1.54, BPE=1.82.

Note that **the compression ratio of the byte-level tokenizer is always 1**. Each UTF-8 byte maps directly to one token, so the token count equals the UTF-8 byte count:

$$\text{compression ratio} = \frac{\text{UTF-8 bytes}}{\text{token count}} = \frac{N}{N} = 1$$

**In other words, the byte-level tokenizer has no compression capability. Each byte matches one token, so it produces neither longer nor shorter word fragments.**

### 2.2.3 Word Tokenizer

**Principle introduction**: In early deep learning (the RNN era), this method was the most mainstream. It splits text into words with independent meaning. It uses spaces for English or a word segmentation algorithm for Chinese.

- **Advantages**: Tokens keep complete semantic information. For example, "apple" maps directly to one token ID.
- **Disadvantages**:
  - **Vocabulary explosion**: The words `look, looks, looked, looking` become 4 completely different IDs. The result is an enormous vocabulary size (hundreds of thousands to millions).
  - **Severe OOV problem**: The tokenizer can mark an unseen word only as `<UNK>`. Examples are a new name or a coinage. This mark loses information and hurts LLM performance.

**Word tokenizer code example:**
Input: `It's so supercalifragilisticexpialidocious!👋👋`
Output: vocabulary size of 7, token IDs `[3, 2, 4, 0, 5, 0, 6, 1]`, compression ratio 6.375

### 2.2.4 BPE Tokenizer

**Principle introduction**: This is currently the most mainstream tokenization algorithm for LLMs (GPT, BERT, Llama, and so on). BPE tries to find a balance between <ins>character-level (too fine)</ins> and <ins>word-level (too coarse)</ins>. **Core idea**: Count the frequency of adjacent character pairs in the corpus. Merge the **most frequent pair** into a new token, step by step.

**Simple BPE training example output analysis:**

Input: `test_text = "敏捷的棕色狐狸🦊"`
Output: BPE merges showing pair merging, encoding with `</w>` end-of-word markers.

In the BPE encoding stage, with no `</w>`, the algorithm can split `the` into `th` and `e` by mistake. It can also merge across words in later operations by mistake. With `</w>`, the word `the` becomes `['t', 'h', 'e', '</w>']`. BPE then knows that this is a complete word ending and does not merge across words by mistake. During decoding, the removal of `</w>` restores `the`. This step recovers the original text with accuracy.

*So the core function of `</w>` is word integrity and reversible encoding. The numeric sequence can then return to the original text.*

**Comparison table of 4 tokenizer types:**

| Tokenizer Type | Granularity | Vocab Size | OOV | Sequence Length | Representative Models |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Character | Fine | Small (100-5k) | None | Very Long | Char-RNN |
| Byte | Finer (bytes) | Very Small (~256-1k) | None | Long | GPT-2 |
| Word | Coarse | Very Large (>100k) | Severe | Short | Word2Vec, GloVe |
| **BPE** | **Medium (Adaptive)** | **Moderate (30k-100k)** | **Minimal** | **Moderate** | **GPT-4, Llama 3** |

The `tokenizer choice` and the `training corpus` directly change the input sparsity and representation efficiency of the LLM. Large, high-quality, and diverse corpora for tokenizer training usually `reduces token fragmentation`. They produce more common and more stable subword units. The same text then encodes into fewer tokens. Each token also carries more actual information inside a fixed context window length. This effect lets the model "see" more content inside a limited window. It also reduces the information loss from context length limits.

> Note: This result depends on corpus coverage and quality. A biased corpus can instead hurt the representation capability for minority languages. An over-merge of rare words has the same effect. This damage also affects specialized terminology.

---

## 2.3 Analyzing DeepSeek's Tokenizer

DeepSeek models, especially the Coder series, are highly optimized for code and Chinese-English text. We will load the official DeepSeek Coder model tokenizer.

### 2.3.1 Loading the DeepSeek Tokenizer

```python
# Ensure transformers library is installed: pip install transformers torch
from transformers import AutoTokenizer
MODEL_NAME = "deepseek-ai/deepseek-coder-6.7b-instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print(f"Successfully loaded tokenizer for model: {MODEL_NAME}.")
print(f"Tokenizer vocabulary size V: {len(tokenizer.get_vocab())}")
```

### 2.3.2 DeepSeek Tokenizer Processing Logic

The optimized byte-level BPE vocabulary of DeepSeek models Chinese character distributions and code indentation with care. This design shortens the token sequence length by a wide margin. It also keeps semantic integrity and improves inference throughput by a wide margin. We will analyze Chinese text tokenization examples. These examples show the text sequence efficiency of the tokenizer through high-frequency word cluster aggregation.

**Example analysis: Chinese text processing**

```python
chinese_text = "注意力机制是AI的核心技术。 🚀 🚀"
encoded_ids = tokenizer.encode(chinese_text, add_special_tokens=False)
tokens = tokenizer.convert_ids_to_tokens(encoded_ids)
print(f"Original: {chinese_text}")
print(f"Encoded: {tokens}")
print(f"IDs: {encoded_ids}")
```

Token string segmentation results can look different from the original text. This result is not an encoding error. The **vocabulary** of the LLM has <ins>too little coverage of certain characters or subwords</ins> from training. For example, the BPE training was too short. The model then cannot produce the matching tokens, and the readable form looks like "garbled text." More training corpus volume or enough BPE training gives a more complete token mapping vocabulary. This step resolves the issue, and Chinese, English, emoji, and other characters all encode and decode with accuracy. The solution is to train BPE:

**DeepSeek's regularization processing + BPE training example output analysis:**
Input: `注意力机制是AI的核心技术。 🚀 🚀`
Output: The pipeline turns text into minimal semantic units (tokens) with the preset tokenization algorithm. It also builds deterministic mappings to globally unique numeric IDs and underlying encodings. Identical characters (spaces, the specific emoji 🚀) point to consistent IDs and encoding sequences through the whole text. This step keeps feature representation stable.

From the code execution results, the `token ↔ id` mapping of the tokenizer describes only the content of the token. It holds no position information about the place of the token in the sentence. BPE and other statistics or probability-based tokenization algorithms use co-occurrence frequency or probability distribution in the corpus as their base. They decide how to merge common characters, bytes, or substrings into longer, higher-frequency tokens. These algorithms do not understand sentence semantics. They are pure statistical modules. They segment and merge character sequences through frequency or probability principles. From this work, they give the model (LLM) stable and compact discrete input units.

> **Why does DeepSeek use Latin-1 encoding/decoding?**
>
> In the tokenization pipeline of DeepSeek, the final processed output is digital tokens. But during the BPE tokenizer training phase, the operations need "characters." Suppose that the code used UTF-8 encoding/decoding directly. Then multi-byte characters such as Chinese characters or emoji, when split into single bytes, become incomplete sequences. Python then errors or substitutes, and information is lost. Latin-1 is single-byte encoding that maps each byte (0-255) to a Unicode character in a mechanical way. Any byte sequence then stays complete and reversible. BPE or other subword algorithms can then treat bytes as characters for merging without data loss. In short, the tokenizer uses Latin-1 to treat raw bytes as characters safely. This step keeps the encoder-stage information complete.

### 2.3.3 Quick Hands-on with DeepSeek Tokenizer

<div align="center">
   <img width="1788" height="1077" alt="DeepSeek tokenizer" src="/images/chapter2/chapter2-att-7e7b40df-e9c0-43ed-896a-40679a8046c8.png" />
   <p>Figure 2.5 DeepSeek Tokenizer visualization</p>
</div>

Input text: `你好 , hello,  world !  🌏 ！`

> This [DeepSeek tokenizer visualization](https://tiktokenizer.vercel.app/?model=deepseek-ai%2FDeepSeek-R1) shows the matching token ID mapping in the last column on the right. Spaces are separate tokens. At different positions, their ID values are all 223.

---

## 2.4 Summary

This chapter covered the basic principles of tokenizers and their training processes. It also introduced the tokenizer of the DeepSeek Coder model and its use in Chinese text processing.

BPE-based tokenizers are widely used in early LLMs and in some current LLMs. The core reason is this. The method is mainly a frequency-driven greedy merging strategy. It is simple to implement and train with efficiency.

> But BPE is not the only choice. Methods such as WordPiece, Unigram, and SentencePiece also appear in different models. They only have different modeling assumptions and optimization objectives.

The tokenizer serves as the input-output interface of the LLM, the bridge between the model and external text. **Its core role is the conversion of continuous natural language text into discrete token sequences. It maps these tokens to matching integer IDs. The Transformer and other model architectures then use them as input.** Inside the model, these discrete tokens map further to vectors (embeddings). They go through multi-layer computation to form context-dependent hidden state representations. These representations are the base for the prediction and generalization work of the model.

---

## 2.5 Reflection Questions

**Basic questions:**

1. What are the differences between the four tokenization algorithms, BPE, WordPiece, Unigram, and SentencePiece? Why do some current LLM tokenizers use BPE-based implementations?

2. How do you measure "a good tokenizer"? What is the trade-off between compression efficiency and semantic consistency?

3. How does the tokenizer change the actual final performance of an LLM?

**Advanced questions:**

1. Research shows that visual features can improve LLM understanding, but not for all language tasks. Can we seek a dynamic "balance point" between visual representations and discrete tokens? The idea gives both representation types to the model. It also draws on MoE ideas to design a lightweight dynamic router. The model then selects or fuses the most suitable embedding method across different tasks or text segments on its own. This ability improves cross-scenario adaptation capability by a wide margin.

> The discreteness of text tokens limits expressive capacity. Visual tokens can give high-density continuous compressed representations, but they do not suit all language scenarios. So an MoE-style multi-representation mechanism is worth a look. The model then dynamically selects text, visual, or hybrid representations based on the task. This step gives richer representations that adapt to more scenarios.

2. Can we design an "adaptive tokenizer"? First train it on its own from the LLM during the training phase. Then combine it with the model through a special mechanism. The tokenizer then learns and optimizes token segmentation strategies during downstream tasks in a dynamic way.

> For instance, consider a feedback-driven dynamic vocabulary augmentation method. **The core is cross-model semantic representation distillation and transfer.** It does not use traditional output probability distillation. Instead, a teacher model extracts precise semantic vectors for new concepts from user feedback. A mapping adapter then projects this vector into the embedding space of the student model. This step gives an instant "patch" to the vocabulary matrix of the student. The student model then recognizes and processes new tokens in a zero-shot manner.

3. Can the tokenizer use micro-subword modules, meta-learning, or reinforcement learning methods? It can then discover the most suitable token segmentation approach from a small number of conversations or task samples. This ability reduces downstream task data dependency and improves model robustness and generalization.

> This approach is like semi-supervised learning. The tokenizer itself "learns how to learn." It can find more suitable token segmentation methods with only a small number of conversation samples. The language understanding of the model then becomes more efficient. New words or limited data are less likely to stump it.

---

## References
- [HuggingFace: Introduction to Four Tokenizer Algorithms](https://huggingface.co/learn/llm-course/en/chapter6/1)
- [BPE Algorithm (Sennrich et al., 2015)](https://arxiv.org/pdf/1508.07909)
- [CS336 Lecture 1 Course Materials](https://cs336.stanford.edu/)

## Appendix (Code Experiments)

### Appendix 1: NER-based Data Anonymization Example

This example uses Python to implement data anonymization based on Named Entity Recognition (NER):

*In simple terms, Named Entity Recognition is a fundamental task in Natural Language Processing (NLP). It acts like a "target scanner." It identifies and extracts meaningful entities from large amounts of unstructured text. Examples are person names, locations, organizations, and times.*

```python
# Initialize the NER pipeline
ner_pipeline = pipeline(
    "ner",
    model="ckiplab/bert-base-chinese-ner",
    grouped_entities=True  # Merge adjacent entity segments of the same type, e.g., "重" and "庆" merged into "重庆"
)

def ner_mask(text: str) -> str:
    """
    Semantic-level anonymization using deep learning models (person names and locations)
    """
    entities = ner_pipeline(text)
    spans = []
    
    # Extract entities and their positions identified by the model
    for ent in entities:
        label = ent["entity_group"]
        start = ent["start"]
        end = ent["end"]

        # Map entity types to anonymization placeholders
        if label == "PER":  # Person name
            spans.append((start, end, "[NAME]"))
        elif label == "LOC":  # Location/Address
            spans.append((start, end, "[PLACE]"))

    # Sort logic: by start position ascending; if same start, by length descending (prioritize longer entities)
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    # Resolve conflicts: remove overlapping or contained entity intervals
    filtered_spans = []
    last_end = -1
    for start, end, tag in spans:
        if start >= last_end:  # Only keep if the current entity starts after the previous entity ends
            filtered_spans.append((start, end, tag))
            last_end = end

    # Reconstruct text based on filtered intervals
    result = []
    last_idx = 0
    for start, end, tag in filtered_spans:
        result.append(text[last_idx:start]) # Append non-sensitive parts
        result.append(tag)                  # Append placeholder
        last_idx = end
    result.append(text[last_idx:])          # Append remaining text

    return "".join(result)


# 2. Anonymization pipeline architecture design
class DesensitizationPipeline:
    """
    Anonymization task manager: allows adding multiple processing steps in order
    """
    def __init__(self):
        self.steps: List[Callable[[str], str]] = []

    def add_step(self, func: Callable[[str], str]):
        """Add a processing step (e.g., regex replacement, NER replacement, etc.)"""
        self.steps.append(func)

    def run(self, text: str) -> str:
        """Execute all anonymization steps in order"""
        for step in self.steps:
            text = step(text)
        return text

# 3. Specific processing step implementations
def normalize_text(text: str) -> str:
    """Text preprocessing: strip leading/trailing whitespace"""
    return text.strip()

# High-certainty rules (strong features: phone numbers, emails)
def mask_phone(text: str) -> str:
    """Regex match 11-digit Chinese phone numbers"""
    return re.sub(r'1[3-9]\d{9}', '[PHONE]', text)

def mask_email(text: str) -> str:
    """Regex match common email formats"""
    return re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '[EMAIL]', text)

# Medium-certainty rules (keyword context-based)
def mask_address(text: str) -> str:
    """Address matching guided by keywords such as "居住于" (residing at)"""
    return re.sub(
        r'(居住于|现居住于|现居于|地址)([一-龥A-Za-z0-9]+)',
        r'\1[PLACE]',
        text
    )

# Low-certainty rules (simple fallback based on syntactic structure)
def mask_name(text: str) -> str:
    """
    Fallback strategy: match "某某某的" structure appearing at sentence start or after punctuation
    Note: prone to false positives, typically placed after NER step as a supplement
    """
    return re.sub(
        r'(?:(?<=^)|(?<=[，。！？]))([一-龥]{2,3})(的)',
        r'[NAME]\2',
        text
    )

def clean_punctuation(text: str) -> str:
    """Post-processing step: normalize punctuation as needed"""
    return text
```

[Complete Data Anonymization Code](https://github.com/datawhalechina/diy-llm/blob/main/docs/en/chapter2/de_identified_data_processing.py)  

### Appendix 2: Unicode-based Segmentation

```python
import unicodedata

def get_char_category(ch: str) -> str:
    # Get the Unicode standard category (e.g., 'Lu' for uppercase letters, 'Po' for other punctuation)
    cat = unicodedata.category(ch)

    # Determine if character is Chinese (common basic CJK range)
    if '一' <= ch <= '鿿':
        return "CJK"
    
    # Determine if character is a digit
    if ch.isdigit():
        return "DIGIT"
    
    # Determine if character is an English letter (or letter from other languages)
    if ch.isalpha():
        return "ALPHA"

    # Determine if character is punctuation (Unicode categories starting with 'P' are all punctuation)
    if cat.startswith("P"):
        return "PUNCT"

    # Other characters (emoji, spaces, control characters, etc.) are unified as OTHER
    return "OTHER"


def segment_by_unicode_category(text: str):
    if not text:
        return []
    segments = []
    # Initialize buffer with the first character
    buffer = [text[0]]
    # Get the first character's category as the initial reference
    prev_type = get_char_category(text[0])

    # Phase 1: Linear scan through text, segmenting by category
    for ch in text[1:]:
        curr_type = get_char_category(ch)

        # If current character category matches previous, add to buffer for merging
        if curr_type == prev_type:
            buffer.append(ch)
        else:
            # Category changed — store buffered content as one segment in result list
            segments.append(("".join(buffer), prev_type))
            # Reset buffer, start recording new category characters
            buffer = [ch]
            prev_type = curr_type

    # Process the last segment remaining in the buffer
    segments.append(("".join(buffer), prev_type))

    # Phase 2: Extract the segmented string content
    tokens = [seg for seg, _ in segments]
    return tokens

# Test run
if __name__ == "__main__":
    # Test string contains: English, emoji, Chinese punctuation, Chinese, digits, English punctuation
    s = "Hello👋👋，Datawhale成立于2018年！！！"
    result = segment_by_unicode_category(s)
    print("Original text:", s)
    print("Segmentation result:", result)
```

### Appendix 3: Character Tokenizer

```python
# Character Tokenizer
class CharacterTokenizer:
    def __init__(self):
        pass  # No extra parameters needed, directly use ord and chr

    def encode(self, text):
        """
        Encode string as list of character indices (Unicode code points)
        """
        return [ord(ch) for ch in text]

    def decode(self, indices):
        """
        Decode list of indices back to string
        """
        return ''.join([chr(i) for i in indices])

# Test code
if __name__ == "__main__":
    tokenizer = CharacterTokenizer()
    string = "hi，很好的，terrific！🐋"  # Test string

    # Encode
    indices = tokenizer.encode(string)
    print("Encoded IDs:", indices)

    # Decode
    reconstructed_string = tokenizer.decode(indices)
    print("Decoded:", reconstructed_string)

    # Verify reversibility
    assert string == reconstructed_string, "Character encoding and decoding inconsistent!"

    # Calculate vocabulary size (max Unicode code point + 1)
    vocabulary_size = max(indices) + 1
    print("Vocabulary size (upper bound):", vocabulary_size)

    # Simple compression ratio calculation
    def get_compression_ratio(text, indices):
        # Compression ratio = original string byte count / encoded index byte count
        import sys
        original_bytes = len(text.encode('utf-8'))
        encoded_bytes = len(indices) * 4  # Assume each Unicode code point stored in 4 bytes
        return original_bytes / encoded_bytes

    compression_ratio = get_compression_ratio(string, indices)
    print("Compression ratio:", compression_ratio)
```

### Appendix 4: BPE, Character-level, and Byte-level Tokenizer Comparison

```python
# Byte-level Tokenizer
from collections import Counter
class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 256

    def encode(self, text: str):
        return list(text.encode("utf-8"))

    def decode(self, indices):
        return bytes(indices).decode("utf-8")

# Character-level Tokenizer
class CharTokenizer:
    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}

    def encode(self, text: str):
        tokens = []
        for ch in text:
            if ch not in self.vocab:
                idx = len(self.vocab)
                self.vocab[ch] = idx
                self.inverse_vocab[idx] = ch
            tokens.append(self.vocab[ch])
        return tokens

    def decode(self, indices):
        return "".join(self.inverse_vocab[i] for i in indices)

# Calculate compression ratio (bytes/token)
def get_compression_ratio(text: str, token_len: int):
    input_byte_len = len(text.encode("utf-8"))
    return input_byte_len / token_len if token_len > 0 else 1


# Simple BPE Tokenizer
class BPETokenizer:
    def __init__(self, num_merges):
        self.num_merges = num_merges
        self.merges = {}  # {(a,b): new_token_id}
        self.vocab_size = 256  # Start from bytes

    def get_stats(self, tokens):
        pairs = Counter()
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i+1])] += 1
        return pairs

    def merge_tokens(self, tokens, pair, new_token):
        i = 0
        new_tokens = []
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair:
                new_tokens.append(new_token)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens
```

[BPE, Character-level, Byte-level Tokenizer Comparison](https://github.com/datawhalechina/diy-llm/blob/main/docs/en/chapter2/BPE_character_byte_level_word_segmentation_Comparison.py)

### Appendix 5: Word-level Tokenizer

```python
import regex

# Classic regex used in DeepSeek tokenizer (simplified version)
TOKENIZER_REGEX =  r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"

# Compression ratio calculation
def get_compression_ratio(text: str, segments):
    byte_len = len(text.encode("utf-8"))
    token_count = len(segments)
    return byte_len / token_count if token_count > 0 else 1


# Word-level Tokenizer implementation
class WordTokenizer:
    def __init__(self, pattern=r"\w+|."):
        """
        pattern: regex (default basic version: groups consecutive alphanumeric characters into one word)
        """
        self.pattern = pattern
        self.word2id = {}
        self.id2word = {}

    def build_vocab(self, texts):
        """
        Build vocabulary from a list of training texts
        """
        vocab = set()
        for text in texts:
            segments = regex.findall(self.pattern, text)
            vocab.update(segments)

        vocab = sorted(vocab)
        self.word2id = {w: i for i, w in enumerate(vocab)}
        self.id2word = {i: w for w, i in self.word2id.items()}

    def encode(self, text):
        """
        Text → string segments → token ID list
        Out-of-vocabulary words: UNK = -1
        """
        segments = regex.findall(self.pattern, text)
        return [self.word2id.get(seg, -1) for seg in segments], segments

    def decode(self, ids):
        """
        Token IDs → original segments → concatenated string
        """
        return "".join(self.id2word.get(i, "<UNK>") for i in ids)

# Test
if __name__ == "__main__":

    string = "It's so supercalifragilisticexpialidocious!👋👋"
    print("Original string:", string)

    # Use basic regex tokenization (split by whitespace and punctuation)
    basic_segments = regex.findall(r"\w+|.", string)
    print("Basic regex tokenization result:")
    print(basic_segments)

    # Use DeepSeek-style regex
    segments = regex.findall(TOKENIZER_REGEX, string)
    print(f"DeepSeek-style tokenization result: {segments}")

    # Build vocabulary
    tokenizer = WordTokenizer(pattern=TOKENIZER_REGEX)
    tokenizer.build_vocab([string])

    print("Vocabulary size:", len(tokenizer.word2id))

    # Encode
    ids, segs = tokenizer.encode(string)
    print(f"Encoded token IDs: {ids}")

    # Byte sequence
    byte_tokens = [b for b in string.encode("utf-8")]
    print(f"UTF-8 byte sequence: {byte_tokens}")

    print(f"Encoded segments: {segs}")

    # Decode
    decoded = tokenizer.decode(ids)
    print("Decoded result:", decoded)

    # Compression ratio
    ratio = get_compression_ratio(string, segs)
    print("Compression ratio:", ratio)
```

### Appendix 6: Simple BPE Training Demo

```python
import regex
from collections import Counter

# DeepSeek-style regex
DEEPSEEK_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"

# Use grapheme clusters to keep emoji from being split
def split_graphemes(token):
    return tuple(regex.findall(r'\X', token))

# BPE training function
def train_bpe(texts, num_merges=50):
    """
    texts: list of texts (used for BPE training)
    num_merges: number of BPE iterative merges
    """
    # 1. Build initial vocabulary (character-level + </w> end-of-word marker)
    vocab = Counter()
    for text in texts:
        tokens = regex.findall(DEEPSEEK_REGEX, text)
        for token in tokens:
            chars = split_graphemes(token) + ('</w>',)
            vocab[chars] += 1
    merges = []
    for _ in range(num_merges):
        # Count adjacent pair frequencies
        pairs = Counter()
        for word, freq in vocab.items():
            for i in range(len(word)-1):
                pairs[(word[i], word[i+1])] += freq
        if not pairs:
            break

        # Find the most common pair
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)

        # Merge this pair across the entire vocabulary
        new_vocab = {}
        for word, freq in vocab.items():
            w = []
            i = 0
            while i < len(word):
                if i < len(word)-1 and (word[i], word[i+1]) == best_pair:
                    w.append(word[i]+word[i+1])
                    i += 2
                else:
                    w.append(word[i])
                    i += 1
            new_vocab[tuple(w)] = freq
        vocab = new_vocab
    return merges, vocab

# BPE Tokenizer class
class BPETokenizer:
    def __init__(self, merges):
        self.merges = merges

    def encode_word(self, token):
        # Initial split into characters + </w>
        word = list(split_graphemes(token)) + ['</w>']
        # Apply merges in order
        for pair in self.merges:
            i = 0
            new_word = []
            while i < len(word):
                if i < len(word)-1 and (word[i], word[i+1]) == pair:
                    new_word.append(word[i]+word[i+1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text):
        tokens = regex.findall(DEEPSEEK_REGEX, text)
        bpe_tokens = []
        for t in tokens:
            bpe_tokens.extend(self.encode_word(t))
        return bpe_tokens

    def decode(self, tokens):
        # Concatenate tokens and remove trailing </w>
        text = ''.join(tokens).replace('</w>', '')
        return text

# Test
if __name__ == "__main__":
    train_texts = ["这只猫🐈很可爱", "the quick brown fox jumps over the lazy 🐕‍🦺"]
    merges, vocab = train_bpe(train_texts, num_merges=20)
    print("BPE merges:", merges)
    tokenizer = BPETokenizer(merges)
    test_text = "敏捷的棕色狐狸🦊"
    encoded = tokenizer.encode(test_text)
    print("Encoded:", encoded)
    decoded = tokenizer.decode(encoded)
    print("Decoded:", decoded)
```

### Appendix 7: DeepSeek-style Tokenizer Simplified Implementation

```python
"""
DeepSeek-V3 Tokenizer Simplified Implementation Example
(Core components: byte-level BPE + DeepSeek-style regex pre-tokenization)
"""
import regex as re
from collections import Counter
from typing import List, Tuple, Dict, Iterable
import json
import base64


# Configuration: DeepSeek regex pattern (pre-tokenization)
# \p{L}+   consecutive letters (Chinese, English, all Unicode letters)
# \p{N}+   consecutive digits
# [^\p{L}\p{N}\s]+  non-letter-digit-whitespace characters (e.g., punctuation, emoji)
# \s+      consecutive whitespace
DEEPSEEK_REGEX = r"\p{L}+|\p{N}+|[^\p{L}\p{N}\s]+|\s+"


# Basic functions: pre-tokenization and byte processing
def pretokenize(text:str):
    """Pre-tokenize using DeepSeek-style regex"""
    return re.findall(DEEPSEEK_REGEX, text)

def bytes2tokens(b:bytes):
    """
    Convert UTF-8 byte sequence to latin1-representable token list.
    Each byte 0-255 can be mapped to a character by latin1.
    """
    return [bytes([x]).decode('latin1') for x in b]

def tokens2bytes(tokens):
    """Convert latin1 token list back to raw bytes"""
    return b''.join([t.encode('latin1') for t in tokens])


# BPE training functions
def build_corpus(texts):
    """
    Build byte-level corpus.
    Steps: pre-tokenize → UTF-8 encode → decompose to single bytes → initial token sequence.
    """
    corpus = []
    for text in texts:
        for chunk in pretokenize(text):
            corpus.append(bytes2tokens(chunk.encode('utf-8')))
    return corpus

def pair_freq(corpus: List[List[str]]):
    """Count the frequency of adjacent token pairs across all token sequences"""
    pairs = Counter()
    for word in corpus:
        for i in range(len(word)-1):
            pairs[(word[i], word[i+1])] += 1
    return pairs

def merge_pair(word: List[str], pair: Tuple[str,str]):
    """Merge a specified token pair into a single token"""
    a, b = pair
    merged = []
    i = 0
    while i < len(word):
        if i < len(word)-1 and word[i]==a and word[i+1]==b:
            merged.append(a+b)   # Merge into one new token
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return merged

def train_bpe(texts: Iterable[str], vocab_size: int=5000, num_merges: int=None) -> Tuple[List[Tuple[str,str]], List[str]]:
    """
    Train byte-level BPE
    """
    corpus = build_corpus(texts)
    base_tokens = [bytes([i]).decode('latin1') for i in range(256)]
    merges: List[Tuple[str,str]] = []
    merged_set = set()
    cur_vocab_size = 256

    # If merge count not specified, derive from target vocab size
    merge_steps = num_merges or (vocab_size - 256)

    for _ in range(merge_steps):
        pfreq = pair_freq(corpus)
        if not pfreq:
            break

        # Find the highest-frequency pair
        best_pair, _ = pfreq.most_common(1)[0]

        if cur_vocab_size + 1 > vocab_size:
            break

        merges.append(best_pair)

        # Apply merge replacement across the entire corpus
        corpus = [merge_pair(word, best_pair) for word in corpus]

        # Record the new token in the vocabulary
        merged_set.add(best_pair[0]+best_pair[1])
        cur_vocab_size += 1

    # Append special tokens
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]

    # vocab = special tokens + 256 byte tokens + BPE-merged new tokens
    vocab_tokens = special_tokens + base_tokens + sorted(merged_set)

    return merges, vocab_tokens



# Tokenizer class
class DeepSeekV3Tokenizer:
    def __init__(self, merges: List[Tuple[str,str]], vocab_tokens: List[str]):
        self.merges = merges
        self.vocab_tokens = vocab_tokens

        # token ↔ id mapping
        self.token2id = {tok:i for i, tok in enumerate(vocab_tokens)}
        self.id2token = {i:tok for tok,i in self.token2id.items()}

        # merges pair → sorted index
        self.ranks = {pair:i for i,pair in enumerate(merges)}

        # Special tokens
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

    def encode_chunk(self, chunk: str) -> List[str]:
        """
        BPE-encode one pre-tokenized chunk:
        - Convert to byte tokens
        - Apply merges progressively
        - Handle OOV: split unknown token back to bytes or mark as <unk>
        """
        tokens = bytes2tokens(chunk.encode('utf-8'))

        # Apply BPE merge rules
        for pair in self.merges:
            new_tokens = []
            i = 0
            a,b = pair
            while i < len(tokens):
                if i<len(tokens)-1 and tokens[i]==a and tokens[i+1]==b:
                    new_tokens.append(a+b)
                    i+=2
                else:
                    new_tokens.append(tokens[i])
                    i+=1
            tokens = new_tokens

        # OOV token fallback: split back to bytes
        out = []
        for t in tokens:
            if t in self.token2id:
                out.append(t)
            else:
                # Split into byte tokens; if a byte token is also not in vocab → <unk>
                out.extend([ch if ch in self.token2id else self.unk_token for ch in t])
        return out

    def encode(self, text: str, add_bos=False, add_eos=False, print_chunks=False):
        """
        Encode full text:
        - Pre-tokenize first
        - Then encode chunk by chunk
        - Optionally print intermediate process
        """
        ids = []

        if add_bos:
            ids.append(self.token2id[self.bos_token])
            if print_chunks: print(f"[Special] <bos> -> {self.token2id[self.bos_token]}")

        for chunk in pretokenize(text):
            toks = self.encode_chunk(chunk)
            chunk_ids = [self.token2id.get(t, self.token2id[self.unk_token]) for t in toks]

            if print_chunks:
                readable = []
                for t in toks:
                    try:
                        # Attempt to recover UTF-8
                        r = tokens2bytes([t]).decode('utf-8', errors='ignore')
                        readable.append(r if r else t.encode('latin1').hex())
                    except:
                        readable.append(t.encode('latin1').hex())

                print(f"[Chunk] \"{chunk}\" -> {readable} -> IDs: {chunk_ids}")

            ids.extend(chunk_ids)

        if add_eos:
            ids.append(self.token2id[self.eos_token])
            if print_chunks: print(f"[Special] <eos> -> {self.token2id[self.eos_token]}")
        return ids

    def decode(self, ids: Iterable[int]):
        """
        Restore ID sequence to UTF-8 text
        """
        byte_seq = bytearray()
        for i in ids:
            tok = self.id2token.get(i, self.unk_token)
            if tok in {self.pad_token, self.bos_token, self.eos_token}:
                continue
            byte_seq.extend(tokens2bytes(list(tok)))
        return byte_seq.decode('utf-8', errors='replace')

    def save(self, vocab_path: str, merges_path: str):
        # Save vocab (token2id)
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=2)

        # Save merges: each token as base64
        merges_b64 = []
        for a, b in self.merges:
            a_bytes = a.encode('latin1')
            b_bytes = b.encode('latin1')
            merges_b64.append((
                base64.b64encode(a_bytes).decode('ascii'),
                base64.b64encode(b_bytes).decode('ascii')
            ))

        with open(merges_path, 'w', encoding='utf-8') as f:
            json.dump(merges_b64, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, vocab_path: str, merges_path: str):
        # Load vocab
        with open(vocab_path, 'r', encoding='utf-8') as f:
            token2id = json.load(f)
        vocab_tokens = [None] * (max(token2id.values()) + 1)
        for tok, idx in token2id.items():
            vocab_tokens[idx] = tok

        # Load merges (base64 → bytes → latin1)
        with open(merges_path, 'r', encoding='utf-8') as f:
            merges_b64 = json.load(f)

        merges = []
        for a_b64, b_b64 in merges_b64:
            a = base64.b64decode(a_b64).decode('latin1')
            b = base64.b64decode(b_b64).decode('latin1')
            merges.append((a, b))
        return cls(merges, vocab_tokens)


# Training function
def train_tokenizer(texts, vocab_size=5000, num_merges=None):
    merges, vocab_tokens = train_bpe(texts, vocab_size=vocab_size, num_merges=num_merges)
    return DeepSeekV3Tokenizer(merges, vocab_tokens)

# Example
if __name__ == "__main__":
    texts = [
        "Transformer是AI的核心技术。",
        "DeepSeek分词器支持中文、英文、emoji等多语言。",
        "Hello, 世界! 🌍🚀",
    ]

    print("Training Tokenizer (vocab_size=1024)")
    tokenizer = train_tokenizer(texts, vocab_size=1024)
    print(f"Training complete, vocabulary size: {len(tokenizer.vocab_tokens)}")
    print("-"*50)

    txt = "注意力机制是AI的核心技术。 🚀 🚀"
    print(f"Encoding text: {txt}")
    ids = tokenizer.encode(txt, add_bos=True, add_eos=True, print_chunks=True)

    print("-"*50)
    print("Token IDs:", ids)
    decoded = tokenizer.decode(ids)
    print("Decoded result:", decoded)
    print("Reversible:", decoded == txt)
```

*Finally, sincere thanks to every contributor who provided valuable feedback~ Your input makes this tutorial better! 🤝🤝*

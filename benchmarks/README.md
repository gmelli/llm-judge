# LLM-as-Judge Benchmark Demonstrations

## Top 10 Benchmarks for Demonstrating LLM-as-Judge Value

Based on extensive research, these benchmarks offer the best combination of:
- Established ROUGE/BLEU baselines for comparison
- Known semantic gaps where traditional metrics fail
- Real-world relevance and wide adoption
- Open source availability

### 1. **SummEval** ⭐ BEST FOR DEMONSTRATION
- **Why**: Purpose-built for evaluation with human ratings across consistency, coherence, fluency, and relevance
- **Size**: Built on CNN/DailyMail with expert annotations
- **Key Value**: Direct comparison between ROUGE scores and human judgments
- **LLM-as-Judge Advantage**: Can correlate with human ratings better than ROUGE

### 2. **QAGS (Question Answering for Grammar and Summarization)**
- **Why**: Specifically designed for hallucination detection
- **Size**: 235K examples
- **Key Value**: Tests factual consistency between summaries and sources
- **LLM-as-Judge Advantage**: Catches hallucinations that ROUGE completely misses

### 3. **XSum (Extreme Summarization)**
- **Why**: Highly abstractive, single-sentence summaries
- **Size**: 227K BBC articles
- **Key Value**: ROUGE fails on abstractive summaries
- **LLM-as-Judge Advantage**: Recognizes semantic equivalence in paraphrasing

### 4. **Reddit TIFU**
- **Why**: Real user-generated TL;DRs with weak lead bias
- **Size**: 122K posts
- **Key Value**: Informal language that challenges traditional metrics
- **LLM-as-Judge Advantage**: Handles conversational tone and creative summaries

### 5. **MultiNews**
- **Why**: Multi-document summarization requiring synthesis
- **Size**: 56K articles from multiple sources
- **Key Value**: Cross-document consistency checking
- **LLM-as-Judge Advantage**: Evaluates information integration quality

### 6. **WebNLG**
- **Why**: Data-to-text generation from RDF triples
- **Size**: 25K examples across 15 domains
- **Key Value**: Factual accuracy from structured data
- **LLM-as-Judge Advantage**: Verifies faithful representation of input data

### 7. **SAMSum**
- **Why**: Dialogue summarization with conversational flow
- **Size**: 16K human-written summaries
- **Key Value**: Informal language and discourse structure
- **LLM-as-Judge Advantage**: Evaluates conversational coherence

### 8. **CommonGen**
- **Why**: Creative text generation from concept sets
- **Size**: 67K examples
- **Key Value**: Requires commonsense reasoning
- **LLM-as-Judge Advantage**: Assesses creativity while maintaining coherence

### 9. **CNN/DailyMail**
- **Why**: Most widely-used benchmark with extensive baselines
- **Size**: 300K+ articles
- **Key Value**: Industry standard but known issues with "highlights"
- **LLM-as-Judge Advantage**: Identifies extractive bias and clickbait issues

### 10. **WMT Translation Datasets (2022)**
- **Why**: Recent findings show BLEU poorly correlates with human ratings
- **Size**: Varies by language pair
- **Key Value**: Translation quality beyond n-gram matching
- **LLM-as-Judge Advantage**: Semantic preservation across languages

## Key Findings from Research

### Where Traditional Metrics Fail

1. **Hallucination Blindness**: ROUGE/BLEU can't detect fabricated facts
2. **Paraphrase Penalty**: Low scores for semantically equivalent rewording
3. **Coherence Ignorance**: No assessment of logical flow or discourse
4. **Extractive Bias**: Favor copy-paste over genuine understanding

### LLM-as-Judge Advantages

Research shows LLM-as-Judge (especially GPT-4 based):
- **Exceeds inter-annotator agreement** in many cases
- **Correlates better with human judgments** than lexical metrics
- **Provides explanatory feedback** for improvement
- **Handles domain-specific evaluation** with proper prompting

## Quick Start: Running Benchmarks

```bash
# Install dependencies
pip install "llm-judge[providers] @ git+https://github.com/gmelli/llm-judge" datasets rouge-score nltk scipy

# Run benchmark evaluation
python run_benchmarks.py --dataset cnn_dailymail --provider openai --model gpt-6-luna --samples 100
```

The script prints the ROUGE and BLEU scores, the judge's scores, and the estimated cost of the run.

Without one of these packages, the script stops before it evaluates anything.

With `--dataset summeval`, it judges one machine-written summary for each article, from a different system each time. ROUGE and BLEU compare that summary with all the human ones. For the other datasets, it does not load summaries written by a model yet. It judges each reference summary with ` [Generated]` appended, so the scores say nothing about a model. To judge real summaries, load them in `load_benchmark_data()`.

`--all` runs `summeval`, `xsum` and `qags`. On 2026-12-25, `reddit_tifu` and `multinews` were on Hugging Face only as loading scripts, which `datasets` 4 and later refuses, and `samsum` was not available.

We have not measured how well the judge or ROUGE agrees with human ratings.

## Research Citations

The benchmark selection is based on findings from:
- WMT22 showing "neural metrics significantly outperform BLEU"
- SummEval demonstrating need for multi-dimensional evaluation
- QAGS highlighting hallucination as critical issue
- Multiple studies showing GPT-4 exceeding human agreement

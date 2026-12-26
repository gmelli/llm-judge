# NLG Validation: LLM-as-Judge vs Traditional Metrics

## Why LLM-as-Judge Matters for NLG Evaluation

Traditional NLG metrics like ROUGE and BLEU have well-known limitations:
- **ROUGE**: Only measures n-gram overlap, misses semantic equivalence
- **BLEU**: Designed for machine translation, poor for abstractive tasks
- **Both**: Can't detect hallucinations, coherence issues, or factual errors

LLM-as-Judge provides complementary value by evaluating:
1. **Factual Consistency**: Detects hallucinations that ROUGE misses
2. **Coherence**: Evaluates logical flow and discourse structure
3. **Semantic Quality**: Recognizes good paraphrasing with low n-gram overlap
4. **Relevance**: Assesses information salience and completeness

## Comparison with ROUGE/BLEU

### Where LLM-as-Judge Excels

| Scenario | ROUGE/BLEU | LLM-as-Judge | Example |
|----------|------------|--------------|---------|
| Hallucination Detection | ❌ High score despite errors | ✅ Catches fabricated facts | "Apple revenue was $123B" → "...CEO announced new car" |
| Paraphrase Quality | ❌ Low score for good paraphrase | ✅ Recognizes semantic equivalence | Different words, same meaning |
| Coherence Issues | ❌ Can't evaluate flow | ✅ Detects fragmented text | "AI features. Company has. Products." |
| Factual Accuracy | ❌ Only surface overlap | ✅ Verifies against source | Checks if facts match source |

### Reading Both Scores

ROUGE and LLM-as-Judge measure different aspects:

- **High ROUGE + Low LLM Score**: Often indicates hallucination or coherence issues
- **Low ROUGE + High LLM Score**: Usually good abstractive summarization
- **Both High**: Genuinely good summaries
- **Both Low**: Poor quality outputs

## Value Proposition

### For Researchers
- **More Complete Evaluation**: Combine n-gram metrics with semantic understanding
- **Identify Model Weaknesses**: Find where models hallucinate or lose coherence
- **Better Model Selection**: Choose models that excel at both surface and semantic quality

### For Production Systems
- **Safety**: Catch hallucinations before deployment
- **Quality Assurance**: Ensure outputs are coherent and factually accurate
- **User Trust**: Validate that generated content is reliable

### Cost-Benefit Analysis

The [validation](../validation/FINAL_VALIDATION_REPORT.md) measured this with Gemini 1.5 Flash on short synthetic texts:
- **Cost**: ~$0.0001 per evaluation
- **Speed**: 1-2 seconds per evaluation

That model has since been shut down, so a run today uses a different model. Longer texts cost more.

For 10,000 evaluations at that price:
- Traditional metrics only: Fast but miss semantic issues
- LLM-as-Judge only: $1, comprehensive but no n-gram baseline
- **Both (recommended)**: $1, complete picture of quality

## Running the Validation

Install what the scripts need, and run them in the `examples` folder of a clone of this repository:

```bash
pip install "llm-judge[providers] @ git+https://github.com/gmelli/llm-judge" scipy pandas rouge-score nltk datasets
```

### Quick Demo
```bash
# Compare the metrics on four built-in samples
python nlg_validation_study.py
```

This demo uses the mock provider. Its judge scores are simulated, so its correlations mean nothing.

### Real Dataset Evaluation
```bash
# Judge 50 CNN/DailyMail summaries for each of three models. Needs GOOGLE_API_KEY
python evaluate_summarization.py
```

The script reads the summaries of a model from `<model>_summaries.json` in the current folder, a list with one text per article. Without this file it judges the same fixed sentence for every article, and the report says nothing about the model.

### Custom Evaluation
```python
# In the root folder of the clone
from llm_judge import Judge
from examples.evaluate_summarization import SummarizationEvaluator

# Create evaluator
evaluator = SummarizationEvaluator()
judge = Judge(provider="gemini")

# Evaluate your model's output
quality_category = evaluator.create_summary_quality_category()
result = await judge.evaluate(
    f"Article: {article}\nSummary: {summary}",
    quality_category
)

print(f"Quality Score: {result.membership_score:.2f}")
print(f"Factual Accuracy: {result.property_scores['factual_accuracy']}")
print(f"Feedback: {result.feedback}")
```

## Research Opportunities

1. **Calibration Study**: How well do LLM-as-Judge scores correlate with human judgments?
2. **Cross-Model Agreement**: Do different LLM judges agree on quality assessments?
3. **Task-Specific Categories**: Optimal category definitions for different NLG tasks
4. **Efficiency Trade-offs**: When is LLM-as-Judge worth the computational cost?

## Conclusion

LLM-as-Judge doesn't replace ROUGE/BLEU but provides essential complementary evaluation:
- Use ROUGE/BLEU for quick surface-level assessment and consistency
- Add LLM-as-Judge for semantic quality, factual accuracy, and coherence
- Together, they provide a complete picture of NLG system performance

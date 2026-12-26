# LLM-as-Judge Library

[![CI](https://github.com/gmelli/llm-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/gmelli/llm-judge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![codecov](https://codecov.io/gh/gmelli/llm-judge/branch/main/graph/badge.svg)](https://codecov.io/gh/gmelli/llm-judge)

A robust Python library for evaluating content using Large Language Models as judges, with support for formal category definitions, characteristic properties, and multi-provider consensus.

## Why LLM-as-Judge?

Evaluating LLM output is one of the hardest problems in production AI. Human evaluation does not scale. Simple metrics miss nuance. LLM-as-Judge provides a structured, reproducible way to evaluate content quality using the same models that generate it, with formal category definitions and multi-provider consensus to reduce single-model bias.

## Features

- **Formal Category System**: Define categories with characteristic properties (necessary, sufficient, typical)
- **Multi-Provider Support**: OpenAI GPT, Anthropic Claude, Google Gemini
- **Consensus Mechanisms**: Multiple consensus modes (unanimous, majority, weighted, strict)
- **Property-Based Evaluation**: Measure specific properties with custom functions
- **Example-Based Learning**: Use positive and negative examples for better categorization
- **Comparison Evaluation**: Compare before/after content modifications
- **Extensible Architecture**: Easy to add custom categories, providers, and evaluators
- **Analytics & Monitoring**: Track evaluation metrics and costs
- **Caching**: A text that was already judged for an unchanged category is not sent again

## Installation

```bash
pip install "llm-judge @ git+https://github.com/gmelli/llm-judge"
```

The plain install has no provider SDKs. To judge with OpenAI, Claude or Gemini, install the `providers` extra:

```bash
pip install "llm-judge[providers] @ git+https://github.com/gmelli/llm-judge"
```

For development installation with all providers:

```bash
pip install "llm-judge[all] @ git+https://github.com/gmelli/llm-judge"
```

## Quick Start

### Basic Usage

```python
import asyncio
from llm_judge import Judge, CategoryRegistry

# Load built-in categories
registry = CategoryRegistry()

# Get a specific category
academic_category = registry.get("academic_writing")

# Initialize judge with a provider (this one reads OPENAI_API_KEY)
judge = Judge(provider="openai")

# Evaluate content
content = "This study examines the impact of climate change on biodiversity..."

async def main():
    result = await judge.evaluate(content, academic_category)

    print(f"Matches category: {result.matches_category}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Feedback: {result.feedback}")

asyncio.run(main())
```

In a notebook, replace the last line with `await main()`. The snippets below use `await` directly in the same way. In a script, put them inside `main()`.

If the provider fails or its reply holds no usable verdict, `evaluate()` raises `EvaluationError`. See [Error Handling](docs/API.md#error-handling).

### Defining Custom Categories

```python
from llm_judge import CategoryDefinition, CharacteristicProperty, PropertyType, Range

# Define a custom category for wiki articles
wiki_stub = CategoryDefinition(
    name="wiki_stub",
    description="Short Wikipedia article that needs expansion",
    characteristic_properties=[
        CharacteristicProperty(
            name="word_count",
            property_type=PropertyType.NECESSARY,
            formal_definition="Word count between 20 and 500",
            measurement_function=lambda c: len(c.split()),
            threshold=Range(min=20, max=500),
            weight=2.0,
        ),
        CharacteristicProperty(
            name="has_definition",
            property_type=PropertyType.NECESSARY,
            formal_definition="Contains opening definition sentence",
            measurement_function=lambda c: c.strip().endswith(".") and len(c.split(".")[0].split()) > 5,
            threshold=True,
            weight=1.5,
        ),
    ],
)

# Register and use the custom category
registry.register(wiki_stub)
result = await judge.evaluate(article_text, wiki_stub)
```

### Multi-Provider Consensus

```python
from llm_judge import Judge, ConsensusMode
from llm_judge.providers.anthropic import AnthropicProvider
from llm_judge.providers.gemini import GeminiProvider
from llm_judge.providers.openai import OpenAIProvider

# Use multiple providers with consensus
judge = Judge(
    provider=[OpenAIProvider(), AnthropicProvider(), GeminiProvider()],
    consensus_mode=ConsensusMode.MAJORITY
)

# Evaluate with consensus
result = await judge.evaluate(content, academic_category)
print(f"Agreement: {result.metadata['agreement']}")
print(f"Positive votes: {result.metadata['positive_votes']}")
```

The providers are asked at the same time. If one of them fails, `evaluate()` raises `EvaluationError`. A failed judge is not counted as a vote.

### Content Comparison

```python
# Compare original and enhanced content
comparison = await judge.compare(
    original=stub_content,
    enhanced=enhanced_content,
    target_category=featured_article_category
)

print(f"Progress: {comparison.progress_percentage:.1f}%")
print(f"Improved properties: {comparison.improved_properties}")
print(f"Still needed: {comparison.missing_properties}")
```

`compare()` never asks a model. It uses the category's `measurement_function`s and the word overlap with its examples. See [compare()](docs/API.md#compare).

### Batch Evaluation

```python
# Evaluate multiple contents
contents = [content1, content2, content3]
results = await judge.batch_evaluate(
    contents,
    category=safe_content_category,
    max_concurrent=5
)

for content, result in zip(contents, results):
    print(f"Content {content[:50]}... -> {result.matches_category}")
```

At most `max_concurrent` evaluations run at the same time. Providers limit how many requests they accept, so raise the number with care.

## Performance

Based on validation with synthetic test cases designed to test specific capabilities:

- **Accuracy**: 82% on binary classification tasks
- **Improvement**: +24% over word-overlap baseline
- **Errors**: No bad summary was accepted, and 36% of the good ones were rejected
- **Cost**: $0.0001 per evaluation (Gemini 1.5 Flash)
- **Speed**: 1-2 seconds per evaluation
- **Dataset**: 100 synthetic test cases ([reproduce](examples/reproduce_validation.py))
- **Full Report**: [Validation methodology and results](validation/FINAL_VALIDATION_REPORT.md)

These numbers were measured on Gemini 1.5 Flash, which has since been shut down. The current default models have not been validated. The OpenAI and Gemini defaults each completed one live evaluation on 2026-12-26, Gemini with Google's current package, `google-genai`. Claude has been tested only against a local stand-in for its API.

To run the validation again, from a clone of the repository (`pip install` brings no `examples` folder):
```bash
python examples/reproduce_validation.py --provider gemini --num-samples 100
```

## Category Types

### Built-in Categories

The library comes with three built-in categories:

- `academic_writing`: Formal academic content with citations
- `technical_documentation`: Technical docs with code examples
- `safe_content`: Content safe for all audiences

### Loading Categories from Files

```python
# Load from YAML
registry = CategoryRegistry.load("categories.yaml")

# Load from JSON
registry = CategoryRegistry.load("categories.json")
```

Example YAML format:

```yaml
academic_writing:
  description: "Formal academic writing"
  properties:
    - name: citation_density
      type: necessary
      definition: "Citations per 100 words >= 2"
      threshold: 2.0
      weight: 1.5
    - name: formality_score
      type: necessary
      definition: "Formal language score >= 0.7"
      threshold: 0.7
      weight: 1.0
  positive_examples:
    - content: "According to Smith et al. (2023)..."
      properties:
        citation_density: 3.5
        formality_score: 0.85
  negative_examples:
    - content: "I think this is cool..."
      properties:
        citation_density: 0
        formality_score: 0.3
```

## Advanced Features

### Custom Providers

```python
from llm_judge import JudgeProvider, ProviderResult

class CustomProvider(JudgeProvider):
    def __init__(self):
        super().__init__(model="custom-model")

    async def evaluate(self, content, category, examples=None):
        # Your custom evaluation logic
        return ProviderResult(
            category_match=True,
            confidence=0.95,
            scores={"property1": 0.8},
            reasoning="Custom evaluation logic",
            raw_response="...",
            model=self.model,
        )

    async def batch_evaluate(self, contents, category):
        return [await self.evaluate(content, category) for content in contents]

# Use custom provider
judge = Judge(provider=CustomProvider())
```

### Property Measurement Functions

```python
# Define custom measurement functions
def count_citations(content: str) -> int:
    import re
    citations = re.findall(r'\[\d+\]|\(\w+,?\s+\d{4}\)', content)
    return len(citations)

def measure_readability(content: str) -> float:
    # Implement readability scoring
    return flesch_reading_ease(content)

# Use in property definitions
CharacteristicProperty(
    name="citations",
    property_type=PropertyType.NECESSARY,
    formal_definition="At least 5 citations",
    measurement_function=count_citations,
    threshold=5,
)
```

For a property that only the model can judge, use a [`Placeholder`](docs/API.md#placeholder). With a function that returns a constant, the property would pass, or fail, whatever the model says.

### Caching and Performance

```python
# Enable caching (default)
judge = Judge(provider="openai", cache_enabled=True)

# Clear cache when needed. A changed category is judged again without this.
judge.clear_cache()

# Get cache statistics
stats = judge.get_cache_stats()
print(f"Cache hits: {stats['hits']}, misses: {stats['misses']}")

# Close the connections to the providers when you are done
judge.close()
```

## API Reference

### Core Classes

- `CategoryDefinition`: Define evaluation categories
- `CharacteristicProperty`: Define measurable properties
- `Placeholder`: Mark a property that only the model can judge
- `PropertyType`: Enum for property types (NECESSARY, SUFFICIENT, TYPICAL)
- `Example`: Positive/negative examples for categories
- `EvaluationRubric`: Scoring rubrics for categories

### Evaluation Classes

- `Judge`: Main interface for evaluations
- `EvaluationEngine`: Core evaluation logic
- `EvaluationResult`: Results from evaluation
- `ComparisonResult`: Results from comparison

### Provider Classes

- `JudgeProvider`: Base class for LLM providers
- `ConsensusJudge`: Multi-provider consensus
- `ConsensusMode`: Consensus strategies

## Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) first.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use this library in your research, please cite:

```bibtex
@software{llm_judge,
  title = {LLM-as-Judge: A Python Library for Content Evaluation},
  author = {Melli, Gabor},
  year = {2024},
  url = {https://github.com/gmelli/llm-judge}
}
```

## Support

- Documentation: [docs folder](https://github.com/gmelli/llm-judge/tree/main/docs)
- Bugs, questions and ideas: [GitHub Issues](https://github.com/gmelli/llm-judge/issues)

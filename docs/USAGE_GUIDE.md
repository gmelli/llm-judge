# Usage Guide

## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Working with Categories](#working-with-categories)
4. [Evaluation Strategies](#evaluation-strategies)
5. [Provider Configuration](#provider-configuration)
6. [Best Practices](#best-practices)
7. [Common Use Cases](#common-use-cases)
8. [Performance Optimization](#performance-optimization)
9. [Troubleshooting](#troubleshooting)

## Installation

### Basic Installation
```bash
pip install "llm-judge @ git+https://github.com/gmelli/llm-judge"
```

### With Provider Support
```bash
pip install "llm-judge[providers] @ git+https://github.com/gmelli/llm-judge"
```

### Development Installation
```bash
git clone https://github.com/gmelli/llm-judge.git
cd llm-judge
pip install -e ".[dev]"
```

## Quick Start

### Basic Evaluation

```python
import asyncio
from llm_judge import Judge, CategoryRegistry

async def main():
    # Load built-in categories
    registry = CategoryRegistry()
    category = registry.get("academic_writing")

    # Initialize judge
    judge = Judge(provider="mock")  # Use "openai", "anthropic", or "gemini" with API keys

    # Evaluate content
    content = "Your text to evaluate..."
    result = await judge.evaluate(content, category)

    print(f"Matches: {result.matches_category}")
    print(f"Score: {result.membership_score:.2f}")

asyncio.run(main())
```

### For Jupyter Notebooks

In a notebook, use `await` directly, without `main()` and `asyncio.run()`. The snippets below are written that way:

```python
from llm_judge import Judge, CategoryRegistry

registry = CategoryRegistry()
category = registry.get("academic_writing")
judge = Judge(provider="mock")

content = "Your text to evaluate..."
result = await judge.evaluate(content, category)
```

## Working with Categories

### Using Built-in Categories

The library includes several pre-defined categories:

```python
registry = CategoryRegistry()

# Available categories
print(registry.list_categories())
# Output: ['academic_writing', 'technical_documentation', 'safe_content']

# Get a specific category
academic = registry.get("academic_writing")
```

### Creating Custom Categories

#### Simple Category

```python
from llm_judge import CategoryDefinition, CharacteristicProperty, PropertyType

blog_post = CategoryDefinition(
    name="blog_post",
    description="Engaging blog post with informal tone",
    characteristic_properties=[
        CharacteristicProperty(
            name="conversational_tone",
            property_type=PropertyType.NECESSARY,
            formal_definition="Uses personal pronouns and casual language",
            measurement_function=lambda c: c.count("you") + c.count("we") > 5,
            threshold=True,
            weight=2.0,
        ),
    ],
)
```

#### Complex Category with Range Thresholds

```python
from llm_judge import Range

research_paper = CategoryDefinition(
    name="research_paper",
    description="Academic research paper",
    characteristic_properties=[
        CharacteristicProperty(
            name="length",
            property_type=PropertyType.NECESSARY,
            formal_definition="Between 2000 and 10000 words",
            measurement_function=lambda c: len(c.split()),
            threshold=Range(min=2000, max=10000),
            weight=1.0,
        ),
        CharacteristicProperty(
            name="abstract_present",
            property_type=PropertyType.NECESSARY,
            formal_definition="Contains an abstract section",
            measurement_function=lambda c: "abstract" in c.lower(),
            threshold=True,
            weight=1.5,
        ),
    ],
)
```

### Loading Categories from Files

#### YAML Format

```yaml
# categories.yaml
legal_document:
  description: "Legal document with formal language"
  properties:
    - name: legal_terms
      type: necessary
      definition: "Contains legal terminology"
      threshold: 5
      weight: 2.0
    - name: numbered_sections
      type: typical
      definition: "Has numbered sections"
      threshold: true
      weight: 1.0
  positive_examples:
    - content: "WHEREAS the party of the first part..."
      properties:
        legal_terms: 10
```

```python
registry = CategoryRegistry.load("categories.yaml")
```

### Adding Examples

Examples improve evaluation accuracy:

```python
from llm_judge import Example

# Add positive example
category.add_positive_example(Example(
    content="This rigorous study, utilizing a randomized controlled trial...",
    category="academic_writing",
    properties={"citation_density": 4.5, "formality_score": 0.9},
    confidence=0.95,
))

# Add negative example
category.add_negative_example(Example(
    content="Hey guys, check out this cool science thing!",
    category="academic_writing",
    properties={"citation_density": 0, "formality_score": 0.2},
    confidence=0.95,
))
```

## Evaluation Strategies

### Single Provider Evaluation

```python
judge = Judge(provider="openai", model="gpt-6-luna")
result = await judge.evaluate(content, category)
```

### Multi-Provider Consensus

```python
from llm_judge import ConsensusMode
from llm_judge.providers.anthropic import AnthropicProvider
from llm_judge.providers.gemini import GeminiProvider
from llm_judge.providers.openai import OpenAIProvider

# Majority vote
judge = Judge(
    provider=[OpenAIProvider(), AnthropicProvider(), GeminiProvider()],
    consensus_mode=ConsensusMode.MAJORITY
)

# Unanimous agreement required
judge = Judge(
    provider=[OpenAIProvider(), AnthropicProvider()],
    consensus_mode=ConsensusMode.UNANIMOUS
)

# Weighted consensus
judge = Judge(
    provider=[OpenAIProvider(), AnthropicProvider(), GeminiProvider()],
    consensus_mode=ConsensusMode.WEIGHTED,
    weights=[0.5, 0.3, 0.2]  # OpenAI gets 50% weight
)
```

Settings such as `model` and `temperature` belong to a provider, for example `OpenAIProvider(model="gpt-6.2-sol")`. `Judge` raises `TypeError` if you pass them next to provider instances.

If one of the providers fails, `evaluate()` raises `EvaluationError`. A failed judge is not counted as a vote.

### Content Comparison

```python
# Compare before/after versions
comparison = await judge.compare(
    original="Short article about Python.",
    enhanced="Python is a versatile programming language...",
    target_category=category
)

print(f"Improvement: {comparison.progress_percentage:.1f}%")
print(f"Better properties: {comparison.improved_properties}")
```

`compare()` never asks a model. It uses the category's measurement functions and the word overlap with its examples. For a category loaded from a file, only the word overlap can change, so the recommendation means little. See [compare()](API.md#compare).

### Batch Processing

```python
contents = ["text1", "text2", "text3"]

results = await judge.batch_evaluate(
    contents,
    category,
    max_concurrent=5  # At most 5 at a time
)

for content, result in zip(contents, results):
    print(f"{content[:30]}... -> {result.matches_category}")
```

Up to `max_concurrent` evaluations run at the same time. With several providers, each evaluation asks all of them at once, so five evaluations by three providers are 15 open requests. A Gemini provider holds at most 100 requests open, and the others wait.

A custom provider takes part in this if it awaits its calls. For a blocking SDK, see [Adding a New Provider](DEVELOPMENT.md#adding-a-new-provider).

Cancelling a batch does not stop the requests that were already sent. After Ctrl-C, the program ends without waiting for them.

## Provider Configuration

### API Key Setup

```bash
# Environment variables
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="..."
```

Or in Python:

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."
```

### Model Selection

```python
# OpenAI
judge = Judge(provider="openai", model="gpt-6.2-sol")  # default: "gpt-6-luna"

# Anthropic
judge = Judge(provider="anthropic", model="claude-sonnet-5-6")  # default: "claude-opus-5-6"

# Google
judge = Judge(provider="gemini", model="gemini-3.8-flash")  # default: "gemini-3.5-flash-lite"
```

Providers shut models down. A model that is gone raises `EvaluationError`.

### Temperature Control

Leave the temperature unset. The model then uses its own default:

```python
judge = Judge(provider="openai")
```

A temperature that you set is handled differently by each provider:

- **OpenAI**: sent as given. Current models accept only their default, so any other value raises `EvaluationError`.
- **Claude**: ignored, with a warning. Claude no longer accepts a temperature.
- **Gemini**: sent as given.

## Best Practices

### 1. Property Design

```python
import re

# Good: Measurable and specific
CharacteristicProperty(
    name="citation_count",
    property_type=PropertyType.NECESSARY,
    formal_definition="At least 5 numbered citations",
    measurement_function=lambda c: len(re.findall(r'\[\d+\]', c)),
    threshold=5,
)

# Bad: Vague and subjective
CharacteristicProperty(
    name="good_writing",
    property_type=PropertyType.NECESSARY,
    formal_definition="The text is well written",
    measurement_function=lambda c: True,  # Measures nothing, so it always passes
    threshold=True,
)
```

If no function can measure the property, say so with `measurement_function=Placeholder(1.0)`. The model's score then decides whether the property passes. See [EvaluationResult](API.md#evaluationresult).

### 2. Category Hierarchy

```python
# Parent category
academic = CategoryDefinition(name="academic", ...)

# Specialized subcategories
scientific = CategoryDefinition(
    name="scientific_paper",
    parent_category="academic",
    characteristic_properties=[
        # Inherits academic properties
        # Plus specific scientific properties
    ],
)
```

### 3. Error Handling

```python
from llm_judge import EvaluationError

try:
    result = await judge.evaluate(content, category)
except EvaluationError as e:
    logger.error(f"No verdict from {e.provider} ({e.model}): {e.__cause__}")
    # Use fallback logic
```

A failure is not a "no match", so do not record it as one. A missing package raises `ImportError` and a missing key raises `ValueError`. Both need a change to the setup, not a fallback.

`batch_evaluate()` raises too, after the other evaluations have finished. With the cache enabled, a second call repeats only the failed ones.

### 4. Caching Strategy

```python
# Enable caching for repeated evaluations
judge = Judge(provider="openai", cache_enabled=True)

# Check cache stats
stats = judge.get_cache_stats()
print(f"Cache hits: {stats['hits']}")

# Clear when needed
judge.clear_cache()
```

A stored result is used again only for the same text and an unchanged category. The cache does not see a change in a helper that a measurement function calls, so clear it after one.

## Common Use Cases

### Content Moderation

```python
safe_category = registry.get("safe_content")

async def moderate_content(text):
    result = await judge.evaluate(text, safe_category)
    if not result.matches_category:
        return "Content flagged for review"
    return "Content approved"
```

### Finding Matching Categories

```python
async def matching_categories(article):
    scores = {}

    for name in registry.list_categories():
        result = await judge.evaluate(article, registry.get(name))
        if result.matches_category:
            scores[name] = result.membership_score

    return scores
```

### A/B Testing

```python
async def compare_versions(version_a, version_b, category):
    results_a = await judge.evaluate(version_a, category)
    results_b = await judge.evaluate(version_b, category)

    if results_b.membership_score > results_a.membership_score:
        return "version_b", results_b.membership_score - results_a.membership_score
    return "version_a", 0
```

### Continuous Monitoring

```python
async def monitor_content_quality(contents, category, threshold=0.7):
    results = await judge.batch_evaluate(contents, category)

    below_threshold = [
        (content, result)
        for content, result in zip(contents, results)
        if result.membership_score < threshold
    ]

    if below_threshold:
        alert_quality_team(below_threshold)

    return len(below_threshold) / len(contents)  # Failure rate
```

## Performance Optimization

### 1. Caching

```python
# Enable caching for repeated content
judge = Judge(provider="openai", cache_enabled=True)

# Pre-warm cache with common evaluations
common_contents = load_common_contents()
await judge.batch_evaluate(common_contents, category)
```

### 2. Provider Selection

```python
# For speed: Use Gemini Flash-Lite or GPT-6 Luna
fast_judge = Judge(provider="gemini", model="gemini-3.5-flash-lite")

# For accuracy: Use GPT-6.3 Astra or Claude Opus
accurate_judge = Judge(provider="anthropic", model="claude-opus-5-6")

# Tiered approach
async def tiered_evaluation(content, category):
    # Quick check with fast model
    fast_result = await fast_judge.evaluate(content, category)

    # If unsure, verify with accurate model
    if fast_result.confidence < 0.7:
        return await accurate_judge.evaluate(content, category)

    return fast_result
```

## Troubleshooting

### Common Issues

#### Import Errors
```python
# Error: OpenAI provider requires 'openai' package
# Solution: Install provider dependencies
pip install "llm-judge[providers] @ git+https://github.com/gmelli/llm-judge"
```

#### API Key Issues
```python
# Error: API key not found
# Solution: Set environment variable
import os
os.environ["OPENAI_API_KEY"] = "your-key"

# Or pass directly (not recommended)
judge = Judge(provider="openai", api_key="your-key")
```

#### Async Issues in Jupyter
```python
# Error: asyncio.run() cannot be called from a running event loop
# Solution: Use await directly
result = await judge.evaluate(content, category)
```

#### Rate Limiting
```python
# Implement exponential backoff
from llm_judge import EvaluationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

# Without a limit, an error that never goes away is retried forever
@retry(
    retry=retry_if_exception_type(EvaluationError),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    reraise=True,
)
async def evaluate_with_retry(content, category):
    return await judge.evaluate(content, category)
```

### Debug Mode

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

# Check what's happening
result = await judge.evaluate(content, category)
print(f"Model used: {result.model_used}")
print(f"Tokens: {result.metadata.get('tokens_used')}")
print(f"Cost: ${result.evaluation_cost:.4f}")
```

### Performance Profiling

```python
import time

start = time.time()
result = await judge.evaluate(content, category)
print(f"Evaluation took: {time.time() - start:.2f} seconds")

# Check cache performance
stats = judge.get_cache_stats()
lookups = stats['hits'] + stats['misses']
if lookups:
    print(f"Cache hit rate: {stats['hits'] / lookups:.2%}")
```
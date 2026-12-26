# API Reference

## Core Classes

### CategoryDefinition

Defines a category with formal characteristic properties and examples.

```python
from llm_judge import CategoryDefinition, CharacteristicProperty, PropertyType

category = CategoryDefinition(
    name="academic_writing",
    description="Formal academic writing with citations",
    characteristic_properties=[...],
    positive_examples=[...],
    negative_examples=[...],
    parent_category=None,
    evaluation_rubric=None,
)
```

**Parameters:**
- `name` (str): Unique identifier for the category
- `description` (str): Human-readable description
- `characteristic_properties` (List[CharacteristicProperty]): Properties that define the category
- `positive_examples` (List[Example]): Examples that belong to this category
- `negative_examples` (List[Example]): Examples that don't belong
- `parent_category` (Optional[str]): Parent in category hierarchy
- `evaluation_rubric` (Optional[EvaluationRubric]): Scoring rubric

**Methods:**
- `get_necessary_properties()`: Returns properties required for membership
- `get_sufficient_properties()`: Returns properties that alone determine membership
- `get_typical_properties()`: Returns properties usually present
- `add_property(property)`: Add a new characteristic property
- `add_positive_example(example)`: Add a positive example
- `add_negative_example(example)`: Add a negative example

---

### CharacteristicProperty

Formal property that must hold for category membership.

```python
from llm_judge import CharacteristicProperty, PropertyType, Range

property = CharacteristicProperty(
    name="citation_density",
    property_type=PropertyType.NECESSARY,
    formal_definition="Citations per 100 words >= 2",
    measurement_function=lambda c: count_citations(c),
    threshold=2.0,
    weight=1.5,
)
```

**Parameters:**
- `name` (str): Property identifier
- `property_type` (PropertyType): NECESSARY, SUFFICIENT, or TYPICAL
- `formal_definition` (str): Mathematical/logical definition
- `measurement_function` (Callable): Function to measure the property. For a property that only the model can judge, use a [`Placeholder`](#placeholder)
- `threshold` (Union[float, Range, bool]): Acceptable values
- `weight` (float): Importance in category determination (default: 1.0)

**Methods:**
- `measure(content)`: Measure property value for content
- `meets_threshold(value)`: Check if value meets requirement

---

### Placeholder

A measurement function for a property that only the model can judge. It returns the same value for every text.

```python
from llm_judge import CharacteristicProperty, Placeholder, PropertyType

property = CharacteristicProperty(
    name="polite",
    property_type=PropertyType.NECESSARY,
    formal_definition="The tone is polite",
    measurement_function=Placeholder(1.0),
    threshold=1.0,
)
```

The value counts only in `compare()`, which never asks the model, and when the model gives no score.

Do not use a function that returns a constant, such as `lambda c: 1.0`, in its place. That counts as a measurement, so the property passes, or fails, for every text, whatever the model says.

---

### PropertyType

Enum for types of characteristic properties.

```python
from llm_judge import PropertyType

PropertyType.NECESSARY   # Must be present
PropertyType.SUFFICIENT  # Alone determines membership
PropertyType.TYPICAL     # Usually present but not required
```

---

### Range

Represents a range of acceptable values.

```python
from llm_judge import Range

range = Range(min=10, max=100)
range.contains(50)  # True
range.contains(200)  # False
```

**Parameters:**
- `min` (Optional[float]): Minimum value (inclusive)
- `max` (Optional[float]): Maximum value (inclusive)

---

### Example

Concrete example with annotations.

```python
from llm_judge import Example

example = Example(
    content="Sample academic text with citations [1]...",
    category="academic_writing",
    properties={"citation_density": 3.5},
    annotations={"note": "Good citation structure"},
    confidence=0.95,
    source="journal_article",
)
```

**Parameters:**
- `content` (str): The example text
- `category` (str): Category it belongs to
- `properties` (Dict[str, Any]): Measured property values
- `annotations` (Dict[str, str]): Human explanations
- `confidence` (float): How exemplary (0-1)
- `source` (str): Where example came from

---

## Judge Class

Main interface for LLM-as-Judge evaluations.

```python
from llm_judge import Judge

judge = Judge(
    provider="openai",  # or "anthropic", "gemini", "mock"
    temperature=None,
    consensus_mode=None,
    cache_enabled=True,
)
```

**Parameters:**
- `provider` (Union[str, JudgeProvider, List[JudgeProvider]]): LLM provider(s). A list holds provider instances, not names. Any other value raises `TypeError`. Without a provider, the mock provider invents the verdicts, and a warning says so
- `temperature` (Optional[float]): Sampling temperature. The default, `None`, uses the model's own. Current OpenAI models reject any other value, and Claude ignores the setting with a warning
- `consensus_mode` (Optional[ConsensusMode]): For multi-provider consensus
- `weights` (Optional[List[float]]): One weight above 0 for each provider in the list. Needs `consensus_mode=ConsensusMode.WEIGHTED`
- `cache_enabled` (bool): Enable result caching. A stored result is used again only for the same text and an unchanged category. The cache does not see a change in a helper that a measurement function calls, so call `clear_cache()` after one
- Other settings, such as `model`, `api_key` and `temperature`, go to a provider that is given by name. With provider instances they raise `TypeError`: set them on the instances

### Methods

#### evaluate()

Evaluate content against a category.

```python
result = await judge.evaluate(
    content="Your text here",
    category=category_definition,
    return_feedback=True,
    use_cache=True,
)
```

**Returns:** `EvaluationResult`

With the cache enabled, equal texts that are evaluated at the same time for the same category are judged once.

**Raises:** `EvaluationError` if a provider does not produce a usable verdict. See [Error Handling](#error-handling).

#### compare()

Compare two versions of content. This never asks a model, whatever the provider is. It scores both texts locally, with the category's measurement functions and the word overlap with its examples.

```python
comparison = await judge.compare(
    original="Original text",
    enhanced="Improved text",
    target_category=category,
)
```

**Returns:** `ComparisonResult`

A `Placeholder` returns the same value for every text, so `compare()` sees no change in these properties:
- every property of a category loaded from a file
- both properties of `safe_content`
- `formality_score` in `academic_writing` and `technical_terms` in `technical_documentation`

#### batch_evaluate()

Evaluate multiple contents. At most `max_concurrent` evaluations run at the same time. With several providers, each evaluation asks all of them at once. With the cache enabled, equal texts are judged once. A Gemini provider holds at most 100 requests open, also when `max_concurrent` is higher. The others wait.

```python
results = await judge.batch_evaluate(
    contents=["text1", "text2", "text3"],
    category=category,
    max_concurrent=5,
)
```

**Returns:** `List[EvaluationResult]`

**Raises:** `EvaluationError` if any evaluation fails, after the others have finished. With the cache enabled, a second call repeats only the failed ones.

#### get_cache_stats()

**Returns:** A dictionary with the number of stored results (`size`), and of evaluations that the cache did (`hits`) and did not (`misses`) answer.

#### close()

Close the connections to the providers. A later evaluation opens new ones. Call it when no evaluation is running: an open one fails, and may do so only after its timeout.

#### get_cost_summary()

**Returns:** A dictionary with the evaluations, tokens and cost of this session, in total and by provider and model. `get_cost_report()` returns a text for printing.

Costs are estimates. The token counts come from the provider's reply, and the prices from a table of December 2026. The cost of a model that is not in the table is a guess, and a warning is logged when that happens.

An evaluation by three providers counts as three evaluations here. The `evaluation_cost` of a consensus result is the sum over its providers. The summary leaves out the mock provider, and replies without a usable verdict, although a provider may charge for those.

---

## Result Classes

### EvaluationResult

Result from content evaluation.

```python
result.matches_category      # bool: Does content match?
result.membership_score      # float: 0-1 score
result.confidence           # float: Confidence level
result.property_scores      # Dict: Individual property scores
result.similar_examples     # List: Similar examples found
result.feedback            # str: Human-readable feedback
result.failed_properties   # List: Properties that failed
result.passed_properties   # List: Properties that passed
result.evaluation_cost     # float: Estimated cost in USD
```

**Which properties pass:** a property passes when its local measurement meets its threshold, and the model's score decides (above 0.5) only for a property that has no measurement, because its function is a `Placeholder` or raised an exception.

Each entry in `property_scores` keeps the two apart:

```python
score = result.property_scores["citation_density"]
score.value            # What the measurement function returned, in the property's own unit
score.raw_score        # 1.0 if the value meets the threshold, else 0.0
score.model_score      # The model's score from 0 to 1, or None if it gave none
score.meets_threshold  # Whether the property passes
```

With several providers, `model_score` is their average.

**Methods:**
- `generate_improvement_suggestions()`: Get improvement tips

### ComparisonResult

Result from content comparison.

```python
comparison.overall_improvement     # bool: Did it improve?
comparison.progress_percentage     # float: % improvement
comparison.improved_properties     # List: What got better
comparison.regressed_properties    # List: What got worse
comparison.missing_properties      # List: Still failing
comparison.recommendation         # str: Recommendation
```

---

## Providers

### Built-in Providers

The hosted providers need the `providers` extra: `pip install "llm-judge[providers] @ git+https://github.com/gmelli/llm-judge"`.

#### OpenAIProvider

```python
judge = Judge(provider="openai", model="gpt-6-luna")
# Requires: OPENAI_API_KEY environment variable
```

**Models:**
- `gpt-6-luna` (default)
- `gpt-6.2-sol`
- `gpt-6.3-astra`

#### AnthropicProvider

```python
judge = Judge(provider="anthropic", model="claude-opus-5-6")
# Requires: ANTHROPIC_API_KEY environment variable
```

**Models:**
- `claude-opus-5-6` (default)
- `claude-sonnet-5-6`
- `claude-haiku-5-5`

#### GeminiProvider

```python
judge = Judge(provider="gemini", model="gemini-3.5-flash-lite")
# Requires: GOOGLE_API_KEY environment variable
```

**Models:**
- `gemini-3.5-flash-lite` (default)
- `gemini-3.8-flash`

This provider uses the `google-genai` package, from version 1.39.0 up to 3.x. The default model completed one live evaluation with it on 2026-12-26.

**Other settings:**
- `timeout` (float): Seconds to wait for each try of a request (default: 600). Below 10 it raises `ValueError`, because users report that Google refuses such requests. A request that Google answers with a passing HTTP error, such as 429 or 503, is tried up to three times. A dropped connection is not tried again, and older releases of the library do not retry a timeout either
- `thinking_budget` (int): Limit on the tokens for thinking. By default none is sent, and the model decides. A model that does not accept the value raises `EvaluationError`
- `use_structured_output` (bool): Ask for JSON by schema (default: True)

On Python 3.9 the library may log "there are non-text parts in the response" for a normal reply. The verdict is not affected.

**Known limit:** in the live check of 2026-12-26, Gemini's reply carried no score for either property. A property that only the model can judge (`Placeholder`) is then decided by its constant. Check `model_score` before you rely on such a property with Gemini.

#### MockProvider

```python
judge = Judge(provider="mock")  # For testing, no API key needed
```

### Custom Providers

Create custom providers by inheriting from `JudgeProvider`:

```python
from llm_judge.providers.base import JudgeProvider, ProviderResult

class CustomProvider(JudgeProvider):
    def __init__(self):
        super().__init__(model="custom")

    async def evaluate(self, content, category, examples=None):
        # Your evaluation logic
        return ProviderResult(
            category_match=True,
            confidence=0.95,
            scores={},
            reasoning="...",
            raw_response="...",
            model=self.model,
        )

    async def batch_evaluate(self, contents, category):
        return [await self.evaluate(content, category) for content in contents]
```

When there is no usable verdict, raise `EvaluationError(message, provider, model)`. Do not return a result in its place.

---

## Consensus

### ConsensusMode

Strategies for multi-provider agreement.

```python
from llm_judge import ConsensusMode

ConsensusMode.UNANIMOUS  # All must agree
ConsensusMode.MAJORITY   # Simple majority
ConsensusMode.WEIGHTED   # Weighted average
ConsensusMode.STRICT     # 75%+ agreement
```

### ConsensusJudge

```python
from llm_judge import Judge, ConsensusMode
from llm_judge.providers.anthropic import AnthropicProvider
from llm_judge.providers.gemini import GeminiProvider
from llm_judge.providers.openai import OpenAIProvider

judge = Judge(
    provider=[OpenAIProvider(), AnthropicProvider(), GeminiProvider()],
    consensus_mode=ConsensusMode.MAJORITY,
)
```

`Judge` creates a `ConsensusJudge` for a list of providers. If one provider fails, it raises after the others have finished.

---

## Registry

### CategoryRegistry

Manages category definitions.

```python
from llm_judge import CategoryRegistry

# Initialize with built-in categories
registry = CategoryRegistry()

# List categories
categories = registry.list_categories()

# Get specific category
category = registry.get("academic_writing")

# Register custom category
registry.register(custom_category)

# Load from file
registry = CategoryRegistry.load("categories.yaml")

# Save to file
registry.save_to_yaml("categories.yaml")
```

**Methods:**
- `get(name)`: Get category by name
- `register(category)`: Add new category
- `list_categories()`: List all category names
- `load_from_yaml(path)`: Load from YAML
- `load_from_json(path)`: Load from JSON
- `save_to_yaml(path)`: Save to YAML. Measurement functions are not saved. After loading, every property has a `Placeholder`

---

## Utilities

### EvaluationEngine

Low-level evaluation engine used internally.

```python
from llm_judge.core.evaluation import EvaluationEngine

engine = EvaluationEngine()
result = engine.evaluate(content, category)
```

### ComparisonEvaluator

Handles content comparison logic.

```python
from llm_judge.core.evaluation import ComparisonEvaluator

evaluator = ComparisonEvaluator()
result = evaluator.compare_before_after(original, modified, category)
```

---

## Error Handling

A failure is never returned as a verdict. It raises:

```python
from llm_judge import EvaluationError, Judge

try:
    judge = Judge(provider="gemini")
    result = await judge.evaluate(content, category)
except EvaluationError as e:
    print(f"No verdict from {e.provider} ({e.model}): {e.__cause__}")
except ImportError as e:
    print(f"Missing provider package: {e}")
except ValueError as e:
    print(f"Missing API key or unknown provider: {e}")
```

- `EvaluationError`: the API call failed, the model refused, the reply stopped early, or the reply was not the requested JSON. A property score that is not a number from 0 to 1 counts as that too. `provider` and `model` name the judge that failed. The original error, if there is one, is the `__cause__`.
- `ImportError`: the provider's package is not installed.
- `ValueError`: the API key is missing, the provider name is unknown, or the `timeout` for Gemini is below 10 seconds.
- `TypeError`: `provider` is not a name, a provider instance or a list of provider instances, or a setting would have no effect.

For Gemini, a missing package or key raises when the provider is created. For OpenAI and Claude, it raises at the first evaluation.

`batch_evaluate()` raises too, after the other evaluations have finished. With the cache enabled, a second call repeats only the failed ones.

---

## Type Hints

All functions and methods include type hints for better IDE support:

```python
from typing import List, Optional, Union
from llm_judge import CategoryDefinition, EvaluationResult

async def evaluate(
    content: str,
    category: CategoryDefinition,
    return_feedback: bool = True,
) -> EvaluationResult:
    ...
```
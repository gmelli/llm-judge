"""
Base provider interface for LLM-as-Judge implementations.
"""

import asyncio
import contextvars
import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from llm_judge.core.category import CategoryDefinition, Example


class EvaluationError(RuntimeError):
    """A provider did not produce a usable verdict.

    Raised when the API call fails, the reply stops early, or the reply is not the
    requested JSON. The original exception, if any, is the ``__cause__``.

    Attributes:
        provider: Provider name, such as "anthropic".
        model: Model that was asked.
    """

    def __init__(self, message: str, provider: str, model: str):
        super().__init__(message, provider, model)  # Keeps the error picklable
        self.provider = provider
        self.model = model

    def __str__(self) -> str:
        return f"{self.provider} ({self.model}): {self.args[0]}"


def read_verdict(
    data: Any, match_key: str = "category_match", scores_key: str = "scores"
) -> Tuple[bool, float, Dict[str, float], str]:
    """Read a model's JSON reply, refusing to fill in a missing verdict.

    Args:
        data: Parsed JSON reply.
        match_key: Key that holds the yes/no verdict.
        scores_key: Key that holds the property scores.

    Returns:
        Tuple of (category_match, confidence, scores, reasoning).

    Raises:
        ValueError: If the verdict, the confidence or a score is missing or malformed.
    """
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {type(data).__name__}")
    match = data.get(match_key)
    if isinstance(match, str):  # The prompt also asks for "Yes/No"
        match = {"yes": True, "true": True, "no": False, "false": False}.get(
            match.strip().lower(), match
        )
    if not isinstance(match, bool):
        raise ValueError(f"'{match_key}' must be true or false, got {match!r}")
    scores = data.get(scores_key) or {}
    if not isinstance(scores, dict):
        raise ValueError(f"'{scores_key}' must be an object, got {scores!r}")
    for name, value in [("confidence", data.get("confidence")), *scores.items()]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"'{name}' must be a number, got {value!r}")
        if not 0 <= value <= 1:
            raise ValueError(f"'{name}' must be between 0 and 1, got {value}")
    return match, data["confidence"], scores, str(data.get("reasoning") or "")


async def call_in_thread(function: Callable[..., Any], **kwargs: Any) -> Any:
    """Run a blocking SDK call in its own thread, so that other calls can run too.

    asyncio.to_thread() shares one pool, which holds only 5 threads on a machine with
    one processor. That would cap a batch below its max_concurrent. Python also waits
    for the threads of a pool before it exits, but not for a daemon thread. So Ctrl-C
    ends the program while a request is still open.

    Args:
        function: The blocking call. The SDK clients may be shared between threads.
        **kwargs: Arguments for the call.

    Returns:
        What the call returns.
    """
    context = contextvars.copy_context()
    future: Future = Future()
    future.set_running_or_notify_cancel()  # From here on, cancelling cannot stop it

    def run() -> None:
        try:
            result = context.run(function, **kwargs)
        except StopIteration:
            # Before Python 3.12, asyncio loses this one and the caller waits forever
            future.set_exception(RuntimeError("the call raised StopIteration"))
        except BaseException as e:
            future.set_exception(e)
        else:
            future.set_result(result)

    threading.Thread(target=run, daemon=True).start()
    return await asyncio.wrap_future(future)


@dataclass
class ProviderResult:
    """Result from an LLM provider evaluation.

    Contains the LLM's assessment of content against a category definition,
    including confidence scores, reasoning, and usage metrics.

    Attributes:
        category_match: Whether the LLM determined the content matches the category.
        confidence: LLM's confidence in its assessment (0.0-1.0).
        scores: Dictionary of scores for individual properties.
        reasoning: LLM's explanation for its decision.
        raw_response: The complete raw response from the LLM.
        model: Name/identifier of the model used.
        tokens_used: Number of tokens consumed in the evaluation.
        cost: Estimated cost of the evaluation in USD.
        metadata: Additional provider-specific information.
    """

    category_match: bool
    confidence: float
    scores: Dict[str, float]
    reasoning: str
    raw_response: str
    model: str
    tokens_used: int = 0
    cost: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    provider: str = ""
    usage: Optional[Dict[str, Any]] = None
    similar_examples: Optional[List[Dict[str, Any]]] = None
    feedback: Optional[str] = None
    error: Optional[str] = None


class JudgeProvider(ABC):
    """Abstract base class for LLM judge providers.

    This class defines the interface that all LLM provider implementations
    must follow. Providers wrap specific LLM APIs (OpenAI, Anthropic, etc.)
    and provide consistent evaluation functionality.

    Attributes:
        model: The model identifier/name to use for evaluations.
        temperature: Sampling temperature, or None for the model's default.
        config: Additional configuration parameters passed during initialization.
    """

    _client: Optional[Any] = None  # The SDK client, once it has been needed

    def __init__(self, model: str, temperature: Optional[float] = None, **kwargs):
        """Initialize the judge provider.

        Args:
            model: The model identifier to use for evaluations.
            temperature: Sampling temperature. None uses the model's default.
            **kwargs: Additional provider-specific configuration parameters.
        """
        self.model = model
        self.temperature = temperature
        self.config = kwargs

    def _usage(self, input_tokens: int, output_tokens: int) -> Dict[str, Any]:
        """Describe the tokens and the cost in USD, in the form CostTracker reads.

        Args:
            input_tokens: Number of prompt tokens.
            output_tokens: Number of generated tokens, thinking included.

        Returns:
            Usage dictionary with token counts and costs.
        """
        # Imported here because llm_judge.utils imports this module
        from llm_judge.utils.cost_tracker import CostTracker

        input_cost, output_cost, total_cost = CostTracker().calculate_cost(
            self.model, input_tokens, output_tokens
        )
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": total_cost,
        }

    def close(self) -> None:
        """Close the connections of this provider. A later evaluation opens new ones."""
        client, self._client = self._client, None
        if client is not None:
            client.close()

    @abstractmethod
    async def evaluate(
        self,
        content: str,
        category: CategoryDefinition,
        examples: Optional[List[Example]] = None,
    ) -> ProviderResult:
        """
        Evaluate content against category using LLM.

        Args:
            content: The content to evaluate
            category: The category definition
            examples: Optional examples for few-shot learning

        Returns:
            ProviderResult with evaluation details

        Raises:
            EvaluationError: If the provider did not produce a usable verdict
        """
        pass

    def prepare_prompt(
        self,
        content: str,
        category: CategoryDefinition,
        examples: Optional[List[Example]] = None,
    ) -> str:
        """
        Build evaluation prompt with examples and properties.

        Args:
            content: The content to evaluate
            category: The category definition
            examples: Optional examples for few-shot learning

        Returns:
            Formatted prompt string
        """
        prompt_parts = [
            f"Evaluate if the following content belongs to category: {category.name}",
            f"\nCategory Definition: {category.description}",
        ]

        # Add characteristic properties
        if category.characteristic_properties:
            prompt_parts.append("\nCharacteristic Properties that MUST be satisfied:")
            for prop in category.characteristic_properties:
                prop_desc = f"- {prop.name}: {prop.formal_definition}"
                if prop.property_type.value == "necessary":
                    prop_desc += " (REQUIRED)"
                elif prop.property_type.value == "sufficient":
                    prop_desc += " (SUFFICIENT ALONE)"
                prompt_parts.append(prop_desc)

        # Add examples if provided
        if examples or category.positive_examples or category.negative_examples:
            # Use provided examples or fall back to category examples
            pos_examples = examples if examples else category.positive_examples[:3]
            neg_examples = category.negative_examples[:2]

            if pos_examples:
                prompt_parts.append("\nPositive Examples:")
                for i, ex in enumerate(pos_examples[:3], 1):
                    prompt_parts.append(f"{i}. {ex.content[:200]}...")

            if neg_examples:
                prompt_parts.append("\nNegative Examples:")
                for i, ex in enumerate(neg_examples[:2], 1):
                    prompt_parts.append(f"{i}. {ex.content[:200]}...")

        # Add content to evaluate
        prompt_parts.append(f"\nContent to Evaluate:\n{content}")

        # Add instructions
        prompt_parts.append(
            "\nProvide your evaluation with:"
            "\n1. Whether the content matches the category (Yes/No)"
            "\n2. Confidence score (0-1)"
            "\n3. A score (0-1) for how well each characteristic property is met"
            "\n4. Brief reasoning for your judgment"
        )

        return "\n".join(prompt_parts)

    def _format_properties(self, properties: List[Any]) -> str:
        """Format characteristic properties for prompt.

        Args:
            properties: List of CharacteristicProperty objects to format.

        Returns:
            Multi-line string with formatted property definitions.
        """
        formatted = []
        for prop in properties:
            formatted.append(f"- {prop.name}: {prop.formal_definition}")
        return "\n".join(formatted)

    def _format_examples(self, examples: List[Example]) -> str:
        """Format examples for prompt.

        Args:
            examples: List of Example objects to format for the prompt.

        Returns:
            Multi-line string with formatted examples, including content
            and annotations. Long content is truncated to 500 characters.
        """
        formatted = []
        for i, ex in enumerate(examples, 1):
            # Truncate long examples
            content = ex.content[:500] + "..." if len(ex.content) > 500 else ex.content
            formatted.append(f"{i}. {content}")
            if ex.annotations:
                formatted.append(f"   Notes: {'; '.join(ex.annotations.values())}")
        return "\n".join(formatted)

    @abstractmethod
    async def batch_evaluate(
        self,
        contents: List[str],
        category: CategoryDefinition,
    ) -> List[ProviderResult]:
        """
        Evaluate multiple contents in batch.

        Args:
            contents: List of contents to evaluate
            category: The category definition

        Returns:
            List of ProviderResults
        """
        pass

    def validate_response(self, response: str) -> bool:
        """
        Validate that the LLM response is properly formatted.

        Args:
            response: Raw LLM response

        Returns:
            True if response is valid
        """
        # Basic validation - can be overridden by specific providers
        required_elements = ["yes", "no", "confidence", "reasoning"]
        response_lower = response.lower()
        return any(elem in response_lower for elem in required_elements)

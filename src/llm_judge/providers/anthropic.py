"""
Anthropic Claude provider implementation for LLM-as-Judge.
"""

import json
import os
import warnings
from typing import Any, List, Optional

from llm_judge.core.category import CategoryDefinition, Example
from llm_judge.providers.base import (
    EvaluationError,
    JudgeProvider,
    ProviderResult,
    call_in_thread,
    read_verdict,
)

# Current Claude models think before they answer, and thinking counts against this
# limit. A tight limit can end the reply before the verdict.
MAX_TOKENS = 16000


class AnthropicProvider(JudgeProvider):
    """Anthropic Claude-based judge provider.

    Integrates with Anthropic's Claude models to provide LLM-as-Judge evaluations.
    Handles JSON parsing from Claude's responses and includes cost estimation
    based on token usage.

    Requires the 'anthropic' package and a valid Anthropic API key.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-6",
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
        **kwargs,
    ):
        """Initialize Anthropic provider.

        Args:
            model: Claude model to use (default "claude-opus-5-6").
            temperature: Ignored, with a warning. Claude no longer accepts it.
            api_key: Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.
            **kwargs: Additional configuration parameters.

        Raises:
            ImportError: If the 'anthropic' package is not installed.
        """
        if temperature is not None:
            warnings.warn(
                "Claude no longer accepts a temperature; ignoring it.", stacklevel=2
            )
        super().__init__(model, None, **kwargs)
        # Try multiple environment variable names for compatibility
        self.api_key = (
            api_key
            or os.getenv("ANTHROPIC_API_KEY")
            or os.getenv("ANTHROPIC_KEY")
            or os.getenv("CLAUDE_API_KEY")  # Alternative naming
        )
        self._client: Optional[Any] = None  # Will be Anthropic instance

    @property
    def client(self) -> Any:
        """Lazy load Anthropic client.

        Returns:
            Configured Anthropic client instance.

        Raises:
            ImportError: If the 'anthropic' package is not available.
        """
        if self._client is None:
            try:
                import anthropic

                if not self.api_key:
                    raise ValueError(
                        "Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable "
                        "or pass api_key parameter"
                    )
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError as e:
                raise ImportError(
                    "Anthropic provider requires 'anthropic' package. "
                    "Install with: pip install anthropic"
                ) from e
        return self._client

    async def evaluate(
        self,
        content: str,
        category: CategoryDefinition,
        examples: Optional[List[Example]] = None,
    ) -> ProviderResult:
        """
        Evaluate content using Anthropic Claude models.

        Args:
            content: The content to evaluate
            category: The category definition
            examples: Optional examples for few-shot learning

        Returns:
            ProviderResult with evaluation details

        Raises:
            EvaluationError: If Claude did not produce a usable verdict
        """
        # Prepare the evaluation prompt
        prompt = self.prepare_prompt(content, category, examples)

        # Add JSON output instruction
        json_prompt = f"""{prompt}

Please provide your evaluation as a JSON object with this structure:
{{
    "category_match": true/false,
    "confidence": 0.0-1.0,
    "scores": {{"property_name": 0.0-1.0, ...}},
    "reasoning": "your explanation"
}}"""

        client = self.client  # A missing package or key raises here, as documented

        try:
            response = await call_in_thread(
                client.messages.create,
                model=self.model,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": json_prompt}],
            )
            if response.stop_reason in ("refusal", "max_tokens"):
                raise ValueError(f"reply stopped early: {response.stop_reason}")

            # Current models think first, so the text is not always the first block
            response_text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            # Claude might wrap the JSON in prose or markdown
            json_str = response_text[
                response_text.find("{") : response_text.rfind("}") + 1
            ]
            match, confidence, scores, reasoning = read_verdict(json.loads(json_str))
        except Exception as e:
            raise EvaluationError(str(e), "anthropic", self.model) from e

        usage = self._usage(response.usage.input_tokens, response.usage.output_tokens)
        return ProviderResult(
            category_match=match,
            confidence=confidence,
            scores=scores,
            reasoning=reasoning,
            raw_response=response_text,
            model=self.model,
            provider="anthropic",
            tokens_used=usage["total_tokens"],
            cost=usage["total_cost"],
            metadata={"usage": usage},
        )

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
        # Process sequentially for now
        results = []
        for content in contents:
            result = await self.evaluate(content, category)
            results.append(result)
        return results

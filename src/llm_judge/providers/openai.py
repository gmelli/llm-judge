"""
OpenAI provider implementation for LLM-as-Judge.
"""

import json
import os
from typing import Any, List, Optional

from llm_judge.core.category import CategoryDefinition, Example
from llm_judge.providers.base import (
    EvaluationError,
    JudgeProvider,
    ProviderResult,
    call_in_thread,
    read_verdict,
)


class OpenAIProvider(JudgeProvider):
    """OpenAI GPT-based judge provider.

    Integrates with OpenAI's GPT models to provide LLM-as-Judge evaluations.
    Supports structured JSON output and includes cost estimation based on
    token usage.

    Requires the 'openai' package and a valid OpenAI API key.
    """

    def __init__(
        self,
        model: str = "gpt-6-luna",
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
        **kwargs,
    ):
        """Initialize OpenAI provider.

        Args:
            model: OpenAI model to use (default "gpt-6-luna").
            temperature: Sampling temperature. None uses the model's default, which
                is the only value many current models accept.
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
            **kwargs: Additional configuration parameters.

        Raises:
            ImportError: If the 'openai' package is not installed.
        """
        super().__init__(model, temperature, **kwargs)
        # Try multiple environment variable names for compatibility
        self.api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("OPENAI_KEY")
            or os.getenv("AZURE_OPENAI_API_KEY")  # Support Azure OpenAI
        )
        self._client: Optional[Any] = None  # Will be OpenAI instance

    @property
    def client(self) -> Any:
        """Lazy load OpenAI client.

        Returns:
            Configured OpenAI client instance.

        Raises:
            ImportError: If the 'openai' package is not available.
        """
        if self._client is None:
            try:
                import openai

                if not self.api_key:
                    raise ValueError(
                        "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                        "or pass api_key parameter"
                    )
                self._client = openai.OpenAI(api_key=self.api_key)
            except ImportError as e:
                raise ImportError(
                    "OpenAI provider requires 'openai' package. "
                    "Install with: pip install openai"
                ) from e
        return self._client

    async def evaluate(
        self,
        content: str,
        category: CategoryDefinition,
        examples: Optional[List[Example]] = None,
    ) -> ProviderResult:
        """
        Evaluate content using OpenAI GPT models.

        Args:
            content: The content to evaluate
            category: The category definition
            examples: Optional examples for few-shot learning

        Returns:
            ProviderResult with evaluation details

        Raises:
            EvaluationError: If the model did not produce a usable verdict
        """
        # Prepare the evaluation prompt
        prompt = self.prepare_prompt(content, category, examples)

        # Create structured output prompt
        system_prompt = """You are an expert evaluator. Analyze the content and provide a JSON response with:
{
    "category_match": boolean,
    "confidence": float (0-1),
    "scores": {property_name: float (0-1), ...},
    "reasoning": "brief explanation"
}"""

        client = self.client  # A missing package or key raises here, as documented

        # Many current models accept only their default temperature
        options = {} if self.temperature is None else {"temperature": self.temperature}

        try:
            response = await call_in_thread(
                client.chat.completions.create,
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                **options,
            )
            choice = response.choices[0]
            if choice.finish_reason in ("length", "content_filter"):
                raise ValueError(f"reply stopped early: {choice.finish_reason}")
            if getattr(choice.message, "refusal", None):
                raise ValueError(f"refused: {choice.message.refusal}")

            response_text = choice.message.content or ""
            match, confidence, scores, reasoning = read_verdict(
                json.loads(response_text)
            )
        except Exception as e:
            raise EvaluationError(str(e), "openai", self.model) from e

        usage = self._usage(
            response.usage.prompt_tokens if response.usage else 0,
            response.usage.completion_tokens if response.usage else 0,
        )
        return ProviderResult(
            category_match=match,
            confidence=confidence,
            scores=scores,
            reasoning=reasoning,
            raw_response=response_text,
            model=self.model,
            provider="openai",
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
        # For now, process sequentially
        # Could be optimized with concurrent requests
        results = []
        for content in contents:
            result = await self.evaluate(content, category)
            results.append(result)
        return results

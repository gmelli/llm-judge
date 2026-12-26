"""Google Gemini provider implementation with structured output support.

This module provides integration with Google's Gemini models for content evaluation,
including support for structured JSON output and thinking budget for enhanced reasoning.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from llm_judge.core.category import CategoryDefinition, Example
from llm_judge.providers.base import (
    EvaluationError,
    JudgeProvider,
    ProviderResult,
    call_in_thread,
    read_verdict,
)

logger = logging.getLogger(__name__)

# Try to import the Google Gen AI SDK
try:
    from google import genai
    from google.genai import types

    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.warning("Google Gen AI package not installed. Run: pip install google-genai")


class GeminiProvider(JudgeProvider):
    """Google Gemini provider with structured output support.

    This provider offers:
    - Structured JSON output for consistent results

    Requires the 'google-genai' package and a Gemini API key.

    Attributes:
        api_key: Google API key for authentication
        thinking_budget: Token budget for reasoning, or -1 to let the model decide
        use_structured_output: Whether to use JSON mode for consistent output
        timeout: Seconds to wait for each try of a request
    """

    # Model pricing per 1M tokens (input/output)
    MODEL_COSTS = {
        "gemini-3.8-flash": (1.50, 7.50),  # From January 1, 2027
        "gemini-3.5-flash-lite": (0.30, 2.50),
        "gemini-2.5-flash-lite": (0.10, 0.40),
        # Shut down; kept so that old cost records can still be read
        "gemini-2.0-flash-exp": (0.0, 0.0),  # Free experimental model
        "gemini-1.5-flash": (0.075, 0.30),
        "gemini-1.5-flash-8b": (0.0375, 0.15),
        "gemini-1.5-pro": (3.50, 10.50),
        "gemini-1.0-pro": (0.50, 1.50),
    }

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
        thinking_budget: int = -1,
        use_structured_output: bool = True,
        timeout: float = 600.0,
        **kwargs: Any,
    ):
        """Initialize Gemini provider.

        Args:
            model: Gemini model to use (gemini-3.5-flash-lite, gemini-3.8-flash, etc.)
            temperature: Generation temperature. None uses the model's default.
            api_key: Google API key (or set GOOGLE_API_KEY env var)
            thinking_budget: Token budget for reasoning. -1 sends none, so the model
                decides. The model says which other values it accepts, if any.
            use_structured_output: Use structured JSON output for consistency
            timeout: Seconds to wait for each try of a request, at least 10. A request
                that Google answers with a passing HTTP error, such as 429 or 503, is
                tried up to three times. A dropped connection is not tried again, and
                older releases of the library do not retry a timeout either.
            **kwargs: Additional provider arguments

        Raises:
            ImportError: If the 'google-genai' package is not installed
            ValueError: If there is no API key, or the timeout is below 10 seconds
        """
        if not GEMINI_AVAILABLE:
            raise ImportError(
                "Google Gen AI package not installed. Run: pip install google-genai"
            )

        super().__init__(model, temperature, **kwargs)

        # Try multiple environment variable names for compatibility
        self.api_key = (
            api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GOOGLE_AI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

        if not self.api_key:
            raise ValueError(
                "Google API key not found. Set GOOGLE_API_KEY environment variable "
                "or pass api_key parameter"
            )

        # The SDK sends the timeout along. Users report that Google refuses less than 10
        if timeout is None or not 10 <= timeout < float("inf"):
            raise ValueError(f"timeout must be at least 10 seconds, got {timeout}")

        self.thinking_budget = thinking_budget
        self.use_structured_output = use_structured_output
        self.timeout = timeout

    @property
    def client(self) -> Any:
        """The Google Gen AI client of this provider, created when first needed."""
        if self._client is None:
            self._client = genai.Client(
                api_key=self.api_key,
                vertexai=False,  # An environment variable could turn it on
                http_options=types.HttpOptions(
                    api_version="v1beta",  # The default differs between releases
                    timeout=int(self.timeout * 1000),  # Without one, it waits forever
                    # The old SDK retried too. This one does so only when asked.
                    retry_options=types.HttpRetryOptions(attempts=3),
                ),
            )
        return self._client

    def _generation_config(self) -> Any:
        """Build the settings of a request.

        Returns:
            A GenerateContentConfig
        """
        config = types.GenerateContentConfig(
            temperature=self.temperature,  # None is not sent
            top_p=0.95,
            top_k=40,
            max_output_tokens=8192,
        )
        if self.thinking_budget != -1:
            config.thinking_config = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        if self.use_structured_output:
            config.response_mime_type = "application/json"
            config.response_schema = self._get_response_schema()
        return config

    def _read_text(self, response: Any) -> str:
        """Read the text of a reply that ended normally.

        Args:
            response: The SDK's GenerateContentResponse

        Returns:
            The text, without the model's thoughts

        Raises:
            ValueError: If Gemini blocked the prompt or stopped the reply early
        """
        if not response.candidates:
            feedback = response.prompt_feedback
            reason = feedback.block_reason if feedback else None
            raise ValueError(
                f"prompt blocked: {reason.value.lower()}" if reason else "empty reply"
            )
        reason = response.candidates[0].finish_reason
        if reason and reason != types.FinishReason.STOP:
            raise ValueError(f"reply stopped early: {reason.value.lower()}")
        # Not response.text: some releases print a warning when it leaves a part out
        content = response.candidates[0].content
        parts = (content.parts if content else None) or []
        return "".join(part.text for part in parts if part.text and not part.thought)

    def _get_response_schema(self) -> Dict[str, Any]:
        """Get JSON schema for structured output.

        Returns:
            JSON schema defining the expected evaluation response structure
        """
        return {
            "type": "object",
            "properties": {
                "matches_category": {
                    "type": "boolean",
                    "description": "Whether the content matches the category",
                },
                "confidence": {
                    "type": "number",
                    "description": "Confidence score between 0 and 1",
                },
                "property_scores": {
                    "type": "object",
                    "description": "Score from 0 to 1 for each characteristic property",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Detailed reasoning for the evaluation",
                },
                "similar_examples": {
                    "type": "array",
                    "description": "Similar examples from the category",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string"},
                            "similarity": {"type": "number"},
                        },
                    },
                },
                "feedback": {
                    "type": "string",
                    "description": "Constructive feedback for improvement",
                },
            },
            "required": [
                "matches_category",
                "confidence",
                "property_scores",
                "reasoning",
            ],
        }

    def _create_evaluation_prompt(
        self,
        content: str,
        category: CategoryDefinition,
        examples: Optional[List[Example]] = None,
    ) -> str:
        """Create evaluation prompt for Gemini.

        Args:
            content: Content to evaluate
            category: Category definition
            examples: Optional examples for few-shot learning

        Returns:
            Formatted prompt string
        """
        prompt = f"""You are an expert evaluator determining if content matches a specific category.

Category: {category.name}
Description: {category.description}

Characteristic Properties:
"""
        for prop in category.characteristic_properties:
            prompt += f"- {prop.name} ({prop.property_type.value}): {prop.formal_definition}\n"
            if prop.threshold:
                prompt += f"  Threshold: {prop.threshold}\n"

        if examples:
            prompt += "\n\nExamples:\n"
            for i, ex in enumerate(examples[:3], 1):
                prompt += f"{i}. {ex.content[:200]}...\n"
                if ex.annotations:
                    prompt += f"   Note: {ex.annotations.get('note', '')}\n"

        prompt += f"""

Content to Evaluate:
{content}

Evaluate whether this content matches the category based on the characteristic properties.
Provide detailed reasoning and, for each property, a score from 0 to 1 for how well it is met.
"""

        if not self.use_structured_output:
            prompt += """
Return your evaluation as a JSON object with these fields:
- matches_category (boolean)
- confidence (0-1)
- property_scores (object with property names as keys, scores 0-1 as values)
- reasoning (detailed explanation)
- similar_examples (array of similar examples if any)
- feedback (suggestions for improvement)
"""

        return prompt

    async def evaluate(
        self,
        content: str,
        category: CategoryDefinition,
        examples: Optional[List[Example]] = None,
    ) -> ProviderResult:
        """Evaluate content against a category using Gemini.

        Args:
            content: Content to evaluate
            category: Category to evaluate against
            examples: Optional examples for few-shot learning

        Returns:
            ProviderResult with evaluation details

        Raises:
            EvaluationError: If Gemini did not produce a usable verdict
        """
        prompt = self._create_evaluation_prompt(content, category, examples)
        client = self.client

        try:
            response = await call_in_thread(
                client.models.generate_content,
                model=self.model,
                contents=prompt,
                config=self._generation_config(),
            )
            response_text = self._read_text(response)

            # Parse response based on output mode
            if self.use_structured_output:
                # Response is already structured JSON
                result_data = json.loads(response_text)
            else:
                # Try to extract JSON from text response
                result_data = self._extract_json_from_text(response_text)
            match, confidence, scores, reasoning = read_verdict(
                result_data, "matches_category", "property_scores"
            )
        except Exception as e:
            raise EvaluationError(str(e), "gemini", self.model) from e

        # Google counts the thinking apart, and charges it as output
        counts = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
        usage = self._usage(
            counts.prompt_token_count or 0,
            (counts.candidates_token_count or 0) + (counts.thoughts_token_count or 0),
        )

        return ProviderResult(
            category_match=match,
            confidence=confidence,
            scores=scores,
            reasoning=reasoning,
            raw_response=response_text,
            model=self.model,
            provider="gemini",
            tokens_used=usage["total_tokens"],
            cost=usage["total_cost"],
            metadata={
                "usage": usage,
                "similar_examples": result_data.get("similar_examples", []),
                "feedback": result_data.get("feedback", ""),
            },
        )

    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """Extract JSON from text response.

        Args:
            text: Response text that may contain JSON

        Returns:
            Parsed JSON dictionary

        Raises:
            ValueError: If the text holds no JSON object
        """
        # First, try to parse the entire text as JSON
        try:
            result: Dict[str, Any] = json.loads(text)
            return result
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code blocks
        import re

        # Look for ```json blocks
        json_block_pattern = r"```json\s*(.*?)\s*```"
        matches = re.findall(json_block_pattern, text, re.DOTALL)
        for match in matches:
            try:
                parsed_json: Dict[str, Any] = json.loads(match)
                return parsed_json
            except json.JSONDecodeError:
                continue

        # Try to find JSON object with balanced braces
        json_pattern = r"\{(?:[^{}]|(?:\{[^{}]*\}))*\}"
        matches = re.findall(json_pattern, text, re.DOTALL)

        for match in matches:
            try:
                parsed_obj: Dict[str, Any] = json.loads(match)
                return parsed_obj
            except json.JSONDecodeError:
                continue

        raise ValueError(f"no JSON object in the reply: {text[:200]!r}")

    async def batch_evaluate(
        self,
        contents: List[str],
        category: CategoryDefinition,
    ) -> List[ProviderResult]:
        """Evaluate multiple contents efficiently.

        Gemini supports batch processing for better efficiency.

        Args:
            contents: List of contents to evaluate
            category: Category to evaluate against

        Returns:
            List of evaluation results
        """
        results = []

        # Process in batches for efficiency
        batch_size = 5  # Gemini can handle multiple evaluations efficiently
        for i in range(0, len(contents), batch_size):
            batch = contents[i : i + batch_size]

            # Evaluate batch concurrently
            import asyncio

            batch_results = await asyncio.gather(
                *[self.evaluate(content, category) for content in batch]
            )
            results.extend(batch_results)

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model.

        Returns:
            Dictionary with model capabilities and costs
        """
        costs = self.MODEL_COSTS.get(self.model, (1.0, 3.0))

        return {
            "provider": "gemini",
            "model": self.model,
            "supports_structured_output": True,
            "supports_thinking_budget": "2.5" in self.model or "2.0" in self.model,
            "max_tokens": 8192,
            "input_cost_per_million": costs[0],
            "output_cost_per_million": costs[1],
            "quality_score": self._get_quality_score(),
            "speed": self._get_speed_rating(),
        }

    def _get_quality_score(self) -> int:
        """Get quality score for the model (0-100)."""
        quality_scores = {
            "gemini-2.0-flash-exp": 92,
            "gemini-1.5-flash": 80,
            "gemini-1.5-flash-8b": 75,
            "gemini-1.5-pro": 88,
            "gemini-1.0-pro": 82,
        }
        return quality_scores.get(self.model, 85)

    def _get_speed_rating(self) -> str:
        """Get speed rating for the model."""
        if "flash" in self.model.lower():
            return "fast"
        elif "pro" in self.model.lower():
            return "medium"
        return "medium"

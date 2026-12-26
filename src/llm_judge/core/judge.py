"""
Main Judge class that orchestrates evaluations.
"""

import asyncio
import hashlib
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from llm_judge.core.category import CategoryDefinition
from llm_judge.core.evaluation import (
    ComparisonEvaluator,
    ComparisonResult,
    EvaluationEngine,
    EvaluationResult,
)
from llm_judge.providers.base import JudgeProvider
from llm_judge.utils.consensus import ConsensusJudge, ConsensusMode
from llm_judge.utils.cost_tracker import CostTracker


class Judge:
    """
    Main interface for LLM-as-Judge evaluations.
    """

    def __init__(
        self,
        provider: Optional[Union[str, JudgeProvider, List[JudgeProvider]]] = None,
        temperature: Optional[float] = None,
        consensus_mode: Optional[ConsensusMode] = None,
        cache_enabled: bool = True,
        track_costs: bool = True,
        cost_history_file: Optional[Path] = None,
        **kwargs,
    ):
        """
        Initialize Judge with provider configuration.

        Args:
            provider: Provider name, instance, or list of providers
            temperature: Sampling temperature. None uses the model's default, which
                is the only value many current models accept.
            consensus_mode: Mode for multi-provider consensus
            cache_enabled: Whether to cache evaluation results
            track_costs: Whether to track evaluation costs
            cost_history_file: Optional file to persist cost history
            **kwargs: Additional provider configuration

        Raises:
            ImportError: If the provider's package is not installed
        """
        if "providers" in kwargs:
            # Without this, the argument is swallowed and the mock provider judges
            raise TypeError(
                "Judge() has no 'providers' argument; pass provider=[...] with "
                "provider instances"
            )
        self.temperature = temperature
        self.cache_enabled = cache_enabled
        self.cache: Dict[str, EvaluationResult] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self.evaluation_engine = EvaluationEngine()
        self.comparison_evaluator = ComparisonEvaluator(self.evaluation_engine)

        # Set up cost tracking
        self.track_costs = track_costs
        if self.track_costs:
            self.cost_tracker = CostTracker(cost_history_file)
        else:
            self.cost_tracker = None  # type: ignore[assignment]

        # Set up providers
        if provider is None:
            warnings.warn(
                "No provider given, so the mock provider will invent the verdicts. "
                'Pass provider="mock" if that is what you want.',
                stacklevel=2,
            )
            provider = "mock"
        self.providers = self._setup_providers(provider, **kwargs)
        self.consensus_mode = consensus_mode

        # Set up consensus judge if multiple providers
        if isinstance(self.providers, list) and len(self.providers) > 1:
            self.consensus_judge = ConsensusJudge(
                self.providers,
                consensus_mode or ConsensusMode.MAJORITY,
            )
        else:
            self.consensus_judge = None  # type: ignore[assignment]

    def _setup_providers(
        self, provider: Union[str, JudgeProvider, List[JudgeProvider]], **kwargs
    ) -> Union[JudgeProvider, List[JudgeProvider]]:
        """Set up provider(s) based on input."""
        if isinstance(provider, str):
            return self._create_provider(provider, **kwargs)
        if isinstance(provider, JudgeProvider):
            return provider
        if (
            isinstance(provider, list)
            and provider
            and all(isinstance(p, JudgeProvider) for p in provider)
        ):
            return provider
        raise TypeError(
            "provider must be a provider name, a provider instance, or a list of "
            f"provider instances, got {provider!r}"
        )

    def _create_provider(self, provider_name: str, **kwargs) -> JudgeProvider:
        """Create a provider instance by name."""
        # Import providers dynamically to avoid circular imports
        provider_map = {
            "openai": "llm_judge.providers.openai.OpenAIProvider",
            "anthropic": "llm_judge.providers.anthropic.AnthropicProvider",
            "gemini": "llm_judge.providers.gemini.GeminiProvider",
            "google": "llm_judge.providers.gemini.GeminiProvider",  # Alias
            "mock": "llm_judge.providers.mock.MockProvider",
        }

        if provider_name not in provider_map:
            raise ValueError(f"Unknown provider: {provider_name}")

        # Dynamic import. A failure propagates: a stand-in would invent verdicts.
        module_path, class_name = provider_map[provider_name].rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        provider_instance: JudgeProvider = getattr(module, class_name)(
            temperature=self.temperature, **kwargs
        )
        return provider_instance

    async def evaluate(
        self,
        content: str,
        category: CategoryDefinition,
        return_feedback: bool = True,
        use_cache: Optional[bool] = None,
    ) -> EvaluationResult:
        """
        Evaluate content against a category.

        Args:
            content: The content to evaluate
            category: The category definition
            return_feedback: Whether to include detailed feedback
            use_cache: Whether to use cached results (overrides instance setting)

        Returns:
            EvaluationResult with scores and optional feedback

        Raises:
            EvaluationError: If a provider did not produce a usable verdict
        """
        # Check cache
        digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
        cache_key = f"{category.name}_{digest}"
        use_cache = self.cache_enabled if use_cache is None else use_cache

        if use_cache and cache_key in self.cache:
            self._cache_hits += 1
            return self.cache[cache_key]
        self._cache_misses += 1

        # Perform evaluation
        if self.consensus_judge:
            # Use consensus evaluation
            result = await self.consensus_judge.evaluate(content, category)
        else:
            # Single provider evaluation
            provider = (
                self.providers[0]
                if isinstance(self.providers, list)
                else self.providers
            )

            # Get LLM judgment
            provider_result = await provider.evaluate(content, category)

            # Combine with engine evaluation
            engine_result = self.evaluation_engine.evaluate(content, category)

            # Merge results
            result = self._merge_results(
                engine_result, provider_result, return_feedback
            )

        # Cache result
        if use_cache:
            self.cache[cache_key] = result

        return result

    def _merge_results(
        self, engine_result: EvaluationResult, provider_result, return_feedback: bool
    ) -> EvaluationResult:
        """Merge results from engine and provider evaluations."""
        # Use provider's category match decision by setting membership score
        if provider_result.category_match:
            # Ensure membership score is > 0.5 for a match
            engine_result.membership_score = max(0.6, provider_result.confidence)
        else:
            # Ensure membership score is <= 0.5 for non-match
            engine_result.membership_score = min(0.4, provider_result.confidence * 0.5)

        # Use provider's scores if available
        if provider_result.scores:
            # Convert simple scores dict to PropertyScore objects
            for prop_name, score_value in provider_result.scores.items():
                if prop_name in engine_result.property_scores:
                    engine_result.property_scores[prop_name].raw_score = score_value
                    engine_result.property_scores[prop_name].meets_threshold = (
                        score_value > 0.5
                    )

        # Update engine result with provider information
        engine_result.model_used = provider_result.model
        engine_result.evaluation_cost = provider_result.cost

        # Track costs if enabled
        if (
            self.track_costs
            and self.cost_tracker
            and hasattr(provider_result, "metadata")
        ):
            usage_data = provider_result.metadata.get("usage", {})
            if usage_data:
                self.cost_tracker.track_evaluation(
                    provider=provider_result.provider,
                    model=provider_result.model,
                    usage=usage_data,
                    category=engine_result.category,
                )
                # Update cost from tracker (more accurate)
                engine_result.evaluation_cost = usage_data.get("total_cost", 0.0)

        # Use provider confidence directly
        engine_result.confidence = provider_result.confidence

        # Add provider reasoning to feedback if requested
        if return_feedback and provider_result.reasoning:
            engine_result.feedback = f"LLM Assessment: {provider_result.reasoning}"

        # Update metadata
        engine_result.metadata.update(
            {
                "provider_scores": provider_result.scores,
                "tokens_used": provider_result.tokens_used,
            }
        )

        return engine_result

    async def compare(
        self,
        original: str,
        enhanced: str,
        target_category: CategoryDefinition,
    ) -> ComparisonResult:
        """
        Compare original and enhanced content.

        Args:
            original: Original content
            enhanced: Enhanced/modified content
            target_category: Category to evaluate against

        Returns:
            ComparisonResult with detailed comparison
        """
        return self.comparison_evaluator.compare_before_after(
            original, enhanced, target_category
        )

    async def batch_evaluate(
        self,
        contents: List[str],
        category: CategoryDefinition,
        max_concurrent: int = 5,
    ) -> List[EvaluationResult]:
        """
        Evaluate multiple contents in batch.

        Args:
            contents: List of contents to evaluate
            category: The category definition
            max_concurrent: Maximum concurrent evaluations

        Returns:
            List of EvaluationResults

        Raises:
            EvaluationError: If any evaluation fails, after the others have finished.
                With the cache enabled, a second call repeats only the failed ones.
        """
        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_concurrent)

        async def evaluate_with_semaphore(content: str) -> EvaluationResult:
            async with semaphore:
                return await self.evaluate(content, category)

        # Run evaluations concurrently
        tasks = [evaluate_with_semaphore(content) for content in contents]
        # Let every evaluation finish before raising, so that none is paid for twice
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

        return results  # type: ignore[return-value]

    def clear_cache(self) -> None:
        """Clear the evaluation cache."""
        self.cache.clear()

    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            "size": len(self.cache),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
        }

    def get_cost_summary(self) -> Dict[str, Any]:
        """Get summary of evaluation costs.

        Returns:
            Dictionary with cost statistics for current session
        """
        if not self.track_costs or not self.cost_tracker:
            return {"message": "Cost tracking is disabled"}

        return self.cost_tracker.get_session_summary()

    def get_cost_report(self) -> str:
        """Get formatted cost report.

        Returns:
            Formatted string report of evaluation costs
        """
        if not self.track_costs or not self.cost_tracker:
            return "Cost tracking is disabled"

        return self.cost_tracker.get_cost_report()

    def get_cost_recommendations(self) -> Dict[str, Any]:
        """Get cost optimization recommendations.

        Returns:
            Dictionary with recommendations for reducing costs
        """
        if not self.track_costs or not self.cost_tracker:
            return {"message": "Cost tracking is disabled"}

        return self.cost_tracker.recommend_optimization()

    def clear_cost_session(self):
        """Clear current session cost tracking."""
        if self.track_costs and self.cost_tracker:
            self.cost_tracker.clear_session()

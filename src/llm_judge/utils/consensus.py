"""
Consensus mechanisms for multi-provider evaluations.
"""

import asyncio
from enum import Enum
from typing import Dict, List, Optional

from llm_judge.core.category import CategoryDefinition
from llm_judge.core.evaluation import (
    EvaluationEngine,
    EvaluationResult,
    add_model_scores,
)
from llm_judge.providers.base import JudgeProvider, ProviderResult
from llm_judge.utils.cost_tracker import CostTracker


class ConsensusMode(Enum):
    """Modes for reaching consensus among multiple judges.

    Defines different strategies for combining evaluations from multiple
    LLM providers into a single consensus result.

    Attributes:
        UNANIMOUS: All judges must agree for positive classification.
        MAJORITY: Simple majority vote determines the result.
        WEIGHTED: Weighted average based on provider weights.
        STRICT: Requires at least 75% agreement for positive classification.
    """

    UNANIMOUS = "unanimous"  # All judges must agree
    MAJORITY = "majority"  # Simple majority
    WEIGHTED = "weighted"  # Weighted average
    STRICT = "strict"  # At least 75% agreement


class ConsensusJudge:
    """Handles consensus among multiple LLM judges.

    This class orchestrates evaluations across multiple LLM providers and
    combines their results using various consensus strategies. It enables
    more robust evaluations by leveraging the strengths of different models.

    Attributes:
        providers: List of JudgeProvider instances to use for evaluations.
        consensus_mode: Strategy for reaching consensus among providers.
        weights: Optional weights for each provider in weighted consensus.
        cost_tracker: Records what each provider's evaluation cost, if given.
    """

    def __init__(
        self,
        providers: List[JudgeProvider],
        consensus_mode: ConsensusMode = ConsensusMode.MAJORITY,
        weights: Optional[List[float]] = None,
        cost_tracker: Optional[CostTracker] = None,
    ):
        """
        Initialize consensus judge.

        Args:
            providers: List of judge providers
            consensus_mode: How to reach consensus
            weights: Optional weights for weighted consensus
            cost_tracker: Optional tracker for the cost of each provider's evaluation

        Raises:
            ValueError: If there is not one weight above 0 for each provider
        """
        self.providers = providers
        self.consensus_mode = consensus_mode
        self.weights = [1.0] * len(providers) if weights is None else weights
        self.cost_tracker = cost_tracker

        if len(self.weights) != len(self.providers):
            raise ValueError("Number of weights must match number of providers")
        if not all(weight > 0 for weight in self.weights):
            raise ValueError(f"Weights must be above 0, got {self.weights}")

    async def evaluate(
        self, content: str, category: CategoryDefinition
    ) -> EvaluationResult:
        """
        Evaluate content using multiple providers and reach consensus.

        Args:
            content: The content to evaluate
            category: The category definition

        Returns:
            Consensus EvaluationResult

        Raises:
            EvaluationError: If any provider fails, after the others have finished
        """
        # Get evaluations from all providers. Let every one finish before raising, so
        # that the cost of those that succeed is recorded.
        outcomes = await asyncio.gather(
            *[self._ask(provider, content, category) for provider in self.providers],
            return_exceptions=True,
        )
        evaluations: List[ProviderResult] = []
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
            evaluations.append(outcome)

        # Apply consensus strategy
        if self.consensus_mode == ConsensusMode.UNANIMOUS:
            result = self._unanimous_consensus(evaluations, category)
        elif self.consensus_mode == ConsensusMode.MAJORITY:
            result = self._majority_vote(evaluations, category)
        elif self.consensus_mode == ConsensusMode.WEIGHTED:
            result = self._weighted_average(evaluations, category)
        elif self.consensus_mode == ConsensusMode.STRICT:
            result = self._strict_consensus(evaluations, category)
        else:
            raise ValueError(f"Unknown consensus mode: {self.consensus_mode}")
        result.evaluation_cost = sum(e.cost for e in evaluations)

        # Put the judges' average scores next to the local measurements
        scores = self._combine_scores(
            evaluations, use_weights=self.consensus_mode == ConsensusMode.WEIGHTED
        )
        result.property_scores = EvaluationEngine()._measure_properties(
            content, category
        )
        add_model_scores(result.property_scores, category, scores)
        result.metadata["provider_scores"] = scores
        return result

    async def _ask(
        self, provider: JudgeProvider, content: str, category: CategoryDefinition
    ) -> ProviderResult:
        """Get one provider's evaluation, and record its cost."""
        evaluation = await provider.evaluate(content, category)
        usage = evaluation.metadata.get("usage")
        if self.cost_tracker and usage:
            self.cost_tracker.track_evaluation(
                provider=evaluation.provider,
                model=evaluation.model,
                usage=usage,
                category=category.name,
            )
        return evaluation

    def _unanimous_consensus(
        self, evaluations: List, category: CategoryDefinition
    ) -> EvaluationResult:
        """All judges must agree for positive classification.

        Args:
            evaluations: List of ProviderResult objects from different judges.
            category: The category definition being evaluated against.

        Returns:
            EvaluationResult with membership_score of 1.0 if all agree,
            0.0 otherwise. Confidence is averaged only if all agree.
        """
        # Check if all agree on category match
        all_match = all(eval.category_match for eval in evaluations)

        # Average confidence only if all agree
        avg_confidence = (
            sum(eval.confidence for eval in evaluations) / len(evaluations)
            if all_match
            else 0.0
        )

        # Generate feedback
        if all_match:
            feedback = f"All {len(evaluations)} judges agree: content matches category"
        else:
            dissenting = sum(1 for eval in evaluations if not eval.category_match)
            feedback = f"{dissenting} judge(s) dissent: content does not match category"

        return EvaluationResult(
            category=category.name,
            membership_score=1.0 if all_match else 0.0,
            property_scores={},  # Filled in by evaluate()
            similar_examples=[],
            feedback=feedback,
            confidence=avg_confidence,
            metadata={
                "consensus_mode": "unanimous",
                "num_judges": len(evaluations),
                "agreement": all_match,
            },
        )

    def _majority_vote(
        self, evaluations: List, category: CategoryDefinition
    ) -> EvaluationResult:
        """Simple majority determines classification.

        Args:
            evaluations: List of ProviderResult objects from different judges.
            category: The category definition being evaluated against.

        Returns:
            EvaluationResult with membership_score equal to the proportion
            of positive votes. Classification is positive if > 50% vote yes.
        """
        # Count votes
        positive_votes = sum(1 for eval in evaluations if eval.category_match)
        majority_threshold = len(evaluations) / 2

        matches = positive_votes > majority_threshold

        # Average confidence
        avg_confidence = sum(eval.confidence for eval in evaluations) / len(evaluations)

        # Generate feedback
        feedback = (
            f"{positive_votes}/{len(evaluations)} judges vote: "
            f"content {'matches' if matches else 'does not match'} category"
        )

        return EvaluationResult(
            category=category.name,
            membership_score=positive_votes / len(evaluations),
            property_scores={},  # Filled in by evaluate()
            similar_examples=[],
            feedback=feedback,
            confidence=avg_confidence,
            metadata={
                "consensus_mode": "majority",
                "num_judges": len(evaluations),
                "positive_votes": positive_votes,
                "agreement": matches,
            },
        )

    def _weighted_average(
        self, evaluations: List, category: CategoryDefinition
    ) -> EvaluationResult:
        """Weighted average of all judge scores."""
        # Calculate weighted scores
        total_weight = sum(self.weights)

        weighted_match_score = (
            sum(
                (1.0 if eval.category_match else 0.0) * weight
                for eval, weight in zip(evaluations, self.weights)
            )
            / total_weight
        )

        weighted_confidence = (
            sum(
                eval.confidence * weight
                for eval, weight in zip(evaluations, self.weights)
            )
            / total_weight
        )

        # Generate feedback
        feedback = (
            f"Weighted consensus ({len(evaluations)} judges): "
            f"membership score = {weighted_match_score:.2f}"
        )

        return EvaluationResult(
            category=category.name,
            membership_score=weighted_match_score,
            property_scores={},  # Filled in by evaluate()
            similar_examples=[],
            feedback=feedback,
            confidence=weighted_confidence,
            metadata={
                "consensus_mode": "weighted",
                "num_judges": len(evaluations),
                "weights": self.weights,
            },
        )

    def _strict_consensus(
        self, evaluations: List, category: CategoryDefinition
    ) -> EvaluationResult:
        """Requires 75% or more agreement for positive classification."""
        # Count positive votes
        positive_votes = sum(1 for eval in evaluations if eval.category_match)
        agreement_ratio = positive_votes / len(evaluations)
        matches = agreement_ratio >= 0.75

        # Average confidence
        avg_confidence = sum(eval.confidence for eval in evaluations) / len(evaluations)

        # Generate feedback
        feedback = (
            f"Strict consensus ({positive_votes}/{len(evaluations)} agree): "
            f"content {'matches' if matches else 'does not match'} category"
        )

        return EvaluationResult(
            category=category.name,
            # A score above 0.5 means a match, so stay at 0.5 below 75% agreement
            membership_score=agreement_ratio if matches else min(agreement_ratio, 0.5),
            property_scores={},  # Filled in by evaluate()
            similar_examples=[],
            feedback=feedback,
            confidence=avg_confidence,
            metadata={
                "consensus_mode": "strict",
                "num_judges": len(evaluations),
                "agreement_ratio": agreement_ratio,
                "agreement": matches,
            },
        )

    def _combine_scores(
        self, evaluations: List, use_weights: bool = False
    ) -> Dict[str, float]:
        """Combine property scores from multiple evaluations.

        Args:
            evaluations: List of ProviderResult objects with scores.
            use_weights: Whether to apply provider weights when averaging.

        Returns:
            Dictionary mapping property names to scores, averaged across all
            providers that evaluated each property.
        """
        combined = {}

        # Collect all property names
        all_properties = set()
        for eval in evaluations:
            if hasattr(eval, "scores") and eval.scores:
                all_properties.update(eval.scores.keys())

        # Average scores for each property
        for prop in all_properties:
            scores = []
            weights_to_use = []

            for i, eval in enumerate(evaluations):
                if hasattr(eval, "scores") and prop in eval.scores:
                    scores.append(eval.scores[prop])
                    if use_weights:
                        weights_to_use.append(self.weights[i])
                    else:
                        weights_to_use.append(1.0)

            if scores:
                if use_weights:
                    avg_score = sum(
                        s * w for s, w in zip(scores, weights_to_use)
                    ) / sum(weights_to_use)
                else:
                    avg_score = sum(scores) / len(scores)

                combined[prop] = avg_score

        return combined

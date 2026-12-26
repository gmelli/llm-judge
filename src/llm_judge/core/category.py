"""
Core category definitions for the LLM-as-Judge framework.
"""

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from types import FunctionType
from typing import Any, Callable, Dict, List, Optional, Tuple, Union


class PropertyType(Enum):
    """Types of characteristic properties for category membership."""

    NECESSARY = "necessary"  # Must be present for category membership
    SUFFICIENT = "sufficient"  # Alone determines category membership
    TYPICAL = "typical"  # Usually present but not required


@dataclass
class Range:
    """Represents a range of acceptable values."""

    min: Optional[float] = None
    max: Optional[float] = None

    def contains(self, value: float) -> bool:
        """Check if a value is within the range.

        Args:
            value: The value to check against the range bounds.

        Returns:
            True if the value is within the range (inclusive), False otherwise.

        Examples:
            >>> range_obj = Range(min=0.0, max=1.0)
            >>> range_obj.contains(0.5)
            True
            >>> range_obj.contains(1.5)
            False
        """
        if self.min is not None and value < self.min:
            return False
        if self.max is not None and value > self.max:
            return False
        return True


@dataclass(frozen=True)
class Placeholder:
    """A measurement function for a property that only a model can judge.

    It returns the same value for every text, so it measures nothing. The score that
    the model gives the property then decides whether the property is met.
    """

    value: Any

    def __call__(self, content: str) -> Any:
        """Return the value, whatever the text is."""
        return self.value


@dataclass
class CharacteristicProperty:
    """
    Formal property that must hold for category membership.
    """

    name: str  # e.g., "citation_density"
    property_type: PropertyType  # NECESSARY, SUFFICIENT, TYPICAL
    formal_definition: str  # Mathematical/logical definition
    measurement_function: Callable[[str], Any]  # How to measure this property
    threshold: Union[float, Range]  # Acceptable values
    weight: float = 1.0  # Importance in category determination

    def measure(self, content: str) -> Any:
        """Measure the property value for given content.

        Args:
            content: The text content to measure the property on.

        Returns:
            The measured property value, type depends on the measurement function.

        Raises:
            Exception: If the measurement function fails to execute.
        """
        return self.measurement_function(content)

    def meets_threshold(self, value: Any) -> bool:
        """Check if a value meets the threshold requirement.

        Args:
            value: The measured property value to check.

        Returns:
            True if the value meets the threshold requirements, False otherwise.

        Examples:
            >>> prop = CharacteristicProperty(name="test", threshold=0.5, ...)
            >>> prop.meets_threshold(0.7)  # Value >= threshold
            True
            >>> prop.meets_threshold(0.3)
            False
        """
        if isinstance(self.threshold, Range):
            return bool(self.threshold.contains(value))
        elif isinstance(self.threshold, (int, float)) and not isinstance(
            self.threshold, bool
        ):
            return bool(value >= self.threshold)
        else:
            return bool(value == self.threshold)


@dataclass
class Example:
    """
    Concrete example with annotations.
    """

    content: str  # The actual example
    category: str  # Which category it belongs to
    properties: Dict[str, Any] = field(default_factory=dict)  # Measured property values
    annotations: Dict[str, str] = field(default_factory=dict)  # Human explanations
    confidence: float = 1.0  # How exemplary this example is (0-1)
    source: str = ""  # Where example came from


@dataclass
class EvaluationRubric:
    """
    Category-specific evaluation criteria.
    """

    name: str
    description: str
    scoring_criteria: Dict[str, float]  # Criteria and their weights
    scale: tuple = (0, 1)  # Min and max scores

    def score(self, content: str, scores: Dict[str, float]) -> float:
        """
        Calculate overall score based on individual criteria scores.

        Args:
            content: The content to evaluate
            scores: Individual scores for each criterion

        Returns:
            Weighted average score normalized to scale
        """
        if not scores:
            return float(self.scale[0])

        total_weight = sum(self.scoring_criteria.values())
        if total_weight == 0:
            return float(self.scale[0])

        weighted_sum = sum(
            scores.get(criterion, 0) * weight
            for criterion, weight in self.scoring_criteria.items()
        )

        # Normalize to scale
        raw_score = weighted_sum / total_weight
        return float(self.scale[0] + raw_score * (self.scale[1] - self.scale[0]))


@dataclass
class CategoryDefinition:
    """
    Defines a category with formal characteristic properties and examples.
    """

    name: str  # e.g., "Academic Writing"
    description: str  # Human-readable description
    characteristic_properties: List[CharacteristicProperty]  # Formal properties
    positive_examples: List[Example] = field(default_factory=list)  # Exemplars
    negative_examples: List[Example] = field(default_factory=list)  # Counter-examples
    parent_category: Optional[str] = None  # Hierarchical organization
    evaluation_rubric: Optional[EvaluationRubric] = None  # Category-specific criteria
    metadata: Dict[str, Any] = field(default_factory=dict)  # Additional info

    def get_necessary_properties(self) -> List[CharacteristicProperty]:
        """Get all necessary properties for this category.

        Returns:
            List of CharacteristicProperty objects that are marked as NECESSARY.
            These properties must be satisfied for category membership.
        """
        return [
            prop
            for prop in self.characteristic_properties
            if prop.property_type == PropertyType.NECESSARY
        ]

    def get_sufficient_properties(self) -> List[CharacteristicProperty]:
        """Get all sufficient properties for this category.

        Returns:
            List of CharacteristicProperty objects that are marked as SUFFICIENT.
            Any one of these properties alone can determine category membership.
        """
        return [
            prop
            for prop in self.characteristic_properties
            if prop.property_type == PropertyType.SUFFICIENT
        ]

    def get_typical_properties(self) -> List[CharacteristicProperty]:
        """Get all typical properties for this category.

        Returns:
            List of CharacteristicProperty objects that are marked as TYPICAL.
            These properties are usually present but not strictly required.
        """
        return [
            prop
            for prop in self.characteristic_properties
            if prop.property_type == PropertyType.TYPICAL
        ]

    def add_property(self, property: CharacteristicProperty) -> None:
        """Add a new characteristic property to the category.

        Args:
            property: The CharacteristicProperty to add to this category.
        """
        self.characteristic_properties.append(property)

    def add_positive_example(self, example: Example) -> None:
        """Add a positive example to the category.

        Args:
            example: An Example object that demonstrates this category.
        """
        self.positive_examples.append(example)

    def add_negative_example(self, example: Example) -> None:
        """Add a negative example to the category.

        Args:
            example: An Example object that does not belong to this category.
        """
        self.negative_examples.append(example)


def _function_key(function: Any) -> Any:
    """Tell measurement functions apart, also when a category is built again."""
    if isinstance(function, Placeholder) or not callable(function):
        return repr(function)  # None, for one, leaves the property to the model
    if isinstance(function, FunctionType) and not (
        function.__closure__ or function.__defaults__ or function.__kwdefaults__
    ):
        return function.__code__  # Equal for the same lambda
    return function.__call__  # Compared by identity, and always hashable


def cache_key(content: str, category: CategoryDefinition) -> Tuple[Any, ...]:
    """Identify a text and everything that defines the category.

    Args:
        content: The text.
        category: The category. Its name alone does not tell whether it has changed.

    Returns:
        A key for a dictionary of results.
    """
    properties = category.characteristic_properties
    definition = {
        **vars(category),
        "characteristic_properties": [
            {**vars(prop), "measurement_function": None} for prop in properties
        ],
    }
    digest = hashlib.sha256(repr((content, definition)).encode("utf-8")).hexdigest()
    return (digest, *(_function_key(prop.measurement_function) for prop in properties))

"""
DatasetForge Filter Utilities

This module provides filtering functionality for dataset rows based on
filter configurations. Filters are used to select subsets of data from
HuggingFace datasets (e.g., Python code from The Stack).

Key Features:
    - Value matching (exact, list membership)
    - Range filtering (min/max for numeric values)
    - Callable filter functions
    - Filter validation

Filter Types:
    1. Value filter: Match exact value or one of multiple values
       filter:
         column: language
         value: Python
       
       filter:
         column: language
         value: [Python, JavaScript]
    
    2. Range filter: Match numeric values within a range
       filter:
         column: score
         min: 0.8
         max: 1.0

Usage:
    from datasetforge.utils.filters import apply_filter, create_filter_function
    from datasetforge.config import FilterConfig
    
    # Create filter config
    filter_config = FilterConfig(column="language", value="Python")
    
    # Apply to a single row
    if apply_filter(row, filter_config):
        process(row)
    
    # Create reusable filter function
    filter_fn = create_filter_function(filter_config)
    filtered_data = [row for row in data if filter_fn(row)]
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union
from dataclasses import dataclass

from datasetforge.config import FilterConfig
from datasetforge.logger import get_logger

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Type Aliases
# ============================================

FilterFunction = Callable[[dict[str, Any]], bool]
RowDict = dict[str, Any]

# ============================================
# Filter Matching
# ============================================


def apply_filter(
    row: RowDict,
    filter_config: Optional[FilterConfig],
) -> bool:
    """
    Check if a row matches the filter configuration.
    
    If no filter is provided, the row always matches.
    
    Args:
        row: Data row as dictionary
        filter_config: Filter configuration (or None)
        
    Returns:
        True if row matches filter, False otherwise
        
    Example:
        >>> row = {"language": "Python", "content": "print('hello')"}
        >>> filter_config = FilterConfig(column="language", value="Python")
        >>> apply_filter(row, filter_config)
        True
        >>> filter_config = FilterConfig(column="language", value="Java")
        >>> apply_filter(row, filter_config)
        False
    """
    # No filter = match all
    if filter_config is None:
        return True
    
    # Check column exists
    if filter_config.column not in row:
        logger.debug(f"Filter column '{filter_config.column}' not in row")
        return False
    
    value = row[filter_config.column]
    
    # Value-based filtering
    if filter_config.value is not None:
        return _match_value(value, filter_config.value)
    
    # Range-based filtering
    if filter_config.min is not None or filter_config.max is not None:
        return _match_range(value, filter_config.min, filter_config.max)
    
    # No conditions = match all
    return True


def _match_value(
    row_value: Any,
    filter_value: Union[str, list[str]],
) -> bool:
    """
    Match a row value against a filter value.
    
    Args:
        row_value: Value from the row
        filter_value: Value(s) to match against
        
    Returns:
        True if matches, False otherwise
    """
    if isinstance(filter_value, list):
        # Match any value in list
        return row_value in filter_value
    else:
        # Exact match
        return row_value == filter_value


def _match_range(
    row_value: Any,
    min_value: Optional[float],
    max_value: Optional[float],
) -> bool:
    """
    Match a row value against a numeric range.
    
    Args:
        row_value: Value from the row
        min_value: Minimum value (inclusive) or None
        max_value: Maximum value (inclusive) or None
        
    Returns:
        True if value is within range, False otherwise
    """
    try:
        numeric_value = float(row_value)
    except (TypeError, ValueError):
        logger.debug(f"Cannot convert '{row_value}' to numeric for range filter")
        return False
    
    if min_value is not None and numeric_value < min_value:
        return False
    
    if max_value is not None and numeric_value > max_value:
        return False
    
    return True


# ============================================
# Filter Function Factory
# ============================================


def create_filter_function(
    filter_config: Optional[FilterConfig],
) -> FilterFunction:
    """
    Create a reusable filter function from a filter configuration.
    
    This is more efficient than calling apply_filter repeatedly
    when filtering many rows.
    
    Args:
        filter_config: Filter configuration (or None)
        
    Returns:
        Function that takes a row and returns True if it matches
        
    Example:
        >>> filter_config = FilterConfig(column="language", value="Python")
        >>> filter_fn = create_filter_function(filter_config)
        >>> filter_fn({"language": "Python"})
        True
        >>> filter_fn({"language": "Java"})
        False
    """
    # No filter = match all
    if filter_config is None:
        return lambda row: True
    
    column = filter_config.column
    
    # Value-based filter
    if filter_config.value is not None:
        filter_value = filter_config.value
        
        if isinstance(filter_value, list):
            # Set for O(1) lookup
            value_set = set(filter_value)
            return lambda row: row.get(column) in value_set
        else:
            return lambda row: row.get(column) == filter_value
    
    # Range-based filter
    min_val = filter_config.min
    max_val = filter_config.max
    
    def range_filter(row: RowDict) -> bool:
        value = row.get(column)
        if value is None:
            return False
        try:
            numeric = float(value)
            if min_val is not None and numeric < min_val:
                return False
            if max_val is not None and numeric > max_val:
                return False
            return True
        except (TypeError, ValueError):
            return False
    
    return range_filter


# ============================================
# Filter Matcher Class
# ============================================


class FilterMatcher:
    """
    Reusable filter matcher for applying filters to many rows.
    
    This class caches the filter function for efficiency and
    tracks statistics about matched/filtered rows.
    
    Attributes:
        filter_config: The filter configuration
        matched: Number of rows that matched
        filtered: Number of rows that were filtered out
    
    Example:
        matcher = FilterMatcher(filter_config)
        
        for row in data:
            if matcher.matches(row):
                process(row)
        
        print(f"Matched: {matcher.matched}, Filtered: {matcher.filtered}")
    """
    
    def __init__(self, filter_config: Optional[FilterConfig]):
        """
        Initialize the filter matcher.
        
        Args:
            filter_config: Filter configuration (or None)
        """
        self.filter_config = filter_config
        self._filter_fn = create_filter_function(filter_config)
        self.matched = 0
        self.filtered = 0
    
    def matches(self, row: RowDict) -> bool:
        """
        Check if a row matches the filter.
        
        Also updates matched/filtered counters.
        
        Args:
            row: Data row to check
            
        Returns:
            True if row matches, False otherwise
        """
        if self._filter_fn(row):
            self.matched += 1
            return True
        else:
            self.filtered += 1
            return False
    
    def reset_stats(self) -> None:
        """Reset the matched/filtered counters."""
        self.matched = 0
        self.filtered = 0
    
    @property
    def total(self) -> int:
        """Total rows processed."""
        return self.matched + self.filtered
    
    @property
    def match_rate(self) -> float:
        """Percentage of rows that matched."""
        if self.total == 0:
            return 0.0
        return (self.matched / self.total) * 100
    
    def __repr__(self) -> str:
        return (
            f"FilterMatcher(matched={self.matched}, "
            f"filtered={self.filtered}, "
            f"rate={self.match_rate:.1f}%)"
        )


# ============================================
# Filter Validation
# ============================================


def validate_filter_config(
    filter_config: FilterConfig,
    available_columns: Optional[list[str]] = None,
) -> list[str]:
    """
    Validate a filter configuration.
    
    Args:
        filter_config: Filter configuration to validate
        available_columns: List of available columns (if known)
        
    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []
    
    # Check column name
    if not filter_config.column:
        errors.append("Filter column name is required")
    
    # Check column exists (if columns are known)
    if available_columns and filter_config.column not in available_columns:
        errors.append(
            f"Filter column '{filter_config.column}' not found. "
            f"Available: {available_columns}"
        )
    
    # Check that at least one condition is specified
    has_value = filter_config.value is not None
    has_range = filter_config.min is not None or filter_config.max is not None
    
    if not has_value and not has_range:
        errors.append(
            "Filter must specify 'value', 'min', or 'max'"
        )
    
    # Check for conflicting conditions
    if has_value and has_range:
        errors.append(
            "Filter cannot have both 'value' and 'min'/'max'"
        )
    
    # Validate range values
    if filter_config.min is not None and filter_config.max is not None:
        if filter_config.min > filter_config.max:
            errors.append(
                f"Filter min ({filter_config.min}) cannot exceed "
                f"max ({filter_config.max})"
            )
    
    return errors


# ============================================
# Compound Filters
# ============================================


def combine_filters(
    filters: list[FilterConfig],
    mode: str = "and",
) -> FilterFunction:
    """
    Combine multiple filters into a single filter function.
    
    Args:
        filters: List of filter configurations
        mode: Combination mode - "and" (all must match) or "or" (any must match)
        
    Returns:
        Combined filter function
        
    Example:
        >>> filters = [
        ...     FilterConfig(column="language", value="Python"),
        ...     FilterConfig(column="score", min=0.8),
        ... ]
        >>> combined = combine_filters(filters, mode="and")
        >>> combined({"language": "Python", "score": 0.9})
        True
    """
    if not filters:
        return lambda row: True
    
    filter_fns = [create_filter_function(f) for f in filters]
    
    if mode == "and":
        return lambda row: all(fn(row) for fn in filter_fns)
    elif mode == "or":
        return lambda row: any(fn(row) for fn in filter_fns)
    else:
        raise ValueError(f"Unknown filter mode: {mode}")


def create_text_length_filter(
    text_column: str = "text",
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> FilterFunction:
    """
    Create a filter based on text length.
    
    Args:
        text_column: Name of the text column
        min_length: Minimum text length (characters)
        max_length: Maximum text length (characters)
        
    Returns:
        Filter function
    """
    def filter_fn(row: RowDict) -> bool:
        text = row.get(text_column)
        if text is None:
            return False
        
        if not isinstance(text, str):
            text = str(text)
        
        length = len(text)
        
        if min_length is not None and length < min_length:
            return False
        
        if max_length is not None and length > max_length:
            return False
        
        return True
    
    return filter_fn


def create_not_empty_filter(
    columns: list[str],
) -> FilterFunction:
    """
    Create a filter that requires specified columns to be non-empty.
    
    Args:
        columns: List of column names that must be non-empty
        
    Returns:
        Filter function
    """
    def filter_fn(row: RowDict) -> bool:
        for column in columns:
            value = row.get(column)
            if value is None:
                return False
            if isinstance(value, str) and not value.strip():
                return False
            if isinstance(value, (list, dict)) and not value:
                return False
        return True
    
    return filter_fn
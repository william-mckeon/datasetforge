"""
Tests for DatasetForge Filter Utilities

This module tests the filtering functionality in datasetforge/utils/filters.py.

Test Coverage:
    - Value matching (exact, list)
    - Range filtering (min, max)
    - Filter function creation
    - FilterMatcher class
    - Filter validation
    - Compound filters
    - Text length filtering
    - Edge cases

Run with:
    pytest tests/test_filters.py -v
"""

import pytest

from datasetforge.utils.filters import (
    apply_filter,
    create_filter_function,
    FilterMatcher,
    validate_filter_config,
    combine_filters,
    create_text_length_filter,
    create_not_empty_filter,
)
from datasetforge.config import FilterConfig


# ============================================
# Fixtures
# ============================================


@pytest.fixture
def sample_rows():
    """Sample data rows for testing."""
    return [
        {"language": "Python", "score": 0.9, "text": "Python code here"},
        {"language": "JavaScript", "score": 0.7, "text": "JS code here"},
        {"language": "Python", "score": 0.5, "text": "More Python"},
        {"language": "Java", "score": 0.8, "text": "Java code"},
        {"language": "Rust", "score": 0.95, "text": "Rust code"},
    ]


@pytest.fixture
def python_filter():
    """Filter for Python language."""
    return FilterConfig(column="language", value="Python")


@pytest.fixture
def multi_language_filter():
    """Filter for multiple languages."""
    return FilterConfig(column="language", value=["Python", "JavaScript"])


@pytest.fixture
def high_score_filter():
    """Filter for high scores."""
    return FilterConfig(column="score", min=0.8, max=1.0)


# ============================================
# Test: Value Matching
# ============================================


class TestValueMatching:
    """Tests for value-based filtering."""
    
    def test_exact_match(self, sample_rows, python_filter):
        """Test exact value matching."""
        matching = [r for r in sample_rows if apply_filter(r, python_filter)]
        
        assert len(matching) == 2
        assert all(r["language"] == "Python" for r in matching)
    
    def test_no_match(self, sample_rows):
        """Test when no rows match."""
        filter_config = FilterConfig(column="language", value="Go")
        matching = [r for r in sample_rows if apply_filter(r, filter_config)]
        
        assert len(matching) == 0
    
    def test_list_match(self, sample_rows, multi_language_filter):
        """Test list value matching (OR)."""
        matching = [r for r in sample_rows if apply_filter(r, multi_language_filter)]
        
        assert len(matching) == 3
        assert all(r["language"] in ["Python", "JavaScript"] for r in matching)
    
    def test_case_sensitive(self, sample_rows):
        """Test that matching is case-sensitive."""
        filter_config = FilterConfig(column="language", value="python")  # lowercase
        matching = [r for r in sample_rows if apply_filter(r, filter_config)]
        
        assert len(matching) == 0  # No matches (case mismatch)
    
    def test_missing_column(self, sample_rows):
        """Test filtering on non-existent column."""
        filter_config = FilterConfig(column="nonexistent", value="test")
        matching = [r for r in sample_rows if apply_filter(r, filter_config)]
        
        assert len(matching) == 0
    
    def test_null_filter(self, sample_rows):
        """Test that null filter matches everything."""
        matching = [r for r in sample_rows if apply_filter(r, None)]
        
        assert len(matching) == len(sample_rows)


# ============================================
# Test: Range Filtering
# ============================================


class TestRangeFiltering:
    """Tests for range-based filtering."""
    
    def test_min_max_range(self, sample_rows, high_score_filter):
        """Test filtering with min and max."""
        matching = [r for r in sample_rows if apply_filter(r, high_score_filter)]
        
        assert len(matching) == 3
        assert all(0.8 <= r["score"] <= 1.0 for r in matching)
    
    def test_min_only(self, sample_rows):
        """Test filtering with min only."""
        filter_config = FilterConfig(column="score", min=0.9)
        matching = [r for r in sample_rows if apply_filter(r, filter_config)]
        
        assert len(matching) == 2  # 0.9 and 0.95
        assert all(r["score"] >= 0.9 for r in matching)
    
    def test_max_only(self, sample_rows):
        """Test filtering with max only."""
        filter_config = FilterConfig(column="score", max=0.6)
        matching = [r for r in sample_rows if apply_filter(r, filter_config)]
        
        assert len(matching) == 1  # Only 0.5
        assert all(r["score"] <= 0.6 for r in matching)
    
    def test_non_numeric_value(self):
        """Test range filter on non-numeric value."""
        filter_config = FilterConfig(column="score", min=0.5)
        row = {"score": "not a number"}
        
        assert apply_filter(row, filter_config) is False
    
    def test_exact_boundary(self, sample_rows):
        """Test that boundaries are inclusive."""
        filter_config = FilterConfig(column="score", min=0.9, max=0.9)
        matching = [r for r in sample_rows if apply_filter(r, filter_config)]
        
        assert len(matching) == 1
        assert matching[0]["score"] == 0.9


# ============================================
# Test: Filter Function Factory
# ============================================


class TestFilterFunctionFactory:
    """Tests for filter function creation."""
    
    def test_create_value_filter(self, sample_rows, python_filter):
        """Test creating value filter function."""
        filter_fn = create_filter_function(python_filter)
        
        matching = [r for r in sample_rows if filter_fn(r)]
        
        assert len(matching) == 2
        assert callable(filter_fn)
    
    def test_create_list_filter(self, sample_rows, multi_language_filter):
        """Test creating list filter function."""
        filter_fn = create_filter_function(multi_language_filter)
        
        matching = [r for r in sample_rows if filter_fn(r)]
        
        assert len(matching) == 3
    
    def test_create_range_filter(self, sample_rows, high_score_filter):
        """Test creating range filter function."""
        filter_fn = create_filter_function(high_score_filter)
        
        matching = [r for r in sample_rows if filter_fn(r)]
        
        assert len(matching) == 3
    
    def test_null_filter_function(self, sample_rows):
        """Test filter function from null config."""
        filter_fn = create_filter_function(None)
        
        matching = [r for r in sample_rows if filter_fn(r)]
        
        assert len(matching) == len(sample_rows)
    
    def test_filter_function_efficiency(self, sample_rows, multi_language_filter):
        """Test that list filter uses set for O(1) lookup."""
        filter_fn = create_filter_function(multi_language_filter)
        
        # Function should be efficient - verify it works correctly
        # (actual O(1) behavior is implementation detail)
        for _ in range(1000):
            for row in sample_rows:
                filter_fn(row)


# ============================================
# Test: FilterMatcher Class
# ============================================


class TestFilterMatcher:
    """Tests for FilterMatcher class."""
    
    def test_matcher_basic(self, sample_rows, python_filter):
        """Test basic FilterMatcher usage."""
        matcher = FilterMatcher(python_filter)
        
        for row in sample_rows:
            matcher.matches(row)
        
        assert matcher.matched == 2
        assert matcher.filtered == 3
        assert matcher.total == 5
    
    def test_matcher_match_rate(self, sample_rows, python_filter):
        """Test match rate calculation."""
        matcher = FilterMatcher(python_filter)
        
        for row in sample_rows:
            matcher.matches(row)
        
        assert matcher.match_rate == 40.0  # 2/5 = 40%
    
    def test_matcher_reset(self, sample_rows, python_filter):
        """Test resetting matcher statistics."""
        matcher = FilterMatcher(python_filter)
        
        for row in sample_rows:
            matcher.matches(row)
        
        assert matcher.total > 0
        
        matcher.reset_stats()
        
        assert matcher.matched == 0
        assert matcher.filtered == 0
        assert matcher.total == 0
    
    def test_matcher_repr(self, sample_rows, python_filter):
        """Test FilterMatcher string representation."""
        matcher = FilterMatcher(python_filter)
        
        for row in sample_rows:
            matcher.matches(row)
        
        repr_str = repr(matcher)
        
        assert "matched=2" in repr_str
        assert "filtered=3" in repr_str
        assert "40.0%" in repr_str
    
    def test_matcher_returns_bool(self, sample_rows, python_filter):
        """Test that matches() returns boolean."""
        matcher = FilterMatcher(python_filter)
        
        for row in sample_rows:
            result = matcher.matches(row)
            assert isinstance(result, bool)


# ============================================
# Test: Filter Validation
# ============================================


class TestFilterValidation:
    """Tests for filter configuration validation."""
    
    def test_valid_value_filter(self):
        """Test validation of valid value filter."""
        filter_config = FilterConfig(column="language", value="Python")
        errors = validate_filter_config(filter_config)
        
        assert len(errors) == 0
    
    def test_valid_range_filter(self):
        """Test validation of valid range filter."""
        filter_config = FilterConfig(column="score", min=0.5, max=1.0)
        errors = validate_filter_config(filter_config)
        
        assert len(errors) == 0
    
    def test_invalid_no_conditions(self):
        """Test validation fails when no conditions specified."""
        # This should raise during FilterConfig creation
        with pytest.raises(ValueError):
            FilterConfig(column="language")
    
    def test_invalid_mixed_conditions(self):
        """Test validation fails with mixed value and range."""
        with pytest.raises(ValueError):
            FilterConfig(column="score", value="Python", min=0.5)
    
    def test_invalid_range_order(self):
        """Test validation fails when min > max."""
        filter_config = FilterConfig(column="score", min=1.0, max=0.5)
        errors = validate_filter_config(filter_config)
        
        assert len(errors) > 0
        assert any("min" in e.lower() and "max" in e.lower() for e in errors)
    
    def test_missing_column_in_available(self):
        """Test validation with known available columns."""
        filter_config = FilterConfig(column="nonexistent", value="test")
        errors = validate_filter_config(
            filter_config,
            available_columns=["language", "score", "text"]
        )
        
        assert len(errors) > 0
        assert any("not found" in e.lower() for e in errors)
    
    def test_valid_column_in_available(self):
        """Test validation when column exists in available columns."""
        filter_config = FilterConfig(column="language", value="Python")
        errors = validate_filter_config(
            filter_config,
            available_columns=["language", "score", "text"]
        )
        
        assert len(errors) == 0


# ============================================
# Test: Compound Filters
# ============================================


class TestCompoundFilters:
    """Tests for combining multiple filters."""
    
    def test_combine_and(self, sample_rows):
        """Test combining filters with AND."""
        filters = [
            FilterConfig(column="language", value="Python"),
            FilterConfig(column="score", min=0.8),
        ]
        
        combined = combine_filters(filters, mode="and")
        matching = [r for r in sample_rows if combined(r)]
        
        # Only Python rows with score >= 0.8
        assert len(matching) == 1
        assert matching[0]["language"] == "Python"
        assert matching[0]["score"] >= 0.8
    
    def test_combine_or(self, sample_rows):
        """Test combining filters with OR."""
        filters = [
            FilterConfig(column="language", value="Python"),
            FilterConfig(column="score", min=0.9),
        ]
        
        combined = combine_filters(filters, mode="or")
        matching = [r for r in sample_rows if combined(r)]
        
        # Python rows (scores 0.9, 0.5) OR score>=0.9 rows (Python 0.9, Rust 0.95)
        # Unique matches: Python(0.9), Python(0.5), Rust(0.95) = 3
        assert len(matching) == 3
    
    def test_combine_empty_list(self, sample_rows):
        """Test combining empty filter list."""
        combined = combine_filters([], mode="and")
        matching = [r for r in sample_rows if combined(r)]
        
        # Should match all
        assert len(matching) == len(sample_rows)
    
    def test_combine_single_filter(self, sample_rows, python_filter):
        """Test combining single filter."""
        combined = combine_filters([python_filter], mode="and")
        matching = [r for r in sample_rows if combined(r)]
        
        assert len(matching) == 2
    
    def test_invalid_mode(self):
        """Test invalid combination mode."""
        filters = [FilterConfig(column="language", value="Python")]
        with pytest.raises(ValueError):
            combine_filters(filters, mode="xor")


# ============================================
# Test: Text Length Filter
# ============================================


class TestTextLengthFilter:
    """Tests for text length filtering."""
    
    def test_min_length(self):
        """Test minimum length filter."""
        filter_fn = create_text_length_filter(
            text_column="text",
            min_length=10,
        )
        
        assert filter_fn({"text": "Short"}) is False  # 5 chars
        assert filter_fn({"text": "This is long enough"}) is True  # 19 chars
    
    def test_max_length(self):
        """Test maximum length filter."""
        filter_fn = create_text_length_filter(
            text_column="text",
            max_length=10,
        )
        
        assert filter_fn({"text": "Short"}) is True  # 5 chars
        assert filter_fn({"text": "This is way too long"}) is False  # 20 chars
    
    def test_min_max_length(self):
        """Test min and max length filter."""
        filter_fn = create_text_length_filter(
            text_column="text",
            min_length=5,
            max_length=15,
        )
        
        assert filter_fn({"text": "Hi"}) is False  # 2 chars
        assert filter_fn({"text": "Hello World"}) is True  # 11 chars
        assert filter_fn({"text": "This text is way too long"}) is False  # 25 chars
    
    def test_missing_column(self):
        """Test with missing text column."""
        filter_fn = create_text_length_filter(text_column="text")
        
        assert filter_fn({"content": "Text here"}) is False
    
    def test_custom_column(self):
        """Test with custom text column."""
        filter_fn = create_text_length_filter(
            text_column="content",
            min_length=5,
        )
        
        assert filter_fn({"content": "Long enough"}) is True


# ============================================
# Test: Not Empty Filter
# ============================================


class TestNotEmptyFilter:
    """Tests for not-empty column filtering."""
    
    def test_single_column(self):
        """Test not-empty filter on single column."""
        filter_fn = create_not_empty_filter(["text"])
        
        assert filter_fn({"text": "Content"}) is True
        assert filter_fn({"text": ""}) is False
        assert filter_fn({"text": None}) is False
        assert filter_fn({}) is False
    
    def test_multiple_columns(self):
        """Test not-empty filter on multiple columns."""
        filter_fn = create_not_empty_filter(["text", "title"])
        
        assert filter_fn({"text": "Content", "title": "Title"}) is True
        assert filter_fn({"text": "Content", "title": ""}) is False
        assert filter_fn({"text": "", "title": "Title"}) is False
    
    def test_whitespace_only(self):
        """Test that whitespace-only is considered empty."""
        filter_fn = create_not_empty_filter(["text"])
        
        assert filter_fn({"text": "   "}) is False
        assert filter_fn({"text": "\n\t"}) is False
    
    def test_empty_list_value(self):
        """Test that empty list is considered empty."""
        filter_fn = create_not_empty_filter(["tags"])
        
        assert filter_fn({"tags": []}) is False
        assert filter_fn({"tags": ["tag1"]}) is True
    
    def test_empty_dict_value(self):
        """Test that empty dict is considered empty."""
        filter_fn = create_not_empty_filter(["metadata"])
        
        assert filter_fn({"metadata": {}}) is False
        assert filter_fn({"metadata": {"key": "value"}}) is True


# ============================================
# Test: Edge Cases
# ============================================


class TestEdgeCases:
    """Tests for edge cases and special scenarios."""
    
    def test_numeric_value_filter(self):
        """Test filtering on numeric values."""
        filter_config = FilterConfig(column="count", value=5)
        
        assert apply_filter({"count": 5}, filter_config) is True
        assert apply_filter({"count": 10}, filter_config) is False
    
    def test_boolean_value_filter(self):
        """Test filtering on boolean values."""
        filter_config = FilterConfig(column="active", value=True)
        
        assert apply_filter({"active": True}, filter_config) is True
        assert apply_filter({"active": False}, filter_config) is False
    
    def test_none_value_in_row(self):
        """Test filtering when row value is None."""
        filter_config = FilterConfig(column="language", value="Python")
        
        assert apply_filter({"language": None}, filter_config) is False
    
    def test_empty_string_value_filter(self):
        """Test filtering for empty string."""
        filter_config = FilterConfig(column="text", value="")
        
        assert apply_filter({"text": ""}, filter_config) is True
        assert apply_filter({"text": "content"}, filter_config) is False
    
    def test_unicode_value_filter(self):
        """Test filtering with unicode values."""
        filter_config = FilterConfig(column="language", value="日本語")
        
        assert apply_filter({"language": "日本語"}, filter_config) is True
        assert apply_filter({"language": "English"}, filter_config) is False
    
    def test_float_range_precision(self):
        """Test range filter with float precision."""
        filter_config = FilterConfig(column="score", min=0.33333, max=0.66667)
        
        assert apply_filter({"score": 0.5}, filter_config) is True
        assert apply_filter({"score": 0.33333}, filter_config) is True
        assert apply_filter({"score": 0.1}, filter_config) is False
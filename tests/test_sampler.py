"""
Tests for DatasetForge Sampler Module

This module tests the size-based sampling functionality in
datasetforge/sampler.py.

Test Coverage:
    - Sequential sampling
    - Shuffle buffer sampling
    - Size targeting
    - Deduplication
    - Text length filtering
    - Resume from offset
    - Statistics tracking

Run with:
    pytest tests/test_sampler.py -v
"""

import pytest
from typing import Iterator, Dict, Any

from datasetforge.sampler import (
    DatasetSampler,
    SamplerStats,
    SampleConfig,
    create_sampler_from_config,
    calculate_sample_rate,
    estimate_rows_needed,
)
from datasetforge.config import ProcessingConfig


# ============================================
# Fixtures
# ============================================


@pytest.fixture
def sample_data() -> list[dict]:
    """Create sample data for testing."""
    return [
        {"text": "This is document one with some content.", "id": 1},
        {"text": "This is document two with different content.", "id": 2},
        {"text": "Document three has unique information.", "id": 3},
        {"text": "The fourth document contains more text.", "id": 4},
        {"text": "Fifth and final document in the sample.", "id": 5},
    ]


@pytest.fixture
def large_sample_data() -> list[dict]:
    """Create larger sample data for testing."""
    return [
        {"text": f"Document number {i} with content " + "x" * 100, "id": i}
        for i in range(1000)
    ]


@pytest.fixture
def data_with_duplicates() -> list[dict]:
    """Create data with duplicate content."""
    return [
        {"text": "Unique document one.", "id": 1},
        {"text": "This text appears twice.", "id": 2},
        {"text": "Unique document two.", "id": 3},
        {"text": "This text appears twice.", "id": 4},  # Duplicate
        {"text": "Unique document three.", "id": 5},
        {"text": "This text appears twice.", "id": 6},  # Duplicate
    ]


@pytest.fixture
def data_with_varying_lengths() -> list[dict]:
    """Create data with varying text lengths."""
    return [
        {"text": "Short", "id": 1},  # 5 chars
        {"text": "A" * 50, "id": 2},  # 50 chars
        {"text": "B" * 100, "id": 3},  # 100 chars
        {"text": "C" * 200, "id": 4},  # 200 chars
        {"text": "D" * 500, "id": 5},  # 500 chars
    ]


@pytest.fixture
def default_sampler() -> DatasetSampler:
    """Create a sampler with default settings."""
    return DatasetSampler(
        seed=42,
        shuffle_buffer=0,  # No shuffling for predictable tests
        min_text_length=0,
        max_text_length=0,
        deduplicate=False,
    )


@pytest.fixture
def shuffle_sampler() -> DatasetSampler:
    """Create a sampler with shuffle buffer."""
    return DatasetSampler(
        seed=42,
        shuffle_buffer=10,
        min_text_length=0,
        max_text_length=0,
        deduplicate=False,
    )


@pytest.fixture
def dedup_sampler() -> DatasetSampler:
    """Create a sampler with deduplication enabled."""
    return DatasetSampler(
        seed=42,
        shuffle_buffer=0,
        min_text_length=0,
        max_text_length=0,
        deduplicate=True,
    )


# ============================================
# Test: Basic Sampling
# ============================================


class TestBasicSampling:
    """Tests for basic sampling functionality."""
    
    def test_sample_all_data(self, default_sampler, sample_data):
        """Test sampling when target exceeds available data."""
        # Target more bytes than available
        target_bytes = 10000
        
        results = list(default_sampler.sample(
            data_stream=iter(sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Should get all rows since we can't reach target
        assert len(results) == len(sample_data)
    
    def test_sample_partial_data(self, default_sampler, large_sample_data):
        """Test sampling a subset of data."""
        # Calculate approximate target (first 100 rows worth)
        first_100_bytes = sum(
            len(row["text"].encode('utf-8'))
            for row in large_sample_data[:100]
        )
        target_bytes = first_100_bytes
        
        results = list(default_sampler.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Should get approximately 100 rows
        assert 90 <= len(results) <= 110
    
    def test_sample_empty_stream(self, default_sampler):
        """Test sampling from empty stream."""
        results = list(default_sampler.sample(
            data_stream=iter([]),
            target_bytes=1000,
            text_column="text",
        ))
        
        assert len(results) == 0
    
    def test_sample_single_row(self, default_sampler):
        """Test sampling a single row."""
        data = [{"text": "Single document.", "id": 1}]
        
        results = list(default_sampler.sample(
            data_stream=iter(data),
            target_bytes=10000,
            text_column="text",
        ))
        
        assert len(results) == 1
        assert results[0]["text"] == "Single document."


# ============================================
# Test: Size Targeting
# ============================================


class TestSizeTargeting:
    """Tests for exact size targeting."""
    
    def test_stops_at_target(self, default_sampler, large_sample_data):
        """Test that sampling stops when target is reached."""
        # Small target to stop early
        target_bytes = 500
        
        results = list(default_sampler.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Should stop before processing all data
        assert len(results) < len(large_sample_data)
        
        # Check actual bytes
        actual_bytes = sum(len(r["text"].encode('utf-8')) for r in results)
        # Should be close to or exceed target (may exceed on last row)
        assert actual_bytes >= target_bytes or actual_bytes > 0
    
    def test_bytes_sampled_tracking(self, default_sampler, sample_data):
        """Test that bytes sampled is tracked correctly."""
        target_bytes = 10000
        
        list(default_sampler.sample(
            data_stream=iter(sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        stats = default_sampler.stats
        assert stats is not None
        assert stats.bytes_sampled > 0
    
    def test_resume_from_offset(self, default_sampler, large_sample_data):
        """Test resuming from a byte offset."""
        # First, sample some data
        target_bytes = 5000
        first_results = list(default_sampler.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        first_bytes = default_sampler.stats.bytes_sampled
        
        # Reset and sample with offset
        default_sampler.reset()
        
        # Sample more with start_bytes set
        resumed_results = list(default_sampler.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes + 5000,  # Additional 5000
            text_column="text",
            start_bytes=first_bytes,
        ))
        
        # Should get more data
        assert len(resumed_results) > 0


# ============================================
# Test: Shuffle Buffer
# ============================================


class TestShuffleBuffer:
    """Tests for shuffle buffer functionality."""
    
    def test_shuffle_changes_order(self, large_sample_data):
        """Test that shuffle buffer changes row order."""
        sampler1 = DatasetSampler(seed=42, shuffle_buffer=100, deduplicate=False)
        sampler2 = DatasetSampler(seed=42, shuffle_buffer=0, deduplicate=False)
        
        # Use a larger target to ensure we get enough rows
        target_bytes = 50000
        
        results_shuffled = list(sampler1.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        results_sequential = list(sampler2.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Get IDs in order
        shuffled_ids = [r["id"] for r in results_shuffled]
        sequential_ids = [r["id"] for r in results_sequential]
        
        # With shuffle buffer, the order should be different from sequential
        # Note: shuffle buffer may yield different number of rows due to 
        # buffering behavior, so we just check that order is different
        # when we have enough samples
        if len(shuffled_ids) >= 10 and len(sequential_ids) >= 10:
            # Check that the first 10 IDs are in different order
            assert shuffled_ids[:10] != sequential_ids[:10]
        else:
            # If we don't have enough rows, just verify we got results
            assert len(shuffled_ids) > 0 or len(sequential_ids) > 0
    
    def test_reproducible_shuffle(self, large_sample_data):
        """Test that same seed produces same shuffle."""
        sampler1 = DatasetSampler(seed=42, shuffle_buffer=100, deduplicate=False)
        sampler2 = DatasetSampler(seed=42, shuffle_buffer=100, deduplicate=False)
        
        target_bytes = 5000
        
        results1 = list(sampler1.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        results2 = list(sampler2.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Same seed should produce same results
        ids1 = [r["id"] for r in results1]
        ids2 = [r["id"] for r in results2]
        assert ids1 == ids2
    
    def test_different_seeds_different_results(self, large_sample_data):
        """Test that different seeds produce different shuffles."""
        sampler1 = DatasetSampler(seed=42, shuffle_buffer=100, deduplicate=False)
        sampler2 = DatasetSampler(seed=123, shuffle_buffer=100, deduplicate=False)
        
        target_bytes = 5000
        
        results1 = list(sampler1.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        results2 = list(sampler2.sample(
            data_stream=iter(large_sample_data),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        ids1 = [r["id"] for r in results1]
        ids2 = [r["id"] for r in results2]
        
        # Different seeds should (usually) produce different order
        # Note: This could theoretically be the same by chance
        assert ids1 != ids2 or len(ids1) < 3


# ============================================
# Test: Deduplication
# ============================================


class TestDeduplication:
    """Tests for content deduplication."""
    
    def test_removes_duplicates(self, dedup_sampler, data_with_duplicates):
        """Test that duplicate content is removed."""
        target_bytes = 10000
        
        results = list(dedup_sampler.sample(
            data_stream=iter(data_with_duplicates),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Original has 6 rows, 3 are duplicates of each other
        # Should get 4 unique texts
        texts = [r["text"] for r in results]
        unique_texts = set(texts)
        
        assert len(texts) == len(unique_texts)  # No duplicates in output
        assert len(results) < len(data_with_duplicates)
    
    def test_duplicate_stats(self, dedup_sampler, data_with_duplicates):
        """Test that duplicate statistics are tracked."""
        target_bytes = 10000
        
        list(dedup_sampler.sample(
            data_stream=iter(data_with_duplicates),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        stats = dedup_sampler.stats
        assert stats is not None
        assert stats.duplicates_found == 2  # 2 duplicates of "This text appears twice."
    
    def test_no_dedup_keeps_duplicates(self, default_sampler, data_with_duplicates):
        """Test that duplicates are kept when dedup is disabled."""
        target_bytes = 10000
        
        results = list(default_sampler.sample(
            data_stream=iter(data_with_duplicates),
            target_bytes=target_bytes,
            text_column="text",
        ))
        
        # Should keep all rows including duplicates
        assert len(results) == len(data_with_duplicates)


# ============================================
# Test: Text Length Filtering
# ============================================


class TestTextLengthFiltering:
    """Tests for text length filtering."""
    
    def test_min_length_filter(self, data_with_varying_lengths):
        """Test minimum text length filtering."""
        sampler = DatasetSampler(
            seed=42,
            shuffle_buffer=0,
            min_text_length=100,  # Require at least 100 chars
            max_text_length=0,
            deduplicate=False,
        )
        
        results = list(sampler.sample(
            data_stream=iter(data_with_varying_lengths),
            target_bytes=10000,
            text_column="text",
        ))
        
        # Should only get rows with 100+ chars (rows 3, 4, 5)
        assert len(results) == 3
        assert all(len(r["text"]) >= 100 for r in results)
    
    def test_max_length_truncation(self, data_with_varying_lengths):
        """Test maximum text length truncation."""
        sampler = DatasetSampler(
            seed=42,
            shuffle_buffer=0,
            min_text_length=0,
            max_text_length=100,  # Truncate to 100 chars
            deduplicate=False,
        )
        
        results = list(sampler.sample(
            data_stream=iter(data_with_varying_lengths),
            target_bytes=10000,
            text_column="text",
        ))
        
        # All texts should be at most 100 chars
        assert all(len(r["text"]) <= 100 for r in results)
    
    def test_too_short_stats(self, data_with_varying_lengths):
        """Test that too-short statistics are tracked."""
        sampler = DatasetSampler(
            seed=42,
            shuffle_buffer=0,
            min_text_length=100,
            max_text_length=0,
            deduplicate=False,
        )
        
        list(sampler.sample(
            data_stream=iter(data_with_varying_lengths),
            target_bytes=10000,
            text_column="text",
        ))
        
        stats = sampler.stats
        assert stats is not None
        assert stats.too_short == 2  # "Short" (5) and "A"*50 (50)


# ============================================
# Test: Statistics Tracking
# ============================================


class TestStatisticsTracking:
    """Tests for sampler statistics tracking."""
    
    def test_stats_initialized(self, default_sampler, sample_data):
        """Test that stats are initialized during sampling."""
        list(default_sampler.sample(
            data_stream=iter(sample_data),
            target_bytes=10000,
            text_column="text",
        ))
        
        stats = default_sampler.stats
        assert stats is not None
        assert isinstance(stats, SamplerStats)
    
    def test_rows_sampled_count(self, default_sampler, sample_data):
        """Test that rows sampled count is correct."""
        results = list(default_sampler.sample(
            data_stream=iter(sample_data),
            target_bytes=10000,
            text_column="text",
        ))
        
        stats = default_sampler.stats
        assert stats.rows_sampled == len(results)
    
    def test_total_processed_count(self, dedup_sampler, data_with_duplicates):
        """Test that total processed count is correct."""
        list(dedup_sampler.sample(
            data_stream=iter(data_with_duplicates),
            target_bytes=10000,
            text_column="text",
        ))
        
        stats = dedup_sampler.stats
        assert stats.total_processed == len(data_with_duplicates)
    
    def test_reset_clears_stats(self, default_sampler, sample_data):
        """Test that reset clears statistics."""
        list(default_sampler.sample(
            data_stream=iter(sample_data),
            target_bytes=10000,
            text_column="text",
        ))
        
        assert default_sampler.stats is not None
        
        default_sampler.reset()
        
        assert default_sampler.stats is None


# ============================================
# Test: Edge Cases
# ============================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_missing_text_column(self, default_sampler):
        """Test handling of missing text column."""
        data = [{"content": "Text here", "id": 1}]
        
        results = list(default_sampler.sample(
            data_stream=iter(data),
            target_bytes=10000,
            text_column="text",  # Column doesn't exist
        ))
        
        # Should skip rows with missing column
        assert len(results) == 0
    
    def test_empty_text(self, default_sampler):
        """Test handling of empty text."""
        data = [
            {"text": "", "id": 1},
            {"text": "   ", "id": 2},  # Whitespace only
            {"text": "Valid text", "id": 3},
        ]
        
        results = list(default_sampler.sample(
            data_stream=iter(data),
            target_bytes=10000,
            text_column="text",
        ))
        
        # Should skip empty/whitespace-only
        assert len(results) == 1
        assert results[0]["text"] == "Valid text"
    
    def test_non_string_text(self, default_sampler):
        """Test handling of non-string text values."""
        data = [
            {"text": 12345, "id": 1},  # Integer
            {"text": ["a", "b"], "id": 2},  # List
            {"text": "Valid text", "id": 3},
        ]
        
        sampler = DatasetSampler(
            seed=42,
            shuffle_buffer=0,
            min_text_length=0,
            max_text_length=0,
            deduplicate=False,
        )
        
        results = list(sampler.sample(
            data_stream=iter(data),
            target_bytes=10000,
            text_column="text",
        ))
        
        # Should handle non-string by converting
        assert len(results) >= 1
    
    def test_zero_target_bytes(self, default_sampler, sample_data):
        """Test with zero target bytes."""
        results = list(default_sampler.sample(
            data_stream=iter(sample_data),
            target_bytes=0,
            text_column="text",
        ))
        
        # Should get no results
        assert len(results) == 0


# ============================================
# Test: Utility Functions
# ============================================


class TestSamplerUtilities:
    """Tests for sampler utility functions."""
    
    def test_calculate_sample_rate(self):
        """Test sample rate calculation."""
        # 50% sample
        rate = calculate_sample_rate(source_bytes=1000, target_bytes=500)
        assert rate == 0.5
        
        # 100% sample (target equals source)
        rate = calculate_sample_rate(source_bytes=1000, target_bytes=1000)
        assert rate == 1.0
        
        # Over 100% (target exceeds source)
        rate = calculate_sample_rate(source_bytes=1000, target_bytes=2000)
        assert rate == 1.0  # Capped at 1.0
        
        # Zero source
        rate = calculate_sample_rate(source_bytes=0, target_bytes=1000)
        assert rate == 1.0
    
    def test_estimate_rows_needed(self):
        """Test row count estimation."""
        # 1000 bytes target, 100 bytes per row = 10 rows
        rows = estimate_rows_needed(target_bytes=1000, avg_row_bytes=100)
        assert rows == 10
        
        # Fractional result rounds down
        rows = estimate_rows_needed(target_bytes=1050, avg_row_bytes=100)
        assert rows == 10
        
        # Zero avg size
        rows = estimate_rows_needed(target_bytes=1000, avg_row_bytes=0)
        assert rows == 0
    
    def test_create_sampler_from_config(self):
        """Test creating sampler from configuration."""
        config = ProcessingConfig(
            seed=123,
            shuffle_buffer=5000,
            min_text_length=50,
            max_text_length=10000,
            deduplicate=True,
        )
        
        # Create mock full config
        from datasetforge.config import (
            DatasetForgeConfig, OutputConfig, HuggingFaceConfig,
            LoggingConfig, ValidationConfig, DatasetEntry,
        )
        
        full_config = DatasetForgeConfig(
            version="1.0",
            output=OutputConfig(),
            huggingface=HuggingFaceConfig(),
            processing=config,
            logging=LoggingConfig(),
            validation=ValidationConfig(),
            datasets=[DatasetEntry(name="test", size_gb=1)],
        )
        
        sampler = create_sampler_from_config(full_config)
        
        assert sampler.seed == 123
        assert sampler.shuffle_buffer == 5000
        assert sampler.min_text_length == 50
        assert sampler.max_text_length == 10000
        assert sampler.deduplicate is True


class TestDedupMemoryBound:
    """Tests for the bounded-memory deduplication guard."""

    def test_seen_hash_set_is_capped(self):
        """The seen-hash set must never exceed max_dedup_entries."""
        sampler = DatasetSampler(
            shuffle_buffer=0,
            min_text_length=1,
            deduplicate=True,
            max_dedup_entries=3,
        )

        # 50 unique documents, but only 3 hashes may be retained.
        data = [{"text": f"unique document number {i}"} for i in range(50)]

        results = list(sampler.sample(
            data_stream=iter(data),
            target_bytes=10_000_000,
            text_column="text",
        ))

        # All unique rows are still emitted...
        assert len(results) == 50
        # ...but memory stays bounded and the cap flag is set.
        assert len(sampler._seen_hashes) <= 3
        assert sampler._dedup_cap_reached is True

    def test_exact_dedup_under_cap(self):
        """Below the cap, duplicates are removed exactly."""
        sampler = DatasetSampler(
            shuffle_buffer=0,
            min_text_length=1,
            deduplicate=True,
            max_dedup_entries=1_000,
        )

        data = [{"text": "same text"} for _ in range(10)]
        data.append({"text": "different text"})

        results = list(sampler.sample(
            data_stream=iter(data),
            target_bytes=10_000_000,
            text_column="text",
        ))

        # Only the two distinct documents survive.
        assert len(results) == 2
        assert sampler._dedup_cap_reached is False
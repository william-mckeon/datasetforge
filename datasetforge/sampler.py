"""
DatasetForge Sampler Module

This module provides size-based sampling functionality to extract exact
amounts of data from streaming datasets. It tracks bytes written and
stops when the target size is reached.

Key Features:
    - Exact size targeting (in bytes/GB)
    - Streaming-compatible sampling
    - Shuffle buffer for randomization
    - Deduplication support
    - Text length filtering
    - Resume support (start from offset)
    - Data directory support for language-specific loading
    - Proper iterator cleanup to prevent socket errors

Usage:
    from datasetforge.sampler import DatasetSampler
    
    sampler = DatasetSampler(seed=42, shuffle_buffer=10000)
    
    for row in sampler.sample(
        data_stream=downloader.stream(...),
        target_bytes=750 * 1024**3,  # 750GB
        text_column="content",
    ):
        writer.write(row)

The sampler wraps a data stream and yields rows until the target
byte count is reached, applying optional shuffling and deduplication.

Data Directory Support:
    Some datasets (like bigcode/starcoderdata) organize data by subdirectories
    instead of using filter columns. Use data_dir parameter when streaming
    these datasets (e.g., data_dir="python" for Python code only).

Iterator Cleanup:
    When sampling stops early (target reached), the underlying iterator
    is properly closed to prevent socket errors on Windows and other
    platforms. This is handled automatically in the sample() method.
"""

from __future__ import annotations

import random
import hashlib
from typing import Iterator, Optional, Any, Generator
from dataclasses import dataclass, field
from collections import deque
from contextlib import contextmanager

from datasetforge.logger import get_logger, format_size

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Data Classes
# ============================================


@dataclass
class SamplerStats:
    """
    Statistics for a sampling session.
    
    Attributes:
        rows_sampled: Number of rows yielded
        rows_skipped: Number of rows skipped (duplicates, too short, etc.)
        bytes_sampled: Total bytes in sampled text
        duplicates_found: Number of duplicate rows detected
        too_short: Number of rows skipped due to length
        too_long: Number of rows truncated due to length
    """
    rows_sampled: int = 0
    rows_skipped: int = 0
    bytes_sampled: int = 0
    duplicates_found: int = 0
    too_short: int = 0
    too_long: int = 0
    
    @property
    def total_processed(self) -> int:
        """Total rows processed (sampled + skipped)."""
        return self.rows_sampled + self.rows_skipped


@dataclass
class SampleConfig:
    """
    Configuration for sampling.
    
    Attributes:
        target_bytes: Target size in bytes
        text_column: Column containing text data
        start_bytes: Starting byte offset (for resume)
        seed: Random seed for shuffling
        shuffle_buffer: Size of shuffle buffer (0 = no shuffle)
        deduplicate: Whether to deduplicate content
        min_text_length: Minimum text length to include
        max_text_length: Maximum text length (0 = no limit)
        data_dir: Data directory for datasets organized by subdirectory
    """
    target_bytes: int
    text_column: str = "text"
    start_bytes: int = 0
    seed: int = 42
    shuffle_buffer: int = 10000
    deduplicate: bool = True
    min_text_length: int = 100
    max_text_length: int = 0
    data_dir: Optional[str] = None


# ============================================
# Iterator Cleanup Utilities
# ============================================


def close_iterator(iterator: Any) -> None:
    """
    Safely close an iterator and its underlying resources.
    
    This function handles various types of iterators:
    - Generators (have .close() method)
    - HuggingFace IterableDataset (may have underlying file handles)
    - Regular iterators (no cleanup needed)
    
    Args:
        iterator: The iterator to close
    """
    if iterator is None:
        return
    
    try:
        # Try to close if it's a generator or has a close method
        if hasattr(iterator, 'close') and callable(iterator.close):
            iterator.close()
            logger.debug("Closed iterator via .close() method")
        
        # For HuggingFace IterableDataset, try to close underlying resources
        if hasattr(iterator, '_ex_iterable'):
            ex_iterable = iterator._ex_iterable
            if hasattr(ex_iterable, 'close') and callable(ex_iterable.close):
                ex_iterable.close()
                logger.debug("Closed underlying ex_iterable")
        
        # Try to delete reference to help garbage collection
        del iterator
        
    except Exception as e:
        # Log but don't raise - cleanup errors shouldn't break the program
        logger.debug(f"Iterator cleanup warning (non-fatal): {e}")


@contextmanager
def managed_iterator(iterator: Iterator[Any]):
    """
    Context manager for iterators that ensures proper cleanup.
    
    Usage:
        with managed_iterator(data_stream) as stream:
            for item in stream:
                process(item)
                if done:
                    break  # Iterator will be properly closed
    
    Args:
        iterator: The iterator to manage
        
    Yields:
        The same iterator, but with guaranteed cleanup
    """
    try:
        yield iterator
    finally:
        close_iterator(iterator)


# ============================================
# Dataset Loading with data_dir Support
# ============================================


def load_dataset_stream(
    dataset_name: str,
    subset: Optional[str] = None,
    data_dir: Optional[str] = None,
    split: str = "train",
    token: Optional[str] = None,
):
    """
    Load a dataset for streaming with data_dir support.
    
    Args:
        dataset_name: HuggingFace dataset name
        subset: Dataset subset/configuration name
        data_dir: Data directory for datasets organized by subdirectory
                  (e.g., "python" for starcoderdata)
        split: Dataset split to load
        token: HuggingFace authentication token
        
    Returns:
        Iterable dataset for streaming
    """
    from datasets import load_dataset
    
    # Build kwargs
    kwargs = {
        "path": dataset_name,
        "split": split,
        "streaming": True,
        "token": token,
    }
    if subset:
        kwargs["name"] = subset
    if data_dir:
        kwargs["data_dir"] = data_dir
        logger.info(f"Loading dataset {dataset_name} with data_dir={data_dir}")
    
    # Try with trust_remote_code first
    try:
        return load_dataset(**kwargs, trust_remote_code=True)
    except TypeError as e:
        if "trust_remote_code" in str(e):
            logger.debug("trust_remote_code not supported, retrying without it")
            return load_dataset(**kwargs)
        raise
    except Exception as e:
        error_msg = str(e)
        if "ParquetConfig" in error_msg and "trust_remote_code" in error_msg:
            logger.debug("ParquetConfig compatibility issue, trying without trust_remote_code")
            try:
                return load_dataset(**kwargs)
            except Exception:
                pass
        raise


# ============================================
# Dataset Sampler
# ============================================


class DatasetSampler:
    """
    Samples data from a stream to reach exact size targets.
    
    This class wraps a data stream and yields rows until a target
    byte count is reached. It supports shuffling, deduplication,
    and text length filtering.
    
    Important: When the target is reached, the underlying iterator
    is properly closed to prevent socket errors and resource leaks.
    
    Attributes:
        seed: Random seed for reproducibility
        shuffle_buffer: Size of shuffle buffer for randomization
        min_text_length: Minimum text length to include
        max_text_length: Maximum text length (0 = no limit)
        deduplicate: Whether to skip duplicate content
    
    Example:
        sampler = DatasetSampler(seed=42, shuffle_buffer=10000)
        
        # Sample 750GB of Python code
        for row in sampler.sample(
            data_stream=python_stream,
            target_bytes=750 * 1024**3,
            text_column="content",
        ):
            write_row(row)
    """
    
    def __init__(
        self,
        seed: int = 42,
        shuffle_buffer: int = 10000,
        min_text_length: int = 100,
        max_text_length: int = 0,
        deduplicate: bool = True,
        max_dedup_entries: int = 5_000_000,
    ):
        """
        Initialize the sampler.

        Args:
            seed: Random seed for reproducibility
            shuffle_buffer: Size of shuffle buffer (0 to disable)
            min_text_length: Minimum text length in characters
            max_text_length: Maximum text length (0 = no limit)
            deduplicate: Whether to deduplicate content
            max_dedup_entries: Upper bound on the number of content hashes kept
                in memory for deduplication. Deduplication is exact up to this
                many unique documents; beyond it, dedup becomes best-effort to
                keep memory bounded (~60-80 bytes per entry, so 5M ≈ a few
                hundred MB). Set higher if you have RAM to spare. See the
                "Limitations" section of the README.
        """
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.deduplicate = deduplicate
        self.max_dedup_entries = max_dedup_entries

        self._rng = random.Random(seed)
        self._seen_hashes: set[str] = set()
        self._dedup_cap_reached = False
        self._current_stats: Optional[SamplerStats] = None
        self._active_iterator: Optional[Iterator] = None
    
    @property
    def stats(self) -> Optional[SamplerStats]:
        """Get current sampling statistics."""
        return self._current_stats
    
    def sample(
        self,
        data_stream: Iterator[dict[str, Any]],
        target_bytes: int,
        text_column: str = "text",
        start_bytes: int = 0,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Sample from a data stream until target bytes reached.
        
        This method wraps the input stream and yields rows until
        the cumulative text size reaches the target. If shuffle_buffer
        is set, rows are buffered and shuffled before yielding.
        
        When the target is reached or sampling completes, the underlying
        iterator is properly closed to prevent socket errors.
        
        Args:
            data_stream: Input data stream (iterator of dicts)
            target_bytes: Target size in bytes
            text_column: Column containing text data
            start_bytes: Starting byte offset (for resume)
            
        Yields:
            Row dictionaries with text content
            
        Example:
            for row in sampler.sample(stream, target_bytes=1024**9):
                print(row["text"][:50])
        """
        # Initialize statistics
        self._current_stats = SamplerStats()
        self._seen_hashes.clear()
        self._dedup_cap_reached = False

        # Reset RNG for reproducibility
        self._rng = random.Random(self.seed)
        
        # Store reference to iterator for cleanup
        self._active_iterator = data_stream
        
        logger.info(
            f"Starting sampling: target={format_size(target_bytes)}, "
            f"start={format_size(start_bytes)}"
        )
        
        try:
            # Use shuffle buffer if configured
            if self.shuffle_buffer > 0:
                yield from self._sample_with_shuffle(
                    data_stream=data_stream,
                    target_bytes=target_bytes,
                    text_column=text_column,
                    start_bytes=start_bytes,
                )
            else:
                yield from self._sample_sequential(
                    data_stream=data_stream,
                    target_bytes=target_bytes,
                    text_column=text_column,
                    start_bytes=start_bytes,
                )
        finally:
            # CRITICAL: Clean up the iterator to prevent socket errors
            # This runs whether we completed normally, hit target, or got an exception
            self._cleanup_iterator()
        
        # Log final statistics
        logger.info(
            f"Sampling complete: {self._current_stats.rows_sampled:,} rows, "
            f"{format_size(self._current_stats.bytes_sampled)}"
        )
        if self._current_stats.duplicates_found > 0:
            logger.info(f"  Duplicates removed: {self._current_stats.duplicates_found:,}")
        if self._current_stats.too_short > 0:
            logger.info(f"  Too short: {self._current_stats.too_short:,}")
    
    def _cleanup_iterator(self) -> None:
        """
        Clean up the active iterator to prevent socket errors.
        
        This method is called in the finally block of sample() to ensure
        the iterator is properly closed regardless of how sampling ended.
        """
        if self._active_iterator is not None:
            logger.debug("Cleaning up iterator resources")
            close_iterator(self._active_iterator)
            self._active_iterator = None
    
    def sample_from_config(
        self,
        dataset_name: str,
        target_bytes: int,
        text_column: str = "text",
        subset: Optional[str] = None,
        data_dir: Optional[str] = None,
        split: str = "train",
        token: Optional[str] = None,
        start_bytes: int = 0,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Sample from a HuggingFace dataset with full configuration support.
        
        This is a convenience method that handles loading the dataset
        with all options including data_dir support.
        
        Args:
            dataset_name: HuggingFace dataset name
            target_bytes: Target size in bytes
            text_column: Column containing text data
            subset: Dataset subset/configuration name
            data_dir: Data directory for datasets organized by subdirectory
            split: Dataset split to load
            token: HuggingFace authentication token
            start_bytes: Starting byte offset (for resume)
            
        Yields:
            Row dictionaries with text content
        """
        logger.info(f"Loading dataset: {dataset_name}")
        if data_dir:
            logger.info(f"  data_dir: {data_dir}")
        if subset:
            logger.info(f"  subset: {subset}")
        
        # Load the dataset stream
        dataset = load_dataset_stream(
            dataset_name=dataset_name,
            subset=subset,
            data_dir=data_dir,
            split=split,
            token=token,
        )
        
        # Sample from the stream
        yield from self.sample(
            data_stream=iter(dataset),
            target_bytes=target_bytes,
            text_column=text_column,
            start_bytes=start_bytes,
        )
    
    def _sample_sequential(
        self,
        data_stream: Iterator[dict[str, Any]],
        target_bytes: int,
        text_column: str,
        start_bytes: int,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Sample sequentially without shuffling.
        
        Args:
            data_stream: Input data stream
            target_bytes: Target size in bytes
            text_column: Text column name
            start_bytes: Starting byte offset
            
        Yields:
            Sampled row dictionaries
        """
        bytes_written = start_bytes
        
        for row in data_stream:
            # Check if target reached
            if bytes_written >= target_bytes:
                logger.debug(f"Target reached: {format_size(bytes_written)}")
                break
            
            # Process row
            processed = self._process_row(row, text_column)
            if processed is None:
                continue
            
            row, text_bytes = processed
            bytes_written += text_bytes
            self._current_stats.bytes_sampled = bytes_written
            
            yield row
    
    def _sample_with_shuffle(
        self,
        data_stream: Iterator[dict[str, Any]],
        target_bytes: int,
        text_column: str,
        start_bytes: int,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Sample with shuffle buffer.
        
        Fills a buffer, shuffles, yields, and repeats until target reached.
        
        Args:
            data_stream: Input data stream
            target_bytes: Target size in bytes
            text_column: Text column name
            start_bytes: Starting byte offset
            
        Yields:
            Sampled row dictionaries (shuffled)
        """
        bytes_written = start_bytes
        buffer: list[tuple[dict[str, Any], int]] = []
        
        for row in data_stream:
            # Process row
            processed = self._process_row(row, text_column)
            if processed is None:
                continue
            
            row, text_bytes = processed
            buffer.append((row, text_bytes))
            
            # When buffer is full, shuffle and yield
            if len(buffer) >= self.shuffle_buffer:
                self._rng.shuffle(buffer)
                
                for buffered_row, buffered_bytes in buffer:
                    if bytes_written >= target_bytes:
                        logger.debug(f"Target reached: {format_size(bytes_written)}")
                        return
                    
                    bytes_written += buffered_bytes
                    self._current_stats.bytes_sampled = bytes_written
                    yield buffered_row
                
                buffer.clear()
        
        # Handle remaining buffer
        if buffer:
            self._rng.shuffle(buffer)
            
            for buffered_row, buffered_bytes in buffer:
                if bytes_written >= target_bytes:
                    return
                
                bytes_written += buffered_bytes
                self._current_stats.bytes_sampled = bytes_written
                yield buffered_row
    
    def _process_row(
        self,
        row: dict[str, Any],
        text_column: str,
    ) -> Optional[tuple[dict[str, Any], int]]:
        """
        Process a single row, applying filters.
        
        Args:
            row: Input row dictionary
            text_column: Text column name
            
        Returns:
            Tuple of (processed row, text bytes) or None if filtered
        """
        # Get text
        text = row.get(text_column)
        if not text:
            self._current_stats.rows_skipped += 1
            return None
        
        # Convert to string if needed
        if not isinstance(text, str):
            text = str(text)
        
        # Skip whitespace-only text
        if not text.strip():
            self._current_stats.rows_skipped += 1
            return None
        
        # Check minimum length
        if len(text) < self.min_text_length:
            self._current_stats.too_short += 1
            self._current_stats.rows_skipped += 1
            return None
        
        # Apply maximum length
        if self.max_text_length > 0 and len(text) > self.max_text_length:
            text = text[:self.max_text_length]
            self._current_stats.too_long += 1
            row = dict(row)  # Copy to avoid modifying original
            row[text_column] = text
        
        # Check for duplicates.
        #
        # The seen-hash set is capped at ``max_dedup_entries`` to keep memory
        # bounded on very large builds (an unbounded set would grow without
        # limit and eventually OOM on multi-TB corpora). Up to the cap,
        # deduplication is exact; once the cap is reached we stop tracking new
        # hashes and dedup becomes best-effort (already-seen documents are
        # still removed). This is documented under "Limitations" in the README.
        if self.deduplicate:
            text_hash = self._hash_text(text)
            if text_hash in self._seen_hashes:
                self._current_stats.duplicates_found += 1
                self._current_stats.rows_skipped += 1
                return None
            if len(self._seen_hashes) < self.max_dedup_entries:
                self._seen_hashes.add(text_hash)
            elif not self._dedup_cap_reached:
                self._dedup_cap_reached = True
                logger.warning(
                    f"Deduplication cap reached ({self.max_dedup_entries:,} unique "
                    "documents tracked). Dedup is now best-effort to bound memory; "
                    "raise max_dedup_entries to track more."
                )
        
        # Calculate byte size
        text_bytes = len(text.encode('utf-8'))
        
        self._current_stats.rows_sampled += 1
        
        return row, text_bytes
    
    def _hash_text(self, text: str) -> str:
        """
        Create a hash of text for deduplication.
        
        Uses xxhash if available for speed, falls back to md5.
        
        Args:
            text: Text to hash
            
        Returns:
            Hash string
        """
        try:
            import xxhash
            return xxhash.xxh64(text.encode('utf-8')).hexdigest()
        except ImportError:
            return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def reset(self) -> None:
        """Reset sampler state for a new sampling session."""
        self._rng = random.Random(self.seed)
        self._seen_hashes.clear()
        self._dedup_cap_reached = False
        self._current_stats = None
        self._active_iterator = None


# ============================================
# Utility Functions
# ============================================


def create_sampler_from_config(config: "DatasetForgeConfig") -> DatasetSampler:
    """
    Create a DatasetSampler from DatasetForge configuration.
    
    Args:
        config: DatasetForge configuration object
        
    Returns:
        Configured DatasetSampler instance
    """
    return DatasetSampler(
        seed=config.processing.seed,
        shuffle_buffer=config.processing.shuffle_buffer,
        min_text_length=config.processing.min_text_length,
        max_text_length=config.processing.max_text_length,
        deduplicate=config.processing.deduplicate,
        max_dedup_entries=config.processing.max_dedup_entries,
    )


def calculate_sample_rate(
    source_bytes: int,
    target_bytes: int,
) -> float:
    """
    Calculate sampling rate to achieve target size.
    
    Args:
        source_bytes: Total available bytes
        target_bytes: Desired target bytes
        
    Returns:
        Sampling rate (0.0 to 1.0)
    """
    if source_bytes <= 0:
        return 1.0
    
    rate = target_bytes / source_bytes
    return min(1.0, max(0.0, rate))


def estimate_rows_needed(
    target_bytes: int,
    avg_row_bytes: int,
) -> int:
    """
    Estimate number of rows needed to reach target size.
    
    Args:
        target_bytes: Target size in bytes
        avg_row_bytes: Average bytes per row
        
    Returns:
        Estimated row count
    """
    if avg_row_bytes <= 0:
        return 0
    
    return int(target_bytes / avg_row_bytes)


def sample_dataset_entry(
    entry: "DatasetEntry",
    sampler: DatasetSampler,
    token: Optional[str] = None,
) -> Generator[dict[str, Any], None, None]:
    """
    Sample from a dataset entry with all configuration options.
    
    This is a convenience function that extracts all relevant
    configuration from a DatasetEntry and samples accordingly.
    
    Args:
        entry: DatasetEntry from configuration
        sampler: Configured DatasetSampler instance
        token: HuggingFace authentication token
        
    Yields:
        Row dictionaries with text content
        
    Example:
        from datasetforge.config import load_config
        from datasetforge.sampler import DatasetSampler, sample_dataset_entry
        
        config = load_config("config.yaml")
        sampler = DatasetSampler(seed=42)
        
        for entry in config.datasets:
            for row in sample_dataset_entry(entry, sampler, token=config.huggingface.token):
                process_row(row)
    """
    logger.info(f"Sampling from {entry.identifier}")
    logger.info(f"  Target size: {format_size(entry.size_bytes)}")
    if entry.data_dir:
        logger.info(f"  Data dir: {entry.data_dir}")
    if entry.subset:
        logger.info(f"  Subset: {entry.subset}")
    
    yield from sampler.sample_from_config(
        dataset_name=entry.name,
        target_bytes=entry.size_bytes,
        text_column=entry.text_column,
        subset=entry.subset,
        data_dir=entry.data_dir,
        split=entry.split,
        token=token,
    )
"""
DatasetForge Downloader Module

This module handles streaming data from HuggingFace datasets. It uses
the HuggingFace datasets library's streaming mode to avoid downloading
entire datasets before processing.

Key Features:
    - Streaming downloads (no full dataset download required)
    - Automatic retry with exponential backoff
    - Filter support during streaming
    - Memory-efficient iteration
    - Progress tracking
    - Data directory support for language-specific loading
    - Proper cleanup of underlying connections to prevent socket errors

Usage:
    from datasetforge.downloader import DatasetDownloader
    
    downloader = DatasetDownloader(token="hf_xxx")
    
    for row in downloader.stream(
        dataset_name="bigcode/starcoderdata",
        data_dir="python",
        text_column="content",
    ):
        process(row)

The downloader streams data row by row, applying filters during iteration
to minimize memory usage and network bandwidth.

Data Directory Support:
    Some datasets (like bigcode/starcoderdata) organize data by subdirectories
    instead of using filter columns. Use data_dir parameter to select specific
    subdirectories (e.g., data_dir="python" for Python code only).

Connection Cleanup:
    When streaming is interrupted (e.g., target size reached), the underlying
    HuggingFace dataset connections are properly closed to prevent socket
    errors on Windows and other platforms.
"""

from __future__ import annotations

import time
from typing import Iterator, Optional, Any, Generator
from dataclasses import dataclass

from datasets import load_dataset, IterableDataset
from tenacity import (
    Retrying,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from requests.exceptions import ConnectionError, Timeout

from datasetforge.config import FilterConfig, DatasetEntry
from datasetforge.logger import get_logger

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Data Classes
# ============================================


@dataclass
class StreamConfig:
    """
    Configuration for a streaming session.
    
    Attributes:
        dataset_name: HuggingFace dataset identifier
        subset: Dataset subset/configuration
        data_dir: Data directory for datasets organized by subdirectory
        split: Dataset split (train, validation, test)
        filter_config: Optional filter specification
        text_column: Column containing text data
        columns_to_keep: Columns to include in output (None = all)
    """
    dataset_name: str
    subset: Optional[str] = None
    data_dir: Optional[str] = None
    split: str = "train"
    filter_config: Optional[FilterConfig] = None
    text_column: str = "text"
    columns_to_keep: Optional[list[str]] = None


@dataclass
class StreamStats:
    """
    Statistics for a streaming session.
    
    Attributes:
        rows_streamed: Number of rows streamed
        rows_filtered: Number of rows removed by filter
        bytes_streamed: Approximate bytes streamed
        errors: Number of errors encountered
        retries: Number of retry attempts
        start_time: Session start time
    """
    rows_streamed: int = 0
    rows_filtered: int = 0
    bytes_streamed: int = 0
    errors: int = 0
    retries: int = 0
    start_time: float = 0.0
    
    @property
    def elapsed_seconds(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time == 0:
            return 0.0
        return time.time() - self.start_time
    
    @property
    def rows_per_second(self) -> float:
        """Calculate streaming rate."""
        elapsed = self.elapsed_seconds
        if elapsed == 0:
            return 0.0
        return self.rows_streamed / elapsed


# ============================================
# Dataset Cleanup Utilities
# ============================================


def close_dataset(dataset: Any) -> None:
    """
    Safely close a HuggingFace dataset and its underlying resources.
    
    This function handles cleanup of various HuggingFace dataset types
    to prevent socket errors when streaming is interrupted early.
    
    Args:
        dataset: The HuggingFace dataset to close
    """
    if dataset is None:
        return
    
    try:
        # Try to close the underlying iterator if it exists
        if hasattr(dataset, '_iter') and dataset._iter is not None:
            if hasattr(dataset._iter, 'close') and callable(dataset._iter.close):
                dataset._iter.close()
                logger.debug("Closed dataset._iter")
        
        # Try to close ex_iterable (HuggingFace internal)
        if hasattr(dataset, '_ex_iterable') and dataset._ex_iterable is not None:
            ex_iter = dataset._ex_iterable
            if hasattr(ex_iter, 'close') and callable(ex_iter.close):
                ex_iter.close()
                logger.debug("Closed dataset._ex_iterable")
        
        # Try to close any open file handles
        if hasattr(dataset, '_head') and dataset._head is not None:
            if hasattr(dataset._head, 'close') and callable(dataset._head.close):
                dataset._head.close()
                logger.debug("Closed dataset._head")
        
        # For ArrowExamplesIterable, try to close the underlying arrow file
        if hasattr(dataset, '_ex_iterable'):
            ex_iter = dataset._ex_iterable
            if hasattr(ex_iter, 'arrow_file') and ex_iter.arrow_file is not None:
                if hasattr(ex_iter.arrow_file, 'close'):
                    ex_iter.arrow_file.close()
                    logger.debug("Closed arrow_file")
        
        # Delete reference to help garbage collection
        del dataset
        
        logger.debug("Dataset cleanup completed")
        
    except Exception as e:
        # Log but don't raise - cleanup errors shouldn't break the program
        logger.debug(f"Dataset cleanup warning (non-fatal): {e}")


# ============================================
# Dataset Downloader
# ============================================


class DatasetDownloader:
    """
    Handles streaming downloads from HuggingFace datasets.
    
    This class provides an interface for streaming data from HuggingFace
    with automatic retry, filtering, and progress tracking.
    
    Important: When streaming is stopped early (e.g., target size reached),
    the underlying dataset connections are properly closed to prevent
    socket errors.
    
    Attributes:
        token: HuggingFace authentication token
        cache_dir: Cache directory for metadata
        timeout: Request timeout in seconds
        max_retries: Maximum retry attempts
    
    Example:
        downloader = DatasetDownloader(token=os.environ.get("HF_TOKEN"))
        
        # Stream with custom text column
        for row in downloader.stream(
            dataset_name="bigcode/starcoderdata",
            data_dir="python",
            text_column="content",  # StarCoderData uses 'content', not 'text'
        ):
            code = row["content"]
            process(code)
    """
    
    def __init__(
        self,
        token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        timeout: int = 30,
        max_retries: int = 3,
    ):
        """
        Initialize the downloader.
        
        Args:
            token: HuggingFace authentication token
            cache_dir: Cache directory for metadata
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
        """
        self.token = token
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.max_retries = max_retries
        
        self._current_stats: Optional[StreamStats] = None
        self._active_dataset: Optional[IterableDataset] = None
    
    @property
    def stats(self) -> Optional[StreamStats]:
        """Get current streaming statistics."""
        return self._current_stats
    
    def stream(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        data_dir: Optional[str] = None,
        split: str = "train",
        filter_config: Optional[FilterConfig] = None,
        text_column: str = "text",
        columns_to_keep: Optional[list[str]] = None,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Stream data from a HuggingFace dataset.
        
        This method creates a streaming iterator that fetches data on-demand
        without downloading the entire dataset. Filters are applied during
        iteration to minimize data transfer.
        
        When the generator is closed (either normally or via .close()),
        the underlying dataset connections are properly cleaned up.
        
        Args:
            dataset_name: HuggingFace dataset identifier
            subset: Dataset subset/configuration name
            data_dir: Data directory for datasets organized by subdirectory
                      (e.g., "python" for starcoderdata)
            split: Dataset split (default: "train")
            filter_config: Optional filter specification
            text_column: Column containing text data (IMPORTANT: varies by dataset)
            columns_to_keep: Columns to include (None = all)
            
        Yields:
            Dictionary containing row data
            
        Example:
            # WikiText uses 'text' column
            for row in downloader.stream("wikitext", subset="wikitext-103-raw-v1"):
                print(row["text"][:100])
            
            # StarCoderData uses 'content' column
            for row in downloader.stream(
                "bigcode/starcoderdata",
                data_dir="python",
                text_column="content",
            ):
                print(row["content"][:100])
        """
        # Initialize statistics
        self._current_stats = StreamStats(start_time=time.time())
        
        logger.info(f"Starting stream: {dataset_name}")
        if subset:
            logger.info(f"  Subset: {subset}")
        if data_dir:
            logger.info(f"  Data dir: {data_dir}")
        if filter_config:
            logger.info(f"  Filter: {filter_config.column} = {filter_config.value}")
        logger.info(f"  Text column: {text_column}")
        
        # Load dataset in streaming mode
        dataset = None
        try:
            dataset = self._load_streaming_dataset(
                dataset_name=dataset_name,
                subset=subset,
                data_dir=data_dir,
                split=split,
            )
            
            # Store reference for cleanup
            self._active_dataset = dataset
            
            # Apply column selection
            if columns_to_keep:
                # Ensure text column is included
                if text_column not in columns_to_keep:
                    columns_to_keep = [text_column] + columns_to_keep
                # Ensure filter column is included
                if filter_config and filter_config.column not in columns_to_keep:
                    columns_to_keep.append(filter_config.column)
                
                try:
                    dataset = dataset.select_columns(columns_to_keep)
                    self._active_dataset = dataset
                except Exception as e:
                    logger.warning(f"Could not select columns: {e}")
            
            # Iterate with filtering
            for row in self._iterate_with_filter(dataset, filter_config, text_column):
                yield row
            
            # Log final statistics (only if we completed normally)
            logger.info(
                f"Stream complete: {self._current_stats.rows_streamed:,} rows, "
                f"{self._current_stats.rows_filtered:,} filtered, "
                f"{self._current_stats.rows_per_second:.1f} rows/sec"
            )
            
        except GeneratorExit:
            # Generator was closed early (e.g., consumer stopped iterating)
            logger.debug("Stream closed by consumer")
            raise
            
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
            
        finally:
            # CRITICAL: Clean up the dataset to prevent socket errors
            # This runs whether we completed normally, were closed, or got an exception
            self._cleanup_dataset()
    
    def _cleanup_dataset(self) -> None:
        """
        Clean up the active dataset to prevent socket errors.
        
        This method is called in the finally block of stream() to ensure
        connections are properly closed regardless of how streaming ended.
        """
        if self._active_dataset is not None:
            logger.debug("Cleaning up HuggingFace dataset resources")
            close_dataset(self._active_dataset)
            self._active_dataset = None
    
    def stream_from_entry(
        self,
        entry: DatasetEntry,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Stream data from a DatasetEntry configuration.
        
        This is a convenience method that extracts all parameters from
        a DatasetEntry object, ensuring text_column and data_dir are
        correctly passed.
        
        Args:
            entry: DatasetEntry from configuration
            
        Yields:
            Dictionary containing row data
            
        Example:
            from datasetforge.config import load_config
            
            config = load_config("config.yaml")
            downloader = DatasetDownloader(token=config.huggingface.token)
            
            for entry in config.datasets:
                for row in downloader.stream_from_entry(entry):
                    process(row)
        """
        logger.info(f"Streaming from entry: {entry.identifier}")
        logger.info(f"  Dataset: {entry.name}")
        logger.info(f"  Text column: {entry.text_column}")
        if entry.data_dir:
            logger.info(f"  Data dir: {entry.data_dir}")
        if entry.subset:
            logger.info(f"  Subset: {entry.subset}")
        if entry.filter:
            logger.info(f"  Filter: {entry.filter.column} = {entry.filter.value}")
        
        yield from self.stream(
            dataset_name=entry.name,
            subset=entry.subset,
            data_dir=entry.data_dir,
            split=entry.split,
            filter_config=entry.filter,
            text_column=entry.text_column,
        )
    
    def _load_streaming_dataset(
        self,
        dataset_name: str,
        subset: Optional[str],
        data_dir: Optional[str],
        split: str,
    ) -> IterableDataset:
        """
        Load a dataset in streaming mode with automatic retry.

        Transient connection failures (ConnectionError, Timeout) are retried
        with exponential backoff, up to ``self.max_retries`` additional
        attempts. The last failure is re-raised if all attempts are exhausted.

        Args:
            dataset_name: HuggingFace dataset identifier
            subset: Dataset subset/configuration
            data_dir: Data directory for datasets organized by subdirectory
            split: Dataset split

        Returns:
            IterableDataset for streaming
        """
        retryer = Retrying(
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            retry=retry_if_exception_type((ConnectionError, Timeout)),
            reraise=True,
            before_sleep=lambda state: logger.warning(
                f"Transient error loading {dataset_name} "
                f"(attempt {state.attempt_number}/{self.max_retries + 1}): "
                f"{state.outcome.exception()}. Retrying..."
            ),
        )
        return retryer(
            self._do_load_streaming_dataset,
            dataset_name,
            subset,
            data_dir,
            split,
        )

    def _do_load_streaming_dataset(
        self,
        dataset_name: str,
        subset: Optional[str],
        data_dir: Optional[str],
        split: str,
    ) -> IterableDataset:
        """Perform a single streaming-dataset load attempt (see _load_streaming_dataset)."""
        logger.debug(f"Loading streaming dataset: {dataset_name}")
        if data_dir:
            logger.debug(f"  data_dir: {data_dir}")

        # Build kwargs
        kwargs = {
            "path": dataset_name,
            "split": split,
            "streaming": True,
            "token": self.token,
        }
        if subset:
            kwargs["name"] = subset
        if data_dir:
            kwargs["data_dir"] = data_dir
        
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
    
    def _iterate_with_filter(
        self,
        dataset: IterableDataset,
        filter_config: Optional[FilterConfig],
        text_column: str,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Iterate over dataset with filtering.
        
        Args:
            dataset: Streaming dataset
            filter_config: Filter configuration
            text_column: Text column name (passed from config, not hardcoded)
            
        Yields:
            Filtered row dictionaries
        """
        warned_missing_column = False
        dataset_iter = None
        
        try:
            # Create iterator from dataset
            dataset_iter = iter(dataset)
            
            for row in dataset_iter:
                try:
                    # Apply filter
                    if filter_config and not self._matches_filter(row, filter_config):
                        self._current_stats.rows_filtered += 1
                        continue
                    
                    # Validate text column exists
                    if text_column not in row:
                        if not warned_missing_column:
                            logger.error(
                                f"Text column '{text_column}' not found in row. "
                                f"Available columns: {list(row.keys())}. "
                                f"Check your config's text_column setting."
                            )
                            warned_missing_column = True
                        self._current_stats.errors += 1
                        continue
                    
                    # Skip empty text
                    text = row.get(text_column)
                    if not text or (isinstance(text, str) and not text.strip()):
                        self._current_stats.rows_filtered += 1
                        continue
                    
                    # Update statistics
                    self._current_stats.rows_streamed += 1
                    if isinstance(text, str):
                        self._current_stats.bytes_streamed += len(text.encode('utf-8'))
                    
                    yield row
                    
                except GeneratorExit:
                    # Consumer closed the generator, clean up and re-raise
                    logger.debug("Iterator closed by consumer")
                    raise
                    
                except Exception as e:
                    logger.warning(f"Error processing row: {e}")
                    self._current_stats.errors += 1
                    continue
                    
        finally:
            # Close the iterator if it has a close method
            if dataset_iter is not None and hasattr(dataset_iter, 'close'):
                try:
                    dataset_iter.close()
                    logger.debug("Closed dataset iterator")
                except Exception as e:
                    logger.debug(f"Error closing dataset iterator: {e}")
    
    def _matches_filter(
        self,
        row: dict[str, Any],
        filter_config: FilterConfig,
    ) -> bool:
        """
        Check if a row matches the filter configuration.
        
        Args:
            row: Row data dictionary
            filter_config: Filter configuration
            
        Returns:
            True if row matches filter, False otherwise
        """
        if filter_config.column not in row:
            return False
        
        value = row[filter_config.column]
        
        # Value-based filter
        if filter_config.value is not None:
            if isinstance(filter_config.value, list):
                return value in filter_config.value
            else:
                return value == filter_config.value
        
        # Range-based filter
        if filter_config.min is not None or filter_config.max is not None:
            try:
                num_value = float(value)
                if filter_config.min is not None and num_value < filter_config.min:
                    return False
                if filter_config.max is not None and num_value > filter_config.max:
                    return False
                return True
            except (TypeError, ValueError):
                return False
        
        return True
    
    def get_dataset_info(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        data_dir: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Get information about a dataset without downloading.
        
        Args:
            dataset_name: HuggingFace dataset identifier
            subset: Dataset subset/configuration
            data_dir: Data directory for datasets organized by subdirectory
            
        Returns:
            Dictionary with dataset information
        """
        from datasets import load_dataset_builder
        
        try:
            # Build kwargs
            kwargs = {
                "path": dataset_name,
                "token": self.token,
            }
            if subset:
                kwargs["name"] = subset
            if data_dir:
                kwargs["data_dir"] = data_dir
            
            # Try with trust_remote_code
            try:
                builder = load_dataset_builder(**kwargs, trust_remote_code=True)
            except (TypeError, Exception) as e:
                if "trust_remote_code" in str(e) or "ParquetConfig" in str(e):
                    builder = load_dataset_builder(**kwargs)
                else:
                    raise
            
            info = builder.info
            
            return {
                "name": dataset_name,
                "subset": subset,
                "data_dir": data_dir,
                "description": info.description,
                "features": dict(info.features) if info.features else {},
                "splits": list(info.splits.keys()) if info.splits else [],
                "download_size": info.download_size,
                "dataset_size": info.dataset_size,
            }
            
        except Exception as e:
            logger.error(f"Failed to get dataset info: {e}")
            return {"error": str(e)}


# ============================================
# Utility Functions
# ============================================


def create_downloader_from_config(config: "DatasetForgeConfig") -> DatasetDownloader:
    """
    Create a DatasetDownloader from DatasetForge configuration.
    
    Args:
        config: DatasetForge configuration object
        
    Returns:
        Configured DatasetDownloader instance
    """
    return DatasetDownloader(
        token=config.huggingface.token,
        cache_dir=config.huggingface.cache_dir,
        timeout=config.huggingface.timeout,
        max_retries=config.huggingface.max_retries,
    )


def stream_dataset_entry(
    entry: DatasetEntry,
    token: Optional[str] = None,
) -> Generator[dict[str, Any], None, None]:
    """
    Stream from a dataset entry with all configuration options.
    
    This is a convenience function that creates a downloader and
    streams from the entry, correctly passing text_column and data_dir.
    
    Args:
        entry: DatasetEntry from configuration
        token: HuggingFace authentication token
        
    Yields:
        Row dictionaries with text content
        
    Example:
        from datasetforge.config import load_config
        
        config = load_config("config.yaml")
        
        for entry in config.datasets:
            for row in stream_dataset_entry(entry, token=config.huggingface.token):
                text = row[entry.text_column]
                process(text)
    """
    downloader = DatasetDownloader(token=token)
    yield from downloader.stream_from_entry(entry)


def estimate_dataset_size(
    dataset_name: str,
    subset: Optional[str] = None,
    data_dir: Optional[str] = None,
    filter_config: Optional[FilterConfig] = None,
    sample_size: int = 1000,
    token: Optional[str] = None,
) -> Optional[float]:
    """
    Estimate the size of a dataset (optionally filtered) in GB.
    
    This samples a portion of the dataset to estimate the total size.
    
    Args:
        dataset_name: HuggingFace dataset identifier
        subset: Dataset subset/configuration
        data_dir: Data directory for datasets organized by subdirectory
        filter_config: Optional filter configuration
        sample_size: Number of rows to sample
        token: HuggingFace token
        
    Returns:
        Estimated size in GB, or None if estimation fails
    """
    from datasets import load_dataset, load_dataset_builder
    
    try:
        # Build kwargs
        kwargs = {
            "path": dataset_name,
            "split": f"train[:{sample_size}]",
            "token": token,
        }
        if subset:
            kwargs["name"] = subset
        if data_dir:
            kwargs["data_dir"] = data_dir
        
        # Load a sample
        try:
            dataset = load_dataset(**kwargs, trust_remote_code=True)
        except (TypeError, Exception) as e:
            if "trust_remote_code" in str(e) or "ParquetConfig" in str(e):
                dataset = load_dataset(**kwargs)
            else:
                raise
        
        # Apply filter if specified
        if filter_config:
            def filter_fn(row):
                if filter_config.value is not None:
                    if isinstance(filter_config.value, list):
                        return row[filter_config.column] in filter_config.value
                    return row[filter_config.column] == filter_config.value
                return True
            
            dataset = dataset.filter(filter_fn)
        
        if len(dataset) == 0:
            return 0.0
        
        # Calculate average row size
        total_size = 0
        for row in dataset:
            for value in row.values():
                if isinstance(value, str):
                    total_size += len(value.encode('utf-8'))
                elif isinstance(value, bytes):
                    total_size += len(value)
        
        avg_row_size = total_size / len(dataset)
        
        # Build kwargs for builder
        builder_kwargs = {
            "path": dataset_name,
            "token": token,
        }
        if subset:
            builder_kwargs["name"] = subset
        if data_dir:
            builder_kwargs["data_dir"] = data_dir
        
        # Get total row count
        try:
            builder = load_dataset_builder(**builder_kwargs, trust_remote_code=True)
        except (TypeError, Exception) as e:
            if "trust_remote_code" in str(e) or "ParquetConfig" in str(e):
                builder = load_dataset_builder(**builder_kwargs)
            else:
                raise
        
        if builder.info.splits and "train" in builder.info.splits:
            total_rows = builder.info.splits["train"].num_examples
            
            # Apply filter ratio
            if filter_config:
                filter_ratio = len(dataset) / sample_size
                total_rows = int(total_rows * filter_ratio)
            
            estimated_bytes = avg_row_size * total_rows
            return estimated_bytes / (1024 ** 3)
        
        return None
        
    except Exception as e:
        logger.error(f"Failed to estimate dataset size: {e}")
        return None
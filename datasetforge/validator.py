"""
DatasetForge Validator Module

This module provides pre-build validation for all dataset entries in the
configuration. Validation runs before any data is downloaded to catch
configuration errors early.

Validation Checks:
    1. Dataset existence - Does the HuggingFace dataset exist?
    2. Access permissions - Do we have access (authentication for gated datasets)?
    3. Schema validation - Does the filter column exist? Does the text column exist?
    4. Filter values - Does the filter value exist in the data?
    5. Data availability - Is there enough data to fulfill the requested size?
    6. Streamability - Can we stream or must we download?

Usage:
    from datasetforge.validator import validate_datasets, ValidationResult
    
    results = validate_datasets(config)
    
    for result in results:
        if result.success:
            print(f"✓ {result.dataset_identifier}")
        else:
            print(f"✗ {result.dataset_identifier}: {result.errors}")

Example Output:
    DatasetForge Validation Report
    ==========================
    
    ✓ bigcode/starcoderdata:python
      - Requested: 750 GB
      - Available: 50 GB (Python subset)
      - Streamable: Yes
      - Text column: content
    
    ✗ some/nonexistent-dataset
      - Error: Dataset not found

Compatibility Notes:
    This module handles compatibility with different versions of the
    HuggingFace `datasets` library:
    
    - datasets >= 3.0.0: Uses trust_remote_code parameter differently
    - datasets >= 2.16.0: Standard trust_remote_code support
    
    The module automatically detects the library version and adjusts
    its behavior accordingly.

Data Directory Support:
    Some datasets (like bigcode/starcoderdata) organize data by subdirectories
    instead of using filter columns. Use data_dir parameter to select specific
    subdirectories (e.g., data_dir="python" for Python code only).

Performance Notes:
    Validation uses streaming mode to avoid downloading large datasets.
    Only 1 row is sampled to verify schema - no bulk downloads during validation.
    The actual data downloading happens during the build phase, not validation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError, GatedRepoError
from datasets import load_dataset, load_dataset_builder, get_dataset_config_names

from datasetforge.config import DatasetForgeConfig, DatasetEntry, FilterConfig
from datasetforge.logger import get_logger

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Size Formatting Utilities
# ============================================


def format_size(size_gb: float) -> str:
    """
    Format a size in GB to a human-readable string.
    
    Uses appropriate units (KB, MB, GB, TB) based on size.
    
    Args:
        size_gb: Size in gigabytes
        
    Returns:
        Formatted string like "1.5 GB", "500 MB", "2.1 TB"
    """
    if size_gb is None:
        return "unknown"
    
    # Convert to bytes for easier calculation
    size_bytes = size_gb * (1024 ** 3)
    
    if size_bytes < 1024:
        return f"{size_bytes:.0f} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.1f} MB"
    elif size_bytes < 1024 ** 4:
        return f"{size_bytes / (1024 ** 3):.2f} GB"
    else:
        return f"{size_bytes / (1024 ** 4):.2f} TB"


def format_size_comparison(requested_gb: float, available_gb: Optional[float]) -> str:
    """
    Format a size comparison for display.
    
    Args:
        requested_gb: Requested size in GB
        available_gb: Available size in GB (or None)
        
    Returns:
        Formatted comparison string
    """
    req_str = format_size(requested_gb)
    
    if available_gb is None:
        return f"Requested: {req_str}, Available: unknown"
    
    avail_str = format_size(available_gb)
    return f"Requested: {req_str}, Available: {avail_str}"


# ============================================
# Datasets Library Compatibility
# ============================================

# Check datasets library version for compatibility
try:
    import datasets
    DATASETS_VERSION = tuple(int(x) for x in datasets.__version__.split('.')[:2])
    logger.debug(f"Detected datasets library version: {datasets.__version__}")
except Exception:
    DATASETS_VERSION = (2, 16)  # Assume minimum supported version
    logger.warning("Could not detect datasets version, assuming 2.16.x")


def _load_dataset_builder_compat(
    path: str,
    name: Optional[str] = None,
    data_dir: Optional[str] = None,
    token: Optional[str] = None,
):
    """
    Load dataset builder with compatibility handling for different
    versions of the datasets library.
    
    Args:
        path: Dataset path/name on HuggingFace
        name: Dataset configuration/subset name
        data_dir: Data directory for datasets organized by subdirectory
                  (e.g., "python" for starcoderdata)
        token: HuggingFace authentication token
        
    Returns:
        Dataset builder object
        
    Raises:
        Various exceptions from datasets library
    """
    # Build kwargs
    kwargs = {
        "path": path,
        "token": token,
    }
    if name:
        kwargs["name"] = name
    if data_dir:
        kwargs["data_dir"] = data_dir
    
    # Try with trust_remote_code first (works for most cases)
    try:
        return load_dataset_builder(**kwargs, trust_remote_code=True)
    except TypeError as e:
        # If trust_remote_code is not supported, try without it
        if "trust_remote_code" in str(e):
            logger.debug(f"trust_remote_code not supported, retrying without it")
            return load_dataset_builder(**kwargs)
        raise
    except Exception as e:
        # For ParquetConfig errors, try alternative approach
        error_msg = str(e)
        if "ParquetConfig" in error_msg and "trust_remote_code" in error_msg:
            logger.debug(f"ParquetConfig compatibility issue, trying without trust_remote_code")
            try:
                return load_dataset_builder(**kwargs)
            except Exception:
                pass  # Fall through to re-raise original error
        raise


def _load_dataset_streaming(
    path: str,
    name: Optional[str] = None,
    data_dir: Optional[str] = None,
    split: str = "train",
    token: Optional[str] = None,
):
    """
    Load dataset in streaming mode for efficient validation.
    
    Streaming mode allows us to validate schema without downloading
    the entire dataset. Only downloads data as we iterate.
    
    Args:
        path: Dataset path/name on HuggingFace
        name: Dataset configuration/subset name
        data_dir: Data directory for datasets organized by subdirectory
                  (e.g., "python" for starcoderdata)
        split: Dataset split to load
        token: HuggingFace authentication token
        
    Returns:
        IterableDataset object for streaming
        
    Raises:
        Various exceptions from datasets library
    """
    # Build kwargs - always use streaming=True for validation
    kwargs = {
        "path": path,
        "split": split,
        "token": token,
        "streaming": True,  # CRITICAL: Always stream for validation
    }
    if name:
        kwargs["name"] = name
    if data_dir:
        kwargs["data_dir"] = data_dir
    
    # Log what we're loading
    if data_dir:
        logger.debug(f"Loading dataset {path} with data_dir={data_dir} (streaming mode)")
    else:
        logger.debug(f"Loading dataset {path} (streaming mode)")
    
    # Try with trust_remote_code first
    try:
        return load_dataset(**kwargs, trust_remote_code=True)
    except TypeError as e:
        # If trust_remote_code is not supported, try without it
        if "trust_remote_code" in str(e):
            logger.debug(f"trust_remote_code not supported for load_dataset, retrying")
            return load_dataset(**kwargs)
        raise
    except Exception as e:
        # For ParquetConfig errors, try alternative approach
        error_msg = str(e)
        if "ParquetConfig" in error_msg and "trust_remote_code" in error_msg:
            logger.debug(f"ParquetConfig compatibility issue in load_dataset")
            try:
                return load_dataset(**kwargs)
            except Exception:
                pass  # Fall through to re-raise original error
        raise


# ============================================
# Validation Result
# ============================================


@dataclass
class ValidationResult:
    """
    Result of validating a single dataset entry.
    
    Attributes:
        dataset_identifier: Unique identifier for the dataset entry
        success: Whether validation passed
        errors: List of error messages
        warnings: List of warning messages
        requested_gb: Requested size in GB
        available_gb: Available size in GB (if determined)
        streamable: Whether the dataset supports streaming
        text_column: Validated text column name
        columns: List of available columns
        row_count: Estimated row count (if available)
        data_dir: Data directory used (if specified)
    """
    dataset_identifier: str
    success: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requested_gb: float = 0.0
    available_gb: Optional[float] = None
    streamable: Optional[bool] = None
    text_column: Optional[str] = None
    columns: list[str] = field(default_factory=list)
    row_count: Optional[int] = None
    data_dir: Optional[str] = None
    
    def add_error(self, error: str) -> None:
        """Add an error and mark validation as failed."""
        self.errors.append(error)
        self.success = False
    
    def add_warning(self, warning: str) -> None:
        """Add a warning without failing validation."""
        self.warnings.append(warning)
    
    @property
    def requested_size_str(self) -> str:
        """Get requested size as formatted string."""
        return format_size(self.requested_gb)
    
    @property
    def available_size_str(self) -> str:
        """Get available size as formatted string."""
        return format_size(self.available_gb) if self.available_gb is not None else "unknown"


# ============================================
# Validation Functions
# ============================================


def validate_datasets(
    config: DatasetForgeConfig,
    parallel: bool = True,
    max_workers: int = 4,
) -> list[ValidationResult]:
    """
    Validate all datasets in the configuration.
    
    This function checks each dataset entry for:
    - Existence on HuggingFace
    - Access permissions
    - Column availability
    - Filter validity
    - Data availability
    
    Validation uses streaming mode to avoid downloading large datasets.
    Only minimal data (1 row) is fetched to verify schema.
    
    Args:
        config: DatasetForge configuration object
        parallel: Whether to validate in parallel
        max_workers: Maximum number of parallel workers
        
    Returns:
        List of ValidationResult objects, one per dataset entry
    """
    logger.info(f"Validating {len(config.datasets)} dataset entries...")
    
    # Get HuggingFace token
    token = config.huggingface.token
    
    results = []
    
    if parallel and len(config.datasets) > 1:
        # Parallel validation
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _validate_single_dataset,
                    entry,
                    token,
                    config.validation.check_availability,
                    config.validation.availability_sample_size,
                ): entry
                for entry in config.datasets
            }
            
            for future in as_completed(futures):
                entry = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    logger.exception(f"Validation failed for {entry.identifier}: {e}")
                    result = ValidationResult(
                        dataset_identifier=entry.identifier,
                        requested_gb=entry.size_gb,
                        data_dir=entry.data_dir,
                    )
                    result.add_error(f"Validation error: {str(e)}")
                    results.append(result)
    else:
        # Sequential validation
        for entry in config.datasets:
            try:
                result = _validate_single_dataset(
                    entry,
                    token,
                    config.validation.check_availability,
                    config.validation.availability_sample_size,
                )
                results.append(result)
            except Exception as e:
                logger.exception(f"Validation failed for {entry.identifier}: {e}")
                result = ValidationResult(
                    dataset_identifier=entry.identifier,
                    requested_gb=entry.size_gb,
                    data_dir=entry.data_dir,
                )
                result.add_error(f"Validation error: {str(e)}")
                results.append(result)
    
    # Log summary
    passed = sum(1 for r in results if r.success)
    failed = len(results) - passed
    
    logger.info(f"Validation complete: {passed} passed, {failed} failed")
    
    return results


def _validate_single_dataset(
    entry: DatasetEntry,
    token: Optional[str],
    check_availability: bool,
    sample_size: int = 1000,
) -> ValidationResult:
    """
    Validate a single dataset entry.

    Uses metadata from dataset builder when possible, and streams
    only 1 row to verify schema if needed. No bulk downloads.

    Args:
        entry: Dataset entry to validate
        token: HuggingFace token for authentication
        check_availability: Whether to check data availability
        sample_size: Max rows to sample when availability must be
            verified by streaming (metadata is preferred when present)

    Returns:
        ValidationResult with validation status and details
    """
    result = ValidationResult(
        dataset_identifier=entry.identifier,
        requested_gb=entry.size_gb,
        data_dir=entry.data_dir,
    )
    
    logger.debug(f"Validating dataset: {entry.identifier}")
    if entry.data_dir:
        logger.debug(f"  Using data_dir: {entry.data_dir}")
    
    # Step 1: Check dataset existence and load builder (no download)
    try:
        builder = _load_dataset_builder_compat(
            entry.name,
            name=entry.subset,
            data_dir=entry.data_dir,
            token=token,
        )
        result.streamable = True  # If we got here, it's likely streamable
        
    except RepositoryNotFoundError:
        result.add_error(f"Dataset not found: {entry.name}")
        return result
        
    except GatedRepoError:
        if token:
            result.add_error(
                f"Access denied to gated dataset: {entry.name}. "
                "Please accept the license on HuggingFace."
            )
        else:
            result.add_error(
                f"Authentication required for gated dataset: {entry.name}. "
                "Set HF_TOKEN environment variable."
            )
        return result
        
    except Exception as e:
        error_msg = str(e)
        # Provide more helpful error messages for common issues
        if "trust_remote_code" in error_msg.lower():
            result.add_error(
                f"Dataset requires trust_remote_code but encountered compatibility issue. "
                f"Try updating the datasets library: pip install --upgrade datasets"
            )
        else:
            result.add_error(f"Failed to load dataset builder: {error_msg}")
        return result
    
    # Step 2: Get dataset info from metadata (no download)
    try:
        info = builder.info
        
        # Get columns from features
        if info.features:
            result.columns = list(info.features.keys())
            logger.debug(f"  Columns from metadata: {result.columns}")
        
        # Get estimated size from metadata
        if info.dataset_size:
            result.available_gb = info.dataset_size / (1024 ** 3)
            logger.debug(f"  Size from metadata: {format_size(result.available_gb)}")
        elif info.download_size:
            # Estimate: uncompressed is roughly 2-3x download size
            result.available_gb = (info.download_size * 2.5) / (1024 ** 3)
            logger.debug(f"  Estimated size: {format_size(result.available_gb)}")
        
        # Get row count from metadata
        if info.splits and entry.split in info.splits:
            split_info = info.splits[entry.split]
            result.row_count = split_info.num_examples
            logger.debug(f"  Row count from metadata: {result.row_count:,}")
            
    except Exception as e:
        logger.warning(f"Could not get dataset info for {entry.name}: {e}")
        result.add_warning("Could not determine dataset size from metadata")
    
    # Step 3: Validate text column from metadata
    if result.columns:
        if entry.text_column in result.columns:
            result.text_column = entry.text_column
            logger.debug(f"  Text column '{entry.text_column}' verified from metadata")
        else:
            result.add_error(
                f"Text column '{entry.text_column}' not found. "
                f"Available columns: {result.columns}"
            )
    else:
        # Columns not available in metadata, need to stream 1 row to check
        result.text_column = entry.text_column
        logger.debug(f"  Columns not in metadata, will verify via streaming")
    
    # Step 4: Validate filter column from metadata
    if entry.filter:
        if result.columns:
            if entry.filter.column not in result.columns:
                result.add_error(
                    f"Filter column '{entry.filter.column}' not found. "
                    f"Available columns: {result.columns}"
                )
        else:
            result.add_warning(
                f"Could not verify filter column '{entry.filter.column}' from metadata"
            )
    
    # Step 5: If columns not in metadata, stream 1 row to verify schema
    if check_availability and result.success and not result.columns:
        try:
            _check_schema_streaming(entry, result, token)
        except Exception as e:
            logger.warning(f"Could not verify schema for {entry.name}: {e}")
            result.add_warning(f"Could not verify schema via streaming: {str(e)}")
    
    # Step 6: Check if enough data is available (from metadata only)
    if result.available_gb is not None and entry.size_gb > 0:
        if result.available_gb < entry.size_gb:
            result.add_error(
                f"Insufficient data: requested {format_size(entry.size_gb)}, "
                f"but only {format_size(result.available_gb)} available"
            )
        elif result.available_gb < entry.size_gb * 1.1:
            result.add_warning(
                f"Available data ({format_size(result.available_gb)}) is close to "
                f"requested size ({format_size(entry.size_gb)})"
            )
    
    return result


def _check_schema_streaming(
    entry: DatasetEntry,
    result: ValidationResult,
    token: Optional[str],
) -> None:
    """
    Check schema by streaming exactly 1 row from the dataset.
    
    This is only called when metadata doesn't provide column information.
    Uses streaming mode to avoid downloading the entire dataset.
    
    Args:
        entry: Dataset entry to check
        result: ValidationResult to update
        token: HuggingFace token
    """
    logger.debug(f"Streaming 1 row from {entry.name} to verify schema")
    if entry.data_dir:
        logger.debug(f"  Using data_dir: {entry.data_dir}")
    
    try:
        # Load dataset in streaming mode
        dataset = _load_dataset_streaming(
            entry.name,
            name=entry.subset,
            data_dir=entry.data_dir,
            split=entry.split,
            token=token,
        )
        
        # Get just 1 row to check schema
        first_row = next(iter(dataset))
        
        # Extract column names from the first row
        result.columns = list(first_row.keys())
        logger.debug(f"  Columns from streaming: {result.columns}")
        
        # Verify text column exists
        if entry.text_column not in result.columns:
            result.add_error(
                f"Text column '{entry.text_column}' not found in dataset. "
                f"Available columns: {result.columns}"
            )
            return
        
        result.text_column = entry.text_column
        logger.debug(f"  Text column '{entry.text_column}' verified")
        
        # Verify filter column if specified
        if entry.filter:
            if entry.filter.column not in result.columns:
                result.add_error(
                    f"Filter column '{entry.filter.column}' not found. "
                    f"Available columns: {result.columns}"
                )
                return
            logger.debug(f"  Filter column '{entry.filter.column}' verified")
        
        # Mark as streamable since we successfully streamed
        result.streamable = True
        logger.debug(f"  Dataset verified as streamable")
            
    except StopIteration:
        result.add_error(f"Dataset appears to be empty: {entry.name}")
    except Exception as e:
        raise RuntimeError(f"Failed to stream dataset: {e}")


def validate_filter_values(
    dataset_name: str,
    filter_config: FilterConfig,
    token: Optional[str] = None,
    data_dir: Optional[str] = None,
    sample_size: int = 100,
) -> tuple[bool, list[str]]:
    """
    Validate that filter values exist in the dataset.
    
    This is a utility function to check if specific filter values
    are present in a dataset. Uses streaming to avoid bulk downloads.
    
    Args:
        dataset_name: HuggingFace dataset name
        filter_config: Filter configuration
        token: HuggingFace token
        data_dir: Data directory for datasets organized by subdirectory
        sample_size: Number of rows to sample for checking filter values
        
    Returns:
        Tuple of (success, list of found values)
    """
    try:
        # Use streaming mode
        dataset = _load_dataset_streaming(
            dataset_name,
            data_dir=data_dir,
            split="train",
            token=token,
        )
        
        # Get first row to check columns
        first_row = next(iter(dataset))
        
        if filter_config.column not in first_row:
            return False, []
        
        # Sample a few rows to find filter values (streaming)
        found_values = set()
        found_values.add(first_row[filter_config.column])
        
        # Stream additional rows if needed
        count = 1
        for row in dataset:
            found_values.add(row[filter_config.column])
            count += 1
            if count >= sample_size:
                break
        
        return True, list(found_values)
        
    except Exception as e:
        logger.error(f"Failed to validate filter values: {e}")
        return False, []


def get_available_subsets(
    dataset_name: str,
    token: Optional[str] = None,
) -> list[str]:
    """
    Get available subsets (configurations) for a dataset.
    
    Args:
        dataset_name: HuggingFace dataset name
        token: HuggingFace token
        
    Returns:
        List of available subset names
    """
    try:
        configs = get_dataset_config_names(dataset_name, token=token)
        return configs
    except Exception as e:
        logger.error(f"Failed to get dataset configs: {e}")
        return []


def check_dataset_access(
    dataset_name: str,
    token: Optional[str] = None,
) -> tuple[bool, str]:
    """
    Check if a dataset is accessible.
    
    Args:
        dataset_name: HuggingFace dataset name
        token: HuggingFace token
        
    Returns:
        Tuple of (accessible, message)
    """
    try:
        api = HfApi(token=token)
        info = api.dataset_info(dataset_name)
        
        if info.gated:
            if token:
                return True, "Gated dataset, access granted"
            else:
                return False, "Gated dataset, authentication required"
        
        return True, "Dataset accessible"
        
    except RepositoryNotFoundError:
        return False, "Dataset not found"
        
    except GatedRepoError:
        return False, "Gated dataset, access denied"
        
    except Exception as e:
        return False, f"Access check failed: {e}"


def print_validation_report(results: list[ValidationResult]) -> None:
    """
    Print a formatted validation report.
    
    Args:
        results: List of validation results
    """
    print("\n" + "=" * 60)
    print("  DatasetForge Validation Report")
    print("=" * 60 + "\n")
    
    passed = 0
    failed = 0
    
    for result in results:
        if result.success:
            passed += 1
            status = "✓ PASS"
        else:
            failed += 1
            status = "✗ FAIL"
        
        print(f"{status} {result.dataset_identifier}")
        print(f"  Requested: {result.requested_size_str}")
        
        if result.available_gb is not None:
            print(f"  Available: {result.available_size_str}")
        
        if result.data_dir:
            print(f"  Data dir: {result.data_dir}")
        
        if result.streamable is not None:
            print(f"  Streamable: {'Yes' if result.streamable else 'No'}")
        
        if result.text_column:
            print(f"  Text column: {result.text_column}")
        
        if result.row_count:
            print(f"  Row count: {result.row_count:,}")
        
        if result.errors:
            print(f"  Errors:")
            for error in result.errors:
                print(f"    - {error}")
        
        if result.warnings:
            print(f"  Warnings:")
            for warning in result.warnings:
                print(f"    - {warning}")
        
        print()
    
    print("=" * 60)
    
    if failed == 0:
        print(f"Validation PASSED: {passed}/{len(results)} datasets")
    else:
        print(f"Validation FAILED: {failed}/{len(results)} datasets had errors")
    
    print("=" * 60 + "\n")
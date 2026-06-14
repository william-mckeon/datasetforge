"""
DatasetForge Configuration Module

This module handles loading, parsing, and validating DatasetForge configuration files.
Configuration is YAML-based with strict schema validation to catch errors before
any data is downloaded.

The configuration follows a direct size specification approach - each dataset
entry specifies an exact size in gigabytes rather than percentages, eliminating
complex percentage math and making changes straightforward.

Configuration Sections:
    - version: Configuration schema version
    - output: Where and how to write the dataset
    - huggingface: HuggingFace API settings
    - processing: Parallel processing and memory settings
    - logging: Logging verbosity and output
    - validation: Pre-build validation behavior
    - datasets: List of dataset entries with size specifications

Example Configuration:
    version: "1.0"
    output:
      path: /output
      format: jsonl
      compression: gzip
      shard_size_gb: 5
    datasets:
      - name: bigcode/starcoderdata
        data_dir: python
        size_gb: 750
        text_column: content
        category: code

Usage:
    >>> from datasetforge.config import load_config, validate_config
    >>> config = load_config("config.yaml")
    >>> validate_config(config)
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import yaml
from jsonschema import validate, ValidationError as JsonSchemaValidationError

# ============================================
# Module Logger
# ============================================

logger = logging.getLogger(__name__)

# ============================================
# Configuration Schema Version
# ============================================

SUPPORTED_VERSIONS = ["1.0"]
CURRENT_VERSION = "1.0"

# ============================================
# Dataclasses for Configuration Sections
# ============================================


@dataclass
class FilterConfig:
    """
    Filter specification for dataset entries.
    
    Filters allow selecting subsets of data from a HuggingFace dataset
    based on column values.
    
    Attributes:
        column: Column name to filter on (e.g., "language")
        value: Value(s) to match (e.g., "Python" or ["Python", "JavaScript"])
        min: Minimum value for numeric range filters
        max: Maximum value for numeric range filters
    
    Examples:
        # Single value filter
        filter:
          column: language
          value: Python
        
        # Multiple values (OR)
        filter:
          column: language
          value: [Python, JavaScript]
        
        # Numeric range
        filter:
          column: score
          min: 0.8
          max: 1.0
    """
    column: str
    value: Optional[Union[str, list[str]]] = None
    min: Optional[float] = None
    max: Optional[float] = None
    
    def __post_init__(self):
        """Validate filter configuration."""
        if self.value is None and self.min is None and self.max is None:
            raise ValueError(
                f"Filter on column '{self.column}' must specify 'value', 'min', or 'max'"
            )
        if self.value is not None and (self.min is not None or self.max is not None):
            raise ValueError(
                f"Filter on column '{self.column}' cannot mix 'value' with 'min'/'max'"
            )
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        result = {"column": self.column}
        if self.value is not None:
            result["value"] = self.value
        if self.min is not None:
            result["min"] = self.min
        if self.max is not None:
            result["max"] = self.max
        return result


@dataclass
class DatasetEntry:
    """
    Single dataset entry in the configuration.
    
    Each entry specifies a HuggingFace dataset source and an exact size
    in gigabytes to extract. This direct size specification eliminates
    the need for complex percentage calculations.
    
    Attributes:
        name: HuggingFace dataset identifier (e.g., "bigcode/starcoderdata")
        size_gb: Target size in gigabytes (required)
        subset: Dataset subset/configuration name (optional)
        data_dir: Data directory for datasets organized by subdirectory (optional)
                  Used by datasets like starcoderdata where languages are in
                  separate directories (e.g., data_dir="python")
        split: Dataset split, defaults to "train"
        filter: Filter specification for selecting data subsets
        text_column: Column containing text data, defaults to "text"
        category: Organization category (e.g., "language", "code")
        description: Human-readable description of this entry
    
    Example:
        # Using data_dir for starcoderdata (language selection via directory)
        - name: bigcode/starcoderdata
          data_dir: python
          size_gb: 750
          text_column: content
          category: code
          description: "Python source code"
        
        # Using filter for datasets with language column
        - name: bigcode/the-stack-v2
          filter:
            column: language
            value: Python
          size_gb: 750
          text_column: content
          category: code
    """
    name: str
    size_gb: float
    subset: Optional[str] = None
    data_dir: Optional[str] = None
    split: str = "train"
    filter: Optional[FilterConfig] = None
    text_column: str = "text"
    category: Optional[str] = None
    description: Optional[str] = None
    
    def __post_init__(self):
        """Validate dataset entry."""
        if self.size_gb <= 0:
            raise ValueError(
                f"Dataset '{self.name}' size_gb must be positive, got {self.size_gb}"
            )
    
    @property
    def identifier(self) -> str:
        """
        Unique identifier for this dataset entry.
        
        Combines name, subset, data_dir, and filter value to create a unique key
        for progress tracking and deduplication.
        
        Returns:
            Unique string identifier
        """
        parts = [self.name]
        if self.subset:
            parts.append(self.subset)
        if self.data_dir:
            parts.append(self.data_dir)
        if self.filter and self.filter.value:
            if isinstance(self.filter.value, list):
                parts.append(",".join(self.filter.value))
            else:
                parts.append(str(self.filter.value))
        return ":".join(parts)
    
    @property
    def size_bytes(self) -> int:
        """Convert size_gb to bytes."""
        return int(self.size_gb * 1024 * 1024 * 1024)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        result = {
            "name": self.name,
            "size_gb": self.size_gb,
            "split": self.split,
            "text_column": self.text_column,
        }
        if self.subset:
            result["subset"] = self.subset
        if self.data_dir:
            result["data_dir"] = self.data_dir
        if self.filter:
            result["filter"] = self.filter.to_dict()
        if self.category:
            result["category"] = self.category
        if self.description:
            result["description"] = self.description
        return result


@dataclass
class OutputConfig:
    """
    Output configuration for dataset writing.
    
    Controls where and how the assembled dataset is written. Supports
    external storage (HDDs, NAS) through configurable output paths.
    
    Attributes:
        path: Output directory path (e.g., "/mnt/external-12tb/dataset")
        format: Output format - "jsonl", "parquet", or "arrow"
        compression: Compression type - "none", "gzip", or "zstd"
        shard_size_gb: Size of each output shard in gigabytes
        organize_by_category: If True, organize by category subdirectories
    """
    path: str = "./output"
    format: str = "jsonl"
    compression: str = "gzip"
    shard_size_gb: float = 5.0
    organize_by_category: bool = True
    
    def __post_init__(self):
        """Validate output configuration."""
        valid_formats = ["jsonl", "parquet", "arrow"]
        if self.format not in valid_formats:
            raise ValueError(
                f"Invalid output format '{self.format}'. "
                f"Must be one of: {valid_formats}"
            )
        
        valid_compressions = ["none", "gzip", "zstd"]
        if self.compression not in valid_compressions:
            raise ValueError(
                f"Invalid compression '{self.compression}'. "
                f"Must be one of: {valid_compressions}"
            )
        
        if self.shard_size_gb <= 0:
            raise ValueError(
                f"shard_size_gb must be positive, got {self.shard_size_gb}"
            )
    
    @property
    def shard_size_bytes(self) -> int:
        """Convert shard_size_gb to bytes."""
        return int(self.shard_size_gb * 1024 * 1024 * 1024)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "path": self.path,
            "format": self.format,
            "compression": self.compression,
            "shard_size_gb": self.shard_size_gb,
            "organize_by_category": self.organize_by_category,
        }


@dataclass
class HuggingFaceConfig:
    """
    HuggingFace API configuration.
    
    Settings for accessing HuggingFace datasets, including authentication
    for gated datasets like The Stack.
    
    Attributes:
        token_env: Environment variable name containing HF token
        cache_dir: Cache directory for HuggingFace metadata (defaults to ./cache)
        timeout: Request timeout in seconds
        max_retries: Number of retries for failed requests
    """
    token_env: str = "HF_TOKEN"
    cache_dir: str = "./cache"
    timeout: int = 30
    max_retries: int = 3
    
    def __post_init__(self):
        """Validate HuggingFace configuration."""
        if self.timeout <= 0:
            raise ValueError(f"timeout must be positive, got {self.timeout}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {self.max_retries}")
    
    @property
    def token(self) -> Optional[str]:
        """
        Get the HuggingFace token from environment.
        
        Returns:
            Token string if set, None otherwise
        """
        return os.environ.get(self.token_env)
    
    @property
    def has_token(self) -> bool:
        """Check if a HuggingFace token is available."""
        return self.token is not None and len(self.token) > 0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "token_env": self.token_env,
            "cache_dir": self.cache_dir,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }


@dataclass
class ProcessingConfig:
    """
    Processing configuration for parallel downloads and sampling.
    
    Controls CPU and memory usage during dataset building. Tune based
    on your system resources.
    
    Attributes:
        num_workers: Number of parallel download workers
        buffer_size_mb: Memory buffer per worker in megabytes
        shuffle_buffer: Shuffle buffer size in rows
        seed: Random seed for reproducibility
        deduplicate: Whether to deduplicate content
        min_text_length: Minimum text length in characters
        max_text_length: Maximum text length (0 = no limit)
    """
    num_workers: int = 4
    buffer_size_mb: int = 512
    shuffle_buffer: int = 10000
    seed: int = 42
    deduplicate: bool = True
    min_text_length: int = 100
    max_text_length: int = 0
    max_dedup_entries: int = 5_000_000

    def __post_init__(self):
        """Validate processing configuration."""
        if self.num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {self.num_workers}")
        if self.buffer_size_mb <= 0:
            raise ValueError(f"buffer_size_mb must be positive, got {self.buffer_size_mb}")
        if self.shuffle_buffer < 0:
            raise ValueError(f"shuffle_buffer must be non-negative, got {self.shuffle_buffer}")
        if self.min_text_length < 0:
            raise ValueError(f"min_text_length must be non-negative, got {self.min_text_length}")
        if self.max_text_length < 0:
            raise ValueError(f"max_text_length must be non-negative, got {self.max_text_length}")
        if self.max_dedup_entries <= 0:
            raise ValueError(f"max_dedup_entries must be positive, got {self.max_dedup_entries}")
    
    @property
    def buffer_size_bytes(self) -> int:
        """Convert buffer_size_mb to bytes."""
        return self.buffer_size_mb * 1024 * 1024
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "num_workers": self.num_workers,
            "buffer_size_mb": self.buffer_size_mb,
            "shuffle_buffer": self.shuffle_buffer,
            "seed": self.seed,
            "deduplicate": self.deduplicate,
            "min_text_length": self.min_text_length,
            "max_text_length": self.max_text_length,
            "max_dedup_entries": self.max_dedup_entries,
        }


@dataclass
class LoggingConfig:
    """
    Logging configuration.
    
    Controls logging verbosity, output destinations, and progress display.
    
    Attributes:
        level: Log level - "DEBUG", "INFO", "WARNING", "ERROR"
        file: Log file path (None to disable file logging)
        progress_interval: Progress log interval in seconds
        rich_progress: Whether to show rich progress bars
    """
    level: str = "INFO"
    file: Optional[str] = "./output/datasetforge.log"
    progress_interval: int = 60
    rich_progress: bool = True
    
    def __post_init__(self):
        """Validate logging configuration."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
        if self.level.upper() not in valid_levels:
            raise ValueError(
                f"Invalid log level '{self.level}'. "
                f"Must be one of: {valid_levels}"
            )
        self.level = self.level.upper()
        
        if self.progress_interval <= 0:
            raise ValueError(
                f"progress_interval must be positive, got {self.progress_interval}"
            )
    
    @property
    def log_level(self) -> int:
        """Get numeric log level for Python logging."""
        return getattr(logging, self.level)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "level": self.level,
            "file": self.file,
            "progress_interval": self.progress_interval,
            "rich_progress": self.rich_progress,
        }


@dataclass
class ValidationConfig:
    """
    Validation configuration.
    
    Controls pre-build validation behavior. Validation runs before any
    data is downloaded to catch configuration errors early.
    
    Attributes:
        fail_fast: Stop on first error or collect all errors
        check_availability: Check if enough data is available
        availability_sample_size: Sample size for availability checks
    """
    fail_fast: bool = False
    check_availability: bool = True
    availability_sample_size: int = 1000
    
    def __post_init__(self):
        """Validate validation configuration."""
        if self.availability_sample_size <= 0:
            raise ValueError(
                f"availability_sample_size must be positive, "
                f"got {self.availability_sample_size}"
            )
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "fail_fast": self.fail_fast,
            "check_availability": self.check_availability,
            "availability_sample_size": self.availability_sample_size,
        }


@dataclass
class DatasetForgeConfig:
    """
    Main DatasetForge configuration container.
    
    This is the top-level configuration object that contains all
    configuration sections and the list of dataset entries.
    
    Attributes:
        version: Configuration schema version
        output: Output configuration
        huggingface: HuggingFace API configuration
        processing: Processing configuration
        logging: Logging configuration
        validation: Validation configuration
        datasets: List of dataset entries
    
    Example:
        >>> config = load_config("config.yaml")
        >>> print(config.total_size_gb)
        10000.0
        >>> print(len(config.datasets))
        25
    """
    version: str
    output: OutputConfig
    huggingface: HuggingFaceConfig
    processing: ProcessingConfig
    logging: LoggingConfig
    validation: ValidationConfig
    datasets: list[DatasetEntry]
    
    def __post_init__(self):
        """Validate configuration."""
        if self.version not in SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported config version '{self.version}'. "
                f"Supported versions: {SUPPORTED_VERSIONS}"
            )
        
        if not self.datasets:
            raise ValueError("Configuration must include at least one dataset entry")
    
    @property
    def total_size_gb(self) -> float:
        """Calculate total target size in gigabytes."""
        return sum(ds.size_gb for ds in self.datasets)
    
    @property
    def total_size_bytes(self) -> int:
        """Calculate total target size in bytes."""
        return sum(ds.size_bytes for ds in self.datasets)
    
    @property
    def categories(self) -> set[str]:
        """Get unique categories from all dataset entries."""
        return {ds.category for ds in self.datasets if ds.category}
    
    @property
    def language_datasets(self) -> list[DatasetEntry]:
        """Get all language category datasets."""
        return [ds for ds in self.datasets if ds.category == "language"]
    
    @property
    def code_datasets(self) -> list[DatasetEntry]:
        """Get all code category datasets."""
        return [ds for ds in self.datasets if ds.category == "code"]
    
    @property
    def language_size_gb(self) -> float:
        """Total size of language datasets in GB."""
        return sum(ds.size_gb for ds in self.language_datasets)
    
    @property
    def code_size_gb(self) -> float:
        """Total size of code datasets in GB."""
        return sum(ds.size_gb for ds in self.code_datasets)
    
    def get_datasets_by_category(self, category: str) -> list[DatasetEntry]:
        """
        Get all datasets for a specific category.
        
        Args:
            category: Category name (e.g., "language", "code")
            
        Returns:
            List of dataset entries matching the category
        """
        return [ds for ds in self.datasets if ds.category == category]
    
    def to_dict(self) -> dict[str, Any]:
        """Convert entire configuration to dictionary."""
        return {
            "version": self.version,
            "output": self.output.to_dict(),
            "huggingface": self.huggingface.to_dict(),
            "processing": self.processing.to_dict(),
            "logging": self.logging.to_dict(),
            "validation": self.validation.to_dict(),
            "datasets": [ds.to_dict() for ds in self.datasets],
        }
    
    def summary(self) -> str:
        """
        Generate a human-readable summary of the configuration.
        
        Returns:
            Multi-line summary string
        """
        lines = [
            "DatasetForge Configuration Summary",
            "=" * 40,
            f"Version: {self.version}",
            f"Output: {self.output.path}",
            f"Format: {self.output.format} ({self.output.compression})",
            "",
            f"Total Datasets: {len(self.datasets)}",
            f"Total Size: {self.total_size_gb:,.1f} GB",
            "",
        ]
        
        # Category breakdown
        if self.categories:
            lines.append("Category Breakdown:")
            for category in sorted(self.categories):
                datasets = self.get_datasets_by_category(category)
                size = sum(ds.size_gb for ds in datasets)
                pct = (size / self.total_size_gb * 100) if self.total_size_gb > 0 else 0
                lines.append(f"  {category}: {size:,.1f} GB ({pct:.1f}%)")
        
        return "\n".join(lines)


# ============================================
# Configuration Loading Functions
# ============================================


def _parse_filter(filter_data: Optional[dict[str, Any]]) -> Optional[FilterConfig]:
    """
    Parse filter configuration from dictionary.
    
    Args:
        filter_data: Filter dictionary from YAML
        
    Returns:
        FilterConfig object or None
    """
    if filter_data is None:
        return None
    
    return FilterConfig(
        column=filter_data["column"],
        value=filter_data.get("value"),
        min=filter_data.get("min"),
        max=filter_data.get("max"),
    )


def _parse_dataset_entry(entry_data: dict[str, Any]) -> DatasetEntry:
    """
    Parse a single dataset entry from dictionary.
    
    Args:
        entry_data: Dataset entry dictionary from YAML
        
    Returns:
        DatasetEntry object
    """
    return DatasetEntry(
        name=entry_data["name"],
        size_gb=entry_data["size_gb"],
        subset=entry_data.get("subset"),
        data_dir=entry_data.get("data_dir"),
        split=entry_data.get("split", "train"),
        filter=_parse_filter(entry_data.get("filter")),
        text_column=entry_data.get("text_column", "text"),
        category=entry_data.get("category"),
        description=entry_data.get("description"),
    )


def load_config(config_path: Union[str, Path]) -> DatasetForgeConfig:
    """
    Load and parse a DatasetForge configuration file.
    
    This function reads a YAML configuration file, parses all sections,
    and returns a validated DatasetForgeConfig object.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Parsed and validated DatasetForgeConfig object
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML parsing fails
        ValueError: If configuration validation fails
    
    Example:
        >>> config = load_config("config.yaml")
        >>> print(config.total_size_gb)
        10000.0
    """
    config_path = Path(config_path)
    
    logger.info(f"Loading configuration from {config_path}")
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    # Load YAML
    with open(config_path, "r", encoding="utf-8") as f:
        try:
            raw_config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            logger.error(f"Failed to parse YAML: {e}")
            raise
    
    if raw_config is None:
        raise ValueError("Configuration file is empty")
    
    # Parse version
    version = raw_config.get("version", CURRENT_VERSION)
    
    # Parse output configuration
    output_data = raw_config.get("output", {})
    output = OutputConfig(
        path=output_data.get("path", "./output"),
        format=output_data.get("format", "jsonl"),
        compression=output_data.get("compression", "gzip"),
        shard_size_gb=output_data.get("shard_size_gb", 5.0),
        organize_by_category=output_data.get("organize_by_category", True),
    )
    
    # Parse HuggingFace configuration
    hf_data = raw_config.get("huggingface", {})
    huggingface = HuggingFaceConfig(
        token_env=hf_data.get("token_env", "HF_TOKEN"),
        cache_dir=hf_data.get("cache_dir", "./cache"),
        timeout=hf_data.get("timeout", 30),
        max_retries=hf_data.get("max_retries", 3),
    )
    
    # Parse processing configuration
    proc_data = raw_config.get("processing", {})
    processing = ProcessingConfig(
        num_workers=proc_data.get("num_workers", 4),
        buffer_size_mb=proc_data.get("buffer_size_mb", 512),
        shuffle_buffer=proc_data.get("shuffle_buffer", 10000),
        seed=proc_data.get("seed", 42),
        deduplicate=proc_data.get("deduplicate", True),
        min_text_length=proc_data.get("min_text_length", 100),
        max_text_length=proc_data.get("max_text_length", 0),
        max_dedup_entries=proc_data.get("max_dedup_entries", 5_000_000),
    )
    
    # Parse logging configuration
    log_data = raw_config.get("logging", {})
    logging_config = LoggingConfig(
        level=log_data.get("level", "INFO"),
        file=log_data.get("file", "./output/datasetforge.log"),
        progress_interval=log_data.get("progress_interval", 60),
        rich_progress=log_data.get("rich_progress", True),
    )
    
    # Parse validation configuration
    val_data = raw_config.get("validation", {})
    validation = ValidationConfig(
        fail_fast=val_data.get("fail_fast", False),
        check_availability=val_data.get("check_availability", True),
        availability_sample_size=val_data.get("availability_sample_size", 1000),
    )
    
    # Parse dataset entries
    datasets_data = raw_config.get("datasets", [])
    if not datasets_data:
        raise ValueError("Configuration must include at least one dataset entry")
    
    datasets = []
    for i, entry_data in enumerate(datasets_data):
        try:
            entry = _parse_dataset_entry(entry_data)
            datasets.append(entry)
        except (KeyError, ValueError) as e:
            raise ValueError(f"Error parsing dataset entry {i}: {e}")
    
    # Create configuration object
    config = DatasetForgeConfig(
        version=version,
        output=output,
        huggingface=huggingface,
        processing=processing,
        logging=logging_config,
        validation=validation,
        datasets=datasets,
    )
    
    logger.info(f"Loaded configuration with {len(datasets)} dataset entries")
    logger.info(f"Total target size: {config.total_size_gb:,.1f} GB")
    
    return config


def validate_config(config: DatasetForgeConfig) -> list[str]:
    """
    Perform additional validation on a loaded configuration.
    
    This validates beyond basic schema checks, including:
    - Duplicate dataset identifiers
    - Output path accessibility
    - Reasonable size values
    
    Args:
        config: Loaded DatasetForgeConfig object
        
    Returns:
        List of warning messages (empty if no warnings)
        
    Raises:
        ValueError: If validation fails with errors
    """
    warnings = []
    errors = []
    
    # Check for duplicate dataset identifiers
    identifiers = [ds.identifier for ds in config.datasets]
    seen = set()
    for identifier in identifiers:
        if identifier in seen:
            errors.append(f"Duplicate dataset identifier: {identifier}")
        seen.add(identifier)
    
    # Check output path
    output_path = Path(config.output.path)
    if output_path.exists() and not output_path.is_dir():
        errors.append(f"Output path exists but is not a directory: {output_path}")
    
    # Check for very large individual datasets
    for ds in config.datasets:
        if ds.size_gb > 5000:
            warnings.append(
                f"Dataset '{ds.identifier}' requests {ds.size_gb:,.0f} GB - "
                "this may take a very long time"
            )
    
    # Check total size
    if config.total_size_gb > 20000:
        warnings.append(
            f"Total size {config.total_size_gb:,.0f} GB exceeds 20TB - "
            "ensure sufficient storage"
        )
    
    # Log warnings
    for warning in warnings:
        logger.warning(warning)
    
    # Raise errors
    if errors:
        error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(error_msg)
    
    return warnings


def save_config(config: DatasetForgeConfig, path: Union[str, Path]) -> None:
    """
    Save a configuration object to a YAML file.
    
    Args:
        config: DatasetForgeConfig object to save
        path: Output path for YAML file
    """
    path = Path(path)
    
    logger.info(f"Saving configuration to {path}")
    
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(
            config.to_dict(),
            f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )
    
    logger.info("Configuration saved successfully")
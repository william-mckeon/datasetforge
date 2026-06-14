"""
Tests for DatasetForge Configuration Module

This module tests the configuration loading, parsing, and validation
functionality in datasetforge/config.py.

Test Coverage:
    - YAML loading and parsing
    - Default value handling
    - Configuration validation
    - Filter configuration parsing
    - Dataset entry parsing
    - Error handling for invalid configs
    - Size calculations
    - Configuration serialization

Run with:
    pytest tests/test_config.py -v
"""

import pytest
import tempfile
from pathlib import Path

from datasetforge.config import (
    DatasetForgeConfig,
    DatasetEntry,
    OutputConfig,
    ProcessingConfig,
    LoggingConfig,
    ValidationConfig,
    HuggingFaceConfig,
    FilterConfig,
    load_config,
    validate_config,
    save_config,
)


# ============================================
# Fixtures
# ============================================


@pytest.fixture
def minimal_config_yaml():
    """Minimal valid configuration YAML."""
    return """
version: "1.0"

datasets:
  - name: HuggingFaceFW/fineweb-edu
    size_gb: 100
"""


@pytest.fixture
def full_config_yaml():
    """Full configuration YAML with all options."""
    return """
version: "1.0"

output:
  path: /output
  format: jsonl
  compression: gzip
  shard_size_gb: 5
  organize_by_category: true

huggingface:
  token_env: HF_TOKEN
  cache_dir: /cache
  timeout: 30
  max_retries: 3

processing:
  num_workers: 4
  buffer_size_mb: 512
  shuffle_buffer: 10000
  seed: 42
  deduplicate: true
  min_text_length: 100
  max_text_length: 0

logging:
  level: INFO
  file: /output/datasetforge.log
  progress_interval: 60
  rich_progress: true

validation:
  fail_fast: false
  check_availability: true
  availability_sample_size: 1000

datasets:
  - name: HuggingFaceFW/fineweb-edu
    size_gb: 1500
    text_column: text
    category: language
    description: "Educational web content"

  - name: bigcode/the-stack-v2
    filter:
      column: language
      value: Python
    size_gb: 750
    text_column: content
    category: code
    description: "Python source code"
"""


@pytest.fixture
def config_with_filter_yaml():
    """Configuration with various filter types."""
    return """
version: "1.0"

datasets:
  - name: dataset1
    filter:
      column: language
      value: Python
    size_gb: 100

  - name: dataset2
    filter:
      column: language
      value: [Python, JavaScript, TypeScript]
    size_gb: 200

  - name: dataset3
    filter:
      column: score
      min: 0.8
      max: 1.0
    size_gb: 50
"""


@pytest.fixture
def temp_config_file(minimal_config_yaml):
    """Create a temporary config file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(minimal_config_yaml)
        f.flush()
        yield Path(f.name)
    Path(f.name).unlink(missing_ok=True)


# ============================================
# Test: Configuration Loading
# ============================================


class TestConfigLoading:
    """Tests for configuration file loading."""
    
    def test_load_minimal_config(self, temp_config_file):
        """Test loading a minimal valid configuration."""
        config = load_config(temp_config_file)
        
        assert config is not None
        assert config.version == "1.0"
        assert len(config.datasets) == 1
        assert config.datasets[0].name == "HuggingFaceFW/fineweb-edu"
        assert config.datasets[0].size_gb == 100
    
    def test_load_full_config(self, full_config_yaml):
        """Test loading a full configuration with all options."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        # Check output config
        assert config.output.path == "/output"
        assert config.output.format == "jsonl"
        assert config.output.compression == "gzip"
        assert config.output.shard_size_gb == 5
        assert config.output.organize_by_category is True
        
        # Check huggingface config
        assert config.huggingface.token_env == "HF_TOKEN"
        assert config.huggingface.cache_dir == "/cache"
        assert config.huggingface.timeout == 30
        assert config.huggingface.max_retries == 3
        
        # Check processing config
        assert config.processing.num_workers == 4
        assert config.processing.buffer_size_mb == 512
        assert config.processing.shuffle_buffer == 10000
        assert config.processing.seed == 42
        assert config.processing.deduplicate is True
        assert config.processing.min_text_length == 100
        
        # Check logging config
        assert config.logging.level == "INFO"
        assert config.logging.rich_progress is True
        
        # Check validation config
        assert config.validation.fail_fast is False
        assert config.validation.check_availability is True
        
        # Check datasets
        assert len(config.datasets) == 2
        assert config.datasets[0].category == "language"
        assert config.datasets[1].category == "code"
        assert config.datasets[1].filter is not None
        assert config.datasets[1].filter.column == "language"
        assert config.datasets[1].filter.value == "Python"
    
    def test_load_nonexistent_file(self):
        """Test that loading a nonexistent file raises an error."""
        with pytest.raises(FileNotFoundError):
            load_config(Path("/nonexistent/config.yaml"))
    
    def test_load_invalid_yaml(self):
        """Test that invalid YAML raises an error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: yaml: content: [")
            f.flush()
            with pytest.raises(Exception):  # yaml.YAMLError
                load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
    
    def test_load_empty_config(self):
        """Test that an empty config raises an error."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("")
            f.flush()
            with pytest.raises(ValueError):
                load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)


# ============================================
# Test: Default Values
# ============================================


class TestDefaultValues:
    """Tests for default configuration values."""
    
    def test_output_defaults(self, temp_config_file):
        """Test default output configuration values."""
        config = load_config(temp_config_file)

        assert config.output.path == "./output"
        assert config.output.format == "jsonl"
        assert config.output.compression == "gzip"
        assert config.output.shard_size_gb == 5.0
        assert config.output.organize_by_category is True
    
    def test_processing_defaults(self, temp_config_file):
        """Test default processing configuration values."""
        config = load_config(temp_config_file)
        
        assert config.processing.num_workers == 4
        assert config.processing.buffer_size_mb == 512
        assert config.processing.shuffle_buffer == 10000
        assert config.processing.seed == 42
        assert config.processing.deduplicate is True
        assert config.processing.min_text_length == 100
        assert config.processing.max_text_length == 0
    
    def test_dataset_entry_defaults(self, temp_config_file):
        """Test default dataset entry values."""
        config = load_config(temp_config_file)
        dataset = config.datasets[0]
        
        assert dataset.subset is None
        assert dataset.split == "train"
        assert dataset.filter is None
        assert dataset.text_column == "text"
        assert dataset.category is None
        assert dataset.description is None


# ============================================
# Test: Filter Configuration
# ============================================


class TestFilterConfig:
    """Tests for filter configuration parsing."""
    
    def test_value_filter(self, config_with_filter_yaml):
        """Test single value filter."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(config_with_filter_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        filter_config = config.datasets[0].filter
        assert filter_config is not None
        assert filter_config.column == "language"
        assert filter_config.value == "Python"
        assert filter_config.min is None
        assert filter_config.max is None
    
    def test_list_filter(self, config_with_filter_yaml):
        """Test list value filter."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(config_with_filter_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        filter_config = config.datasets[1].filter
        assert filter_config is not None
        assert filter_config.column == "language"
        assert isinstance(filter_config.value, list)
        assert "Python" in filter_config.value
        assert "JavaScript" in filter_config.value
        assert "TypeScript" in filter_config.value
    
    def test_range_filter(self, config_with_filter_yaml):
        """Test range filter."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(config_with_filter_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        filter_config = config.datasets[2].filter
        assert filter_config is not None
        assert filter_config.column == "score"
        assert filter_config.min == 0.8
        assert filter_config.max == 1.0
        assert filter_config.value is None
    
    def test_filter_config_validation(self):
        """Test filter configuration validation."""
        # Valid value filter
        filter_config = FilterConfig(column="language", value="Python")
        assert filter_config.column == "language"
        
        # Valid range filter
        filter_config = FilterConfig(column="score", min=0.5, max=1.0)
        assert filter_config.min == 0.5
        
        # Invalid: no conditions
        with pytest.raises(ValueError):
            FilterConfig(column="language")
        
        # Invalid: mixed value and range
        with pytest.raises(ValueError):
            FilterConfig(column="language", value="Python", min=0.5)


# ============================================
# Test: Dataset Entry
# ============================================


class TestDatasetEntry:
    """Tests for dataset entry configuration."""
    
    def test_dataset_entry_creation(self):
        """Test creating a dataset entry."""
        entry = DatasetEntry(
            name="bigcode/the-stack-v2",
            size_gb=750,
            text_column="content",
            category="code",
        )
        
        assert entry.name == "bigcode/the-stack-v2"
        assert entry.size_gb == 750
        assert entry.text_column == "content"
        assert entry.category == "code"
    
    def test_dataset_entry_identifier(self):
        """Test dataset entry identifier generation."""
        # Simple entry
        entry = DatasetEntry(name="dataset", size_gb=100)
        assert entry.identifier == "dataset"
        
        # With subset
        entry = DatasetEntry(name="dataset", subset="subset1", size_gb=100)
        assert entry.identifier == "dataset:subset1"
        
        # With filter
        entry = DatasetEntry(
            name="dataset",
            filter=FilterConfig(column="lang", value="Python"),
            size_gb=100,
        )
        assert entry.identifier == "dataset:Python"
        
        # With subset and filter
        entry = DatasetEntry(
            name="dataset",
            subset="subset1",
            filter=FilterConfig(column="lang", value="Python"),
            size_gb=100,
        )
        assert entry.identifier == "dataset:subset1:Python"
    
    def test_dataset_entry_size_bytes(self):
        """Test size conversion to bytes."""
        entry = DatasetEntry(name="dataset", size_gb=1)
        assert entry.size_bytes == 1024 * 1024 * 1024
        
        entry = DatasetEntry(name="dataset", size_gb=750)
        assert entry.size_bytes == 750 * 1024 * 1024 * 1024
    
    def test_dataset_entry_invalid_size(self):
        """Test that invalid size raises an error."""
        with pytest.raises(ValueError):
            DatasetEntry(name="dataset", size_gb=0)
        
        with pytest.raises(ValueError):
            DatasetEntry(name="dataset", size_gb=-100)
    
    def test_dataset_entry_to_dict(self):
        """Test serialization to dictionary."""
        entry = DatasetEntry(
            name="dataset",
            size_gb=100,
            filter=FilterConfig(column="lang", value="Python"),
            category="code",
        )
        
        d = entry.to_dict()
        assert d["name"] == "dataset"
        assert d["size_gb"] == 100
        assert d["filter"]["column"] == "lang"
        assert d["filter"]["value"] == "Python"
        assert d["category"] == "code"


# ============================================
# Test: Configuration Validation
# ============================================


class TestConfigValidation:
    """Tests for configuration validation."""
    
    def test_validate_valid_config(self, temp_config_file):
        """Test validation of a valid configuration."""
        config = load_config(temp_config_file)
        warnings = validate_config(config)
        
        # Should not raise, may have warnings
        assert isinstance(warnings, list)
    
    def test_validate_duplicate_identifiers(self):
        """Test detection of duplicate dataset identifiers."""
        yaml_content = """
version: "1.0"

datasets:
  - name: same-dataset
    size_gb: 100
  - name: same-dataset
    size_gb: 200
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        with pytest.raises(ValueError) as exc_info:
            validate_config(config)
        
        assert "Duplicate" in str(exc_info.value)
    
    def test_validate_large_dataset_warning(self):
        """Test warning for very large dataset requests."""
        yaml_content = """
version: "1.0"

datasets:
  - name: huge-dataset
    size_gb: 6000
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        warnings = validate_config(config)
        assert any("6,000 GB" in w or "6000" in w for w in warnings)


# ============================================
# Test: Size Calculations
# ============================================


class TestSizeCalculations:
    """Tests for configuration size calculations."""
    
    def test_total_size_gb(self, full_config_yaml):
        """Test total size calculation."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        # 1500 + 750 = 2250 GB
        assert config.total_size_gb == 2250
    
    def test_total_size_bytes(self, full_config_yaml):
        """Test total size in bytes calculation."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        expected_bytes = 2250 * 1024 * 1024 * 1024
        assert config.total_size_bytes == expected_bytes
    
    def test_category_sizes(self, full_config_yaml):
        """Test per-category size calculations."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        assert config.language_size_gb == 1500
        assert config.code_size_gb == 750
    
    def test_shard_size_bytes(self, full_config_yaml):
        """Test shard size conversion."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        expected_bytes = 5 * 1024 * 1024 * 1024
        assert config.output.shard_size_bytes == expected_bytes


# ============================================
# Test: Configuration Serialization
# ============================================


class TestConfigSerialization:
    """Tests for configuration serialization."""
    
    def test_config_to_dict(self, full_config_yaml):
        """Test configuration to dictionary conversion."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        d = config.to_dict()
        
        assert d["version"] == "1.0"
        assert d["output"]["format"] == "jsonl"
        assert len(d["datasets"]) == 2
    
    def test_config_summary(self, full_config_yaml):
        """Test configuration summary generation."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        summary = config.summary()
        
        assert "2,250" in summary or "2250" in summary  # Total size
        assert "language" in summary.lower()
        assert "code" in summary.lower()
    
    def test_save_and_reload_config(self, full_config_yaml):
        """Test saving and reloading configuration."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(full_config_yaml)
            f.flush()
            original_config = load_config(Path(f.name))
        Path(f.name).unlink(missing_ok=True)
        
        # Save to new file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            save_path = Path(f.name)
        
        save_config(original_config, save_path)
        
        # Reload
        reloaded_config = load_config(save_path)
        save_path.unlink(missing_ok=True)
        
        # Compare
        assert reloaded_config.version == original_config.version
        assert reloaded_config.total_size_gb == original_config.total_size_gb
        assert len(reloaded_config.datasets) == len(original_config.datasets)


# ============================================
# Test: Output Configuration
# ============================================


class TestOutputConfig:
    """Tests for output configuration."""
    
    def test_valid_formats(self):
        """Test valid output formats."""
        for fmt in ["jsonl", "parquet", "arrow"]:
            config = OutputConfig(format=fmt)
            assert config.format == fmt
    
    def test_invalid_format(self):
        """Test invalid output format."""
        with pytest.raises(ValueError):
            OutputConfig(format="csv")
    
    def test_valid_compressions(self):
        """Test valid compression types."""
        for comp in ["none", "gzip", "zstd"]:
            config = OutputConfig(compression=comp)
            assert config.compression == comp
    
    def test_invalid_compression(self):
        """Test invalid compression type."""
        with pytest.raises(ValueError):
            OutputConfig(compression="lz4")
    
    def test_invalid_shard_size(self):
        """Test invalid shard size."""
        with pytest.raises(ValueError):
            OutputConfig(shard_size_gb=0)
        
        with pytest.raises(ValueError):
            OutputConfig(shard_size_gb=-5)


# ============================================
# Test: Processing Configuration
# ============================================


class TestProcessingConfig:
    """Tests for processing configuration."""
    
    def test_valid_config(self):
        """Test valid processing configuration."""
        config = ProcessingConfig(
            num_workers=8,
            buffer_size_mb=1024,
            shuffle_buffer=50000,
            seed=123,
        )
        assert config.num_workers == 8
        assert config.buffer_size_mb == 1024
    
    def test_invalid_num_workers(self):
        """Test invalid number of workers."""
        with pytest.raises(ValueError):
            ProcessingConfig(num_workers=0)
    
    def test_invalid_buffer_size(self):
        """Test invalid buffer size."""
        with pytest.raises(ValueError):
            ProcessingConfig(buffer_size_mb=-100)
    
    def test_buffer_size_bytes(self):
        """Test buffer size conversion to bytes."""
        config = ProcessingConfig(buffer_size_mb=512)
        assert config.buffer_size_bytes == 512 * 1024 * 1024


# ============================================
# Test: Logging Configuration
# ============================================


class TestLoggingConfig:
    """Tests for logging configuration."""
    
    def test_valid_levels(self):
        """Test valid log levels."""
        for level in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            config = LoggingConfig(level=level)
            assert config.level == level
    
    def test_case_insensitive_level(self):
        """Test case-insensitive log level."""
        config = LoggingConfig(level="info")
        assert config.level == "INFO"
    
    def test_invalid_level(self):
        """Test invalid log level."""
        with pytest.raises(ValueError):
            LoggingConfig(level="TRACE")
    
    def test_invalid_progress_interval(self):
        """Test invalid progress interval."""
        with pytest.raises(ValueError):
            LoggingConfig(progress_interval=0)
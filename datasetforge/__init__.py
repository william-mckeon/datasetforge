"""
DatasetForge - Configurable Dataset Builder for Language Models

A tool for building large-scale training datasets from HuggingFace sources
with exact size specifications, validation, and resumable builds.

DatasetForge automates the process of pulling, sampling, and assembling
datasets from HuggingFace into a unified training corpus, so you can build a
reproducible pretraining mix to an exact size specification.

Key Features:
    - Config-driven: YAML configuration controls everything
    - Validation-first: Validates all datasets before downloading anything
    - Streaming: Pulls data via HuggingFace streaming (no full downloads)
    - Resumable: Tracks progress, resumes interrupted builds
    - External storage: Output to any mounted path (external HDDs, NAS, cloud)
    - Docker-native: Runs anywhere with consistent behavior
    - Size-exact: Samples to hit exact gigabyte targets

Example Build Target:
    - Total Size: configurable (scales from a few GB to many TB)
    - Language: e.g. FineWeb-Edu, Wikipedia, OpenWebText2, arXiv, Books
    - Code: e.g. Python, JavaScript, Java, C/C++, Go, Rust

Example:
    >>> import datasetforge
    >>> print(datasetforge.__version__)
    '1.0.0'
    
    # Or run from command line:
    # datasetforge --config config.yaml
    # datasetforge --validate-only
    # datasetforge --dry-run
    # datasetforge --resume

For more information, see:
    - README.md: Project overview and quick start
    - docs/CONFIG_SCHEMA.md: Full configuration reference
    - docs/USAGE.md: Detailed usage examples
    - docs/TROUBLESHOOTING.md: Common issues and solutions

Repository: https://github.com/william-mckeon/datasetforge
License: Apache-2.0
"""

# ============================================
# Version Information
# ============================================

__version__ = "1.0.0"
__version_info__ = tuple(int(x) for x in __version__.split("."))

__author__ = "William McKeon"
__email__ = "william-mckeon@users.noreply.github.com"
__license__ = "Apache-2.0"

__title__ = "DatasetForge"
__description__ = "Configurable Dataset Builder for Language Models"
__url__ = "https://github.com/william-mckeon/datasetforge"

# ============================================
# Public API
# ============================================

from datasetforge.config import (
    DatasetForgeConfig,
    DatasetEntry,
    OutputConfig,
    ProcessingConfig,
    LoggingConfig,
    ValidationConfig,
    HuggingFaceConfig,
    load_config,
    validate_config,
)

from datasetforge.cli import main as cli_main

# ============================================
# Package Exports
# ============================================

__all__ = [
    # Version info
    "__version__",
    "__version_info__",
    "__author__",
    "__email__",
    "__license__",
    "__title__",
    "__description__",
    "__url__",
    # Configuration classes
    "DatasetForgeConfig",
    "DatasetEntry",
    "OutputConfig",
    "ProcessingConfig",
    "LoggingConfig",
    "ValidationConfig",
    "HuggingFaceConfig",
    # Configuration functions
    "load_config",
    "validate_config",
    # CLI
    "cli_main",
]

# ============================================
# Package Initialization Logging
# ============================================

import logging

# Create package logger
logger = logging.getLogger(__name__)

# Log package load at debug level
logger.debug(f"DatasetForge v{__version__} loaded")
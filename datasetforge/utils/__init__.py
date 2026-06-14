"""
DatasetForge Utilities Package

This package provides utility functions and helpers used throughout DatasetForge.

Modules:
    - size: Byte/GB calculations and conversions
    - filters: Dataset filtering utilities
    - checksums: SHA256 verification and generation

Usage:
    from datasetforge.utils import (
        bytes_to_gb,
        gb_to_bytes,
        format_size,
        apply_filter,
        generate_checksums,
        verify_checksums,
    )
    
    # Size conversions
    size_gb = bytes_to_gb(1024**3)  # 1.0
    size_bytes = gb_to_bytes(750)   # 805306368000
    
    # Filtering
    matches = apply_filter(row, filter_config)
    
    # Checksums
    checksums = generate_checksums(Path("/output"))
    valid = verify_checksums(Path("/output"), checksums)
"""

from datasetforge.utils.size import (
    bytes_to_gb,
    gb_to_bytes,
    bytes_to_mb,
    mb_to_bytes,
    bytes_to_tb,
    tb_to_bytes,
    format_size,
    parse_size,
    estimate_text_bytes,
    calculate_shard_count,
)

from datasetforge.utils.filters import (
    apply_filter,
    create_filter_function,
    FilterMatcher,
    validate_filter_config,
)

from datasetforge.utils.checksums import (
    compute_file_checksum,
    compute_string_checksum,
    generate_checksums,
    verify_checksums,
    load_checksums_file,
    save_checksums_file,
)

__all__ = [
    # Size utilities
    "bytes_to_gb",
    "gb_to_bytes",
    "bytes_to_mb",
    "mb_to_bytes",
    "bytes_to_tb",
    "tb_to_bytes",
    "format_size",
    "parse_size",
    "estimate_text_bytes",
    "calculate_shard_count",
    # Filter utilities
    "apply_filter",
    "create_filter_function",
    "FilterMatcher",
    "validate_filter_config",
    # Checksum utilities
    "compute_file_checksum",
    "compute_string_checksum",
    "generate_checksums",
    "verify_checksums",
    "load_checksums_file",
    "save_checksums_file",
]
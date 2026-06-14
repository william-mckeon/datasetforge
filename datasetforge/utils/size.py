"""
DatasetForge Size Utilities

This module provides functions for byte/size calculations and conversions.
It supports the direct size specification approach used by DatasetForge where
datasets are specified in exact gigabyte amounts.

Key Features:
    - Unit conversions (bytes <-> KB/MB/GB/TB)
    - Human-readable size formatting
    - Size string parsing (e.g., "750GB" -> bytes)
    - Text size estimation
    - Shard count calculation

Usage:
    from datasetforge.utils.size import (
        bytes_to_gb,
        gb_to_bytes,
        format_size,
        parse_size,
    )
    
    # Convert 750GB to bytes
    target_bytes = gb_to_bytes(750)  # 805306368000
    
    # Convert bytes back to GB
    size_gb = bytes_to_gb(target_bytes)  # 750.0
    
    # Format for display
    display = format_size(target_bytes)  # "750.0 GB"
    
    # Parse size string
    size = parse_size("1.5TB")  # 1649267441664
"""

from __future__ import annotations

import re
from typing import Union, Optional

# ============================================
# Constants
# ============================================

# Binary units (1024-based, used for storage)
BYTES_PER_KB = 1024
BYTES_PER_MB = 1024 ** 2
BYTES_PER_GB = 1024 ** 3
BYTES_PER_TB = 1024 ** 4
BYTES_PER_PB = 1024 ** 5

# Unit multipliers for parsing
SIZE_UNITS = {
    "b": 1,
    "kb": BYTES_PER_KB,
    "mb": BYTES_PER_MB,
    "gb": BYTES_PER_GB,
    "tb": BYTES_PER_TB,
    "pb": BYTES_PER_PB,
    # Alternative names
    "k": BYTES_PER_KB,
    "m": BYTES_PER_MB,
    "g": BYTES_PER_GB,
    "t": BYTES_PER_TB,
    "p": BYTES_PER_PB,
    # Full names
    "byte": 1,
    "bytes": 1,
    "kilobyte": BYTES_PER_KB,
    "kilobytes": BYTES_PER_KB,
    "megabyte": BYTES_PER_MB,
    "megabytes": BYTES_PER_MB,
    "gigabyte": BYTES_PER_GB,
    "gigabytes": BYTES_PER_GB,
    "terabyte": BYTES_PER_TB,
    "terabytes": BYTES_PER_TB,
    "petabyte": BYTES_PER_PB,
    "petabytes": BYTES_PER_PB,
}

# ============================================
# Unit Conversion Functions
# ============================================


def bytes_to_kb(bytes_value: int) -> float:
    """
    Convert bytes to kilobytes.
    
    Args:
        bytes_value: Size in bytes
        
    Returns:
        Size in kilobytes
    """
    return bytes_value / BYTES_PER_KB


def kb_to_bytes(kb_value: float) -> int:
    """
    Convert kilobytes to bytes.
    
    Args:
        kb_value: Size in kilobytes
        
    Returns:
        Size in bytes
    """
    return int(kb_value * BYTES_PER_KB)


def bytes_to_mb(bytes_value: int) -> float:
    """
    Convert bytes to megabytes.
    
    Args:
        bytes_value: Size in bytes
        
    Returns:
        Size in megabytes
    """
    return bytes_value / BYTES_PER_MB


def mb_to_bytes(mb_value: float) -> int:
    """
    Convert megabytes to bytes.
    
    Args:
        mb_value: Size in megabytes
        
    Returns:
        Size in bytes
    """
    return int(mb_value * BYTES_PER_MB)


def bytes_to_gb(bytes_value: int) -> float:
    """
    Convert bytes to gigabytes.
    
    This is the primary conversion used by DatasetForge since datasets
    are specified in gigabytes.
    
    Args:
        bytes_value: Size in bytes
        
    Returns:
        Size in gigabytes
        
    Example:
        >>> bytes_to_gb(1073741824)
        1.0
        >>> bytes_to_gb(805306368000)
        750.0
    """
    return bytes_value / BYTES_PER_GB


def gb_to_bytes(gb_value: float) -> int:
    """
    Convert gigabytes to bytes.
    
    This is the primary conversion used by DatasetForge since datasets
    are specified in gigabytes.
    
    Args:
        gb_value: Size in gigabytes
        
    Returns:
        Size in bytes
        
    Example:
        >>> gb_to_bytes(1.0)
        1073741824
        >>> gb_to_bytes(750)
        805306368000
    """
    return int(gb_value * BYTES_PER_GB)


def bytes_to_tb(bytes_value: int) -> float:
    """
    Convert bytes to terabytes.
    
    Args:
        bytes_value: Size in bytes
        
    Returns:
        Size in terabytes
        
    Example:
        >>> bytes_to_tb(10995116277760)
        10.0
    """
    return bytes_value / BYTES_PER_TB


def tb_to_bytes(tb_value: float) -> int:
    """
    Convert terabytes to bytes.
    
    Args:
        tb_value: Size in terabytes
        
    Returns:
        Size in bytes
        
    Example:
        >>> tb_to_bytes(10)
        10995116277760
    """
    return int(tb_value * BYTES_PER_TB)


# ============================================
# Formatting Functions
# ============================================


def format_size(
    bytes_value: int,
    precision: int = 1,
    binary: bool = True,
) -> str:
    """
    Format a byte count as a human-readable string.
    
    Automatically selects the appropriate unit based on the magnitude.
    
    Args:
        bytes_value: Size in bytes
        precision: Decimal places in output
        binary: Use binary (1024) or decimal (1000) units
        
    Returns:
        Formatted size string (e.g., "750.0 GB")
        
    Example:
        >>> format_size(1536)
        '1.5 KB'
        >>> format_size(1073741824)
        '1.0 GB'
        >>> format_size(10995116277760)
        '10.0 TB'
    """
    if bytes_value is None:
        return "unknown"
    
    if bytes_value < 0:
        return f"-{format_size(-bytes_value, precision, binary)}"
    
    divisor = 1024 if binary else 1000
    units = ["B", "KB", "MB", "GB", "TB", "PB", "EB"]
    
    for unit in units:
        if abs(bytes_value) < divisor:
            return f"{bytes_value:.{precision}f} {unit}"
        bytes_value /= divisor
    
    return f"{bytes_value:.{precision}f} EB"


def format_size_exact(bytes_value: int) -> str:
    """
    Format a byte count with exact value and human-readable equivalent.
    
    Args:
        bytes_value: Size in bytes
        
    Returns:
        Formatted string with both exact and human-readable values
        
    Example:
        >>> format_size_exact(1073741824)
        '1,073,741,824 bytes (1.0 GB)'
    """
    return f"{bytes_value:,} bytes ({format_size(bytes_value)})"


# ============================================
# Parsing Functions
# ============================================


def parse_size(size_string: str) -> int:
    """
    Parse a size string into bytes.
    
    Supports various formats:
    - "750GB", "750 GB", "750gb"
    - "1.5TB", "1.5 terabytes"
    - "500MB", "500 megabytes"
    - "1024" (interpreted as bytes)
    
    Args:
        size_string: Size string to parse
        
    Returns:
        Size in bytes
        
    Raises:
        ValueError: If the string cannot be parsed
        
    Example:
        >>> parse_size("750GB")
        805306368000
        >>> parse_size("1.5 TB")
        1649267441664
        >>> parse_size("500 megabytes")
        524288000
    """
    if not size_string:
        raise ValueError("Empty size string")
    
    # Clean the string
    size_string = size_string.strip().lower()
    
    # Try to parse as plain number (bytes)
    try:
        return int(float(size_string))
    except ValueError:
        pass
    
    # Parse with unit
    pattern = r'^([\d.]+)\s*([a-z]+)$'
    match = re.match(pattern, size_string)
    
    if not match:
        raise ValueError(f"Cannot parse size string: {size_string}")
    
    value_str, unit = match.groups()
    
    try:
        value = float(value_str)
    except ValueError:
        raise ValueError(f"Invalid numeric value: {value_str}")
    
    if unit not in SIZE_UNITS:
        raise ValueError(f"Unknown size unit: {unit}")
    
    return int(value * SIZE_UNITS[unit])


def parse_size_safe(size_string: str, default: int = 0) -> int:
    """
    Parse a size string into bytes, returning default on failure.
    
    Args:
        size_string: Size string to parse
        default: Default value if parsing fails
        
    Returns:
        Size in bytes or default value
    """
    try:
        return parse_size(size_string)
    except (ValueError, TypeError):
        return default


# ============================================
# Estimation Functions
# ============================================


def estimate_text_bytes(text: str) -> int:
    """
    Estimate the byte size of a text string.
    
    Uses UTF-8 encoding for accurate byte count.
    
    Args:
        text: Text string
        
    Returns:
        Estimated size in bytes
    """
    if not text:
        return 0
    return len(text.encode('utf-8'))


def estimate_row_bytes(row: dict, text_column: str = "text") -> int:
    """
    Estimate the byte size of a data row.
    
    Primarily counts the text column but includes overhead for
    other fields.
    
    Args:
        row: Data row dictionary
        text_column: Name of the text column
        
    Returns:
        Estimated size in bytes
    """
    total = 0
    
    for key, value in row.items():
        # Add key overhead
        total += len(key.encode('utf-8')) + 4  # Key + quotes + colon + comma
        
        # Add value size
        if isinstance(value, str):
            total += len(value.encode('utf-8')) + 2  # Quotes
        elif isinstance(value, bytes):
            total += len(value)
        elif isinstance(value, (int, float)):
            total += len(str(value))
        elif isinstance(value, bool):
            total += 5  # "true" or "false"
        elif value is None:
            total += 4  # "null"
        else:
            total += len(str(value))
    
    # JSON overhead (braces, etc.)
    total += 4
    
    return total


def estimate_average_row_size(
    sample_rows: list[dict],
    text_column: str = "text",
) -> int:
    """
    Estimate average row size from a sample.
    
    Args:
        sample_rows: List of sample rows
        text_column: Name of the text column
        
    Returns:
        Average row size in bytes
    """
    if not sample_rows:
        return 0
    
    total_bytes = sum(
        estimate_row_bytes(row, text_column)
        for row in sample_rows
    )
    
    return total_bytes // len(sample_rows)


# ============================================
# Shard Calculation Functions
# ============================================


def calculate_shard_count(
    total_bytes: int,
    shard_size_bytes: int,
) -> int:
    """
    Calculate the number of shards needed for a given total size.
    
    Args:
        total_bytes: Total data size in bytes
        shard_size_bytes: Maximum size per shard
        
    Returns:
        Number of shards (at least 1)
        
    Example:
        >>> calculate_shard_count(gb_to_bytes(750), gb_to_bytes(5))
        150
    """
    if shard_size_bytes <= 0:
        raise ValueError("shard_size_bytes must be positive")
    
    if total_bytes <= 0:
        return 1
    
    # Ceiling division
    return (total_bytes + shard_size_bytes - 1) // shard_size_bytes


def calculate_shard_sizes(
    total_bytes: int,
    shard_size_bytes: int,
) -> list[int]:
    """
    Calculate the size of each shard.
    
    Returns a list where all shards are shard_size_bytes except
    possibly the last one which contains the remainder.
    
    Args:
        total_bytes: Total data size in bytes
        shard_size_bytes: Maximum size per shard
        
    Returns:
        List of shard sizes in bytes
    """
    if total_bytes <= 0:
        return []
    
    num_shards = calculate_shard_count(total_bytes, shard_size_bytes)
    
    sizes = []
    remaining = total_bytes
    
    for i in range(num_shards):
        shard_size = min(shard_size_bytes, remaining)
        sizes.append(shard_size)
        remaining -= shard_size
    
    return sizes


# ============================================
# Validation Functions
# ============================================


def validate_size_positive(size_gb: float, name: str = "size") -> None:
    """
    Validate that a size is positive.
    
    Args:
        size_gb: Size in gigabytes
        name: Name for error messages
        
    Raises:
        ValueError: If size is not positive
    """
    if size_gb <= 0:
        raise ValueError(f"{name} must be positive, got {size_gb}")


def validate_size_reasonable(
    size_gb: float,
    max_gb: float = 100000,  # 100TB
    name: str = "size",
) -> None:
    """
    Validate that a size is within reasonable bounds.
    
    Args:
        size_gb: Size in gigabytes
        max_gb: Maximum allowed size
        name: Name for error messages
        
    Raises:
        ValueError: If size is out of bounds
    """
    validate_size_positive(size_gb, name)
    
    if size_gb > max_gb:
        raise ValueError(
            f"{name} exceeds maximum ({size_gb} GB > {max_gb} GB)"
        )
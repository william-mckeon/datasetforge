"""
DatasetForge Checksum Utilities

This module provides functions for generating and verifying SHA256 checksums.
Checksums are used to verify data integrity after the dataset build is complete.

Key Features:
    - File checksum computation (streaming for large files)
    - String/content checksum computation
    - Batch checksum generation for directories
    - Checksum verification
    - Checksum file loading and saving

Output Format:
    DatasetForge generates a checksums.sha256 file in the output directory
    with the following format (compatible with sha256sum):
    
    abc123def456...  path/to/file1.jsonl.gz
    789xyz012abc...  path/to/file2.jsonl.gz

Usage:
    from datasetforge.utils.checksums import (
        generate_checksums,
        verify_checksums,
        compute_file_checksum,
    )
    
    # Generate checksums for all output files
    checksums = generate_checksums(Path("/output"))
    
    # Verify checksums
    valid, errors = verify_checksums(Path("/output"), checksums)
    
    # Compute single file checksum
    checksum = compute_file_checksum(Path("/output/shard-00000.jsonl.gz"))
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from datasetforge.logger import get_logger, format_size

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Constants
# ============================================

# Buffer size for streaming file reads (1MB)
BUFFER_SIZE = 1024 * 1024

# Default hash algorithm
DEFAULT_ALGORITHM = "sha256"

# File extensions to include in checksums
CHECKSUM_EXTENSIONS = {
    ".jsonl", ".jsonl.gz", ".jsonl.zst",
    ".parquet",
    ".arrow",
    ".json",
}

# ============================================
# File Checksum Functions
# ============================================


def compute_file_checksum(
    file_path: Path,
    algorithm: str = DEFAULT_ALGORITHM,
    buffer_size: int = BUFFER_SIZE,
) -> str:
    """
    Compute the checksum of a file.
    
    Uses streaming to handle large files efficiently without
    loading the entire file into memory.
    
    Args:
        file_path: Path to the file
        algorithm: Hash algorithm (default: sha256)
        buffer_size: Read buffer size in bytes
        
    Returns:
        Hexadecimal checksum string
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        
    Example:
        >>> compute_file_checksum(Path("/output/shard-00000.jsonl.gz"))
        'a1b2c3d4e5f6...'
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    hasher = hashlib.new(algorithm)
    
    with open(file_path, "rb") as f:
        while True:
            data = f.read(buffer_size)
            if not data:
                break
            hasher.update(data)
    
    return hasher.hexdigest()


def compute_string_checksum(
    content: str,
    algorithm: str = DEFAULT_ALGORITHM,
) -> str:
    """
    Compute the checksum of a string.
    
    Args:
        content: String content to hash
        algorithm: Hash algorithm (default: sha256)
        
    Returns:
        Hexadecimal checksum string
        
    Example:
        >>> compute_string_checksum("Hello, World!")
        'dffd6021bb2bd5b0af676290809ec3a53191dd81c7f70a4b28688a362182986f'
    """
    hasher = hashlib.new(algorithm)
    hasher.update(content.encode('utf-8'))
    return hasher.hexdigest()


def compute_bytes_checksum(
    data: bytes,
    algorithm: str = DEFAULT_ALGORITHM,
) -> str:
    """
    Compute the checksum of bytes.
    
    Args:
        data: Bytes to hash
        algorithm: Hash algorithm (default: sha256)
        
    Returns:
        Hexadecimal checksum string
    """
    hasher = hashlib.new(algorithm)
    hasher.update(data)
    return hasher.hexdigest()


# ============================================
# Batch Checksum Generation
# ============================================


def generate_checksums(
    directory: Path,
    extensions: Optional[set[str]] = None,
    recursive: bool = True,
    parallel: bool = True,
    max_workers: int = 4,
) -> dict[str, str]:
    """
    Generate checksums for all files in a directory.
    
    Args:
        directory: Directory to scan
        extensions: File extensions to include (None = default set)
        recursive: Whether to scan subdirectories
        parallel: Whether to compute checksums in parallel
        max_workers: Maximum parallel workers
        
    Returns:
        Dictionary mapping relative file paths to checksums
        
    Example:
        >>> checksums = generate_checksums(Path("/output"))
        >>> checksums
        {
            'language/fineweb-edu/shard-00000.jsonl.gz': 'abc123...',
            'language/fineweb-edu/shard-00001.jsonl.gz': 'def456...',
            'code/python/shard-00000.jsonl.gz': '789xyz...',
        }
    """
    directory = Path(directory)
    
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    if extensions is None:
        extensions = CHECKSUM_EXTENSIONS
    
    # Find all files
    files = []
    if recursive:
        for ext in extensions:
            files.extend(directory.rglob(f"*{ext}"))
    else:
        for ext in extensions:
            files.extend(directory.glob(f"*{ext}"))
    
    # Filter to actual files (not directories), and skip internal bookkeeping
    # files. Dotfiles such as the build-state file (.datasetforge_state.json)
    # are rewritten after this runs, so checksumming them would guarantee a
    # later `sha256sum -c` mismatch. We checksum dataset output only.
    files = [
        f for f in files
        if f.is_file() and not f.name.startswith(".") and f.name != "checksums.sha256"
    ]

    if not files:
        logger.warning(f"No files found in {directory} with extensions {extensions}")
        return {}
    
    logger.info(f"Generating checksums for {len(files)} files...")
    
    checksums = {}
    
    if parallel and len(files) > 1:
        # Parallel checksum computation
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(compute_file_checksum, f): f
                for f in files
            }
            
            for future in as_completed(futures):
                file_path = futures[future]
                try:
                    checksum = future.result()
                    relative_path = file_path.relative_to(directory)
                    # POSIX separators so checksums.sha256 is portable and
                    # compatible with `sha256sum -c` on every platform.
                    checksums[relative_path.as_posix()] = checksum
                except Exception as e:
                    logger.error(f"Failed to compute checksum for {file_path}: {e}")
    else:
        # Sequential checksum computation
        for file_path in files:
            try:
                checksum = compute_file_checksum(file_path)
                relative_path = file_path.relative_to(directory)
                # POSIX separators so checksums.sha256 is portable and
                # compatible with `sha256sum -c` on every platform.
                checksums[relative_path.as_posix()] = checksum
            except Exception as e:
                logger.error(f"Failed to compute checksum for {file_path}: {e}")
    
    logger.info(f"Generated {len(checksums)} checksums")
    
    return checksums


# ============================================
# Checksum Verification
# ============================================


def verify_checksums(
    directory: Path,
    checksums: dict[str, str],
    fail_fast: bool = False,
) -> tuple[bool, list[str]]:
    """
    Verify file checksums against expected values.
    
    Args:
        directory: Base directory containing files
        checksums: Dictionary of relative paths to expected checksums
        fail_fast: Stop on first failure
        
    Returns:
        Tuple of (all_valid, list of error messages)
        
    Example:
        >>> valid, errors = verify_checksums(Path("/output"), checksums)
        >>> if valid:
        ...     print("All checksums verified!")
        >>> else:
        ...     for error in errors:
        ...         print(f"Error: {error}")
    """
    directory = Path(directory)
    errors = []
    verified = 0
    
    logger.info(f"Verifying {len(checksums)} checksums...")
    
    for relative_path, expected_checksum in checksums.items():
        file_path = directory / relative_path
        
        # Check file exists
        if not file_path.exists():
            errors.append(f"Missing file: {relative_path}")
            if fail_fast:
                break
            continue
        
        # Compute actual checksum
        try:
            actual_checksum = compute_file_checksum(file_path)
        except Exception as e:
            errors.append(f"Failed to read {relative_path}: {e}")
            if fail_fast:
                break
            continue
        
        # Compare checksums
        if actual_checksum != expected_checksum:
            errors.append(
                f"Checksum mismatch: {relative_path}\n"
                f"  Expected: {expected_checksum}\n"
                f"  Actual:   {actual_checksum}"
            )
            if fail_fast:
                break
        else:
            verified += 1
    
    all_valid = len(errors) == 0
    
    if all_valid:
        logger.info(f"All {verified} checksums verified successfully")
    else:
        logger.error(f"Verification failed: {len(errors)} errors, {verified} verified")
    
    return all_valid, errors


def verify_single_file(
    file_path: Path,
    expected_checksum: str,
) -> bool:
    """
    Verify a single file's checksum.
    
    Args:
        file_path: Path to the file
        expected_checksum: Expected checksum value
        
    Returns:
        True if checksum matches, False otherwise
    """
    try:
        actual = compute_file_checksum(file_path)
        return actual == expected_checksum
    except Exception as e:
        logger.error(f"Verification failed for {file_path}: {e}")
        return False


# ============================================
# Checksum File I/O
# ============================================


def load_checksums_file(
    checksums_path: Path,
) -> dict[str, str]:
    """
    Load checksums from a sha256sum-compatible file.
    
    File format (each line):
        <checksum>  <filepath>
    
    Args:
        checksums_path: Path to checksums file
        
    Returns:
        Dictionary mapping file paths to checksums
        
    Example:
        >>> checksums = load_checksums_file(Path("/output/checksums.sha256"))
    """
    checksums_path = Path(checksums_path)
    
    if not checksums_path.exists():
        raise FileNotFoundError(f"Checksums file not found: {checksums_path}")
    
    checksums = {}
    
    with open(checksums_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith("#"):
                continue
            
            # Parse line: checksum  filepath
            # Two spaces separate checksum from path
            parts = line.split("  ", 1)
            
            if len(parts) != 2:
                logger.warning(
                    f"Invalid checksum line {line_num}: {line[:50]}..."
                )
                continue
            
            checksum, filepath = parts
            checksums[filepath] = checksum
    
    logger.info(f"Loaded {len(checksums)} checksums from {checksums_path}")
    
    return checksums


def save_checksums_file(
    checksums_path: Path,
    checksums: dict[str, str],
    header: Optional[str] = None,
) -> None:
    """
    Save checksums to a sha256sum-compatible file.
    
    Args:
        checksums_path: Path to write checksums file
        checksums: Dictionary mapping file paths to checksums
        header: Optional header comment
        
    Example:
        >>> save_checksums_file(
        ...     Path("/output/checksums.sha256"),
        ...     checksums,
        ...     header="DatasetForge dataset checksums"
        ... )
    """
    checksums_path = Path(checksums_path)
    checksums_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(checksums_path, "w", encoding="utf-8") as f:
        # Write header
        if header:
            f.write(f"# {header}\n")
            f.write(f"# Generated by DatasetForge\n")
            f.write("#\n")
        
        # Write checksums (sorted for reproducibility)
        for filepath in sorted(checksums.keys()):
            checksum = checksums[filepath]
            f.write(f"{checksum}  {filepath}\n")
    
    logger.info(f"Saved {len(checksums)} checksums to {checksums_path}")


# ============================================
# Quick Hash Functions
# ============================================


def quick_hash(content: str, length: int = 16) -> str:
    """
    Compute a quick hash for deduplication purposes.
    
    Uses xxhash if available for speed, falls back to SHA256.
    
    Args:
        content: String to hash
        length: Length of hash to return
        
    Returns:
        Truncated hash string
    """
    try:
        import xxhash
        return xxhash.xxh64(content.encode('utf-8')).hexdigest()[:length]
    except ImportError:
        return hashlib.sha256(content.encode('utf-8')).hexdigest()[:length]


def content_hash(row: dict, text_column: str = "text") -> str:
    """
    Compute a content hash for a data row.
    
    Used for deduplication during sampling.
    
    Args:
        row: Data row dictionary
        text_column: Column containing text content
        
    Returns:
        Hash of the text content
    """
    text = row.get(text_column, "")
    if not isinstance(text, str):
        text = str(text)
    return quick_hash(text)


# ============================================
# Utility Functions
# ============================================


def get_file_info(file_path: Path) -> dict:
    """
    Get file information including checksum.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Dictionary with file metadata
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    stat = file_path.stat()
    
    return {
        "path": str(file_path),
        "name": file_path.name,
        "size_bytes": stat.st_size,
        "size_human": format_size(stat.st_size),
        "checksum": compute_file_checksum(file_path),
        "modified": stat.st_mtime,
    }


def compare_directories(
    dir1: Path,
    dir2: Path,
    extensions: Optional[set[str]] = None,
) -> dict:
    """
    Compare checksums of files in two directories.
    
    Args:
        dir1: First directory
        dir2: Second directory
        extensions: File extensions to compare
        
    Returns:
        Dictionary with comparison results
    """
    checksums1 = generate_checksums(dir1, extensions)
    checksums2 = generate_checksums(dir2, extensions)
    
    all_files = set(checksums1.keys()) | set(checksums2.keys())
    
    results = {
        "matching": [],
        "different": [],
        "only_in_first": [],
        "only_in_second": [],
    }
    
    for file_path in all_files:
        in_first = file_path in checksums1
        in_second = file_path in checksums2
        
        if in_first and in_second:
            if checksums1[file_path] == checksums2[file_path]:
                results["matching"].append(file_path)
            else:
                results["different"].append(file_path)
        elif in_first:
            results["only_in_first"].append(file_path)
        else:
            results["only_in_second"].append(file_path)
    
    return results
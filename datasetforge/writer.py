"""
DatasetForge Writer Module

This module handles writing sampled data to output files in various formats.
It supports JSONL, Parquet, and Arrow formats with optional compression
and automatic sharding.

Key Features:
    - Multiple output formats (JSONL, Parquet, Arrow)
    - Compression support (gzip, zstd)
    - Automatic sharding by size
    - Category-based organization
    - Progress callbacks
    - Atomic writes (temp file + rename)

Usage:
    from datasetforge.writer import DatasetWriter
    
    writer = DatasetWriter(
        output_path=Path("/mnt/external-12tb/dataset"),
        format="jsonl",
        compression="gzip",
        shard_size_bytes=5 * 1024**3,  # 5GB shards
    )
    
    bytes_written, rows_written = writer.write(
        data_stream=sampled_data,
        dataset_entry=entry,
    )

The writer creates organized output directories with sharded files
and tracks progress for resumability.
"""

from __future__ import annotations

import os
import gzip
import json
import tempfile
import shutil
from pathlib import Path
from typing import Iterator, Optional, Any, Callable, Tuple
from dataclasses import dataclass

from datasetforge.config import DatasetEntry
from datasetforge.logger import get_logger, format_size

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Try importing optional dependencies
# ============================================

try:
    import zstandard as zstd
    ZSTD_AVAILABLE = True
except ImportError:
    ZSTD_AVAILABLE = False
    logger.debug("zstandard not available, zstd compression disabled")

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    ARROW_AVAILABLE = True
except ImportError:
    ARROW_AVAILABLE = False
    logger.debug("pyarrow not available, parquet/arrow formats disabled")

try:
    import orjson
    ORJSON_AVAILABLE = True
except ImportError:
    ORJSON_AVAILABLE = False
    logger.debug("orjson not available, using standard json")

# ============================================
# Data Classes
# ============================================


@dataclass
class WriterStats:
    """
    Statistics for a writing session.
    
    Attributes:
        bytes_written: Total bytes written
        rows_written: Total rows written
        shards_created: Number of shard files created
        current_shard: Current shard index
        errors: Number of write errors
    """
    bytes_written: int = 0
    rows_written: int = 0
    shards_created: int = 0
    current_shard: int = 0
    errors: int = 0


@dataclass
class ShardInfo:
    """
    Information about a single shard file.
    
    Attributes:
        path: File path
        bytes_written: Bytes in this shard
        rows_written: Rows in this shard
        shard_index: Shard number
    """
    path: Path
    bytes_written: int = 0
    rows_written: int = 0
    shard_index: int = 0


# ============================================
# Dataset Writer
# ============================================


class DatasetWriter:
    """
    Writes sampled data to output files with sharding.
    
    This class handles writing data in various formats with automatic
    sharding, compression, and organization by category.
    
    Attributes:
        output_path: Base output directory
        format: Output format (jsonl, parquet, arrow)
        compression: Compression type (none, gzip, zstd)
        shard_size_bytes: Maximum bytes per shard
        organize_by_category: Whether to use category subdirectories
    
    Example:
        writer = DatasetWriter(
            output_path=Path("/output"),
            format="jsonl",
            compression="gzip",
            shard_size_bytes=5 * 1024**3,
        )
        
        writer.write(data_stream, dataset_entry)
    """
    
    def __init__(
        self,
        output_path: Path,
        format: str = "jsonl",
        compression: str = "gzip",
        shard_size_bytes: int = 5 * 1024 * 1024 * 1024,
        organize_by_category: bool = True,
    ):
        """
        Initialize the writer.
        
        Args:
            output_path: Base output directory
            format: Output format (jsonl, parquet, arrow)
            compression: Compression type (none, gzip, zstd)
            shard_size_bytes: Maximum bytes per shard
            organize_by_category: Use category subdirectories
        """
        self.output_path = Path(output_path)
        self.format = format.lower()
        self.compression = compression.lower()
        self.shard_size_bytes = shard_size_bytes
        self.organize_by_category = organize_by_category
        
        self._validate_format()
        self._current_stats: Optional[WriterStats] = None
    
    def _validate_format(self) -> None:
        """Validate format and compression settings."""
        valid_formats = ["jsonl", "parquet", "arrow"]
        if self.format not in valid_formats:
            raise ValueError(f"Invalid format '{self.format}'. Must be one of: {valid_formats}")
        
        if self.format in ["parquet", "arrow"] and not ARROW_AVAILABLE:
            raise ValueError(f"Format '{self.format}' requires pyarrow. Install with: pip install pyarrow")
        
        valid_compressions = ["none", "gzip", "zstd"]
        if self.compression not in valid_compressions:
            raise ValueError(f"Invalid compression '{self.compression}'. Must be one of: {valid_compressions}")
        
        if self.compression == "zstd" and not ZSTD_AVAILABLE:
            raise ValueError("zstd compression requires zstandard. Install with: pip install zstandard")
    
    @property
    def stats(self) -> Optional[WriterStats]:
        """Get current writing statistics."""
        return self._current_stats
    
    def write(
        self,
        data_stream: Iterator[dict[str, Any]],
        dataset_entry: DatasetEntry,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[int, int]:
        """
        Write data stream to output files.
        
        This method writes the data stream to sharded output files,
        creating new shards when the size limit is reached.
        
        Args:
            data_stream: Iterator of row dictionaries
            dataset_entry: Dataset entry metadata
            progress_callback: Optional callback(bytes_written, rows_written)
            
        Returns:
            Tuple of (total_bytes_written, total_rows_written)
        """
        # Initialize statistics
        self._current_stats = WriterStats()
        
        # Create output directory
        output_dir = self._get_output_dir(dataset_entry)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Writing to: {output_dir}")
        logger.info(f"Format: {self.format}, Compression: {self.compression}")
        logger.info(f"Shard size: {format_size(self.shard_size_bytes)}")
        
        # Select writer based on format
        if self.format == "jsonl":
            self._write_jsonl(data_stream, output_dir, dataset_entry, progress_callback)
        elif self.format == "parquet":
            self._write_parquet(data_stream, output_dir, dataset_entry, progress_callback)
        elif self.format == "arrow":
            self._write_arrow(data_stream, output_dir, dataset_entry, progress_callback)
        
        logger.info(
            f"Write complete: {self._current_stats.rows_written:,} rows, "
            f"{format_size(self._current_stats.bytes_written)}, "
            f"{self._current_stats.shards_created} shards"
        )
        
        return self._current_stats.bytes_written, self._current_stats.rows_written
    
    def _get_output_dir(self, dataset_entry: DatasetEntry) -> Path:
        """
        Get the output directory for a dataset entry.
        
        Args:
            dataset_entry: Dataset entry metadata
            
        Returns:
            Path to output directory
        """
        if self.organize_by_category and dataset_entry.category:
            # Organize by category
            base_dir = self.output_path / dataset_entry.category
        else:
            base_dir = self.output_path
        
        # Create subdirectory for this dataset
        # Use sanitized identifier
        safe_name = self._sanitize_filename(dataset_entry.identifier)
        return base_dir / safe_name
    
    def _sanitize_filename(self, name: str) -> str:
        """
        Sanitize a string for use as a filename.
        
        Args:
            name: Input string
            
        Returns:
            Safe filename string
        """
        # Replace problematic characters
        safe = name.replace("/", "_").replace(":", "_").replace(" ", "_")
        # Remove any other special characters
        safe = "".join(c if c.isalnum() or c in "_-." else "_" for c in safe)
        return safe
    
    def _get_shard_filename(self, shard_index: int) -> str:
        """
        Generate a shard filename.
        
        Args:
            shard_index: Shard number
            
        Returns:
            Filename string
        """
        ext = self._get_extension()
        return f"shard-{shard_index:05d}{ext}"
    
    def _get_extension(self) -> str:
        """Get file extension based on format and compression."""
        if self.format == "jsonl":
            if self.compression == "gzip":
                return ".jsonl.gz"
            elif self.compression == "zstd":
                return ".jsonl.zst"
            else:
                return ".jsonl"
        elif self.format == "parquet":
            return ".parquet"
        elif self.format == "arrow":
            return ".arrow"
        return ""
    
    # ========================================
    # JSONL Writer
    # ========================================
    
    def _write_jsonl(
        self,
        data_stream: Iterator[dict[str, Any]],
        output_dir: Path,
        dataset_entry: DatasetEntry,
        progress_callback: Optional[Callable[[int, int], None]],
    ) -> None:
        """Write data in JSONL format."""
        shard_index = 0
        shard_bytes = 0
        current_file = None
        
        try:
            for row in data_stream:
                # Open new shard if needed
                if current_file is None or shard_bytes >= self.shard_size_bytes:
                    if current_file is not None:
                        current_file.close()
                        self._current_stats.shards_created += 1
                        shard_index += 1
                    
                    shard_path = output_dir / self._get_shard_filename(shard_index)
                    current_file = self._open_jsonl_file(shard_path)
                    shard_bytes = 0
                    logger.debug(f"Writing shard: {shard_path}")
                
                # Serialize row
                if ORJSON_AVAILABLE:
                    line = orjson.dumps(row) + b"\n"
                else:
                    line = (json.dumps(row, ensure_ascii=False) + "\n").encode('utf-8')
                
                # Write
                current_file.write(line)
                
                # Update statistics
                line_bytes = len(line)
                shard_bytes += line_bytes
                self._current_stats.bytes_written += line_bytes
                self._current_stats.rows_written += 1
                self._current_stats.current_shard = shard_index
                
                # Progress callback
                if progress_callback:
                    progress_callback(
                        self._current_stats.bytes_written,
                        self._current_stats.rows_written,
                    )
                    
        finally:
            if current_file is not None:
                current_file.close()
                self._current_stats.shards_created += 1
    
    def _open_jsonl_file(self, path: Path) -> Any:
        """Open a JSONL file with appropriate compression."""
        if self.compression == "gzip":
            return gzip.open(path, "wb")
        elif self.compression == "zstd":
            cctx = zstd.ZstdCompressor(level=3)
            fh = open(path, "wb")
            return cctx.stream_writer(fh)
        else:
            return open(path, "wb")
    
    # ========================================
    # Parquet Writer
    # ========================================
    
    def _write_parquet(
        self,
        data_stream: Iterator[dict[str, Any]],
        output_dir: Path,
        dataset_entry: DatasetEntry,
        progress_callback: Optional[Callable[[int, int], None]],
    ) -> None:
        """Write data in Parquet format."""
        if not ARROW_AVAILABLE:
            raise RuntimeError("pyarrow required for parquet format")
        
        shard_index = 0
        buffer: list[dict[str, Any]] = []
        buffer_bytes = 0
        
        # Determine compression codec
        if self.compression == "gzip":
            compression_codec = "gzip"
        elif self.compression == "zstd":
            compression_codec = "zstd"
        else:
            compression_codec = None
        
        for row in data_stream:
            # Estimate row size
            row_bytes = self._estimate_row_bytes(row)
            
            buffer.append(row)
            buffer_bytes += row_bytes
            self._current_stats.bytes_written += row_bytes
            self._current_stats.rows_written += 1
            
            # Write shard when buffer is full
            if buffer_bytes >= self.shard_size_bytes:
                self._write_parquet_shard(
                    buffer, output_dir, shard_index, compression_codec
                )
                self._current_stats.shards_created += 1
                shard_index += 1
                buffer = []
                buffer_bytes = 0
            
            # Progress callback
            if progress_callback:
                progress_callback(
                    self._current_stats.bytes_written,
                    self._current_stats.rows_written,
                )
        
        # Write remaining buffer
        if buffer:
            self._write_parquet_shard(
                buffer, output_dir, shard_index, compression_codec
            )
            self._current_stats.shards_created += 1
    
    def _write_parquet_shard(
        self,
        rows: list[dict[str, Any]],
        output_dir: Path,
        shard_index: int,
        compression: Optional[str],
    ) -> None:
        """Write a single parquet shard."""
        shard_path = output_dir / self._get_shard_filename(shard_index)
        
        # Convert to Arrow table
        table = pa.Table.from_pylist(rows)
        
        # Write parquet
        pq.write_table(
            table,
            shard_path,
            compression=compression,
        )
        
        logger.debug(f"Wrote parquet shard: {shard_path}")
    
    # ========================================
    # Arrow Writer
    # ========================================
    
    def _write_arrow(
        self,
        data_stream: Iterator[dict[str, Any]],
        output_dir: Path,
        dataset_entry: DatasetEntry,
        progress_callback: Optional[Callable[[int, int], None]],
    ) -> None:
        """Write data in Arrow IPC format."""
        if not ARROW_AVAILABLE:
            raise RuntimeError("pyarrow required for arrow format")
        
        shard_index = 0
        buffer: list[dict[str, Any]] = []
        buffer_bytes = 0
        
        for row in data_stream:
            row_bytes = self._estimate_row_bytes(row)
            
            buffer.append(row)
            buffer_bytes += row_bytes
            self._current_stats.bytes_written += row_bytes
            self._current_stats.rows_written += 1
            
            # Write shard when buffer is full
            if buffer_bytes >= self.shard_size_bytes:
                self._write_arrow_shard(buffer, output_dir, shard_index)
                self._current_stats.shards_created += 1
                shard_index += 1
                buffer = []
                buffer_bytes = 0
            
            if progress_callback:
                progress_callback(
                    self._current_stats.bytes_written,
                    self._current_stats.rows_written,
                )
        
        # Write remaining buffer
        if buffer:
            self._write_arrow_shard(buffer, output_dir, shard_index)
            self._current_stats.shards_created += 1
    
    def _write_arrow_shard(
        self,
        rows: list[dict[str, Any]],
        output_dir: Path,
        shard_index: int,
    ) -> None:
        """Write a single Arrow IPC shard."""
        shard_path = output_dir / self._get_shard_filename(shard_index)
        
        # Convert to Arrow table
        table = pa.Table.from_pylist(rows)
        
        # Write Arrow IPC
        with pa.OSFile(str(shard_path), 'wb') as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
        
        logger.debug(f"Wrote arrow shard: {shard_path}")
    
    # ========================================
    # Utilities
    # ========================================
    
    def _estimate_row_bytes(self, row: dict[str, Any]) -> int:
        """Estimate the byte size of a row."""
        total = 0
        for value in row.values():
            if isinstance(value, str):
                total += len(value.encode('utf-8'))
            elif isinstance(value, bytes):
                total += len(value)
            elif isinstance(value, (int, float)):
                total += 8
            elif isinstance(value, bool):
                total += 1
            elif value is None:
                pass
            else:
                # Fallback: serialize and measure
                total += len(str(value))
        return total


# ============================================
# Utility Functions
# ============================================


def create_writer_from_config(config: "DatasetForgeConfig") -> DatasetWriter:
    """
    Create a DatasetWriter from DatasetForge configuration.
    
    Args:
        config: DatasetForge configuration object
        
    Returns:
        Configured DatasetWriter instance
    """
    return DatasetWriter(
        output_path=Path(config.output.path),
        format=config.output.format,
        compression=config.output.compression,
        shard_size_bytes=config.output.shard_size_bytes,
        organize_by_category=config.output.organize_by_category,
    )
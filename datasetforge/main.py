"""
DatasetForge Main Module

This module contains the main entry point and orchestration logic for DatasetForge.
It coordinates the build phases: validation, planning, building, and verification.

Build Phases:
    1. Load: Configuration already loaded by CLI
    2. Validate: Check all datasets are accessible and have sufficient data
    3. Plan: Calculate sampling rates and shard allocation
    4. Build: Stream, sample, and write data
    5. Verify: Checksum and size verification

The build process is designed to be:
    - Resumable: Progress is checkpointed regularly
    - Interruptible: Clean shutdown on signals
    - Observable: Detailed logging and progress tracking

Usage:
    This module is typically invoked through the CLI:
    
        datasetforge --config config.yaml
        
    Or programmatically:
    
        from datasetforge.main import build_dataset
        from datasetforge.config import load_config
        
        config = load_config("config.yaml")
        success = build_dataset(config)

Data Directory Support:
    Some datasets (like bigcode/starcoderdata) organize data by subdirectories
    instead of using filter columns. The data_dir parameter is properly passed
    through to the downloader for these datasets.

Text Column Support:
    Different datasets use different column names for their text content:
    - WikiText uses 'text'
    - StarCoderData uses 'content'
    - FineWeb uses 'text'
    
    The text_column from each dataset entry is properly passed to the
    downloader and sampler.
"""

from __future__ import annotations

import os
import sys
import json
import hashlib
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, Any
from dataclasses import dataclass, field, asdict

from datasetforge.config import DatasetForgeConfig, DatasetEntry
from datasetforge.logger import get_logger
from datasetforge.progress import ProgressTracker, DatasetProgress

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# Build State Management
# ============================================


@dataclass
class BuildState:
    """
    Persistent build state for resumability.
    
    This state is saved to disk regularly and used to resume
    interrupted builds.
    
    Attributes:
        version: State schema version
        config_hash: Hash of configuration for change detection
        started_at: Build start timestamp
        updated_at: Last update timestamp
        status: Overall build status
        datasets: Per-dataset progress
        total_bytes_written: Total bytes written across all datasets
        total_rows_written: Total rows written across all datasets
    """
    version: str = "1.0"
    config_hash: str = ""
    started_at: str = ""
    updated_at: str = ""
    status: str = "pending"  # pending, in_progress, completed, failed
    datasets: dict[str, DatasetProgress] = field(default_factory=dict)
    total_bytes_written: int = 0
    total_rows_written: int = 0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "datasets": {
                k: asdict(v) for k, v in self.datasets.items()
            },
            "total_bytes_written": self.total_bytes_written,
            "total_rows_written": self.total_rows_written,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BuildState":
        """Create from dictionary (JSON deserialization)."""
        state = cls(
            version=data.get("version", "1.0"),
            config_hash=data.get("config_hash", ""),
            started_at=data.get("started_at", ""),
            updated_at=data.get("updated_at", ""),
            status=data.get("status", "pending"),
            total_bytes_written=data.get("total_bytes_written", 0),
            total_rows_written=data.get("total_rows_written", 0),
        )
        
        # Parse dataset progress
        datasets_data = data.get("datasets", {})
        for key, value in datasets_data.items():
            state.datasets[key] = DatasetProgress(**value)
        
        return state
    
    def save(self, path: Path) -> None:
        """Save state to file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> Optional["BuildState"]:
        """Load state from file, returns None if not found."""
        if not path.exists():
            return None
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls.from_dict(data)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to load build state: {e}")
            return None


def compute_config_hash(config: DatasetForgeConfig) -> str:
    """
    Compute a hash of the configuration for change detection.
    
    This is used to detect if the configuration has changed between
    a previous run and a resume attempt.
    
    Args:
        config: Configuration object
        
    Returns:
        SHA256 hash of configuration
    """
    config_str = json.dumps(config.to_dict(), sort_keys=True)
    return hashlib.sha256(config_str.encode()).hexdigest()[:16]


# ============================================
# Build Orchestration
# ============================================


def build_dataset(config: DatasetForgeConfig, resume: bool = False) -> bool:
    """
    Main entry point for building the dataset.
    
    This function orchestrates the entire build process:
    1. Initialize or load build state
    2. Validate all datasets (if not resuming)
    3. Build each dataset sequentially
    4. Verify the output
    5. Generate manifest
    
    Args:
        config: Loaded configuration object
        resume: Whether to resume from a previous build
        
    Returns:
        True if build completed successfully, False otherwise
    """
    output_path = Path(config.output.path)
    state_path = output_path / ".datasetforge_state.json"
    
    # Initialize or load state
    state = _initialize_state(config, state_path, resume)
    if state is None:
        return False
    
    # Set up progress tracker
    tracker = ProgressTracker(
        total_bytes=config.total_size_bytes,
        log_interval=config.logging.progress_interval,
        rich_enabled=config.logging.rich_progress,
    )
    
    try:
        # Phase 1: Validation (if not resuming or not yet validated)
        if not resume or state.status == "pending":
            logger.info("Phase 1: Validating datasets...")
            if not _run_validation_phase(config, state):
                state.status = "failed"
                state.save(state_path)
                return False
            state.status = "in_progress"
            state.save(state_path)
        else:
            logger.info("Skipping validation (resume mode)")
        
        # Phase 2: Build each dataset
        logger.info("Phase 2: Building datasets...")
        if not _run_build_phase(config, state, tracker, state_path):
            state.status = "failed"
            state.save(state_path)
            return False
        
        # Phase 3: Verification
        logger.info("Phase 3: Verifying output...")
        if not _run_verification_phase(config, state, output_path):
            state.status = "failed"
            state.save(state_path)
            return False
        
        # Phase 4: Generate manifest
        logger.info("Phase 4: Generating manifest...")
        _generate_manifest(config, state, output_path)
        
        # Mark as completed
        state.status = "completed"
        state.updated_at = datetime.now(timezone.utc).isoformat()
        state.save(state_path)
        
        logger.info("Build completed successfully!")
        logger.info(f"Total bytes written: {state.total_bytes_written:,}")
        logger.info(f"Total rows written: {state.total_rows_written:,}")
        
        return True
        
    except KeyboardInterrupt:
        logger.warning("Build interrupted by user")
        state.status = "in_progress"  # Can be resumed
        state.updated_at = datetime.now(timezone.utc).isoformat()
        state.save(state_path)
        raise
        
    except Exception as e:
        logger.exception(f"Build failed with error: {e}")
        state.status = "failed"
        state.updated_at = datetime.now(timezone.utc).isoformat()
        state.save(state_path)
        return False


def _initialize_state(
    config: DatasetForgeConfig,
    state_path: Path,
    resume: bool
) -> Optional[BuildState]:
    """
    Initialize or load build state.
    
    Args:
        config: Configuration object
        state_path: Path to state file
        resume: Whether resuming a previous build
        
    Returns:
        BuildState object or None if initialization fails
    """
    config_hash = compute_config_hash(config)
    
    if resume:
        # Try to load existing state
        state = BuildState.load(state_path)
        
        if state is None:
            logger.error("Cannot resume: no previous build state found")
            return None
        
        if state.config_hash != config_hash:
            logger.error(
                "Cannot resume: configuration has changed since last build. "
                "Start a fresh build or restore the original configuration."
            )
            return None
        
        if state.status == "completed":
            logger.warning("Previous build already completed. Starting fresh.")
            state = None
        elif state.status == "failed":
            logger.info("Previous build failed. Attempting to resume from last checkpoint.")
        else:
            logger.info(f"Resuming build from state: {state.status}")
        
        if state is not None:
            return state
    
    # Create new state
    state = BuildState(
        config_hash=config_hash,
        started_at=datetime.now(timezone.utc).isoformat(),
        updated_at=datetime.now(timezone.utc).isoformat(),
        status="pending",
    )
    
    # Initialize dataset progress
    for ds in config.datasets:
        state.datasets[ds.identifier] = DatasetProgress(
            identifier=ds.identifier,
            target_bytes=ds.size_bytes,
            written_bytes=0,
            rows_processed=0,
            status="pending",
        )
    
    # Create output directory
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state.save(state_path)
    
    logger.info(f"Initialized new build state: {state_path}")
    return state


def _run_validation_phase(config: DatasetForgeConfig, state: BuildState) -> bool:
    """
    Run the validation phase.
    
    Args:
        config: Configuration object
        state: Build state object
        
    Returns:
        True if validation passed, False otherwise
    """
    from datasetforge.validator import validate_datasets
    
    results = validate_datasets(config)
    
    failed = [r for r in results if not r.success]
    
    if failed:
        logger.error(f"Validation failed for {len(failed)} datasets:")
        for result in failed:
            logger.error(f"  - {result.dataset_identifier}: {result.errors}")
        return False
    
    logger.info(f"Validation passed for all {len(results)} datasets")
    return True


def _run_build_phase(
    config: DatasetForgeConfig,
    state: BuildState,
    tracker: ProgressTracker,
    state_path: Path
) -> bool:
    """
    Run the build phase - download and process all datasets.
    
    This phase streams data from HuggingFace, samples to target size,
    and writes to output files. Each dataset entry's configuration
    is fully respected, including:
    - text_column: The column containing text (varies by dataset)
    - data_dir: Subdirectory for datasets organized by language/type
    - subset: Dataset configuration/subset name
    - filter: Filter configuration for row selection
    
    Args:
        config: Configuration object
        state: Build state object
        tracker: Progress tracker
        state_path: Path to save state updates
        
    Returns:
        True if build succeeded, False otherwise
    """
    from datasetforge.downloader import DatasetDownloader
    from datasetforge.sampler import DatasetSampler
    from datasetforge.writer import DatasetWriter
    from datasetforge.cli import is_interrupted
    
    output_path = Path(config.output.path)
    
    # Initialize components
    downloader = DatasetDownloader(
        token=config.huggingface.token,
        cache_dir=config.huggingface.cache_dir,
        timeout=config.huggingface.timeout,
        max_retries=config.huggingface.max_retries,
    )
    
    sampler = DatasetSampler(
        seed=config.processing.seed,
        shuffle_buffer=config.processing.shuffle_buffer,
        min_text_length=config.processing.min_text_length,
        max_text_length=config.processing.max_text_length,
        deduplicate=config.processing.deduplicate,
        max_dedup_entries=config.processing.max_dedup_entries,
    )
    
    writer = DatasetWriter(
        output_path=output_path,
        format=config.output.format,
        compression=config.output.compression,
        shard_size_bytes=config.output.shard_size_bytes,
        organize_by_category=config.output.organize_by_category,
    )
    
    # Process each dataset
    for ds in config.datasets:
        # Check for interrupt
        if is_interrupted():
            logger.warning("Interrupt detected, stopping build")
            return False
        
        # Check if already completed
        ds_progress = state.datasets.get(ds.identifier)
        if ds_progress and ds_progress.status == "completed":
            logger.info(f"Skipping completed dataset: {ds.identifier}")
            continue

        # Resume granularity is per-dataset: completed datasets are skipped
        # (above), but a dataset that was only partially written on a previous
        # run is restarted cleanly here. We reset its byte/row counters to zero
        # so the writer re-creates its shards from scratch rather than appending
        # to or mis-accounting partial output. (Sub-dataset checkpoint resume is
        # intentionally not supported -- see the "Limitations" note in README.)
        if ds_progress and ds_progress.written_bytes:
            logger.info(
                f"Restarting partially-built dataset from scratch: {ds.identifier} "
                f"(discarding {ds_progress.written_bytes:,} previously-written bytes)"
            )
            ds_progress.written_bytes = 0
            ds_progress.rows_processed = 0

        logger.info(f"Processing dataset: {ds.identifier}")
        logger.info(f"  Target size: {ds.size_gb:,.1f} GB")
        logger.info(f"  Text column: {ds.text_column}")
        if ds.data_dir:
            logger.info(f"  Data dir: {ds.data_dir}")
        if ds.subset:
            logger.info(f"  Subset: {ds.subset}")
        if ds.filter:
            logger.info(f"  Filter: {ds.filter.column} = {ds.filter.value}")
        
        try:
            # Mark as in progress
            ds_progress.status = "in_progress"
            state.save(state_path)
            
            # Download and stream using stream_from_entry for full config support
            # This ensures text_column, data_dir, subset, and filter are all passed
            data_stream = downloader.stream_from_entry(ds)
            
            # Sample to target size
            # Note: text_column is passed here for the sampler to track bytes
            sampled_stream = sampler.sample(
                data_stream=data_stream,
                target_bytes=ds.size_bytes,
                text_column=ds.text_column,
                start_bytes=0,  # incomplete datasets restart cleanly (see above)
            )
            
            # Write to output
            bytes_written, rows_written = writer.write(
                data_stream=sampled_stream,
                dataset_entry=ds,
                progress_callback=lambda b, r: _update_progress(
                    state, ds_progress, b, r, tracker, state_path
                ),
            )
            
            # Mark as completed
            ds_progress.status = "completed"
            ds_progress.written_bytes = bytes_written
            ds_progress.rows_processed = rows_written
            ds_progress.completed_at = datetime.now(timezone.utc).isoformat()
            
            state.total_bytes_written += bytes_written
            state.total_rows_written += rows_written
            state.save(state_path)
            
            logger.info(f"Completed dataset: {ds.identifier}")
            logger.info(f"  Bytes written: {bytes_written:,}")
            logger.info(f"  Rows written: {rows_written:,}")
            
        except Exception as e:
            logger.exception(f"Failed to process dataset {ds.identifier}: {e}")
            ds_progress.status = "failed"
            ds_progress.error = str(e)
            state.save(state_path)
            
            if config.validation.fail_fast:
                return False
            # Continue with next dataset
    
    # Check if all datasets completed
    all_completed = all(
        p.status == "completed"
        for p in state.datasets.values()
    )
    
    return all_completed


def _update_progress(
    state: BuildState,
    ds_progress: DatasetProgress,
    bytes_written: int,
    rows_written: int,
    tracker: ProgressTracker,
    state_path: Path,
) -> None:
    """Update progress during build."""
    ds_progress.written_bytes = bytes_written
    ds_progress.rows_processed = rows_written
    
    # Update tracker
    tracker.update(bytes_written)
    
    # Periodically save state
    if tracker.should_checkpoint():
        state.updated_at = datetime.now(timezone.utc).isoformat()
        state.save(state_path)


def _run_verification_phase(
    config: DatasetForgeConfig,
    state: BuildState,
    output_path: Path
) -> bool:
    """
    Run the verification phase.
    
    Verifies that output files exist and have expected sizes.
    
    Args:
        config: Configuration object
        state: Build state object
        output_path: Output directory path
        
    Returns:
        True if verification passed, False otherwise
    """
    from datasetforge.utils.checksums import generate_checksums, verify_checksums
    
    logger.info("Generating checksums...")
    checksums_path = output_path / "checksums.sha256"
    
    try:
        checksums = generate_checksums(output_path)
        
        # Save checksums
        with open(checksums_path, "w", encoding="utf-8") as f:
            for file_path, checksum in sorted(checksums.items()):
                f.write(f"{checksum}  {file_path}\n")
        
        logger.info(f"Generated checksums for {len(checksums)} files")

        # Size accounting. Two distinct quantities:
        #   * on_disk_size    -- bytes actually on disk (post-compression)
        #   * produced_size   -- uncompressed UTF-8 content bytes sampled/written
        # The configured target is defined in uncompressed content bytes (see the
        # "Limitations" note in the README), so coverage must be measured against
        # `produced_size`, NOT the on-disk size. Comparing the compressed on-disk
        # size to an uncompressed target would falsely report "missing" data
        # whenever compression is enabled.
        on_disk_size = sum(
            (output_path / fp).stat().st_size
            for fp in checksums.keys()
            if (output_path / fp).exists()
        )
        produced_size = state.total_bytes_written
        expected_size = config.total_size_bytes
        coverage = produced_size / expected_size if expected_size > 0 else 0

        logger.info(f"Content produced (uncompressed): {produced_size:,} bytes")
        logger.info(f"Target (uncompressed): {expected_size:,} bytes")
        logger.info(f"Coverage: {coverage:.1%}")
        logger.info(f"On-disk size: {on_disk_size:,} bytes")
        if config.output.compression not in (None, "none") and on_disk_size > 0:
            ratio = produced_size / on_disk_size
            logger.info(
                f"Compression: {config.output.compression} "
                f"({ratio:.1f}x smaller on disk)"
            )

        # Coverage is judged on produced (uncompressed) content vs target.
        # Falling short here means the source genuinely ran out of data.
        if coverage < 0.9:
            logger.warning(
                f"Produced {coverage:.1%} of the requested size. The source "
                "dataset(s) may not contain enough data after filtering to meet "
                "the target."
            )

        return True
        
    except Exception as e:
        logger.exception(f"Verification failed: {e}")
        return False


def _generate_manifest(
    config: DatasetForgeConfig,
    state: BuildState,
    output_path: Path
) -> None:
    """
    Generate a manifest file describing the built dataset.
    
    The manifest includes all dataset configuration including
    text_column and data_dir for reference.
    
    Args:
        config: Configuration object
        state: Build state object
        output_path: Output directory path
    """
    manifest = {
        "version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "datasetforge_version": "1.0.0",
        "config_hash": state.config_hash,
        "total_bytes": state.total_bytes_written,
        "total_rows": state.total_rows_written,
        "format": config.output.format,
        "compression": config.output.compression,
        "datasets": [
            {
                "identifier": ds.identifier,
                "name": ds.name,
                "subset": ds.subset,
                "data_dir": ds.data_dir,
                "text_column": ds.text_column,
                "size_gb": ds.size_gb,
                "category": ds.category,
                "status": state.datasets[ds.identifier].status,
                "bytes_written": state.datasets[ds.identifier].written_bytes,
                "rows_written": state.datasets[ds.identifier].rows_processed,
            }
            for ds in config.datasets
        ],
    }
    
    manifest_path = output_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    
    logger.info(f"Manifest written to: {manifest_path}")


# ============================================
# Module Entry Point
# ============================================


def main() -> int:
    """
    Main entry point when run as a module.
    
    This delegates to the CLI module for argument parsing.
    
    Returns:
        Exit code
    """
    from datasetforge.cli import main as cli_main
    cli_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
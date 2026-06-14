"""
DatasetForge Command Line Interface

This module provides the command-line interface for DatasetForge. It handles
argument parsing and dispatches to the appropriate modes of operation.

Supported CLI Modes:
    - Default: Build the dataset according to configuration
    - --validate-only: Validate configuration and datasets without downloading
    - --dry-run: Show the build plan without downloading any data
    - --resume: Resume an interrupted build from the last checkpoint

Usage:
    # Build dataset (default)
    datasetforge --config config.yaml
    
    # Validate only
    datasetforge --config config.yaml --validate-only
    
    # Dry run
    datasetforge --config config.yaml --dry-run
    
    # Resume interrupted build
    datasetforge --config config.yaml --resume

Environment Variables:
    HF_TOKEN: HuggingFace API token for gated datasets
    DATASETFORGE_CONFIG: Default configuration file path
    DATASETFORGE_OUTPUT: Default output directory
    DATASETFORGE_LOG_LEVEL: Default log level (DEBUG, INFO, WARNING, ERROR)

Environment File (.env):
    DatasetForge automatically loads environment variables from .env file
    if python-dotenv is installed. Create a .env file in your project
    directory with:
    
        HF_TOKEN=hf_your_token_here
        DATASETFORGE_LOG_LEVEL=INFO
    
    The .env file is automatically loaded on startup, making it easy to:
    - Store HuggingFace tokens securely (add .env to .gitignore)
    - Share configuration between local and Docker environments
    - Manage multiple environments with different .env files
    
    Install python-dotenv: pip install python-dotenv

Exit Codes:
    0: Success
    1: Configuration error
    2: Validation error
    3: Build error
    4: Interrupted

Cleanup:
    DatasetForge properly cleans up HuggingFace HTTP sessions on exit to
    prevent socket errors on Windows and other platforms. This cleanup
    is automatic and happens regardless of how the program exits.
"""

from __future__ import annotations

import os
import sys
import signal
import logging
import gc
import atexit
from pathlib import Path
from typing import Optional

# ============================================
# Load Environment Variables from .env File
# ============================================
# This must happen before any other imports that might
# read environment variables (like HF_TOKEN).
#
# The .env file is loaded from:
#   1. Current working directory
#   2. Parent directories (searched upward)
#
# This enables seamless transition between:
#   - Local development (reads .env from project root)
#   - Docker deployment (docker-compose reads .env automatically)
# ============================================

try:
    from dotenv import load_dotenv
    
    # Load .env from current directory and parent directories
    # override=False means existing env vars take precedence
    load_dotenv(override=False)
    
    # Log that .env was loaded (will show if DEBUG level is set)
    _dotenv_loaded = True
except ImportError:
    # python-dotenv not installed, skip .env loading
    # Users can still set environment variables manually
    _dotenv_loaded = False

import click

from datasetforge import __version__, __title__, __description__
from datasetforge.config import load_config, validate_config, DatasetForgeConfig
from datasetforge.logger import setup_logging, get_logger

# ============================================
# Exit Codes
# ============================================

EXIT_SUCCESS = 0
EXIT_CONFIG_ERROR = 1
EXIT_VALIDATION_ERROR = 2
EXIT_BUILD_ERROR = 3
EXIT_INTERRUPTED = 4

# ============================================
# Module Logger
# ============================================

logger = get_logger(__name__)

# ============================================
# HuggingFace Cleanup Functions
# ============================================


def cleanup_huggingface_sessions() -> None:
    """
    Clean up HuggingFace HTTP sessions to prevent socket errors on exit.
    
    This function is registered with atexit to ensure cleanup happens
    regardless of how the program exits. It handles:
    
    1. huggingface_hub's internal HTTP session pool
    2. requests library session cleanup
    3. Any cached connections in the datasets library
    
    The [WinError 10038] socket error on Windows is caused by the
    HuggingFace libraries keeping HTTP connections open in a connection
    pool. When Python's garbage collector runs at exit, it tries to
    clean up these connections but the event loop or socket is already
    partially destroyed, causing the error.
    
    By explicitly closing these sessions before exit, we prevent the
    error from occurring.
    """
    try:
        # 1. Clean up huggingface_hub's HTTP session
        try:
            from huggingface_hub import constants
            from huggingface_hub.utils._http import _get_session_from_cache
            
            # Try to get and close the cached session
            # This is an internal function but it's the cleanest way
            # to access the session pool
            try:
                session = _get_session_from_cache()
                if session is not None:
                    session.close()
                    logger.debug("Closed huggingface_hub HTTP session")
            except Exception:
                pass
                
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"huggingface_hub session cleanup: {e}")
        
        # 2. Clean up the HfApi session if it exists
        try:
            from huggingface_hub import HfApi
            
            # HfApi may have a cached session
            # Try to close it if accessible
            if hasattr(HfApi, '_session') and HfApi._session is not None:
                HfApi._session.close()
                logger.debug("Closed HfApi._session")
        except Exception:
            pass
        
        # 3. Clean up huggingface_hub's file download sessions
        try:
            from huggingface_hub import file_download
            
            if hasattr(file_download, '_SESSION'):
                if file_download._SESSION is not None:
                    file_download._SESSION.close()
                    file_download._SESSION = None
                    logger.debug("Closed file_download._SESSION")
        except Exception:
            pass
        
        # 4. Try to clean up requests library sessions
        try:
            import requests
            
            # Close the default session if it exists
            if hasattr(requests, 'Session'):
                # Force cleanup of any pooled connections
                pass  # requests doesn't have a global session to close
        except Exception:
            pass
        
        # 5. Clean up urllib3 connection pools
        try:
            import urllib3
            
            # Clear the default pool manager
            if hasattr(urllib3, 'poolmanager'):
                pm = getattr(urllib3.poolmanager, '_default_pool', None)
                if pm is not None and hasattr(pm, 'clear'):
                    pm.clear()
                    logger.debug("Cleared urllib3 pool manager")
        except Exception:
            pass
        
        # 6. Clean up fsspec cached filesystems (used by datasets library)
        try:
            import fsspec
            
            # Clear all cached filesystems
            fsspec.filesystem.cache.clear()
            logger.debug("Cleared fsspec filesystem cache")
        except Exception:
            pass
        
        # 7. Clean up datasets library caches
        try:
            from datasets import config as datasets_config
            
            # The datasets library may have cached HTTP clients
            if hasattr(datasets_config, 'HF_DATASETS_OFFLINE'):
                pass  # No direct session to close
        except Exception:
            pass
        
        # 8. Force garbage collection to clean up any remaining references
        gc.collect()
        
        logger.debug("HuggingFace session cleanup completed")
        
    except Exception as e:
        # Silently ignore any cleanup errors - we're exiting anyway
        logger.debug(f"HuggingFace session cleanup error (non-fatal): {e}")


def register_cleanup_handlers() -> None:
    """
    Register cleanup handlers to run at program exit.
    
    This ensures that HuggingFace HTTP sessions are properly closed
    regardless of how the program exits (normal exit, exception, or signal).
    """
    # Register atexit handler for normal exits
    atexit.register(cleanup_huggingface_sessions)
    
    logger.debug("Registered HuggingFace cleanup handlers")


# ============================================
# Signal Handlers
# ============================================

_interrupted = False


def _signal_handler(signum: int, frame) -> None:
    """
    Handle interrupt signals gracefully.
    
    Sets a flag that the main loop checks to perform clean shutdown.
    This allows in-progress operations to complete and state to be saved.
    
    Args:
        signum: Signal number received
        frame: Current stack frame (unused)
    """
    global _interrupted
    _interrupted = True
    logger.warning(f"Received signal {signum}, initiating graceful shutdown...")
    logger.warning("Press Ctrl+C again to force exit")


def setup_signal_handlers() -> None:
    """
    Set up signal handlers for graceful shutdown.
    
    Registers handlers for:
        - SIGINT (Ctrl+C)
        - SIGTERM (docker stop, kill)
    """
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)


def is_interrupted() -> bool:
    """
    Check if an interrupt signal has been received.
    
    Returns:
        True if shutdown was requested, False otherwise
    """
    return _interrupted


# ============================================
# CLI Banner
# ============================================

BANNER = f"""
╔══════════════════════════════════════════════════════════════╗
║{__title__:^62}║
║{__description__:^62}║
║{('Version ' + __version__):^62}║
╚══════════════════════════════════════════════════════════════╝
"""

SIMPLE_BANNER = f"""
{'=' * 60}
  {__title__} v{__version__}
  {__description__}
{'=' * 60}
"""


def _ensure_utf8_output() -> None:
    """
    Force UTF-8 on stdout/stderr so the CLI's Unicode glyphs (✓, ✗, ⚠, box
    drawing) don't crash on consoles with a legacy code page (notably Windows
    cp1252, which raises UnicodeEncodeError on these characters). Safe no-op on
    platforms/streams that already use UTF-8 or don't support reconfigure().
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def print_banner(simple: bool = False) -> None:
    """
    Print the DatasetForge banner.

    Args:
        simple: If True, print a minimal banner. If False, print ASCII art.
    """
    if simple:
        click.echo(SIMPLE_BANNER)
    else:
        click.echo(BANNER)


# ============================================
# CLI Commands
# ============================================


@click.command()
@click.option(
    "--config", "-c",
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    default=None,
    envvar="DATASETFORGE_CONFIG",
    help="Path to configuration file (YAML). Default: config.yaml or DATASETFORGE_CONFIG env var."
)
@click.option(
    "--validate-only", "-v",
    is_flag=True,
    default=False,
    help="Validate configuration and datasets without downloading any data."
)
@click.option(
    "--dry-run", "-d",
    is_flag=True,
    default=False,
    help="Show the build plan without downloading any data."
)
@click.option(
    "--resume", "-r",
    is_flag=True,
    default=False,
    help="Resume an interrupted build from the last checkpoint."
)
@click.option(
    "--quiet", "-q",
    is_flag=True,
    default=False,
    help="Suppress banner and reduce output verbosity."
)
@click.option(
    "--debug",
    is_flag=True,
    default=False,
    help="Enable debug logging."
)
@click.version_option(version=__version__, prog_name=__title__)
def main(
    config: Optional[str],
    validate_only: bool,
    dry_run: bool,
    resume: bool,
    quiet: bool,
    debug: bool,
) -> None:
    """
    DatasetForge - Configurable Dataset Builder for Language Models
    
    Build large-scale training datasets from HuggingFace sources with exact
    size specifications, validation-first approach, and resumable builds.
    
    \b
    Examples:
        # Build dataset
        datasetforge --config config.yaml
        
        # Validate configuration
        datasetforge --config config.yaml --validate-only
        
        # Show build plan
        datasetforge --config config.yaml --dry-run
        
        # Resume interrupted build
        datasetforge --config config.yaml --resume
    
    \b
    Environment Setup:
        Create a .env file in your project directory:
        
            HF_TOKEN=hf_your_token_here
        
        DatasetForge automatically loads this file on startup.
    
    \b
    For more information:
        https://github.com/william-mckeon/datasetforge
    """
    # Ensure console output can encode the Unicode glyphs we print (✓/✗/box
    # drawing) on legacy code pages such as Windows cp1252.
    _ensure_utf8_output()

    # Register cleanup handlers FIRST before anything else
    # This ensures cleanup happens even if we exit early
    register_cleanup_handlers()
    
    # Set up signal handlers for graceful shutdown
    setup_signal_handlers()
    
    # Print banner (unless quiet mode)
    if not quiet:
        print_banner(simple=True)
        
        # Notify about .env loading status
        if _dotenv_loaded:
            if os.getenv("HF_TOKEN"):
                click.echo("  ✓ Loaded .env file (HF_TOKEN detected)")
            else:
                click.echo("  ✓ Loaded .env file (HF_TOKEN not set)")
        else:
            click.echo("  ℹ python-dotenv not installed, .env file not loaded")
        click.echo()
    
    # Determine config path
    if config is None:
        # Check default locations
        default_paths = [
            Path("config.yaml"),
            Path("config.yml"),
            Path("config-test.yaml"),
            Path("config.example.yaml"),
            Path("/config.yaml"),  # Docker mount point
        ]
        for path in default_paths:
            if path.exists():
                config = str(path)
                break
        
        if config is None:
            click.echo("Error: No configuration file specified and no default found.", err=True)
            click.echo("Use --config to specify a configuration file.", err=True)
            click.echo("\nSearched locations:", err=True)
            for path in default_paths:
                click.echo(f"  - {path}", err=True)
            sys.exit(EXIT_CONFIG_ERROR)
    
    config_path = Path(config)
    
    # Load configuration
    try:
        click.echo(f"Loading configuration: {config_path}")
        cfg = load_config(config_path)
    except FileNotFoundError as e:
        click.echo(f"Error: Configuration file not found: {e}", err=True)
        sys.exit(EXIT_CONFIG_ERROR)
    except Exception as e:
        click.echo(f"Error loading configuration: {e}", err=True)
        logger.exception("Configuration loading failed")
        sys.exit(EXIT_CONFIG_ERROR)
    
    # Set up logging
    log_level = "DEBUG" if debug else cfg.logging.level
    setup_logging(
        level=log_level,
        log_file=cfg.logging.file if not validate_only and not dry_run else None,
        rich_enabled=cfg.logging.rich_progress and not quiet,
    )
    
    # Log startup information
    logger.info(f"DatasetForge v{__version__} starting")
    logger.info(f"Configuration loaded: {len(cfg.datasets)} datasets, {cfg.total_size_gb:,.1f} GB total")
    
    if _dotenv_loaded:
        logger.debug(".env file loaded successfully")
    
    # Validate configuration
    try:
        warnings = validate_config(cfg)
        for warning in warnings:
            click.echo(f"Warning: {warning}", err=True)
            logger.warning(warning)
    except ValueError as e:
        click.echo(f"Configuration validation failed: {e}", err=True)
        logger.error(f"Configuration validation failed: {e}")
        sys.exit(EXIT_CONFIG_ERROR)
    
    # Dispatch to appropriate mode
    exit_code = EXIT_SUCCESS
    try:
        if validate_only:
            exit_code = run_validate_only(cfg)
        elif dry_run:
            exit_code = run_dry_run(cfg)
        elif resume:
            exit_code = run_build(cfg, resume=True)
        else:
            exit_code = run_build(cfg, resume=False)
    except KeyboardInterrupt:
        click.echo("\nInterrupted by user.", err=True)
        logger.warning("Build interrupted by user (KeyboardInterrupt)")
        exit_code = EXIT_INTERRUPTED
    except Exception as e:
        logger.exception(f"Build failed with error: {e}")
        click.echo(f"Error: {e}", err=True)
        exit_code = EXIT_BUILD_ERROR
    finally:
        # Explicit cleanup before exit
        # This is in addition to atexit handler for extra safety
        logger.debug("Running final cleanup before exit")
        cleanup_huggingface_sessions()
    
    sys.exit(exit_code)


# ============================================
# Mode Implementations
# ============================================


def run_validate_only(config: DatasetForgeConfig) -> int:
    """
    Run validation-only mode.
    
    Validates all datasets in the configuration without downloading any data.
    This checks dataset existence, accessibility, column availability, and
    filter validity.
    
    Args:
        config: Loaded configuration object
        
    Returns:
        Exit code (0 for success, 2 for validation errors)
    """
    click.echo("\n" + "=" * 60)
    click.echo("  VALIDATION MODE")
    click.echo("=" * 60 + "\n")
    
    click.echo(f"Validating {len(config.datasets)} dataset entries...\n")
    
    # Import validator here to avoid circular imports
    from datasetforge.validator import validate_datasets, ValidationResult
    
    # Run validation
    logger.info("Starting dataset validation")
    results = validate_datasets(config)
    
    # Display results
    passed = 0
    failed = 0
    
    click.echo("Validation Results:")
    click.echo("-" * 60)
    
    for result in results:
        if result.success:
            passed += 1
            status = click.style("✓ PASS", fg="green")
            logger.info(f"Validation PASSED: {result.dataset_identifier}")
        else:
            failed += 1
            status = click.style("✗ FAIL", fg="red")
            logger.error(f"Validation FAILED: {result.dataset_identifier}")
        
        click.echo(f"\n{status} {result.dataset_identifier}")
        click.echo(f"  Requested: {result.requested_gb:,.1f} GB")
        
        if result.available_gb is not None:
            click.echo(f"  Available: {result.available_gb:,.1f} GB")
        
        if result.streamable is not None:
            stream_status = "Yes" if result.streamable else "No"
            click.echo(f"  Streamable: {stream_status}")
        
        if result.text_column:
            click.echo(f"  Text column: {result.text_column}")
        
        if result.errors:
            click.echo(f"  Errors:")
            for error in result.errors:
                click.echo(f"    - {error}")
                logger.error(f"  {result.dataset_identifier}: {error}")
        
        if result.warnings:
            click.echo(f"  Warnings:")
            for warning in result.warnings:
                click.echo(f"    - {warning}")
                logger.warning(f"  {result.dataset_identifier}: {warning}")
    
    click.echo("\n" + "=" * 60)
    
    if failed == 0:
        click.echo(click.style(f"Validation PASSED: {passed}/{len(results)} datasets", fg="green"))
        click.echo("=" * 60)
        logger.info(f"All validations passed: {passed}/{len(results)} datasets")
        return EXIT_SUCCESS
    else:
        click.echo(click.style(f"Validation FAILED: {failed}/{len(results)} datasets had errors", fg="red"))
        click.echo("=" * 60)
        click.echo("\nFix configuration errors before proceeding.")
        logger.error(f"Validation failed: {failed}/{len(results)} datasets had errors")
        return EXIT_VALIDATION_ERROR


def run_dry_run(config: DatasetForgeConfig) -> int:
    """
    Run dry-run mode.
    
    Shows the build plan without downloading any data. Displays what would
    be downloaded, sampling rates, and expected output structure.
    
    Args:
        config: Loaded configuration object
        
    Returns:
        Exit code (always 0)
    """
    click.echo("\n" + "=" * 60)
    click.echo("  DRY RUN MODE")
    click.echo("=" * 60 + "\n")
    
    logger.info("Running in dry-run mode")
    
    click.echo("Build Plan Summary:")
    click.echo("-" * 60)
    click.echo(config.summary())
    
    click.echo("\n" + "-" * 60)
    click.echo("Dataset Details:")
    click.echo("-" * 60)
    
    for i, ds in enumerate(config.datasets, 1):
        click.echo(f"\n{i}. {ds.name}")
        if ds.subset:
            click.echo(f"   Subset: {ds.subset}")
        if ds.split:
            click.echo(f"   Split: {ds.split}")
        if ds.filter:
            if ds.filter.value is not None:
                click.echo(f"   Filter: {ds.filter.column} = {ds.filter.value}")
            elif ds.filter.min is not None or ds.filter.max is not None:
                min_str = str(ds.filter.min) if ds.filter.min is not None else "-∞"
                max_str = str(ds.filter.max) if ds.filter.max is not None else "+∞"
                click.echo(f"   Filter: {ds.filter.column} in [{min_str}, {max_str}]")
        click.echo(f"   Size: {ds.size_gb:,.1f} GB ({ds.size_bytes:,} bytes)")
        click.echo(f"   Text column: {ds.text_column}")
        if ds.category:
            click.echo(f"   Category: {ds.category}")
        if ds.description:
            click.echo(f"   Description: {ds.description}")
    
    click.echo("\n" + "-" * 60)
    click.echo("Output Configuration:")
    click.echo("-" * 60)
    click.echo(f"  Path: {config.output.path}")
    click.echo(f"  Format: {config.output.format}")
    click.echo(f"  Compression: {config.output.compression}")
    click.echo(f"  Shard size: {config.output.shard_size_gb} GB")
    click.echo(f"  Organize by category: {config.output.organize_by_category}")
    
    # Estimate shard counts
    total_shards = int(config.total_size_gb / config.output.shard_size_gb) + 1
    click.echo(f"\n  Estimated total shards: ~{total_shards:,}")
    
    click.echo("\n" + "-" * 60)
    click.echo("Processing Configuration:")
    click.echo("-" * 60)
    click.echo(f"  Workers: {config.processing.num_workers}")
    click.echo(f"  Buffer size: {config.processing.buffer_size_mb} MB")
    click.echo(f"  Shuffle buffer: {config.processing.shuffle_buffer:,} rows")
    click.echo(f"  Seed: {config.processing.seed}")
    click.echo(f"  Deduplicate: {config.processing.deduplicate}")
    click.echo(f"  Min text length: {config.processing.min_text_length}")
    click.echo(f"  Max text length: {config.processing.max_text_length or 'unlimited'}")
    
    click.echo("\n" + "-" * 60)
    click.echo("Environment:")
    click.echo("-" * 60)
    hf_token_status = "✓ Set" if os.getenv("HF_TOKEN") else "✗ Not set"
    click.echo(f"  HF_TOKEN: {hf_token_status}")
    click.echo(f"  .env loaded: {'Yes' if _dotenv_loaded else 'No'}")
    
    click.echo("\n" + "=" * 60)
    click.echo("Dry run complete. No data was downloaded.")
    click.echo("Run without --dry-run to start the build.")
    click.echo("=" * 60)
    
    logger.info("Dry run completed successfully")
    
    return EXIT_SUCCESS


def run_build(config: DatasetForgeConfig, resume: bool = False) -> int:
    """
    Run the dataset build.
    
    This is the main build mode that downloads, samples, and assembles
    the dataset according to the configuration.
    
    Args:
        config: Loaded configuration object
        resume: Whether to resume from a previous checkpoint
        
    Returns:
        Exit code (0 for success, 3 for build errors)
    """
    mode_str = "RESUME BUILD" if resume else "BUILD"
    
    click.echo("\n" + "=" * 60)
    click.echo(f"  {mode_str} MODE")
    click.echo("=" * 60 + "\n")
    
    click.echo(config.summary())
    click.echo()
    
    logger.info(f"Starting {'resumed ' if resume else ''}build")
    logger.info(f"Total target size: {config.total_size_gb:,.1f} GB")
    
    # Check HuggingFace token
    if config.huggingface.has_token:
        logger.info("HuggingFace token detected")
        click.echo("  ✓ HuggingFace token detected")
    else:
        logger.warning(
            f"No HuggingFace token found in {config.huggingface.token_env}. "
            "Some datasets may not be accessible."
        )
        click.echo(f"  ⚠ No HuggingFace token found ({config.huggingface.token_env})")
        click.echo("    Some gated datasets may not be accessible.")
        click.echo("    Set token in .env file: HF_TOKEN=hf_your_token_here")
    
    click.echo()
    
    # Create output directory
    output_path = Path(config.output.path)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_path}")
    click.echo(f"  Output directory: {output_path}")
    
    # Import and run main build process
    from datasetforge.main import build_dataset
    
    try:
        click.echo("\n  Starting build process...\n")
        success = build_dataset(config, resume=resume)
        
        if success:
            click.echo("\n" + "=" * 60)
            click.echo(click.style("  BUILD COMPLETED SUCCESSFULLY", fg="green"))
            click.echo("=" * 60)
            click.echo(f"\nDataset written to: {config.output.path}")
            click.echo("\nNext steps:")
            click.echo("  1. Verify output: dir " + str(config.output.path))
            click.echo("  2. Check manifest: type " + str(output_path / "manifest.json"))
            click.echo("  3. Verify checksums: sha256sum -c checksums.sha256")
            logger.info("Build completed successfully")
            return EXIT_SUCCESS
        else:
            click.echo("\n" + "=" * 60)
            click.echo(click.style("  BUILD FAILED", fg="red"))
            click.echo("=" * 60)
            click.echo("\nCheck the log file for details.")
            logger.error("Build failed")
            return EXIT_BUILD_ERROR
            
    except KeyboardInterrupt:
        click.echo("\n" + "=" * 60)
        click.echo(click.style("  BUILD INTERRUPTED", fg="yellow"))
        click.echo("=" * 60)
        click.echo("\nProgress has been saved. Use --resume to continue:")
        click.echo(f"  datasetforge --config {config} --resume")
        logger.warning("Build interrupted by user")
        return EXIT_INTERRUPTED


# ============================================
# Entry Point
# ============================================


def cli_entry_point() -> None:
    """
    Entry point for the console script.
    
    This function is called when the user runs 'datasetforge' from the command line.
    It is registered in setup.py/pyproject.toml as the console script entry point.
    """
    main()


if __name__ == "__main__":
    cli_entry_point()
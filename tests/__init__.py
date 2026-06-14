"""
DatasetForge Test Suite

This package contains tests for the DatasetForge dataset builder.
Tests are organized by module and follow pytest conventions.

Test Modules:
    - test_config: Configuration loading and validation
    - test_validator: Dataset validation logic
    - test_sampler: Size-based sampling
    - test_filters: Filter utilities

Running Tests:
    # Run all tests
    pytest tests/
    
    # Run with coverage
    pytest tests/ --cov=datasetforge --cov-report=html
    
    # Run specific test file
    pytest tests/test_config.py
    
    # Run specific test
    pytest tests/test_config.py::TestConfigLoading::test_load_valid_config
    
    # Run with verbose output
    pytest tests/ -v
    
    # Run only fast tests (skip integration)
    pytest tests/ -m "not integration"

Test Markers:
    - unit: Unit tests (fast, isolated)
    - integration: Integration tests (may require network)
    - slow: Slow tests (large data operations)

Fixtures:
    Common fixtures are defined in conftest.py (if present) or
    within individual test modules.
"""

import os
import sys

# Ensure datasetforge package is importable during tests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
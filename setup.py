#!/usr/bin/env python3
"""
DatasetForge - Configurable Dataset Builder for Language Models

A tool for building large-scale training datasets from HuggingFace sources
with exact size specifications, validation, and resumable builds.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

# Read requirements
requirements = []
requirements_path = this_directory / "requirements.txt"
if requirements_path.exists():
    with open(requirements_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if line and not line.startswith("#"):
                # Remove inline comments
                if "#" in line:
                    line = line.split("#")[0].strip()
                if line:
                    requirements.append(line)

# Core dependencies only (exclude dev dependencies)
core_requirements = [
    "datasets>=2.16.0",
    "huggingface-hub>=0.20.0",
    "tokenizers>=0.15.0",
    "pyarrow>=14.0.0",
    "pandas>=2.0.0",
    "numpy>=1.24.0",
    "pyyaml>=6.0.0",
    "jsonschema>=4.20.0",
    "python-dotenv>=1.0.0",
    "click>=8.1.0",
    "rich>=13.0.0",
    "tqdm>=4.66.0",
    "zstandard>=0.22.0",
    "orjson>=3.9.0",
    "requests>=2.31.0",
    "aiohttp>=3.9.0",
    "tenacity>=8.2.0",
    "structlog>=23.2.0",
    "xxhash>=3.4.0",
]

# Development dependencies
dev_requirements = [
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "pytest-asyncio>=0.23.0",
    "mypy>=1.7.0",
    "types-PyYAML>=6.0.0",
    "types-requests>=2.31.0",
    "types-tqdm>=4.66.0",
    "ruff>=0.1.0",
    "black>=23.12.0",
]

setup(
    # ============================================
    # Package Metadata
    # ============================================
    name="datasetforge",
    version="1.0.0",
    author="William McKeon",
    author_email="william-mckeon@users.noreply.github.com",
    description="Configurable Dataset Builder for Language Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/william-mckeon/datasetforge",
    project_urls={
        "Bug Tracker": "https://github.com/william-mckeon/datasetforge/issues",
        "Documentation": "https://github.com/william-mckeon/datasetforge/docs",
        "Source Code": "https://github.com/william-mckeon/datasetforge",
    },
    license="Apache-2.0",
    
    # ============================================
    # Package Discovery
    # ============================================
    packages=find_packages(exclude=["tests", "tests.*", "docs"]),
    include_package_data=True,
    
    # ============================================
    # Dependencies
    # ============================================
    python_requires=">=3.9",
    install_requires=core_requirements,
    extras_require={
        "dev": dev_requirements,
        "all": core_requirements + dev_requirements,
    },
    
    # ============================================
    # Entry Points
    # ============================================
    entry_points={
        "console_scripts": [
            "datasetforge=datasetforge.cli:main",
        ],
    },
    
    # ============================================
    # Classifiers
    # ============================================
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Text Processing :: Linguistic",
    ],
    
    # ============================================
    # Keywords
    # ============================================
    keywords=[
        "dataset",
        "machine-learning",
        "nlp",
        "language-model",
        "huggingface",
        "data-processing",
        "datasetforge",
        "streaming",
    ],
    
    # ============================================
    # Package Data
    # ============================================
    package_data={
        "datasetforge": [
            "py.typed",  # PEP 561 marker for type hints
        ],
    },
    
    # ============================================
    # Zip Safe
    # ============================================
    zip_safe=False,
)
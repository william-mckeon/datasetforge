"""Enable ``python -m datasetforge`` as an alias for the CLI entry point."""

from datasetforge.cli import cli_entry_point

if __name__ == "__main__":
    cli_entry_point()

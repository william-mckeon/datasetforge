"""
Tests for checksum generation/verification.

These lock in two portability/correctness fixes:
- internal dotfiles (e.g. the build-state file) are never checksummed, so a
  later `sha256sum -c` cannot spuriously fail on a file we rewrite afterwards
- checksum paths use POSIX separators so checksums.sha256 is cross-platform
"""

import gzip

from datasetforge.utils.checksums import generate_checksums, verify_checksums


def _write(path, data=b"hello world"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class TestGenerateChecksums:
    def test_excludes_dotfiles_and_checksums_file(self, tmp_path):
        _write(tmp_path / "code" / "shard-00000.jsonl.gz", gzip.compress(b'{"text":"x"}\n'))
        # Internal/transient files that must NOT be checksummed:
        _write(tmp_path / ".datasetforge_state.json", b'{"status":"in_progress"}')
        _write(tmp_path / "checksums.sha256", b"deadbeef  whatever\n")

        checksums = generate_checksums(tmp_path)

        keys = set(checksums)
        assert "code/shard-00000.jsonl.gz" in keys
        assert ".datasetforge_state.json" not in keys
        assert "checksums.sha256" not in keys

    def test_paths_use_posix_separators(self, tmp_path):
        _write(tmp_path / "language" / "fineweb" / "shard-00000.jsonl.gz", b"abc")

        checksums = generate_checksums(tmp_path)

        assert "language/fineweb/shard-00000.jsonl.gz" in checksums
        assert all("\\" not in key for key in checksums)

    def test_verify_roundtrip(self, tmp_path):
        _write(tmp_path / "a" / "shard-00000.jsonl.gz", b"content-a")
        _write(tmp_path / "b" / "shard-00000.jsonl.gz", b"content-b")

        checksums = generate_checksums(tmp_path)
        valid, errors = verify_checksums(tmp_path, checksums)

        assert valid is True
        assert errors == []

    def test_verify_detects_tampering(self, tmp_path):
        shard = tmp_path / "a" / "shard-00000.jsonl.gz"
        _write(shard, b"original")

        checksums = generate_checksums(tmp_path)
        shard.write_bytes(b"tampered")

        valid, errors = verify_checksums(tmp_path, checksums)

        assert valid is False
        assert errors

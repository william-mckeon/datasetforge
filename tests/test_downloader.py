"""
Tests for the DatasetDownloader, focused on the streaming-load retry behavior.

These verify that transient connection failures are retried with the
configured number of attempts, and that non-transient errors are not retried.
"""

from unittest.mock import patch

import pytest
from requests.exceptions import ConnectionError as ReqConnectionError

from datasetforge.downloader import DatasetDownloader


class TestStreamingLoadRetry:
    """Retry behavior of DatasetDownloader._load_streaming_dataset."""

    def test_retries_transient_errors_then_succeeds(self):
        downloader = DatasetDownloader(max_retries=3)

        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise ReqConnectionError("temporary network blip")
            return "dataset"

        with patch.object(downloader, "_do_load_streaming_dataset", side_effect=flaky):
            result = downloader._load_streaming_dataset("some/dataset", None, None, "train")

        assert result == "dataset"
        # Failed twice, succeeded on the third attempt.
        assert calls["n"] == 3

    def test_gives_up_after_max_retries(self):
        downloader = DatasetDownloader(max_retries=2)

        with patch.object(
            downloader,
            "_do_load_streaming_dataset",
            side_effect=ReqConnectionError("down"),
        ) as mocked:
            with pytest.raises(ReqConnectionError):
                downloader._load_streaming_dataset("some/dataset", None, None, "train")

        # max_retries=2 -> 3 total attempts.
        assert mocked.call_count == 3

    def test_non_transient_error_is_not_retried(self):
        downloader = DatasetDownloader(max_retries=3)

        with patch.object(
            downloader,
            "_do_load_streaming_dataset",
            side_effect=ValueError("bad config"),
        ) as mocked:
            with pytest.raises(ValueError):
                downloader._load_streaming_dataset("some/dataset", None, None, "train")

        # ValueError is not a transient type -> exactly one attempt.
        assert mocked.call_count == 1

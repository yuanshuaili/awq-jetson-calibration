"""Check the real file and checksum handling with small, offline HTTP fixtures."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jetson_awq.assets import download, opt

ROOT = Path(__file__).resolve().parents[1]


class Reply:
    def __init__(self, status, body=b"", content_range=None):
        self.status_code = status
        self.body = body
        self.headers = {"Content-Length": str(len(body))}
        if content_range is not None:
            self.headers["Content-Range"] = content_range

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        yield self.body


class FixtureSession:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.ranges = []

    def get(self, url, *, headers, stream, timeout):
        self.ranges.append(headers.get("Range"))
        if not stream or headers.get("Accept-Encoding") != "identity":
            raise AssertionError("Byte ranges require an uncompressed stream")
        return next(self.replies)


class CheckpointRangeTests(unittest.TestCase):
    """Exercise bounded transfers using a six-byte checkpoint in a temporary directory."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.target = Path(tmp.name) / "pytorch_model.bin"
        self.part = self.target.with_suffix(".bin.part")
        self.digest = hashlib.sha256(b"abcdef").hexdigest()
        self.enterContext(patch.multiple(download, CHECKPOINT_SIZE=6, RANGE_BYTES=4))
        self.sleep = self.enterContext(patch("time.sleep"))

    def fetch(self, session):
        download.ensure_asset(
            self.target,
            "https://example.invalid/pytorch_model.bin",
            self.digest,
            offline=False,
            session=session,
        )

    def test_bounded_ranges_including_final_short_segment(self):
        session = FixtureSession(
            Reply(206, b"abcd", "bytes 0-3/6"), Reply(206, b"ef", "bytes 4-5/6")
        )
        self.fetch(session)
        self.assertEqual(session.ranges, ["bytes=0-3", "bytes=4-5"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())

    def test_disconnect_resumes_at_last_flushed_byte_in_same_segment(self):
        from requests.exceptions import ChunkedEncodingError

        class Interrupted(Reply):
            def iter_content(self, chunk_size):
                yield b"ab"
                raise ChunkedEncodingError("broken stream")

        session = FixtureSession(
            Interrupted(206, b"abcd", "bytes 0-3/6"),
            Reply(206, b"cd", "bytes 2-3/6"),
            Reply(206, b"ef", "bytes 4-5/6"),
        )
        self.fetch(session)
        self.assertEqual(session.ranges, ["bytes=0-3", "bytes=2-3", "bytes=4-5"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.sleep.assert_called_once()

    def test_short_body_retries_are_bounded_and_partial_is_reusable(self):
        self.part.write_bytes(b"abc")
        response = Reply(206, b"d", "bytes 3-5/6")
        response.headers["Content-Length"] = "3"
        empty = Reply(206, b"", "bytes 4-5/6")
        empty.headers["Content-Length"] = "2"
        session = FixtureSession(response, *([empty] * 10))
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.fetch(session)
        self.assertGreater(len(session.ranges), 1)
        self.assertLessEqual(len(session.ranges), 6)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), b"abcd")
        resumed = FixtureSession(Reply(206, b"ef", "bytes 4-5/6"))
        self.fetch(resumed)
        self.assertEqual(resumed.ranges, ["bytes=4-5"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_malformed_range_or_ignored_request_cannot_overwrite_prefix(self):
        for response in (
            Reply(200, b"abcdef"),
            Reply(206, b"bcde", "bytes 1-4/7"),
            Reply(206, b"bcdef", "bytes 1-5/6"),
            Reply(206, b"ab", "bytes 0-1/6"),
        ):
            with self.subTest(headers=response.headers):
                self.part.write_bytes(b"a")
                with self.assertRaisesRegex(RuntimeError, "Content-Range"):
                    self.fetch(FixtureSession(response))
                self.assertFalse(self.target.exists())
                self.assertEqual(self.part.read_bytes(), b"a")

    def test_complete_but_incorrect_checkpoint_is_not_published(self):
        session = FixtureSession(
            Reply(206, b"abcd", "bytes 0-3/6"), Reply(206, b"e!", "bytes 4-5/6")
        )
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            self.fetch(session)
        self.assertFalse(self.target.exists())

    def test_full_final_write_before_stream_error_can_still_be_verified(self):
        from requests.exceptions import ConnectionError

        class DisconnectedAtEnd(Reply):
            def iter_content(self, chunk_size):
                yield self.body
                raise ConnectionError("connection dropped after the last byte")

        session = FixtureSession(DisconnectedAtEnd(206, b"abcdef", "bytes 0-5/6"))
        with patch.object(download, "RANGE_BYTES", 32):
            self.fetch(session)
        self.assertEqual(session.ranges, ["bytes=0-5"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_bad_checkpoint_prefix_restarts_with_a_bounded_range(self):
        self.part.write_bytes(b"bad")
        session = FixtureSession(
            Reply(206, b"def", "bytes 3-5/6"),
            Reply(206, b"abcd", "bytes 0-3/6"),
            Reply(206, b"ef", "bytes 4-5/6"),
        )
        self.fetch(session)
        self.assertEqual(session.ranges, ["bytes=3-5", "bytes=0-3", "bytes=4-5"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")


class PrepareOptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.target = Path(tmp.name) / "model.bin"
        self.part = self.target.with_name("model.bin.part")
        self.digest = hashlib.sha256(b"abcdef").hexdigest()

    def fetch(self, session, offline=False):
        download.ensure_asset(
            self.target,
            "https://example.invalid/model.bin",
            self.digest,
            offline=offline,
            session=session,
        )

    def test_offline_never_promotes_a_partial_file_or_fetches_data(self):
        self.part.write_bytes(b"abcdef")
        with self.assertRaisesRegex(RuntimeError, "model.bin"):
            self.fetch(FixtureSession(), offline=True)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), b"abcdef")

    def test_verify_existing_files_and_preserve_corrupt_originals(self):
        for offline in (False, True):
            with self.subTest(offline=offline):
                self.target.write_bytes(b"abcdef")
                self.fetch(FixtureSession(), offline)
                self.target.write_bytes(b"corrupt")
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    self.fetch(FixtureSession(), offline)
                self.assertEqual(self.target.read_bytes(), b"corrupt")

    def test_completed_partial_is_verified_before_fetching(self):
        self.part.write_bytes(b"abcdef")
        self.fetch(FixtureSession())
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())

    def test_continuation_uses_actual_size_and_verifies_whole_file(self):
        self.part.write_bytes(b"abc")
        session = FixtureSession(Reply(206, b"def", "bytes 3-5/6"))
        self.fetch(session)
        self.assertEqual(session.ranges, ["bytes=3-"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())

    def test_server_capping_range_size_can_finish_in_multiple_responses(self):
        self.part.write_bytes(b"a")
        session = FixtureSession(
            Reply(206, b"bc", "bytes 1-2/6"), Reply(206, b"def", "bytes 3-5/6")
        )
        self.fetch(session)
        self.assertEqual(session.ranges, ["bytes=1-", "bytes=3-"])
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_short_read_preserves_partial_for_next_run(self):
        self.part.write_bytes(b"ab")
        with self.assertRaises(RuntimeError):
            self.fetch(FixtureSession(Reply(206, b"cd", "bytes 2-5/6")))
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), b"abcd")
        self.fetch(FixtureSession(Reply(206, b"ef", "bytes 4-5/6")))
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_server_ignoring_range_replaces_partial_instead_of_appending(self):
        self.part.write_bytes(b"abc")
        self.fetch(FixtureSession(Reply(200, b"abcdef")))
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_wrong_content_range_is_rejected_before_appending(self):
        for header in (None, "bytes 0-2/6", "bytes 3-6/6", "bytes 3-2/6"):
            with self.subTest(content_range=header):
                self.part.write_bytes(b"abc")
                with self.assertRaisesRegex(RuntimeError, "Content-Range"):
                    self.fetch(FixtureSession(Reply(206, b"def", header)))
                self.assertFalse(self.target.exists())
                self.assertEqual(self.part.read_bytes(), b"abc")

    def test_more_bytes_than_declared_by_range_are_not_trusted(self):
        self.part.write_bytes(b"abc")
        with self.assertRaises(RuntimeError):
            self.fetch(FixtureSession(Reply(206, b"def", "bytes 3-4/6")))
        self.assertFalse(self.target.exists())

    def test_invalid_or_oversized_partial_restarts_without_range(self):
        for data, reply in (
            (b"bad", Reply(206, b"def", "bytes 3-5/6")),
            (b"stale data", Reply(416)),
        ):
            with self.subTest(partial=data):
                target = self.target
                target.unlink(missing_ok=True)
                self.part.write_bytes(data)
                session = FixtureSession(reply, Reply(200, b"abcdef"))
                self.fetch(session)
                self.assertEqual(session.ranges, [f"bytes={len(data)}-", None])
                self.assertEqual(target.read_bytes(), b"abcdef")

    def test_corrupt_response_is_never_published(self):
        with self.assertRaisesRegex(RuntimeError, "SHA256"):
            self.fetch(FixtureSession(Reply(200, b"abcdef!")))
        self.assertFalse(self.target.exists())

    def test_offline_resources_match_the_evaluator_and_calibration_inputs(self):
        resources = dict((path, (url, digest)) for path, url, digest in opt.resources(ROOT))
        expected = {
            "config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "LICENSE.md",
            "pytorch_model.bin",
            "opt-1.3b-w3-g128.pt",
        }
        self.assertEqual({p.name for p in resources if p.parent == ROOT / "data/opt"}, expected)
        self.assertIn(ROOT / "data/test.parquet", resources)
        for path, (url, digest) in resources.items():
            self.assertRegex(url, r"^https://huggingface\.co/.+/resolve/[0-9a-f]{40}/")
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            if path.name == "opt-1.3b-w3-g128.pt":
                self.assertIn("/datasets/mit-han-lab/awq-model-zoo/", url)
            elif path.name == "test.parquet":
                self.assertIn("/wikitext-2-raw-v1/test-00000-of-00001.parquet", url)
            else:
                self.assertIn("/facebook/opt-1.3b/", url)


if __name__ == "__main__":
    unittest.main()

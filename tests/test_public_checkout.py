"""A clean checkout must be enough to construct every asset URL."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jetson_awq.assets import qwen as prepare_assets
from scripts.reproduce import verify_assets

ROOT = Path(__file__).resolve().parents[1]


class PublicCheckoutTests(unittest.TestCase):
    def test_without_any_local_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            for name in ("hashes.json", "sources.json"):
                (root / "data" / name).write_bytes((ROOT / "data" / name).read_bytes())
            hashes = json.loads((root / "data/hashes.json").read_text())
            resources = list(prepare_assets.resources(root))
            self.assertEqual({str(p.relative_to(root)): h for p, _, h in resources}, hashes)
            self.assertEqual(len(resources), 8)
            for path, url, digest in resources:
                self.assertRegex(url, r"^https://huggingface.co/.+/resolve/[a-f0-9]{40}/")
                self.assertRegex(digest, r"^[a-f0-9]{64}$")
                self.assertFalse(path.exists())

    def test_offline_is_read_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch("requests.Session.get") as get:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/hashes.json").write_text(
                json.dumps({"data/test.parquet": hashlib.sha256(b"x").hexdigest()})
            )
            with self.assertRaisesRegex(RuntimeError, "Missing offline asset"):
                verify_assets(root)
            (root / "data/test.parquet").write_bytes(b"x")
            verify_assets(root)
            get.assert_not_called()

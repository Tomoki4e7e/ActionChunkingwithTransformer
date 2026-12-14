"""Test the private dataset workflow with small, local fixtures."""

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_dataset as ds


class DatasetHub:
    private = True
    revision = "initial"

    def __init__(self):
        self.files = {}

    def dataset_info(self, repo, *, revision, files_metadata):
        assert repo == ds.REPO and files_metadata and revision in (None, self.revision)
        siblings = []
        for name, data in self.files.items():
            lfs = None
            if name.endswith((".npy", ".npz")):
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
            blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            siblings.append(SimpleNamespace(rfilename=name, size=len(data), blob_id=blob_id, lfs=lfs))
        return SimpleNamespace(id=repo, private=self.private, sha=self.revision, siblings=siblings)

    def create_commit(self, *, repo_id, repo_type, operations, parent_commit, commit_message):
        assert repo_id == ds.REPO and repo_type == "dataset" and parent_commit == "initial"
        for op in operations:
            with op.as_file() as stream:
                self.files[op.path_in_repo] = stream.read()
        self.revision = "commit"
        return SimpleNamespace(oid=self.revision)

    def hf_hub_download(self, repo, name, *, repo_type, revision, local_dir):
        assert repo == ds.REPO and repo_type == "dataset" and revision == "commit"
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[name])
        return path


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.source = root / "source"
        self.dest = root / "dest"
        self.hub = DatasetHub()
        for name in ds.FILES:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        (self.source / "dataset.json").write_text(json.dumps({"splits": dict.fromkeys(ds.SPLITS, {})}))
        (self.source / "unrelated.txt").write_text("exclude")
        self.paths = ds.inventory(self.source)

    def test_only_regular_required_files(self):
        self.assertEqual(len(self.paths), 26)
        self.assertNotIn("unrelated.txt", self.paths)
        path = self.paths["eval/robot_states.npy"]
        path.unlink()
        with self.assertRaises(ValueError):
            ds.inventory(self.source)
        path.symlink_to(self.source / "unrelated.txt")
        with self.assertRaises(ValueError):
            ds.inventory(self.source)

    @unittest.skipUnless(find_spec("huggingface_hub"), "requires huggingface_hub")
    def test_roundtrip(self):
        self.assertEqual(ds.archive(self.hub, self.paths, True), "commit")
        self.assertEqual(len(self.hub.files), 27)
        ds.archive(self.hub, self.paths, True)
        ds.restore(self.hub, self.dest)
        for name, src in self.paths.items():
            self.assertEqual(src.read_bytes(), (self.dest / ds.NAME / name).read_bytes())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            ds.restore(self.hub, self.dest)
        sample = self.dest / "sample"
        ds.restore(self.hub, sample, "commit", "eval")
        self.assertTrue((sample / ds.NAME / "eval/camera_right.npy").exists())
        self.assertFalse((sample / ds.NAME / "train").exists())

    @unittest.skipUnless(find_spec("huggingface_hub"), "requires huggingface_hub")
    def test_privacy_corruption_and_conflict(self):
        self.hub.private = False
        with self.assertRaisesRegex(ValueError, "private"):
            ds.archive(self.hub, self.paths, True)
        self.hub.private = True
        ds.archive(self.hub, self.paths, True)
        key = ds.NAME + "/test/robot_states.npy"
        self.hub.files[key] = b"?" * len(self.hub.files[key])
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            ds.archive(self.hub, self.paths, True)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ds.restore(self.hub, self.dest)
        self.assertFalse((self.dest / ds.NAME).exists())

"""Offline coverage for evaluation archives."""

import csv
import hashlib
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_evaluation as ev


class FakeHub:
    def __init__(self):
        self.private = True
        self.files = {}
        self.commits = 0

    def dataset_info(self, repo, *, revision, files_metadata):
        assert repo == ev.REPO and revision in (None, str(self.commits)) and files_metadata
        siblings = []
        for path, data in self.files.items():
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if path.endswith(".tar") else None
            blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            siblings.append(SimpleNamespace(rfilename=path, size=len(data), blob_id=blob_id, lfs=lfs))
        return SimpleNamespace(id=repo, private=self.private, sha=str(self.commits), siblings=siblings)

    def create_commit(self, *, repo_id, repo_type, parent_commit, operations, commit_message):
        assert repo_type == "dataset" and repo_id == ev.REPO and parent_commit == str(self.commits)
        for op in operations:
            if op.path_in_repo.startswith("online/"):
                assert op.path_in_repo not in self.files
            with op.as_file() as stream:
                self.files[op.path_in_repo] = stream.read()
        self.commits += 1
        return SimpleNamespace(oid=str(self.commits))

    def hf_hub_download(self, repo, name, *, repo_type, revision, local_dir):
        assert repo == ev.REPO and repo_type == "dataset" and revision == str(self.commits)
        dest = Path(local_dir) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[name])
        return dest


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root / "output/online/example"
        (self.run / "inputs").mkdir(parents=True)
        (self.run / "inputs/000000.png").write_bytes(b"frame")
        (self.run / "inference.csv").touch()
        (self.run / "secrets.txt").write_text("ignored")
        data = self.root / "dataset/online_eval/v4_rgb"
        (data / "sheets").mkdir(parents=True)
        (data / "sheets/sheet.jpg").write_bytes(b"preview")
        (data / "online").mkdir()
        for name in ("camera_right.npy", "robot_states.npy", "episode_end.npy", "episodes.csv",
                     *(f"camera_right_{k}.packbits.npy" for k in ("foot", "gripper", "robot", "sock"))):
            (data / "online" / name).write_text(name)
        for name in ("hf_restore", "real_eval"):
            folder = self.root / "output" / name
            folder.mkdir()
            (folder / "report.csv").write_text(name)
            (folder / "helper.py").write_text("ignored")

    def test_inventory_and_archive(self):
        items = ev.inventory(self.root)
        self.assertNotIn("results/hf_restore.tar", items)
        self.assertEqual(len(items["results/real_eval.tar"]), 1)
        row, = csv.DictReader(io.StringIO(items["evaluation_index.csv"].decode()))
        self.assertEqual((row["has_run_json"], row["input_pngs"], row["inference_bytes"]), ("False", "1", "0"))
        path = self.root / "example.tar"
        ev.pack(self.root, items[row["archive"]], path)
        with tarfile.open(path) as tar:
            self.assertEqual(tar.getnames(), ["output/online/example/inference.csv",
                                              "output/online/example/inputs/000000.png"])
            self.assertEqual(tar.extractfile(tar.getmembers()[1]).read(), b"frame")
        (self.run / "run.json").symlink_to(self.run / "secrets.txt")
        with self.assertRaisesRegex(ValueError, "linked"):
            ev.inventory(self.root)

    @unittest.skipUnless(find_spec("huggingface_hub"), "requires huggingface_hub")
    def test_private_resume_and_collision(self):
        items = ev.inventory(self.root)
        api = FakeHub()
        api.private = False
        with self.assertRaisesRegex(ValueError, "private"):
            ev.archive(api, self.root, items)
        self.assertFalse(api.files)
        api.private = True
        ev.archive(api, self.root, items)
        manifest = json.loads(api.files[ev.MANIFEST])
        self.assertEqual(set(manifest), set(items))
        for name, fingerprint in manifest.items():
            self.assertEqual(hashlib.sha256(api.files[name]).hexdigest(), fingerprint["sha256"])
        self.assertEqual(ev.archive(api, self.root, items), "2")
        (self.run / "inputs/000000.png").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "different content"):
            ev.archive(api, self.root, items)
        self.assertEqual(api.commits, 2)

    @unittest.skipUnless(find_spec("huggingface_hub"), "requires huggingface_hub")
    def test_resume_after_new_runs_and_rebuild(self):
        api = FakeHub()
        descriptor = self.run / "run.json"
        descriptor.write_text('{"started": "original"}')
        ev.archive(api, self.root, ev.inventory(self.root))
        original = api.files["online/example.tar"]
        added = self.run.parent / "added"
        added.mkdir()
        (added / "inference.csv").write_text("new measurements")
        descriptor.write_text('{"started": "later"}')
        (self.root / "output/real_eval/report.csv").write_text("updated")
        (self.root / "dataset/online_eval/v4_rgb/online/episodes.csv").write_text("more episodes")
        # Simulate an interruption after a new run was committed but before
        # the new index, derived data and manifest reached the Hub.
        commit = api.create_commit
        def interrupt(**kwargs):
            if any(op.path_in_repo == ev.MANIFEST for op in kwargs["operations"]):
                raise ConnectionError("interrupted")
            return commit(**kwargs)

        api.create_commit = interrupt
        with self.assertRaises(ConnectionError):
            ev.archive(api, self.root, ev.inventory(self.root))
        self.assertIn("online/added.tar", api.files)
        self.assertNotIn(b"added", api.files["evaluation_index.csv"])
        self.assertEqual(api.commits, 3)
        api.create_commit = commit
        self.assertEqual(ev.archive(api, self.root, ev.inventory(self.root)), "4")
        self.assertEqual(api.files["online/example.tar"], original)
        self.assertIn(b"later", descriptor.read_bytes())
        self.assertIn(b"added", api.files["evaluation_index.csv"])
        self.assertIn(b"updated", api.files["results/real_eval.tar"])
        self.assertEqual(api.files["online_eval/v4_rgb/online/episodes.csv"], b"more episodes")
        manifest = json.loads(api.files[ev.MANIFEST])
        self.assertEqual(set(manifest), set(api.files) - {ev.MANIFEST})
        for name, meta in manifest.items():
            self.assertEqual(meta["sha256"], hashlib.sha256(api.files[name]).hexdigest())
        self.assertEqual(ev.archive(api, self.root, ev.inventory(self.root)), "4")
        (self.run / "inference.csv").write_text("different")
        with self.assertRaisesRegex(ValueError, "measurements changed"):
            ev.archive(api, self.root, ev.inventory(self.root))
        self.assertEqual(api.commits, 4)

    @unittest.skipUnless(find_spec("huggingface_hub"), "requires huggingface_hub")
    def test_incomplete_or_divergent_snapshot(self):
        api = FakeHub()
        items = ev.inventory(self.root)
        ev.archive(api, self.root, items)
        with self.assertRaisesRegex(ValueError, "inventory incomplete"):
            ev.archive(api, self.root, {k: v for k, v in items.items() if k != "online/example.tar"})
        api.files["evaluation_index.csv"] = b"unexpected edit"
        with self.assertRaisesRegex(ValueError, "different size"):
            ev.archive(api, self.root, items)
        self.assertEqual(api.commits, 2)

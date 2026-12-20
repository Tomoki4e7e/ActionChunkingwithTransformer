"""Offline tests. The fake Hub stores only small fixture files in memory."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hf_models as hf

try:
    from huggingface_hub import CommitOperationAdd
except ImportError:
    CommitOperationAdd = None


class FakeHub:
    private = True
    commits = 0

    def __init__(self, cache):
        self.cache = cache
        self.files = {}

    def model_info(self, repo, **kwargs):
        return SimpleNamespace(id=repo, private=self.private, sha=str(self.commits),
                               siblings=[SimpleNamespace(rfilename=n) for n in self.files])

    def create_commit(self, *, repo_id, operations, parent_commit, commit_message):
        assert parent_commit == str(self.commits)
        for op in operations:
            with op.as_file() as stream:
                self.files[op.path_in_repo] = stream.read()
        self.commits += 1
        return SimpleNamespace(oid=str(self.commits))

    def hf_hub_download(self, repo, name, *, revision, local_dir=None):
        assert revision == str(self.commits)
        path = Path(local_dir or self.cache) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[name])
        return str(path)


class ArchiveTests(unittest.TestCase):
    key = "sock_v4/rgb_aug/20261213_1837_30"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root / "log" / self.key
        self.run.mkdir(parents=True)
        for name in hf.REQUIRED:
            (self.run / name).write_bytes(b"data")
        (self.run / "config.yaml").write_text(
            "init_ckpt: /home/test/project/log/sock_v4/a/20261209_1932_45/policy_last.ckpt\n")
        self.api = FakeHub(self.root / "cache")
        self.dest = self.root / "restored"

    def test_selection(self):
        for n in [1000, 12000, 16000]:
            (self.run / f"policy_epoch_{n}_seed_0.ckpt").write_bytes(b"weights")
        (self.run / "credentials.txt").write_text("ignore")
        incomplete = self.run.parent / "20261214_1751_06"
        incomplete.mkdir()
        (incomplete / "config.yaml").write_text("training")
        record = self.root / "output/online/demo"
        record.mkdir(parents=True)
        (record / "run.json").write_text(
            '{"ckpt_path":"log/' + self.key + '/policy_epoch_12000_seed_0.ckpt"}')
        (self.root / "output/summary.csv").write_text(
            "checkpoint,score\nrgb_aug/20261213_1837_30/policy_epoch_16000_seed_0,1\n")
        selected = hf.plan(self.root, None)
        self.assertEqual(set(selected), {self.key})
        self.assertEqual(set(selected[self.key]), hf.REQUIRED |
                         {"policy_epoch_12000_seed_0.ckpt", "policy_epoch_16000_seed_0.ckpt"})
        self.assertIn("policy_epoch_1000_seed_0.ckpt", hf.plan(self.root, self.run.name, True)[self.key])

    def test_preview_and_symlink(self):
        with patch.object(hf, "ROOT", self.root), patch.object(hf, "upload") as upload, \
                patch.object(sys, "argv", ["hf_models.py", "upload", "--all"]):
            hf.main()
            upload.assert_not_called()
        (self.run / "dataset_stats.pkl").symlink_to(self.run / "dataset_stats.npz")
        with self.assertRaisesRegex(ValueError, "invalid file"):
            hf.plan(self.root, None)

    @unittest.skipUnless(CommitOperationAdd, "requires huggingface_hub")
    def test_roundtrip_and_no_overwrite(self):
        runs = hf.plan(self.root, None)
        hf.upload(self.api, runs)
        hf.upload(self.api, runs)
        self.assertEqual(self.api.commits, 1)
        hf.download(self.api, self.run.name, self.dest)
        restored = self.dest / self.key
        self.assertEqual((restored / "policy_last.ckpt").read_bytes(), b"data")
        self.assertIn("init_ckpt: ./log/", (restored / "config.yaml").read_text())
        self.assertIn("/home/", (self.run / "config.yaml").read_text())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            hf.download(self.api, self.run.name, self.dest)
        (self.run / "policy_last.ckpt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "different contents"):
            hf.upload(self.api, runs)

    @unittest.skipUnless(CommitOperationAdd, "requires huggingface_hub")
    def test_tactile_inputs_are_required_and_restored(self):
        with (self.run / "config.yaml").open("a") as file:
            file.write("residual_tactile: log/residual_tactile/x\ntactile_empty_pattern: log/x.npz\n")
        with self.assertRaisesRegex(ValueError, "missing"):
            hf.plan(self.root, None)
        names = set().union(*hf.INPUTS.values())
        (self.run / "residual_tactile").mkdir()
        for name in names:
            (self.run / name).write_bytes(name.encode())
        runs = hf.plan(self.root, None)
        self.assertEqual(set(runs[self.key]), hf.REQUIRED | names)
        hf.upload(self.api, runs)
        hf.download(self.api, self.run.name, self.dest)
        self.assertEqual((self.dest / self.key / "residual_tactile/left.pt").read_bytes(), b"residual_tactile/left.pt")

    @unittest.skipUnless(CommitOperationAdd, "requires huggingface_hub")
    def test_private_and_integrity_checks(self):
        runs = hf.plan(self.root, None)
        self.api.private = False
        with self.assertRaisesRegex(ValueError, "private"):
            hf.upload(self.api, runs)
        self.assertFalse(self.api.files)
        self.api.private = True
        hf.upload(self.api, runs)
        self.api.files[self.key + "/policy_best.ckpt"] = b"corrupted"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            hf.download(self.api, self.run.name, self.dest)
        self.assertFalse((self.dest / self.key).exists())

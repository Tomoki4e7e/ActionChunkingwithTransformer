"""Archive robot runs and evaluation results. No network access without --apply."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPO = "Prome4e7e/act-sock-evaluation"
REPORT_TYPES = {".csv", ".xlsx", ".png", ".gif", ".jpg", ".pdf", ".json",
                ".jsonl", ".npz", ".npy", ".txt", ".yaml"}
RUN_FILE = re.compile(r"inference\.csv|run\.json|aac\.jsonl|inputs/\d+\.png")
MANIFEST = "sha256.json"


def inventory(root):
    """Map each remote path to one direct file or a list of files to archive."""
    items = {}
    index = io.StringIO()
    writer = csv.writer(index)
    writer.writerow(["run", "archive", "input_pngs", "inference_bytes", "has_run_json", "has_aac_jsonl"])
    for run in sorted((root / "output/online").iterdir()):
        if not run.is_dir() or run.name.startswith("."):
            continue
        files = sorted(p for p in run.rglob("*") if RUN_FILE.fullmatch(p.relative_to(run).as_posix()))
        inference = run / "inference.csv"
        if inference not in files:
            raise ValueError(f"missing {inference}")
        name = f"online/{run.name}.tar"
        items[name] = files
        writer.writerow([run.name, name, sum(p.suffix == ".png" for p in files),
                         inference.stat().st_size, run / "run.json" in files, run / "aac.jsonl" in files])
    if not items:
        raise ValueError("no robot runs")
    items["evaluation_index.csv"] = index.getvalue().encode()

    data = root / "dataset/online_eval/v4_rgb"
    arrays = ("camera_right.npy", "episode_end.npy", "robot_states.npy", "episodes.csv",
              *(f"camera_right_{k}.packbits.npy" for k in ("foot", "gripper", "robot", "sock")))
    for name in arrays:
        items[f"online_eval/v4_rgb/online/{name}"] = data / "online" / name
    items["online_eval/v4_rgb/sheets.tar"] = sorted((data / "sheets").glob("*.jpg"))

    for entry in sorted((root / "output").iterdir()):
        if entry.name == "online" or entry.name.startswith(("hf_", ".")):
            continue
        if entry.is_file():
            if entry.suffix in REPORT_TYPES:
                items[f"results/{entry.name}"] = entry
            continue
        types = REPORT_TYPES | {".log"} if entry.name in {"regrasp_reach", "right_reach_1211"} else REPORT_TYPES
        files = sorted(p for p in entry.rglob("*") if p.suffix in types
                       and not any(s.startswith(".") for s in p.relative_to(entry).parts))
        if files:
            items[f"results/{entry.name}.tar"] = files

    for prefix in ("online/", "online_eval/", "results/"):
        files = [p for k, v in items.items() if k.startswith(prefix)
                 for p in (v if isinstance(v, list) else [v])]
        for path in files:
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"missing or linked file: {path}")
        print(prefix, len(files), "files,", sum(p.stat().st_size for p in files), "bytes")
    print(f"{len(items)} objects + {MANIFEST} → {REPO}")
    return items


def pack(root, files, dest, *, run_json=None):
    """Stable order and headers keep hashes independent of local ownership and mtime."""
    if not files:
        raise ValueError(f"empty archive {dest}")
    with tarfile.open(dest, "w") as tar:
        for path in files:
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            if path.name == "run.json" and run_json is not None:
                info.size = len(run_json)
                tar.addfile(info, io.BytesIO(run_json))
                continue
            before = path.stat()
            info.size = before.st_size
            with path.open("rb") as stream:
                tar.addfile(info, stream)
            if path.stat().st_mtime_ns != before.st_mtime_ns:
                raise ValueError(f"changed during archiving: {path}")


def private_info(api, revision=None):
    info = api.dataset_info(REPO, revision=revision, files_metadata=True)
    if info.id != REPO or info.private is not True or not info.sha:
        raise ValueError(f"expected private dataset {REPO}")
    return info.sha, {f.rfilename: f for f in info.siblings}


def fingerprint(op):
    size = op.upload_info.size
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with op.as_file() as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": size, "sha256": op.upload_info.sha256.hex(), "git": digest.hexdigest()}


def matches(obj, meta):
    return (obj.size == meta["bytes"] and
            (obj.lfs.sha256 == meta["sha256"] if obj.lfs else obj.blob_id == meta["git"]))


def verify(remote, expected):
    for name, meta in expected.items():
        obj = remote.get(name)
        if obj is None or obj.size != meta["bytes"]:
            raise ValueError(f"missing file or different size: {name}")
        if not matches(obj, meta):
            raise ValueError(f"different content: {name}")


def archived_metadata(api, revision, root, name, files, path, obj):
    """Recover a run descriptor overwritten by a later launch, never measurements."""
    from huggingface_hub import CommitOperationAdd

    descriptor = next((p for p in files if p.name == "run.json"), None)
    if descriptor is None:
        raise ValueError(f"different content: {name}")
    with tempfile.TemporaryDirectory() as tmp:
        saved = api.hf_hub_download(REPO, name, repo_type="dataset", revision=revision, local_dir=tmp)
        with tarfile.open(saved, "r:") as tar:
            try:
                member = tar.getmember(descriptor.relative_to(root).as_posix())
            except KeyError as exc:
                raise ValueError(f"different content: {name} (no archived run.json)") from exc
            if not member.isfile() or member.size > 1_000_000:
                raise ValueError(f"invalid archived metadata: {name}")
            original = tar.extractfile(member).read()
    if original == descriptor.read_bytes():
        raise ValueError(f"different content: {name}")
    # A byte-for-byte match after substituting just run.json proves that all
    # CSVs, images, AAC data, and the set of files are identical.
    pack(root, files, path, run_json=original)
    meta = fingerprint(CommitOperationAdd(path_in_repo=name, path_or_fileobj=path))
    if not matches(obj, meta):
        raise ValueError(f"different content: {name} (measurements changed)")
    print(f"WARNING: {name}: only run.json differs. Keeping the archived run.json.", flush=True)
    return meta


def batches(items):
    batch = {}
    size = 0
    for name, source in items.items():
        if isinstance(source, list):
            n = sum(p.stat().st_size for p in source)
        else:
            n = len(source) if isinstance(source, bytes) else source.stat().st_size
        if batch and (len(batch) >= 80 or size + n > 3_000_000_000):
            yield batch
            batch, size = {}, 0
        batch[name] = source
        size += n
    if batch:
        yield batch


def archive(api, root, items):
    from huggingface_hub import CommitOperationAdd

    expected = {}
    revision, remote = private_info(api)
    missing = {n for n in remote if n.startswith(("online/", "online_eval/", "results/"))} - items.keys()
    if missing:
        raise ValueError(f"local inventory incomplete; missing {len(missing)} paths including {min(missing)}")
    previous = {}
    if MANIFEST in remote:
        with tempfile.TemporaryDirectory() as tmp:
            saved = api.hf_hub_download(REPO, MANIFEST, repo_type="dataset", revision=revision, local_dir=tmp)
            previous = json.loads(Path(saved).read_text())
        verify(remote, previous)

    # Only add immutable runs in batches. Publish all derived files and
    # both indexes in one commit so they always describe the same snapshot.
    runs = {k: v for k, v in items.items() if k.startswith("online/")}
    derived = {k: v for k, v in items.items() if k not in runs}
    groups = [*batches(runs), derived]
    for number, batch in enumerate(groups, 1):
        label = f"{number}/{len(groups)}"
        print(f"Checking {label} ({len(batch)} files)", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            ops = []
            for name, source in batch.items():
                if isinstance(source, list):
                    path = Path(tmp) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pack(root, source, path)
                    source = path
                op = CommitOperationAdd(path_in_repo=name, path_or_fileobj=source)
                expected[name] = fingerprint(op)
                obj = remote.get(name)
                if obj is None:
                    ops.append(op)
                elif not matches(obj, expected[name]):
                    if name in runs:
                        expected[name] = archived_metadata(api, revision, root, name, batch[name], source, obj)
                    elif name in previous:
                        # Only replace a generated file that still matches the
                        # last verified manifest. Its previous version stays in Git.
                        ops.append(op)
                    else:
                        raise ValueError(f"different content outside previous manifest: {name}")
            if batch is derived:
                manifest = json.dumps(expected, sort_keys=True, indent=2).encode()
                op = CommitOperationAdd(path_in_repo=MANIFEST, path_or_fileobj=manifest)
                expected[MANIFEST] = fingerprint(op)
                if MANIFEST not in remote or not matches(remote[MANIFEST], expected[MANIFEST]):
                    ops.append(op)
            if ops:
                head, _ = private_info(api)
                if head != revision:
                    raise ValueError("remote changed during archiving")
                print(f"Uploading batch {label}, {len(ops)} objects, "
                      f"{sum(op.upload_info.size for op in ops)} bytes", flush=True)
                commit = api.create_commit(repo_id=REPO, repo_type="dataset", operations=ops,
                                           parent_commit=revision, commit_message=f"Archive evaluations {label}")
                revision, remote = private_info(api, commit.oid)
                print(f"Committed {label} @ {revision}", flush=True)
            verify(remote, expected)
    revision, remote = private_info(api)
    verify(remote, expected)
    print(f"Verified {len(expected)} objects, {sum(v['bytes'] for v in expected.values())} bytes @ {revision}")
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="add new runs, update derived evaluation files and verify all")
    args = parser.parse_args()
    items = inventory(ROOT)
    if not args.apply:
        print("Local preview only.")
        return
    from huggingface_hub import HfApi
    archive(HfApi(endpoint="https://huggingface.co", token=True), ROOT, items)


if __name__ == "__main__":
    main()

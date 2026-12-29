"""Archive completed sock_v4 runs. Upload is a local preview unless --apply is given."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPO = "Prome4e7e/act-sock-models"
RUN = r"[a-zA-Z0-9_-]+/\d{8}_\d{4}_\d{2}"
EPOCH = r"policy_epoch_\d+_seed_\d+"
REQUIRED = {"config.yaml", "dataset_stats.npz", "policy_best.ckpt", "policy_last.ckpt"}
OPTIONAL = {"dataset_stats.pkl", "depth.json", "start_metrics.csv",
            "modality_split.json", "modality_weight.json", "intent_target.json", "near_shift.json"}
# Files a run cannot be loaded without when its config.yaml has the key (--tactile_empty_pattern, --residual_tactile).
INPUTS = {"tactile_empty_pattern": {"tactile_empty_pattern.npz"},
          "residual_tactile": {"residual_tactile/left.pt", "residual_tactile/right.pt", "residual_tactile/metrics.json"}}
MANIFEST = "metadata.json"


# Token policies of src/train_progress_tokens.py keep their token networks in residual_tactile/ (nets.pt + cached tokens);
# code/ holds the training scripts a run needs that are not part of the repository's standard code.
TOKEN_FILES = {"residual_tactile/nets.pt", "residual_tactile/tokens_train.npz", "residual_tactile/tokens_test.npz",
               "residual_tactile/tokens_eval.npz"}


def allowed(name):
    return name in REQUIRED | OPTIONAL | TOKEN_FILES | {"code/folds.json"} | set().union(*INPUTS.values()) or bool(re.fullmatch(
        rf"{EPOCH}\.ckpt|train_val_[a-zA-Z0-9_]+\.png|code/[a-zA-Z0-9_]+\.(py|sh)", name))


def references(root):
    """Evaluation CSVs omit the log/sock_v4 prefix and .ckpt extension."""
    pattern = re.compile(rf"\b({RUN}/{EPOCH})\b".encode())
    result = set()
    sources = list((root / "output/online").glob("*/run.json"))
    sources.extend(p for p in (root / "output").rglob("*.csv")
                   if "online" not in p.relative_to(root / "output").parts)
    sources.extend((root / "log/sock_v4").glob("*/*/config.yaml"))
    for path in sources:
        if not path.is_symlink():
            result.update(match.decode() + ".ckpt" for match in pattern.findall(path.read_bytes()))
    return result


def plan(root, run_id, all_epochs=False):
    base = root / "log/sock_v4"
    refs = references(root) if not all_epochs else set()
    runs = {}
    for folder in sorted(base.glob("*/*")):
        key = folder.relative_to(base).as_posix()
        if not re.fullmatch(RUN, key) or (run_id and run_id != folder.name):
            continue
        if folder.resolve() != folder:
            raise ValueError(f"symlink in run path: {folder}")
        if not (folder / "policy_best.ckpt").is_file() or not (folder / "policy_last.ckpt").is_file():
            print(f"SKIP {key} (missing best or last)")
            continue
        files = {p.name: p for p in folder.iterdir() if allowed(p.name) and
                 (all_epochs or not p.name.startswith("policy_epoch_") or f"{key}/{p.name}" in refs)}
        config = (folder / "config.yaml").read_text() if (folder / "config.yaml").is_file() else ""
        inputs = set().union(*(names for key_, names in INPUTS.items() if re.search(rf"(?m)^{key_}: (?!null|false)", config)))
        files.update({name: folder / name for name in inputs if (folder / name).exists()})
        needed = REQUIRED | inputs | {Path(ref).name for ref in refs if ref.startswith(key + "/")}
        if missing := needed - files.keys():
            raise ValueError(f"{key}: missing {sorted(missing)}")
        for p in files.values():
            if p.is_symlink() or not p.is_file() or not p.stat().st_size:
                raise ValueError(f"invalid file: {p}")
        runs[f"sock_v4/{key}"] = files
    if not runs or (run_id and len(runs) != 1):
        raise ValueError("no completed run or ambiguous run ID")
    return runs


def summary(runs, verbose):
    total = weights = 0
    for key, files in runs.items():
        size = sum(p.stat().st_size for p in files.values())
        total += size
        weights += sum(p.suffix == ".ckpt" for p in files.values())
        print(f"{size / 1e9:6.3f} GB  {key}")
        if verbose:
            print("  " + ", ".join(sorted(files)))
    print(f"{len(runs)} runs, {weights} checkpoints, {total / 1e9:.3f} GB → {REPO}")


def portable_config(path):
    # Keep the original YAML formatting and anchors. Do not expose the home directory.
    data = re.sub(rb"(?m)^init_ckpt: /[^\n]+/log/(sock_v4/[^\n]+)$",
                  rb"init_ckpt: ./log/\1", path.read_bytes())
    if b"/home/" in data:
        raise ValueError(f"unhandled local path in {path}")
    return data


def private_info(api, revision=None):
    info = api.model_info(REPO, revision=revision, files_metadata=True)
    if info.id != REPO or info.private is not True or not info.sha:
        raise ValueError(f"expected private model repository {REPO}")
    return info


def upload(api, runs):
    from huggingface_hub import CommitOperationAdd

    for key, files in runs.items():
        operations = []
        digests = {}
        for name, path in sorted(files.items()):
            source = portable_config(path) if name == "config.yaml" else str(path)
            op = CommitOperationAdd(path_in_repo=f"{key}/{name}", path_or_fileobj=source)
            operations.append(op)
            digests[name] = op.upload_info.sha256.hex()
        manifest = json.dumps({"run": key, "sha256": digests}, indent=2, sort_keys=True).encode()
        operations.append(CommitOperationAdd(path_in_repo=f"{key}/{MANIFEST}", path_or_fileobj=manifest))
        info = private_info(api)
        existing = {f.rfilename for f in info.siblings if f.rfilename.startswith(key + "/")}
        if existing:
            if existing == {op.path_in_repo for op in operations}:
                remote = api.hf_hub_download(REPO, f"{key}/{MANIFEST}", revision=info.sha)
                if Path(remote).read_bytes() == manifest:
                    print(f"SKIP {key} (same manifest)")
                    continue
            raise ValueError(f"remote run already exists with different contents: {key}")
        commit = api.create_commit(repo_id=REPO, operations=operations, parent_commit=info.sha,
                                   commit_message=f"Archive {key}")
        print(f"Uploaded {key} @ {commit.oid}")


def verify(folder, key):
    metadata = json.loads((folder / MANIFEST).read_text())
    hashes = metadata["sha256"]
    if metadata["run"] != key or not REQUIRED.issubset(hashes):
        raise ValueError(f"incomplete or mismatched metadata: {key}")
    for name, expected in hashes.items():
        if not allowed(name):
            raise ValueError(f"unexpected file: {name}")
        digest = hashlib.sha256()
        with (folder / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    return set(hashes)


def download(api, run_id, dest, revision=None):
    info = private_info(api, revision)
    keys = [f.rfilename.rsplit("/", 1)[0] for f in info.siblings
            if re.fullmatch(rf"sock_v4/{RUN}/metadata\.json", f.rfilename)
            and f.rfilename.split("/")[2] == run_id]
    if len(keys) != 1:
        raise ValueError("no archived run or ambiguous run ID")
    key = keys[0]
    folder = dest.resolve() / key
    if folder.exists() or folder.resolve() != folder or folder.is_symlink():
        raise ValueError(f"refusing to overwrite or follow symlink: {folder}")
    names = {f.rfilename[len(key)+1:] for f in info.siblings if f.rfilename.startswith(key + "/")}
    if any(not allowed(n) for n in names - {MANIFEST}):
        raise ValueError(f"unexpected remote files: {key}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        for name in sorted(names):
            api.hf_hub_download(REPO, f"{key}/{name}", revision=info.sha, local_dir=tmp)
        stage = Path(tmp) / key
        if verify(stage, key) != names - {MANIFEST}:
            raise ValueError("manifest does not match remote files")
        stage.rename(folder)
    print(f"SHA-256 OK: {folder} @ {info.sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("upload")
    which = up.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", metavar="YYYYMMDD_HHMM_SS")
    which.add_argument("--all", action="store_true", help="all completed sock_v4 runs")
    up.add_argument("--all-epochs", action="store_true", help="include all intermediate weights")
    up.add_argument("--files", action="store_true", help="show selected filenames")
    up.add_argument("--apply", action="store_true", help="actually upload the selected files")
    down = commands.add_parser("download")
    down.add_argument("--run", required=True)
    down.add_argument("--dest", type=Path, required=True, help="destination equivalent to log/")
    down.add_argument("--revision", help="Hub commit or tag (default: main)")
    args = parser.parse_args()
    if args.command == "upload":
        runs = plan(ROOT, args.run, args.all_epochs)
        summary(runs, args.files)
        if not args.apply:
            print("Preview only. No network access or upload.")
            return
    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://huggingface.co", token=True)
    if args.command == "upload":
        upload(api, runs)
    else:
        download(api, args.run, args.dest, args.revision)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))

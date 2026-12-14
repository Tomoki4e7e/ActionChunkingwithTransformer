"""Save and restore the preprocessed sock_v4 RGB dataset on the private Hub."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


REPO = "Prome4e7e/act-sock-datasets"
NAME = "sock_regrasping_dataset_v4_rgb"
SOURCE = Path(__file__).resolve().parents[1] / "dataset/prepro_data" / NAME
SPLITS = ("train", "test", "eval")
ARRAYS = ("camera_right.npy", "robot_states.npy", "episode_end.npy", "episodes.csv",
          "camera_right_sock.packbits.npy", "camera_right_foot.packbits.npy",
          "camera_right_robot.packbits.npy", "camera_right_gripper.packbits.npy")
FILES = ("dataset.json", "scene_shift_fit.npz") + tuple(
    f"{split}/{name}" for split in SPLITS for name in ARRAYS)
MANIFEST = "sha256.json"


def inventory(folder):
    paths = {name: folder / name for name in FILES}
    for path in paths.values():
        if path.resolve() != path or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing, empty or linked file: {path}")
    splits = json.loads(paths["dataset.json"].read_text())["splits"]
    for split in SPLITS:
        print(split, splits[split])
    size = sum(p.stat().st_size for p in paths.values())
    print(f"{len(paths)} files, {size / 1e9:.3f} GB → {REPO}/{NAME}")
    return paths


def private_info(api, revision=None):
    info = api.dataset_info(REPO, revision=revision, files_metadata=True)
    if info.id != REPO or info.private is not True or not info.sha:
        raise ValueError(f"expected private dataset {REPO}")
    return info


def remote_files(info):
    prefix = NAME + "/"
    return {f.rfilename[len(prefix):]: f for f in info.siblings if f.rfilename.startswith(prefix)}


def check_remote(info, operations):
    remote = remote_files(info)
    if set(remote) != set(operations):
        raise ValueError("remote and local file lists differ")
    for name, op in operations.items():
        f = remote[name]
        if f.size != op.upload_info.size:
            raise ValueError(f"size mismatch: {name}")
        if f.lfs is not None:
            matches = f.lfs.sha256 == op.upload_info.sha256.hex()
        else:
            # Small files are Git blobs. The object ID includes a header.
            digest = hashlib.sha1(f"blob {f.size}\0".encode())
            with op.as_file() as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            matches = digest.hexdigest() == f.blob_id
        if not matches:
            raise ValueError(f"remote hash mismatch: {name}")
    print(f"Verified {len(remote)} remote files @ {info.sha}")


def archive(api, paths, apply):
    from huggingface_hub import CommitOperationAdd

    ops = {name: CommitOperationAdd(path_in_repo=f"{NAME}/{name}", path_or_fileobj=str(path))
           for name, path in paths.items()}
    hashes = {name: op.upload_info.sha256.hex() for name, op in ops.items()}
    ops[MANIFEST] = CommitOperationAdd(path_in_repo=f"{NAME}/{MANIFEST}",
                                      path_or_fileobj=json.dumps(hashes, sort_keys=True, indent=2).encode())
    info = private_info(api)
    if apply and not remote_files(info):
        print(f"Uploading to private dataset {info.id} ...", flush=True)
        commit = api.create_commit(repo_id=REPO, repo_type="dataset", operations=list(ops.values()),
                                   parent_commit=info.sha, commit_message=f"Archive {NAME} and SHA-256 hashes")
        print(f"Uploaded @ {commit.oid}", flush=True)
        info = private_info(api, commit.oid)
    check_remote(info, ops)
    return info.sha


def restore(api, dest, revision=None, split=None):
    info = private_info(api, revision)
    if set(remote_files(info)) != set(FILES) | {MANIFEST}:
        raise ValueError("unexpected remote file list")
    dest = dest.resolve()
    target = dest / NAME
    if target.exists() or target.is_symlink():
        raise ValueError(f"refusing to overwrite {target}")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        def fetch(name):
            return Path(api.hf_hub_download(REPO, f"{NAME}/{name}", repo_type="dataset",
                                            revision=info.sha, local_dir=tmp))

        hashes = json.loads(fetch(MANIFEST).read_text())
        if set(hashes) != set(FILES):
            raise ValueError("invalid manifest")
        for name in FILES:
            if split and "/" in name and not name.startswith(split + "/"):
                continue
            digest = hashlib.sha256()
            with fetch(name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != hashes[name]:
                raise ValueError(f"SHA-256 mismatch: {name}")
            print(f"OK {name}")
        (Path(tmp) / NAME).rename(target)
    print(f"Restored {split or 'all splits'} to {target} @ {info.sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    up = cmd.add_parser("upload")
    up.add_argument("--apply", action="store_true", help="send files (default: local preview)")
    cmd.add_parser("verify", help="compare local files with the private Hub")
    down = cmd.add_parser("download")
    down.add_argument("--dest", type=Path, required=True, help="parent directory for the dataset")
    down.add_argument("--revision", help="Hub commit or tag")
    down.add_argument("--split", choices=SPLITS, help="restore only one split plus shared files")
    args = parser.parse_args()
    if args.command != "download":
        paths = inventory(SOURCE)
        if args.command == "upload" and not args.apply:
            print(*paths, sep="\n")
            print("Local preview only.")
            return
    from huggingface_hub import HfApi
    api = HfApi(endpoint="https://huggingface.co", token=True)
    if args.command == "download":
        restore(api, args.dest, args.revision, args.split)
    else:
        archive(api, paths, args.command == "upload")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))

"""Download the four public corpora without modifying existing training data."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "data" / "public_raw"
sys.path.insert(0, str(PROJECT / ".cache" / "dataset_download_tools"))
import gdown


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def log(message):
    print(f"[{stamp()}] {message}", flush=True)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def http_download(url, target, expected_size=None, expected_sha256=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (expected_size is None or target.stat().st_size == expected_size):
        info = fingerprint(target)
        if expected_sha256 is None or info["sha256"] == expected_sha256:
            return info
    partial = target.with_name(target.name + ".partial")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            stream.write(chunk)
            info = fingerprint(partial)
            if expected_size is not None and info["bytes"] != expected_size:
                raise ValueError(f"Size mismatch for {target.name}")
            if expected_sha256 is not None and info["sha256"] != expected_sha256:
                raise ValueError(f"SHA256 mismatch for {target.name}")
            os.replace(partial, target)
            info["path"] = target.relative_to(ROOT).as_posix()
            log(f"Saved {info['path']} ({info['bytes']:,} bytes)")
            return info
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def fetch_json(url):
    response = requests.get(url, timeout=(20, 45))
    response.raise_for_status()
    return response.json()


def validate_json(path):
    if path.suffix == ".jsonl":
        rows = 0
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    json.loads(line)
                    rows += 1
        return rows
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    return len(data) if isinstance(data, (list, dict)) else None


def hf_dataset(name, repo, license_name):
    metadata = fetch_json(f"https://huggingface.co/api/datasets/{repo}")
    revision = metadata["sha"]
    files = fetch_json(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}?recursive=true")
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"status": "complete", "source": f"https://huggingface.co/datasets/{repo}",
              "revision": revision, "license_as_declared": license_name, "files": []}
    for item in files:
        if item["type"] != "file":
            continue
        relative = Path(item["path"])
        target = (folder / relative).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise ValueError("Unexpected repository path")
        lfs_sha = (item.get("lfs") or {}).get("oid")
        info = http_download(
            f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{item['path']}?download=true",
            target, expected_size=item["size"], expected_sha256=lfs_sha)
        if target.suffix in {".json", ".jsonl"}:
            info["records"] = validate_json(target)
        result["files"].append(info)
    return result


def csds():
    folder = ROOT / "csds"
    folder.mkdir(parents=True, exist_ok=True)
    result = {"status": "complete", "source": "https://github.com/xiaolinAndy/CSDS",
              "download_source": "https://drive.google.com/drive/folders/1IrpEUTR2ZanN0ZKmKcbaXjruTAD9JLkF",
              "license_as_declared": "not explicitly stated in the inspected upstream README",
              "files": []}
    for filename, remote in [("README.upstream.md", "README.md"),
                             ("dataset_introduction.md", "utils/dataset_introduction.md")]:
        result["files"].append(http_download(
            f"https://raw.githubusercontent.com/xiaolinAndy/CSDS/main/{remote}", folder / filename))
    items = gdown.download_folder(id="1IrpEUTR2ZanN0ZKmKcbaXjruTAD9JLkF",
                                 output=str(folder), skip_download=True, quiet=True,
                                 use_cookies=False, timeout=(20, 60))
    for item in items:
        target = Path(item.local_path).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise ValueError("Unexpected Drive path")
        gdown.download(id=item.id, output=str(target), quiet=True, use_cookies=False,
                       resume=True, timeout=(20, 90), retries=2)
        info = fingerprint(target)
        info["drive_file_id"] = item.id
        info["records"] = validate_json(target)
        result["files"].append(info)
        log(f"Saved {info['path']} ({info['records']:,} records)")
    return result


def ecd():
    folder = ROOT / "ecd"
    folder.mkdir(parents=True, exist_ok=True)
    readme = http_download("https://raw.githubusercontent.com/cooelf/DeepUtteranceAggregation/master/README.md",
                           folder / "README.upstream.md")
    target = folder / "E-commerce dataset.zip"
    last_report = [0.0]

    def progress(current, total):
        if time.monotonic() - last_report[0] >= 15:
            last_report[0] = time.monotonic()
            log(f"ECD downloaded {current / 2**20:.1f} MiB"
                + (f" / {total / 2**20:.1f} MiB" if total else ""))

    gdown.download(id="154J-neBo20ABtSmJDvm7DK0eTuieAuvw", output=str(target),
                   quiet=True, use_cookies=False, resume=True, timeout=(20, 90),
                   retries=2, progress=progress)
    return {"status": "complete", "source": "https://github.com/cooelf/DeepUtteranceAggregation",
            "download_source": "https://drive.google.com/file/d/154J-neBo20ABtSmJDvm7DK0eTuieAuvw/view",
            "license_as_declared": "not explicitly stated in the inspected upstream README",
            "files": [readme, fingerprint(target)]}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "created_at": stamp(), "datasets": {}}
    jobs = {"csds": csds, "ecd": ecd,
            "finrag_grpo": lambda: hf_dataset("finrag_grpo", "SamWang0405/FinRAG-GRPO", "MIT"),
            "dpo_en_zh_20k": lambda: hf_dataset("dpo_en_zh_20k", "llamafactory/DPO-En-Zh-20k", "Apache-2.0")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fn): name for name, fn in jobs.items()}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                manifest["datasets"][name] = future.result()
                log(f"COMPLETE: {name}")
            except Exception as exc:
                manifest["datasets"][name] = {"status": "failed", "error": str(exc)}
                log(f"FAILED: {name}: {exc}")
            manifest["updated_at"] = stamp()
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Manifest: {manifest_path}")
    if any(item["status"] != "complete" for item in manifest["datasets"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

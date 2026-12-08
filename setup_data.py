"""Download and verify the external files needed to reproduce the texture experiments."""

import argparse
import hashlib
import http.client
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
TEXTURES = ("carpet", "grid", "leather", "tile", "wood")
DATASET_URL = (
    "https://huggingface.co/datasets/foersben/mvtec-ad/resolve/"
    "c75b39616f84db43677bcc8228caaafaf5096d7f/"
)
WEIGHTS_URL = "https://download.pytorch.org/models/"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        temp = None
        try:
            with urlopen(url, timeout=90) as response:
                digest = hashlib.sha256()
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as out:
                    temp = Path(out.name)
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
                        digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {target.name}")
            temp.replace(target)
            return
        except (URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as exc:
            delay = 2 ** attempt
            if isinstance(exc, HTTPError):
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                retry_after = exc.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
            if attempt == 3:
                raise
            time.sleep(delay)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", choices=TEXTURES, nargs="+", default=TEXTURES,
                        help="Textures to prepare (default: all five). Both feature networks are included.")
    parser.add_argument("--check", action="store_true", help="Verify existing files offline.")
    args = parser.parse_args()

    missing = []
    count = 0
    for line in (ROOT / "data_checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        target = ROOT / "data" / name
        if name.startswith("mvtec/"):
            _, category, _ = name.split("/", 2)
            if category not in args.categories:
                continue
            url = DATASET_URL + name.removeprefix("mvtec/")
        else:
            url = WEIGHTS_URL + name
        count += 1
        if not target.is_file() or checksum(target) != expected:
            missing.append((url, target, expected))

    if missing and args.check:
        for _, path, _ in missing[:10]:
            print(f"Missing or invalid: {path.relative_to(ROOT)}", file=sys.stderr)
        parser.exit(1, f"{len(missing)} of {count} files need repair. Rerun without --check.\n")
    if missing:
        print(f"Downloading {len(missing)} missing or invalid files...", flush=True)
        pool = ThreadPoolExecutor(max_workers=6)
        try:
            jobs = {pool.submit(download, *item): item[1] for item in missing}
            for done, job in enumerate(as_completed(jobs), 1):
                try:
                    job.result()
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    parser.exit(1, f"Could not download {jobs[job].name}: {exc}. "
                                    "Rerun the command to continue.\n")
                if done % 100 == 0 or done == len(jobs):
                    print(f"{done}/{len(jobs)} downloaded and verified", flush=True)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    print(f"Ready: {count} verified files for {', '.join(dict.fromkeys(args.categories))}.")


if __name__ == "__main__":
    main()

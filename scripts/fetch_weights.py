"""Resume a pinned Hugging Face asset by HTTP range on Windows."""

import argparse
import hashlib
import msvcrt
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SIZE = 1_503_300_328
SHA256 = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
URL = f"https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{REVISION}/model.safetensors?download=true"
BLOCK = 8 * 1024 * 1024
CONTENT_RANGE = re.compile(rb"^content-range: bytes (\d+)-(\d+)/(\d+)\s*$", re.I | re.M)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_range(directory, offset, end):
    part = directory / f"{offset}.part"
    response = directory / f"{offset}.response"
    headers = directory / f"{offset}.headers"
    for _ in range(16):
        so_far = part.stat().st_size if part.exists() else 0
        start = offset + so_far
        if start == end + 1:
            return part
        if start > end:
            raise ValueError(f"saved range {offset} has an unexpected size")
        response.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        subprocess.run(
            ["curl.exe", "--ipv4", "--http1.1", "--fail", "--silent", "--show-error", "--location",
             "--connect-timeout", "12", "--max-time", "90", "--range", f"{start}-{end}",
             "--dump-header", str(headers), "--output", str(response), f"{URL}&part={offset}"],
            capture_output=True, check=False,
        )
        matches = CONTENT_RANGE.findall(headers.read_bytes()) if headers.exists() else []
        if matches and tuple(map(int, matches[-1])) == (start, end, SIZE) and response.exists():
            received = response.stat().st_size
            if 0 < received <= end - start + 1:
                with part.open("ab") as output, response.open("rb") as incoming:
                    shutil.copyfileobj(incoming, output)
        response.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
    if part.exists() and part.stat().st_size == end - offset + 1:
        return part
    raise RuntimeError(f"range {offset}-{end} incomplete after retries. Re-run to resume the saved parts.")


def fetch(root, workers):
    destination = root / "assets" / "Qwen3-0.6B" / "model.safetensors"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != SIZE or sha256(destination) != SHA256:
            raise ValueError("the existing model.safetensors does not match the pinned asset")
        return destination

    directory = root / "cache" / f"qwen3-ranges-{REVISION[:12]}"
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "download.lock"
    with lock.open("a+b") as guard:
        guard.seek(0)
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as failure:
            raise RuntimeError("another range downloader is running for this project") from failure
        if destination.exists():
            if sha256(destination) != SHA256:
                raise ValueError("the existing model.safetensors does not match the pinned asset")
            return destination
        ranges = [(offset, min(SIZE, offset + BLOCK) - 1) for offset in range(0, SIZE, BLOCK)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(fetch_range, directory, start, end) for start, end in ranges]
            pending = directory / "joined.part"
            with pending.open("wb") as output:
                for index, task in enumerate(tasks, 1):
                    with task.result().open("rb") as part:
                        shutil.copyfileobj(part, output)
                    if index % 8 == 0 or index == len(tasks):
                        print(f"Joined {index}/{len(tasks)} verified HTTP ranges", flush=True)
        if pending.stat().st_size != SIZE or sha256(pending) != SHA256:
            raise ValueError("reconstructed weights failed the pinned SHA-256 check")
        pending.rename(destination)
        return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 48:
        parser.error("--workers must be in the range 1 through 48")
    print(fetch(args.root, args.workers))


if __name__ == "__main__":
    main()

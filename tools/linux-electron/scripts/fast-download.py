"""Multi-threaded chunked downloader for the largest FlowHMR model weights.

Uses HTTP Range to split a file into N parts downloaded in parallel, which is
several times faster than the stdlib single-stream downloader for ModelScope
and hf-mirror. Writes to the same `.part` path the official downloader uses, so
`tools/windows/download_models.py` will detect and skip finished files.

Usage:
  .venv/bin/python scripts/fast-download.py <url> <relative-target> <size> <sha256> [chunks]
"""
import hashlib
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = ROOT / "models"
CHUNK = 8 * 1024 * 1024


def resolve(url: str) -> tuple[str, dict]:
    """Follow redirects once to get the final CDN URL and its headers."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.geturl(), dict(r.headers)


def fetch_range(url: str, start: int, end: int, dest: Path, index: int, errors: list):
    """Download bytes [start, end] into dest at the right offset, retrying on timeout."""
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"}
    proxy = os.environ.get("https_proxy") or os.environ.get("http_proxy")
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy, "http": proxy}))
              if proxy and "modelscope.cn" not in url and "hf-mirror.com" not in url
              else urllib.request.build_opener())
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=300) as r, dest.open("r+b") as f:
                f.seek(start)
                while True:
                    buf = r.read(CHUNK)
                    if not buf:
                        break
                    f.write(buf)
            return  # success
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(2 * (attempt + 1))  # backoff 2s, 4s, 6s
    errors.append(f"chunk {index} [{start}-{end}]: {last_err}")


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    url, relative, expect_size, expect_sha = sys.argv[1:5]
    n_chunks = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    size, expect_sha = int(expect_size), expect_sha.lower()

    dest = MODEL_ROOT / relative
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    resume = "--resume" in sys.argv

    if dest.exists() and dest.stat().st_size == size:
        print(f"Already present: {relative}", flush=True)
        return

    # In resume mode, detect which chunk ranges are entirely within allocated
    # (non-hole) regions and skip them; only re-download sparse/incomplete chunks.
    skip_chunks: set[int] = set()
    if resume and part.exists():
        import ctypes
        # SEEK_DATA/SEEK_HOLE let us find written regions of a sparse file.
        fd = os.open(part, os.O_RDONLY)
        data_ranges = []
        try:
            pos = 0
            while pos < part.stat().st_size:
                try:
                    start = os.lseek(fd, pos, os.SEEK_DATA)
                except OSError:
                    break
                try:
                    end = os.lseek(fd, start, os.SEEK_HOLE)
                except OSError:
                    end = part.stat().st_size
                data_ranges.append((start, end))
                pos = end
        finally:
            os.close(fd)
        # A chunk is complete only if the whole [start,end] lies inside one data range.
        total = part.stat().st_size
        span = total // n_chunks
        for i in range(n_chunks):
            cs = i * span
            ce = (i + 1) * span - 1 if i < n_chunks - 1 else total - 1
            if any(ds <= cs and de > ce for ds, de in data_ranges):
                skip_chunks.add(i)
        print(f"Resume: {len(skip_chunks)}/{n_chunks} chunks already present, "
              f"re-downloading {n_chunks - len(skip_chunks)}", flush=True)

    final_url, headers = resolve(url)
    remote_size = int(headers.get("Content-Length", size))
    total = remote_size if remote_size > 1000 else size
    print(f"Downloading {relative}: {total/1e9:.2f} GB in {n_chunks} chunks from {final_url[:80]}...", flush=True)

    if resume and part.exists():
        # Keep existing data; only ensure the file is at full logical size.
        with part.open("r+b") as f:
            if f.seek(0, os.SEEK_END) < total:
                f.truncate(total)
    else:
        with part.open("wb") as f:
            f.truncate(total)

    span = total // n_chunks
    ranges = [(i * span, (i + 1) * span - 1 if i < n_chunks - 1 else total - 1) for i in range(n_chunks)]
    errors, threads = [], []
    t0 = time.time()
    for i, (s, e) in enumerate(ranges):
        if i in skip_chunks:
            continue
        t = threading.Thread(target=fetch_range, args=(final_url, s, e, part, i, errors), daemon=True)
        t.start()
        threads.append(t)
        # Stagger slightly to avoid hammering the server all at once.
        time.sleep(0.05)
    for t in threads:
        t.join()

    if errors:
        print("Errors:", *errors[:5], sep="\n  ", flush=True)
        sys.exit(1)

    # Verify size + SHA-256.
    h = hashlib.sha256()
    with part.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    got = h.hexdigest()
    if part.stat().st_size != size:
        print(f"Size mismatch: {part.stat().st_size} != {size}", flush=True)
        sys.exit(1)
    if got != expect_sha:
        print(f"SHA-256 mismatch: {got} != {expect_sha}", flush=True)
        sys.exit(1)
    part.replace(dest)
    print(f"Saved: {relative} ({size/1e9:.2f} GB) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

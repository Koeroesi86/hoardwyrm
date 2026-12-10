#!/usr/bin/env python3
"""Download the per-language parquet shards of bigcode/the-stack-dedup (roadmap step 2), with a bandwidth limit.

    python scripts/data-download.py --list                 # show files and sizes, download nothing
    python scripts/data-download.py                        # all languages, 2 MB/s
    python scripts/data-download.py --languages rust --limit-mb-per-s 10
    python scripts/data-download.py --limit-mb-per-s 0     # unlimited

Needs `hf auth login` (the dataset is gated). Resumable: partial files (`*.part`) continue where they stopped, finished files are
skipped, and every finished file is checked against the SHA-256 the Hub publishes. SIGTERM/SIGINT stop cleanly (the idle runner can
drive this script too). Output: data/raw-stack/<language>/*.parquet and data/raw-stack/manifest.json (revision, files, sizes).

Writes only under data/raw-stack/. The token is sent to huggingface.co only, never to the CDN the redirect points at.
"""

import argparse
import hashlib
import json
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, get_token

REPO = "bigcode/the-stack-dedup"
# language name used by the project -> folder in the dataset; add a language by adding an entry
STACK_FOLDERS = {"typescript": "typescript", "python": "python", "rust": "rust", "go": "go"}
# file types every project has; data-filter.py spreads them over the languages (GENERAL_FOLDERS)
STACK_FOLDERS |= {name: name for name in ("markdown", "shell", "sql", "yaml", "dockerfile")}
DEFAULT_LIMIT_MB_PER_S = 2.0
CHUNK_BYTES = 1 << 20
MAX_REDIRECTS = 8
RETRIES = 6
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw-stack"
HUB_HOST = "huggingface.co"

stopRequested = False


@dataclass(frozen=True)
class RemoteFile:
    language: str
    path: str
    size: int
    sha256: str


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


opener = urllib.request.build_opener(NoRedirect)


def requestStop(signum: int, frame: object) -> None:
    global stopRequested
    stopRequested = True
    print(f"\nsignal {signum}: stopping after the current chunk (partial files are kept)", file=sys.stderr)


def formatBytes(count: float) -> str:
    return f"{count / 1e9:.2f} GB" if count >= 1e9 else f"{count / 1e6:.1f} MB"


def listRemoteFiles(api: HfApi, languages: list[str]) -> tuple[str, list[RemoteFile]]:
    info = api.dataset_info(REPO, files_metadata=True)
    prefixes = {f"data/{STACK_FOLDERS[language]}/": language for language in languages}
    files = [
        RemoteFile(prefixes[prefix], sibling.rfilename, sibling.size or 0, sibling.lfs.sha256 if sibling.lfs else "")
        for sibling in info.siblings
        for prefix in prefixes
        if sibling.rfilename.startswith(prefix)
    ]
    return info.sha or "unknown", sorted(files, key=lambda file: file.path)


def localPath(file: RemoteFile) -> Path:
    return OUTPUT_DIR / file.language / Path(file.path).name


def sha256Of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def openStream(url: str, token: str, offset: int):
    """Open the file, following redirects by hand so the token only goes to the Hub."""
    for _ in range(MAX_REDIRECTS):
        host = urllib.parse.urlparse(url).hostname or ""
        headers = {"User-Agent": "hoardwyrm-data-download"}
        headers |= {"Authorization": f"Bearer {token}"} if host == HUB_HOST else {}
        headers |= {"Range": f"bytes={offset}-"} if offset else {}
        try:
            return opener.open(urllib.request.Request(url, headers=headers), timeout=60)
        except urllib.error.HTTPError as error:
            location = error.headers.get("Location")
            if error.code not in (301, 302, 303, 307, 308) or not location:
                raise
            url = urllib.parse.urljoin(url, location)
    raise RuntimeError("too many redirects")


class Throttle:
    """Keeps the average speed of one download under limitBytesPerS (0 = unlimited)."""

    def __init__(self, limitBytesPerS: float) -> None:
        self.limit = limitBytesPerS
        self.start = time.monotonic()
        self.sent = 0

    def after(self, count: int) -> None:
        self.sent += count
        if not self.limit:
            return
        ahead = self.sent / self.limit - (time.monotonic() - self.start)
        if ahead > 0:
            time.sleep(ahead)


def pump(response, handle, throttle: Throttle, label: str, offset: int, total: int) -> int:
    written = offset
    lastReport = time.monotonic()
    while not stopRequested:
        block = response.read(CHUNK_BYTES)
        if not block:
            break
        handle.write(block)
        written += len(block)
        throttle.after(len(block))
        if time.monotonic() - lastReport > 30:
            print(f"  {label}: {formatBytes(written)} of {formatBytes(total)} ({100 * written / total:.0f}%)", flush=True)
            lastReport = time.monotonic()
    return written


def downloadOnce(file: RemoteFile, token: str, limitBytesPerS: float) -> None:
    final, part = localPath(file), localPath(file).with_name(localPath(file).name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    offset = part.stat().st_size if part.exists() else 0
    offset = 0 if offset > file.size else offset
    url = f"https://{HUB_HOST}/datasets/{REPO}/resolve/main/{file.path}"
    with openStream(url, token, offset) as response, part.open("ab" if offset else "wb") as handle:
        written = pump(response, handle, Throttle(limitBytesPerS), Path(file.path).name, offset, file.size)
    if stopRequested:
        return
    if written != file.size:
        raise OSError(f"{file.path}: got {written} bytes, expected {file.size}")
    if file.sha256 and sha256Of(part) != file.sha256:
        part.unlink()
        raise OSError(f"{file.path}: checksum mismatch, partial file removed")
    part.rename(final)


def download(file: RemoteFile, token: str, limitBytesPerS: float) -> None:
    for attempt in range(1, RETRIES + 1):
        try:
            return downloadOnce(file, token, limitBytesPerS)
        except (OSError, urllib.error.URLError) as error:
            print(f"  attempt {attempt}/{RETRIES} failed: {error}", file=sys.stderr)
            if attempt < RETRIES:
                time.sleep(min(60, 5 * attempt))
    raise SystemExit(f"giving up on {file.path}; run the script again to resume")


def isComplete(file: RemoteFile) -> bool:
    path = localPath(file)
    return path.exists() and path.stat().st_size == file.size


def writeManifest(revision: str, files: list[RemoteFile], limit: float) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "repo": REPO,
                "revision": revision,
                "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "limitMbPerS": limit,
                "files": [{"language": f.language, "path": f.path, "size": f.size, "sha256": f.sha256, "done": isComplete(f)} for f in files],
            },
            indent=2,
        )
    )


def printPlan(files: list[RemoteFile], limit: float) -> None:
    totals = {language: sum(f.size for f in files if f.language == language) for language in sorted({f.language for f in files})}
    todo = sum(f.size - (localPath(f).stat().st_size if isComplete(f) else 0) for f in files)
    print(f"{REPO}: {len(files)} files, {formatBytes(sum(totals.values()))} " + ", ".join(f"{k} {formatBytes(v)}" for k, v in totals.items()))
    print(f"left to download: {formatBytes(todo)}" + (f", about {todo / (limit * 1e6) / 3600:.1f} h at {limit} MB/s" if limit else ", unlimited speed"))


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", choices=sorted(STACK_FOLDERS), default=sorted(STACK_FOLDERS))
    parser.add_argument("--limit-mb-per-s", dest="limitMbPerS", type=float, default=DEFAULT_LIMIT_MB_PER_S, help="0 = unlimited (default 2)")
    parser.add_argument("--max-files", dest="maxFiles", type=int, default=0, help="download at most this many files per run (0 = all), for trying it out")
    parser.add_argument("--list", action="store_true", help="show the plan and exit")
    parser.add_argument("--verify", action="store_true", help="also re-hash finished files against the published SHA-256")
    return parser.parse_args()


def verifyFinished(files: list[RemoteFile]) -> None:
    bad = [f.path for f in files if isComplete(f) and f.sha256 and sha256Of(localPath(f)) != f.sha256]
    print(f"verified {sum(isComplete(f) for f in files)} files, bad: {bad or 'none'}")
    raise SystemExit(1 if bad else 0)


def main() -> None:
    args = parseArgs()
    token = get_token()
    if not token:
        sys.exit("no Hugging Face token: run `hf auth login` (the dataset is gated)")
    revision, files = listRemoteFiles(HfApi(token=token), args.languages)
    if not files:
        sys.exit("no files found for these languages")
    printPlan(files, args.limitMbPerS)
    if args.list:
        return
    if args.verify:
        verifyFinished(files)
    signal.signal(signal.SIGTERM, requestStop)
    signal.signal(signal.SIGINT, requestStop)
    writeManifest(revision, files, args.limitMbPerS)
    pending = [f for f in files if not isComplete(f)][: args.maxFiles or None]
    for index, file in enumerate(pending, 1):
        if stopRequested:
            break
        print(f"[{index}/{len(pending)}] {file.path} ({formatBytes(file.size)})", flush=True)
        download(file, token, args.limitMbPerS * 1e6)
    writeManifest(revision, files, args.limitMbPerS)
    print("stopped early, run again to resume" if stopRequested else "all files downloaded and verified")
    sys.exit(75 if stopRequested else 0)


if __name__ == "__main__":
    main()

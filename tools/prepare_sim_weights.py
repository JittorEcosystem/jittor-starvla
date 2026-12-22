"""Preview, download or verify one pinned StarVLA simulation checkpoint.

Preview is offline and never creates files. --directory denotes the root of
the selected model repository, preserving nested run paths. --base selects only
its associated backbone. No checkpoint is deserialized or executed here.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import sys
import time
import urllib.error
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request


ROOT = Path(__file__).resolve().parents[1] / "configs"
CHUNK = 4 * 1024 * 1024
SHA = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
SOURCES = {
    "huggingface": ("https://huggingface.co", ""),
    "modelscope": ("https://www.modelscope.cn", "/models"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def safe_relative(value):
    parts = value.split("/")
    if any(not NAME.fullmatch(p) or p.endswith(".") or PureWindowsPath(p).is_reserved()
           for p in parts):
        raise ValueError(f"Unsafe manifest path: {value!r}")
    return value


def local_root(directory):
    root = Path(directory)
    if (not root.is_absolute() or root == root.parent or ".." in root.parts
            or str(directory).startswith(("//", "\\\\")) or str(root.drive).startswith("\\\\")):
        raise ValueError("Choose an absolute local directory, without '..', a URL, a share or a filesystem root")
    return root


def check_path(path, directory=False):
    """Reject symlinks, Windows junctions, special files and hard-linked partials."""
    for candidate in (*reversed(path.parents), path):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Refusing a linked path: {candidate}")
        if candidate != path or directory:
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"Expected a directory: {candidate}")
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Expected a regular, unshared file: {candidate}")


def origin(value):
    u = urlsplit(value)
    if (u.scheme != "https" or not u.hostname or u.username is not None or u.password is not None
            or u.query or u.fragment or u.path not in ("", "/") or "\\" in value
            or any(c.isspace() for c in value) or u.port == 0):
        raise ValueError("Use an HTTPS endpoint without credentials, path, query or fragment")
    return f"https://{u.netloc}"


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        if u.scheme != "https" or not u.hostname or u.username is not None:
            raise ValueError("Expected an HTTPS redirect without credentials")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def select(args, db, catalog):
    if (db["schema_version"] != 1 or db["upstream_commit"] != catalog["upstream_commit"]
            or set(db["benches"]) != {b["name"] for b in catalog["benches"]}):
        raise ValueError("Checkpoint inventory does not match the benchmark catalog")
    bench = db["benches"][args.benchmark]
    if bench["status"] == "manual" and not bench["checkpoints"]:
        raise ValueError(f"{args.benchmark} requires a full Lambda0 directory. "
                         f"See docs/lambda-sim.md and {bench['sources'][-1]}")
    matches = [c for c in bench["checkpoints"] if c["variant"] == args.variant]
    if len(matches) != 1:
        names = ", ".join(c["variant"] for c in bench["checkpoints"])
        raise ValueError(f"Select one exact --variant for {args.benchmark}: {names}")
    checkpoint = matches[0]
    blockers = []
    if bench["status"] != "listed" or checkpoint["status"] != "candidate":
        blockers.append(f"Not eligible for automatic use: {bench['status']}/{checkpoint['status']}")
    plans = {p["name"] for b in catalog["benches"] if b["name"] == args.benchmark for p in b["plans"]}
    if not checkpoint["plans"] or not set(checkpoint["plans"]) <= plans:
        blockers.append("No confirmed plan for this checkpoint")
    if args.plan is not None and args.plan not in checkpoint["plans"]:
        raise ValueError(f"{args.variant} does not cover plan {args.plan}")
    if checkpoint.get("support_prefixes"):
        blockers.append("Extra directories need manual review: " + ", ".join(checkpoint["support_prefixes"]))
    model = checkpoint
    if args.base:
        key = checkpoint["base_model"]
        if key not in db["base_models"] or db["base_models"][key]["repo_id"] != key:
            raise ValueError("No separately registered backbone for this variant")
        model = db["base_models"][key]
    repo = safe_relative(model["repo_id"])
    if repo.count("/") != 1 or not re.fullmatch(r"[a-f0-9]{40}", model["revision"]):
        raise ValueError("Expected a pinned model repository")
    if model["gated"] is not False:
        blockers.append("Gated repository")
    if not model["weights"] or not model["support_files"]:
        raise ValueError("Missing weights or support file inventory")
    extra = {}
    if args.checksums:
        extra = read(args.checksums)
        if not isinstance(extra, dict):
            raise ValueError("--checksums requires a JSON object mapping paths to SHA-256 digests")
    files = []
    seen = set()
    selected_weights = [] if args.assets_only else model["weights"]
    for item in model["support_files"] + selected_weights:
        name = safe_relative(item["path"])
        if name.casefold() in seen or type(item["size_bytes"]) is not int or item["size_bytes"] < 1:
            raise ValueError(f"Duplicate path or invalid size: {name}")
        seen.add(name.casefold())
        digest = item["sha256"]
        if name in extra:
            supplied = extra.pop(name)
            if digest is not None and supplied != digest:
                raise ValueError(f"Cannot replace the pinned digest for {name}")
            digest = supplied
        if digest is None:
            blockers.append(f"No trusted SHA-256 for {name} (supply --checksums)")
        elif not isinstance(digest, str) or not SHA.fullmatch(digest):
            raise ValueError(f"Invalid digest for {name}")
        files.append(dict(item, sha256=digest))
    if extra:
        raise ValueError("Checksum file contains unlisted paths")
    return bench, checkpoint, model, files, blockers


def verify(path, item):
    check_path(path)
    if path.stat().st_size != item["size_bytes"]:
        raise ValueError(f"Wrong size: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(CHUNK), b""):
            h.update(data)
    if h.hexdigest() != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def fetch_piece(opener, url, part, total, timeout):
    """Append one valid byte range, or restart safely if Range is ignored."""
    check_path(part)
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "Jittor-starVLA/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with opener.open(Request(url, headers=headers), timeout=timeout) as response:
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Encoded downloads cannot be resumed by byte offset")
        if response.status == 206:
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not m:
                raise ValueError("Missing or malformed Content-Range")
            start, end, size = map(int, m.groups())
            if start != offset or end < start or end >= total or size != total:
                raise ValueError("Unexpected partial response range or total size")
            stop = end + 1
        elif response.status == 200:
            offset, stop = 0, total
        else:
            raise ValueError(f"Unexpected download response {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != stop - offset:
            raise ValueError("Content-Length disagrees with the manifest or requested range")
        check_path(part)
        with part.open("ab" if offset else "wb") as stream:
            if stream.tell() != offset:
                raise ValueError("Partial file changed during request")
            while stream.tell() < stop:
                data = response.read(min(CHUNK, stop - stream.tell()))
                if not data:
                    raise EOFError("Early end of response")
                stream.write(data)
            if response.read(1):
                raise ValueError("Response longer than advertised")
    return stop


def staging(path, item):
    return path.with_name(path.name + "." + item["sha256"][:16] + ".part")


def download(path, item, url, opener, retries, timeout):
    check_path(path)
    if path.exists():
        verify(path, item)
        return
    part = staging(path, item)
    check_path(part)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = item["size_bytes"]
    pos = part.stat().st_size if part.exists() else 0
    if pos > total:
        raise ValueError(f"Oversized partial file: {part}")
    failures = 0
    while True:
        try:
            while pos < total:
                pos = fetch_piece(opener, url, part, total, timeout)
            break
        except (OSError, EOFError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if failures >= retries:
                raise
            failures += 1
            print(f"Retry {failures}/{retries} for {item['path']} ({type(exc).__name__})", file=sys.stderr)
            time.sleep(min(2 ** (failures-1), 15))
            check_path(part)
            pos = part.stat().st_size if part.exists() else 0
    verify(part, item)
    check_path(path)
    # Publish only verified files, never replacing an existing destination.
    os.link(part, path)
    part.unlink()


def main(argv=None):
    db = read(ROOT / "models.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=list(db["benches"]))
    parser.add_argument("--variant", required=True, help="Exact case-sensitive name from models.json")
    parser.add_argument("--plan", help="Also require this named evaluation plan")
    parser.add_argument("--base", action="store_true", help="Select the backbone instead of the policy")
    parser.add_argument("--assets-only", action="store_true",
                        help="With --base, fetch only configs and processor files for full policy checkpoints")
    parser.add_argument("--directory", help="Absolute local model directory, required for --verify or --download")
    parser.add_argument("--endpoint", help="Override the selected host with an HTTPS mirror of the same provider")
    parser.add_argument("--checksums", type=Path, help='Trusted supplemental JSON, e.g. {"tokenizer.json":"<sha256>"}')
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=60, help="Socket timeout in seconds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Validate existing files offline without changing them")
    mode.add_argument("--download", action="store_true", help="Fetch missing files and verify every SHA-256")
    args = parser.parse_args(argv)
    if args.assets_only and not args.base:
        parser.error("--assets-only requires --base")
    active = args.verify or args.download
    if active and not args.directory:
        parser.error("--directory is required for verification and download")
    if not 0 <= args.retries <= 10 or not 1 <= args.timeout <= 3600:
        parser.error("Use --retries 0..10 and --timeout 1..3600")
    destination = local_root(args.directory) if args.directory else None
    bench, ckpt, model, files, blockers = select(args, db, read(ROOT / "catalog.json"))
    source = model.get("source", "huggingface")
    if source not in SOURCES:
        raise ValueError(f"Unknown model provider: {source}")
    default, prefix = SOURCES[source]
    endpoint = origin(default if args.endpoint is None else args.endpoint)
    url = f"{endpoint}{prefix}/{model['repo_id']}/resolve/{model['revision']}/"
    print(f"{args.benchmark}/{args.variant}  {ckpt['framework']}  plans={','.join(ckpt['plans'])}")
    print(f"Source {url}")
    print(f"Backbone {ckpt['base_model']}   selected={'base' if args.base else 'policy'}")
    for note in bench["notes"] + ckpt["notes"]:
        print(note)
    for item in files:
        print(f"{item['size_bytes']:>12}  {item['sha256'] or 'UNPINNED'}  {item['path']}")
    print(f"{len(files)} files, {sum(f['size_bytes'] for f in files):,} bytes")
    if destination:
        print(f"Directory {destination}")
        check_path(destination, directory=True)
        for item in files:
            check_path(destination / item["path"])
    for reason in blockers:
        print("BLOCKED", reason)
    if not active:
        print("PREVIEW only. No files written or requests made.")
        return
    if blockers:
        raise ValueError("Selection requires review before automated use")
    opener = build_opener(SecureRedirect()) if args.download else None
    for item in files:
        path = destination / item["path"]
        print("Checking", item["path"], flush=True)
        if args.download:
            download(path, item, url + item["path"], opener, args.retries, args.timeout)
        else:
            verify(path, item)
    print(f"VERIFIED {len(files)} files by size and SHA-256. No model execution performed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, KeyError, http.client.HTTPException) as error:
        sys.exit(f"Weight preparation stopped: {error}")

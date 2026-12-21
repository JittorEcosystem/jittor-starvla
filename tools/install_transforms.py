"""Install only the Python PyTorch3D transforms that StarVLA imports."""
import argparse
import base64
import hashlib
from importlib import metadata
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile


URL = ("https://files.pythonhosted.org/packages/b0/35/"
       "2b0bde76d3a0bf19ed24977863cb418eb7ecd28707ec10f06f66bf3f08c9/"
       "pipablepytorch3d-0.7.6.tar.gz")
SHA256 = "1c9596c29f31ffa1acb867dd0c480eda77946958d9f5101c1dc96ad0db8e1cf5"
NAME = "starvla-pytorch3d-transforms"
VERSION = "0.7.6"
STEM = NAME.replace("-", "_") + "-" + VERSION
WHEEL = STEM + "-py3-none-any.whl"
INFO = STEM + ".dist-info"
LICENSES = ("LICENSE", "LICENSE-3RD-PARTY")


def build_wheel(blob):
    """Build a pure-Python wheel in memory. Do not execute the upstream setup.py."""
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError(f"Unexpected source archive. Expected SHA256 {SHA256}")
    files = {}
    prefix = f"pipablepytorch3d-{VERSION}/"
    with tarfile.open(fileobj=BytesIO(blob), mode="r:gz") as source:
        for entry in source:
            if not entry.isfile() or not entry.name.startswith(prefix):
                continue
            name = entry.name[len(prefix):]
            if name in LICENSES:
                name = f"{INFO}/licenses/{name}"
            elif name != "pytorch3d/__init__.py" and not (
                name.startswith(("pytorch3d/common/", "pytorch3d/transforms/")) and name.endswith(".py")
            ):
                continue
            files[name] = source.extractfile(entry).read()
    required = {"pytorch3d/__init__.py", "pytorch3d/common/__init__.py", "pytorch3d/transforms/__init__.py"}
    required.update(f"{INFO}/licenses/{license_file}" for license_file in LICENSES)
    if not required.issubset(files):
        raise ValueError(f"Missing sources or licenses: {sorted(required - files.keys())}")

    # This subset must not satisfy a dependency on either full PyTorch3D distribution.
    files[f"{INFO}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: {NAME}\nVersion: {VERSION}\n"
        "Summary: Pure Python PyTorch3D transforms and common utilities for StarVLA\n"
        "License-File: LICENSE\nLicense-File: LICENSE-3RD-PARTY\n"
        f"Project-URL: Source, {URL}\n\n"
        "The host application supplies the torch API via PyTorch or Jittor.\n"
    ).encode()
    files[f"{INFO}/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: StarVLA\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    out = BytesIO()
    records = []
    with zipfile.ZipFile(out, "w") as wheel:
        for name, data in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            records.append(f"{name},sha256={digest},{len(data)}\n")
            wheel.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
        index = f"{INFO}/RECORD"
        wheel.writestr(zipfile.ZipInfo(index), "".join(records) + f"{index},,\n")
    return out.getvalue()


def _installed(name):
    try:
        return metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local pipablepytorch3d-0.7.6.tar.gz for offline installation")
    parser.add_argument("--replace-legacy", action="store_true",
                        help="Replace the old pipablepytorch3d 0.7.6 package in the project venv")
    parser.add_argument("--dry-run", action="store_true", help="Preview without network access or file writes")
    args = parser.parse_args(argv)
    print(f"Source: {args.archive or URL}\nSHA256: {SHA256}\nWheel: {WHEEL}", flush=True)
    if args.dry_run:
        return
    if sys.prefix == sys.base_prefix:
        parser.error("Use the Python executable from the project's virtual environment")
    if _installed("pytorch3d") is not None:
        parser.error("A full pytorch3d distribution already owns this namespace. Use a separate environment.")
    old = _installed("pipablepytorch3d")
    if old is not None:
        if not args.replace_legacy or old.version != VERSION:
            parser.error("Use --replace-legacy for pipablepytorch3d 0.7.6 or choose a separate environment")
        if not Path(old.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve()):
            parser.error("Cannot replace pipablepytorch3d outside the current virtual environment")

    if args.archive is not None:
        blob = args.archive.expanduser().read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            blob = response.read()
    wheel = build_wheel(blob)
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    with tempfile.TemporaryDirectory(prefix="starvla-transforms-") as directory:
        path = Path(directory) / WHEEL
        path.write_bytes(wheel)
        if old is not None:
            subprocess.run([*pip, "uninstall", "-y", "pipablepytorch3d"], check=True)
        subprocess.run([*pip, "install", "--no-index", "--no-deps", "--force-reinstall", path], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Transforms installation failed: {exc}")

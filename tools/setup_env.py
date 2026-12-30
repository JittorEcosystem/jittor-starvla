"""Prepare an isolated Linux environment for a StarVLA model backend."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
JITTOR_REV = "5825968f1e669d9dcedac25c77790b415d5fb1dd"
JITTOR_URL = "https://github.com/Jittor/jittor.git"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("pytorch", "jittor"))
    parser.add_argument("--compat-only", action="store_true", help="Isolate original CPU tests from the StarVLA plugin")
    parser.add_argument("--train", action="store_true", help="Separate Qwen3.5 training environment")
    parser.add_argument("--transforms-archive", type=Path,
                        help="Use a local pipablepytorch3d-0.7.6.tar.gz instead of downloading it")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without installing or writing")
    args = parser.parse_args(argv)
    if args.compat_only and (args.backend != "jittor" or args.train):
        parser.error("--compat-only requires jittor without --train")
    if not args.dry_run and (not sys.platform.startswith("linux") or sys.version_info[:2] != (3, 10)):
        parser.error("Use Linux and CPython 3.10. Set STARVLA_PYTHON to the Python 3.10 executable.")

    profile = "jittor-compat" if args.compat_only else args.backend + ("-train" if args.train else "")
    venv = ROOT / (".venv-" + profile)
    python = venv / "bin" / "python"
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_TARGET", "PIP_USER", "PIP_PREFIX"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", DS_BUILD_OPS="0", PIP_DISABLE_PIP_VERSION_CHECK="1")

    def run(*cmd):
        print("+", shlex.join(map(str, cmd)), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, cwd=ROOT, env=env)

    if env.get("STARVLA_DIR"):
        env["STARVLA_DIR"] = str(Path(env["STARVLA_DIR"]).expanduser().resolve())
    run(sys.executable, "-B", "tools/checkout.py")

    if not venv.exists():
        run(sys.executable, "-m", "venv", venv)
    elif not args.dry_run and (not (venv / "pyvenv.cfg").is_file() or not python.is_file()):
        parser.error(f"Cannot use {venv} as a Linux virtual environment. No files were removed.")
    env.update(VIRTUAL_ENV=str(venv), PATH=str(venv / "bin") + os.pathsep + env["PATH"])
    run(python, "-c", "import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 10)")

    def install(*packages):
        run(python, "-m", "pip", "install", *packages)

    jt = args.backend == "jittor"
    if jt:
        # A previous manual install should not silently shadow the torch shim.
        check = (
            "from importlib.metadata import distributions; "
            "names = {d.metadata['Name'].lower().replace('_', '-') for d in distributions()}; "
            "bad = names.intersection({'torch', 'torchvision', 'torchaudio'}); "
            "assert not bad, f'Native distributions in Jittor venv: {bad}'"
        )
        if args.compat_only:
            check += "; assert not names & {'starvla', 'jittor-starvla'}, 'Use a fresh plugin-free environment'"
        run(python, "-c", check)
        if env.get("JITTOR_SOURCE"):
            src = Path(env["JITTOR_SOURCE"]).expanduser().resolve()
        else:
            src = venv / "src" / "jittor"
            if not src.exists():
                run("git", "init", "--quiet", src)
            if not (src / "compat" / "pyproject.toml").is_file() and (args.dry_run or (src / ".git").exists()):
                run("git", "-C", src, "fetch", "--depth=1", JITTOR_URL, JITTOR_REV)
                run("git", "-C", src, "checkout", "--detach", JITTOR_REV)
        if not args.dry_run:
            if not (src / "compat" / "pyproject.toml").is_file():
                parser.error(f"Missing Jittor compat sources at {src}")
            head = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
            if head != JITTOR_REV:
                parser.error(f"Expected Jittor {JITTOR_REV} at {src}, got {head}.")

            if subprocess.run(["git", "-C", src, "diff", "--quiet", "HEAD", "--"]).returncode:
                parser.error(f"Cannot use a modified Jittor source checkout: {src}")
    install("pip==25.2", "setuptools==80.9.0", "wheel==0.45.1", "packaging==25.0")
    constraints = ["-c", "requirements/no-native-torch.txt"] if jt else []
    req = "requirements/train.txt" if args.train else "requirements/inference.txt"
    install(*constraints, "-r", req)
    if not jt:
        install("--index-url", "https://download.pytorch.org/whl/cu124", "torch==2.6.0", "torchvision==0.21.0")
    # Build the DeepSpeed Python distribution before activating the editable shim.
    install(*(["--no-deps"] if jt else []), "-r", "requirements/frontends.txt")
    transforms = ["tools/install_transforms.py", "--replace-legacy"]
    if args.transforms_archive is not None:
        transforms.extend(["--archive", args.transforms_archive.expanduser().absolute()])
    run(python, *transforms)
    if jt:
        install(*constraints, "astunparse", "cloudpickle>=2.2")
        install(*constraints, "--no-build-isolation", "--config-settings", "editable_mode=compat",
                "-e", src, "-e", src / "compat")
        if not args.compat_only:
            upstream = Path(env.get("STARVLA_DIR") or ROOT / ".sources" / "starVLA")
            install("--no-build-isolation", "--no-deps", "-e", upstream)
            install("--no-build-isolation", "--no-deps", "-e", ROOT)
        run(python, "-c", check + "; assert {'jittor', 'jittor-compat'} <= names")
    else:
        run(python, "-m", "pip", "check")
    print(("Preview only. " if args.dry_run else "Environment ready. ") + f"Activate with: source {venv.name}/bin/activate")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Setup failed (exit {exc.returncode}). Resolve the error above and retry.")

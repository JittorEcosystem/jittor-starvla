"""Launch the pinned OpenLambda policy service or check its CPU protocol locally."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from jittor_starvla import _pins, openlambda
from tools import checkout, run_upstream_tests as upstream

HUMANO_SERVER = Path("examples/simBenchmarks/HUMANO/eval_files/serve_lambda0.py")
SIMPLE_SERVER = {
    "inference/server.py": "1188e8408a074936f44d5a0f98fcf675c67b016460dbb06ba9018b060529b641",
    "inference/rtc.py": "c6f77ad247fa3b4a9760f6db4772af1bf332956094688c31df7b45914d40df1f",
}
SIMPLE_SCRIPT = "b070fab7553dab411ffa36a3784ab0de7be62ee5"  # Git blob in OpenLambda 7f76469


def _options(benchmark, argv):
    if benchmark not in ("SIMPLE", "HUMANO"):
        raise ValueError(f"Unknown OpenLambda benchmark: {benchmark}")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device", default="cuda" if benchmark == "SIMPLE" else "cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    flags = list(argv)
    if benchmark == "SIMPLE":
        parser.add_argument("--default-embodiment-id", type=int)
        parser.add_argument("--default-action-space-id", type=int)
        parser.add_argument("--rtc-training-max-delay")
        parser.add_argument("--rtc-allow-extrapolation", action="store_true")
    args, _ = parser.parse_known_args(flags)
    if not args.host.strip() or (args.port is not None and not 1 <= args.port <= 65535):
        raise ValueError("Provide a nonempty host and a port in 1..65535")
    if benchmark == "SIMPLE":
        if args.rtc_training_max_delay is not None or args.rtc_allow_extrapolation:
            raise ValueError("The SIMPLE evaluation protocol requires RTC disabled")
        if args.default_action_space_id not in (None, 3):
            raise ValueError("SIMPLE requires action space 3")
        if args.default_action_space_id is None:
            flags += ["--default-action-space-id", "3"]
        if args.default_embodiment_id is None:
            flags += ["--default-embodiment-id", "7"]
        if args.port is None:
            flags += ["--port", "8000"]
    return args.device, flags


def _aligned_flags(benchmark, backend, device, flags):
    """Consume the opt-in flag in the worker, keeping upstream options intact."""
    if "--aligned-cuda" not in flags:
        return False, flags
    if flags.count("--aligned-cuda") != 1 or backend != "jittor" or device not in ("cuda", "cuda:0"):
        raise ValueError("--aligned-cuda requires a dedicated Jittor CUDA worker")
    cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cli.add_argument("--dtype")
    cli.add_argument("--inference-steps", type=int)
    cli.add_argument("--model")
    cli.add_argument("--suite")
    cli.add_argument("--dataset")
    cli.add_argument("--default-embodiment-id", type=int)
    opts, _ = cli.parse_known_args(flags)
    if opts.dtype != "bfloat16" or opts.inference_steps != 10:
        raise ValueError("--aligned-cuda requires --dtype bfloat16 --inference-steps 10")
    if benchmark == "SIMPLE":
        if not opts.model or Path(opts.model).name != "xmove_pick" or opts.default_embodiment_id != 7:
            raise ValueError("SIMPLE alignment requires xmove_pick and embodiment 7")
    elif opts.suite != "basic" or opts.dataset != "humano_basic__G1WholebodyGroundBoxPickTeleop":
        raise ValueError("HUMANO alignment requires the basic G1WholebodyGroundBoxPickTeleop dataset")
    return True, [flag for flag in flags if flag != "--aligned-cuda"]


def _python(backend):
    explicit = os.getenv("LAMBDA0_PYTHON")
    if explicit:
        # A venv's bin/python may be a symlink to the system Python. Preserve
        # that path both for managed HUMANO launches and manual SIMPLE runs.
        selected = Path(explicit).expanduser().absolute()
        return None if selected == Path(sys.executable).absolute() else selected
    venv = ROOT / f".venv-{backend}-openlambda"
    if sys.platform.startswith("linux") and (venv / "pyvenv.cfg").is_file() and Path(sys.prefix).resolve() != venv.resolve():
        return venv / "bin/python"
    return None


def _bootstrap(benchmark, backend, source, runtime, device):
    """Keep StarVLA, the model package, and the simulator client in separate environments."""
    _pins.check_source(source)
    openlambda.check_files(source, openlambda.STAR_FILES)
    openlambda.check_dependencies(backend)
    os.environ.update(STARVLA_DIR=str(source), STARVLA_DISABLE_DEEPSPEED="1",
                      STARVLA_USE_DEEPSPEED="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", USE_TORCH_XLA="0")
    os.environ.pop("DEBUG", None)
    sys.path.insert(0, str(source))
    if device == "cpu":
        os.environ.update(JT_USE_CUDA="0", CUDA_VISIBLE_DEVICES="")
        jt = None
        if backend == "jittor":
            from jittor_starvla import cpu_rand

            _pins.check_runtime()
            import jittor as jt
            from jittor.compat import shim

            upstream.framework_revision(jt, _pins.JITTOR_COMMIT)
            upstream.framework_revision(shim, _pins.JITTOR_COMMIT)
            runtime.mkdir(exist_ok=True, parents=True)
            os.environ["JITTOR_TORCH_RUNTIME_ROOT"] = str(runtime)
            site = shim.activate(project_root=source, runtime_root=runtime, inference=False)
            sys.path.insert(0, str(site["shim_site"]))
            cpu_rand.install()
        import torch

        upstream.verify_backend(backend, torch, jt)
    else:
        from jittor_starvla.sim_eval.backend import activate

        jt, torch = activate(SimpleNamespace(backend=backend, runtime=runtime, star=source))
        if device != "auto" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in the selected OpenLambda environment. Set --device cpu --dtype float32.")
    import lambda0

    folder = Path(lambda0.__file__).resolve().parent
    openlambda.check_files(folder, openlambda.LAMBDA_FILES)
    if benchmark == "SIMPLE":
        openlambda.check_files(folder, SIMPLE_SERVER)
    if backend == "jittor":
        from tools import lambda_attention, lambda_projection

        lambda_projection.install()
        lambda_attention.install()
    return jt, torch


def _serve(benchmark, source, flags):
    if benchmark == "SIMPLE" and not os.getenv("OPENLAMBDA_ROOT"):
        from lambda0.inference import server

        return server.main(flags)
    if benchmark == "SIMPLE":
        script = Path(os.environ["OPENLAMBDA_ROOT"]).expanduser().resolve() / "scripts/serve.py"
        data = script.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != SIMPLE_SCRIPT:
            raise ValueError(f"Expected scripts/serve.py from OpenLambda {openlambda.REVISION}")
    else:
        script = source / HUMANO_SERVER
        if os.getenv("HUMANO_ROOT"):
            sys.path.insert(1, str(Path(os.environ["HUMANO_ROOT"]).expanduser().resolve() / "src"))
    with patch.object(sys, "argv", [str(script), *flags]):
        return runpy.run_path(str(script), run_name="__main__")


def launch(benchmark, backend, source, argv, dry_run=False, runtime=None, *, probe=False):
    """Pass the original server options through, preserving all caller-relative paths."""
    if backend not in ("pytorch", "jittor"):
        raise ValueError("A model backend is required")
    if probe and argv:
        raise ValueError("--probe takes no upstream flags")
    device, flags = _options(benchmark, argv)
    if probe:
        device, flags = "cpu", []
    aligned, upstream_flags = _aligned_flags(benchmark, backend, device, flags)
    source = Path(source).expanduser().resolve()
    runtime = Path(runtime or ROOT / ".runtime" / "lambda-server" / benchmark / backend).expanduser().resolve()
    python = _python(backend)
    if dry_run:
        plan = dict(benchmark=benchmark, backend=backend, source=str(source), runtime=str(runtime),
                    device=device, python=str(python or sys.executable), arguments=upstream_flags, probe=probe)
        if aligned:
            plan["aligned_cuda"] = True
        print(json.dumps(plan, ensure_ascii=False))
        return
    if python is not None:
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env.update(VIRTUAL_ENV=str(python.parent.parent), PYTHONNOUSERSITE="1",
                   PATH=str(python.parent) + os.pathsep + env.get("PATH", ""))
        options = [str(python), str(Path(__file__).resolve()), benchmark, "--backend", backend,
                   "--source", str(source), "--runtime", str(runtime)]
        os.execve(python, options + (["--probe"] if probe else ["--", *flags]), env)
    checkout.validate(source)
    jt, torch = _bootstrap(benchmark, backend, source, runtime, device)
    if probe:
        return _probe(benchmark, backend, jt, torch)
    if aligned:
        from jittor_starvla.lambda_cuda import profile

        with profile(benchmark, jt, torch):
            return _serve(benchmark, source, upstream_flags)
    return _serve(benchmark, source, upstream_flags)


def _simple_probe(fixture, model, bundle, torch):
    """Exercise the original FastAPI endpoints in-process using the upstream text fixture."""
    from lambda0.inference import server

    sample = fixture.example(3)
    processor = fixture.ProcessorFixture()

    def process(**kwargs):
        # The stock text-only processor fixture returns None for the two vision
        # inputs. The server calls .to(device) on every processor output.
        kwargs["language_instruction"] = [kwargs["language_instruction"]]
        kwargs["images"] = [kwargs["images"]]
        data = processor(**kwargs)
        return {key: value if value is not None else SimpleNamespace(to=lambda **kw: None)
                for key, value in data.items()}

    normalizer = server.DatasetNormalizer(bundle / "stats/simple_fixture.json")
    app = server.build_app(model, process, torch.device("cpu"), normalizer=normalizer,
                           default_embodiment_id=7, default_action_space_id=3,
                           inference_steps=2, inference_seed=0)
    routes = {route.path: route.endpoint for route in app.routes}
    if routes["/health"]()["status"] != "ok":
        raise RuntimeError("SIMPLE health check failed")
    encode = server.encode_numpy_envelope
    result = routes["/act"]({
        "image": {server.SIMPLE_IMAGE_KEY: encode(sample["image"][0])},
        "state": {server.SIMPLE_STATE_KEY: encode(sample["state"])},
        "instruction": sample["lang"],
        "history": {"session_id": "cpu-probe", "step_index": 0},
    })
    if result.status_code != 200:
        raise RuntimeError(f"SIMPLE action request failed: {result.body!r}")
    return server.decode_numpy_envelope(json.loads(result.body)["action"])


def _humano_probe(fixture, model, bundle):
    from examples.modelExtensions.OpenLambda import lambda0_bridge
    from examples.simBenchmarks.HUMANO.eval_files import serve_lambda0 as humano

    sample = fixture.example(5)
    checkpoint = bundle.parent / "native"
    checkpoint.mkdir()
    bundle.rename(checkpoint / "data_bundle")
    with patch.object(lambda0_bridge, "load_native", return_value=(model, fixture.ProcessorFixture())):
        policy = humano.HumanoLambda0Policy(checkpoint, dataset="humano_fixture", device="cpu",
                                            dtype="float32", inference_steps=2)
    state = {}
    offset = 0
    for name, width in humano.STATE_PARTS:
        state[name] = sample["state"][offset:offset + width]
        offset += width
    policy.reset()
    return policy.predict({"state": state, "image": {"ego_view": sample["image"][0]},
                           "instruction": sample["lang"], "inference_seed": 9})


def _probe(benchmark, backend, jt, torch):
    import numpy as np
    from examples.modelExtensions.OpenLambda import test_lambda0 as fixture

    before = int(jt.core.backend_fallback_count()) if jt is not None else 0
    simple = benchmark == "SIMPLE"
    with tempfile.TemporaryDirectory() as work, closing(fixture.tiny_policy.__wrapped__()) as models:
        model = next(models).eval()
        bundle = fixture.bundle.__wrapped__(Path(work), SimpleNamespace(param=3 if simple else 5))
        actions = _simple_probe(fixture, model, bundle, torch) if simple else _humano_probe(fixture, model, bundle)
        if actions.shape != ((50, 36) if simple else (40, 78)) or not np.isfinite(actions).all():
            raise RuntimeError(f"Invalid {benchmark} action chunk: {actions.shape}")
    delta = int(jt.core.backend_fallback_count()) - before if jt is not None else None
    if delta:
        raise RuntimeError(f"Unexpected Jittor backend fallbacks: {delta}")
    print(json.dumps(dict(benchmark=benchmark, backend=backend, scope="tiny-cpu-in-process",
                          shape=list(actions.shape), finite=True, fallback_delta=delta)))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("benchmark", choices=("SIMPLE", "HUMANO"))
    cli.add_argument("--backend", choices=("pytorch", "jittor"), required=True)
    cli.add_argument("--source", type=Path, default=checkout.location())
    cli.add_argument("--runtime", type=Path)
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--probe", action="store_true", help="Run the real tiny CPU policy on upstream test fixtures")
    raw = list(sys.argv[1:] if argv is None else argv)
    pos = raw.index("--") if "--" in raw else len(raw)
    args = cli.parse_args(raw[:pos])
    return launch(args.benchmark, args.backend, args.source, raw[pos + 1:], args.dry_run, args.runtime, probe=args.probe)


if __name__ == "__main__":
    main()

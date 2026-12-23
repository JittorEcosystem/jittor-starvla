"""Select one pinned StarVLA simulation entry point. Run client and server separately.

  python tools/run_sim_benchmark.py --list
  python tools/run_sim_benchmark.py --check
  python run.py sim LIBERO --role server --backend jittor --oft-vlm models/Qwen3-VL-4B-Instruct -- --ckpt_path /abs/policy.pt --use_bf16
  python tools/run_sim_benchmark.py MetaWorld --role client -- --args.port 10095 --args.episodes-per-task 10

  python run.py sim Robotwin --role server --backend jittor --checkpoint /abs/model.pt --vlm /abs/Qwen3-VL-4B-Instruct -- --port 5694

  python run.py sim SIMPLE --role client --dry-run -- --task xmove_pick --level level-0 --data-root /path/to/level-0 --output /path/to/new-output
  python run.py sim HUMANO --role client --backend jittor --dry-run -- basic id

Options after -- belong to the selected server or evaluator, including --help.
Use the simulator's Python for the client and the model environment for the server.
Select a client backend only for HUMANO managed runs or LIBERO-plus in-process.
Without an explicit --port, the server uses the corresponding client port.
The launcher does not execute the upstream shell scripts or install dependencies.
"""
import argparse
import ast
from contextlib import contextmanager, ExitStack
import json
import logging
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import checkout
else:
    import checkout
CATALOG = ROOT / "configs" / "catalog.json"
DEFAULT_STAR = checkout.location()
PATH_KEYS = ("clients", "evaluators", "launchers", "servers", "server_launchers", "sources")
VARIANTS = {"LIBERO": "openpi", "LIBERO-plus": "in-process", "HUMANO": "gr00t"}
HUMANOIDS = {"SIMPLE", "HUMANO"}
CLIENT_ADAPTERS = {"LIBERO-plus", "calvin", "Robocasa_365"}
# These defaults match the Python evaluators. Shell wrappers can specify other ports.
SERVER_PORTS = {"MetaWorld": 10095, "calvin": 8000, "Robocasa_tabletop": 5678,
                "Robocasa_365": 5678, "DOMINO": 5694, "Robotwin": 5694, "EvoDexBench": 10101}


def catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    by_name = {b["name"]: b for b in data["benches"]}
    if data["schema_version"] != 1 or len(by_name) != len(data["benches"]):
        raise ValueError(f"Invalid catalog version or duplicate names in {CATALOG}")
    return data, by_name


def local_file(star, relative):
    file = (star / relative).resolve()
    if star not in file.parents or not file.is_file():
        raise FileNotFoundError(f"Missing file in the StarVLA checkout: {relative}")
    return file


def verify_files(star, benches):
    paths = {p for b in benches for key in PATH_KEYS for p in b[key] if not p.startswith("https://")}
    for rel in sorted(paths):
        path = local_file(star, rel)
        if path.suffix == ".py":
            ast.parse(path.read_bytes(), filename=str(path))
    for b in benches:
        for plan in b["plans"]:
            if plan["episodes"] != plan["tasks"] * plan["episodes_per_task"] * plan["repetitions"]:
                raise ValueError(f"Inconsistent episode count in {b['name']}/{plan['name']}")
    return len(paths)


def describe(b):
    def entry(key):
        return Path(b[key][0]).name if b[key] else "external"
    name = b["name"]
    variant = f" (+ {VARIANTS[name]})" if name in VARIANTS else ""
    print(f"{name:20} server={entry('servers'):27} client={entry('evaluators')}{variant}")
    if b.get("external_entries"):
        print("  External: " + ", ".join(b["external_entries"]))


def select_entry(b, role, variant):
    if variant != "default" and VARIANTS.get(b["name"]) != variant:
        raise ValueError(f"{variant} is not available for {b['name']}")
    if variant == "in-process" and role != "client":
        raise ValueError("LIBERO-plus in-process runs the policy inside the client. Use --role client.")
    entries = b["servers" if role == "server" else "evaluators"]
    if not entries:
        external = ", ".join(b.get("external_entries", []))
        raise ValueError(f"{b['name']} {role} is external. See {external}. Dependencies: "
                         + ", ".join(b["dependencies"]))
    if variant == "default":
        return entries[0]
    if variant == "gr00t":
        return entries[1]
    suffix = "/openpi/" if variant == "openpi" else "/parallel_eval/"
    matches = [p for p in entries if suffix in p]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous route for {b['name']} {variant} {role}")
    return matches[0]


def has_flag(argv, name):
    return any(s == name or s.startswith(name + "=") for s in argv)


@contextmanager
def server_vision(benchmark, jt):
    """Expose the Jittor torchvision facade before Transformers caches its availability."""
    if jt is None or benchmark not in {"MetaWorld", "VLN-CE"}:
        yield
        return
    from jittor_starvla.oft.processor import vision_support

    with vision_support():
        yield


@contextmanager
def local_server(args, flags, jt, torch):
    # The standard, OpenPI and EvoDexBench programs all hard-code 0.0.0.0.
    # Scope the change to creation of their shared WebsocketPolicyServer.
    from jittor_starvla.sim_eval.backend import check
    from deployment.model_server.tools import websocket_policy_server as ws

    expected = local_file(args.star, "deployment/model_server/tools/websocket_policy_server.py")
    if Path(ws.__file__).resolve() != expected:
        raise ImportError(f"Unexpected websocket implementation: {ws.__file__}")
    original = ws.WebsocketPolicyServer
    upstream_host = args.benchmark == "VLN-CE" and has_flag(flags, "--host")

    def create(*a, **kw):
        if not upstream_host:
            kw["host"] = args.bind or "127.0.0.1"
        elif not kw["host"].strip():
            raise ValueError("VLN-CE --host requires a nonempty address")
        check(jt, torch)  # also check after the upstream model has loaded
        return original(*a, **kw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(ws, "WebsocketPolicyServer", create))
        if args.oft_vlm:
            from jittor_starvla.oft import policy_server
            stack.enter_context(policy_server(jt, torch, benchmark=args.benchmark, vlm=args.oft_vlm))
        if args.benchmark == "MetaWorld":
            from deployment.model_server import policy_wrapper
            from jittor_starvla.sim_eval.mt50 import build, install, install_unapply
            from types import SimpleNamespace

            wrapper = policy_wrapper.PolicyServerWrapper

            def policy(ckpt_path, device, use_bf16, config_overrides):
                if args.mt50_vlm:
                    if not use_bf16 or config_overrides:
                        raise ValueError("--mt50-vlm requires --use_bf16 and no additional config overrides")
                    spec = SimpleNamespace(ckpt=Path(ckpt_path).expanduser(), vlm=args.mt50_vlm)
                    # The full policy includes all VLM parameters.
                    with patch.object(policy_wrapper, "PolicyServerWrapper", wrapper):
                        result = build(spec, jt, torch)
                else:
                    result = wrapper(ckpt_path=ckpt_path, device=device, use_bf16=use_bf16,
                                     config_overrides=config_overrides)
                if jt is not None and use_bf16 and args.mt50_vlm:
                    install(result._framework, jt, torch)
                    install_unapply(result, jt)
                return result

            stack.enter_context(patch.object(policy_wrapper, "PolicyServerWrapper", policy))
        yield


@contextmanager
def libero_renderers(envs):
    """Release each task's renderer while the EGL display is still alive."""
    factory = envs.OffScreenRenderEnv
    with ExitStack() as active:
        def create(*args, **kwargs):
            # The default evaluator runs tasks sequentially and never calls close().
            active.close()
            env = factory(*args, **kwargs)
            active.callback(env.close)
            return env

        with patch.object(envs, "OffScreenRenderEnv", create):
            yield


def launch(args, script, flags):
    if args.benchmark in HUMANOIDS:
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from tools import humanoid_clients

            return humanoid_clients.launch(args, script, flags)
    is_server = args.role == "server"
    if is_server and args.variant == "default" and not has_flag(flags, "--port"):
        if args.benchmark in SERVER_PORTS:
            flags = [*flags, "--port", str(SERVER_PORTS[args.benchmark])]
    # Keep cwd and upstream relative arguments intact. Add the script directory
    # for same-directory imports such as pi_libero_common and the VLA-Arena client.
    paths = [str(ROOT), str(args.star), str(script.parent), *sys.path]
    with patch.object(sys, "path", paths), patch.object(sys, "argv", [str(script), *flags]), patch.dict(os.environ):
        os.environ["STARVLA_DIR"] = str(args.star)
        os.environ.pop("DEBUG", None)  # upstream DEBUG opens a separate public debugger
        if is_server or args.variant == "in-process":
            from jittor_starvla.sim_eval.backend import activate
            jt, torch = activate(args)
            if is_server:
                with server_vision(args.benchmark, jt):
                    if args.checkpoint:
                        from jittor_starvla.sim_eval.serve import serve
                        return serve(args, flags, jt, torch)
                    with local_server(args, flags, jt, torch):
                        runpy.run_path(str(script), run_name="__main__")
                return
        if args.benchmark == "LIBERO" and args.role == "client" and args.variant == "default":
            from libero.libero import envs
            with libero_renderers(envs):
                runpy.run_path(str(script), run_name="__main__")
            return
        if args.benchmark == "Behavior" and args.role == "client":
            from jittor_starvla.simbench_protocols import PACKAGE, behavior
            with behavior(args.star):
                runpy.run_module(PACKAGE + ".start_behavior_env", run_name="__main__")
            return
        if args.benchmark in CLIENT_ADAPTERS and args.variant == "default":
            from jittor_starvla import simbench_clients
            logging.basicConfig(level=logging.INFO)
            simbench_clients.main([args.benchmark, "--star", str(args.star), "--", *flags])
        else:
            runpy.run_path(str(script), run_name="__main__")


def main(argv=None):
    _, by_name = catalog()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("benchmark", nargs="?", choices=tuple(by_name))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="show primary routes and external entry points")
    action.add_argument("--check", action="store_true", help="check local catalog paths, Python syntax and counts only")
    action.add_argument("--role", choices=("server", "client"))
    parser.add_argument("--variant", choices=("default", *VARIANTS.values()), default="default",
                        help="LIBERO supports openpi. LIBERO-plus supports in-process. "
                             "SIMPLE and HUMANO default to Lambda0. HUMANO also supports gr00t.")
    parser.add_argument("--probe", action="store_true", help="check the SIMPLE or HUMANO Lambda0 policy with a tiny CPU fixture")
    parser.add_argument("--dry-run", action="store_true", help="preview a SIMPLE or HUMANO launch without simulation")
    parser.add_argument("--source", "--star", dest="star", type=Path, default=checkout.location(),
                        help="Clean StarVLA checkout (STARVLA_DIR or .sources/starVLA)")
    parser.add_argument("--backend", choices=("jittor", "pytorch"),
                        help="required for servers, in-process policies and managed HUMANO clients")
    parser.add_argument("--runtime", type=Path, help="Jittor compatibility runtime directory")
    parser.add_argument("--bind", help="server listen address (default: 127.0.0.1)")
    parser.add_argument("--checkpoint", type=Path, help="Local model file or folder for the selected policy")
    parser.add_argument("--vlm", type=Path, help="Local processor and config folder for --checkpoint")
    parser.add_argument("--dino", type=Path, help="DINOv2 source directory for Behavior")
    parser.add_argument("--mt50-vlm", type=Path, help="Local Qwen2.5-VL-3B configs for MT50 LA full checkpoint")
    parser.add_argument("--oft-vlm", type=Path, help="Local Qwen3-VL-4B-Instruct for the full QwenOFT checkpoint")
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    flags = argv[split+1:]
    args.star = args.star.expanduser().resolve()
    humanoid = args.benchmark in HUMANOIDS
    managed = args.benchmark == "HUMANO" and args.role == "client"
    if args.probe and (not humanoid or args.role != "server" or args.variant != "default"
                       or args.checkpoint or args.bind or flags):
        parser.error("--probe checks a SIMPLE or HUMANO Lambda0 server without checkpoints, hosts or policy flags")
    if args.dry_run and not (humanoid and args.role):
        parser.error("--dry-run requires SIMPLE or HUMANO with --role")
    if humanoid:
        if args.vlm or args.dino or args.mt50_vlm or args.oft_vlm:
            parser.error("Use --checkpoint for a humanoid policy and pass its model options after --")
        if (args.checkpoint or args.runtime) and not (args.role == "server" or managed):
            parser.error("Only servers and managed HUMANO clients accept model options")
    model_process = args.role == "server" or args.variant == "in-process" or managed
    if model_process and not args.backend:
        parser.error("Select --backend jittor or --backend pytorch for the model")
    if not model_process and args.backend:
        parser.error("Select --backend on the server, not a simulator-only client")
    if args.checkpoint and not humanoid:
        if (not args.benchmark or args.role != "server" or args.variant != "default" or
                args.mt50_vlm or args.oft_vlm or args.benchmark == "MetaWorld"):
            parser.error("--checkpoint requires a default server. Use --mt50-vlm for MetaWorld.")
        args.checkpoint = args.checkpoint.expanduser().absolute()
        if args.benchmark == "VLN-CE":
            if args.vlm or not (args.checkpoint / "config.json").is_file():
                parser.error("Pass only --checkpoint /path/to/complete/VLN/model with config.json")
        elif not args.checkpoint.is_file() or not args.vlm or not (args.vlm.expanduser() / "config.json").is_file():
            parser.error("Provide a complete policy file and --vlm /path/to/processor with config.json")
        if args.vlm:
            args.vlm = args.vlm.expanduser().absolute()
        if args.benchmark == "Behavior":
            if not args.dino or not (args.dino.expanduser() / "hubconf.py").is_file():
                parser.error("Behavior needs --dino /path/to/dinov2 with hubconf.py")
            args.dino = args.dino.expanduser().absolute()
        elif args.dino:
            parser.error("--dino applies only to Behavior")
    elif args.vlm or args.dino:
        parser.error("--vlm and --dino require --checkpoint")
    if args.oft_vlm and (args.benchmark not in ("LIBERO", "LIBERO-plus", "VLA-Arena")
                         or args.role != "server" or args.variant != "default"):
        parser.error("--oft-vlm is for the default LIBERO, LIBERO-plus and VLA-Arena servers")
    if args.mt50_vlm and (args.benchmark != "MetaWorld" or args.role != "server"):
        parser.error("--mt50-vlm requires MetaWorld --role server")
    if args.mt50_vlm or args.oft_vlm:
        if args.oft_vlm:
            args.oft_vlm = args.oft_vlm.expanduser().absolute()
        else:
            args.mt50_vlm = args.mt50_vlm.expanduser().absolute()
        if not ((args.mt50_vlm or args.oft_vlm) / "config.json").is_file():
            parser.error("The local VLM directory must include config.json")
        if args.oft_vlm and "Qwen3-VL" not in str(args.oft_vlm):
            parser.error("--oft-vlm must include Qwen3-VL in the directory name")
        if args.mt50_vlm and "Qwen2.5-VL" not in str(args.mt50_vlm):
            parser.error("--mt50-vlm must include Qwen2.5-VL in the directory name")
        if not has_flag(flags, "--ckpt_path"):
            parser.error("Pass -- --ckpt_path /path/to/checkpoints/model.pt")
        if not has_flag(flags, "--use_bf16"):
            flags.append("--use_bf16")
    if args.bind is not None and (args.role != "server" or not args.bind.strip()):
        parser.error("--bind needs a nonempty address and --role server")
    if args.bind and args.benchmark == "VLN-CE" and has_flag(flags, "--host"):
        parser.error("Choose either --bind or the VLN-CE --host argument")
    try:
        if not args.role:
            if flags or args.variant != "default":
                parser.error("Use --role to pass evaluator arguments or select a variant")
            benches = [by_name[args.benchmark]] if args.benchmark else list(by_name.values())
            for b in benches:
                describe(b)
            if args.check:
                checkout.validate(args.star)
                n = verify_files(args.star, benches)
                print(f"Static checks only: {len(benches)} benchmarks, {n} local paths. "
                      "No imports, dependencies, checkpoints, runtime or numerical results verified.")
            return
        if not args.benchmark:
            parser.error("--role requires a benchmark name")
        # A local policy may exist even when the evaluator lives in another project.
        if not args.dry_run:
            checkout.validate(args.star)
        source = ("deployment/model_server/server_policy.py" if args.checkpoint and not humanoid
                  else select_entry(by_name[args.benchmark], args.role, args.variant))
        script = args.star / source if args.dry_run else local_file(args.star, source)
    except (ValueError, FileNotFoundError, SyntaxError) as exc:
        parser.error(str(exc))
    runtime = args.runtime or ROOT / ".runtime" / "sim" / args.benchmark / args.variant / (args.backend or "client")
    args.runtime = runtime.expanduser().resolve()
    if humanoid:
        try:
            return launch(args, script, flags)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    launch(args, script, flags)


if __name__ == "__main__":
    main()

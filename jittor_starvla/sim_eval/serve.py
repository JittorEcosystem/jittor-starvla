"""One local model server per GPU and Python process."""
import argparse
from contextlib import ExitStack, nullcontext
import logging

from ..oft import SCHEMAS, policy_server


def _evo_state(policy, jt, torch):
    from examples.simBenchmarks.EvoDexBench.eval_files.starvla_policy.server import apply_saved_state_transform

    predict = policy.predict_action

    def predict_action(examples, unnorm_key=None, normalize_state=False, **kwargs):
        if normalize_state:
            processor = policy.get_norm_processor(unnorm_key)
            with torch.no_grad(), torch.device("cpu"), (jt.flag_scope(no_fuse=1) if jt else nullcontext()):
                examples = [dict(ex, state=apply_saved_state_transform(processor, ex["state"])) for ex in examples]
        return predict(examples, unnorm_key=unnorm_key, **kwargs)

    policy.predict_action = predict_action


def build(stack, jt, torch, *, benchmark, checkpoint, vlm=None, dino=None,
          config_overrides=None, max_new_tokens=128, num_video_frames=8):
    """Load one complete checkpoint, using the same API on both backends."""
    if benchmark in SCHEMAS:
        stack.enter_context(policy_server(jt, torch, benchmark=benchmark, vlm=vlm))
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        policy = PolicyServerWrapper(str(checkpoint), device="cuda", use_bf16=True,
                                     config_overrides=config_overrides)
        if benchmark == "EvoDexBench":
            _evo_state(policy, jt, torch)
        return policy

    if config_overrides:
        raise ValueError("The local --config-override option only applies to QwenOFT")
    from ..bench_models import build as build_model

    return build_model(stack, jt, torch, benchmark=benchmark, checkpoint=checkpoint, vlm=vlm,
                       dino=dino, max_new_tokens=max_new_tokens, num_video_frames=num_video_frames)


def serve(args, flags, jt, torch):
    from deployment.model_server.seed_utils import set_seed_everywhere
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from .backend import check

    navigation = args.benchmark == "VLN-CE"
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=6694 if navigation else 10093)
    parser.add_argument("--seed", type=int, default=42 if args.benchmark == "EvoDexBench" else None)
    parser.add_argument("--idle-timeout", "--idle_timeout", type=int, default=-1 if navigation else 1800)
    parser.add_argument("--config-override", "--config_override", action="append", default=[])
    if navigation:
        parser.add_argument("--max-new-tokens", "--max_new_tokens", type=int, default=128)
        parser.add_argument("--num-video-frames", "--num_video_frames", type=int, default=8)
    opt = parser.parse_args(flags)
    if not 1 <= opt.port <= 65535:
        parser.error("port must be between 1 and 65535")
    logging.basicConfig(level=logging.INFO)
    if opt.seed is not None:
        set_seed_everywhere(opt.seed)
    with ExitStack() as stack:
        policy = build(stack, jt, torch, benchmark=args.benchmark, checkpoint=args.checkpoint,
                       vlm=args.vlm, dino=args.dino, config_overrides=opt.config_override,
                       max_new_tokens=getattr(opt, "max_new_tokens", 128),
                       num_video_frames=getattr(opt, "num_video_frames", 8))
        check(jt, torch)
        metadata = {**policy.metadata, "seed": opt.seed}
        WebsocketPolicyServer(policy=policy, host=args.bind or "127.0.0.1", port=opt.port,
                              idle_timeout=opt.idle_timeout, metadata=metadata).serve_forever()

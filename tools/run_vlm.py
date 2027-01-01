"""Train the final Qwen3-VL normalization and optionally a StarVLA action output layer."""
import argparse
from contextlib import ExitStack
import gc
from itertools import cycle
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __package__:
    from . import run_qwenpi_deepspeed as runtime
else:
    import run_qwenpi_deepspeed as runtime


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--source", type=Path, default=runtime.checkout.location())
    p.add_argument("--backend", choices=("jittor", "pytorch"), required=True)
    p.add_argument("--task", choices=("vlm", "oft", "gr00t"), required=True)
    p.add_argument("--model", type=runtime.path_arg, required=True, help="Local Qwen3-VL directory")
    p.add_argument("--checkpoint", type=runtime.path_arg, required=True,
                   help="StarVLA .pt or GR00T action_model .safetensors")
    p.add_argument("--weights", type=runtime.path_arg, help="Initialize from a train-vlm parameter file")
    p.add_argument("--data", type=runtime.path_arg, required=True, help="Local JSONL, see docs/upstream-guide.md")
    p.add_argument("--output", type=runtime.path_arg, required=True, help="New or empty output directory")
    p.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--eval-interval", type=int, default=2)
    p.add_argument("--save-interval", type=int, default=2)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    opt = p.parse_args(argv)
    opt.source = opt.source.expanduser().resolve()
    if min(opt.steps, opt.eval_interval, opt.save_interval) < 1:
        p.error("Steps and intervals must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) != (opt.gpus if opt.worker else 1):
        p.error("Start a single parent process with --gpus 1 or 2")
    if not opt.worker:
        runtime.checkout.validate(opt.source)
        for path in (opt.model / "config.json", opt.checkpoint, opt.data, opt.weights):
            if path and not path.is_file():
                p.error(f"Missing file: {path}")
        if opt.output.exists() and (not opt.output.is_dir() or any(opt.output.iterdir())):
            p.error("Output must be new or empty")
    return opt


def batches(opt, proc, torch):
    import numpy as np
    from PIL import Image
    from starVLA.dataloader.vlm_datasets import preprocess_qwen_visual

    root = opt.data.parent
    rows = [json.loads(line) for line in opt.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < opt.gpus:
        raise ValueError("Provide at least one JSONL example per GPU")
    rows = rows[int(os.environ.get("RANK", "0"))::opt.gpus]
    proc.tokenizer.padding_side = "left"

    def language(row):
        item = dict(image=row["image"], data_path=str(root), conversations=[
            {"from": "human", "value": "<image>\n" + row["question"]}, {"from": "gpt", "value": row["answer"]}])
        with torch.device("cpu"):
            data = preprocess_qwen_visual([item], proc)
        keys = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "labels")
        return dict({k: data[k].to("cuda") for k in keys}, use_cache=False, return_dict=True)

    def action(row):
        target = np.asarray(row["action"], dtype=np.float32)
        if target.shape != (8, 7) or not np.isfinite(target).all():
            raise ValueError("Expected finite 8 x 7 actions")
        images = [Image.open(root / row[k]).convert("RGB") for k in ("primary", "wrist")]
        return [dict(image=images, lang=row["instruction"], action=target)]

    class Batches:
        def __init__(self, transform):
            self.transform = transform

        def __len__(self):
            return len(rows)

        def __iter__(self):
            return map(self.transform, cycle(rows))

    loaders = [Batches(language)]
    if opt.task != "vlm":
        loaders.insert(0, Batches(action))
    return loaders


def load_model(opt, cfg, jt, torch):
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration as VLM
    from transformers.modeling_utils import no_init_weights

    if jt:
        from jittor_starvla.oft.processor import build_processor
        proc = build_processor(opt.model, torch)
    else:
        proc = AutoProcessor.from_pretrained(str(opt.model), local_files_only=True)

    def empty(path, **kwargs):
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        config._attn_implementation = "sdpa"
        with no_init_weights():
            return VLM(config).to(dtype=torch.bfloat16)

    with patch.object(AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: proc)):
        if opt.task == "gr00t":
            from safetensors.torch import load_file
            from starVLA.model.framework.VLM4A.QwenGR00T import Qwen_GR00T
            model = Qwen_GR00T(config=cfg)
            model.action_model.load_state_dict(load_file(str(opt.checkpoint), device="cpu"), strict=True)
            return model, proc
        # The StarVLA checkpoint already includes the backbone.
        with patch.object(VLM, "from_pretrained", staticmethod(empty)):
            if opt.task == "oft":
                from starVLA.model.framework.VLM4A.QwenOFT import Qwenvl_OFT
                model = Qwenvl_OFT(config=cfg)
            else:
                from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface
                model = torch.nn.Module()
                model.qwen_vl_interface = _QWen3_VL_Interface(config=cfg)
    state = torch.load(str(opt.checkpoint), map_location="cpu", weights_only=True, **({} if jt else {"mmap": True}))
    if opt.task == "vlm":
        state = {k: v for k, v in state.items() if k.startswith("qwen_vl_interface.model.")}
    model.load_state_dict(state, strict=True)
    return model, proc


def train(opt, jt, torch, stack):
    import accelerate
    from omegaconf import OmegaConf
    from jittor_starvla.qwenpi_training.vlm import prepare

    # Both modules create their Accelerator on import. Use ordinary DDP for the trainable layers.
    with patch.object(accelerate, "DeepSpeedPlugin", lambda: None):
        if opt.task == "vlm":
            from starVLA.training.train_starvlm import VLAMTrainer, accelerator
        else:
            from starVLA.training.train_starvla_cotrain import VLAMTrainer, accelerator
    if accelerator.num_processes != opt.gpus or accelerator.gradient_accumulation_steps != 1:
        raise RuntimeError("Unexpected Accelerate topology or gradient accumulation")
    yaml = runtime.TRAIN_CONFIG
    if opt.task == "oft":
        yaml = "examples/modelExtensions/CoTrainVLM/train_files/starvla_cotrain_libero.yaml"
    cfg = OmegaConf.load(str(opt.source / yaml))
    if opt.task == "oft":
        cfg.framework.name = "QwenOFT"
        cfg.framework.action_model.update(action_model_type="MLP", action_hidden_dim=2560)
    cfg.framework.qwenvl.update(base_vlm=str(opt.model), attn_implementation="sdpa")
    cfg.datasets.vla_data.per_device_batch_size = cfg.datasets.vlm_data.per_device_batch_size = 1
    cfg.update(output_dir=str(opt.output), run_id=opt.output.name, wandb_project="offline", wandb_entity=None)
    t = cfg.trainer
    t.update(max_train_steps=opt.steps, eval_interval=opt.eval_interval, save_interval=opt.save_interval,
             logging_frequency=1, freeze_modules="", pretrained_checkpoint=None, is_resume=False,
             save_format="safetensors")
    model, proc = load_model(opt, cfg, jt, torch)
    gc.collect()
    if jt:
        jt.gc()
    last, head = prepare(model.to("cuda"), opt.task, jt, torch)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if opt.weights:
        from safetensors.torch import load_file
        saved = load_file(str(opt.weights), device="cpu")
        if saved.keys() != params.keys():
            raise ValueError("Saved parameter names do not match this task")
        with torch.no_grad():
            for name, param in params.items():
                if param.shape != saved[name].shape or param.dtype != saved[name].dtype:
                    raise ValueError(f"Incompatible parameter: {name}")
                param.copy_(saved[name].to(param.device))

    lr = float(t.learning_rate.qwen_vl_interface)
    groups = [dict(params=[last.weight], lr=lr)]
    if head is not None:
        groups.append(dict(params=[head.weight, head.bias], lr=float(t.learning_rate.action_model)))
    optim = torch.optim.AdamW(groups, lr=lr, betas=tuple(t.optimizer.betas), eps=float(t.optimizer.eps),
                              weight_decay=float(t.weight_decay))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.)
    trainer = VLAMTrainer(cfg, model, *batches(opt, proc, torch), optim, scheduler, accelerator)

    def distributed(acc, m, o, *loaders):
        m.qwen_vl_interface.model.model.language_model.norm = acc.prepare_model(last)
        if opt.task == "oft":
            m.action_model.model.fc2 = acc.prepare_model(head)
        if opt.task == "gr00t":
            m.action_model.action_decoder.layer2 = acc.prepare_model(head)
        return (m, acc.prepare_optimizer(o), *loaders)

    if opt.gpus == 2:
        trainer.setup_distributed_training = distributed
        if jt:
            from jittor_starvla.qwenpi_training.vlm import shared_clip
            stack.enter_context(patch.object(accelerator, "clip_grad_norm_", shared_clip))
    trainer.prepare_training()
    # Use names captured before DDP so files are interchangeable across worker counts.
    def selected(model):
        return {name: p.detach().contiguous() for name, p in params.items()}

    stack.enter_context(patch.object(accelerator, "get_state_dict", selected))
    trainer.train()


def main(argv):
    opt = parse_args(argv)
    os.environ.update(STARVLA_DIR=str(opt.source), ACCELERATE_USE_DEEPSPEED="false", WANDB_MODE="disabled")
    opt.output.mkdir(parents=True, exist_ok=True)
    if opt.gpus == 2 and not opt.worker:
        return runtime.launch_pair(opt, [str(Path(__file__).resolve()), "--worker", *argv])
    with ExitStack() as stack:
        jt = runtime.activate(opt, stack)
        import torch
        from jittor_starvla.sim_eval.backend import check
        check(jt, torch)
        if jt:
            from jittor.backends.cuda.kernels.cublas import lt_linear_cuda
            stack.enter_context(patch.object(lt_linear_cuda, "_CANDIDATES", 1))
            jt.flags.auto_graph_replay = 0
            before = jt.core.backend_fallback_count()
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in ("flash", "mem_efficient", "math", "cudnn"):
            enable = getattr(torch.backends.cuda, f"enable_{name}_sdp", None)
            if enable:
                enable(name == "math")
        train(opt, jt, torch, stack)
        check(jt, torch)
        if jt and jt.core.backend_fallback_count() != before:
            raise RuntimeError("Backend fallback during training")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Preserve training mode in the QwenPI head when the VLM is frozen."""
from contextvars import ContextVar
from functools import wraps


_training = ContextVar("qwenpi_training", default=False)


def _enable_grad(module, name, torch):
    original = getattr(module, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        if not _training.get() or torch.is_grad_enabled():
            return original(*args, **kwargs)
        with torch.enable_grad():
            return original(*args, **kwargs)

    setattr(module, name, wrapped)


def _configure_zero2(engine, jt, world_size=1):
    """Match the single GPU QwenPI clipping precision for DeepSpeed 0.16.9."""
    from deepspeed.runtime.utils import mask_nan_or_inf_with_val_inplace

    zero = engine.optimizer
    if (engine.zero_optimization_stage() != 2 or zero.cpu_offload or zero.has_moe_layers
            or len(zero.bit16_groups) != 1 or list(zero.partition_count) != [world_size] or world_size not in (1, 2)
            or len(zero.optimizer.param_groups) != 1):
        raise ValueError("Expected one CUDA ZeRO-2 group without offload or experts")

    def norm(norm_type=2):
        if norm_type != 2:
            raise ValueError("Only L2 gradient clipping is supported")
        count = len(zero.params_in_partition[0])
        gradients = zero.averaged_gradients[0]
        if count != 360 or len(gradients) not in (count, count + 1):
            raise ValueError("Unexpected QwenPI gradient partition")
        # A final alignment buffer can follow the real gradients in ZeRO-2.
        if len(gradients) > count and gradients[-1].numel() != int(zero.groups_padding[0]):
            raise ValueError("Unexpected ZeRO-2 padding")
        with jt.flag_scope(amp_reg=0, auto_convert_64_to_32=0, no_fuse=1):
            squares = []
            for gradient in gradients[:count]:
                value = gradient.detach().double()
                squares.append((value * value).sum())
            total = jt.sqrt(jt.stack(squares).sum().float())
            mask_nan_or_inf_with_val_inplace(total, device=zero.device)
            return total

    # These settings are local to the worker's AdamW and ZeRO instances.
    zero.optimizer.param_groups[0].update(fused=False, foreach=False)
    # Multiple shards require DeepSpeed's native global norm reduction.
    if world_size == 1:
        zero.scaled_global_norm = norm


def install(trainer_cls, jt, torch):
    prepare_training = trainer_cls.prepare_training
    train_step = trainer_cls._train_step

    @wraps(prepare_training)
    def prepare(self):
        prepare_training(self)
        base = self.accelerator.unwrap_model(self.model)
        if not isinstance(next(base.parameters()), jt.Var):
            raise RuntimeError("The training backend is not Jittor")
        if any(p.requires_grad for p in base.qwen_vl_interface.parameters()):
            raise RuntimeError("Expected a frozen Qwen3.5 backbone")
        if not any(p.requires_grad for p in base.action_model.parameters()):
            raise RuntimeError("The QwenPI action head has no trainable parameters")

        # A frozen VLM can leave grad mode disabled for the action head and
        # for DeepSpeed. Restrict recovery to training calls, not evaluation.
        from .paired_training import prepare as install_training
        install_training(base, jt, torch)
        _configure_zero2(self.model, jt, self.accelerator.num_processes)
        _enable_grad(base.action_model, "forward", torch)
        _enable_grad(self.model, "backward", torch)

    @wraps(train_step)
    def step(self, *args, **kwargs):
        # The parent training flag alone does not reactivate child dropout.
        self.accelerator.unwrap_model(self.model).action_model.train(True)
        token = _training.set(True)
        try:
            with torch.enable_grad():
                return train_step(self, *args, **kwargs)
        finally:
            _training.reset(token)

    trainer_cls.prepare_training = prepare
    trainer_cls._train_step = step

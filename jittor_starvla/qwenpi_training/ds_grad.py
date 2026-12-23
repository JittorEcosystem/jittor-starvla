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

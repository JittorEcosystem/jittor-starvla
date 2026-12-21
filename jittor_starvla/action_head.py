"""OFT action prediction in FP32 under Jittor's BF16 vision-language path."""
from functools import partial


def install(head, jt, torch):
    from .oft.ordered_norm import ordered_norm
    from .qwenpi_training.linear import fixed_linear

    model = head.model
    predict = head.predict_action

    def normalize(layer):
        if tuple(layer.normalized_shape) not in ((2560,), (5120,)):
            raise ValueError(f"Unexpected QwenOFT LayerNorm shape {layer.normalized_shape}")
        layer.forward = lambda x: ordered_norm(jt, layer, x.float())

    def linear(layer):
        if layer.bias is not None:
            layer.forward = partial(fixed_linear, torch, layer, key_bias=False)

    normalize(model.layer_norm1)
    linear(model.fc1)
    for block in model.mlp_resnet_blocks:
        normalize(block.ffn[0])
        linear(block.ffn[1])
    normalize(model.layer_norm2)

    def predict_fp32(queries):
        with torch.autocast("cuda", enabled=False):
            return predict(queries)

    head.predict_action = predict_fp32

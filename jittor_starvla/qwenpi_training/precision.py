"""QwenPI training-head precision adapter for the QwenPI flow matching loss."""
from types import MethodType


def _future_tokens(weight, batch, jt):
    """Match the BF16 gradient boundary before summing two expanded token copies."""
    if batch != 2 or str(weight.dtype).split(".")[-1] != "bfloat16":
        return weight.unsqueeze(0).expand(batch, -1, -1)

    class RepeatTokens(jt.Function):
        def execute(self, weight):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                return weight.unsqueeze(0).expand(2, -1, -1).float()

        def grad(self, dy):
            # The concatenation uses FP32 features. Its backward casts each
            # copy to the token dtype before the expansion sums both copies.
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                copies = dy.bfloat16().float()
                return (copies[0] + copies[1]).bfloat16()

    return RepeatTokens.apply(weight)


def install_head_precision(head, jt, torch):
    """Keep the original Jittor-backed model, weights, randomness, layers and loss.

    In the captured PyTorch run, the pointwise trajectory and target arithmetic
    kept its BF16 input dtype. Preserve those boundaries in the Jittor run.
    """
    def forward(self, vl_embs_list, actions, state=None, encoder_attention_mask=None):
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(no_fuse=1):
            t = t[:, None, None]
            noisy_trajectory = (1 - t) * noise + t * actions
            velocity = actions - noise
            t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()

        action_features = self.action_encoder(noisy_trajectory, t_discretized)
        state_features = self.state_encoder(state) if state is not None else None
        if self.config.add_pos_embed:
            ids = torch.arange(action_features.shape[1], dtype=torch.long, device=actions.device)
            action_features = action_features + self.position_embedding(ids).unsqueeze(0)
        batch = vl_embs_list[0].shape[0]
        future = _future_tokens(self.future_tokens.weight, batch, jt)
        features = [future, action_features]
        if state_features is not None:
            features.insert(0, state_features)
        model_output = torch.cat(features, dim=1)
        model_output = self.model(
            hidden_states=model_output,
            encoder_hidden_states=vl_embs_list,
            timestep=t_discretized,
            encoder_attention_mask=encoder_attention_mask,
            return_pre_output=True,
        )
        pred = self.action_decoder(model_output)[:, -actions.shape[1]:]
        return ((pred - velocity) ** 2).mean()

    head.forward = MethodType(forward, head)

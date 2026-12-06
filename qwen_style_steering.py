"""Paired activation PCA and a bounded image-token residual for Qwen-Image-2.1."""

import torch
from torch import nn
from torch.nn import functional as F


def paired_pca(deltas, rank):
    """Orient the leading uncentered difference subspace toward the target cohort."""
    if deltas.ndim != 2 or not 1 <= rank <= min(deltas.shape):
        raise ValueError("Expected paired difference rows and a supported PCA rank")
    deltas = deltas.float()
    _, singular, axes = torch.linalg.svd(deltas, full_matrices=False)
    axes = axes[:rank]
    mean_delta = deltas.mean(dim=0)
    projected = (axes @ mean_delta) @ axes
    magnitude = projected.norm()
    if not torch.isfinite(magnitude) or float(magnitude) <= 1e-6:
        raise ValueError("The PCA subspace has no measurable mean style contrast")
    return projected / magnitude, magnitude, singular[:rank].square() / singular.square().sum()


class StyleTokens(nn.Module):
    """Four learned K/V slots that vary the strength of the calibrated direction."""

    def __init__(self, width, generator):
        super().__init__()
        self.keys = nn.Parameter(torch.randn(4, width, generator=generator))
        self.values = nn.Parameter(torch.zeros(4))

    def forward(self, hidden):
        keys = F.normalize(self.keys.to(hidden.device), dim=-1)
        weights = (8 * (F.normalize(hidden, dim=-1) @ keys.T)).softmax(dim=-1)
        return weights @ self.values.to(hidden.device)


class StyleSteering(nn.Module):
    def __init__(self, anchors, directions, amplitudes, rms_fraction=0.08):
        super().__init__()
        if anchors.shape != (2,) or directions.ndim != 2 or directions.shape[0] != 2 or amplitudes.shape != (2,):
            raise ValueError("Expected low/high sigma directions and amplitudes")
        if not all(torch.isfinite(tensor).all() for tensor in (anchors, directions, amplitudes)):
            raise ValueError("Nonfinite steering profile")
        if (directions.float().norm(dim=-1) <= 1e-6).any():
            raise ValueError("The steering profile contains an empty direction")
        if not 0 < float(anchors[0]) < float(anchors[1]) < 1 or (amplitudes <= 0).any():
            raise ValueError("Invalid steering calibration")
        self.register_buffer("anchors", anchors.float())
        self.register_buffer("directions", F.normalize(directions.float(), dim=-1))
        self.register_buffer("amplitudes", amplitudes.float())
        self.rms_fraction = rms_fraction

    def forward(self, hidden, sigmas, strength, tokens=None, uniform_attention=False):
        if strength == 0:
            return hidden
        anchors = self.anchors.to(hidden.device)
        sigmas = sigmas.to(device=hidden.device, dtype=torch.float32).reshape(-1, 1)
        if sigmas.shape[0] not in (1, hidden.shape[0]):
            if hidden.shape[0] % sigmas.shape[0]:
                raise ValueError("Noise levels do not match the Qwen image batch")
            sigmas = sigmas.repeat(hidden.shape[0] // sigmas.shape[0], 1)
        t = ((sigmas - anchors[0]) / (anchors[1] - anchors[0])).clamp(0, 1)
        decay = torch.minimum(sigmas / anchors[0], (1 - sigmas) / (1 - anchors[1])).clamp(0, 1)
        scaled = self.directions.to(hidden.device) * self.amplitudes.to(hidden.device)[:, None]
        direction = torch.lerp(scaled[0], scaled[1], t)[:, None, :] * decay[:, :, None]
        values = hidden.float()
        delta = strength * direction
        # Reserve half the residual budget for the learned gain, including when tokens are off.
        limit = (self.rms_fraction / 2) * values.detach().square().mean(dim=-1, keepdim=True).sqrt()
        delta_rms = delta.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        delta = delta * (limit / delta_rms).clamp(max=1)
        if tokens is not None:
            gain = tokens(values + delta)
            if uniform_attention:
                gain = gain.mean(dim=-1, keepdim=True)
            delta = delta * (1 + gain.unsqueeze(-1))
        return (values + delta).to(hidden.dtype)


def image_token_count(latent):
    return latent.shape[-2] * latent.shape[-1]


def make_block_patch(steering, block_index, strength, tokens=None):
    """Adapt the generated-image suffix in ComfyUI's Qwen-Image-2.1 single_block hook."""
    def patch(state):
        hidden = state["img"]
        if state["block_index"] != block_index or strength == 0:
            return {"img": hidden}
        count = image_token_count(state["x"])
        if count > hidden.shape[1] or hidden.shape[-1] != steering.directions.shape[-1]:
            raise ValueError("The steering profile does not match Qwen's image-token shape")
        sigmas = state["transformer_options"]["sigmas"]
        generated = steering(hidden[:, -count:], sigmas, strength, tokens)
        return {"img": torch.cat((hidden[:, :-count], generated), dim=1)}

    return patch


def load_profile(path, block_index, use_tokens):
    from safetensors.torch import load_file

    tensors = load_file(path)
    direction_key = f"block.{block_index}.directions"
    if direction_key not in tensors:
        raise ValueError(f"No steering direction was calibrated for Qwen block {block_index}")
    steering = StyleSteering(tensors["sigmas"], tensors[direction_key], tensors[f"block.{block_index}.amplitudes"])
    tokens = None
    if use_tokens:
        if block_index != int(tensors["token_block"]):
            raise ValueError("Attention tokens belong to a different Qwen block")
        width = steering.directions.shape[-1]
        tokens = StyleTokens(width, torch.Generator().manual_seed(0)).requires_grad_(False)
        tokens.load_state_dict({"keys": tensors["token_keys"], "values": tensors["token_values"]})
        if not all(torch.isfinite(value).all() for value in tokens.parameters()):
            raise ValueError("Nonfinite attention tokens")
        if ((tokens.values < -0.5) | (tokens.values > 1)).any():
            raise ValueError("Attention gains must be in [-0.5, 1]")
    return steering, tokens

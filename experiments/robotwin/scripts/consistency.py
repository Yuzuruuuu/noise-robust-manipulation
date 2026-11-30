"""D: symmetric feature perturbations after RMS, before the rank-128 projection.

Reuse this step's backbone graph in the unmodified upstream ACT forward. Temporary
forward substitutions are scoped to each call (including checkpoint recomputation)
and always restored. This trainer is single-threaded. No labels enter auxiliary ACT.
"""
from contextlib import contextmanager
import math

import torch
from torch.utils.checkpoint import checkpoint


@contextmanager
def evaluating(module):
    modes = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, mode in modes:
            child.training = mode


def sample_noise(features, indices, epoch, seed, sigma=0.05, rho=0.5):
    """Independent per-camera generator, keyed by seed/epoch/source frame/camera."""
    result = []
    for camera, x in enumerate(features):
        generator = torch.Generator(device=x.device)
        values = []
        for index in indices:
            generator.manual_seed((seed * 1000000007 + epoch * 1000003
                                   + int(index) * 101 + camera) % (2**63 - 1))
            shared = torch.randn((x.shape[1], 1, 1), device=x.device, dtype=x.dtype, generator=generator)
            local = torch.randn(x.shape[1:], device=x.device, dtype=x.dtype, generator=generator)
            values.append(sigma * (math.sqrt(rho) * shared + math.sqrt(1 - rho) * local))
        result.append(torch.stack(values))
    return result


def feature_actions(model, batch, features, deltas=None, sign=0):
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    # Explicit whitelist: no action labels or VAE/padding inputs in deployment path.
    obs = {OBS_STATE: batch[OBS_STATE],
           OBS_IMAGES: [batch[name] for name in model.config.image_features]}
    projection = model.encoder_img_feat_input_proj
    backbone_forward, projection_forward = model.backbone.forward, projection.forward
    maps = iter(features)
    noise = iter(deltas) if deltas is not None else None

    def cached_backbone(_image):
        return {"feature_map": next(maps)}

    def project(x):
        normalized = x * torch.rsqrt(x.square().mean(1, keepdim=True) + projection.epsilon)
        if noise is not None:
            normalized = normalized + sign * next(noise)
        return projection.project_normalized(normalized)

    with evaluating(model):
        try:
            model.backbone.forward, projection.forward = cached_backbone, project
            return model(obs)[0]
        finally:
            model.backbone.forward, projection.forward = backbone_forward, projection_forward


def consistency_loss(model, batch, features, deltas, sigma=0.05, checkpoint_aux=True):
    with torch.no_grad():
        reference = feature_actions(model, batch, features)
    predictions = []
    for sign in (1, -1):
        # Bind sign now: backward may recompute after the loop has finished.
        def predict(*maps, sign=sign):
            return feature_actions(model, batch, maps, deltas, sign)
        predictions.append(checkpoint(predict, *features, use_reentrant=False, preserve_rng_state=True)
                           if checkpoint_aux else predict(*features))
    plus, minus = predictions
    valid = (~batch["action_is_pad"]).unsqueeze(-1).expand_as(plus)
    if not valid.any():
        raise ValueError("Consistency requires at least one valid action")
    return (((plus - reference).square() + (minus - reference).square())[valid].mean()
            / (2 * sigma**2 if sigma else 2))


def training_loss(policy, batch, config, step, epoch, indices, updates_per_epoch, weight_override=None):
    settings = config["training"]["consistency"]
    weight = settings["weight"] * min(1., (step + 1) / (settings["warmup_epochs"] * updates_per_epoch))
    if weight_override is not None:
        weight = weight_override
    if not weight:
        return policy(batch)  # Exact B behavior/RNG when disabled.
    features = []
    handle = policy.model.backbone.register_forward_hook(lambda _m, _i, out: features.append(out["feature_map"]))
    try:
        loss, values = policy(batch)
    finally:
        handle.remove()
    if len(features) != len(config["cameras"]):
        raise RuntimeError("Expected one backbone encoding per camera")
    deltas = sample_noise(features, indices, epoch, config["training"]["seed"], settings["sigma"], settings["rho"])
    cons = consistency_loss(policy.model, batch, features, deltas, settings["sigma"],
                            settings["auxiliary_activation_checkpointing"])
    return loss + weight * cons, {**values, "consistency": cons.detach().item(),
                                  "weighted_consistency": weight * cons.detach().item(), "lambda": weight}

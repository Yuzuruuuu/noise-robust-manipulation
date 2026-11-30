"""I auxiliary current-frame visible cup box supervision on action query zero."""
import types

import torch
from torch import nn
from torch.nn import functional as F


class CupBBoxHead(nn.Module):
    def __init__(self, seed=42):
        super().__init__()
        # Construct only on CPU, preserving both shared initialization and CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.layers = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 12))

    def forward(self, embeddings):
        raw = self.layers(embeddings[:, 0, :]).reshape(-1, 3, 4).sigmoid()
        lower = torch.minimum(raw[..., :2], raw[..., 2:])
        upper = torch.maximum(raw[..., :2], raw[..., 2:])
        return torch.cat((lower, upper), dim=-1)


def masked_bbox_loss(prediction, target, valid):
    if prediction.shape != target.shape or prediction.shape[-2:] != (3, 4):
        raise ValueError('Expected matching Bx3x4 boxes')
    if valid.shape != prediction.shape[:-1] or valid.dtype != torch.bool:
        raise ValueError('Expected boolean Bx3 validity')
    if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
        raise ValueError('Nonfinite bbox')
    if ((target < 0) | (target > 1)).any() or (target[..., :2] > target[..., 2:]).any():
        raise ValueError('Invalid normalized target coordinates')
    per_view = F.smooth_l1_loss(prediction, target, beta=0.05, reduction='none').mean(-1)
    # clamp handles empty batches while retaining a zero-valued path to the head.
    return (per_view * valid).sum() / valid.sum().clamp_min(1)


def attach_bbox(policy, seed=42):
    from .i_act_forward import forward_with_embedding
    if hasattr(policy, 'bbox_head'):
        raise ValueError('BBox head already attached')
    policy.bbox_head = CupBBoxHead(seed).to(next(policy.parameters()).device)
    policy.model.forward = types.MethodType(forward_with_embedding, policy.model)
    return policy


def shared_gradient_norms(policy, loss):
    """Diagnostic-only derivatives without populating .grad or detaching features."""
    groups = {'dino': [], 'projection': [], 'act': []}
    for name, parameter in policy.model.named_parameters():
        if not parameter.requires_grad:
            continue
        key = 'dino' if name.startswith('backbone.') else 'projection' if name.startswith('encoder_img_feat_input_proj.') else 'act'
        groups[key].append(parameter)
    tagged = [(key, parameter) for key, parameters in groups.items() for parameter in parameters]
    grads = torch.autograd.grad(loss, [p for _, p in tagged], retain_graph=True, allow_unused=True)
    squares = {key: [] for key in groups}
    for (key, _), grad in zip(tagged, grads):
        if grad is not None:
            squares[key].append(grad.detach().float().square().sum())
    return {key: torch.stack(values).sum().sqrt().item() if values else 0.0
            for key, values in squares.items()}


def training_loss(policy, batch, target, valid, diagnostics=False):
    from lerobot.utils.constants import ACTION, OBS_IMAGES
    batch = dict(batch)
    batch[OBS_IMAGES] = [batch[key] for key in policy.config.image_features]
    actions, (mu, logvar), embedding = policy.model(batch, return_embedding=True)
    mask = (~batch['action_is_pad']).to(actions.dtype).unsqueeze(-1)
    action_l1 = (F.l1_loss(batch[ACTION], actions, reduction='none') * mask).mean()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
    prediction = policy.bbox_head(embedding)
    bbox = masked_bbox_loss(prediction, target, valid)
    total = action_l1 + 10 * kl + 0.1 * bbox
    error = (prediction.detach() - target).abs().mean(-1)
    values = {'l1_loss': action_l1.item(), 'kld_loss': kl.item(),
              'bbox_loss': bbox.item(), 'bbox_weighted_loss': 0.1 * bbox.item(),
              'total_loss': total.item(), 'bbox_valid': valid.sum().item(),
              'bbox_empty_batch': int(not valid.any())}
    if diagnostics:
        for objective, loss in [('action_l1', action_l1), ('bbox', bbox)]:
            values.update({f'gradient_{objective}_{name}': value
                           for name, value in shared_gradient_norms(policy, loss).items()})
    for c, name in enumerate(('head', 'left', 'right')):
        count = valid[:, c].sum()
        values[f'bbox_{name}_valid'] = count.item()
        values[f'bbox_{name}_mae'] = ((error[:, c] * valid[:, c]).sum() / count.clamp_min(1)).item()
    return total, values


@torch.no_grad()
def zero_latent_diagnostic(policy, batch, target, valid):
    """Training-data diagnostic only, without actions, dropout, backward or selection."""
    from lerobot.utils.constants import OBS_IMAGES
    was_training = policy.training
    try:
        policy.eval()
        observation = {key: value for key, value in batch.items() if key.startswith('observation.')}
        observation[OBS_IMAGES] = [observation[key] for key in policy.config.image_features]
        _, latent, embedding = policy.model(observation, return_embedding=True)
        if latent != (None, None):
            raise RuntimeError('Expected inference zero latent path')
        boxes = policy.bbox_head(embedding)
        result = {'zero_latent_bbox_loss': masked_bbox_loss(boxes, target, valid).item()}
        errors = (boxes - target).abs().mean(-1)
        for c, name in enumerate(('head', 'left', 'right')):
            count = valid[:, c].sum()
            result[f'zero_latent_{name}_valid'] = count.item()
            result[f'zero_latent_{name}_mae'] = ((errors[:, c] * valid[:, c]).sum() / count.clamp_min(1)).item()
        return result
    finally:
        policy.train(was_training)

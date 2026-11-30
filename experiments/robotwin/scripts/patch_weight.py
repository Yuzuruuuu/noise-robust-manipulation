"""Detached E diagnostics; no random draws and no loss modifications."""
import torch


def start_capture(policy):
    projection = policy.model.encoder_img_feat_input_proj
    projection.captured_weights.clear()
    projection.capture = True
    return projection


def weight_statistics(projection, cameras):
    if len(projection.captured_weights) != len(cameras):
        raise ValueError('Expected exactly one gate map per camera')
    result = {}
    for camera, weights in zip(cameras, projection.captured_weights):
        flat = weights.float().flatten(1)
        quantiles = torch.quantile(flat.flatten(), torch.tensor([.05, .5, .95], device=flat.device))
        result[camera] = {'mean': float(flat.mean()),
                          'spatial_std': float(flat.std(dim=1, unbiased=False).mean()),
                          'q05': float(quantiles[0]), 'q50': float(quantiles[1]),
                          'q95': float(quantiles[2]),
                          'below_0_1': float((flat < .1).float().mean()),
                          'above_1_9': float((flat > 1.9).float().mean())}
    projection.captured_weights.clear()
    projection.capture = False
    return result


def gradient_norms(policy):
    model = policy.model
    projection = model.encoder_img_feat_input_proj
    groups = {'gate_hidden': projection.gate[0], 'gate_output': projection.gate[2],
              'down': projection.down, 'up': projection.up, 'backbone': model.backbone,
              'act_encoder': model.encoder, 'action_head': model.action_head}
    return {name: sum(float(p.grad.detach().float().square().sum())
                      for p in module.parameters() if p.grad is not None) ** .5
            for name, module in groups.items()}

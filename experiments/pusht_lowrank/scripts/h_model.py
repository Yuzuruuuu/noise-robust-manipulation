"""H training-only pose heads on ACT decoder features or the rank-128 image map."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .common import preserve_rng
from .model import build_model, config, batch_for_model

LEGACY_GROUPS = {
    'H_B50': (False, 0., 50),
    'H_aug': (True, 0., 50),
    'H_pose': (False, .1, 50),
    'H_full': (True, .1, 50),
    'H_B_steps27150': (False, 0., 75),
}
SPATIAL_GROUPS = {
    'H_pose_spatial': LEGACY_GROUPS['H_pose'],
    'H_full_spatial': LEGACY_GROUPS['H_full'],
}
GROUPS = {**LEGACY_GROUPS, **SPATIAL_GROUPS}


class SpatialPoseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(128, 8, 1), nn.ReLU(), nn.Flatten())
        self.readout = nn.Sequential(nn.Linear(8 * 14 * 14, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, features):
        return self.readout(self.visual(features))


def budget(group):
    augmented, weight, epochs = GROUPS[group]
    count = 34704 if augmented else 23136
    batches = math.ceil(count/64)
    return dict(augmented=augmented, pose_weight=weight, epochs=epochs,
                count=count, batches=batches, steps=batches*epochs)


def h_config(group, device='cuda'):
    cfg=config(device); cfg.batch_size=64; cfg.steps=budget(group)['steps']
    return cfg


def make_h(cfg, initialize=True, *, group=None):
    model=build_model(cfg,'B_lowrank',initialize)
    spatial = group in SPATIAL_GROUPS
    with preserve_rng():
        torch.manual_seed(4242 if spatial else 1042)
        head = SpatialPoseHead() if spatial else nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,4))
        model.pose_head = head.to(cfg.policy.device)
    return model


def pose_forward(model, batch):
    captured = []
    spatial = isinstance(model.pose_head, SpatialPoseHead)
    if spatial:
        down = model.encoder_img_feat_input_proj[0]
        hook = down.register_forward_hook(lambda module, args, output: captured.append(output))
    else:
        hook = model.action_head.register_forward_pre_hook(lambda module, args: captured.append(args[0][:, 0, :]))
    policy_batch = {key: value for key, value in batch.items() if key != 'target.object_pose'}
    try:
        prediction, posterior = model(batch_for_model(policy_batch))
    finally:
        hook.remove()
    assert len(captured) == 1 and captured[0].shape[1:] == ((128, 14, 14) if spatial else (512,))
    return prediction, posterior, model.pose_head(captured[0])


def pose_target(raw, *, spatial=False):
    raw = raw.detach()
    xy = raw[:, :2] / 512 if spatial else raw[:, :2] / 256 - 1
    theta = raw[:, 2:3]
    return torch.cat((xy, theta.sin(), theta.cos()), dim=-1)


def pose_objective(model, prediction, raw):
    spatial = isinstance(model.pose_head, SpatialPoseHead)
    target = pose_target(raw, spatial=spatial)
    if spatial:
        position = F.smooth_l1_loss(prediction[:, :2], target[:, :2], reduction='none').mean(-1)
        orientation = (prediction[:, 2:] - target[:, 2:]).square().mean(-1)
        return (position + orientation).mean(), position.mean(), orientation.mean()
    components = (prediction - target).square().mean(0)
    return components.mean(), components[:2].mean(), components[2:].mean()


def training_loss(model,batch,weight):
    prediction,(mu,logvar),pose=pose_forward(model,batch)
    l1=((prediction-batch['action']).abs()*(~batch['action_is_pad']).unsqueeze(-1)).mean()
    kl=(-.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean()
    loss_pose, position, orientation = pose_objective(model, pose, batch['target.object_pose'])
    loss=l1+10*kl
    # Zero-weight controls must leave head gradients None (including clipping/AdamW).
    if weight:
        loss=loss+weight*loss_pose
    return loss,dict(l1=l1.item(),kl=kl.item(),weighted_kl=10*kl.item(),
                     pose_position=position.item(),pose_angle=orientation.item(),
                     pose=loss_pose.item(),weighted_pose=weight*loss_pose.item(),loss=loss.item())


@torch.no_grad()
def latent_zero_diagnostic(model,batch):
    from .common import evaluating
    with evaluating(model):
        _,_,pose=pose_forward(model,{k:v for k,v in batch.items() if k in ('observation.images.top','observation.state')})
    target = pose_target(batch['target.object_pose'], spatial=isinstance(model.pose_head, SpatialPoseHead))
    return dict(training_set_latent_zero_pose_mse=(pose-target).square().mean().item())

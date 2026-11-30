"""H adds a training-only head at the exact input of the unchanged B action head."""
import math
import torch
from torch import nn
from .common import preserve_rng, EXP
from .model import build_model, config, batch_for_model

GROUPS = {
    'H_B50': (False, 0., 50),
    'H_aug': (True, 0., 50),
    'H_pose': (False, .1, 50),
    'H_full': (True, .1, 50),
    'H_B_steps27150': (False, 0., 75),
}


def budget(group):
    augmented, weight, epochs = GROUPS[group]
    count = 34704 if augmented else 23136
    batches = math.ceil(count/64)
    return dict(augmented=augmented, pose_weight=weight, epochs=epochs,
                count=count, batches=batches, steps=batches*epochs)


def h_config(group, device='cuda'):
    cfg=config(device); cfg.batch_size=64; cfg.steps=budget(group)['steps']
    return cfg


def make_h(cfg, initialize=True):
    model=build_model(cfg,'B_lowrank',initialize)
    with preserve_rng():
        torch.manual_seed(1042)
        model.pose_head=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,4)).to(cfg.policy.device)
    return model


def pose_forward(model, batch):
    captured=[]
    hook=model.action_head.register_forward_pre_hook(lambda module,args: captured.append(args[0][:,0,:]))
    try:
        prediction, posterior=model(batch_for_model(batch))
    finally:
        hook.remove()
    assert len(captured)==1 and captured[0].shape[1]==512
    return prediction, posterior, model.pose_head(captured[0])


def pose_target(raw):
    raw=raw.detach()
    return torch.stack((raw[:,0]/256-1,raw[:,1]/256-1,raw[:,2].sin(),raw[:,2].cos()),dim=-1)


def training_loss(model,batch,weight):
    prediction,(mu,logvar),pose=pose_forward(model,batch)
    l1=((prediction-batch['action']).abs()*(~batch['action_is_pad']).unsqueeze(-1)).mean()
    kl=(-.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean()
    components=(pose-pose_target(batch['target.object_pose'])).square().mean(0)
    loss_pose=components.mean(); loss=l1+10*kl
    # Zero-weight controls must leave head gradients None (including clipping/AdamW).
    if weight:
        loss=loss+weight*loss_pose
    return loss,dict(l1=l1.item(),kl=kl.item(),weighted_kl=10*kl.item(),
                     pose_position=components[:2].mean().item(),pose_angle=components[2:].mean().item(),
                     pose=loss_pose.item(),weighted_pose=weight*loss_pose.item(),loss=loss.item())


@torch.no_grad()
def latent_zero_diagnostic(model,batch):
    from .common import evaluating
    with evaluating(model):
        _,_,pose=pose_forward(model,{k:v for k,v in batch.items() if k in ('observation.images.top','observation.state')})
    return dict(training_set_latent_zero_pose_mse=(pose-pose_target(batch['target.object_pose'])).square().mean().item())

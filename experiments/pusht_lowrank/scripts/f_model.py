"""PushT F: per-patch visual VAE; ACT action CVAE is unchanged."""
import torch
from .common import EXP
from .model import build_model, training_loss as act_training_loss
from .e_model import e_config, training_data, lr_at as original_lr, BATCHES
from .f_visual_vae import VisualVAEProjection

GROUP = 'F_vae_latent128'
OUT = EXP / 'runs' / GROUP / 'seed_42'
RUN_ID = 'pusht-f-vae-seed42-v1'
EPOCHS, STEPS = 100, 36200

def f_config():
    cfg = e_config()
    cfg.steps = STEPS
    return cfg


def lr_at(step):
    assert 0 <= step < STEPS
    return original_lr(step) if step < 18100 else 1e-5


def make_f(cfg, initialize=True):
    model = build_model(cfg, 'B_lowrank', initialize=initialize)
    model.encoder_img_feat_input_proj = VisualVAEProjection().to(cfg.policy.device)
    model.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def training_loss(model, batch, group, step, epoch, noise_generator):
    p = model.encoder_img_feat_input_proj
    p.begin(capture=True)
    raw_variance = []
    hook = model.backbone.register_forward_hook(
        lambda module, inputs, output: raw_variance.append(
            output['feature_map'].detach().var((0, 2, 3), unbiased=False).mean().item()))
    try:
        act, values = act_training_loss(model, batch, 'B_lowrank', step, epoch, noise_generator)
    finally:
        hook.remove()
    p.records[0]['dino_feature_variance'] = raw_variance[0]
    assert len(p.losses) == 1, 'PushT requires one unpooled top camera'
    rec, kl = p.losses[0]
    loss = act + rec + 1e-3 * kl
    values.update(act_loss=act.item(), act_kl_weighted=10*values['kl'],
                  visual_reconstruction=rec.item(), visual_kl=kl.item(),
                  visual_kl_weighted=1e-3*kl.item(), loss=loss.item())
    p.losses = []
    return loss, values


def visual_stats(p):
    assert len(p.records) == 1
    return p.records[0]


def grad_stats(model):
    p = model.encoder_img_feat_input_proj
    groups = dict(visual_encoder=p.encoder, visual_mu=p.mu, visual_logvar=p.logvar,
                  visual_projection=p.projection, visual_decoder=p.decoder,
                  backbone=model.backbone, act=model.encoder, action=model.action_head)
    return {k: sum(float(v.grad.detach().square().sum()) for v in m.parameters()
                   if v.grad is not None)**.5 for k,m in groups.items()}

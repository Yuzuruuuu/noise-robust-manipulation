"""Matched 50-epoch PushT A/G experiment: only pretrained vision scale changes."""
import torch
from torch import nn
from .common import EXP, ROOT, preserve_rng
from .model import config, build_model, training_loss
from .e_model import training_data, lr_at, BATCHES
from lerobot.policies.dinoact.modeling_dinoact import DINOv3ACTBackbone

EPOCHS, STEPS = 50, 18100
GROUPS = ('A_full_matched50', 'G_full_dinov3_large')
LARGE = ROOT / 'cache/dinov3-vitl16-pretrain-lvd1689m'

def output(group):
    assert group in GROUPS
    return EXP / 'runs' / group / 'seed_42'

def g_config():
    cfg = config('cpu')
    cfg.steps = STEPS
    assert cfg.batch_size == 64 and cfg.policy.chunk_size == 4
    return cfg

def make_model(cfg, group, device='cuda'):
    assert group in GROUPS
    model = build_model(cfg, 'A_full')
    if group == GROUPS[1]:
        with preserve_rng():
            model.backbone = DINOv3ACTBackbone(str(LARGE), 'sdpa', True, 224)
            assert model.backbone.embed_dim == 1024
            torch.manual_seed(42)
            model.encoder_img_feat_input_proj = nn.Conv2d(1024, 512, 1, bias=True)
    model.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert all(p.requires_grad for p in model.parameters())
    return model.to(device)

def grad_stats(model):
    return {name: float(p.grad.float().norm()) for name,p in model.named_parameters()
            if p.grad is not None and (name.startswith('backbone.') or name.startswith('encoder_img_feat_input_proj.'))}

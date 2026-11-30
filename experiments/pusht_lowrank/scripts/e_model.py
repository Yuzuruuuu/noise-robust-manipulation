"""PushT adaptation of RoboTwin E; historical A-D entry points stay frozen."""
import math
import torch
from torch import nn
from .common import EXP, ROOT, preserve_rng, read_json
from .model import config, build_model
from lerobot.datasets.factory import make_dataset

GROUP = 'E_lowrank_patch_weight'
OUT = EXP / 'runs' / GROUP / 'seed_42'
EPOCHS, BATCHES, STEPS = 50, 362, 18100
RUN_ID = 'pusht-e-seed42-v1'


class PatchWeightProjection(nn.Sequential):
    """RMS is applied by FeatureACT.encode, before this module, exactly once."""
    def __init__(self, base):
        super().__init__(*list(base.children()))
        with preserve_rng():
            torch.manual_seed(42)
            self.gate = nn.Sequential(nn.Conv2d(128, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
            nn.init.zeros_(self.gate[2].weight)
            nn.init.zeros_(self.gate[2].bias)
            self.gate.to(device=base[0].weight.device, dtype=base[0].weight.dtype)
        self.capture = False
        self.last_weights = None
        self.intervention = 'normal'

    def forward(self, x):
        h = self[0](x)
        w = 2 * torch.sigmoid(self.gate(h))
        if self.capture:
            self.last_weights = w.detach()
        if self.intervention == 'ones':
            w = torch.ones_like(w)
        elif self.intervention == 'mean':
            w = w.mean((-2, -1), keepdim=True).expand_as(w)
        elif self.intervention == 'shuffle':
            indices = torch.randperm(w.shape[-2] * w.shape[-1], generator=torch.Generator().manual_seed(42))
            w = w.flatten(-2)[..., indices.to(w.device)].reshape_as(w)
        elif self.intervention != 'normal':
            raise ValueError(self.intervention)
        return self[1](h) * w


def e_config():
    cfg = config()
    cfg.steps = STEPS
    assert cfg.batch_size == 64 and cfg.policy.chunk_size == 4
    assert not cfg.policy.pre_norm and not cfg.policy.use_amp
    return cfg


def training_data(cfg):
    # Reuse B's already frozen training input. No validation dataset is loaded,
    # no new split is made, and all 23,136 training frames are used each epoch.
    dataset = make_dataset(cfg)
    assert len(dataset) == 23136
    return dataset


def make_e(cfg, initialize=True):
    model = build_model(cfg, 'B_lowrank', initialize=initialize)
    model.encoder_img_feat_input_proj = PatchWeightProjection(model.encoder_img_feat_input_proj)
    model.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert sum(p.numel() for p in model.encoder_img_feat_input_proj.gate.parameters()) == 8321
    assert all(p.requires_grad for p in model.parameters())
    return model


def lr_at(step):
    assert 0 <= step < STEPS
    return 1e-5 + .5 * (1e-4 - 1e-5) * (1 + math.cos(math.pi * step / (STEPS - 1)))


def weight_stats(projection):
    w = projection.last_weights.float().flatten(1)
    qs = torch.quantile(w.flatten(), torch.tensor([.05, .5, .95], device=w.device))
    return dict(mean=float(w.mean()), spatial_std=float(w.std(1, unbiased=False).mean()),
                q05=float(qs[0]), q50=float(qs[1]), q95=float(qs[2]),
                below_0_1=float((w < .1).float().mean()), above_1_9=float((w > 1.9).float().mean()))


def grad_stats(model):
    p = model.encoder_img_feat_input_proj
    groups = dict(gate_hidden=p.gate[0], gate_output=p.gate[2], down=p[0], up=p[1],
                  backbone=model.backbone, act=model.encoder, action=model.action_head)
    return {k: sum(float(p.grad.detach().square().sum()) for p in v.parameters() if p.grad is not None)**.5
            for k, v in groups.items()}

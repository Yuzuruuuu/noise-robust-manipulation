"""Isolated I model factory, preserving the B initialization and shared code snapshot."""

import sys

import torch
from torch import nn

from .i_protocol import ROOT, validate_config


class RMSFullProjection(nn.Module):
    """保留公共初始化的完整仿射投影，不分解、不截断通道。"""

    def __init__(self, full, epsilon=1e-6):
        super().__init__()
        if full.kernel_size != (1, 1) or full.groups != 1 or epsilon <= 0:
            raise ValueError("Expected dense 1x1 projection and positive RMS epsilon")
        self.epsilon = epsilon
        self.full = full

    def forward(self, features):
        normalized = features * torch.rsqrt(features.square().mean(dim=1, keepdim=True) + self.epsilon)
        return self.full(normalized)


class RMSLowRankProjection(nn.Module):
    """每个 patch 先做无参数 RMS，再经共享的两层线性通道瓶颈。"""

    def __init__(self, channels=384, rank=128, output=512, epsilon=1e-6):
        super().__init__()
        if not 0 < rank <= min(channels, output) or epsilon <= 0:
            raise ValueError("Invalid rank or RMS epsilon")
        self.epsilon = epsilon
        self.down = nn.Conv2d(channels, rank, 1, bias=False)
        self.up = nn.Conv2d(rank, output, 1, bias=True)

    @classmethod
    def from_full_projection(cls, full, rank=128, epsilon=1e-6):
        if full.kernel_size != (1, 1) or full.bias is None or full.groups != 1:
            raise ValueError("Expected a dense affine 1x1 ACT projection")
        # Preserve the model RNG while constructing factors. The SVD reads weights only.
        with torch.random.fork_rng(devices=[]):
            result = cls(full.in_channels, rank, full.out_channels, epsilon)
        weight = full.weight.detach().cpu().double()[:, :, 0, 0]
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        root = s[:rank].sqrt()
        with torch.no_grad():
            result.down.weight.copy_((root[:, None] * vh[:rank])[:, :, None, None])
            result.up.weight.copy_((u[:, :rank] * root)[:, :, None, None])
            result.up.bias.copy_(full.bias.detach().cpu())
        return result.to(device=full.weight.device, dtype=full.weight.dtype)

    def forward(self, features):
        normalized = features * torch.rsqrt(features.square().mean(dim=1, keepdim=True) + self.epsilon)
        return self.project_normalized(normalized)

    def project_normalized(self, normalized):
        return self.up(self.down(normalized))


class RMSPatchWeightProjection(RMSLowRankProjection):
    """B's unchanged content path plus a shared, initially identity gate."""

    @classmethod
    def from_lowrank(cls, base, hidden=64, seed=42):
        # Reuse factors verbatim. Do not initialize a second content projection.
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.epsilon = base.epsilon
        result.down, result.up = base.down, base.up
        # Gate construction is CPU-only; seed only its local CPU RNG. CUDA RNG
        # is neither seeded nor consumed, including on multi-GPU hosts.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            result.gate = nn.Sequential(nn.Conv2d(base.down.out_channels, hidden, 1),
                                        nn.GELU(), nn.Conv2d(hidden, 1, 1))
            nn.init.zeros_(result.gate[2].weight)
            nn.init.zeros_(result.gate[2].bias)
        result.gate.to(device=base.down.weight.device, dtype=base.down.weight.dtype)
        result.capture = False
        result.captured_weights = []
        result.intervention = 'normal'
        return result

    def project_normalized(self, normalized):
        h = self.down(normalized)
        weights = 2 * torch.sigmoid(self.gate(h))
        if self.intervention == 'ones':
            weights = torch.ones_like(weights)
        elif self.intervention == 'mean':
            weights = weights.mean(dim=(-2, -1), keepdim=True).expand_as(weights)
        elif self.intervention == 'shuffle':
            generator = torch.Generator(device=weights.device).manual_seed(42)
            order = torch.randperm(weights.shape[-2] * weights.shape[-1],
                                   generator=generator, device=weights.device)
            weights = weights.flatten(2)[:, :, order].reshape_as(weights)
        elif self.intervention != 'normal':
            raise ValueError('Unknown gate intervention')
        if self.capture:
            self.captured_weights.append(weights.detach())
        return weights * self.up(h)


def build_policy(config, device="cpu"):
    validate_config(config)
    sys.path.insert(0, str((ROOT / config.get("lerobot_source", "third_party/lerobot/src")).resolve()))
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.dinoact.configuration_dinoact import DINOACTConfig
    from lerobot.policies.dinoact.modeling_dinoact import DINOACTPolicy, DINOv3ACTBackbone

    m, t = config["model"], config["training"]
    inputs = {f"observation.images.{camera}": PolicyFeature(
        type=FeatureType.VISUAL, shape=(3, m["image_size"], m["image_size"]))
        for camera in config["cameras"]}
    inputs["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(m["state_dim"],))
    cfg = DINOACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(m["action_dim"],))},
        dinov3_model_id=str((ROOT / config["backbone"]).resolve()),
        dinov3_image_size=m["image_size"], chunk_size=m["chunk_size"],
        n_action_steps=m["n_action_steps"], dim_model=m["dim_model"], n_heads=m["n_heads"],
        n_encoder_layers=m["n_encoder_layers"], n_decoder_layers=m["n_decoder_layers"],
        dim_feedforward=m["dim_feedforward"], latent_dim=m["latent_dim"], dropout=m["dropout"],
        use_rot6d_chordal_loss=False, temporal_ensemble_coeff=None, kl_weight=t["kl_weight"],
        optimizer_lr=t["lr_start"], optimizer_lr_backbone=t["lr_start"],
        optimizer_weight_decay=t["weight_decay"], device=device, push_to_hub=False)
    is_g = config['method'] == 'G_full_dinov3_large'
    if is_g:
        # Construct the exact A initialization, including its random stream.
        cfg.dinov3_model_id = str((ROOT / config['initialization_backbone']).resolve())
    policy = DINOACTPolicy(cfg)
    if is_g:
        cfg.dinov3_model_id = str((ROOT / config['backbone']).resolve())
        with torch.random.fork_rng(devices=[]):
            policy.model.backbone = DINOv3ACTBackbone(
                model_id=cfg.dinov3_model_id,
                attn_implementation=cfg.dinov3_attn_implementation,
                interpolate_images=cfg.dinov3_interpolate_images,
                image_size=cfg.dinov3_image_size)
            torch.random.default_generator.manual_seed(config['training']['seed'])
            policy.model.encoder_img_feat_input_proj = nn.Conv2d(1024, 512, 1, bias=True)
        bc = policy.model.backbone.model.config
        if (bc.model_type, bc.hidden_size, bc.patch_size, bc.num_hidden_layers,
                bc.num_attention_heads) != ('dinov3_vit', 1024, 16, 24, 16):
            raise ValueError('G requires DINOv3 ViT-L/16')
    full = policy.model.encoder_img_feat_input_proj
    if full.in_channels != (1024 if is_g else 384) or full.out_channels != 512:
        raise ValueError("Protocol requires DINOv3 ViT-S/16 (384) and ACT dim_model=512")
    if config["method"] in ("A_full", "G_full_dinov3_large"):
        policy.model.encoder_img_feat_input_proj = RMSFullProjection(full, m["rms_epsilon"])
    else:
        policy.model.encoder_img_feat_input_proj = RMSLowRankProjection.from_full_projection(
            full, m["rank"], m["rms_epsilon"])
        if config['method'] == 'E_lowrank_patch_weight':
            policy.model.encoder_img_feat_input_proj = RMSPatchWeightProjection.from_lowrank(
                policy.model.encoder_img_feat_input_proj, m['patch_weight']['hidden'],
                m['patch_weight']['seed'])
            if cfg.pre_norm:
                raise ValueError('E requires the B post-norm transformer')
    if config['method'] == 'F_vae_latent128':
        from .visual_vae import VisualVAEProjection
        policy.model.encoder_img_feat_input_proj = VisualVAEProjection(
            seed=m['visual_vae']['seed'], epsilon=m['rms_epsilon'])
    if m["activation_checkpointing"] == "backbone_non_reentrant":
        from torch.utils.checkpoint import checkpoint
        backbone = policy.model.backbone
        original = backbone.forward

        def checkpointed(*args, **kwargs):
            if backbone.training and torch.is_grad_enabled():
                return checkpoint(original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
            return original(*args, **kwargs)

        backbone.forward = checkpointed
    elif m["activation_checkpointing"] is not None:
        raise ValueError("Unknown activation checkpointing mode")
    if config.get('common_initialization_reference'):
        # H's CPU LAPACK build differs from the original server at one FP32 ULP
        # in one SVD factor element. Pin only that untrained factor to make I/H
        # common initialization bitwise identical; never read trained weights.
        from .io_utils import sha256
        from .i_runtime import model_hashes
        pin = config['common_initialization_reference']
        reference_path = ROOT / pin['path']
        if sha256(reference_path) != pin['sha256']:
            raise ValueError('Common initialization reference fingerprint mismatch')
        reference = torch.load(reference_path, map_location='cpu', weights_only=True)
        if (reference['kind'] != 'seed42_untrained_H_common_initialization_reference'
                or reference['seed'] != t['seed'] or config['method'] not in ('B_lowrank', 'I_lowrank_augmentation_bbox')):
            raise ValueError('Invalid untrained initialization reference')
        if sha256(ROOT / config['backbone'] / 'model.safetensors') != reference['backbone_model_sha256']:
            raise ValueError('Initialization backbone mismatch')
        initial = model_hashes(policy)
        key = 'model.encoder_img_feat_input_proj.down.weight'
        if {k: v for k, v in initial.items() if k != key} != {
                k: v for k, v in reference['parameter_hashes'].items() if k != key}:
            raise ValueError('Common initialization differs beyond documented SVD rounding')
        down = policy.model.encoder_img_feat_input_proj.down.weight
        expected = reference['down_weight'].to(down)
        delta = (down.detach() - expected).abs()
        count, maximum = int((delta != 0).sum()), float(delta.max())
        if count > 1 or maximum > 2e-10:
            raise ValueError('SVD difference exceeds the measured one-element rounding difference')
        with torch.no_grad():
            down.copy_(expected)
        if model_hashes(policy) != reference['parameter_hashes']:
            raise ValueError('Pinned common initialization does not exactly match H')
        policy.initialization_reference_audit = {'reference_sha256': pin['sha256'],
            'all_common_parameters_match_H': True, 'adjusted_elements': count, 'max_abs_adjustment': maximum}
    if config['method'] == 'I_lowrank_augmentation_bbox':
        from .i_bbox import attach_bbox
        attach_bbox(policy, m['bbox']['seed'])
    return policy.to(device)

"""DINOv3 + RMS + StableVLA IB-Adapter + the unchanged ACT/VAE."""
import torch
from torch.utils.data import DataLoader
from .common import ROOT, EXP, IMAGE, BATCH_SIZE, STEPS, TRAIN_FRAMES, K, read_json
from .architecture import FeatureACT
from .ib_adapter import IBAdapter2d
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES


def config(device='cuda'):
    cfg = TrainPipelineConfig.from_pretrained(EXP / 'configs/train.json')
    method = read_json(EXP / 'configs/method.json')
    if (method['epochs'], method['seed'], method['batch_size'], method['train_frames'],
            method['validation_enabled']) != (100, 42, BATCH_SIZE, TRAIN_FRAMES, False):
        raise ValueError('method.json differs from the fixed training protocol')
    expected_adapter = dict(vision_dim=384, output_dim=512, num_heads=16, mlp_ratio=4.,
                            clean_dropout=.3, gate=.3, gate_trainable=False)
    if method['adapter'] != expected_adapter or method['patch_rms_epsilon'] != 1e-6:
        raise ValueError('method.json differs from the fixed official adapter port')
    if cfg.batch_size != BATCH_SIZE or cfg.steps != STEPS:
        raise ValueError('This experiment fixes batch=64 and 100 epochs / 36,200 updates')
    if (cfg.policy.chunk_size, cfg.policy.n_action_steps, cfg.policy.n_obs_steps) != (K, K, 1):
        raise ValueError('Expected one observation and a four-step action chunk')
    cfg.dataset.root = str(ROOT / cfg.dataset.root)
    cfg.policy.dinov3_model_id = str(ROOT / cfg.policy.dinov3_model_id)
    cfg.policy.device = device
    return cfg


def dataset(cfg):
    # Reuse the exact 185-trajectory training membership; no validation loader.
    train = make_dataset(cfg)
    if len(train) != TRAIN_FRAMES or train.meta.total_episodes != 185:
        raise ValueError('PushT training split differs from pusht_lowrank')
    return train


def loader(train, cfg, indices=None, seed=42):
    return DataLoader(train, batch_size=cfg.batch_size, sampler=indices,
                      num_workers=cfg.num_workers, drop_last=False,
                      pin_memory=cfg.policy.device.startswith('cuda'),
                      generator=torch.Generator().manual_seed(seed))


def processors(cfg, train=None):
    if train is not None:
        return make_pre_post_processors(cfg.policy, dataset_stats=train.meta.stats)
    # Evaluation restores frozen training statistics without opening training data.
    return make_pre_post_processors(
        cfg.policy, pretrained_path=EXP / 'configs/processors',
        preprocessor_overrides={'device_processor': {'device': cfg.policy.device}})


def build_model(cfg, initialize=True):
    model = FeatureACT(cfg.policy)
    method = read_json(EXP / 'configs/method.json')
    adapter = method['adapter']
    model.encoder_img_feat_input_proj = IBAdapter2d(
        adapter['vision_dim'], adapter['output_dim'], adapter['clean_dropout'])
    if initialize:
        model.load_state_dict(torch.load(EXP / 'configs/initial_model.pt',
                                        map_location='cpu', weights_only=True))
    return model.to(cfg.policy.device)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .999),
                             eps=1e-8, weight_decay=1e-4)


def observation_batch(batch):
    return {OBS_IMAGES: [batch[IMAGE]], 'observation.state': batch['observation.state']}


def masked_l1(prediction, target, is_pad):
    # Match pusht_lowrank: zero padding, then mean over the fixed B x 4 x 2 window.
    return ((prediction - target).abs() * (~is_pad).unsqueeze(-1)).mean()


def training_loss(model, batch):
    prediction, (mu, logvar) = model({**batch, **observation_batch(batch)})
    l1 = masked_l1(prediction, batch['action'], batch['action_is_pad'])
    kl = (-.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
    loss = l1 + model.config.kl_weight * kl
    return loss, {'l1': l1.item(), 'kl': kl.item(), 'loss': loss.item()}


class Predictor:
    def __init__(self, model, pre, post):
        self.model, self.pre, self.post = model, pre, post
        self.forward_count = 0

    def reset(self):
        self.model.eval()
        self.forward_count = 0

    @torch.inference_mode()
    def batch(self, batch):
        self.model.eval()
        obs = self.pre({IMAGE: batch[IMAGE], 'observation.state': batch['observation.state']})
        actions = self.model(observation_batch(obs))[0]
        self.forward_count += 1
        return self.post(actions).cpu()

    def __call__(self, rgb, state):
        batch = {IMAGE: torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None] / 255,
                 'observation.state': torch.from_numpy(state.copy())[None]}
        return self.batch(batch)[0].numpy()

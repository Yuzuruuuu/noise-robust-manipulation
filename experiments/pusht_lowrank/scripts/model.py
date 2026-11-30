"""Four methods, common initialization, masked losses and deployment prediction."""
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from .common import (ROOT, EXP, IMAGE, GROUPS, K, evaluating, preserve_rng,
                     consistency_weight, read_json)
from .architecture import FeatureACT
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES

def config(device='cuda'):
    cfg = TrainPipelineConfig.from_pretrained(EXP / 'configs/train.json')
    cfg.dataset.root = str(ROOT / cfg.dataset.root)
    cfg.policy.dinov3_model_id = str(ROOT / cfg.policy.dinov3_model_id)
    cfg.policy.device = device
    return cfg

def datasets(cfg):
    train = make_dataset(cfg)
    val = LeRobotDataset('local/pusht_act_validation', root=ROOT / 'data/pusht_lerobot/validation',
                         delta_timestamps={'action': [i / 10 for i in range(K)]}, video_backend='pyav')
    assert len(train) == 23136 and len(val) == 2514
    return train, val

def loader(dataset, cfg, indices=None, seed=42):
    # Explicit deterministic indices allow exact mid-epoch restart. Worker seeds
    # are isolated from the model RNG; this dataset has no stochastic transforms.
    return DataLoader(dataset, batch_size=cfg.batch_size, sampler=indices,
                      num_workers=cfg.num_workers, drop_last=False, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed))

def processors(cfg, train):
    return make_pre_post_processors(cfg.policy, dataset_stats=train.meta.stats)

def batch_for_model(batch):
    return {**batch, OBS_IMAGES: [batch[IMAGE]]}

def observation_batch(batch):
    # Whitelist, so labels and padding cannot enter the deployment path.
    return {OBS_IMAGES: [batch[IMAGE]], 'observation.state': batch['observation.state']}

def build_model(cfg, group, initialize=True):
    model = FeatureACT(cfg.policy)
    if initialize:
        state = torch.load(EXP / 'configs/common_initialization.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state)
    if GROUPS[group][0]:
        full = model.encoder_img_feat_input_proj
        # Keep construction/SVD from disturbing the training random stream.
        with preserve_rng():
            down, up = nn.Conv2d(384, 128, 1, bias=False), nn.Conv2d(128, 512, 1, bias=True)
            if initialize:
                u, s, vh = torch.linalg.svd(full.weight.detach()[:, :, 0, 0].double(), full_matrices=False)
                root = s[:128].sqrt()
                with torch.no_grad():
                    down.weight.copy_((root[:, None] * vh[:128]).float()[:, :, None, None])
                    up.weight.copy_((u[:, :128] * root).float()[:, :, None, None])
                    up.bias.copy_(full.bias)
            model.encoder_img_feat_input_proj = nn.Sequential(down, up)
    return model.to(cfg.policy.device)

def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=1e-4)

def sample_noise(x, indices, epoch, generator, sigma=.05, rho=.5, seed=42):
    """Keyed by training seed, epoch and source index, independent of ACT RNG."""
    noise = []
    for index in indices:
        generator.manual_seed((seed * 1000000007 + epoch * 1000003 + int(index)) % (2**63 - 1))
        shared = torch.randn((x.shape[1], 1, 1), generator=generator)
        local = torch.randn(x.shape[1:], generator=generator)
        noise.append(sigma * (rho**.5 * shared + (1-rho)**.5 * local))
    return torch.stack(noise).to(x.device)

def deterministic_actions(model, features, batch):
    with evaluating(model):
        return model.forward_features(features, observation_batch(batch))[0]

def consistency_loss(model, features, batch, delta, sigma=.05):
    # At sigma=0 the check measures absolute discrepancy without dividing by zero.
    with evaluating(model):
        obs = observation_batch(batch)
        with torch.no_grad():
            reference = model.forward_features(features, obs)[0]
        plus = model.forward_features([features[0] + delta], obs)[0]
        minus = model.forward_features([features[0] - delta], obs)[0]
        valid = (~batch['action_is_pad']).unsqueeze(-1).expand_as(plus)
        loss = ((plus-reference).square() + (minus-reference).square())[valid].mean()
        loss = loss / (2 * sigma**2 if sigma else 2)
    return loss

def training_loss(model, batch, group, step, epoch, noise_generator, weight_override=None):
    _, features = model.encode([batch[IMAGE]])
    prediction, (mu, logvar) = model.forward_features(features, batch_for_model(batch))
    # Upstream L1: padding zeroed, then mean over fixed B x 4 x 2.
    l1 = ((prediction-batch['action']).abs() * (~batch['action_is_pad']).unsqueeze(-1)).mean()
    kl = (-.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
    loss = l1 + 10 * kl
    weight = consistency_weight(step) if GROUPS[group][1] else 0.
    if weight_override is not None:
        weight = weight_override
    cons = loss.new_zeros(())
    if weight:
        delta = sample_noise(features[0], batch['index'].tolist(), epoch, noise_generator)
        cons = consistency_loss(model, features, batch, delta)
        loss = loss + weight * cons
    return loss, {'l1': l1.item(), 'kl': kl.item(), 'consistency': cons.item(),
                  'weighted_consistency': weight * cons.item(), 'lambda': weight, 'loss': loss.item()}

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
        batch = {IMAGE: torch.from_numpy(rgb.copy()).permute(2,0,1).float()[None] / 255,
                 'observation.state': torch.from_numpy(state.copy())[None]}
        return self.batch(batch)[0].numpy()

@torch.inference_mode()
def validate(predictor, val, cfg):
    total, count = 0., 0
    for batch in loader(val, cfg):
        pred = predictor.batch(batch)
        valid = (~batch['action_is_pad']).unsqueeze(-1).expand_as(pred)
        total += float((pred-batch['action']).abs()[valid].sum())
        count += int(valid.sum())
    return total/count

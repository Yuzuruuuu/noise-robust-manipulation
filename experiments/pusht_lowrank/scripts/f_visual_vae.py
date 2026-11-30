"""F's shared per-patch visual VAE, with checkpointed independent sampling RNG."""
import torch
from torch import nn


class VisualVAEProjection(nn.Module):
    def __init__(self, seed=42, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.encoder = nn.Sequential(nn.Conv2d(384, 256, 1), nn.GELU())
            self.mu = nn.Conv2d(256, 128, 1)
            self.logvar = nn.Conv2d(256, 128, 1)
            self.projection = nn.Conv2d(128, 512, 1)
            self.decoder = nn.Sequential(nn.Conv2d(128, 256, 1), nn.GELU(), nn.Conv2d(256, 384, 1))
            nn.init.zeros_(self.logvar.weight)
            nn.init.zeros_(self.logvar.bias)
        # CPU RNG is portable across devices and never consumes ACT's RNG.
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.capture = False
        self.intervention = 'normal'
        self.records = []
        self.losses = []

    def get_extra_state(self):
        return {'visual_rng': self.generator.get_state()}

    def set_extra_state(self, state):
        self.generator.set_state(state['visual_rng'].cpu())

    def begin(self, capture=False):
        self.capture = capture
        self.records = []
        self.losses = []

    def forward(self, features):
        # FeatureACT.encode already applies RMS normalization exactly once.
        x = features
        h = self.encoder(x)
        mu, raw = self.mu(h), self.logvar(h)
        logvar = raw.clamp(-10, 10)
        std = (0.5 * logvar).exp()
        z = mu
        if self.training:
            noise = torch.randn(mu.shape, generator=self.generator, dtype=mu.dtype).to(mu.device)
            z = mu + std * noise
        if self.intervention == 'zero':
            z = torch.zeros_like(z)
        elif self.intervention != 'normal':
            raise ValueError(self.intervention)
        if self.training or self.capture:
            reconstruction = self.decoder(z)
            rec = (reconstruction - x.detach()).square().mean()
            kl_elements = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
            if self.training:
                self.losses.append((rec, kl_elements.mean()))
            if self.capture:
                with torch.no_grad():
                    self.records.append({
                        'reconstruction_mse': rec.item(), 'mu_mean': mu.mean().item(),
                        'mu_variance': mu.var(unbiased=False).item(),
                        'posterior_std': std.mean().item(),
                        'kl_per_dimension': kl_elements.mean((0, 2, 3)).tolist(),
                        'logvar_clamped_fraction': ((raw < -10) | (raw > 10)).float().mean().item(),
                        'normalized_feature_variance': x.var((0, 2, 3), unbiased=False).mean().item(),
                        'latent_shape': list(mu.shape), 'output_shape': [mu.shape[0], 512, *mu.shape[2:]]})
        return self.projection(z)

"""Official StableVLA Fused IB-Adapter, adapted only at the tensor boundary.

The unmodified MIT-licensed channel attention and projector are vendored in
../vendor/nn_utils.py. Use drop_prob=.3 to match the released VLA finetuning
PrismaticProjector, rather than nn_utils.py's VLM pretraining default of zero.
No information-bottleneck KL penalty is present in that upstream implementation.
"""
from ..vendor.nn_utils import FusedFANProjector


class IBAdapter2d(FusedFANProjector):
    def __init__(self, vision_dim=384, output_dim=512, clean_dropout=.3):
        if output_dim % 16:
            raise ValueError('The official channel attention uses 16 heads')
        super().__init__(vision_dim, output_dim, drop_prob=clean_dropout)
        self.vision_dim = vision_dim
        self.output_dim = output_dim

    def forward(self, features):
        if features.ndim != 4 or features.shape[1] != self.vision_dim:
            raise ValueError(f'Expected BCHW with C={self.vision_dim}, got {features.shape}')
        b, _, h, w = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        projected = super().forward(tokens)
        return projected.transpose(1, 2).reshape(b, self.output_dim, h, w)

"""Paths and reproducibility for the frozen PushT protocol; no imports from historical entry points."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
IMAGE = 'observation.images.top'
GROUPS = {'A_full': (False, False), 'B_lowrank': (True, False),
          'C_consistency': (False, True), 'D_lowrank_consistency': (True, True)}
EPOCHS, BATCH_SIZE, TRAIN_FRAMES, K = 100, 64, 23136, 4
BATCHES = math.ceil(TRAIN_FRAMES / BATCH_SIZE)
STEPS = EPOCHS * BATCHES
WARMUP_STEPS = 5 * BATCHES
CONDITIONS = ['original', 'color_native', 'texture_native']
for key, value in {'HF_HOME': str(ROOT / 'cache/huggingface-lerobot'),
                   'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                   'DINOV3_LOCAL_FILES_ONLY': '1', 'WANDB_MODE': 'disabled',
                   'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy',
                   'PYGAME_HIDE_SUPPORT_PROMPT': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}.items():
    os.environ.setdefault(key, value)

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def configure(seed=42):
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    seed_all(seed)

def rng_state():
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])

@contextlib.contextmanager
def preserve_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)

@contextlib.contextmanager
def evaluating(module):
    states = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for m, training in states:
            m.training = training

@contextlib.contextmanager
def lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.write(str(os.getpid()))
        f.flush()
        yield

def learning_rate(step):
    if not 0 <= step < STEPS:
        raise ValueError(step)
    return 1e-5 + .5 * (1e-4 - 1e-5) * (1 + math.cos(math.pi * step / (STEPS - 1)))

def consistency_weight(step):
    return .1 * min(1., (step + 1) / WARMUP_STEPS)

def run_dir(group):
    assert group in GROUPS
    return EXP / 'runs' / group / 'seed_42'

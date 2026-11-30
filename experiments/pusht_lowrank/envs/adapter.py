"""Native background is painted before all task objects; physics is unchanged."""
import cv2
import numpy as np
from ..scripts.common import EXP, read_json
from .pusht import PushTEnv, pymunk_to_shapely

def background(condition, seed):
    spec = read_json(EXP / 'configs/evaluation.json')
    if condition not in spec['conditions']:
        raise ValueError(condition)
    if condition == 'original':
        return None
    rng = np.random.default_rng(seed)
    color = np.array(spec['palette'][rng.integers(len(spec['palette']))], dtype=np.float32)
    rgb = np.broadcast_to(color, (512,512,3)).copy()
    if condition == 'texture_native':
        noise = rng.uniform(-1, 1, (12,12)).astype(np.float32)
        texture = cv2.resize(noise, (512,512), interpolation=cv2.INTER_CUBIC)
        rgb += np.clip(texture, -1, 1)[...,None] * 14
    return np.rint(rgb).clip(0,255).astype(np.uint8)

class PushTAdapter:
    def __init__(self, condition='original', appearance_seed=0):
        self.env = PushTEnv(render_size=224, render_action=False)
        self.env.native_background = background(condition, appearance_seed)
        assert self.env.sim_hz == 100 and self.env.control_hz == 10
        self.steps = 0

    def state(self):
        env = self.env
        return np.array([*env.agent.position, *env.block.position, env.block.angle], dtype=np.float64)

    def coverage(self):
        env = self.env
        target = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
        block = pymunk_to_shapely(env.block, env.block.shapes)
        return float(block.intersection(target).area / target.area)

    def observation(self):
        return self.env.render(mode='rgb_array'), self.state()[:2].astype(np.float32)

    def reset(self, seed, expected=None):
        self.env.seed(int(seed))
        self.env.reset()
        self.steps = 0
        if expected is not None:
            np.testing.assert_allclose(self.state(), expected, atol=1e-10, rtol=0)
        return self.observation()

    def step(self, action):
        if self.steps >= 300:
            raise RuntimeError('Step after fixed horizon')
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (2,) and np.isfinite(action).all()
        _, _, terminated, _ = self.env.step(action)
        self.steps += 1
        return self.observation(), self.coverage(), bool(terminated), self.steps == 300

    def close(self):
        self.env.close()

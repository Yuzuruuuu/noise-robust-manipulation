"""固定 RoboTwin 的子进程配置；不修改上游文件。"""

import importlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

from .protocol import EXP, ROOT


def initialize_backend(config):
    robotwin = (ROOT / config["agentic_root"] / "third_party/RoboTwin").resolve()
    os.chdir(robotwin)
    sys.path.insert(0, str(robotwin))
    sys.path.insert(0, str(robotwin / "scripts"))
    import sapien
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    device = sapien.Device(config.get("render_device", "cuda:0"))
    expected = config.get("render_pci")
    if expected and device.pci_string.lower().split(":")[-2:] != expected.lower().split(":")[-2:]:
        raise RuntimeError(f"Unexpected render device: {device.pci_string}")
    # Engine.create_scene in SAPIEN's compatibility wrapper looks up this factory.
    engine_module = importlib.import_module("sapien.wrapper.engine")
    original_scene = engine_module.Scene

    class CountedScene(original_scene):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.physics_steps = 0

        def step(self):
            super().step()
            self.physics_steps += 1

    def bound_scene(*args, **kwargs):
        if not args and "systems" not in kwargs:
            kwargs["systems"] = [sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)]
        return CountedScene(*args, **kwargs)

    engine_module.Scene = bound_scene
    original_denoiser = sapien.render.set_ray_tracing_denoiser
    sapien.render.set_ray_tracing_denoiser = lambda _: original_denoiser(config["evaluation"]["denoiser"])
    print(f"RoboTwin renderer: {device.name} PCI={device.pci_string}", flush=True)
    return robotwin


def task_arguments(config, output, evaluation=False):
    root = Path.cwd()
    args = yaml.safe_load((EXP / "configs/collection.yml").read_text())
    args.update(task_name=config["task"], task_config=config["version"],
                save_path=str(Path(output).resolve()), eval_mode=evaluation,
                eval_video_save_dir=None, need_plan=True, save_data=False)
    embodiment = root / "assets/embodiments/aloha-agilex"
    robot = yaml.safe_load((embodiment / "config.yml").read_text())
    args.update(left_robot_file=str(embodiment), right_robot_file=str(embodiment),
                left_embodiment_config=robot, right_embodiment_config=robot,
                dual_arm_embodied=True, embodiment_name="aloha-agilex")
    return args


def make_task(config):
    module = importlib.import_module(f"envs.{config['task']}")
    return getattr(module, config["task"])()


def seed_scene(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def snapshot(task):
    import sapien
    result = {"objects": {}, "robot": {}, "cameras": {}}
    for name in ("cup", "coaster"):
        actor = getattr(task, name)
        pose = actor.get_pose()
        body = actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        result["objects"][name] = {
            "pose": [*map(float, pose.p), *map(float, pose.q)],
            "linear_velocity": body.linear_velocity.tolist() if body is not None else [0.] * 3,
            "angular_velocity": body.angular_velocity.tolist() if body is not None else [0.] * 3}
    for side in ("left", "right"):
        entity = getattr(task.robot, f"{side}_entity")
        result["robot"][side] = {"qpos": entity.get_qpos().tolist(), "qvel": entity.get_qvel().tolist(),
                                  "pose": [*map(float, entity.get_pose().p), *map(float, entity.get_pose().q)]}
    obs = task.get_obs()["observation"]
    for name in ("head_camera", "left_camera", "right_camera"):
        result["cameras"][name] = {k: np.asarray(v).tolist() for k, v in obs[name].items()
                                   if k in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl", "intrinsic_matrix")}
    return result


def close_task(task):
    if hasattr(task, "scene") and task.scene is not None:
        task.close_env(clear_cache=True)


def assert_same_snapshot(actual, expected, path="root"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise RuntimeError(f"Snapshot keys differ: {path}")
        for key in expected:
            assert_same_snapshot(actual[key], expected[key], f"{path}/{key}")
    elif not np.allclose(actual, expected, rtol=0, atol=1e-6):
        raise RuntimeError(f"Initial state mismatch: {path}")

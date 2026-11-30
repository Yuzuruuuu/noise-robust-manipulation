"""在指定 GPU 上验收 SAPIEN/OptiX、三相机与扰动层；不代表杯子任务成功。"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .corruptions import RGBCorruptor
from .protocol import conditions, read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-device", default="cuda:0")
    parser.add_argument("--expected-pci", required=True)
    args = parser.parse_args()
    import sapien

    device = sapien.Device(args.render_device)
    pci = device.pci_string
    normalize_pci = lambda value: value.lower().split(":")[-2:]
    if pci is None or normalize_pci(pci) != normalize_pci(args.expected_pci):
        raise RuntimeError(f"Renderer device mismatch: {pci} != {args.expected_pci}")
    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("optix")
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])
    scene.set_timestep(1 / 250)
    scene.add_ground(0)
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 1, -1], [1, 1, 1])
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[0.1, 0.1, 0.1])
    builder.add_box_visual(half_size=[0.1, 0.1, 0.1], material=[0.8, 0.1, 0.1])
    cube = builder.build(name="runtime_check_cube")
    cube.set_pose(sapien.Pose([0, 0, 0.5]))
    cameras = []
    for name, y in zip(read_config("experiment.json")["cameras"], (0, -0.15, 0.15)):
        camera = scene.add_camera(name, 320, 240, 1.0, 0.01, 10)
        camera.set_pose(sapien.Pose([-1, y, 0.3], [1, 0, 0, 0]))
        cameras.append(camera)
    for _ in range(250):
        scene.step()
    if not 0.05 < cube.get_pose().p[2] < 0.2:
        raise RuntimeError("Rigid-body simulation failed")
    scene.update_render()
    args.output.mkdir(parents=True, exist_ok=True)
    views = {}
    for camera in cameras:
        camera.take_picture()
        rgba = camera.get_picture("Color")
        if rgba.shape != (240, 320, 4) or not np.isfinite(rgba).all():
            raise RuntimeError("Invalid camera readback")
        rgb = np.clip(rgba[..., :3] * 255, 0, 255).astype(np.uint8)
        if rgb.std() < 1:
            raise RuntimeError("Blank camera image")
        views[camera.name] = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(args.output / f"render_{camera.name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    before = np.concatenate([cube.get_pose().p, cube.get_pose().q])
    noise = read_config("corruptions.json")
    all_conditions = conditions(noise)
    for condition in all_conditions:
        output = RGBCorruptor(condition, 500000, noise).apply_views(views, 0)
        for name, rgb in output.items():
            if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
                raise RuntimeError("Invalid corruptor output")
        if condition["id"] == "lens_dirt_s3_all_cameras":
            cv2.imwrite(str(args.output / "lens_dirt_s3.png"),
                        cv2.cvtColor(output["head_camera"], cv2.COLOR_RGB2BGR))
    after = np.concatenate([cube.get_pose().p, cube.get_pose().q])
    if not np.array_equal(before, after):
        raise RuntimeError("Observation corruption changed scene state")
    report = {"status": "passed", "generated_at": datetime.now(timezone.utc).isoformat(),
              "device_name": device.name, "device_pci": pci, "denoiser": "optix",
              "camera_count": len(cameras), "image_shape": [240, 320, 3],
              "physics_steps": 250, "cube_final_z": float(cube.get_pose().p[2]),
              "corruption_conditions": len(all_conditions), "corruptions_preserved_pose": True,
              "scene": "generated_cube_not_place_empty_cup", "task_rollout_tested": False}
    (args.output / "render_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

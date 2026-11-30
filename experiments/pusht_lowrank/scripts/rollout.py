"""Execute one chunk at a time; stop and close recording on the first success."""
from pathlib import Path
import os
import subprocess
import time
import av
import numpy as np
from .common import EXP, K, seed_all, write_json, sha256, read_json
EVAL = read_json(EXP / "configs/evaluation.json")
from ..envs.adapter import PushTAdapter


class Video:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=10)
        self.stream.width = self.stream.height = 224
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "18", "preset": "fast"}
        self.stream.codec_context.thread_count = 1

    def append(self, rgb):
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def finish_video(path, condition, seed, success):
    """Commit an outcome filename and MP4 title without adding/reencoding frames."""
    path = Path(path)
    outcome = "success" if success else "failure"
    final = path.with_name(f"{path.stem}_{outcome}.mp4")
    temporary = final.with_suffix(".tmp.mp4")
    title = f"{condition} | seed={seed} | {'成功' if success else '失败'}"
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(path),
                    "-map", "0:v:0", "-c", "copy", "-metadata", f"title={title}",
                    "-movflags", "+faststart", str(temporary)], check=True)
    os.replace(temporary, final)
    path.unlink()
    return final, title


def summarize_coverage(coverages, valid, initial_coverage):
    values = np.asarray(coverages)
    reached = np.flatnonzero(values >= EVAL["success_threshold"])
    final = float(values[-1]) if len(values) else float(initial_coverage)
    maximum = float(values.max()) if len(values) else 0.0
    return {"initial_coverage": float(initial_coverage), "final_coverage": final,
            "max_coverage": maximum, "success_reach": bool(valid and len(reached)),
            "success_final": bool(valid and len(values) and final >= EVAL["success_threshold"]),
            "first_success_step": int(reached[0] + 1) if len(reached) else None}


def run_episode(predictor, seed, condition, *, expected=None, checkpoint_hash=None,
                video_path=None, record_path=None):
    started = time.monotonic()
    appearance_seed = EVAL["appearance_seed_offset"] + seed
    policy_seed = EVAL["policy_seed_offset"] + seed
    seed_all(policy_seed)
    predictor.reset()
    env = PushTAdapter(condition, appearance_seed)
    writer = None
    rows, coverages, inference_steps = [], [], []
    valid, reason, failed_chunk = True, "time_limit", None
    try:
        rgb, state = env.reset(seed, expected)
        actual_initial = env.state().tolist()
        initial_coverage = env.coverage()
        writer = Video(video_path) if video_path else None
        transformed = rgb
        if writer:
            writer.append(transformed)  # Initial observation plus each executed post-step observation.
        for step in range(EVAL["max_steps"]):
            index = step % K
            if index == 0:
                inference_steps.append(step)
                chunk = np.asarray(predictor(transformed, state))
                if chunk.shape != (K, 2):
                    raise ValueError(f"Wrong prediction shape: {chunk.shape}")
                if not np.isfinite(chunk).all():
                    valid, reason = False, "nonfinite_action"
                    failed_chunk = [[float(x) if np.isfinite(x) else str(x) for x in a] for a in chunk]
                    break
            raw = chunk[index]
            action = np.clip(raw, 0, 512)
            current_state = env.state().copy()
            (rgb, state), coverage, terminated, truncated = env.step(action)
            if not np.isfinite(env.state()).all() or not np.isfinite(coverage):
                raise RuntimeError("Nonfinite physics state")
            coverages.append(coverage)
            rows.append({"condition": condition, "initial_seed": seed,
                         "appearance_seed": appearance_seed, "policy_seed": policy_seed,
                         "env_step": step + 1, "inference_id": step // K,
                         "chunk_index": index, "state_before": current_state.tolist(),
                         "state_after": env.state().tolist(), "agent_position": current_state[:2].tolist(),
                         "action_raw": raw.tolist(), "action_executed": action.tolist(),
                         "clipped": bool(np.any(raw != action)), "coverage": coverage})
            transformed = rgb
            if writer:
                writer.append(transformed)
            if coverage >= EVAL["success_threshold"]:
                reason = "success"
                break
            if terminated or truncated:
                reason = "environment_termination" if terminated else "time_limit"
                break
    finally:
        if writer:
            writer.close()
        env.close()
    metrics = summarize_coverage(coverages, valid, initial_coverage)
    video_title = None
    if video_path:
        video_path, video_title = finish_video(video_path, condition, seed, metrics["success_reach"])
    from ..envs.adapter import background
    material = background(condition, appearance_seed)
    if material is None:
        material = np.full((512,512,3), 255, dtype=np.uint8)
    summary = {"condition": condition, "initial_seed": seed, "appearance_seed": appearance_seed,
               "policy_seed": policy_seed, "actual_initial_state": actual_initial,
               "valid_run": valid, "termination_reason": reason, "executed_steps": len(rows),
               "model_forward_count": predictor.forward_count, "inference_steps": inference_steps,
               "checkpoint_hash": checkpoint_hash, "chunk_size": K,
               "video_path": str(video_path) if video_path else None, "video_title": video_title,
               "video_sha256": sha256(video_path) if video_path else None,
               "video_frames": len(rows) + 1 if video_path else 0,
               "clip_count": sum(r["clipped"] for r in rows),
               "clip_fraction": sum(r["clipped"] for r in rows) / max(1, len(rows)),
               "background_mean_rgb": material.mean(axis=(0, 1)).tolist(),
               "background_contrast_rgb": material.std(axis=(0, 1)).tolist(),
               "failed_chunk": failed_chunk, "wall_seconds": time.monotonic() - started,
               **metrics}
    if valid and reason == "time_limit":
        assert len(rows) == 300 and not metrics["success_reach"]
    if valid:
        assert predictor.forward_count == (len(rows) + K - 1) // K
        assert inference_steps == list(range(0, len(rows), K))
    if reason == "success":
        assert metrics["success_final"] and metrics["first_success_step"] == len(rows)
        assert metrics["max_coverage"] == metrics["final_coverage"]
    if record_path:
        write_json(record_path, {"summary": summary, "steps": rows})
    return summary

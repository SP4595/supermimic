"""CLI script to retarget LAFAN1 BVH clips to Sprout 50 Hz SuperMimic ``.npz``."""

from __future__ import annotations

import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import tyro

from supermimic.retargeting.gmr_retargeter import (
  DEFAULT_IK_CONFIG,
  RetargetMetrics,
  SproutGmrRetargeter,
)


@dataclass
class RetargetCfg:
  bvh_input: str = "data/lafan1/bvh/walk1_subject1.bvh"
  """Single BVH file, directory of BVH files, or glob pattern."""
  output_dir: str = "motions/lafan1_sprout"
  """Directory to write ``<clip_name>.npz`` files."""
  ik_config: str = str(DEFAULT_IK_CONFIG)
  """Path to the GMR IK JSON configuration for Sprout."""
  output_fps: float = 50.0
  """Target frame rate matching SuperMimic control rate (50 Hz)."""
  start: int | None = None
  """Optional start frame (inclusive, at input BVH fps)."""
  end: int | None = None
  """Optional end frame (exclusive, at input BVH fps)."""
  freeze_neck: bool = False
  """Freeze neck joints at 0 instead of tracking human head orientation."""
  clamp_penetration: bool = True
  """Lift per-frame whole-body micro-penetration (< 0) flush with z = 0."""
  synthesize_fingers: bool = True
  """Inject smooth, floor-aware 3-finger open/close motions into finger joints."""
  workers: int = 1
  """Number of parallel worker processes for batch retargeting."""
  skip_existing: bool = False
  """Skip clips whose output ``.npz`` already exists."""


def _resolve_bvh_files(source: str) -> list[Path]:
  expanded = os.path.expanduser(source)
  p = Path(expanded)
  if p.is_dir():
    return sorted(p.glob("*.bvh"))
  if any(ch in expanded for ch in "*?[]"):
    return sorted(Path(f) for f in glob.glob(expanded))
  if p.is_file():
    return [p]
  raise FileNotFoundError(f"No BVH files found for: {source}")


def _worker_retarget(
  task: tuple[str, str, str, bool, float, int | None, int | None, bool, bool],
) -> RetargetMetrics:
  (
    bvh,
    out_npz,
    ik_config,
    freeze_neck,
    output_fps,
    start,
    end,
    clamp_penetration,
    synthesize_fingers,
  ) = task
  retargeter = SproutGmrRetargeter(
    ik_config_path=ik_config,
    freeze_neck=freeze_neck,
  )
  return retargeter.retarget_clip(
    bvh,
    out_npz,
    output_fps=output_fps,
    start=start,
    end=end,
    clamp_penetration=clamp_penetration,
    synthesize_fingers=synthesize_fingers,
  )


def _format_metrics(m: RetargetMetrics) -> str:
  fps_proc = m.input_frames / max(m.elapsed_s, 1e-6)
  return (
    f"  {m.clip_name:24s} | {m.input_frames:5d} -> {m.output_frames:5d} frames "
    f"({m.elapsed_s:5.1f}s, {fps_proc:5.0f} fps) | "
    f"foot_err={m.foot_pos_err_mean_cm:4.1f}/{m.foot_pos_err_p95_cm:4.1f}cm | "
    f"hand_err={m.hand_pos_err_mean_cm:4.1f}/{m.hand_pos_err_p95_cm:4.1f}cm | "
    f"shoe_z(p5/med)={m.shoe_z_p5_cm:4.1f}/{m.shoe_z_median_cm:4.1f}cm | "
    f"qdot(p99/max)={m.p99_joint_vel_rads:4.1f}/{m.max_joint_vel_rads:5.1f} rad/s"
  )


def main(cfg: RetargetCfg) -> None:
  files = _resolve_bvh_files(cfg.bvh_input)
  if not files:
    raise FileNotFoundError(f"Empty BVH file list for: {cfg.bvh_input}")

  out_dir = Path(cfg.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  if cfg.skip_existing:
    files = [f for f in files if not (out_dir / f"{f.stem}.npz").exists()]
    if not files:
      print(f"[INFO] All clips already exist in {out_dir}")
      return

  print(
    f"[INFO] Retargeting {len(files)} LAFAN1 BVH clip(s) -> {out_dir} "
    f"(workers={cfg.workers})"
  )
  if cfg.workers <= 1 or len(files) == 1:
    retargeter = SproutGmrRetargeter(
      ik_config_path=cfg.ik_config,
      freeze_neck=cfg.freeze_neck,
    )
    for bvh in files:
      out_npz = out_dir / f"{bvh.stem}.npz"
      m = retargeter.retarget_clip(
        bvh,
        out_npz,
        output_fps=cfg.output_fps,
        start=cfg.start,
        end=cfg.end,
        clamp_penetration=cfg.clamp_penetration,
        synthesize_fingers=cfg.synthesize_fingers,
      )
      print(_format_metrics(m), flush=True)
  else:
    tasks = [
      (
        str(bvh),
        str(out_dir / f"{bvh.stem}.npz"),
        cfg.ik_config,
        cfg.freeze_neck,
        cfg.output_fps,
        cfg.start,
        cfg.end,
        cfg.clamp_penetration,
        cfg.synthesize_fingers,
      )
      for bvh in files
    ]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
      futs = [pool.submit(_worker_retarget, t) for t in tasks]
      for fut in as_completed(futs):
        print(_format_metrics(fut.result()), flush=True)


if __name__ == "__main__":
  tyro.cli(main)

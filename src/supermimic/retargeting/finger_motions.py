"""Procedural 1-DoF gripper open/close trajectory synthesis for native Sprout jaws.

Generates C2-smooth, actuator-feasible, floor-aware open/close motions for
Sprout's native clam-shell gripper joints from ``robot.xml``:
  - ``left_gripper_joint``  in ``[-0.192, +1.361]`` rad (``0`` = closed, ``+`` = open)
  - ``right_gripper_joint`` in ``[-1.361, +0.192]`` rad (``0`` = closed, ``-`` = open)

Covers coordinated open/close, grasp-hold-release, fast pinch pulses, asymmetric
left/right operation, and calm steady holds while smoothly closing the jaws flat
whenever a hand approaches the floor (``palm_z < 0.16 m``) during get-up/crawl clips.
"""

from __future__ import annotations

import hashlib
import math

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from supermimic.assets.sprout.sprout_constants import (
  SPROUT_GRIPPER_JOINTS,
  get_spec,
)

# Normalized opening u in [0.0, 1.0] mapped safely inside 95% soft joint limits
# (soft limits are approx [-0.15, +1.28] left / [-1.28, +0.15] right).
GRIPPER_CLOSED_U = 0.00
GRIPPER_MID_U = 0.45
GRIPPER_OPEN_U = 1.00
GRIPPER_MAX_OPEN_RAD = 1.15  # 65.9 deg wide opening, zero soft-limit penalty


def _clip_seed(clip_name: str, extra_seed: int = 0) -> int:
  digest = hashlib.sha256(f"{clip_name}:{extra_seed}".encode()).digest()
  return int.from_bytes(digest[:4], "little")


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
  t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
  return t * t * (3.0 - 2.0 * t)


def _compute_palm_heights(
  root_pos_w: np.ndarray,
  root_quat_w: np.ndarray,
  joint_pos: np.ndarray,
  joint_names: list[str],
  model: mujoco.MjModel | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """World-Z trajectory of left and right palms via MuJoCo FK."""
  if model is None:
    model = get_spec().compile()
  data = mujoco.MjData(model)
  l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_gripper_lower_link")
  r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_gripper_lower_link")
  q_adrs = [
    int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
    for n in joint_names
  ]

  n = root_pos_w.shape[0]
  lz = np.empty(n, dtype=np.float64)
  rz = np.empty(n, dtype=np.float64)
  for k in range(n):
    data.qpos[0:3] = root_pos_w[k]
    data.qpos[3:7] = root_quat_w[k]
    for j, adr in enumerate(q_adrs):
      data.qpos[adr] = joint_pos[k, j]
    mujoco.mj_kinematics(model, data)
    lz[k] = float(data.xpos[l_bid, 2])
    rz[k] = float(data.xpos[r_bid, 2])
  return lz, rz


def _sample_jaw_segment(
  rng: np.random.Generator,
  t_seg: np.ndarray,
  mode: int,
) -> np.ndarray:
  """Generate a ``(L,)`` normalized jaw opening profile ``u in [0, 1]``."""
  n = len(t_seg)
  dur = max(float(t_seg[-1] - t_seg[0]), 0.1)
  tau = t_seg - t_seg[0]

  if mode == 0:
    # Smooth full open <-> close cycle.
    period = rng.uniform(1.6, 3.2)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + phase))
    return _smoothstep(wave, 0.15, 0.85)
  if mode == 1:
    # Grasp-hold-release (open wide to approach -> close & hold -> open to release).
    t1 = 0.18 * dur
    t2 = rng.uniform(0.55, 0.78) * dur
    ramp = max(rng.uniform(0.25, 0.48), 0.15)
    open_u = rng.uniform(0.75, GRIPPER_OPEN_U)
    closed_u = rng.uniform(0.00, 0.12)
    hold_closed = _smoothstep(tau, t1, t1 + ramp) * (1.0 - _smoothstep(tau, t2, t2 + ramp))
    return open_u * (1.0 - hold_closed) + closed_u * hold_closed
  if mode == 2:
    # Brisk double/triple pinch pulses between mid-open and closed.
    period = rng.uniform(1.0, 1.8)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    peak = rng.uniform(0.55, 0.95)
    return peak * 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + phase))
  # Mode 3: steady hold (closed, half-open, or wide open).
  val = [GRIPPER_CLOSED_U, GRIPPER_MID_U, GRIPPER_OPEN_U][int(rng.integers(0, 3))]
  return np.full(n, val, dtype=np.float64)


def synthesize_gripper_trajectories(
  n_frames: int,
  fps: float,
  clip_name: str,
  *,
  left_palm_z: np.ndarray | None = None,
  right_palm_z: np.ndarray | None = None,
  extra_seed: int = 0,
  smooth_sigma_s: float = 0.09,
  max_vel_rads: float = 4.5,
) -> np.ndarray:
  """Synthesize ``(n_frames, 2)`` ``[left_gripper_joint, right_gripper_joint]`` angles.

  Left opens positive (``[0, +1.15] rad``) and right opens negative
  (``[-1.15, 0] rad``), matching Sprout's native ``robot.xml`` mirror convention.
  When a palm nears the floor (``palm_z < 0.16 m``), that jaw smoothly closes
  flat (``0.0 rad``) for clean ground support during lying-down/get-up motions.
  """
  rng = np.random.default_rng(_clip_seed(clip_name, extra_seed))
  dt = 1.0 / fps
  t = np.arange(n_frames, dtype=np.float64) * dt
  raw_u = np.empty((n_frames, 2), dtype=np.float64)

  mode_probs = np.array([0.32, 0.30, 0.20, 0.18], dtype=np.float64)
  mode_probs /= mode_probs.sum()

  # Independent left/right segments give both symmetric and asymmetric operation.
  for hand_idx in range(2):
    idx = 0
    while idx < n_frames:
      seg_s = rng.uniform(3.0, 6.0)
      seg_len = max(int(round(seg_s * fps)), 10)
      end = min(idx + seg_len, n_frames)
      mode = int(rng.choice(len(mode_probs), p=mode_probs))
      raw_u[idx:end, hand_idx] = _sample_jaw_segment(rng, t[idx:end], mode)
      idx = end

  # Floor-safety guard: close jaw flat when pushing off the ground.
  for hand_idx, palm_z in enumerate((left_palm_z, right_palm_z)):
    if palm_z is None:
      continue
    free = _smoothstep(palm_z, 0.10, 0.18)
    raw_u[:, hand_idx] = raw_u[:, hand_idx] * free

  # Map normalized opening u -> native signed joint angles [left (+), right (-)].
  raw_q = np.column_stack(
    [
      +GRIPPER_MAX_OPEN_RAD * raw_u[:, 0],
      -GRIPPER_MAX_OPEN_RAD * raw_u[:, 1],
    ]
  )

  sigma_frames = max(smooth_sigma_s * fps, 1.0)
  smooth = gaussian_filter1d(raw_q, sigma=sigma_frames, axis=0, mode="nearest")
  smooth[:, 0] = np.clip(smooth[:, 0], 0.0, GRIPPER_MAX_OPEN_RAD)
  smooth[:, 1] = np.clip(smooth[:, 1], -GRIPPER_MAX_OPEN_RAD, 0.0)

  if n_frames >= 2:
    max_step = max_vel_rads * dt
    for k in range(1, n_frames):
      delta = smooth[k] - smooth[k - 1]
      smooth[k] = smooth[k - 1] + np.clip(delta, -max_step, max_step)
    smooth = gaussian_filter1d(smooth, sigma=max(0.03 * fps, 0.8), axis=0, mode="nearest")
    smooth[:, 0] = np.clip(smooth[:, 0], 0.0, GRIPPER_MAX_OPEN_RAD)
    smooth[:, 1] = np.clip(smooth[:, 1], -GRIPPER_MAX_OPEN_RAD, 0.0)

  return smooth


def inject_gripper_motions_into_clip(
  root_pos_w: np.ndarray,
  root_quat_w: np.ndarray,
  joint_pos: np.ndarray,
  joint_names: list[str],
  fps: float,
  clip_name: str,
  *,
  model: mujoco.MjModel | None = None,
  extra_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
  """Populate ``left_gripper_joint`` / ``right_gripper_joint`` and recompute ``joint_vel``."""
  dt = 1.0 / fps
  jpos = joint_pos.astype(np.float64, copy=True)
  name_to_idx = {n: i for i, n in enumerate(joint_names)}
  grip_cols = [name_to_idx[n] for n in SPROUT_GRIPPER_JOINTS]

  lz, rz = _compute_palm_heights(root_pos_w, root_quat_w, jpos, joint_names, model=model)
  grip_q = synthesize_gripper_trajectories(
    n_frames=jpos.shape[0],
    fps=fps,
    clip_name=clip_name,
    left_palm_z=lz,
    right_palm_z=rz,
    extra_seed=extra_seed,
  )
  jpos[:, grip_cols] = grip_q
  jvel = np.gradient(jpos, dt, axis=0)
  return jpos, jvel

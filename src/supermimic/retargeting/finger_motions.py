"""Procedural 3-finger open/close and independent-finger trajectory synthesis.

Generates C2-smooth, actuator-feasible, floor-aware 3-finger motions for
Sprout's 6 finger joints (left/right x thumb/index/middle) so the base model
learns coordinated power grasps, tripod pinches, asymmetric L/R grasps, steady
holds, and independent per-finger articulation while opening palms cleanly
whenever hands approach the floor during getting-up / ground motions.
"""

from __future__ import annotations

import hashlib
import math

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from supermimic.assets.sprout.sprout_constants import (
  SPROUT_FINGER_JOINTS,
  get_spec,
)

# Operating finger range inside soft limits [-0.17, 0.92] rad (zero joint-limit penalty).
FINGER_OPEN_Q = 0.00
FINGER_WIDE_Q = -0.10
FINGER_MID_Q = 0.35
FINGER_PINCH_Q = 0.85
FINGER_MIN_Q = -0.12
FINGER_MAX_Q = 0.88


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


def _sample_hand_segment(
  rng: np.random.Generator,
  t_seg: np.ndarray,
  mode: int,
) -> np.ndarray:
  """Generate a ``(L, 3)`` ``[thumb, index, middle]`` raw target profile."""
  n = len(t_seg)
  dur = max(float(t_seg[-1] - t_seg[0]), 0.1)
  tau = t_seg - t_seg[0]
  out = np.empty((n, 3), dtype=np.float64)

  if mode == 0:
    # Coordinated full open <-> tripod pinch cycle (power grasp).
    period = rng.uniform(1.6, 3.0)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + phase))
    # Sharpen slightly into natural open/closed plateaus.
    wave = _smoothstep(wave, 0.15, 0.85)
    q = FINGER_OPEN_Q + (FINGER_PINCH_Q - FINGER_OPEN_Q) * wave
    out[:, :] = q[:, None]
  elif mode == 1:
    # Crisp grasp-hold-release episode (emulates picking up, holding, placing).
    t1 = 0.18 * dur
    t2 = rng.uniform(0.55, 0.78) * dur
    ramp = max(rng.uniform(0.25, 0.50), 0.15)
    grasp_q = rng.uniform(0.65, FINGER_PINCH_Q)
    open_q = rng.uniform(FINGER_WIDE_Q, 0.08)
    hold = _smoothstep(tau, t1, t1 + ramp) * (1.0 - _smoothstep(tau, t2, t2 + ramp))
    q = open_q + (grasp_q - open_q) * hold
    out[:, :] = q[:, None]
  elif mode == 2:
    # Two-finger precision pinch (thumb + index close, middle stays extended/open).
    period = rng.uniform(1.4, 2.6)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + phase))
    q_pinch = 0.05 + (FINGER_PINCH_Q - 0.05) * _smoothstep(wave, 0.2, 0.8)
    out[:, 0] = q_pinch
    out[:, 1] = q_pinch
    out[:, 2] = rng.uniform(FINGER_WIDE_Q, 0.08)
  elif mode == 3:
    # Index-point / middle-thumb oppose (independent finger decoupling).
    period = rng.uniform(1.5, 2.8)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + phase))
    q_curl = 0.05 + 0.78 * _smoothstep(wave, 0.2, 0.8)
    out[:, 0] = q_curl
    out[:, 1] = rng.uniform(FINGER_WIDE_Q, 0.05)
    out[:, 2] = q_curl
  elif mode == 4:
    # Sequential 3-finger wave (thumb -> index -> middle 120 deg phase shift).
    period = rng.uniform(1.8, 3.2)
    base_phase = rng.uniform(0.0, 2.0 * math.pi)
    for fi in range(3):
      w = 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + base_phase - fi * (2.0 * math.pi / 3.0)))
      out[:, fi] = FINGER_OPEN_Q + (FINGER_PINCH_Q - FINGER_OPEN_Q) * w
  elif mode == 5:
    # Thumb-only articulation while index + middle hold steady mid/open.
    period = rng.uniform(1.4, 2.5)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    w = 0.5 * (1.0 - np.cos(2.0 * math.pi * tau / period + phase))
    out[:, 0] = FINGER_OPEN_Q + (FINGER_PINCH_Q - FINGER_OPEN_Q) * w
    steady = rng.uniform(0.0, 0.45)
    out[:, 1] = steady
    out[:, 2] = steady
  else:
    # Steady hold (wide open, relaxed half-open, or tight closed fist/pinch).
    choice = int(rng.integers(0, 3))
    val = [FINGER_OPEN_Q, FINGER_MID_Q, FINGER_PINCH_Q][choice]
    out[:, :] = val

  return out


def synthesize_three_finger_trajectories(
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
  """Synthesize ``(n_frames, 6)`` finger joint angles in ``SPROUT_FINGER_JOINTS`` order.

  Segments the clip into 3–6 s episodes with independent left/right mode
  choices (ensuring rich asymmetric + symmetric + independent-finger coverage),
  blends smoothly toward open palms whenever a hand is close to the floor
  (``palm_z < 0.16 m``), and Gaussian-smooths to C2 actuator-feasible rates.
  """
  rng = np.random.default_rng(_clip_seed(clip_name, extra_seed))
  dt = 1.0 / fps
  t = np.arange(n_frames, dtype=np.float64) * dt
  raw = np.empty((n_frames, 6), dtype=np.float64)

  # Mode weights: emphasize coordinated grasp & grasp-hold-release (50%) plus
  # independent-finger articulation (35%) and calm steady holds (15%).
  mode_probs = np.array([0.28, 0.22, 0.12, 0.10, 0.08, 0.06, 0.14], dtype=np.float64)
  mode_probs /= mode_probs.sum()

  for hand_idx in range(2):
    col0 = hand_idx * 3
    idx = 0
    while idx < n_frames:
      seg_s = rng.uniform(3.0, 6.0)
      seg_len = max(int(round(seg_s * fps)), 10)
      end = min(idx + seg_len, n_frames)
      mode = int(rng.choice(len(mode_probs), p=mode_probs))
      raw[idx:end, col0 : col0 + 3] = _sample_hand_segment(rng, t[idx:end], mode)
      idx = end

  # Floor-safety guard: open fingers cleanly when pushing off the ground.
  for hand_idx, palm_z in enumerate((left_palm_z, right_palm_z)):
    if palm_z is None:
      continue
    col0 = hand_idx * 3
    # 0.0 when palm_z <= 0.10 m (floor contact), 1.0 when palm_z >= 0.18 m.
    free = _smoothstep(palm_z, 0.10, 0.18)[:, None]
    raw[:, col0 : col0 + 3] = FINGER_OPEN_Q * (1.0 - free) + raw[:, col0 : col0 + 3] * free

  # C2 smoothing across segment boundaries and rate-limiting safety pass.
  sigma_frames = max(smooth_sigma_s * fps, 1.0)
  smooth = gaussian_filter1d(raw, sigma=sigma_frames, axis=0, mode="nearest")
  smooth = np.clip(smooth, FINGER_MIN_Q, FINGER_MAX_Q)

  # Enforce velocity ceiling cleanly if any steep floor-blend transition exceeded it.
  if n_frames >= 2:
    max_step = max_vel_rads * dt
    for k in range(1, n_frames):
      delta = smooth[k] - smooth[k - 1]
      smooth[k] = smooth[k - 1] + np.clip(delta, -max_step, max_step)
    smooth = gaussian_filter1d(smooth, sigma=max(0.03 * fps, 0.8), axis=0, mode="nearest")
    smooth = np.clip(smooth, FINGER_MIN_Q, FINGER_MAX_Q)

  return smooth


def inject_finger_motions_into_clip(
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
  """Populate the 6 finger columns of ``joint_pos`` and recompute ``joint_vel``."""
  dt = 1.0 / fps
  jpos = joint_pos.astype(np.float64, copy=True)
  name_to_idx = {n: i for i, n in enumerate(joint_names)}
  finger_cols = [name_to_idx[n] for n in SPROUT_FINGER_JOINTS]

  lz, rz = _compute_palm_heights(root_pos_w, root_quat_w, jpos, joint_names, model=model)
  finger_q = synthesize_three_finger_trajectories(
    n_frames=jpos.shape[0],
    fps=fps,
    clip_name=clip_name,
    left_palm_z=lz,
    right_palm_z=rz,
    extra_seed=extra_seed,
  )
  jpos[:, finger_cols] = finger_q
  jvel = np.gradient(jpos, dt, axis=0)
  return jpos, jvel

"""LAFAN1 BVH parser and Z-up forward kinematics.

Adapted from Ubisoft La Forge Animation Dataset (lafan1) and YanjieZe/GMR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

_CHANNEL_MAP = {"Xrotation": "x", "Yrotation": "y", "Zrotation": "z"}
# Map LAFAN1 Y-up BVH coordinates to MuJoCo Z-up world coordinates.
_BVH_TO_ZUP_MAT = np.array(
  [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
_BVH_TO_ZUP_QUAT = R.from_matrix(_BVH_TO_ZUP_MAT).as_quat(scalar_first=True)


@dataclass
class BvhAnim:
  quats: np.ndarray  # (T, J, 4) wxyz local quaternions
  pos: np.ndarray  # (T, J, 3) cm local positions
  offsets: np.ndarray  # (J, 3) cm rest offsets
  parents: np.ndarray  # (J,) int parent indices
  bones: list[str]
  fps: float


def _quat_mul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  x0, x1, x2, x3 = x[..., 0:1], x[..., 1:2], x[..., 2:3], x[..., 3:4]
  y0, y1, y2, y3 = y[..., 0:1], y[..., 1:2], y[..., 2:3], y[..., 3:4]
  return np.concatenate(
    [
      y0 * x0 - y1 * x1 - y2 * x2 - y3 * x3,
      y0 * x1 + y1 * x0 - y2 * x3 + y3 * x2,
      y0 * x2 + y1 * x3 + y2 * x0 - y3 * x1,
      y0 * x3 - y1 * x2 + y2 * x1 + y3 * x0,
    ],
    axis=-1,
  )


def _quat_mul_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  t = 2.0 * np.cross(q[..., 1:], v)
  return v + q[..., 0:1] * t + np.cross(q[..., 1:], t)


def _angle_axis_to_quat(angle: np.ndarray, axis: np.ndarray) -> np.ndarray:
  c = np.cos(angle * 0.5)[..., np.newaxis]
  s = np.sin(angle * 0.5)[..., np.newaxis]
  return np.concatenate([c, s * axis], axis=-1)


def _euler_to_quat(euler_rad: np.ndarray, order: str = "zyx") -> np.ndarray:
  axes = {
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
  }
  q0 = _angle_axis_to_quat(euler_rad[..., 0], axes[order[0]])
  q1 = _angle_axis_to_quat(euler_rad[..., 1], axes[order[1]])
  q2 = _angle_axis_to_quat(euler_rad[..., 2], axes[order[2]])
  return _quat_mul(q0, _quat_mul(q1, q2))


def _remove_quat_discontinuities(quats: np.ndarray) -> np.ndarray:
  out = quats.copy()
  for i in range(1, out.shape[0]):
    flip = np.sum(out[i - 1] * out[i], axis=-1, keepdims=True) < 0.0
    out[i] = np.where(flip, -out[i], out[i])
  return out


def _quat_fk(
  lrot: np.ndarray, lpos: np.ndarray, parents: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  gp = [lpos[..., :1, :]]
  gr = [lrot[..., :1, :]]
  for i in range(1, len(parents)):
    p = int(parents[i])
    gp.append(_quat_mul_vec(gr[p], lpos[..., i : i + 1, :]) + gp[p])
    gr.append(_quat_mul(gr[p], lrot[..., i : i + 1, :]))
  return np.concatenate(gr, axis=-2), np.concatenate(gp, axis=-2)


def read_bvh(
  filename: str | Path, start: int | None = None, end: int | None = None
) -> BvhAnim:
  """Parse a LAFAN1 BVH file into local positions and continuous wxyz quaternions."""
  names: list[str] = []
  offsets_list: list[list[float]] = []
  parents_list: list[int] = []
  active = -1
  end_site = False
  order: str | None = None
  channels = 3
  frametime = 1.0 / 30.0
  positions: np.ndarray | None = None
  rotations: np.ndarray | None = None
  frame_idx = 0

  with open(filename, encoding="utf-8") as fh:
    for line in fh:
      if "HIERARCHY" in line or "MOTION" in line:
        continue

      m = re.match(r"ROOT\s+(\w+)", line)
      if m:
        names.append(m.group(1))
        offsets_list.append([0.0, 0.0, 0.0])
        parents_list.append(active)
        active = len(parents_list) - 1
        continue

      if "{" in line:
        continue
      if "}" in line:
        if end_site:
          end_site = False
        else:
          active = parents_list[active]
        continue

      m = re.match(r"\s*OFFSET\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)", line)
      if m:
        if not end_site:
          offsets_list[active] = [float(g) for g in m.groups()]
        continue

      m = re.match(r"\s*CHANNELS\s+(\d+)", line)
      if m:
        channels = int(m.group(1))
        if order is None:
          c0 = 0 if channels == 3 else 3
          parts = line.split()[2 + c0 : 2 + c0 + 3]
          if all(p in _CHANNEL_MAP for p in parts):
            order = "".join(_CHANNEL_MAP[p] for p in parts)
        continue

      m = re.match(r"\s*JOINT\s+(\w+)", line)
      if m:
        names.append(m.group(1))
        offsets_list.append([0.0, 0.0, 0.0])
        parents_list.append(active)
        active = len(parents_list) - 1
        continue

      if "End Site" in line:
        end_site = True
        continue

      m = re.match(r"\s*Frames:\s+(\d+)", line)
      if m:
        total = int(m.group(1))
        s = start or 0
        e = min(end, total) if end is not None else total
        fnum = max(e - s, 0)
        offsets_arr = np.asarray(offsets_list, dtype=np.float64)
        positions = np.broadcast_to(offsets_arr[None], (fnum, len(names), 3)).copy()
        rotations = np.zeros((fnum, len(names), 3), dtype=np.float64)
        continue

      m = re.match(r"\s*Frame Time:\s+([\d.eE+-]+)", line)
      if m:
        frametime = float(m.group(1))
        continue

      stripped = line.strip()
      if not stripped or positions is None or rotations is None:
        continue

      s = start or 0
      e = end if end is not None else (s + positions.shape[0])
      if frame_idx < s or frame_idx >= e:
        frame_idx += 1
        continue

      fi = frame_idx - s
      vals = np.fromstring(stripped, sep=" ", dtype=np.float64)
      n_bones = len(names)
      if channels == 3:
        positions[fi, 0] = vals[0:3]
        rotations[fi] = vals[3:].reshape(n_bones, 3)
      elif channels == 6:
        block = vals.reshape(n_bones, 6)
        positions[fi] = block[:, 0:3]
        rotations[fi] = block[:, 3:6]
      else:
        raise ValueError(f"Unsupported BVH channel count: {channels}")
      frame_idx += 1

  assert positions is not None and rotations is not None
  quats = _euler_to_quat(np.radians(rotations), order=order or "zyx")
  quats = _remove_quat_discontinuities(quats)
  return BvhAnim(
    quats=quats,
    pos=positions,
    offsets=np.asarray(offsets_list, dtype=np.float64),
    parents=np.asarray(parents_list, dtype=np.int64),
    bones=names,
    fps=round(1.0 / frametime, 4),
  )


def load_lafan1_bvh(
  bvh_file: str | Path,
  start: int | None = None,
  end: int | None = None,
) -> tuple[list[dict[str, tuple[np.ndarray, np.ndarray]]], float]:
  """Load a LAFAN1 BVH clip into GMR-format Z-up per-frame dicts and return ``(frames, fps)``."""
  anim = read_bvh(bvh_file, start=start, end=end)
  gq, gp = _quat_fk(anim.quats, anim.pos, anim.parents)

  # Convert all frames vectorized to Z-up meters.
  gp_m = np.einsum("tji,ki->tjk", gp, _BVH_TO_ZUP_MAT) / 100.0
  rq = np.broadcast_to(_BVH_TO_ZUP_QUAT, gq.shape)
  gq_zup = _quat_mul(rq, gq)

  bone_to_idx = {b: i for i, b in enumerate(anim.bones)}
  lfoot_i, ltoe_i = bone_to_idx["LeftFoot"], bone_to_idx["LeftToe"]
  rfoot_i, rtoe_i = bone_to_idx["RightFoot"], bone_to_idx["RightToe"]

  frames: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
  for t in range(gp_m.shape[0]):
    frame = {b: (gp_m[t, i], gq_zup[t, i]) for i, b in enumerate(anim.bones)}
    frame["LeftFootMod"] = (gp_m[t, lfoot_i], gq_zup[t, ltoe_i])
    frame["RightFootMod"] = (gp_m[t, rfoot_i], gq_zup[t, rtoe_i])
    frames.append(frame)

  return frames, anim.fps

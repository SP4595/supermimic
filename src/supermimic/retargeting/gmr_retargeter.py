"""GMR-based Mink QP IK retargeter from LAFAN1 BVH to Sprout SuperMimic ``.npz``.

Implements the two-stage Mink + DAQP formulation of General Motion Retargeting
(YanjieZe/GMR / NVIDIA SONIC), extended with:
- Sprout gripper DOF freezing + gentle posture nullspace regularization,
- exact Sprout shoe-box corner ground alignment (preserving jumps),
- 50 Hz SLERP/LERP resampling with exact SO(3) world angular velocities,
- direct export to SuperMimic / mjlab ``MotionLoader`` ``.npz`` format.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mink
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from supermimic.assets.sprout.sprout_constants import HOME_KEYFRAME, get_spec
from supermimic.retargeting.bvh_lafan1 import load_lafan1_bvh

DEFAULT_IK_CONFIG: Path = Path(__file__).parent / "bvh_lafan1_to_sprout.json"
_FROZEN_JOINTS: tuple[str, ...] = ("left_gripper_joint", "right_gripper_joint")


@dataclass
class RetargetMetrics:
  clip_name: str
  input_frames: int
  output_frames: int
  input_fps: float
  output_fps: float
  foot_pos_err_mean_cm: float
  foot_pos_err_p95_cm: float
  hand_pos_err_mean_cm: float
  hand_pos_err_p95_cm: float
  shoe_z_min_cm: float
  shoe_z_p5_cm: float
  shoe_z_median_cm: float
  max_joint_vel_rads: float
  p99_joint_vel_rads: float
  elapsed_s: float


def _remove_quat_flips(quats: np.ndarray) -> np.ndarray:
  """Make consecutive wxyz quaternions sign-consistent (positive dot product)."""
  out = quats.copy()
  for i in range(1, out.shape[0]):
    if np.dot(out[i - 1], out[i]) < 0.0:
      out[i] = -out[i]
  return out


def _extract_foot_hull_verts(
  model: mujoco.MjModel, geom_names: tuple[str, ...]
) -> list[tuple[int, np.ndarray]]:
  """Extract convex-hull vertices of each visual foot geom in its geom-local frame."""
  hulls: list[tuple[int, np.ndarray]] = []
  for name in geom_names:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    mid = int(model.geom_dataid[gid])
    vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    verts = model.mesh_vert[vadr : vadr + vnum]
    hull = ConvexHull(verts)
    hulls.append((gid, verts[hull.vertices].copy()))
  return hulls


def _shoe_mesh_min_z(
  data: mujoco.MjData, foot_hulls: list[tuple[int, np.ndarray]]
) -> float:
  """Exact lowest world Z over both Sprout visual shoe convex hulls."""
  lowest = math.inf
  for gid, verts in foot_hulls:
    r_z = data.geom_xmat[gid].reshape(3, 3)[2]
    cz = float(data.geom_xpos[gid, 2])
    lowest = min(lowest, cz + float((verts @ r_z).min()))
  return lowest


class SproutGmrRetargeter:
  """Two-stage Mink + DAQP retargeter configured for Fauna Robotics Sprout."""

  def __init__(
    self,
    ik_config_path: str | Path = DEFAULT_IK_CONFIG,
    solver: str = "daqp",
    damping: float = 0.5,
    max_iter: int = 10,
    posture_cost: float = 0.05,
    freeze_neck: bool = False,
  ) -> None:
    self.model = get_spec().compile()
    # 5 ms integration step inside Mink QP matching mjlab sim timestep.
    self.model.opt.timestep = 0.005
    self.data = mujoco.MjData(self.model)

    with open(ik_config_path, encoding="utf-8") as fh:
      cfg = json.load(fh)

    self.cfg = cfg
    self.human_root_name: str = cfg["human_root_name"]
    self.human_scale_table: dict[str, float] = dict(cfg["human_scale_table"])
    self.use_table1: bool = bool(cfg["use_ik_match_table1"])
    self.use_table2: bool = bool(cfg["use_ik_match_table2"])
    self.solver = solver
    self.damping = damping
    self.max_iter = max_iter

    self.joint_names: list[str] = [
      self.model.joint(i).name for i in range(1, self.model.njnt)
    ]
    self.foot_hulls = _extract_foot_hull_verts(
      self.model, ("left_foot_link_visual", "right_foot_link_visual")
    )
    self._body_id = {
      name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
      for name in (
        "left_foot_link",
        "right_foot_link",
        "left_gripper_lower_link",
        "right_gripper_lower_link",
      )
    }

    # Build nominal standing qpos for initialization and posture regularization.
    self.home_qpos = np.zeros(self.model.nq, dtype=np.float64)
    self.home_qpos[0:3] = HOME_KEYFRAME.pos
    self.home_qpos[3] = 1.0
    for jname, val in HOME_KEYFRAME.joint_pos.items():
      jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
      self.home_qpos[self.model.jnt_qposadr[jid]] = val

    # Soft configuration limits (keep joints slightly inside hard XML limits).
    self.limits: list[mink.Limit] = [mink.ConfigurationLimit(self.model)]

    self.configuration = mink.Configuration(self.model)
    self.configuration.update(self.home_qpos)

    # Regularize redundant DOFs gently toward HOME_KEYFRAME and freeze grippers.
    posture_task = mink.PostureTask(self.model, cost=posture_cost)
    posture_task.set_target(self.home_qpos)
    self._posture_task = posture_task

    frozen_names = list(_FROZEN_JOINTS)
    if freeze_neck:
      frozen_names += ["neck_yaw_joint", "neck_pitch_joint"]
    frozen_dofs = [
      int(
        self.model.jnt_dofadr[
          mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        ]
      )
      for name in frozen_names
    ]
    self._frozen_qpos_adrs = [
      int(
        self.model.jnt_qposadr[
          mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        ]
      )
      for name in frozen_names
    ]
    self._freeze_task = mink.DofFreezingTask(self.model, dof_indices=frozen_dofs)

    self.tasks1, self.body_to_task1, self.pos_off1, self.rot_off1 = self._build_tasks(
      cfg["ik_match_table1"], include_head=not freeze_neck
    )
    self.tasks2, self.body_to_task2, self.pos_off2, self.rot_off2 = self._build_tasks(
      cfg["ik_match_table2"], include_head=not freeze_neck
    )

  def _build_tasks(
    self, table: dict, *, include_head: bool
  ) -> tuple[
    list[mink.Task],
    dict[str, mink.FrameTask],
    dict[str, np.ndarray],
    dict[str, R],
  ]:
    tasks: list[mink.Task] = [self._posture_task, self._freeze_task]
    body_to_task: dict[str, mink.FrameTask] = {}
    pos_off: dict[str, np.ndarray] = {}
    rot_off: dict[str, R] = {}
    for frame_name, entry in table.items():
      if not include_head and frame_name == "head_link":
        continue
      human_body, pos_w, rot_w, poff, qoff = entry
      if pos_w == 0 and rot_w == 0:
        continue
      task = mink.FrameTask(
        frame_name=frame_name,
        frame_type="body",
        position_cost=float(pos_w),
        orientation_cost=float(rot_w),
        lm_damping=1.0,
      )
      tasks.append(task)
      body_to_task[human_body] = task
      pos_off[human_body] = np.asarray(poff, dtype=np.float64)
      rot_off[human_body] = R.from_quat(qoff, scalar_first=True)
    return tasks, body_to_task, pos_off, rot_off

  def _scale_and_offset(
    self,
    frame: dict[str, tuple[np.ndarray, np.ndarray]],
    pos_off: dict[str, np.ndarray],
    rot_off: dict[str, R],
  ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    root_pos, root_quat = frame[self.human_root_name]
    scaled_root = self.human_scale_table[self.human_root_name] * root_pos

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bname, scale in self.human_scale_table.items():
      if bname not in frame or bname not in rot_off:
        continue
      p, q = frame[bname]
      sp = scaled_root if bname == self.human_root_name else (p - root_pos) * scale + scaled_root
      updated_r = R.from_quat(q, scalar_first=True) * rot_off[bname]
      updated_q = updated_r.as_quat(scalar_first=True)
      sp = sp + updated_r.apply(pos_off[bname])
      out[bname] = (sp, updated_q)
    return out

  def _solve_stage(self, tasks: list[mink.Task], max_iter: int) -> None:
    dt = self.model.opt.timestep
    frame_tasks = [t for t in tasks if isinstance(t, mink.FrameTask)]

    def err() -> float:
      return float(
        np.linalg.norm(
          np.concatenate([t.compute_error(self.configuration) for t in frame_tasks])
        )
      )

    curr_err = err()
    for _ in range(max_iter):
      vel = mink.solve_ik(
        self.configuration,
        tasks,
        dt,
        self.solver,
        self.damping,
        limits=self.limits,
      )
      self.configuration.integrate_inplace(vel, dt)
      # Keep frozen joints strictly at 0.0.
      for adr in self._frozen_qpos_adrs:
        self.configuration.q[adr] = 0.0
      next_err = err()
      if curr_err - next_err <= 1e-3:
        break
      curr_err = next_err

  def reset(self, first_frame: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Place Sprout at the first frame's scaled Hips pose in nominal posture."""
    q0 = self.home_qpos.copy()
    targets = self._scale_and_offset(first_frame, self.pos_off2, self.rot_off2)
    hips_p, hips_q = targets[self.human_root_name]
    q0[0:3] = hips_p
    q0[3:7] = hips_q
    self.configuration.update(q0)

  def retarget_frame(
    self, frame: dict[str, tuple[np.ndarray, np.ndarray]], *, max_iter: int | None = None
  ) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    iters = self.max_iter if max_iter is None else max_iter
    targets = self._scale_and_offset(frame, self.pos_off2, self.rot_off2)

    if self.use_table1:
      for bname, task in self.body_to_task1.items():
        pos, quat = targets[bname]
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat), pos))
      self._solve_stage(self.tasks1, iters)

    if self.use_table2:
      for bname, task in self.body_to_task2.items():
        pos, quat = targets[bname]
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat), pos))
      self._solve_stage(self.tasks2, iters)

    return self.configuration.q.copy(), targets

  def retarget_clip(
    self,
    bvh_path: str | Path,
    output_npz: str | Path,
    *,
    output_fps: float = 50.0,
    start: int | None = None,
    end: int | None = None,
    clamp_penetration: bool = True,
  ) -> RetargetMetrics:
    """Retarget a LAFAN1 BVH file to a 50 Hz SuperMimic Sprout ``.npz`` clip."""
    import time

    t0 = time.perf_counter()
    frames, input_fps = load_lafan1_bvh(bvh_path, start=start, end=end)
    n_in = len(frames)
    if n_in < 2:
      raise ValueError(f"{bvh_path}: need at least 2 frames, got {n_in}")

    self.reset(frames[0])
    qpos_seq = np.empty((n_in, self.model.nq), dtype=np.float64)
    foot_errs = np.empty((n_in, 2), dtype=np.float64)
    hand_errs = np.empty((n_in, 2), dtype=np.float64)
    shoe_min_z = np.empty(n_in, dtype=np.float64)
    human_foot_min_z = np.empty(n_in, dtype=np.float64)

    for k, frame in enumerate(frames):
      q, targets = self.retarget_frame(frame, max_iter=35 if k == 0 else self.max_iter)
      qpos_seq[k] = q
      self.data.qpos[:] = q
      mujoco.mj_forward(self.model, self.data)
      shoe_min_z[k] = _shoe_mesh_min_z(self.data, self.foot_hulls)
      human_foot_min_z[k] = min(
        float(frame[b][0][2]) for b in ("LeftFoot", "LeftToe", "RightFoot", "RightToe")
      )

      # Tracking diagnostics against scaled human targets (in meters).
      foot_errs[k, 0] = np.linalg.norm(
        self.data.xpos[self._body_id["left_foot_link"]] - targets["LeftFootMod"][0]
      )
      foot_errs[k, 1] = np.linalg.norm(
        self.data.xpos[self._body_id["right_foot_link"]] - targets["RightFootMod"][0]
      )
      hand_errs[k, 0] = np.linalg.norm(
        self.data.xpos[self._body_id["left_gripper_lower_link"]] - targets["LeftHand"][0]
      )
      hand_errs[k, 1] = np.linalg.norm(
        self.data.xpos[self._body_id["right_gripper_lower_link"]] - targets["RightHand"][0]
      )

    # Contact-aware local floor alignment: track the human mocap's local floor
    # baseline (canceling studio floor drift and outlier spikes), ground stance
    # frames cleanly onto z = 0 using Sprout's exact shoe-mesh convex hull, and
    # preserve scaled airborne height during running flight phases and jumps.
    win = max(int(round(4.0 * input_fps)), 15)
    human_floor_z = percentile_filter(human_foot_min_z, percentile=5, size=win, mode="nearest")
    # 2 cm deadzone absorbs ankle/toe joint-center roll on planted stance frames.
    human_clearance = np.maximum(0.0, human_foot_min_z - human_floor_z - 0.02)
    leg_scale = float(self.human_scale_table["LeftFootMod"])
    desired_shoe_z = leg_scale * human_clearance
    z_shift_per_frame = gaussian_filter1d(desired_shoe_z - shoe_min_z, sigma=1.5)
    qpos_seq[:, 2] += z_shift_per_frame
    shoe_min_z += z_shift_per_frame

    if clamp_penetration:
      # Lift any remaining residual micro-penetration (< 0) flush to z = 0.
      dip = np.minimum(shoe_min_z, 0.0)
      qpos_seq[:, 2] -= dip
      shoe_min_z -= dip

    # Ensure root quaternion sign continuity before SLERP resampling.
    qpos_seq[:, 3:7] = _remove_quat_flips(qpos_seq[:, 3:7])

    # Resample from input_fps (30 Hz) to output_fps (50 Hz).
    t_in = np.arange(n_in, dtype=np.float64) / input_fps
    duration = t_in[-1]
    dt_out = 1.0 / output_fps
    n_out = math.floor(duration / dt_out + 1e-6) + 1
    t_out = np.minimum(np.arange(n_out, dtype=np.float64) * dt_out, duration)

    root_pos_w = np.column_stack(
      [np.interp(t_out, t_in, qpos_seq[:, c]) for c in range(3)]
    )
    # Center initial XY at (0, 0) for clean flat-plane resets.
    root_pos_w[:, 0] -= root_pos_w[0, 0]
    root_pos_w[:, 1] -= root_pos_w[0, 1]

    slerp = Slerp(t_in, R.from_quat(qpos_seq[:, 3:7], scalar_first=True))
    root_rot_out = slerp(t_out)
    root_quat_w = _remove_quat_flips(root_rot_out.as_quat(scalar_first=True))

    joint_pos = np.column_stack(
      [np.interp(t_out, t_in, qpos_seq[:, 7 + j]) for j in range(len(self.joint_names))]
    )

    # Compute smooth velocities at output_fps.
    root_lin_vel_w = np.gradient(root_pos_w, dt_out, axis=0)
    joint_vel = np.gradient(joint_pos, dt_out, axis=0)

    # Exact world-frame angular velocity from SO(3) central differences.
    root_ang_vel_w = np.zeros((n_out, 3), dtype=np.float64)
    if n_out >= 3:
      delta_mid = root_rot_out[2:] * root_rot_out[:-2].inv()
      root_ang_vel_w[1:-1] = delta_mid.as_rotvec() / (2.0 * dt_out)
    root_ang_vel_w[0] = (root_rot_out[1] * root_rot_out[0].inv()).as_rotvec() / dt_out
    root_ang_vel_w[-1] = (root_rot_out[-1] * root_rot_out[-2].inv()).as_rotvec() / dt_out

    out_path = Path(output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
      out_path,
      fps=np.array([output_fps], dtype=np.float32),
      joint_names=np.array(self.joint_names),
      root_pos_w=root_pos_w.astype(np.float32),
      root_quat_w=root_quat_w.astype(np.float32),
      root_lin_vel_w=root_lin_vel_w.astype(np.float32),
      root_ang_vel_w=root_ang_vel_w.astype(np.float32),
      joint_pos=joint_pos.astype(np.float32),
      joint_vel=joint_vel.astype(np.float32),
    )

    elapsed = time.perf_counter() - t0
    return RetargetMetrics(
      clip_name=Path(bvh_path).stem,
      input_frames=n_in,
      output_frames=n_out,
      input_fps=input_fps,
      output_fps=output_fps,
      foot_pos_err_mean_cm=float(foot_errs.mean() * 100.0),
      foot_pos_err_p95_cm=float(np.percentile(foot_errs, 95) * 100.0),
      hand_pos_err_mean_cm=float(hand_errs.mean() * 100.0),
      hand_pos_err_p95_cm=float(np.percentile(hand_errs, 95) * 100.0),
      shoe_z_min_cm=float(shoe_min_z.min() * 100.0),
      shoe_z_p5_cm=float(np.percentile(shoe_min_z, 5) * 100.0),
      shoe_z_median_cm=float(np.median(shoe_min_z) * 100.0),
      max_joint_vel_rads=float(np.abs(joint_vel).max()),
      p99_joint_vel_rads=float(np.percentile(np.abs(joint_vel), 99)),
      elapsed_s=elapsed,
    )

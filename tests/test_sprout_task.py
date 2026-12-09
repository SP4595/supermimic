"""Tests for Fauna Robotics Sprout robot asset and SuperMimic-GenCoord-Sprout task."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.utils.forward_kinematics import ForwardKinematics

import supermimic.tasks  # noqa: F401
from supermimic.assets.sprout import (
  SPROUT_ACTION_SCALE,
  SPROUT_FOOT_COLLISION_PATTERN,
  SPROUT_GRIPPER_JOINTS,
  SPROUT_TRACKED_BODIES,
  get_sprout_robot_cfg,
)


def test_sprout_task_registered():
  assert "SuperMimic-GenCoord-Sprout" in list_tasks()
  assert "SuperMimic-GenCoord-Sprout-SLAM" in list_tasks()
  cfg = load_env_cfg("SuperMimic-GenCoord-Sprout", play=False)
  assert cfg.commands["motion"].anchor_body_name == "torso_link"
  assert cfg.commands["motion"].body_names == SPROUT_TRACKED_BODIES
  assert cfg.commands["motion"].body_names[0] == "torso_link"
  assert len(SPROUT_TRACKED_BODIES) == 17
  assert cfg.actions["joint_pos"].scale == SPROUT_ACTION_SCALE
  assert cfg.sim.nconmax == 128
  assert cfg.sim.njmax == 450
  assert cfg.terminations["anchor_pos"].params["threshold"] == 0.25
  assert set(cfg.events) == {"foot_friction", "base_com", "encoder_bias"}
  assert (
    cfg.events["foot_friction"].params["asset_cfg"].geom_names
    == SPROUT_FOOT_COLLISION_PATTERN
  )


def test_sprout_entity_and_forward_kinematics_match_mujoco():
  entity = Entity(get_sprout_robot_cfg())
  model = entity.compile()

  assert model.njnt == 28  # 1 free joint + 27 hinge joints (native robot.xml)
  assert model.nu == 27  # 27 built-in position actuators (no duplicates)
  assert model.body(1).name == "torso_link"
  for gname in SPROUT_GRIPPER_JOINTS:
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, gname) >= 0

  # Sensors expected by SuperMimic proprio obs.
  sensor_names = {model.sensor(i).name for i in range(model.nsensor)}
  assert {"imu_ang_vel", "imu_lin_vel"} <= sensor_names

  # Foot & gripper upper/lower collision geoms are primitive boxes, not high-poly meshes.
  for box_geom in (
    "left_foot_collision",
    "right_foot_collision",
    "left_hand_collision",
    "right_hand_collision",
    "left_hand_upper_collision",
    "right_hand_upper_collision",
  ):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, box_geom)
    assert gid >= 0
    assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX

  # Whole-body floor contact uses condim=3 with realistic friction so hands,
  # knees, shins, and torso can push off the floor during lying-down / get-up.
  col_gids = [
    gid
    for gid in range(model.ngeom)
    if model.geom(gid).name.endswith("_collision")
  ]
  assert len(col_gids) == 19  # 17 body/lower-jaw boxes + 2 upper-jaw boxes
  for gid in col_gids:
    assert model.geom_condim[gid] == 3
    assert model.geom_friction[gid, 0] >= 0.5

  # ForwardKinematics agrees with mujoco.mj_forward across all 17 tracked bodies.
  body_ids = torch.tensor(
    [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in entity.body_names]
  )
  joint_q_adr = torch.tensor(
    [
      int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
      for n in entity.joint_names
    ]
  )
  tracked_rows = torch.tensor(
    entity.find_bodies(SPROUT_TRACKED_BODIES, preserve_order=True)[0], dtype=torch.long
  )
  fk = ForwardKinematics(model, body_ids, joint_q_adr, tracked_rows)
  assert len(fk.joint_names) == 27

  rng = np.random.default_rng(0)
  data = mujoco.MjData(model)
  data.qpos[0:3] = [0.1, -0.2, 0.65]
  q = rng.normal(size=4)
  data.qpos[3:7] = q / np.linalg.norm(q)
  lo, hi = model.jnt_range[1:].T
  data.qpos[7:] = rng.uniform(lo * 0.5, hi * 0.5)
  data.qvel[:] = rng.normal(scale=0.3, size=model.nv)
  mujoco.mj_forward(model, data)

  # Free-joint qvel[3:6] is body-local; ForwardKinematics expects world-frame root ang vel.
  root_ang_w = data.xmat[1].reshape(3, 3) @ data.qvel[3:6]
  pos_fk, quat_fk, lin_fk, ang_fk = fk(
    torch.tensor(data.qpos[0:3], dtype=torch.float32).unsqueeze(0),
    torch.tensor(data.qpos[3:7], dtype=torch.float32).unsqueeze(0),
    torch.tensor(data.qpos[7:], dtype=torch.float32).unsqueeze(0),
    torch.tensor(data.qvel[0:3], dtype=torch.float32).unsqueeze(0),
    torch.tensor(root_ang_w, dtype=torch.float32).unsqueeze(0),
    torch.tensor(data.qvel[6:], dtype=torch.float32).unsqueeze(0),
  )

  tracked_gids = [int(body_ids[r]) for r in tracked_rows]
  pos_mj = torch.tensor(data.xpos[tracked_gids], dtype=torch.float32)
  quat_mj = torch.tensor(data.xquat[tracked_gids], dtype=torch.float32)
  lin_mj = np.zeros((len(tracked_gids), 3))
  ang_mj = np.zeros((len(tracked_gids), 3))
  for i, bid in enumerate(tracked_gids):
    vel6 = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, bid, vel6, 0)
    ang_mj[i] = vel6[:3]
    lin_mj[i] = vel6[3:]

  assert torch.allclose(pos_fk[0], pos_mj, atol=1e-5)
  # Quaternions q and -q represent the same orientation.
  dots = (quat_fk[0] * quat_mj).sum(dim=-1).abs()
  assert torch.allclose(dots, torch.ones_like(dots), atol=1e-5)
  assert torch.allclose(lin_fk[0], torch.tensor(lin_mj, dtype=torch.float32), atol=1e-5)
  assert torch.allclose(ang_fk[0], torch.tensor(ang_mj, dtype=torch.float32), atol=1e-5)


def test_native_gripper_motion_synthesis_floor_safety_and_signs():
  from supermimic.retargeting.finger_motions import (
    GRIPPER_MAX_OPEN_RAD,
    synthesize_gripper_trajectories,
  )

  fps = 50.0
  n = 1500  # 30 s
  lz = np.full(n, 0.50)
  rz = np.full(n, 0.50)
  # Simulate left hand planted on floor for frames 500..750 (5 s).
  lz[500:750] = 0.05

  q = synthesize_gripper_trajectories(
    n, fps, "unit_test_clip", left_palm_z=lz, right_palm_z=rz
  )
  assert q.shape == (n, 2)
  # Native mirror sign: left opens positive [0, +1.15], right opens negative [-1.15, 0].
  assert q[:, 0].min() >= -1e-6 and q[:, 0].max() <= GRIPPER_MAX_OPEN_RAD + 1e-6
  assert q[:, 1].max() <= 1e-6 and q[:, 1].min() >= -GRIPPER_MAX_OPEN_RAD - 1e-6
  # Rich open-close excursion during free-hand segments.
  assert q[:400, 0].max() - q[:400, 0].min() > 0.5
  assert q[:400, 1].max() - q[:400, 1].min() > 0.5
  # Floor-contact window closes left jaw smoothly flat (0.0 rad).
  assert np.abs(q[540:710, 0]).max() < 0.05
  # Velocity stays well within actuator-feasible bounds.
  qdot = np.gradient(q, 1.0 / fps, axis=0)
  assert np.abs(qdot).max() < 5.5


def test_local_resume_helpers(tmp_path):
  import pytest
  import torch.nn as nn

  from supermimic.runners.supermimic_runner import (
    load_local_policy,
    load_local_world_model,
  )

  class _DummyWM:
    def __init__(self):
      self.loaded = None

    def load_bundle(self, bundle):
      self.loaded = bundle

  with pytest.raises(FileNotFoundError):
    load_local_world_model(str(tmp_path), _DummyWM(), "cpu")

  torch.save({"dynamics": {"w": torch.tensor([1.0])}}, tmp_path / "world_model.pt")
  wm = _DummyWM()
  load_local_world_model(str(tmp_path), wm, "cpu")
  assert wm.loaded is not None and "dynamics" in wm.loaded

  actor = nn.Linear(4, 2)
  critic = nn.Linear(4, 1)
  torch.save(actor.state_dict(), tmp_path / "actor.pt")
  torch.save(critic.state_dict(), tmp_path / "critic.pt")
  actor_b = nn.Linear(4, 2)
  critic_b = nn.Linear(4, 1)
  load_local_policy(str(tmp_path), actor_b, critic_b, "cpu")
  assert torch.allclose(actor.weight, actor_b.weight)
  assert torch.allclose(critic.weight, critic_b.weight)


def test_sprout_reward_weights_and_wm_parity():
  from types import SimpleNamespace

  from supermimic.representations import StateRepresentation
  from supermimic.utils.tracking_reward import tracking_reward

  cfg_sprout = load_env_cfg("SuperMimic-GenCoord-Sprout", play=False)
  cfg_g1 = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
  assert cfg_sprout.rewards["action_rate_l2"].weight == -0.025
  assert cfg_g1.rewards["action_rate_l2"].weight == -0.1
  assert get_sprout_robot_cfg().articulation.soft_joint_pos_limit_factor == 0.95

  # Verify StateRepresentation.bind picks up custom action_rate_l2 weight.
  dummy_rep = SimpleNamespace()
  dummy_env = SimpleNamespace(
    cfg=cfg_sprout,
    scene={"robot": SimpleNamespace(data=SimpleNamespace(soft_joint_pos_limits=torch.zeros(1, 27, 2)))},
  )
  StateRepresentation.bind(dummy_rep, dummy_env, None)  # type: ignore[arg-type]
  assert dummy_rep._action_rate_weight == 0.025
  assert dummy_rep._joint_limit_weight == 2.0
  assert dummy_rep._joint_pos_weight == 0.75
  assert dummy_rep._joint_pos_std == 0.30

  # Verify tracking_reward scales action_rate penalty linearly with action_rate_weight
  # and adds exact Gaussian motion_joint_pos reward when enabled.
  aux = torch.tensor([[0.0, 0.0, 0.64, 1.0, 0.0, 0.0, 0.0]])
  pos = torch.zeros(1, 17, 3)
  pos[0, 0, 2] = 0.64
  rot = torch.eye(3).view(1, 1, 3, 3).repeat(1, 17, 1, 1)
  quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).repeat(1, 17, 1)
  vel = torch.zeros(1, 17, 3)
  jstate = torch.zeros(1, 54)
  limits = torch.tensor([[-1.0, 1.0]]).repeat(27, 1)
  a0 = torch.zeros(1, 27)
  a1 = torch.ones(1, 27)  # sum((a1 - a0)^2) = 27.0
  r_default = tracking_reward(aux, pos, rot, vel, vel, jstate, a1, a0, pos, quat, vel, vel, limits, 0.02)
  r_sprout = tracking_reward(
    aux, pos, rot, vel, vel, jstate, a1, a0, pos, quat, vel, vel, limits, 0.02,
    action_rate_weight=0.025,
  )
  assert torch.allclose(r_sprout - r_default, torch.tensor([0.02 * (0.1 - 0.025) * 27.0]), atol=1e-5)

  target_q = torch.full((1, 27), 0.30)  # mean sq err = 0.09 == std^2 -> exp(-1)
  r_jpos = tracking_reward(
    aux, pos, rot, vel, vel, jstate, a1, a0, pos, quat, vel, vel, limits, 0.02,
    action_rate_weight=0.025,
    target_joint_pos=target_q,
    joint_pos_weight=0.75,
    joint_pos_std=0.30,
  )
  expected_bonus = 0.02 * 0.75 * float(np.exp(-1.0))
  assert torch.allclose(r_jpos - r_sprout, torch.tensor([expected_bonus]), atol=1e-5)

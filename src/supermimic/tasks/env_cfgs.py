"""Environment configurations for SuperMimic representations."""

from __future__ import annotations

from typing import cast

import mjlab.envs.mdp as mdp
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from supermimic.assets.sprout import (
  SPROUT_ACTION_SCALE,
  SPROUT_FOOT_COLLISION_PATTERN,
  SPROUT_TRACKED_BODIES,
  get_sprout_robot_cfg,
)
from supermimic.representations import (
  PROPRIO_NOISE_HALF_WIDTHS,
  SLAM_PROPRIO_NOISE_HALF_WIDTHS,
  assemble_anchor_window,
  motion_anchor_window,
  motion_goal_window,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  """Factory for observation terms that read a single asset data attribute."""

  def fn(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
  ) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    val = getattr(asset.data, attr_name)
    return val - env.scene.env_origins if subtract_origins else val

  return fn


root_pos = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
root_ori = _make_asset_obs_fn("root_link_quat_w")
root_lin_vel = _make_asset_obs_fn("root_link_lin_vel_w")
root_ang_vel = _make_asset_obs_fn("root_link_ang_vel_w")
joint_pos = _make_asset_obs_fn("joint_pos")
joint_vel = _make_asset_obs_fn("joint_vel")


def root_height_z(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Root link height ``z`` relative to env origin, ``(E, 1)``."""
  asset = env.scene[asset_cfg.name]
  return (asset.data.root_link_pos_w - env.scene.env_origins)[:, 2:3]


def slam_valid_ones(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Clean raw SLAM availability flag (1.0); masked at runtime by runner/WM."""
  return torch.ones((env.num_envs, 1), device=env.device, dtype=torch.float32)


def motion_joint_pos_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Gaussian-kernel joint-position tracking reward (resolves wrist/finger nullspace)."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  robot = env.scene["robot"]
  error = torch.square(robot.data.joint_pos - command.joint_pos).mean(dim=-1)
  return torch.exp(-error / std**2)


# ---------------------------------------------------------------------------
# Maximal coordinate observation terms
# ---------------------------------------------------------------------------


def _make_body_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  """Factory for observation terms that read a MotionCommand body attribute."""

  def fn(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    val = getattr(command, attr_name)
    if subtract_origins:
      val = val - env.scene.env_origins.unsqueeze(1)
    return val.reshape(env.num_envs, -1)

  return fn


body_pos_w = _make_body_obs_fn("robot_body_pos_w", subtract_origins=True)
body_quat_w = _make_body_obs_fn("robot_body_quat_w")
body_lin_vel_w = _make_body_obs_fn("robot_body_lin_vel_w")
body_ang_vel_w = _make_body_obs_fn("robot_body_ang_vel_w")


def motion_command_window(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Goal command: joint targets over a future window of reference frames."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  return motion_goal_window(command.motion, command.time_steps)


def _motion_anchor_rel(
  env: ManagerBasedRlEnv, command_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """Windowed motion anchor as ``(rel_pos, rel_ori)`` in the robot root frame.

  ``env_origins`` is added so the motion anchor shares ``robot_anchor_pos_w``'s
  world frame before the relative transform.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  target_pos, target_quat = motion_anchor_window(command.motion, command.time_steps)
  target_pos = target_pos + env.scene.env_origins[:, None, :]
  return assemble_anchor_window(
    command.robot_anchor_pos_w, command.robot_anchor_quat_w, target_pos, target_quat
  )


def motion_anchor_pos_b(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Windowed anchor translation relative to the robot root (world-model only)."""
  return _motion_anchor_rel(env, command_name)[0]


def motion_anchor_ori_b(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Windowed anchor orientation (rot6d) relative to the robot root."""
  return _motion_anchor_rel(env, command_name)[1]


# ---------------------------------------------------------------------------
# Configuration factories
# ---------------------------------------------------------------------------


def _add_term(
  terms: dict[str, ObservationTermCfg],
  name: str,
  func,
  noise_table: dict[str, float] = PROPRIO_NOISE_HALF_WIDTHS,
  **params,
) -> None:
  """Insert a proprio term keyed by ``name``; noise pulled from the shared spec."""
  half = noise_table[name]
  kwargs: dict = {"func": func}
  if params:
    kwargs["params"] = params
  if half > 0:
    kwargs["noise"] = Unoise(n_min=-half, n_max=half)
  terms[name] = ObservationTermCfg(**kwargs)


def _sensor_actor_group() -> ObservationGroupCfg:
  """Sensor-only proprio for the actor — what the deployed robot reads.

  Layout: ``[projected_gravity(3), base_ang_vel(3), joint_pos_rel(N),
  joint_vel(N), actions(A)]``. Motion targets live in the ``goal`` group.
  ``enable_corruption=False``: noise is owned by
  ``representations.proprio_noise_bounds`` so train and BPTT rollout
  share one noise spec.
  """
  terms: dict[str, ObservationTermCfg] = {}
  _add_term(terms, "projected_gravity", mdp.projected_gravity)
  _add_term(terms, "base_ang_vel", mdp.builtin_sensor, sensor_name="robot/imu_ang_vel")
  _add_term(terms, "joint_pos", mdp.joint_pos_rel, biased=True)
  _add_term(terms, "joint_vel", mdp.joint_vel_rel)
  _add_term(terms, "actions", mdp.last_action)
  return ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=False
  )


def _slam_sensor_actor_group() -> ObservationGroupCfg:
  """Sensor proprio + optional SLAM self-state tail append.

  Layout: ``[projected_gravity(3), base_ang_vel(3), joint_pos_rel(N),
  joint_vel(N), actions(A), slam_lin_vel_b(3), slam_root_height(1),
  slam_valid(1)]``.
  """
  group = _sensor_actor_group()
  _add_term(
    group.terms,
    "slam_lin_vel_b",
    mdp.base_lin_vel,
    noise_table=SLAM_PROPRIO_NOISE_HALF_WIDTHS,
  )
  _add_term(
    group.terms,
    "slam_root_height",
    root_height_z,
    noise_table=SLAM_PROPRIO_NOISE_HALF_WIDTHS,
  )
  _add_term(
    group.terms,
    "slam_valid",
    slam_valid_ones,
    noise_table=SLAM_PROPRIO_NOISE_HALF_WIDTHS,
  )
  return group


def _goal_obs_group() -> ObservationGroupCfg:
  """Goal group, layout ``[command, rel_pos, rel_ori]`` matching wm_goal.

  ``motion_anchor_pos_b`` (rel_pos) is world-model only; the deployed actor drops
  it by name (see the exporter), so pos and ori stay separate terms.
  """
  return ObservationGroupCfg(
    terms={
      "command": ObservationTermCfg(func=motion_command_window),
      "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
      "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def _apply_gencoord_supermimic_overrides(
  cfg: ManagerBasedRlEnvCfg, anchor_body_name: str
) -> ManagerBasedRlEnvCfg:
  """Apply SuperMimic GenCoord observations, DR events, rewards, and terminations."""
  cfg.commands["motion"].anchor_body_name = anchor_body_name

  cfg.observations["actor"] = _sensor_actor_group()

  # Add full state observation group
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  # Add goal observation group
  cfg.observations["goal"] = _goal_obs_group()

  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }

  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  # cfg.rewards.pop("motion_global_root_pos", None)
  # cfg.rewards.pop("motion_global_root_ori", None)

  cfg.terminations.pop("ee_body_pos", None)

  return cfg


def gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create generalized-coordinate world model environment configuration based on G1 tracking."""
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  return _apply_gencoord_supermimic_overrides(cfg, anchor_body_name="pelvis")


def sprout_flat_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Fauna Robotics Sprout flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_sprout_robot_cfg()}
  cfg.scene.sensors = ()

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = SPROUT_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "torso_link"
  motion_cmd.body_names = SPROUT_TRACKED_BODIES

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = SPROUT_FOOT_COLLISION_PATTERN
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.02, 0.02),
    1: (-0.03, 0.03),
    2: (-0.03, 0.03),
  }

  cfg.terminations["anchor_pos"].params["threshold"] = 0.25

  cfg.sim.nconmax = 128
  cfg.sim.njmax = 450
  cfg.sim.mujoco.ls_iterations = 35

  cfg.viewer.body_name = "torso_link"
  cfg.viewer.distance = 2.2

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def sprout_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create generalized-coordinate world model env configuration for Sprout."""
  cfg = sprout_flat_tracking_env_cfg(play=play)
  cfg = _apply_gencoord_supermimic_overrides(cfg, anchor_body_name="torso_link")
  # Sprout uses SPROUT_ACTION_SCALE=0.25 (~2.2x smaller than G1's ~0.55), so
  # raw action steps are ~2.2x larger for the same joint velocity (~4.8x in L2).
  # Scale action_rate_l2 from -0.1 -> -0.025 to match G1's physical smoothness.
  cfg.rewards["action_rate_l2"].weight = -0.025
  # Direct joint-angle tracking resolves the parallel-axis nullspace between
  # wrist_pitch and the 3 co-axial finger joints, driving independent finger
  # open/close precision while keeping Sim and WorldModel rewards 1:1 identical.
  cfg.rewards["motion_joint_pos"] = RewardTermCfg(
    func=motion_joint_pos_error_exp,
    weight=0.75,
    params={"command_name": "motion", "std": 0.30},
  )
  return cfg


def sprout_slam_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Sprout GenCoord env configuration with optional SLAM actor inputs."""
  cfg = sprout_gencoord_env_cfg(play=play)
  cfg.observations["actor"] = _slam_sensor_actor_group()
  return cfg


def maxcoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create maximal-coordinate world model environment configuration.

  Extends the base gencoord_env_cfg by replacing the full_state and goal
  observation groups with per-body maximal coordinate versions.
  """
  cfg = gencoord_env_cfg(play=play)

  # Override full state: per-body maximal coordinates
  # Layout: [body_pos(B*3), body_quat(B*4), body_lin_vel(B*3), body_ang_vel(B*3)]
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "body_pos_w": ObservationTermCfg(
        func=body_pos_w,
        params={"command_name": "motion"},
      ),
      "body_quat_w": ObservationTermCfg(
        func=body_quat_w,
        params={"command_name": "motion"},
      ),
      "body_lin_vel_w": ObservationTermCfg(
        func=body_lin_vel_w,
        params={"command_name": "motion"},
      ),
      "body_ang_vel_w": ObservationTermCfg(
        func=body_ang_vel_w,
        params={"command_name": "motion"},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  cfg.observations["goal"] = _goal_obs_group()

  return cfg

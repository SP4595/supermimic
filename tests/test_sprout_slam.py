"""Tests for SuperMimic-GenCoord-Sprout-SLAM optional SLAM representation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.models import Dynamics, MultiEncoderAE
from supermimic.representations import (
  GOAL_REL_ORI_DIM,
  GOAL_REL_POS_DIM,
  NUM_GOAL_FRAMES,
  SLAM_GOAL_EXTRA_DIM,
  SLAM_PROPRIO_DIM,
  GenCoordRepresentation,
  SlamGenCoordRepresentation,
  create_representation,
)
from supermimic.tasks.env_cfgs import sprout_slam_gencoord_env_cfg
from supermimic.tasks.task_spec import (
  TasksCfg,
  resolve_task_specs,
)

NUM_JOINTS = 27
NUM_ACTIONS = 27
NUM_GOALS = NUM_GOAL_FRAMES * (2 * NUM_JOINTS) + GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM


def _make_slam_rep(actor_obs_mode: str = "proprio") -> SlamGenCoordRepresentation:
  default_q = torch.zeros(NUM_JOINTS)
  rep = create_representation(
    "slam_gencoord",
    full_state_dim=13 + 2 * NUM_JOINTS,
    num_actions=NUM_ACTIONS,
    dt=0.02,
    decimation=4,
    default_joint_pos=default_q,
    actor_obs_mode=actor_obs_mode,
  )
  assert isinstance(rep, SlamGenCoordRepresentation)
  return rep


def _make_dummy_motion(num_frames: int = 80, num_bodies: int = 17):
  torch.manual_seed(0)
  joint_pos = torch.randn(num_frames, NUM_JOINTS) * 0.2
  joint_vel = torch.randn(num_frames, NUM_JOINTS) * 0.5
  root_pos_w = torch.zeros(num_frames, 3)
  root_pos_w[:, 0] = torch.linspace(0.0, 2.0, num_frames)
  root_pos_w[:, 2] = 0.64
  root_quat_w = torch.zeros(num_frames, 4)
  root_quat_w[:, 0] = 1.0
  motion = SimpleNamespace(
    joint_pos=joint_pos,
    joint_vel=joint_vel,
    root_pos_w=root_pos_w,
    root_quat_w=root_quat_w,
    root_lin_vel_w=torch.zeros(num_frames, 3),
    root_ang_vel_w=torch.zeros(num_frames, 3),
    motion_ends=torch.tensor([num_frames], dtype=torch.long),
    time_step_total=num_frames,
  )

  def body_state(times: torch.Tensor):
    b = times.shape[0]
    pos = torch.zeros(b, num_bodies, 3)
    pos[:, 0] = root_pos_w[times]
    quat = torch.zeros(b, num_bodies, 4)
    quat[..., 0] = 1.0
    vel = torch.zeros(b, num_bodies, 3)
    avel = torch.zeros(b, num_bodies, 3)
    return pos, quat, vel, avel

  motion.body_state = body_state
  return motion


def test_slam_env_cfg_layout_and_noise_parity():
  """Env actor group and SlamGenCoordRepresentation widths/noise must agree."""
  cfg = sprout_slam_gencoord_env_cfg(play=False)
  terms = cfg.observations["actor"].terms
  assert list(terms.keys()) == [
    "projected_gravity",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
    "slam_lin_vel_b",
    "slam_root_height",
    "slam_valid",
  ]

  rep = _make_slam_rep()
  assert isinstance(rep, SlamGenCoordRepresentation)
  assert rep.proprio_term_widths(NUM_ACTIONS) == [3, 3, 27, 27, 27, 3, 1, 1]
  assert rep.proprio_obs_dim(NUM_ACTIONS) == 87 + SLAM_PROPRIO_DIM == 92
  assert rep.actor_goal_dim(NUM_GOALS) == 600 + SLAM_GOAL_EXTRA_DIM == 631

  bounds = rep.proprio_noise_bounds(NUM_ACTIONS, device="cpu")
  assert bounds.shape == (92,)
  assert torch.allclose(bounds[87:90], torch.full((3,), 0.05))
  assert torch.allclose(bounds[90:91], torch.full((1,), 0.02))
  assert torch.allclose(bounds[91:92], torch.zeros(1))


def test_slam_sensor_synthesis_and_masking():
  """Synthesized WM sensor matches [base_87, v_b(3), z(1), valid(1)] and masks cleanly."""
  torch.manual_seed(42)
  rep = _make_slam_rep()
  batch = 6
  full_state = torch.zeros(batch, rep.full_state_dim)
  full_state[:, 2] = 0.64  # root z
  full_state[:, 3] = 1.0  # identity quat w=1
  full_state[:, 7 : 7 + NUM_JOINTS] = torch.randn(batch, NUM_JOINTS) * 0.1
  v_idx = 7 + NUM_JOINTS
  full_state[:, v_idx : v_idx + 3] = torch.tensor([1.2, -0.3, 0.05])
  full_state[:, v_idx + 3 : v_idx + 6] = torch.tensor([0.1, -0.2, 0.3])
  full_state[:, v_idx + 6 :] = torch.randn(batch, NUM_JOINTS) * 0.2

  rep_state = rep.represent(full_state)
  aux_state = rep.extract_aux_state(full_state)
  joint_state = rep.joint_state(rep_state)
  last_action = torch.randn(batch, NUM_ACTIONS)
  sim_ctx = torch.zeros(batch, 1)

  sensor = rep.compute_actor_sensor(
    rep_state,
    sim_ctx,
    aux_state=aux_state,
    joint_state=joint_state,
    last_action=last_action,
    noisy=False,
  )
  assert sensor.shape == (batch, 92)
  assert torch.allclose(sensor[:, 60:87], last_action)
  assert torch.allclose(sensor[:, 87:90], full_state[:, v_idx : v_idx + 3], atol=1e-5)
  assert torch.allclose(sensor[:, 90:91], full_state[:, 2:3], atol=1e-5)
  assert torch.allclose(sensor[:, 91:92], torch.ones(batch, 1))

  # Masking after noise must produce exact zeros on slam_valid == 0 rows (no noise leak).
  noisy = rep.compute_actor_sensor(
    rep_state,
    sim_ctx,
    aux_state=aux_state,
    joint_state=joint_state,
    last_action=last_action,
    noisy=True,
  )
  slam_valid = torch.tensor([[1.0], [0.0], [1.0], [0.0], [0.0], [1.0]])
  masked = rep.mask_slam_sensor(noisy, slam_valid)
  off = slam_valid.squeeze(-1) == 0.0
  on = ~off
  assert torch.all(masked[off, 87:92] == 0.0)
  assert torch.all(masked[on, 91:92] == 1.0)
  assert torch.allclose(masked[:, :87], noisy[:, :87])

  # 3D history masking (B, H, 92).
  hist = noisy.unsqueeze(1).repeat(1, 4, 1)
  masked_hist = rep.mask_slam_sensor(hist, slam_valid)
  assert masked_hist.shape == (batch, 4, 92)
  assert torch.all(masked_hist[off, :, 87:92] == 0.0)
  assert torch.all(masked_hist[on, :, 91:92] == 1.0)


def test_slam_goal_layout_and_zero_masking():
  """wm_goal stays clean 630d; actor_goal is [base_600, rel_pos_30, valid_1] with exact masking."""
  rep = _make_slam_rep()
  base_rep = GenCoordRepresentation(NUM_JOINTS, torch.zeros(NUM_JOINTS))
  motion = _make_dummy_motion()

  times = torch.tensor([5, 10, 15, 20], dtype=torch.long)
  aux_state = torch.zeros(4, 7)
  aux_state[:, 0] = torch.tensor([0.0, 0.3, -0.2, 0.5])
  aux_state[:, 2] = 0.64
  aux_state[:, 3] = 1.0

  base_wm, base_actor = base_rep.compute_wm_goal(motion, times, aux_state)

  slam_valid = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
  wm_goal, actor_goal = rep.compute_wm_goal(
    motion, times, aux_state, slam_valid=slam_valid, slam_pos_noise=False
  )
  assert wm_goal.shape == (4, 630)
  assert actor_goal.shape == (4, 631)
  assert torch.allclose(wm_goal, base_wm, atol=1e-6)
  assert torch.allclose(actor_goal[:, :600], base_actor, atol=1e-6)

  # SLAM ON rows match wm_goal's rel_pos slice (540:570) and carry flag 1.0.
  assert torch.allclose(actor_goal[[0, 2], 600:630], wm_goal[[0, 2], 540:570], atol=1e-6)
  assert torch.all(actor_goal[[0, 2], 630] == 1.0)

  # SLAM OFF rows are strictly zero even with slam_pos_noise=True.
  wm_noisy, actor_noisy = rep.compute_wm_goal(
    motion, times, aux_state, slam_valid=slam_valid, slam_pos_noise=True
  )
  assert torch.allclose(wm_noisy, base_wm, atol=1e-6)  # Critic goal never corrupted
  assert torch.all(actor_noisy[[1, 3], 600:631] == 0.0)
  # SLAM ON rows with noise differ from clean rel_pos within +/- sqrt(3)*0.02 + eps.
  diff_on = (actor_noisy[[0, 2], 600:630] - wm_goal[[0, 2], 540:570]).abs()
  assert diff_on.max().item() > 0.0
  assert diff_on.max().item() <= 0.02 * 1.75


def test_world_model_env_slam_dropout_and_xy_perturbation():
  """WorldModelEnv aligns slam_valid between history & goal and perturbs XY only on SLAM-ON."""
  torch.manual_seed(123)
  rep = _make_slam_rep()
  motion = _make_dummy_motion()
  rep._soft_joint_pos_limits = torch.stack(
    [torch.full((NUM_JOINTS,), -3.0), torch.full((NUM_JOINTS,), 3.0)], dim=-1
  )

  # Dummy FK returning world root + 16 rigid offsets.
  def dummy_fk(root_pos, root_quat, qj, v_w, w_w, vj):
    b = root_pos.shape[0]
    pos = root_pos[:, None, :].expand(b, 17, 3).clone()
    quat = root_quat[:, None, :].expand(b, 17, 4).clone()
    lv = v_w[:, None, :].expand(b, 17, 3).clone()
    av = w_w[:, None, :].expand(b, 17, 3).clone()
    return pos, quat, lv, av

  rep.fk = dummy_fk

  # Build minimal mock vec env.
  mock_env = MagicMock()
  mock_env.unwrapped.step_dt = 0.02
  mock_env.cfg.rewards = {"r": SimpleNamespace(weight=5.0)}
  mock_env.cfg.terminations = {
    "anchor_pos": SimpleNamespace(params={"threshold": 0.2}),
    "anchor_ori": SimpleNamespace(params={"threshold": 0.8}),
  }
  motion_cmd = SimpleNamespace(motion=motion, motion_anchor_body_index=0)
  mock_env.unwrapped.command_manager.get_term.return_value = motion_cmd

  dynamics = Dynamics(
    rep,
    num_actions=NUM_ACTIONS,
    sim_ctx_dim=4,
    action_scale=torch.full((NUM_ACTIONS,), 0.25),
    action_offset=torch.zeros(NUM_ACTIONS),
    hidden_dims=(32,),
  )
  task_specs = resolve_task_specs(TasksCfg(), rep, NUM_GOALS, "cpu")[:1]
  wm_env = WorldModelEnv(
    dynamics=dynamics,
    representation=rep,
    env=mock_env,
    task_specs=task_specs,
    history_length=4,
    termination_softness=0.05,
    slam_on_prob=0.5,
    slam_bptt_toggle_prob=0.0,
    slam_bptt_xy_perturb=0.25,
    slam_bptt_xy_perturb_prob=1.0,
  )

  batch_size = 32
  full_state = torch.zeros(batch_size, rep.full_state_dim)
  full_state[:, 2] = 0.64
  full_state[:, 3] = 1.0
  sensor_win = torch.randn(batch_size, 4, 92)
  sensor_win[:, :, 91] = 1.0
  batch = TensorDict(
    {
      "state": full_state,
      "prev_action": torch.zeros(batch_size, NUM_ACTIONS),
      "sim_ctx": torch.zeros(batch_size, 4),
      "motion_time": torch.full((batch_size,), 10, dtype=torch.long),
      "sensor_window": sensor_win,
      "pad_mask": torch.zeros(batch_size, 4, dtype=torch.bool),
    },
    batch_size=[batch_size],
  )

  obs = wm_env.reset(batch)
  valid = obs["goal_motion"][:, -1]
  assert valid.sum() > 0 and valid.sum() < batch_size  # mixed ON/OFF

  # Latest history frame and goal slam_valid must match identically.
  assert torch.allclose(obs["history"][:, -1, -1], valid)
  # SLAM OFF rows must have zeroed SLAM dims in ALL history frames and goal.
  off = valid == 0.0
  on = valid == 1.0
  assert torch.all(obs["history"][off, :, 87:92] == 0.0)
  assert torch.all(obs["goal_motion"][off, 600:631] == 0.0)
  # XY perturbation applies ONLY on SLAM ON rows, never on SLAM OFF rows.
  xy_shift = (wm_env.aux_state[:, :2] - full_state[:, :2]).abs().max(dim=-1).values
  assert torch.all(xy_shift[off] == 0.0)
  assert torch.all(xy_shift[on] > 0.0)
  assert xy_shift[on].max().item() <= 0.25 + 1e-6

  # Step once and verify differentiability into Zero-Init SLAM actor weights.
  slam_actor = MultiEncoderAE(
    obs_dim=92,
    action_dim=NUM_ACTIONS,
    task_specs=task_specs,
    slot_mix={"motion": 1.0},
    latent_dim=32,
    hidden_dims=(64, 64),
    latent_bc_weight=0.0,
    history_length=4,
  )
  with torch.no_grad():
    slam_actor.encoders["motion"][0].weight[:, 600:] = 0.0
    for h in range(4):
      slam_actor.decoder[0].weight[:, 32 + h * 92 + 87 : 32 + (h + 1) * 92] = 0.0

  actions = slam_actor(obs)
  next_obs, reward, term_prob = wm_env.step(actions)
  assert next_obs["history"].shape == (batch_size, 4, 92)
  assert next_obs["goal_motion"].shape == (batch_size, 631)
  assert torch.all(next_obs["history"][off, :, 87:92] == 0.0)
  assert torch.all(next_obs["goal_motion"][off, 600:631] == 0.0)
  # Step 2 uses next_obs so gradients flow into SLAM encoder & decoder input columns.
  actions2 = slam_actor(next_obs)
  _, reward2, _ = wm_env.step(actions2)
  (-(reward + reward2)).mean().backward()
  enc_slam_grad = slam_actor.encoders["motion"][0].weight.grad[:, 600:].abs().max()
  dec_slam_grad = slam_actor.decoder[0].weight.grad[:, 32 + 3 * 92 + 87 :].abs().max()
  assert enc_slam_grad.item() > 0.0
  assert dec_slam_grad.item() > 0.0

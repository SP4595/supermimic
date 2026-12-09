"""Differentiable world model environment for motion tracking.

Replaces the physics simulator with a learned ``Dynamics`` + ``StateRepresentation``
while a reference motion clip supplies per-frame goals. The env holds state only
after ``reset()``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.models import Dynamics
  from supermimic.replay_buffer import ReplayBuffer
  from supermimic.representations import StateRepresentation


class WorldModelEnv:
  """Differentiable world model env for motion tracking.

  Observations hold the sensor ``history`` (B, history_length, sensor_dim), the
  privileged ``critic`` input and one ``goal_<name>`` per task. ``task_specs[0]``
  is the motion task, whose goal is the actor half of the motion target.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: RslRlVecEnvWrapper,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    slam_on_prob: float = 0.5,
    slam_bptt_toggle_prob: float = 0.005,
    slam_bptt_xy_perturb: float = 0.25,
    slam_bptt_xy_perturb_prob: float = 0.5,
  ) -> None:
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length
    self._has_optional_slam = getattr(representation, "has_optional_slam", False) is True
    self._slam_on_prob = float(slam_on_prob)
    self._slam_bptt_toggle_prob = float(slam_bptt_toggle_prob)
    self._slam_bptt_xy_perturb = float(slam_bptt_xy_perturb)
    self._slam_bptt_xy_perturb_prob = float(slam_bptt_xy_perturb_prob)
    self._slam_valid: torch.Tensor | None = None

    # Analytic per-step reward ceiling: positive tracking-reward weights, dt-scaled.
    self.max_step_reward = env.unwrapped.step_dt * sum(
      term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
    )

    # Reference-motion buffers.
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._anchor_index = motion_cmd.motion_anchor_body_index

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    terms = env.cfg.terminations
    self._termination_softness = termination_softness
    self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
    self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

  def reset(self, batch: TensorDict) -> TensorDict:
    """Reset state, goals and sensor history to ``batch``."""
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    # Raw policy outputs (pre-scale/offset). Dynamics handles the transform;
    # the reward path consumes these directly.
    self.last_actions = batch["prev_action"].detach().contiguous()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    if self._has_optional_slam:
      batch_size = full_states.shape[0]
      self._slam_valid = (
        torch.rand(
          (batch_size, 1), device=full_states.device, dtype=full_states.dtype
        )
        < self._slam_on_prob
      ).to(full_states.dtype)
      if self._slam_bptt_xy_perturb > 0.0 and self._slam_bptt_xy_perturb_prob > 0.0:
        perturb_mask = (self._slam_valid > 0.5) & (
          torch.rand_like(self._slam_valid) < self._slam_bptt_xy_perturb_prob
        )
        xy_delta = (
          torch.rand(
            (batch_size, 2), device=full_states.device, dtype=full_states.dtype
          )
          * 2
          - 1
        ) * self._slam_bptt_xy_perturb
        xy_delta = xy_delta * perturb_mask.to(xy_delta.dtype)
        self.aux_state = torch.cat(
          [self.aux_state[:, :2] + xy_delta, self.aux_state[:, 2:]], dim=-1
        )
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def _step_dynamics(
    self,
    rep_state: torch.Tensor,
    actions: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    next_aux, next_rep = self.dynamics(rep_state, actions, aux_state, sim_ctx)
    next_js = self.representation.joint_state(next_rep)
    return next_aux, next_rep, next_js

  def _step_reward_and_term(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    actions: torch.Tensor,
    last_actions: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor,
    ref_body_ang_vel_w: torch.Tensor,
    ref_joint_pos: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    term_prob = self._compute_term_prob(aux_state, ref_body_pos_w, ref_body_quat_w)
    rewards = self.representation.compute_wm_reward_from_reference(
      rep_state,
      aux_state,
      joint_state,
      actions,
      last_actions,
      ref_body_pos_w,
      ref_body_quat_w,
      ref_body_lin_vel_w,
      ref_body_ang_vel_w,
      target_joint_pos=ref_joint_pos,
    )
    return rewards, term_prob

  def compile_step_stages(self) -> None:
    """Compile dynamics, reward/termination, command, and sensor stages separately
    so Inductor avoids superlinear compile explosion on deep multi-body FK graphs."""
    self._step_dynamics = torch.compile(self._step_dynamics)
    self._step_reward_and_term = torch.compile(self._step_reward_and_term)
    self._compute_commands = torch.compile(self._compute_commands)
    self._synth_sensor = torch.compile(self._synth_sensor)
    self.reset = torch.compile(self.reset)

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """Advance one step. Termination and reward score the post-step state against
    the pre-step reference frame, as the simulator does before advancing the clip."""
    self.aux_state, self.rep_state, self.joint_state = self._step_dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    rewards, term_prob = self._step_reward_and_term(
      self.rep_state,
      self.aux_state,
      self.joint_state,
      actions,
      self.last_actions,
      *self._ref_body_state,
      self._ref_joint_pos,
    )
    self.last_actions = actions

    if (
      self._has_optional_slam
      and self._slam_valid is not None
      and self._slam_bptt_toggle_prob > 0.0
    ):
      flip = torch.rand_like(self._slam_valid) < self._slam_bptt_toggle_prob
      self._slam_valid = torch.where(flip, 1.0 - self._slam_valid, self._slam_valid)

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    """Synthesize the actor's sensor from the current WM state."""
    sensor = self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )
    if self._has_optional_slam and self._slam_valid is not None:
      sensor = self.representation.mask_slam_sensor(sensor, self._slam_valid)
    return sensor

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self._wm_goal_obs, self.sim_ctx], dim=-1)
    return build_actor_obs_td(self._task_goal_obs, history, critic)

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
  ) -> torch.Tensor:
    """Soft termination from the real threshold rules."""
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    # Gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit quaternion.
    ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
    root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
    tilt_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      tilt_error / self._anchor_ori_threshold,
    )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _compute_commands(self) -> None:
    """Advance the reference clip one frame (clamped at clip ends) and refresh."""
    next_motion_times = self.motion_times + 1
    # Membership in the sorted clip ends; torch.isin syncs the host on long lists.
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self) -> None:
    """Compute the reference body state at ``motion_times`` and rebuild goals."""
    self._ref_body_state = self.motion.body_state(self.motion_times)
    self._ref_joint_pos = self.motion.joint_pos[self.motion_times]
    if self._has_optional_slam and self._slam_valid is not None:
      self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
        self.motion,
        self.motion_times,
        self.aux_state,
        slam_valid=self._slam_valid,
        slam_pos_noise=True,
      )
    else:
      self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
        self.motion, self.motion_times, self.aux_state
      )
    self._task_goal_obs = {"motion": actor_goal}
    for ts in self.task_specs[1:]:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    """Noise the sampled predecessor window; clamp-padded slots (before the
    episode start) share the oldest real frame's single noise realization, the
    way the real-sim ring's reset padding does."""
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]  # padding is a leading run (sample_causal)
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    past = torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)
    if self._has_optional_slam and self._slam_valid is not None:
      past = self.representation.mask_slam_sensor(past, self._slam_valid)
    return past


def sample_start(
  buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
  """Start states for :meth:`WorldModelEnv.reset`. With history_length > 1 each carries
  ``sensor_window``, the H frames ending at it, and ``pad_mask``, their padded slots."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)

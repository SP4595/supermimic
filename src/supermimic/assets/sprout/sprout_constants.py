"""Fauna Robotics Sprout robot constants for mjlab / SuperMimic.

Sprout robot model, Copyright Amazon.com, Inc. or its affiliates,
licensed under CC BY 4.0 (see LICENSE and NOTICE alongside robot.xml).
Motor parameters and nominal standing pose follow Fauna-Robotics/fauna-lab.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and spec factory.
##

SPROUT_XML: Path = Path(__file__).parent / "robot.xml"
assert SPROUT_XML.exists(), f"Missing Sprout MJCF: {SPROUT_XML}"

SPROUT_FOOT_COLLISION_PATTERN = r"^(left|right)_foot_collision$"

SPROUT_FINGER_JOINTS: tuple[str, ...] = (
  "left_thumb_joint",
  "left_index_joint",
  "left_middle_joint",
  "right_thumb_joint",
  "right_index_joint",
  "right_middle_joint",
)

# Uniform finger joint range [rad]: q = 0.0 is wide open (~10.8 cm aperture),
# q = 0.30 is natural relaxed open (~7.4 cm), q = 0.85 is closed tripod pinch
# (~1.95 cm tip-to-tip center spacing, zero interpenetration).
SPROUT_FINGER_JOINT_RANGE: tuple[float, float] = (-0.20, 0.95)
SPROUT_FINGER_HOME_QPOS: float = 0.30

# Primitive box colliders fitted directly to the CAD collision-mesh AABBs in
# each link's body frame (replacing the 3k–8k-face STL collision meshes so
# MuJoCo Warp runs fast and contact solver converges cleanly while preserving
# all CAD visual meshes). The hands are replaced below by a 3-finger gripper.
_PRIMITIVE_COLLIDERS: tuple[
  tuple[str, str, tuple[float, float, float], tuple[float, float, float]], ...
] = (
  # (body_name, geom_name, pos, half_extents)
  ("left_foot_link", "left_foot_collision", (0.0265, -0.0244, -0.0802), (0.0849, 0.0375, 0.0128)),
  ("right_foot_link", "right_foot_collision", (0.0265, 0.0244, -0.0802), (0.0849, 0.0375, 0.0128)),
  ("torso_link", "torso_collision", (-0.0237, 0.0, 0.1768), (0.1034, 0.1162, 0.1620)),
  ("pelvis_link", "pelvis_collision", (0.0, 0.0, -0.0382), (0.0606, 0.0813, 0.0592)),
  ("head_link", "head_collision", (0.0085, -0.0218, 0.0204), (0.0720, 0.0991, 0.0470)),
  ("left_femur_upper_link", "left_thigh_upper_collision", (-0.0353, 0.0, -0.0563), (0.0547, 0.0474, 0.0999)),
  ("right_femur_upper_link", "right_thigh_upper_collision", (-0.0353, 0.0, -0.0563), (0.0547, 0.0474, 0.0999)),
  ("left_femur_lower_link", "left_knee_collision", (-0.0286, 0.0002, -0.0778), (0.0531, 0.0462, 0.0624)),
  ("right_femur_lower_link", "right_knee_collision", (-0.0286, -0.0002, -0.0778), (0.0531, 0.0462, 0.0624)),
  ("left_tibia_link", "left_shin_collision", (0.0, 0.0343, -0.1107), (0.0497, 0.0439, 0.1584)),
  ("right_tibia_link", "right_shin_collision", (0.0, -0.0343, -0.1107), (0.0497, 0.0439, 0.1584)),
  ("left_humerus_upper_link", "left_upper_arm_collision", (-0.0273, 0.0455, -0.0001), (0.0368, 0.0812, 0.0367)),
  ("right_humerus_upper_link", "right_upper_arm_collision", (-0.0273, -0.0455, -0.0001), (0.0368, 0.0812, 0.0367)),
  ("left_radius_link", "left_forearm_collision", (-0.0073, 0.0293, -0.0272), (0.0393, 0.0622, 0.0326)),
  ("right_radius_link", "right_forearm_collision", (-0.0073, -0.0293, -0.0272), (0.0393, 0.0622, 0.0326)),
)

# Sprout industrial-design palette for the custom 3-finger hands.
_HAND_SHELL_RGBA = (0.88, 0.88, 0.86, 1.0)
_HAND_PAD_RGBA = (0.18, 0.20, 0.23, 1.0)
_HAND_ACCENT_RGBA = (0.64, 0.64, 0.24, 1.0)
_HAND_COLLIDER_RGBA = (0.2, 0.6, 0.2, 0.3)


def _attach_three_finger_hand(spec: mujoco.MjSpec, side: str, sign_y: float) -> None:
  """Replace Sprout's 1-DoF clam-shell jaw on ``side`` with a 3-DoF 3-finger hand.

  Frame conventions in ``{side}_gripper_lower_link`` (palm):
    - Wrist centerline: ``x_c = -0.02155``, ``z_c = -0.0006``.
    - Distal direction (wrist -> fingertips): ``sign_y * Y`` (+Y left, -Y right).
    - Palm inward / grasping face: ``-Z``; dorsal / back of hand: ``+Z``.
    - Anterior (index side): ``+X``; posterior (middle side): ``-X``.

  Every finger joint uses positive flexion (+q = curl inward toward the grasp
  pocket, q = 0 = open) by flipping the hinge axis with ``sign_y``:
    - Index & middle: ``axis = (-sign_y, 0, 0)`` (curls ``sign_y * Y`` -> ``-Z``).
    - Opposing thumb: ``axis = (+sign_y, 0, 0)`` (curls ``sign_y * Y`` -> ``+Z``).

  Each finger body's origin is placed at its distal fingertip pad with the
  hinge anchored back at the knuckle (``jnt_pos = -tip_offset``), so standard
  SuperMimic body position, orientation, and velocity tracking rewards directly
  supervise both fingertip pose and finger flexion angle.
  """
  x_c = -0.02155
  z_c = -0.0006
  s = sign_y

  # Remove old 1-DoF upper jaw body and any contact excludes referencing it.
  upper_name = f"{side}_gripper_upper_link"
  for ex in list(spec.excludes):
    if ex.bodyname1 == upper_name or ex.bodyname2 == upper_name:
      spec.delete(ex)
  upper_body = spec.body(upper_name)
  if upper_body is not None:
    spec.delete(upper_body)

  palm = spec.body(f"{side}_gripper_lower_link")
  # Strip old clam-shell visual geom and mesh.
  for geom in list(spec.geoms):
    if geom.name in {
      f"{side}_gripper_lower_link_visual",
      f"{side}_gripper_upper_link_visual",
    }:
      spec.delete(geom)
  for mesh in list(spec.meshes):
    if mesh.name in {
      f"{side}_gripper_lower_link.obj",
      f"{side}_gripper_upper_link.obj",
    }:
      spec.delete(mesh)

  # Updated palm inertial properties (housing + 3 finger micro-servos).
  # robot.xml uses fullinertia on this body, so overwrite fullinertia directly.
  palm.mass = 0.34
  palm.ipos = (x_c, s * 0.032, z_c)
  palm.fullinertia = (0.00024, 0.00018, 0.00028, 0.0, 0.0, 0.0)

  # Visual palm: wrist collar, main white housing, dark inner grip pad, side accents.
  palm.add_geom(
    name=f"{side}_palm_collar_visual",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(x_c, s * 0.005, z_c),
    size=(0.023, 0.015, 0.015),
    group=2,
    contype=0,
    conaffinity=0,
    rgba=_HAND_PAD_RGBA,
  )
  palm.add_geom(
    name=f"{side}_palm_housing_visual",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(x_c, s * 0.036, z_c),
    size=(0.029, 0.027, 0.014),
    group=2,
    contype=0,
    conaffinity=0,
    rgba=_HAND_SHELL_RGBA,
  )
  palm.add_geom(
    name=f"{side}_palm_pad_visual",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(x_c, s * 0.038, z_c - 0.014),
    size=(0.024, 0.021, 0.003),
    group=2,
    contype=0,
    conaffinity=0,
    rgba=_HAND_PAD_RGBA,
  )
  palm.add_geom(
    name=f"{side}_palm_accent_visual",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(x_c, s * 0.022, z_c + 0.0145),
    size=(0.022, 0.006, 0.002),
    group=2,
    contype=0,
    conaffinity=0,
    rgba=_HAND_ACCENT_RGBA,
  )
  # Palm primitive box collider (keeps *_hand_collision naming).
  palm.add_geom(
    name=f"{side}_hand_collision",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(x_c, s * 0.035, z_c),
    size=(0.029, 0.028, 0.015),
    group=3,
    rgba=_HAND_COLLIDER_RGBA,
    contype=0,
    conaffinity=1,
  )

  # Three articulated curved 2-segment fingers (1 opposing thumb + 2 fingers).
  finger_specs: tuple[
    tuple[
      str,
      tuple[float, float, float],  # knuckle position in palm frame
      tuple[float, float, float],  # proximal joint -> mid knuckle offset
      tuple[float, float, float],  # proximal joint -> fingertip offset
      tuple[float, float, float],  # hinge axis (+q = flex inward)
    ],
    ...,
  ] = (
    (
      "thumb",
      (x_c, s * 0.056, z_c - 0.013),
      (0.0, s * 0.020, -0.034),
      (0.0, s * 0.050, -0.044),
      (s, 0.0, 0.0),
    ),
    (
      "index",
      (x_c + 0.018, s * 0.062, z_c + 0.011),
      (0.0, s * 0.026, 0.032),
      (0.0, s * 0.058, 0.038),
      (-s, 0.0, 0.0),
    ),
    (
      "middle",
      (x_c - 0.018, s * 0.062, z_c + 0.011),
      (0.0, s * 0.026, 0.032),
      (0.0, s * 0.058, 0.038),
      (-s, 0.0, 0.0),
    ),
  )

  for fname, knuckle, p1, p2, axis in finger_specs:
    # Body origin sits at the fingertip (knuckle + p2); knuckle is at -p2 in body frame.
    tip_pos = (knuckle[0] + p2[0], knuckle[1] + p2[1], knuckle[2] + p2[2])
    j_pos = (-p2[0], -p2[1], -p2[2])
    mid_pos = (p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2])
    com_pos = (0.5 * j_pos[0], 0.5 * j_pos[1], 0.5 * j_pos[2])

    fbody = palm.add_body(name=f"{side}_{fname}_link", pos=tip_pos)
    fbody.mass = 0.045
    fbody.ipos = com_pos
    fbody.inertia = (2.5e-5, 2.5e-5, 2.5e-5)

    fbody.add_joint(
      name=f"{side}_{fname}_joint",
      type=mujoco.mjtJoint.mjJNT_HINGE,
      pos=j_pos,
      axis=axis,
      range=SPROUT_FINGER_JOINT_RANGE,
      limited=True,
    )

    # Visual: olive-gold knuckle ring + white proximal phalanx + charcoal fingertip pad.
    fbody.add_geom(
      name=f"{side}_{fname}_knuckle_visual",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=(j_pos[0] - 0.005, j_pos[1], j_pos[2], j_pos[0] + 0.005, j_pos[1], j_pos[2]),
      size=(0.009, 0.0, 0.0),
      group=2,
      contype=0,
      conaffinity=0,
      rgba=_HAND_ACCENT_RGBA,
    )
    fbody.add_geom(
      name=f"{side}_{fname}_prox_visual",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=(j_pos[0], j_pos[1], j_pos[2], mid_pos[0], mid_pos[1], mid_pos[2]),
      size=(0.0082, 0.0, 0.0),
      group=2,
      contype=0,
      conaffinity=0,
      rgba=_HAND_SHELL_RGBA,
    )
    fbody.add_geom(
      name=f"{side}_{fname}_dist_visual",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=(mid_pos[0], mid_pos[1], mid_pos[2], 0.0, 0.0, 0.0),
      size=(0.0075, 0.0, 0.0),
      group=2,
      contype=0,
      conaffinity=0,
      rgba=_HAND_PAD_RGBA,
    )

    # Primitive capsule colliders matching the two curved phalanges.
    fbody.add_geom(
      name=f"{side}_{fname}_prox_collision",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=(j_pos[0], j_pos[1], j_pos[2], mid_pos[0], mid_pos[1], mid_pos[2]),
      size=(0.0082, 0.0, 0.0),
      group=3,
      rgba=_HAND_COLLIDER_RGBA,
      contype=0,
      conaffinity=1,
    )
    fbody.add_geom(
      name=f"{side}_{fname}_dist_collision",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=(mid_pos[0], mid_pos[1], mid_pos[2], 0.0, 0.0, 0.0),
      size=(0.0075, 0.0, 0.0),
      group=3,
      rgba=_HAND_COLLIDER_RGBA,
      contype=0,
      conaffinity=1,
    )


def get_spec() -> mujoco.MjSpec:
  """Load Sprout's MJCF and adapt hands, actuators, colliders, and sensors.

  - Strips the raw ``<motor>`` actuators from ``robot.xml`` so mjlab's
    ``BuiltinPositionActuatorCfg`` owns joint actuation without duplicates.
  - Replaces the 88 high-poly STL/OBJ collision meshes with AABB-fitted
    primitive box colliders while keeping all CAD visual meshes untouched.
  - Replaces the 1-DoF clam-shell jaws with 3-DoF articulated 3-finger hands
    (thumb + index + middle per hand, 31 actuated DoFs total).
  - Adds ``imu_ang_vel`` (gyro) and ``imu_lin_vel`` (velocimeter) on
    ``torso_link_site`` (root-frame aligned, matching ``compute_wm_obs``).
  """
  spec = mujoco.MjSpec.from_file(str(SPROUT_XML))
  for act in list(spec.actuators):
    spec.delete(act)

  for geom in list(spec.geoms):
    if "collision" in geom.name:
      spec.delete(geom)
  for mesh in list(spec.meshes):
    if "collision" in mesh.name:
      spec.delete(mesh)

  for body_name, geom_name, pos, half in _PRIMITIVE_COLLIDERS:
    body = spec.body(body_name)
    body.add_geom(
      name=geom_name,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=pos,
      size=half,
      group=3,
      rgba=(0.2, 0.6, 0.2, 0.3),
      contype=0,
      conaffinity=1,
    )

  _attach_three_finger_hand(spec, "left", +1.0)
  _attach_three_finger_hand(spec, "right", -1.0)

  spec.add_sensor(
    name="imu_ang_vel",
    type=mujoco.mjtSensor.mjSENS_GYRO,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="torso_link_site",
  )
  spec.add_sensor(
    name="imu_lin_vel",
    type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="torso_link_site",
  )
  return spec


##
# Actuator config (from Fauna-Robotics/fauna-lab sprout-motor-params & robots.py).
##

_STIFFNESS = 32.5
_DAMPING = 1.0

SPROUT_ACTUATOR_XL = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_knee_joint",
    ".*_ankle_joint",
  ),
  stiffness=_STIFFNESS,
  damping=_DAMPING,
  effort_limit=30.0,
  armature=0.03875,
)

SPROUT_ACTUATOR_L = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "waist_yaw_joint",
    ".*_hip_yaw_joint",
    ".*_shoulder_pitch_joint",
  ),
  stiffness=_STIFFNESS,
  damping=_DAMPING,
  effort_limit=24.0,
  armature=0.024624,
)

SPROUT_ACTUATOR_M = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
  ),
  stiffness=_STIFFNESS,
  damping=_DAMPING,
  effort_limit=30.0,
  armature=0.027,
)

SPROUT_ACTUATOR_S = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "neck_yaw_joint",
    ".*_wrist_roll_joint",
  ),
  stiffness=_STIFFNESS,
  damping=_DAMPING,
  effort_limit=18.0,
  armature=0.027,
)

SPROUT_ACTUATOR_XS = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "neck_pitch_joint",
    ".*_wrist_pitch_joint",
  ),
  stiffness=_STIFFNESS,
  damping=_DAMPING,
  effort_limit=3.5,
  armature=0.027,
)

# Micro-servo PD actuator for the 6 articulated finger joints (critically damped
# for 45g fingers: wn ~ 49 rad/s, zeta ~ 0.81 at dt = 0.005 s, 2.5 Nm grip).
SPROUT_ACTUATOR_FINGER = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_thumb_joint",
    ".*_index_joint",
    ".*_middle_joint",
  ),
  stiffness=12.0,
  damping=0.4,
  effort_limit=2.5,
  armature=0.005,
)

SPROUT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    SPROUT_ACTUATOR_XL,
    SPROUT_ACTUATOR_L,
    SPROUT_ACTUATOR_M,
    SPROUT_ACTUATOR_S,
    SPROUT_ACTUATOR_XS,
    SPROUT_ACTUATOR_FINGER,
  ),
  soft_joint_pos_limit_factor=0.95,
)

# Uniform 0.25 rad action scale matching fauna-lab BaseActionsCfg.
# Dict form ensures mjlab materializes a tensor scale for extract_action_scale_offset.
SPROUT_ACTION_SCALE: dict[str, float] = {".*": 0.25}


##
# Keyframe config (standing pose from fauna-lab SPROUT_CFG; z=0.643 places
# shoe box colliders flush with z=0).
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.643),
  joint_pos={
    "waist_yaw_joint": 0.0,
    "left_hip_pitch_joint": -0.06981317,
    "right_hip_pitch_joint": -0.06981317,
    "left_hip_roll_joint": 0.0,
    "right_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.122173048,
    "right_knee_joint": 0.122173048,
    "left_ankle_joint": -0.034906585,
    "right_ankle_joint": -0.034906585,
    "neck_yaw_joint": 0.0,
    "neck_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.073303829,
    "right_shoulder_pitch_joint": 0.073303829,
    "left_shoulder_roll_joint": -1.420698011,
    "right_shoulder_roll_joint": 1.420698011,
    "left_shoulder_yaw_joint": 0.212930169,
    "right_shoulder_yaw_joint": 0.212930169,
    "left_elbow_joint": -0.174532925,
    "right_elbow_joint": 0.174532925,
    "left_wrist_roll_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "left_thumb_joint": SPROUT_FINGER_HOME_QPOS,
    "left_index_joint": SPROUT_FINGER_HOME_QPOS,
    "left_middle_joint": SPROUT_FINGER_HOME_QPOS,
    "right_thumb_joint": SPROUT_FINGER_HOME_QPOS,
    "right_index_joint": SPROUT_FINGER_HOME_QPOS,
    "right_middle_joint": SPROUT_FINGER_HOME_QPOS,
  },
  joint_vel={".*": 0.0},
)


##
# Collision config.
# Whole-body floor contact uses condim=3 with realistic tangential friction so
# hands, forearms, knees, shins, pelvis, and torso can push off the ground
# during lying-down and getting-up motions (feet keep priority=1 + foot_friction DR).
##

SPROUT_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(r".*_collision$",),
  contype=0,
  conaffinity=1,
  condim={SPROUT_FOOT_COLLISION_PATTERN: 3, ".*": 3},
  priority={SPROUT_FOOT_COLLISION_PATTERN: 1, ".*": 0},
  friction={SPROUT_FOOT_COLLISION_PATTERN: (0.6,), ".*": (0.75,)},
  solref=(0.02, 1.0),
  solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
)


##
# Tracked bodies for motion tracking.
# Index 0 MUST be the free-joint root ("torso_link"), matching WorldModelEnv
# and tracking_reward's root-reanchoring assumptions.
# The 6 finger bodies have their origins at their fingertips, so body_pos,
# body_ori, body_lin_vel, and body_ang_vel directly supervise finger articulation.
##

SPROUT_TRACKED_BODIES: tuple[str, ...] = (
  "torso_link",
  "pelvis_link",
  "left_femur_upper_link",
  "left_tibia_link",
  "left_foot_link",
  "right_femur_upper_link",
  "right_tibia_link",
  "right_foot_link",
  "head_link",
  "left_humerus_upper_link",
  "left_radius_link",
  "left_gripper_lower_link",
  "left_thumb_link",
  "left_index_link",
  "left_middle_link",
  "right_humerus_upper_link",
  "right_radius_link",
  "right_gripper_lower_link",
  "right_thumb_link",
  "right_index_link",
  "right_middle_link",
)


def get_sprout_robot_cfg() -> EntityCfg:
  """Return a fresh Sprout EntityCfg instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(SPROUT_COLLISION_WITHOUT_SELF,),
    spec_fn=get_spec,
    articulation=SPROUT_ARTICULATION,
  )

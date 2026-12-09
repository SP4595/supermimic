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

# Native 1-DoF clam-shell gripper joints from robot.xml:
#   left_gripper_joint  in [-0.192, +1.361] rad (0 = closed, + = open)
#   right_gripper_joint in [-1.361, +0.192] rad (0 = closed, - = open)
SPROUT_GRIPPER_JOINTS: tuple[str, ...] = (
  "left_gripper_joint",
  "right_gripper_joint",
)

# Primitive box colliders fitted directly to the CAD collision-mesh AABBs in
# each link's body frame (replacing the 3k–8k-face STL collision meshes so
# MuJoCo Warp runs fast and contact solver converges cleanly while preserving
# all CAD visual meshes untouched, including both lower & upper gripper jaws).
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
  ("left_gripper_lower_link", "left_hand_collision", (-0.0215, 0.0578, -0.0079), (0.0205, 0.0830, 0.0341)),
  ("right_gripper_lower_link", "right_hand_collision", (-0.0215, -0.0578, -0.0079), (0.0205, 0.0830, 0.0341)),
  ("left_gripper_upper_link", "left_hand_upper_collision", (-0.0215, 0.0414, 0.0034), (0.0320, 0.0626, 0.0246)),
  ("right_gripper_upper_link", "right_hand_upper_collision", (-0.0215, -0.0414, 0.0034), (0.0320, 0.0626, 0.0246)),
)


def get_spec() -> mujoco.MjSpec:
  """Load Sprout's native MJCF and adapt actuators, colliders, and sensors.

  - Strips the raw ``<motor>`` actuators from ``robot.xml`` so mjlab's
    ``BuiltinPositionActuatorCfg`` owns joint actuation without duplicates.
  - Replaces the 88 high-poly STL/OBJ collision meshes with 19 AABB-fitted
    primitive box colliders (including both lower & upper gripper jaws) while
    keeping all CAD visual meshes untouched.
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
    ".*_gripper_joint",
  ),
  stiffness=_STIFFNESS,
  damping=_DAMPING,
  effort_limit=3.5,
  armature=0.027,
)

SPROUT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    SPROUT_ACTUATOR_XL,
    SPROUT_ACTUATOR_L,
    SPROUT_ACTUATOR_M,
    SPROUT_ACTUATOR_S,
    SPROUT_ACTUATOR_XS,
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
    "left_gripper_joint": 0.0,
    "right_gripper_joint": 0.0,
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
  "left_gripper_upper_link",
  "right_humerus_upper_link",
  "right_radius_link",
  "right_gripper_lower_link",
  "right_gripper_upper_link",
)


def get_sprout_robot_cfg() -> EntityCfg:
  """Return a fresh Sprout EntityCfg instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(SPROUT_COLLISION_WITHOUT_SELF,),
    spec_fn=get_spec,
    articulation=SPROUT_ARTICULATION,
  )

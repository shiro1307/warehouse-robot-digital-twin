"""
MuJoCo Warehouse Fulfillment Environment.

Provides a 3D physics simulation of a five-axis warehouse arm in an
industrial fulfillment workcell using the MuJoCo physics engine.

Features:
- Physically-Based Rendering (PBR) with metallic reflections, soft contact
  shadows, and textured factory floor.
- Five-axis arm with interchangeable jaw, vacuum, and magnetic grippers.
- Dynamic industrial pallet rack shelving unit with steel uprights and beams.
- Realistic corrugated cardboard boxes with category colors and physical mass.
- Active industrial conveyor belt with dynamic transport toward dispatch.
- Recording and export of simulation trajectories.
"""

import time
import math
from typing import Dict, Optional, Tuple
import numpy as np

import mujoco
import mujoco.viewer

from warehouse_sim.arm_motion import ArmMotionPlanner, MotionBlocked
from warehouse_sim.conveyor import ConveyorDrive
from warehouse_sim.face_grip import FaceGrip
from warehouse_sim.grippers import (
    DEFAULT_GRIPPER,
    FACE_TILT_JOINT,
    FACE_TILT_LIMIT,
    GRIPPERS,
)
from warehouse_sim.layout_manager import (
    ARM_MODEL,
    DEFAULT_BOX_POSITION,
    DEFAULT_ITEM_SHAPE,
    DEFAULT_SHELF_LEVELS,
    GROUND_BOX_HEIGHT,
    ITEM_SHAPES,
    SHELF_DECK_HALF_DEPTH,
    SHELF_DECK_HALF_THICKNESS,
    SHELF_DECK_HALF_WIDTH,
    SHELF_DECK_OFFSET_X,
    LayoutManager,
)
from warehouse_sim.hardware_bridge import HardwareBridge


ARM_JOINT_NAMES = ("base_yaw", "shoulder_pitch", "elbow_pitch", "wrist_pitch", "tool_roll")
UPPER_ARM_X = 0.0825
UPPER_ARM_Z = 0.243
READY_SHOULDER = -math.atan2(UPPER_ARM_X, UPPER_ARM_Z)
READY_ELBOW = -1.55
ARM_STANCES = {
    "Ready": (0.0, READY_SHOULDER, READY_ELBOW, math.pi - READY_SHOULDER + READY_ELBOW, 0.0),
    "Parked": (0.0, -0.65, -0.95, 0.70, 0.0),
    "Inspection": (0.40, -0.30, -1.28, 0.23, -0.60),
}
DEFAULT_ARM_STANCE = "Ready"
GRIPPER_CAMERA = "gripper_camera"
GRASP_ASSIST_REACH = 0.17
WRIST_OFFSET = 0.080
APPROACH_CONTACT_TOLERANCE = 0.0006


class MuJoCoWarehouseEnv:
    """
    Photorealistic MuJoCo Warehouse Simulation Environment.
    """

    def __init__(
        self,
        gui: bool = True,
        layout_file: str = "layout.json",
        layout_data: Optional[Dict] = None,
        hardware_mode: str = "sim",
        robot_ip: Optional[str] = None,
        arm_stance: str = DEFAULT_ARM_STANCE,
        gripper_type: str = DEFAULT_GRIPPER,
    ):
        self.gui = gui
        self.layout_file = layout_file
        self.hardware_mode = hardware_mode
        self.robot_ip = robot_ip or "172.16.0.2"
        self.gripper_type = gripper_type
        self.gripper = GRIPPERS[gripper_type]

        self.layout_data = (
            layout_data if layout_data is not None else LayoutManager.load_layout(layout_file)
        )
        self.item_shapes = {
            item["sku"]: LayoutManager.item_shape_id(item.get("shape", DEFAULT_ITEM_SHAPE))
            for item in self.layout_data.get("boxes", [])
        }

        self.hardware = HardwareBridge(
            mode=self.hardware_mode, robot_ip=self.robot_ip,
            robot_model=ARM_MODEL, joint_names=ARM_JOINT_NAMES,
        )

        # Compile MuJoCo MJCF Model
        self.model_xml = self._generate_mjcf()
        self.model = mujoco.MjModel.from_xml_string(self.model_xml)
        self.data = mujoco.MjData(self.model)

        # Viewer reference
        self.viewer = None

        self.box_bodies = {
            box["sku"]: self.model.body(f"box_{box['sku']}").id for box in self.layout_data.get("boxes", [])
        }
        self.box_status = dict.fromkeys(self.box_bodies, "ON_SHELF")
        self.box_skus = {body: sku for sku, body in self.box_bodies.items()}
        self.item_geoms = {sku: self.model.geom(f"geom_{sku}").id for sku in self.box_bodies}
        self.box_addresses = {
            sku: self.model.jnt_qposadr[self.model.body_jntadr[body]] for sku, body in self.box_bodies.items()
        }
        self.grasp_constraints = {
            sku: self.model.equality(f"grasp_{sku}").id for sku in self.box_bodies
        } if self.gripper.jaw_joints else {}
        self.hand_body = self.model.body("panda_hand").id
        self.belt_geom = self.model.geom("belt_top").id
        self.belt_support_geoms = {self.model.geom(name).id for name in ("belt_top", "belt_infeed", "belt_runout")}
        self.belt_guards = [self.model.geom(name).id for name in
                            ("belt_outfeed_stop", "belt_infeed_stop", "belt_left_rail", "belt_right_rail")]
        conveyor = self.layout_data.get("conveyor", {})
        self.belt_half_extents = np.array([conveyor.get("width", 0.24), conveyor.get("length", 1.30)]) / 2.0
        self.conveyor = ConveyorDrive(self.model, self.belt_geom, list(self.item_geoms.values()),
                                      self.belt_half_extents[1], conveyor.get("speed", 0.25))

        # Joint indices
        self.joint_names = ARM_JOINT_NAMES
        joints = [self.model.joint(name) for name in self.joint_names]
        self.joint_qpos_adr = [joint.qposadr[0] for joint in joints]
        self.joint_dof_adr = [joint.dofadr[0] for joint in joints]
        self.joint_limits = np.array([joint.range for joint in joints])

        # Finger joint addresses
        self.finger_addresses = [self.model.joint(name).qposadr[0] for name in self.gripper.jaw_joints]
        self.jaw_actuators = [self.model.actuator(name).id for name in self.gripper.jaw_actuators]
        self.face_qpos = None
        if self.gripper.face_radius:
            pivot = self.model.joint(FACE_TILT_JOINT)
            address = int(pivot.qposadr[0])
            dof = int(pivot.dofadr[0])
            self.face_qpos = slice(address, address + 4)
            self.face_dofs = slice(dof, dof + 3)
            self.face_geom = self.model.geom(self.gripper.grip_geoms[0]).id

        # End effector site ID
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector")
        self.face_grip = None
        if self.face_qpos is not None:
            self.face_grip = FaceGrip(self.model, self.gripper, self.face_geom, self.ee_site_id,
                                      self.box_bodies, self.item_shapes)

        # Target kinematic holds to ensure the robot never goes limp or falls under gravity
        self.arm_stance = arm_stance
        self.step_callback = None
        self.dispatch_callback = None
        self.trajectory_start_time = 0.0
        self.zero_velocity = np.zeros(len(joints))
        self.manual_velocity = np.zeros(3)
        self.motion = ArmMotionPlanner(
            self.model, self.joint_qpos_adr, self.joint_dof_adr, self.joint_limits,
            self.ee_site_id, self.finger_addresses, {self.model.geom(name).id for name in self.gripper.grip_geoms},
            sweep_step=0.018 if self.face_qpos is not None or self.gripper.pivoting_fingers else 0.029,
            load_geoms={self.model.geom(name).id for name in self.gripper.load_geoms},
        )
        self._set_home_pose()
        if self.gui:
            self._init_viewer()

    def get_box_position(self, sku: str) -> np.ndarray:
        """Return the current live 3D physics position [x, y, z] of a box in the simulation."""
        address = self.box_addresses.get(sku)
        if address is None:
            return np.array(DEFAULT_BOX_POSITION)
        return self.data.qpos[address:address + 3].copy()

    def get_box_shelf(self, sku: str) -> Optional[int]:
        """Return the rack holding an available item at its live position."""
        if self.box_status.get(sku) != "ON_SHELF" or sku == self.gripped_sku:
            return None
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        return LayoutManager.shelf_at(self.layout_data.get("shelves", []), self.get_box_position(sku),
                                      match_height=True, half_height=shape.half_extents[2])

    def _init_viewer(self):
        """Initialize native interactive MuJoCo OpenGL viewer."""
        try:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            # Default camera framing
            self.viewer.cam.distance = 2.4
            self.viewer.cam.azimuth = 135
            self.viewer.cam.elevation = -25
            self.viewer.cam.lookat = [0.70, 0.0, 0.35]
        except Exception as e:
            print(f"[WARN] Could not launch passive viewer: {e}. Running offscreen.")
            self.viewer = None

    def _generate_mjcf(self) -> str:
        """Generate photorealistic MJCF XML string based on workcell layout."""
        arm_base = self.layout_data.get("arm", {}).get("base_position", [0.70, 0.0, 0.0])
        conv = self.layout_data.get("conveyor", {})
        conv_pos = conv.get("position", [1.05, 0.0, 0.22])
        conv_len = conv.get("length", 1.30)
        conv_wid = conv.get("width", 0.24)
        conv_h = conv.get("height", 0.22)
        end_zone = min(0.16, conv_len * 0.18)
        shelves = self.layout_data.get("shelves", [])
        boxes = self.layout_data.get("boxes", [])

        # Build box bodies XML
        boxes_xml = []
        for i, box in enumerate(boxes):
            sku = box.get("sku", f"BOX_{i+1}")
            pos = box.get("spawn_position", DEFAULT_BOX_POSITION)
            cat = box.get("category", 0)
            mat_name = ["mat_box_blue", "mat_box_green", "mat_box_red"][cat % 3]
            shape = self.item_shapes[sku]
            if not isinstance(shape, str) or shape not in ITEM_SHAPES:
                raise ValueError(f"Unknown shape {shape!r} for {sku}.")
            profile = ITEM_SHAPES[shape]
            size = " ".join(str(dimension) for dimension in profile.geom_size)
            if profile.ferromagnetic:
                mat_name = "franka_silver"
            boxes_xml.append(f"""
    <body name='box_{sku}' pos='{pos[0]} {pos[1]} {pos[2]}'>
      <freejoint name='joint_{sku}'/>
      <geom name='geom_{sku}' type='{profile.geom_type}' size='{size}' mass='0.12' material='{mat_name}'
            friction='1.2 0.05 0.001' condim='4'/>
    </body>
""")
        boxes_xml_str = "\n".join(boxes_xml)
        grasp_xml = "\n".join(
            f"    <weld name='grasp_{box['sku']}' body1='panda_hand' body2='box_{box['sku']}' "
            "active='false' solref='0.008 1' torquescale='0.06'/>"
            for box in boxes
        ) if self.gripper.jaw_joints else ""

        # Build shelves XML dynamically: Industrial open-front cantilever rack
        # Columns are at the rear to prevent obstructing cobot pick path
        shelves_xml = []
        for idx, shelf in enumerate(shelves):
            spos = shelf.get("position", [0.30, 0.0, 0.30])
            levels = shelf.get("levels", DEFAULT_SHELF_LEVELS)
            max_h = max(levels) + 0.12
            half_w = SHELF_DECK_HALF_WIDTH
            col_h = max_h / 2.0
            levels_str = "\n".join([
                f"      <geom type='box' size='{SHELF_DECK_HALF_DEPTH} {half_w} {SHELF_DECK_HALF_THICKNESS}' "
                f"pos='{SHELF_DECK_OFFSET_X} 0 {lvl}' material='mat_shelf_orange'/>"
                for lvl in levels
            ])
            shelves_xml.append(f"""
    <body name='shelf_{idx}' pos='{spos[0]} {spos[1]} 0.0'>
      <!-- Heavy Duty Structural Columns at the rear -->
      <geom type='box' size='0.015 0.015 {col_h}' pos='{-0.04} {-half_w + 0.02} {col_h}' material='mat_steel_blue'/>
      <geom type='box' size='0.015 0.015 {col_h}' pos='{-0.04} {half_w - 0.02} {col_h}' material='mat_steel_blue'/>
      <!-- Rear Cross Brace -->
      <geom type='box' size='0.010 {half_w - 0.02} 0.010' pos='{-0.04} 0 {col_h*2}' material='mat_steel_blue'/>
      <!-- Open-Front Cantilever Shelf Levels -->
{levels_str}
    </body>
""")
        shelves_xml_str = "\n".join(shelves_xml)

        palm = "type='cylinder' size='0.039 0.019'" if self.gripper.pivoting_fingers else "type='box' size='0.026 0.058 0.02'"
        xml = f"""
<mujoco model='warehouse_fulfillment_cell'>
  <compiler angle='radian' autolimits='true'/>
  <option timestep='0.002' gravity='0 0 -9.81' integrator='implicitfast' iterations='50'/>

  <default>
    <geom conaffinity='3'/>
    <default class='arm'>
      <geom contype='2' conaffinity='3'/>
      <joint armature='1'/>
    </default>
  </default>
  
  <visual>
    <headlight ambient='0.45 0.45 0.50' diffuse='0.60 0.60 0.65' specular='0.25 0.25 0.25'/>
    <rgba haze='0.12 0.18 0.25 1'/>
    <global offwidth='1280' offheight='720'/>
  </visual>
  
  <asset>
    <texture type='skybox' builtin='gradient' rgb1='0.18 0.28 0.40' rgb2='0.03 0.05 0.08' width='512' height='512'/>
    <texture name='floor_grid' type='2d' builtin='checker' width='512' height='512' rgb1='0.14 0.16 0.20' rgb2='0.20 0.22 0.27'/>
    <material name='floor_mat' texture='floor_grid' texrepeat='16 16' reflectance='0.22' specular='0.4'/>
    
    <material name='franka_white' rgba='0.94 0.94 0.97 1' specular='0.85' shininess='0.7' reflectance='0.18'/>
    <material name='franka_black' rgba='0.12 0.12 0.14 1' specular='0.5' shininess='0.4'/>
    <material name='franka_silver' rgba='0.80 0.82 0.85 1' specular='0.9' shininess='0.8' reflectance='0.3'/>
    <material name='mat_steel_blue' rgba='0.20 0.35 0.52 1' specular='0.7' shininess='0.5'/>
    <material name='mat_shelf_orange' rgba='0.90 0.48 0.15 1' specular='0.6' shininess='0.4'/>
    <material name='mat_conveyor_rubber' rgba='0.14 0.14 0.16 1' specular='0.2' roughness='0.8'/>
    <material name='mat_box_blue' rgba='0.28 0.58 0.88 1' specular='0.25' roughness='0.6'/>
    <material name='mat_box_green' rgba='0.28 0.78 0.48 1' specular='0.25' roughness='0.6'/>
    <material name='mat_box_red' rgba='0.88 0.38 0.32 1' specular='0.25' roughness='0.6'/>
    <material name='mat_cardboard' rgba='0.78 0.60 0.40 1' specular='0.1' roughness='0.8'/>
  </asset>
  
  <worldbody>
    <light pos='{arm_base[0]} {arm_base[1]} 3.2' dir='0 0 -1' directional='true' castshadow='true'/>
    <light pos='-0.6 -1.2 2.8' dir='0.6 0.8 -0.8' diffuse='0.45 0.45 0.50'/>
    
    <!-- Factory Floor -->
    <geom name='floor' type='plane' size='8 8 0.1' material='floor_mat' friction='1 0.005 0.0001'/>

    <!-- Five-axis warehouse arm -->
    <body name='panda_link0' childclass='arm' pos='{arm_base[0]} {arm_base[1]} {arm_base[2]}'>
      <geom name='base_mount' type='cylinder' size='0.11 0.08' pos='0 0 0.08' material='franka_black'/>
      <body name='panda_link1' pos='0 0 0.16'>
        <joint name='base_yaw' type='hinge' axis='0 0 1' range='-3.45 3.45'/>
        <geom name='l1' type='capsule' fromto='0 0 0.050 0 0 0.163' size='0.050' material='franka_white'/>
        <body name='panda_link2' pos='0 0 0.193'>
          <joint name='shoulder_pitch' type='hinge' axis='0 1 0' range='-1.7628 1.7628'/>
          <geom name='l2' type='capsule' fromto='0.007 0 0.020 0.074 0 0.218' size='0.045' material='franka_white'/>
          <body name='panda_link4' pos='{UPPER_ARM_X} 0 {UPPER_ARM_Z}'>
            <joint name='elbow_pitch' type='hinge' axis='0 -1 0' range='-3.0718 2.75'/>
            <geom name='l4' type='capsule' fromto='-0.005 0 0.018 -0.078 0 0.264' size='0.038' material='franka_white'/>
            <geom name='wrist_yoke' type='capsule' fromto='-0.0825 0 0.28 -0.0825 {WRIST_OFFSET} 0.28'
                  size='0.026' material='franka_silver'/>
            <!-- Offset the wrist hinge so the wrist folds alongside the forearm. -->
            <body name='panda_link6' pos='-0.0825 {WRIST_OFFSET} 0.28'>
              <joint name='wrist_pitch' type='hinge' axis='0 1 0' range='-2.9 3.2'/>
              <geom name='l6' type='capsule' fromto='0.002 0 0.009 0.015 0 0.047' size='0.026' material='franka_white'/>
              <body name='panda_link7' pos='0.018 0 0.055'>
                <joint name='tool_roll' type='hinge' axis='0 0 1' range='-3.2 3.2'/>
                <geom name='l7' type='cylinder' size='0.033 0.030' pos='0 0 0.03' material='franka_black'/>

                <!-- Common tool flange -->
                <body name='panda_hand' pos='0 0 0.06'>
                  <geom name='hand' {palm} material='franka_white'/>
                  <camera name='{GRIPPER_CAMERA}' pos='-0.138 0 -0.015'
                          xyaxes='0 -1 0 -{self.gripper.reach + 0.015:.6f} 0 0.138' fovy='77'/>
                  {self.gripper.geometry}
                  <site name='end_effector' pos='0 0 {self.gripper.reach}' size='0.008' rgba='0.25 0.75 0.95 0.4'/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Industrial Conveyor Belt System -->
    <body name='conveyor_belt' pos='{conv_pos[0]} {conv_pos[1]} {conv_h}'>
      <geom name='belt_top' type='box' size='{conv_wid/2.0} {conv_len/2.0-end_zone} 0.015'
            material='mat_conveyor_rubber' condim='6' priority='2' friction='0.85 0.04 0.05'/>
      <geom name='belt_infeed' type='box' size='{conv_wid/2.0} {end_zone/2.0} 0.015'
            pos='0 {-conv_len/2.0+end_zone/2.0} 0' material='mat_conveyor_rubber'
            condim='6' priority='2' friction='0.85 0.04 0.05'/>
      <geom name='belt_runout' type='box' size='{conv_wid/2.0} {end_zone/2.0} 0.015'
            pos='0 {conv_len/2.0-end_zone/2.0} 0' material='mat_conveyor_rubber'
            condim='6' priority='2' friction='0.85 0.04 0.05'/>
      <geom name='belt_outfeed_stop' type='box' size='{conv_wid/2.0} 0.008 0.017' pos='0 {conv_len/2.0-0.008} 0.021'
            material='mat_steel_blue'/>
      <geom name='belt_infeed_stop' type='box' size='{conv_wid/2.0} 0.008 0.017' pos='0 {-conv_len/2.0+0.008} 0.021'
            material='mat_steel_blue'/>
      <geom name='belt_left_rail' type='box' size='0.01 {conv_len/2.0} 0.03'
            pos='{-conv_wid/2.0} 0 0.02' material='mat_steel_blue'/>
      <geom name='belt_right_rail' type='box' size='0.01 {conv_len/2.0} 0.03'
            pos='{conv_wid/2.0} 0 0.02' material='mat_steel_blue'/>
      <!-- Legs -->
      <geom type='cylinder' size='0.02 {conv_h/2.0}' pos='{-conv_wid/2.0 + 0.02} {-conv_len/2.0 + 0.1} {-conv_h/2.0}' material='mat_steel_blue'/>
      <geom type='cylinder' size='0.02 {conv_h/2.0}' pos='{conv_wid/2.0 - 0.02} {-conv_len/2.0 + 0.1} {-conv_h/2.0}' material='mat_steel_blue'/>
      <geom type='cylinder' size='0.02 {conv_h/2.0}' pos='{-conv_wid/2.0 + 0.02} {conv_len/2.0 - 0.1} {-conv_h/2.0}' material='mat_steel_blue'/>
      <geom type='cylinder' size='0.02 {conv_h/2.0}' pos='{conv_wid/2.0 - 0.02} {conv_len/2.0 - 0.1} {-conv_h/2.0}' material='mat_steel_blue'/>
    </body>

    <!-- Industrial Pallet Shelves -->
    {shelves_xml_str}

    <!-- Cardboard Boxes -->
    {boxes_xml_str}
  </worldbody>

  <contact>
    <exclude body1='panda_link0' body2='panda_link1'/>
    <pair geom1='l4' geom2='l6'/>
  </contact>

  <actuator>
    {self.gripper.actuators}
  </actuator>
  <equality>
{grasp_xml}
  </equality>
</mujoco>
"""
        return xml

    def _set_home_pose(self):
        """Initialize the arm at its idle stance when the scene is reset."""
        self.conveyor.reset()
        self.target_joint_positions = np.array(ARM_STANCES[self.arm_stance])
        self.target_finger_position = self.gripper.open_position
        if self.face_qpos is not None:
            self.face_quat = np.array([1.0, 0.0, 0.0, 0.0])
            self.data.qpos[self.face_qpos] = self.face_quat
            self.face_grip.release()
        self.gripped_sku = None
        self.grasp_origin = None
        self.data.qpos[self.joint_qpos_adr] = self.target_joint_positions
        self.data.qpos[self.finger_addresses] = self.target_finger_position
        self.data.ctrl[self.jaw_actuators] = self.target_finger_position
        mujoco.mj_forward(self.model, self.data)

    def _sync_view(self, dt: float, moving: bool = False):
        if self.viewer:
            self.viewer.sync()
            if moving:
                time.sleep(dt * 0.8)
        if self.step_callback is not None:
            self.step_callback(dt)

    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.joint_qpos_adr]

    def get_end_effector_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_gripper_gap(self) -> Optional[float]:
        """Inner jaw gap or claw opening diameter in meters."""
        if not self.finger_addresses:
            return None
        return float(self.gripper.opening(self.data.qpos[self.finger_addresses]))

    def get_gripped_sku(self) -> Optional[str]:
        return self.gripped_sku

    def _opposing_jaw_contact(self, expected_sku=None) -> Optional[str]:
        """Find an item bearing load on the inside of each finger."""
        touches = {}
        force = np.zeros(6)
        tool_frame = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        tip = self.data.site_xpos[self.ee_site_id]
        pads = self.motion.load_geoms if self.gripper.pivoting_fingers else self.motion.grip_geoms
        for index, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if b in pads:
                a, b = b, a
            if a not in pads:
                continue
            body = self.model.geom_bodyid[b]
            sku = self.box_skus.get(body)
            if sku is None or (expected_sku is not None and sku != expected_sku):
                continue
            jaw_center = self.data.geom_xpos[a]
            into_claw = tip - jaw_center
            axis = tool_frame[:, 1]
            if self.gripper.pivoting_fingers:
                axis = into_claw - tool_frame[:, 2] * (into_claw @ tool_frame[:, 2])
                axis /= np.linalg.norm(axis)
            toward_center = (self.data.xpos[body] - jaw_center) @ axis
            if abs(contact.frame[:3] @ axis) < 0.5 or toward_center * (into_claw @ axis) <= 0.0:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, force)
            if force[0] >= 0.2:
                fingers = touches.setdefault(body, {})
                finger = self.model.geom_bodyid[a]
                fingers[finger] = contact.frame[:3].copy() * np.sign(contact.frame[:3] @ into_claw)
                if len(fingers) == len(self.finger_addresses):
                    return sku
        if len(self.finger_addresses) == 3:
            for body, fingers in touches.items():
                profile = ITEM_SHAPES[self.item_shapes[self.box_skus[body]]]
                if profile.geom_type == "box" and len(fingers) == 2:
                    first, second = fingers.values()
                    if first @ second < -0.85:
                        return self.box_skus[body]
        return None

    def _close_gripper(self, expected_sku=None):
        if self.gripped_sku is not None:
            return self.gripped_sku
        if self.face_grip is not None:
            self.face_grip.engage(expected_sku)
            self._wait(0.19)
            return self.gripped_sku
        origins = {sku: self._pickup_pose(sku) for sku in self.box_bodies}
        last_contact = None

        def stable_contact():
            nonlocal last_contact
            contact = self._opposing_jaw_contact(expected_sku)
            stable = contact if contact == last_contact else None
            last_contact = contact
            return stable

        sku = self._wait(0.32, finger_position=0.0, until=stable_contact)
        if sku is None:
            return None

        # Stabilize the grasp at the pose the physics already produced. The box
        # stays a free body and the solver applies the constraint forces.
        body = self.box_bodies[sku]
        hand_rotation = self.data.xmat[self.hand_body].reshape(3, 3)
        box_rotation = self.data.xmat[body].reshape(3, 3)
        constraint = self.grasp_constraints[sku]
        frame = self.model.eq_data[constraint]
        frame[:3] = 0.0
        frame[3:6] = hand_rotation.T @ (self.data.xpos[body] - self.data.xpos[self.hand_body])
        mujoco.mju_mat2Quat(frame[6:10], (hand_rotation.T @ box_rotation).ravel())
        self.data.eq_active[constraint] = True
        self.gripped_sku = sku
        self.grasp_origin = sku, origins[sku], self.get_joint_positions()
        squeeze = 0.018 if self.gripper.pivoting_fingers else 0.0018
        self.target_finger_position = max(0.0, min(self.data.qpos[self.finger_addresses]) - squeeze)
        mujoco.mj_forward(self.model, self.data)
        return sku

    def _pickup_pose(self, sku):
        origin = self.get_box_position(sku)
        vertical = self.data.xmat[self.box_bodies[sku]].reshape(3, 3)[2]
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        orientation = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        return origin, origin[2] - shape.support_radius(vertical), self.get_end_effector_pos(), orientation

    def _finger_opening_for(self, sku):
        if sku is not None and ITEM_SHAPES[self.item_shapes[sku]].geom_type == "box":
            return self.gripper.box_open_position
        return self.gripper.open_position

    def _open_gripper(self, duration=0.26, *, for_sku=None):
        opening = self._finger_opening_for(for_sku or self.gripped_sku)
        if self.face_grip is not None:
            self.face_grip.release()
        elif self.gripped_sku is not None:
            self.data.eq_active[self.grasp_constraints[self.gripped_sku]] = False
        self.gripped_sku = None
        self.grasp_origin = None
        self._wait(duration, finger_position=opening if self.finger_addresses else None)

    def _set_kinematic_pose(self, joints, velocity):
        self.data.qpos[self.joint_qpos_adr] = joints
        self.data.qvel[self.joint_dof_adr] = velocity
        if self.face_qpos is not None:
            self.data.qpos[self.face_qpos] = self.face_quat
            self.data.qvel[self.face_dofs] = 0.0

    def _physics_step(self, joints, velocity, moving=False, held_body=None):
        self._set_kinematic_pose(joints, velocity)
        if moving:
            mujoco.mj_fwdPosition(self.model, self.data)
            obstacle = self.motion.obstacle(self.data, grip_body=held_body, payload_body=held_body)
            if obstacle is not None:
                self._set_kinematic_pose(self.target_joint_positions, self.zero_velocity)
                mujoco.mj_forward(self.model, self.data)
                raise MotionBlocked(f"Motion blocked by {self._obstacle_label(obstacle)}.")
        self.target_joint_positions = joints
        self.data.ctrl[self.jaw_actuators] = self.target_finger_position
        grip_wrench = None
        if self.face_grip is not None and self.face_grip.enabled:
            if not moving:
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
            grip_wrench = self.face_grip.step(self.data)
            self.gripped_sku = self.face_grip.held_sku
            if grip_wrench is not None:
                body, wrench = grip_wrench
                sku = self.box_skus[body]
                if self.grasp_origin is None or self.grasp_origin[0] != sku:
                    self.grasp_origin = sku, self._pickup_pose(sku), self.get_joint_positions()
                self.data.xfrc_applied[body] += wrench
        try:
            self.conveyor.step(self.data, "DISPATCHED" in self.box_status.values())
        finally:
            if grip_wrench is not None:
                self.data.xfrc_applied[grip_wrench[0]] -= grip_wrench[1]

        # Only the prescribed arm joints are held. The fingers and boxes are free
        # to respond to actuator forces, friction, gravity and impacts.
        self._set_kinematic_pose(joints, velocity)
        if held_body is not None and self.gripped_sku != self.box_skus[held_body]:
            raise MotionBlocked(f"The {self.gripper.label.lower()} lost its grip on {self.box_skus[held_body]}.")

    def _obstacle_label(self, name):
        if name.startswith("shelf_"):
            index = int(name[6:])
            return self.layout_data["shelves"][index].get("name", "a storage rack")
        if name.startswith("box_"):
            return name[4:]
        return {"arm_self": "another arm link", "conveyor_belt": "the conveyor", "world": "the floor"}.get(name, name)

    def _finish_motion_tick(self, count, total, velocity, dt):
        if count % 8 != 0 and count != total:
            return
        mujoco.mj_forward(self.model, self.data)
        grip = float(self.gripped_sku is not None) if self.face_grip is not None else 2.0 * self.target_finger_position
        if self.gripper.pivoting_fingers:
            grip = self.gripper.opening([self.target_finger_position] * len(self.finger_addresses))
        self.hardware.record_step(
            t=self.data.time - self.trajectory_start_time, joints=self.target_joint_positions, velocities=velocity,
            gripper_opening=grip,
        )
        self._sync_view((count % 8 or 8) * dt, moving=True)

    def _follow_path(self, path, duration, held_sku=None, stop_at_waypoints=False, *, cancelled=None):
        if stop_at_waypoints and len(path) > 2:
            self.motion.snapshot(self.data, held_body=self.box_bodies.get(held_sku))
            sections = self.motion.blend_joint_path(path)
            for section in sections:
                self._follow_path(section, max(0.45, duration / len(sections)), held_sku, cancelled=cancelled)
            return

        points = np.asarray(path)
        distances = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        length = distances[-1]
        if length < 1e-6:
            return
        held_body = self.box_bodies.get(held_sku)
        dt = self.model.opt.timestep
        speed_factor = 1.15 if held_sku is not None else 0.68
        acceleration_limit = 3.0 if held_sku is not None else 6.0
        # The quintic profile reaches a peak acceleration of 10/sqrt(3) per unit travel.
        acceleration_time = math.sqrt(10.0 * length / (math.sqrt(3.0) * acceleration_limit))
        steps = math.ceil(max(duration, length * speed_factor, acceleration_time) / dt)
        previous = self.get_joint_positions()
        for index in range(1, steps + 1):
            if cancelled is not None and cancelled():
                self.data.qvel[self.joint_dof_adr] = 0.0
                mujoco.mj_forward(self.model, self.data)
                raise MotionBlocked("Grasp alignment cancelled.")
            progress = index / steps
            blend = progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))
            joints = np.array([np.interp(blend * length, distances, axis) for axis in points.T])
            velocity = (joints - previous) / dt
            self._physics_step(joints, velocity, moving=True, held_body=held_body)
            self._finish_motion_tick(index, steps, velocity, dt)
            previous = joints
        self.data.qvel[self.joint_dof_adr] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _wait(self, duration, finger_position=None, *, until=None):
        dt = self.model.opt.timestep
        steps = math.ceil(duration / dt)
        initial = self.target_finger_position
        for index in range(1, steps + 1):
            if finger_position is not None:
                progress = min(1.0, index * dt / 0.16)
                self.target_finger_position = initial + (finger_position - initial) * progress
            self._physics_step(self.target_joint_positions, self.zero_velocity)
            if until is not None:
                result = until()
                if result is not None:
                    self._finish_motion_tick(index, index, self.zero_velocity, dt)
                    return result
            self._finish_motion_tick(index, steps, self.zero_velocity, dt)
        return None

    def set_arm_stance(self, stance: str, *, exact=False):
        goal = np.array(ARM_STANCES[stance])
        if stance == "Ready" and self.gripped_sku is None:
            current = self.get_joint_positions()
            self.motion.snapshot(self.data)
            symmetric = self.face_grip is None or np.linalg.norm(self.face_quat[1:]) < 1e-6
            goals = [goal]
            if symmetric and not exact:
                for sign in (-1, 1):
                    alternate = goal.copy()
                    alternate[-1] += sign * self.gripper.roll_period
                    if self.motion.low[-1] <= alternate[-1] <= self.motion.high[-1]:
                        goals.append(alternate)
            height = max(self.get_end_effector_pos()[2], self.motion.tip_height(goal))
            path = None
            for margin in (0.08, 0.18, 0.29):
                with self.motion.below_tip_height(height + margin):
                    path = self.motion.shortest_path(current, goals, search=False, short_turns=True)
                if path is not None:
                    break
            if path is None:
                with self.motion.below_tip_height(height + 0.29):
                    path = self.motion.folded_turn_path(current, goals)
                    if path is None:
                        path = self.motion.joint_path(current, goal, attempts=720) if exact else self.motion.shortest_path(current, goals)
            if path is None:
                path = self.motion.shortest_path(current, goals)
            if path is None:
                raise MotionBlocked("No clear route to the Ready stance.")
            self._follow_path(path, 0.9, stop_at_waypoints=True)
        else:
            self.move_joints_smooth(goal, duration=0.9)
        self.arm_stance = stance

    def set_gripper_open(self, opened: bool) -> Optional[str]:
        if not opened:
            return self._close_gripper()
        held = self.get_gripped_sku()
        if held:
            with self.conveyor.pause_for_placement():
                self._open_gripper()
                self._wait(0.30)
            if self._on_belt(held):
                self._dispatch_box(held)
        else:
            self._open_gripper()
        return held

    def _pose_seeds(self, position):
        current = self.get_joint_positions()
        base = self.model.body("panda_link0").pos
        delta = position - base
        yaw = math.atan2(delta[1], delta[0])
        return [
            current,
            np.array([yaw, 0.65, -1.6, 0.25, 0.0]),
            np.array([yaw, 1.0, -2.6, 1.4, 0.0]),
            np.array([yaw, -0.7, -2.2, 2.8, 0.0]),
            *np.random.default_rng(31).uniform(self.motion.low, self.motion.high, size=(12, len(current))),
        ]

    def compute_ik(self, target_pos, max_iterations=150, tol=0.002) -> Tuple[bool, np.ndarray]:
        """Solve the position-only IK query without moving the simulated arm."""
        position = np.asarray(target_pos, dtype=float)
        self.motion.snapshot(self.data)
        for seed in self._pose_seeds(position):
            q = self.motion.solve_position(position, seed, iterations=max_iterations, tolerance=tol)
            if q is not None:
                return True, q
        return False, self.get_joint_positions()

    def move_joints_smooth(self, target_joints, duration=1.6):
        """Move to a joint pose along a collision-checked route."""
        target = np.asarray(target_joints, dtype=float)
        if (target.shape != self.motion.low.shape or not np.isfinite(target).all()
                or (target < self.motion.low).any() or (target > self.motion.high).any()):
            raise MotionBlocked("The target angles exceed the arm's joint limits.")
        held = self.get_gripped_sku()
        self.motion.snapshot(self.data, held_body=self.box_bodies.get(held))
        obstacle = self.motion.configuration_obstacle(target)
        if obstacle is not None:
            raise MotionBlocked(f"Motion blocked by {self._obstacle_label(obstacle)}.")
        path = self.motion.joint_path(self.get_joint_positions(), target)
        if path is None:
            raise MotionBlocked("No clear route to that stance.")
        self._follow_path(path, duration, held, stop_at_waypoints=True)

    def jog_tool(self, delta) -> None:
        """Move the tool a short distance with its current orientation."""
        held = self.get_gripped_sku()
        self.motion.snapshot(self.data, held_body=self.box_bodies.get(held))
        orientation = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        current = self.get_joint_positions()
        goal = self.get_end_effector_pos() + np.asarray(delta, dtype=float)
        path = self.motion.straight_path(current, goal, orientation)
        if path is None:
            raise MotionBlocked("That step is out of reach or blocked by an obstacle.")
        self._follow_path(path, 0.26, held)

    def step_manual_control(self, direction, aim=(0.0, 0.0), *, steps=3):
        """Ease toward the requested motion and slide along blocked directions."""
        dt = self.model.opt.timestep
        interval = dt * steps
        camera = self.data.camera(GRIPPER_CAMERA).xmat.reshape(3, 3)
        right = camera[:2, 0].copy()
        if np.linalg.norm(right) < 1e-5:
            right = np.array([-camera[1, 2], camera[0, 2]])
        right /= np.linalg.norm(right)
        heading = np.array([-right[1], right[0]])
        forward, sideways, vertical = direction
        command = np.array([*(forward * heading + sideways * right), vertical])
        held_body = self.box_bodies.get(self.get_gripped_sku())
        speed = 0.11 if held_body is not None else 0.23
        command *= speed / max(1.0, np.linalg.norm(command))
        blend = -math.expm1(-interval / 0.048)
        self.manual_velocity += (command - self.manual_velocity) * blend
        translating = np.linalg.norm(self.manual_velocity) > 0.002
        if not translating and not any(aim):
            self.manual_velocity.fill(0.0)
            self.step_simulation(steps)
            return

        self.motion.snapshot(self.data, held_body=held_body)
        current = self.get_joint_positions()
        turn = self.zero_velocity.copy()
        pitch_sign = math.copysign(1.0, -(camera[:, 0] @ self.data.joint("wrist_pitch").xaxis))
        turn[[0, 3]] = -aim[0] / interval, pitch_sign * aim[1] / interval
        limit = 2.6 if held_body is None else 1.4
        goal = self._manual_step_goal(current, turn, translating, interval, limit)
        if goal is None:
            self.manual_velocity.fill(0.0)
            raise MotionBlocked("The arm is blocked. Try a different angle or back away.")
        velocity = (goal - current) / interval
        for step in range(1, steps + 1):
            self._physics_step(current + velocity * (step * dt), velocity, moving=True, held_body=held_body)
        mujoco.mj_forward(self.model, self.data)
        self._sync_view(interval)

    def _manual_step_goal(self, current, turn, translating, interval, limit):
        def clear_step(velocity):
            velocity = velocity / max(1.0, np.max(np.abs(velocity)) / limit)
            goal = np.clip(current + interval * velocity, self.motion.low, self.motion.high)
            if np.max(np.abs(goal - current)) >= 1e-6 and self.motion.edge_obstacle(current, goal) is None:
                return goal
            return None

        if translating:
            velocity = self.manual_velocity
            for weight in (0.09, 0.025):
                joints = self.motion.steer_tool(self.data, velocity, weight)
                for candidate in (joints + turn, joints, 0.45 * joints):
                    goal = clear_step(candidate)
                    if goal is not None:
                        return goal
            # Preserve a clear component of a diagonal input at a shelf edge.
            for axis in np.argsort(-np.abs(velocity)):
                if abs(velocity[axis]) < 0.005:
                    continue
                component = np.zeros(3)
                component[axis] = velocity[axis]
                goal = clear_step(self.motion.steer_tool(self.data, component, 0.045))
                if goal is not None:
                    return goal
        return clear_step(turn)

    def _item_under_reticle(self):
        camera = self.data.camera(GRIPPER_CAMERA)
        origin = camera.xpos
        ray = -camera.xmat.reshape(3, 3)[:, 2].copy()
        limit = np.linalg.norm(self.get_end_effector_pos() - origin) + GRASP_ASSIST_REACH
        hit = None
        for geom in range(self.model.ngeom):
            if geom in self.motion.robot_geoms or self.model.geom_contype[geom] == 0:
                continue
            distance = mujoco.mju_rayGeom(self.data.geom_xpos[geom], self.data.geom_xmat[geom],
                                          self.model.geom_size[geom], origin, ray, self.model.geom_type[geom])
            if 0.0 <= distance < limit:
                limit = distance
                hit = self.box_skus.get(self.model.geom_bodyid[geom])
        return hit

    def grab_manually(self, cancelled=None):
        """Align to an item just under the reticle, then grip through the normal physics."""
        sku = self._item_under_reticle()
        if sku is None:
            return self._close_gripper()
        self._check_gripper_compatibility(sku)
        if self.finger_addresses and self.target_finger_position < self._finger_opening_for(sku) - 0.002:
            self._open_gripper(0.20, for_sku=sku)
        plan = self._nearby_grasp_path(sku)
        if plan is not None:
            path, pad_quat = plan
            if pad_quat is not None:
                self._aim_face_tool(pad_quat)
            self._follow_path(path, 0.38, stop_at_waypoints=True, cancelled=cancelled)
        if cancelled is not None and cancelled():
            return None
        return self._close_gripper(sku)

    def _nearby_grasp_path(self, sku):
        """Find a short local entry without sweeping the arm across the workcell."""
        tip = self.get_end_effector_pos()
        current = self.get_joint_positions()
        position = self.get_box_position(sku)
        self.motion.snapshot(self.data)
        if self.face_grip is None:
            targets = ((point, rotation, None) for point, rotation, _, _ in self._grasp_targets(sku, position, current))
        else:
            targets = ((point, rotation, normal) for point, normal, rotation in self._surface_grasp_targets(sku, position))

        candidates = []
        for point, rotation, normal in targets:
            if np.linalg.norm(point - tip) > GRASP_ASSIST_REACH:
                continue
            for goal, fitted in self.motion.pose_solutions(point, rotation, current):
                if np.max(np.abs(goal - current)) > 1.15:
                    continue
                pad_quat = self._face_grasp_quat(fitted, normal) if normal is not None else None
                if normal is None or pad_quat is not None:
                    candidates.append((goal, point, fitted, pad_quat))

        staged = []
        for goal, point, fitted, pad_quat in sorted(candidates, key=lambda item: np.linalg.norm(item[0] - current))[:48]:
            if pad_quat is not None and not self._face_tilt_is_clear(current, pad_quat):
                continue
            if self.motion.configuration_obstacle(goal) is not None:
                continue
            if self._grasp_sweep_clear([current, goal]):
                return [current, goal], pad_quat
            staged.append((goal, point, fitted, pad_quat))

        for goal, point, fitted, pad_quat in staged:
            if pad_quat is not None:
                self.motion.data.qpos[self.face_qpos] = pad_quat
            for distance in (0.035, 0.065):
                hover = point - distance * fitted[:, 2]
                if np.linalg.norm(hover - tip) > GRASP_ASSIST_REACH:
                    continue
                for staging, _ in self.motion.pose_solutions(hover, fitted, current):
                    path = [current, staging, goal]
                    if np.max(np.abs(staging - current)) <= 1.15 and self._grasp_sweep_clear(path):
                        return path, pad_quat
        return None

    def return_from_manual_control(self):
        """Replace a held item at its pickup point, then park in the exact Ready pose."""
        sku = self.get_gripped_sku()
        if sku is not None:
            if self.grasp_origin is None or self.grasp_origin[0] != sku:
                raise MotionBlocked(f"The pickup position for {sku} is unknown. Place it manually.")
            _, pickup, pickup_joints = self.grasp_origin
            with self.conveyor.pause_for_placement():
                if not self._put_back(sku, pickup, pickup_joints=pickup_joints):
                    raise MotionBlocked(f"No clear route to return {sku} to its pickup position.")
            # Back the open tool away from the support before turning toward Ready.
            self.motion.snapshot(self.data)
            current = self.get_joint_positions()
            tip = self.get_end_effector_pos()
            frame = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
            for distance in (0.15, 0.09, 0.045):
                retreat = self.motion.straight_path(current, tip - distance * frame[:, 2], frame)
                if retreat is not None:
                    self._follow_path(retreat, 0.5)
                    break
        else:
            self._open_gripper()
        self._return_to_stance(DEFAULT_ARM_STANCE)
        return sku

    @staticmethod
    def _tool_frame(lateral, forward):
        return np.column_stack((np.cross(lateral, forward), lateral, forward))

    def _jaw_grasp_poses(self, sku, position):
        """Generate grasps with jaw faces on opposite sides of the box."""
        shelves = self.layout_data.get("shelves", [])
        if position[2] < GROUND_BOX_HEIGHT:
            base = self.model.body("panda_link0").pos
            radius = np.linalg.norm(position[:2] - base[:2])
            if LayoutManager.shelf_at(shelves, position) is not None:
                tilts = (0.88, 1.13, 0.62, 0.38, 0.0)
            elif radius > 0.49:
                tilts = (0.62, 0.38, 0.88, 0.0, 1.13)
            elif radius < 0.24:
                # Approach from the outside so the wrist clears the pedestal.
                tilts = (-0.38, -0.62, 0.0, -0.88, 0.38, 0.62, -1.13, 0.88, 1.13)
            else:
                tilts = (0.0, 0.38, 0.62, 0.88, 1.13)
            yield from self._overhead_grasps(sku, tilts=tilts)
            return

        base_y = self.model.body("panda_link0").pos[1]
        direction = np.sign(base_y - position[1]) or 1
        rack = self.get_box_shelf(sku)
        clearance_x = 0.145
        if rack is not None:
            shelf_x = shelves[rack].get("position", (0.30, 0.0, 0.30))[0]
            front_x = shelf_x + SHELF_DECK_OFFSET_X + SHELF_DECK_HALF_DEPTH
            half_width = max(ITEM_SHAPES[self.item_shapes[sku]].half_extents[:2])
            clearance_x = max(clearance_x, front_x + half_width + 0.02 - position[0])
        for yaw, tilt in ((0.0, 0.10), (0.0, 0.25), (0.30, 0.25), (0.50, 0.25),
                          (0.30, 0.10), (0.50, 0.10), (0.0, 0.42), (0.30, 0.42)):
            yaw *= direction
            outward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            lateral = np.cross([0.0, 0.0, 1.0], outward)
            forward = -math.cos(tilt) * outward + np.array([0.0, 0.0, -math.sin(tilt)])
            for sign in (1, -1):
                yield self._tool_frame(sign * lateral, forward), outward * (clearance_x / outward[0])

        # An exposed top shelf can also be approached like a floor box.
        if rack is None or position[2] > max(shelves[rack].get("levels", DEFAULT_SHELF_LEVELS)):
            yield from self._overhead_grasps(sku, clearance=0.09)

    def _overhead_grasps(self, sku, clearance=0.16, tilts=(0.0,)):
        if self.item_shapes[sku] == "sphere":
            axes = np.eye(3)[:2]
        else:
            body_frame = self.data.xmat[self.box_bodies[sku]].reshape(3, 3)
            axes = sorted(body_frame.T, key=lambda axis: abs(axis[2]))[:2]
        reach_direction = self.get_box_position(sku) - self.model.body("panda_link0").pos
        down = np.array([0.0, 0.0, -1.0])
        laterals = []
        for axis in axes:
            lateral = axis.copy()
            lateral[2] = 0.0
            lateral /= np.linalg.norm(lateral)
            outward = np.cross(lateral, down)
            if outward @ reach_direction < 0.0:
                outward *= -1
            laterals.append((lateral, outward))
        laterals.sort(key=lambda pair: pair[1] @ reach_direction, reverse=True)
        for tilt in tilts:
            for lateral, outward in laterals:
                forward = math.cos(tilt) * down + math.sin(tilt) * outward
                for sign in (1, -1):
                    yield self._tool_frame(sign * lateral, forward), -clearance * forward

    def _surface_grasp_targets(self, sku, position):
        rotation = self.data.xmat[self.box_bodies[sku]].reshape(3, 3)
        toward_base = self.model.body("panda_link0").pos - position
        profile = ITEM_SHAPES[self.item_shapes[sku]]
        faces = [(rotation[:, axis] * sign, profile.half_extents[axis])
                 for axis in profile.flat_face_axes for sign in (1, -1)]
        top_preference = 0.32 if self.get_box_shelf(sku) is not None else 1.0
        outward_reach = position - self.motion.shoulder
        outward_reach[2] = 0.0
        up = np.array([0.0, 0.0, 1.0])
        if profile.geom_type == "sphere":
            reach = np.linalg.norm(outward_reach)
            aisle = -outward_reach / reach if reach > 1e-6 else np.array([1.0, 0.0, 0.0])
            normals = [math.cos(angle) * aisle + math.sin(angle) * up for angle in (0.0, 0.32, 0.65, 1.0)]
            normals.extend((up, np.array([1.0, 0.0, 0.0])))
            faces.extend((normal, profile.geom_size[0]) for normal in normals)
        faces.sort(key=lambda face: top_preference * face[0][2] + face[0][:2] @ toward_base[:2], reverse=True)
        for normal, half_size in faces:
            if normal[2] < -0.5:
                continue
            # For a high face, lean the wrist toward the shelf while the pad stays flush.
            tangent = outward_reach.copy() if normal[2] > 0.5 else up.copy()
            tangent -= normal * (tangent @ normal)
            length = np.linalg.norm(tangent)
            if length < 1e-6:
                angles = (0.0,)
            else:
                tangent /= length
                angles = (0.0, 0.32, 0.55, 0.75, 0.92, 1.02) if normal[2] > 0.5 else (0.0, -0.22, -0.40, 0.22, -0.58)
            target = position + normal * (half_size + 0.00075)
            for angle in angles:
                forward = -math.cos(angle) * normal + math.sin(angle) * tangent
                lateral = np.cross(up, forward)
                width = np.linalg.norm(lateral)
                lateral = lateral / width if width > 1e-6 else np.array([0.0, 1.0, 0.0])
                for sign in (1, -1):
                    yield target, normal, self._tool_frame(sign * lateral, forward)

    @staticmethod
    def _interpolate_face_quat(start, target, fraction):
        quat = (1 - fraction) * start + fraction * target
        return quat / np.linalg.norm(quat)

    def _face_tilt_is_clear(self, joints, target):
        for fraction in np.linspace(0.1, 1.0, 10):
            self.motion.data.qpos[self.face_qpos] = self._interpolate_face_quat(self.face_quat, target, fraction)
            if self.motion.configuration_obstacle(joints) is not None:
                return False
        return True

    def _aim_face_tool(self, target):
        origin = self.face_quat
        if np.linalg.norm(target - origin) < 1e-5:
            return
        dt = self.model.opt.timestep
        steps = math.ceil(0.23 / dt)
        for step in range(1, steps + 1):
            fraction = step / steps
            blend = fraction * fraction * (3.0 - 2.0 * fraction)
            previous = self.face_quat
            self.face_quat = self._interpolate_face_quat(origin, target, blend)
            try:
                self._physics_step(self.target_joint_positions, self.zero_velocity, moving=True)
            except MotionBlocked:
                self.face_quat = previous
                self._set_kinematic_pose(self.target_joint_positions, self.zero_velocity)
                mujoco.mj_forward(self.model, self.data)
                raise
            self._finish_motion_tick(step, steps, self.zero_velocity, dt)

    def _plan_surface_grasp(self, sku, position, require_exit):
        self.motion.snapshot(self.data)
        current = self.get_joint_positions()
        candidates = []
        for target, normal, requested in self._surface_grasp_targets(sku, position):
            for grasp, orientation in self.motion.pose_solutions(target, requested, current):
                pad_quat = self._face_grasp_quat(orientation, normal)
                if pad_quat is None:
                    continue
                outward_directions = (normal, -orientation[:, 2]) if -orientation[:, 2] @ normal < 0.995 else (normal,)
                hovers = [target + outward * distance for outward in outward_directions
                          for distance in (0.14, 0.095, 0.06, 0.035, 0.022)]
                candidates.append((grasp, orientation, hovers, pad_quat))

        def entries(grasp, orientation, hovers, pad_quat):
            self.motion.data.qpos[self.face_qpos] = pad_quat
            if self.motion.configuration_obstacle(grasp) is not None or not self._face_tilt_is_clear(current, pad_quat):
                return
            for hover in hovers:
                withdraw = self.motion.straight_path(grasp, hover, orientation)
                if withdraw is None:
                    continue
                if require_exit and not self.motion.can_withdraw_with_payload(withdraw, self.box_bodies[sku]):
                    continue
                yield withdraw[::-1], orientation, hover, pad_quat

        plan = self._shortest_grasp_plan(current, candidates, entries)
        if plan is not None:
            return plan
        if candidates:
            raise MotionBlocked(f"No clear path to a flat face on {sku}.")
        raise MotionBlocked(f"No flat face on {sku} is within the tool's reach.")

    @staticmethod
    def _face_grasp_quat(orientation, normal):
        local_normal = -orientation.T @ normal
        if local_normal[2] < math.cos(FACE_TILT_LIMIT - 0.005):
            return None
        quat = np.empty(4)
        mujoco.mju_quatZ2Vec(quat, local_normal)
        return quat

    def _level_jaw_frames(self, position, current, requested):
        for _, fitted in self.motion.pose_solutions(position, requested, current):
            forward = fitted[:, 2]
            lateral = np.cross([0.0, 0.0, 1.0], forward)
            length = np.linalg.norm(lateral)
            if length < 1e-6:
                continue
            for sign in (1, -1):
                yield self._tool_frame(sign * lateral / length, forward)

    def _short_shelf_grasps(self, position, current):
        """Try a short rising exit when a shelf blocks a long level approach."""
        retreats = ((0.09, 0.018), (0.105, 0.025))
        approaches = [(height, tilt, retreats)
                      for height, tilt in ((0.0, 0.35), (0.0, 0.52), (0.0, 0.20), (0.0, 0.75), (0.009, 0.10))]
        approaches.append((0.005, 0.30, ((0.078, 0.025),)))
        for height, tilt, exit_offsets in approaches:
            target = position + [0.0, 0.0, height]
            requested = self._tool_frame([0.0, 1.0, 0.0], [-math.cos(tilt), 0.0, -math.sin(tilt)])
            for frame in self._level_jaw_frames(target, current, requested):
                for travel, rise in exit_offsets:
                    yield target, frame, np.array([travel, 0.0, rise]), True

    def _under_shelf_grasps(self, position, current):
        """Withdraw horizontally before lifting a box from under a shelf."""
        heading = position - self.motion.shoulder
        heading[2] = 0.0
        if np.linalg.norm(heading) < 1e-6:
            return
        heading /= np.linalg.norm(heading)
        lateral = np.cross([0.0, 0.0, 1.0], heading)
        for height in (0.009, 0.015, 0.022):
            target = position + [0.0, 0.0, height]
            for tilt in (0.10, 0.25, 0.42, 0.62, 0.0, -0.15, 0.84):
                forward = math.cos(tilt) * heading + [0.0, 0.0, -math.sin(tilt)]
                requested = self._tool_frame(lateral, forward)
                for frame in self._level_jaw_frames(target, current, requested):
                    for travel, rise in ((0.09, 0.0), (0.115, 0.008), (0.145, 0.0), (0.08, 0.017)):
                        yield target, frame, np.array([travel, 0.0, rise]), True

    def _claw_shelf_grasps(self, position, current):
        """Rotate the fingers into the open shelf space before closing."""
        for height, tilt in ((0.014, 0.2), (0.018, 0.38), (0.026, 0.30), (0.008, 0.10), (0.020, 0.54)):
            target = position + [0.0, 0.0, height]
            request = self._tool_frame([0.0, 1.0, 0.0], [-math.cos(tilt), 0.0, -math.sin(tilt)])
            for frame in self._level_jaw_frames(target, current, request):
                for roll in (0.0, -0.34, 0.34):
                    c, s = math.cos(roll), math.sin(roll)
                    rotated = frame @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                    for travel, rise in ((0.075, 0.015), (0.09, 0.025), (0.065, 0.035)):
                        yield target, rotated, np.array([travel, 0.0, rise]), True

    def _tight_box_grasps(self, position, current):
        """Enter box slots from the open side with the lower finger clear of the deck."""
        toward_aisle = self.motion.shoulder[:2] - position[:2]
        distance = np.linalg.norm(toward_aisle)
        toward_aisle /= max(distance, 1e-6)
        offsets = (0.0, 0.018, 0.030) if distance > 0.48 else (0.0, 0.012)
        for inset in offsets:
            for height, tilt in ((-0.002, -0.12), (0.008, -0.22), (0.018, 0.10), (0.026, 0.30)):
                target = position + [*(inset * toward_aisle), height]
                request = self._tool_frame([0.0, 1.0, 0.0], [-math.cos(tilt), 0.0, -math.sin(tilt)])
                for frame in self._level_jaw_frames(target, current, request):
                    for roll in (1.30, -1.30, 0.70, -0.70, 0.0):
                        rotated = frame @ self._with_yaw(np.eye(3), roll)
                        yield target, rotated, np.array([0.08, 0.0, 0.0]), True
                        if inset:
                            yield target, rotated, np.array([0.09, 0.05 * toward_aisle[1], 0.012]), True

    def _far_sphere_grasps(self, position):
        """Reach the exposed side of a round item in a far shelf slot."""
        reach = position[:2] - self.motion.shoulder[:2]
        distance = np.linalg.norm(reach)
        if distance < 0.60:
            return
        forward = np.array([*(reach / distance), 0.0])
        lateral = np.cross([0.0, 0.0, 1.0], forward)
        for inset in (0.017, 0.030, 0.043):
            for side in (0.014, -0.014):
                for height in (0.025, 0.012):
                    target = position - inset * forward + side * lateral + [0.0, 0.0, height]
                    for tilt in (1.52, 1.38):
                        axis = math.sin(tilt) * forward + [0.0, 0.0, -math.cos(tilt)]
                        frame = self._tool_frame(lateral, axis)
                        for roll in (-0.40, 0.40, math.pi, 0.0):
                            fitted = frame @ self._with_yaw(np.eye(3), roll)
                            yield target, fitted, np.array([0.032, 0.0, 0.008]), True
                            yield target, fitted, np.array([0.040, 0.0, 0.0]), True

    def _grasp_targets(self, sku, position, current):
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        grip_height = {"capsule": 0.002, "steel_puck": 0.018}.get(self.item_shapes[sku], 0.009)
        jaw_target = position + np.array([0.0, 0.0, grip_height])
        for frame, offset in self._jaw_grasp_poses(sku, position):
            yield jaw_target, frame, offset, False
        if position[2] >= GROUND_BOX_HEIGHT:
            yield from self._short_shelf_grasps(position, current)
            if shape.geom_type == "sphere" and self.get_box_shelf(sku) is not None:
                yield from self._far_sphere_grasps(position)
            if self.gripper.pivoting_fingers:
                yield from self._claw_shelf_grasps(position, current)
            if shape.geom_type == "box" and (self.gripper.pivoting_fingers or self.gripper_type == "v_jaw"):
                yield from self._tight_box_grasps(position, current)
        elif LayoutManager.shelf_at(self.layout_data.get("shelves", []), position) is not None:
            yield from self._under_shelf_grasps(position, current)

    def _turn_claw_into_grasp(self, current, candidates, body, require_exit):
        """Try turning the wrist through a tight opening when a straight entry is blocked."""
        def entries(grasp, frame, hover):
            for tilt in (0.0, -0.28, 0.28, -0.52, 0.52):
                c, s = math.cos(tilt), math.sin(tilt)
                turned = frame @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
                for staging, _ in self.motion.pose_solutions(hover, turned, grasp):
                    if self.motion.edge_obstacle(grasp, staging) is not None:
                        continue
                    if require_exit and not self.motion.can_withdraw_with_payload([grasp, staging], body):
                        continue
                    yield [staging, grasp], frame, hover, None

        return self._shortest_grasp_plan(current, candidates, entries)

    def _shortest_grasp_plan(self, current, candidates, entry_paths):
        """Compare the full joint travel to each clear grasp, including its final entry."""
        best, best_cost = None, math.inf
        detours = []
        for candidate in sorted(candidates, key=lambda pose: np.linalg.norm(pose[0] - current)):
            if np.linalg.norm(candidate[0] - current) >= best_cost:
                break
            for entry, frame, hover, pad_quat in entry_paths(*candidate):
                entry_length = self.motion.path_length(entry)
                estimate = np.linalg.norm(entry[0] - current) + entry_length
                if estimate >= best_cost:
                    continue
                direct = [current, entry[0]]
                if self._grasp_sweep_clear(direct):
                    best = direct, entry, frame, hover, pad_quat
                    best_cost = estimate
                else:
                    detours.append((estimate, entry_length, entry, frame, hover, pad_quat))

        # Nearby grasps can produce almost identical detours. Spend a short
        # search on them first, with a deeper search if no route is clear yet.
        detours.sort(key=lambda option: option[0])
        for attempts in (64, 230):
            best, best_cost = self._search_grasp_detours(current, detours, best, best_cost, attempts)
            if best is not None:
                break
        return best

    def _search_grasp_detours(self, current, detours, best, best_cost, attempts):
        refined = 0
        for estimate, entry_length, entry, frame, hover, pad_quat in detours:
            if estimate >= best_cost:
                break
            if best is not None:
                if refined == 4:
                    break
                refined += 1
            if pad_quat is not None:
                self.motion.data.qpos[self.face_qpos] = pad_quat
            with self.motion.arm_contact_tolerance(APPROACH_CONTACT_TOLERANCE):
                route = self.motion.joint_path(current, entry[0], attempts=attempts)
            if route is not None and self._grasp_sweep_clear(route):
                cost = self.motion.path_length(route) + entry_length
                if cost < best_cost:
                    best, best_cost = (route, entry, frame, hover, pad_quat), cost
        return best, best_cost

    def _grasp_sweep_clear(self, path):
        # Leave clearance for small changes in the live scene before closing.
        step = self.motion.sweep_step / 2
        with self.motion.arm_contact_tolerance(APPROACH_CONTACT_TOLERANCE):
            return all(self.motion.edge_obstacle(a, b, sweep_step=step) is None for a, b in zip(path, path[1:]))

    def _plan_grasp(self, sku, require_exit):
        position = self.get_box_position(sku)
        if self.face_qpos is not None:
            return self._plan_surface_grasp(sku, position, require_exit)
        self.motion.snapshot(self.data, finger_position=self.target_finger_position)
        current = self.get_joint_positions()
        candidates = []
        claw_turns = []
        for target, orientation, offset, rising in self._grasp_targets(sku, position, current):
            for grasp, fitted in self.motion.pose_solutions(target, orientation, current):
                candidates.append((grasp, fitted, target, offset, rising))

        def entries(grasp, fitted, goal, offset, rising):
            if self.motion.configuration_obstacle(grasp) is not None:
                return
            outward = -fitted[:, 2]
            if rising:
                horizontal = np.array([outward[0], outward[1], 0.0])
                hover = goal + horizontal * (offset[0] / np.linalg.norm(horizontal)) + [0.0, 0.0, offset[2]]
            elif abs(offset[2]) < 1e-6:
                if outward[0] <= 0.20:
                    return
                hover = goal + np.array([outward[0], outward[1], 0.0]) * (offset[0] / outward[0])
            else:
                hover = goal + outward * np.linalg.norm(offset)
            tight_access = rising and (self.gripper.pivoting_fingers or self.gripper_type == "v_jaw")
            hover_positions = (hover, goal + offset) if tight_access else (hover,)
            for hover in hover_positions:
                if self.gripper.pivoting_fingers and rising:
                    claw_turns.append((grasp, fitted, hover))
                outgoing = self.motion.straight_path(grasp, hover, fitted)
                if outgoing is not None:
                    yield outgoing[::-1], fitted, hover, None

        plan = self._shortest_grasp_plan(current, candidates, entries)
        if plan is not None:
            return plan
        if claw_turns:
            plan = self._turn_claw_into_grasp(current, claw_turns, self.box_bodies[sku], require_exit)
            if plan is not None:
                return plan
        if candidates:
            raise MotionBlocked(f"No clear grasp path to {sku}.")
        raise MotionBlocked(f"{sku} is out of reach for a grasp.")

    def _approach_box(self, sku, *, require_exit=False):
        if self.box_status.get(sku) is None:
            raise MotionBlocked(f"Box {sku} is missing from the workcell.")
        if self.box_status[sku] == "DISPATCHED":
            raise MotionBlocked(f"Box {sku} has already been dispatched.")
        held = self.get_gripped_sku()
        if held is not None:
            raise MotionBlocked(f"Release {held} before approaching another box.")
        self._check_gripper_compatibility(sku)
        self._open_gripper(0.22, for_sku=sku)
        body = self.box_bodies[sku]
        dof = self.model.jnt_dofadr[self.model.body_jntadr[body]]
        settle_until = self.data.time + 0.48
        while np.linalg.norm(self.data.qvel[dof:dof + 3]) >= 0.05:
            if self.data.time >= settle_until:
                raise MotionBlocked(f"{sku} is still moving. Let it settle before gripping.")
            self._wait(0.12)
        route, entry, orientation, hover, face_quat = self._plan_grasp(sku, require_exit)
        if face_quat is not None:
            self._aim_face_tool(face_quat)
        self._follow_path(route + entry[1:], 1.45, stop_at_waypoints=True)
        return orientation, hover, entry

    def approach_box(self, sku):
        """Align the fitted tool for a manual grasp."""
        self._approach_box(sku)

    def _check_gripper_compatibility(self, sku):
        profile = ITEM_SHAPES[self.item_shapes[sku]]
        if self.gripper.magnetic and not profile.ferromagnetic:
            raise MotionBlocked(f"The magnetic head needs an iron block or a steel puck to grip {sku}.")
        if self.face_grip is not None and not profile.flat_face_axes and profile.geom_type != "sphere":
            raise MotionBlocked(f"Fit jaws to pick {sku}. The cup cannot seal on this shape.")

    def _lifted_shelf_exit(self, current, target, orientation):
        """Lift the item clear of its deck before withdrawing it."""
        tip = self.get_end_effector_pos()
        for rise in (0.025, 0.015, 0.035, 0.010):
            lift = self.motion.straight_path(current, tip + [0.0, 0.0, rise], orientation)
            if lift is not None:
                exit_path = self.motion.straight_path(lift[-1], target, orientation)
                if exit_path is not None:
                    return lift + exit_path[1:]
        return None

    def _clear_shelf_with_load(self, sku, shelf_index):
        """Clear the shelf edge with the whole load before turning."""
        if shelf_index is None:
            return
        rack = self.layout_data["shelves"][shelf_index]
        rack_x, rack_y, _ = rack["position"]
        position = self.get_box_position(sku)
        radius = self.model.geom_rbound[self.item_geoms[sku]]
        if abs(position[1] - rack_y) > SHELF_DECK_HALF_WIDTH + radius:
            return
        deck_edge = rack_x + SHELF_DECK_OFFSET_X + SHELF_DECK_HALF_DEPTH
        distance = deck_edge + radius + 0.012 - position[0]
        if distance <= 0:
            return

        self.motion.snapshot(self.data, held_body=self.box_bodies[sku])
        tip = self.get_end_effector_pos()
        joints = self.get_joint_positions()
        orientation = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        toward_aisle = np.sign(self.motion.shoulder[1] - tip[1])
        for lateral, rise in ((0.0, 0.018), (0.0, 0.0), (0.04 * toward_aisle, 0.03)):
            path = self.motion.straight_path(joints, tip + [distance, lateral, rise], orientation)
            if path is not None:
                self._follow_path(path, 0.65, held_sku=sku, stop_at_waypoints=True)
                return

    @staticmethod
    def _with_yaw(frame, angle):
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ frame

    def _level_placement_frames(self, shape, drop, orientation, offset, item_rotation, body_frame):
        """Choose a resting orientation whose tool direction fits the arm's pitch plane."""
        radial = drop[:2] - self.motion.shoulder[:2]
        bearing = math.atan2(radial[1], radial[0])
        if shape.geom_type == "sphere":
            forward = orientation[:, 2]
            heading = bearing - math.atan2(forward[1], forward[0])
            for angle in (0.0, heading, heading + math.pi, math.pi / 2, -math.pi / 2):
                yield self._with_yaw(orientation, angle)
            return

        tool_frame = body_frame @ item_rotation.T
        forward = tool_frame[:2, 2]
        if np.linalg.norm(forward) < 1e-5:
            current_yaw = math.atan2(orientation[1, 0], orientation[0, 0])
            reference = current_yaw - math.atan2(tool_frame[1, 0], tool_frame[0, 0])
            for angle in (reference, reference + math.pi / 2, reference - math.pi / 2, reference + math.pi):
                yield self._with_yaw(tool_frame, angle)
            return

        tool_yaw = math.atan2(forward[1], forward[0])
        sideways = np.array([-math.sin(tool_yaw), math.cos(tool_yaw)])
        offset_sideways = sideways @ (tool_frame @ offset)[:2]
        radius = np.linalg.norm(radial)
        for reach_sign in (1, -1):
            lateral = reach_sign * self.motion.wrist_offset + offset_sideways
            if abs(lateral) > radius:
                continue
            turn = math.asin(lateral / radius)
            for angle in (bearing - tool_yaw - turn, bearing - tool_yaw - math.pi + turn):
                yield self._with_yaw(tool_frame, angle)

    def _opens_clear_at(self, joints, sku):
        if not self.finger_addresses:
            return True
        positions = self.motion.data.qpos[self.finger_addresses]
        self.motion.data.qpos[self.finger_addresses] = self._finger_opening_for(sku)
        try:
            return self.motion.configuration_obstacle(joints) is None
        finally:
            self.motion.data.qpos[self.finger_addresses] = positions

    def _resting_body_frames(self, shape, side_faces):
        if shape.geom_type == "capsule" or side_faces:
            on_side = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
            if shape.geom_type == "capsule":
                # A capsule can rest on any side of its round cross section.
                return [on_side @ self._with_yaw(np.eye(3), roll) for roll in np.arange(8) * (math.pi / 4)]
            on_edge = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
            return [on_side, on_side.T, on_edge, on_edge.T]
        return [np.eye(3)]

    def _belt_poses(self, sku, orientation, current, *, side_faces, end_slots, short_roll):
        _, _, offset, item_rotation = self.motion.payload
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        center = self.data.geom_xpos[self.belt_geom].copy()
        center[2] += self.model.geom_size[self.belt_geom, 2]
        ready = np.array(ARM_STANCES[self.arm_stance])
        tested = set()
        spacing = min(self.belt_half_extents[1] * 0.40, 0.26)
        offsets = (-1.5 * spacing, 1.5 * spacing) if end_slots else (0.0, -spacing / 2, spacing / 2, -spacing, spacing)
        for body_frame in self._resting_body_frames(shape, side_faces):
            for y_offset in offsets:
                drop = center + [0.0, y_offset, 0.0]
                for frame in self._level_placement_frames(shape, drop, orientation, offset, item_rotation, body_frame):
                    for gap in (0.006, 0.014, 0.025, 0.037):
                        item_frame = frame @ item_rotation
                        seat = drop + [0.0, 0.0, shape.support_radius(item_frame[2]) + gap]
                        target = seat - frame @ offset
                        poses = self.motion.pose_solutions(target, frame, current)
                        found = False
                        for joints, fitted in poses:
                            if short_roll and abs(joints[-1] - current[-1]) > math.pi:
                                continue
                            actual_frame = fitted @ item_rotation
                            if shape.geom_type == "capsule" and abs(actual_frame[2, 2]) > 0.075:
                                continue
                            if shape.geom_type in ("box", "cylinder") and actual_frame[2] @ body_frame[2] < 0.985:
                                continue
                            center_offset = target + fitted @ offset - drop
                            bottom_gap = center_offset[2] - shape.support_radius(actual_frame[2])
                            if bottom_gap < 0.002 or bottom_gap > 0.045 or np.linalg.norm(center_offset[:2]) > 0.028:
                                continue
                            key = tuple(np.round(joints, 3))
                            if key in tested:
                                continue
                            tested.add(key)
                            if self.motion.configuration_obstacle(joints) is not None or not self._opens_clear_at(joints, sku):
                                continue
                            found = True
                            yield joints, target, fitted, np.linalg.norm(joints - ready) + 18.0 * bottom_gap
                        if found:
                            break

    def _plan_belt_transfer(self, sku, orientation, *, side_faces=False, end_slots=False, short_roll=True):
        self.motion.snapshot(self.data, held_body=self.box_bodies[sku])
        current = self.get_joint_positions()
        poses = sorted(self._belt_poses(sku, orientation, current, side_faces=side_faces, end_slots=end_slots,
                                       short_roll=short_roll),
                       key=lambda pose: np.linalg.norm(pose[0] - current) + pose[3])
        best = None
        best_cost = math.inf
        detours = []
        for joints, tip, frame, return_turn in poses:
            if np.linalg.norm(joints - current) + return_turn >= best_cost:
                break
            for height in (0.052, 0.095):
                retract = self.motion.straight_path(joints, tip + [0.0, 0.0, height], frame)
                if retract is None:
                    continue
                cost = np.linalg.norm(retract[-1] - current) + self.motion.path_length(retract) + return_turn
                if cost >= best_cost:
                    continue
                if self.motion.edge_obstacle(current, retract[-1]) is None:
                    best = [current, retract[-1]], retract[::-1]
                    best_cost = cost
                else:
                    detours.append((cost, return_turn, retract))
            direct_cost = np.linalg.norm(joints - current) + return_turn + 0.18
            if direct_cost < best_cost and self.motion.edge_obstacle(current, joints) is None:
                best = [current, joints], None
                best_cost = direct_cost
        if best is not None:
            return best
        tested = set()
        forward = self.motion.reaches_forward(current)
        # Keeping the same reach direction usually avoids swinging over the base.
        detours.sort(key=lambda option: (self.motion.reaches_forward(option[2][-1]) != forward, option[0]))
        for _, _, retract in detours:
            key = tuple(np.round(retract[-1], 1))
            if key in tested:
                continue
            tested.add(key)
            path = self.motion.joint_path(current, retract[-1])
            if path is not None:
                return path, retract[::-1]
        return None

    def _find_belt_route(self, sku, orientation, *, short_roll):
        belt_height = self.data.geom_xpos[self.belt_geom, 2]
        height = max(self.get_end_effector_pos()[2] + 0.10, belt_height + 0.47)
        for limit in (height, height + 0.10):
            with self.motion.below_tip_height(limit):
                plan = self._plan_belt_transfer(sku, orientation, short_roll=short_roll)
                if plan is not None:
                    return plan
        plan = self._plan_belt_transfer(sku, orientation, short_roll=short_roll)
        if plan is None and ITEM_SHAPES[self.item_shapes[sku]].geom_type == "box":
            with self.motion.below_tip_height(height + 0.10):
                plan = self._plan_belt_transfer(sku, orientation, side_faces=True, short_roll=short_roll)
        if plan is None:
            with self.motion.below_tip_height(height + 0.10):
                plan = self._plan_belt_transfer(sku, orientation, end_slots=True, short_roll=short_roll)
        return plan

    def _transfer_to_belt(self, sku, shelf_index):
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        radius = self.model.geom_rbound[self.item_geoms[sku]]
        centers = self.data.geom_xpos[self.belt_guards]
        guards = self.model.geom_size[self.belt_guards] + 0.008

        def clear_rails(position, frame):
            distance = np.abs(centers - position)
            if not np.any(np.all(distance < guards + radius, axis=1)):
                return True
            extent = [shape.support_radius(axis) for axis in frame]
            return not np.any(np.all(distance < guards + extent, axis=1))

        for attempt in range(2):
            try:
                self._clear_shelf_with_load(sku, shelf_index)
                orientation = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
                with self.motion.keep_payload_clear(clear_rails):
                    plan = self._find_belt_route(sku, orientation, short_roll=True)
                    if plan is None:
                        plan = self._find_belt_route(sku, orientation, short_roll=False)
                    if plan is None:
                        break
                    path, descent = plan
                    if descent is not None:
                        path = path + descent[1:]
                    self._follow_path(path, 1.45, held_sku=sku, stop_at_waypoints=True)
                    return
            except MotionBlocked:
                if attempt or self.get_gripped_sku() != sku:
                    raise
                # Replan from the stopped pose once the free body settles against the tool.
                self._wait(0.15)
                if self.get_gripped_sku() != sku:
                    raise
        raise MotionBlocked("No clear route to place the item on the conveyor.")

    def _center_face_tool(self):
        if self.face_grip is not None and np.linalg.norm(self.face_quat[1:]) >= 1e-6:
            neutral = np.array([1.0, 0.0, 0.0, 0.0])
            self.motion.snapshot(self.data)
            if self._face_tilt_is_clear(self.get_joint_positions(), neutral):
                self._aim_face_tool(neutral)

    def _return_to_stance(self, stance=None):
        stance = stance or self.arm_stance
        self._center_face_tool()
        try:
            self.set_arm_stance(stance, exact=True)
        except MotionBlocked:
            self.motion.snapshot(self.data)
            frame = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
            lift = self.get_end_effector_pos() + [0.0, 0.0, 0.065]
            path = self.motion.straight_path(self.get_joint_positions(), lift, frame)
            if path is None:
                raise
            self._follow_path(path, 0.45)
            self.set_arm_stance(stance, exact=True)
        self._center_face_tool()

    def _withdraw_with_load(self, sku, orientation, hover, entry, lift_from_shelf):
        self.motion.snapshot(self.data, held_body=self.box_bodies[sku])
        current = self.get_joint_positions()
        retreat = None
        for exit_position in (hover + [0.0, 0.0, 0.012], hover):
            if lift_from_shelf or self.gripper.pivoting_fingers:
                retreat = self._lifted_shelf_exit(current, exit_position, orientation)
            if retreat is None:
                retreat = self.motion.straight_path(current, exit_position, orientation)
            if retreat is not None:
                break
        if retreat is None and self.gripper.pivoting_fingers and self.motion.edge_obstacle(current, entry[0]) is None:
            retreat = [current, entry[0]]
        if retreat is None:
            raise MotionBlocked(f"No clear route to lift {sku} out of its position.")
        self._follow_path(retreat, 0.85, held_sku=sku, stop_at_waypoints=True)

    def _put_back(self, sku, pickup, *, pickup_joints=None):
        """Only release above the original support, using the live grasp pose."""
        origin, support_height, tip, orientation = pickup
        body = self.box_bodies[sku]
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        self.motion.snapshot(self.data, held_body=body)
        manual_return = pickup_joints is not None
        horizontal_tolerance = 0.009 if manual_return else 0.022
        drop_limit = 0.010 if manual_return else 0.036

        def over_support(data):
            position = data.xpos[body]
            frame = data.xmat[body].reshape(3, 3)
            gap = position[2] - shape.support_radius(frame[2]) - support_height
            return np.linalg.norm(position[:2] - origin[:2]) < horizontal_tolerance and -0.003 <= gap <= drop_limit

        current = self.get_joint_positions()
        needs_move = not over_support(self.data) or not self._opens_clear_at(current, sku)
        if needs_move:
            goals = []
            rises = (0.010, 0.022)
            if manual_return:
                obstacle = self.motion.configuration_obstacle(pickup_joints)
                if (obstacle is None and over_support(self.motion.data)
                        and self._opens_clear_at(pickup_joints, sku)):
                    goals.append(pickup_joints)
                # Place the carried body, accounting for the offset acquired during the grasp.
                frame = self.motion.data.xmat[body].reshape(3, 3)
                seated = origin.copy()
                seated[2] = support_height + shape.support_radius(frame[2])
                tip = tip + seated - self.motion.data.xpos[body]
                rises = (0.001, 0.004, 0.008)
            for rise in rises:
                for joints, _ in self.motion.pose_solutions(tip + [0.0, 0.0, rise], orientation, current):
                    if (self.motion.configuration_obstacle(joints) is None and over_support(self.motion.data)
                            and self._opens_clear_at(joints, sku)):
                        goals.append(joints)
            path = self.motion.shortest_path(current, goals)
            if path is None:
                return False
            self._follow_path(path, 0.95, held_sku=sku, stop_at_waypoints=True)
        if manual_return:
            self._wait(0.18)
        if manual_return or needs_move:
            self.motion.snapshot(self.data, held_body=body)
            if (self.get_gripped_sku() != sku or not over_support(self.data)
                    or not self._opens_clear_at(self.get_joint_positions(), sku)):
                return False
        if manual_return and self.finger_addresses:
            # Unload the opposing pads before removing grasp stabilization. Otherwise
            # uneven jaw pressure can send a round item rolling on release.
            self._wait(0.20, finger_position=self._finger_opening_for(sku))
        self._open_gripper(0.40)
        return True

    def _report_dispatch(self, text):
        if self.dispatch_callback is not None:
            self.dispatch_callback(text)

    def pick_box_to_conveyor(self, sku: str) -> Tuple[bool, str]:
        """Grip with the fitted tool and verify the box lands on the belt."""
        if sku not in self.box_status:
            return False, f"Box {sku} is missing from the workcell."
        if self.box_status[sku] == "DISPATCHED":
            return False, f"Box {sku} has already been dispatched."
        held = self.get_gripped_sku()
        if held is not None and held != sku:
            return False, f"Place {held} before dispatching {sku}."

        dispatched = False
        pickup = None
        shelf_index = self.get_box_shelf(sku)
        shape = ITEM_SHAPES[self.item_shapes[sku]]
        self.trajectory_start_time = self.data.time
        self.hardware.start_recording(action_name=f"pick_{sku}_to_conveyor", gripper_type=self.gripper_type)
        try:
            if held is None:
                orientation, hover, entry = self._approach_box(sku, require_exit=True)
                if shelf_index is not None or self.get_box_position(sku)[2] < GROUND_BOX_HEIGHT:
                    pickup = self._pickup_pose(sku)
                    pickup = (*pickup[:3], orientation)
                self._report_dispatch(f"Gripping {sku}")
                if self._close_gripper(sku) is None:
                    self._open_gripper(0.22)
                    self.motion.snapshot(self.data)
                    retreat = self.motion.straight_path(self.get_joint_positions(), hover, orientation)
                    if retreat is not None:
                        self._follow_path(retreat, 0.55)
                    raise MotionBlocked(f"The {self.gripper.label.lower()} could not grip {sku}.")
                lift_from_shelf = shelf_index is not None and (
                    self.face_qpos is not None or shape.geom_type != "box"
                )
                self._withdraw_with_load(sku, orientation, hover, entry, lift_from_shelf)
            else:
                shelf_index = LayoutManager.shelf_at(
                    self.layout_data.get("shelves", []), self.get_box_position(sku),
                    match_height=True, half_height=shape.half_extents[2],
                )
            try:
                with self.conveyor.pause_for_placement():
                    self._report_dispatch(f"Moving {sku} to the conveyor")
                    self._transfer_to_belt(sku, shelf_index)
                    self._open_gripper(0.40)
                    if not self._on_belt(sku):
                        raise MotionBlocked(f"{sku} did not settle on the conveyor.")
                    dispatched = True
                    self._report_dispatch(f"Returning arm to {self.arm_stance}")
                    self._return_to_stance()
            finally:
                if dispatched:
                    self._dispatch_box(sku)
        except MotionBlocked as exc:
            if dispatched:
                return True, f"Dispatched {sku}. {exc}"
            if self.get_gripped_sku() == sku:
                restored = False
                if pickup is not None:
                    self._report_dispatch(f"Returning {sku} to its pickup position")
                    try:
                        restored = self._put_back(sku, pickup)
                    except MotionBlocked:
                        pass
                if restored:
                    try:
                        self._return_to_stance()
                    except MotionBlocked as return_error:
                        return False, f"{exc} Returned {sku} to its pickup position. {return_error}"
                    return False, f"{exc} Returned {sku} to its pickup position."
                return False, f"{exc} {sku} is still held. Select Place on conveyor to retry."
            if self.face_grip is not None:
                self.face_grip.release()
            return False, str(exc)
        finally:
            self.hardware.stop_recording(keep=dispatched)
        return True, f"Dispatched {sku} onto the conveyor."

    def _on_belt(self, sku):
        position = self.get_box_position(sku)
        center = self.data.geom_xpos[self.belt_geom]
        outside = np.abs(position[:2] - center[:2]) > self.belt_half_extents
        if position[2] <= center[2] or outside.any():
            return False
        body = self.box_bodies[sku]
        for contact in self.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            up = contact.frame[2]
            if a in self.belt_support_geoms and self.model.geom_bodyid[b] == body and up > 0.75:
                return True
            if b in self.belt_support_geoms and self.model.geom_bodyid[a] == body and up < -0.75:
                return True
        return False

    def _dispatch_box(self, sku):
        self.box_status[sku] = "DISPATCHED"
        self._wait(1.15)

    def execute_scripted_episode(self) -> Dict:
        """Attempt to dispatch each remaining box and summarize this run."""
        remaining = [sku for sku, status in self.box_status.items() if status != "DISPATCHED"]
        if self.gripped_sku in remaining:
            remaining.remove(self.gripped_sku)
            remaining.insert(0, self.gripped_sku)
        total = len(remaining)
        success_count = 0
        for sku in remaining:
            success, _ = self.pick_box_to_conveyor(sku)
            if success:
                success_count += 1
        return {
            "total_boxes": total,
            "successful_placements": success_count,
            "failed_placements": total - success_count,
            "success_rate": success_count / max(1, total)
        }

    def copy_workcell_state(self, source, *, relocated_sku=None):
        """Bring the live arm and inventory into a model with updated geometry."""
        if source.get_gripped_sku() is not None:
            raise MotionBlocked("Release the box before changing the workcell.")

        self.target_joint_positions = source.get_joint_positions()
        self.data.qpos[self.joint_qpos_adr] = self.target_joint_positions
        if self.gripper_type == source.gripper_type and self.finger_addresses:
            self.target_finger_position = source.target_finger_position
            self.data.qpos[self.finger_addresses] = source.data.qpos[source.finger_addresses]
            self.data.ctrl[self.jaw_actuators] = source.data.ctrl[source.jaw_actuators]
        if self.gripper_type == source.gripper_type and self.face_qpos is not None:
            self.face_quat = source.face_quat.copy()
            self.data.qpos[self.face_qpos] = self.face_quat
            if source.face_grip.enabled:
                self.face_grip.engage(source.face_grip.requested_sku)

        reshaped_geoms = set()
        for sku, body in self.box_bodies.items():
            if sku == relocated_sku:
                # The replacement model already starts this object at its new position.
                continue
            previous_address = source.box_addresses[sku]
            address = self.box_addresses[sku]
            self.data.qpos[address:address + 7] = source.data.qpos[previous_address:previous_address + 7]
            previous_dof = source.model.body_dofadr[source.box_bodies[sku]]
            dof = self.model.body_dofadr[body]
            self.data.qvel[dof:dof + 6] = source.data.qvel[previous_dof:previous_dof + 6]
            self.conveyor.speeds[self.item_geoms[sku]] = source.conveyor.speeds[source.item_geoms[sku]]
            if self.item_shapes[sku] != source.item_shapes[sku]:
                shelf_index = source.get_box_shelf(sku)
                if shelf_index is None:
                    raise MotionBlocked(f"{sku} must be on a shelf to change its shape.")
                rack = source.layout_data["shelves"][shelf_index]
                old_height = ITEM_SHAPES[source.item_shapes[sku]].half_extents[2]
                new_height = ITEM_SHAPES[self.item_shapes[sku]].half_extents[2]
                bottom = self.data.qpos[address + 2] - old_height
                deck_heights = [level + SHELF_DECK_HALF_THICKNESS for level in rack.get("levels", DEFAULT_SHELF_LEVELS)]
                deck = min(deck_heights, key=lambda z: abs(z - bottom))
                self.data.qpos[address + 2] = deck + new_height
                self.data.qpos[address + 3:address + 7] = self.model.qpos0[address + 3:address + 7]
                self.data.qvel[dof:dof + 6] = 0.0
                reshaped_geoms.add(self.model.geom(f"geom_{sku}").id)
        self.data.time = source.data.time
        self.box_status = source.box_status.copy()
        self.hardware.recorded_trajectories = source.hardware.recorded_trajectories.copy()
        mujoco.mj_forward(self.model, self.data)
        obstacle = self.motion.obstacle(self.data)
        if obstacle is not None:
            raise MotionBlocked(f"Move the arm clear of {self._obstacle_label(obstacle)} before applying the change.")
        if any(c.dist < -0.001 and (c.geom1 in reshaped_geoms or c.geom2 in reshaped_geoms) for c in self.data.contact):
            raise MotionBlocked("There is too little clearance on the shelf for that shape.")
        if relocated_sku is not None:
            geom = self.item_geoms[relocated_sku]
            if any(c.dist < -0.001 and geom in c.geom for c in self.data.contact):
                raise MotionBlocked("There is too little clearance at the selected position.")

    def reset(self):
        """Reset the workcell to the poses defined by its layout."""
        mujoco.mj_resetData(self.model, self.data)
        self.box_status = dict.fromkeys(self.box_bodies, "ON_SHELF")
        self._set_home_pose()
        self._sync_view(self.model.opt.timestep)

    def step_simulation(self, steps: int = 1):
        """Advance physics while the arm holds its commanded pose."""
        for _ in range(steps):
            self._physics_step(self.target_joint_positions, self.zero_velocity)
        self._sync_view(self.model.opt.timestep * steps)

    def close(self):
        """Close viewer and release simulation resources."""
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None


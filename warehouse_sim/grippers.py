"""Interchangeable tools for the simulated arm's common flange."""

from dataclasses import dataclass
import math


OPEN_GRIPPER_TRAVEL = 0.064
FINGER_OFFSET = 0.025
FINGER_HALF_WIDTH = 0.007
FINGER_REACH = 0.103
FACE_TILT_JOINT = "face_tool_tilt"
FACE_TILT_LIMIT = 1.05
CLAW_PIVOT_RADIUS = 0.041
CLAW_PIVOT_Z = 0.024
CLAW_TIP_INSET = 0.022
CLAW_TIP_LENGTH = 0.074
CLAW_PAD_HALF_WIDTH = 0.007
CLAW_PAD_HALF_LENGTH = 0.012


@dataclass(frozen=True)
class GripperModel:
    label: str
    description: str
    reach: float
    geometry: str
    grip_geoms: tuple[str, ...]
    jaw_joints: tuple[str, ...] = ()
    jaw_actuators: tuple[str, ...] = ()
    actuators: str = ""
    closed_gap: float = 0.0
    face_radius: float = 0.0
    magnetic: bool = False
    controls: tuple[str, str, str] = ("Close", "Open", "Align open jaws")
    open_position: float = OPEN_GRIPPER_TRAVEL / 2.0
    box_open_position: float = OPEN_GRIPPER_TRAVEL / 2.0
    pivoting_fingers: bool = False
    roll_period: float = math.pi
    load_geoms: tuple[str, ...] = ()

    def opening(self, positions):
        if not self.pivoting_fingers:
            return self.closed_gap + sum(positions)
        inner_radii = [
            CLAW_PIVOT_RADIUS - (CLAW_TIP_INSET + CLAW_PAD_HALF_WIDTH) * math.cos(angle)
            + (CLAW_TIP_LENGTH - CLAW_PAD_HALF_LENGTH) * math.sin(angle)
            for angle in positions
        ]
        return 2.0 * sum(inner_radii) / len(inner_radii)


def _jaw_tool(label, description, grooved=False):
    bodies = []
    pads = []
    stems = []
    for index, (name, sign, pad) in enumerate((("left", 1, "lf"), ("right", -1, "rf")), 1):
        stem = f"{pad}_stem"
        stems.append(stem)
        if grooved:
            segments = []
            for edge in (-1, 1):
                pad_name = f"{pad}_{'a' if edge < 0 else 'b'}"
                pads.append(pad_name)
                segments.append(f"""
            <geom name='{pad_name}' type='box' size='0.011 0.006 0.030'
                  pos='{edge * 0.013} {-sign * 0.001} 0' euler='0 0 {-edge * sign * 0.42}'
                  rgba='0.13 0.31 0.53 1' friction='2.3 0.06 0.010' condim='6' priority='1' solref='0.006 1'/>""")
            pad_xml = "".join(segments)
        else:
            pads.append(pad)
            pad_xml = f"""
            <geom name='{pad}' type='box' size='0.021 {FINGER_HALF_WIDTH} 0.033' material='franka_black'
                  friction='2.0 0.06 0.010' condim='6' priority='1' solref='0.006 1'/>"""
        bodies.append(f"""
          <body name='panda_{name}finger' pos='0 {sign * FINGER_OFFSET} {FINGER_REACH}'>
            <joint name='panda_finger_joint{index}' type='slide' axis='0 {sign} 0' range='0 0.04' armature='0.004' damping='5'/>
            <geom name='{stem}' type='box' size='0.008 0.005 0.042' pos='0 0 -0.050' material='franka_silver'/>
            {pad_xml}
          </body>""")
    pad_inset = 0.001 + 0.011 * math.sin(0.42) + 0.006 * math.cos(0.42) if grooved else FINGER_HALF_WIDTH
    return GripperModel(
        label=label,
        description=description,
        reach=FINGER_REACH,
        geometry="".join(bodies),
        grip_geoms=tuple(pads),
        jaw_joints=("panda_finger_joint1", "panda_finger_joint2"),
        jaw_actuators=("left_jaw", "right_jaw"),
        actuators="""
          <position name='left_jaw' joint='panda_finger_joint1' kp='780' ctrlrange='0 0.04' forcerange='-14 14'/>
          <position name='right_jaw' joint='panda_finger_joint2' kp='780' ctrlrange='0 0.04' forcerange='-14 14'/>
        """,
        closed_gap=2.0 * (FINGER_OFFSET - pad_inset),
        box_open_position=0.037 if grooved else OPEN_GRIPPER_TRAVEL / 2.0,
        load_geoms=tuple(stems) if grooved else (),
    )


def _face_tool(label, description, reach, radius, color, controls, magnetic=False):
    pad_name = "magnet_pad" if magnetic else "vacuum_pad"
    return GripperModel(
        label=label,
        description=description,
        reach=reach,
        geometry=f"""
          <geom type='cylinder' size='0.012 {(reach - 0.023) / 2}' pos='0 0 {(reach - 0.023) / 2}'
                material='franka_silver'/>
          <body name='panda_face_pad' pos='0 0 {reach}'>
            <joint name='{FACE_TILT_JOINT}' type='ball' range='0 {FACE_TILT_LIMIT}' damping='0.2' armature='0.003'/>
            <geom type='capsule' fromto='0 0 -0.026 0 0 -0.010' size='0.008' material='franka_black'/>
            <geom name='{pad_name}' type='cylinder' size='{radius} 0.006' pos='0 0 -0.006'
                  rgba='{color}' friction='1.5 0.04 0.005' condim='6' priority='1' solref='0.006 1'/>
          </body>
        """,
        grip_geoms=(pad_name,),
        face_radius=radius,
        magnetic=magnetic,
        controls=controls,
    )


def _claw_tool(label, description, angles, color):
    bodies, joints, pads, hooks, actuators, servos = [], [], [], [], [], []
    open_angle = 0.46
    wide_angle = 0.59 if len(angles) == 3 else 0.53
    # The opposing pair can twist a load if the hooks keep squeezing at full torque.
    torque = 1.2 if len(angles) == 3 else 0.65
    for index, angle in enumerate(angles, 1):
        joint = f"claw_hinge_{index}"
        actuator = f"claw_drive_{index}"
        pad = f"claw_pad_{index}"
        hook = f"claw_hook_{index}"
        x = CLAW_PIVOT_RADIUS * math.cos(angle)
        y = CLAW_PIVOT_RADIUS * math.sin(angle)
        joints.append(joint)
        actuators.append(actuator)
        pads.append(pad)
        hooks.append(hook)
        bodies.append(f"""
          <body name='panda_claw_finger_{index}' pos='{x} {y} {CLAW_PIVOT_Z}' euler='0 0 {angle}'>
            <joint name='{joint}' type='hinge' axis='0 1 0' range='0 {wide_angle}' armature='0.003' damping='0.55'/>
            <geom type='capsule' fromto='0 0 0 -0.004 0 0.037' size='0.009' material='franka_silver'/>
            <geom name='{hook}' type='capsule' fromto='-0.004 0 0.037 {-CLAW_TIP_INSET} 0 {CLAW_TIP_LENGTH}'
                  size='0.008' rgba='{color}'/>
            <geom name='{pad}' type='box' size='{CLAW_PAD_HALF_WIDTH} 0.012 {CLAW_PAD_HALF_LENGTH}'
                  pos='{-CLAW_TIP_INSET} 0 {CLAW_TIP_LENGTH}' material='franka_black'
                  friction='2.2 0.06 0.010' condim='6' priority='1' solref='0.006 1'/>
          </body>""")
        servos.append(f"""
          <position name='{actuator}' joint='{joint}' kp='13' ctrlrange='0 {wide_angle}' forcerange='{-torque} {torque}'/>""")
    return GripperModel(
        label=label, description=description, reach=0.101, geometry="".join(bodies),
        grip_geoms=tuple(pads), jaw_joints=tuple(joints), jaw_actuators=tuple(actuators),
        actuators="".join(servos), open_position=open_angle, box_open_position=wide_angle, pivoting_fingers=True,
        controls=("Close", "Open", "Align claw"), roll_period=math.tau / len(angles), load_geoms=tuple(hooks),
    )


DEFAULT_GRIPPER = "parallel"
GRIPPERS = {
    "parallel": _jaw_tool("Parallel jaws", "Grips opposite sides of an item."),
    "vacuum": _face_tool("Vacuum cup", "Seals on smooth spheres, flat faces, and cylinder ends.",
                         0.092, 0.024, "0.09 0.42 0.42 1", ("Seal", "Vent", "Align cup")),
    "v_jaw": _jaw_tool("V-groove jaws", "Cradles round items between angled pads.", grooved=True),
    "magnetic": _face_tool("Magnetic head", "Lifts iron blocks and steel pucks by a reachable flat face.",
                           0.080, 0.022, "0.77 0.37 0.12 1", ("Energize", "Release", "Align magnet"), magnetic=True),
    "two_finger": _claw_tool("Two-finger claw", "Two hinged fingers close around opposite sides.",
                             (-math.pi / 2, math.pi / 2), "0.84 0.55 0.15 1"),
    "three_finger": _claw_tool("Three-finger claw", "Three hinged fingers surround a rounded item.",
                               (0.0, -math.tau / 3, math.tau / 3), "0.46 0.31 0.73 1"),
}

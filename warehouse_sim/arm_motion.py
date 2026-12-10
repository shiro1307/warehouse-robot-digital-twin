"""Inverse kinematics and collision checks for the simulated arm."""

from contextlib import contextmanager
import math

import mujoco
import numpy as np


class MotionBlocked(RuntimeError):
    """The arm cannot reach a target without hitting an obstacle."""


class ArmMotionPlanner:
    def __init__(self, model, joint_addresses, joint_dofs, joint_limits, site_id, finger_addresses, grip_geoms,
                 sweep_step=0.045, load_geoms=()):
        self.model = model
        self.data = mujoco.MjData(model)
        self.joints = joint_addresses
        self.dofs = joint_dofs
        self.low, self.high = joint_limits.T
        self.site = site_id
        self.fingers = finger_addresses
        self.grip_geoms = grip_geoms
        self.load_geoms = grip_geoms.union(load_geoms)
        self.sweep_step = sweep_step
        self.sweep_tolerance = 0.0008
        self.tip_height_limit = math.inf
        self.payload_clear = None

        # The mount and first link do not sweep through the scene as the arm moves.
        robot_bodies = {i for i in range(model.nbody) if model.body(i).name.startswith("panda_")}
        arm_bodies = {
            i for i in robot_bodies if model.body(i).name not in ("panda_link0", "panda_link1")
        }
        self.robot_geoms = {i for i, body in enumerate(model.geom_bodyid) if body in robot_bodies}
        self.arm_geoms = {i for i, body in enumerate(model.geom_bodyid) if body in arm_bodies}
        self.payload = None
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.position_damping = 0.0001 * np.eye(3)
        self.shoulder = sum(model.body(f"panda_link{i}").pos for i in (0, 1, 2))
        upper = model.body("panda_link4").pos
        forearm = model.body("panda_link6").pos
        self.wrist_offset = forearm[1]
        self.upper_length = np.hypot(upper[0], upper[2])
        self.forearm_length = np.hypot(forearm[0], forearm[2])
        self.upper_angle = math.atan2(upper[0], upper[2])
        self.forearm_angle = math.atan2(forearm[0], forearm[2])
        tip = model.body("panda_link7").pos + model.body("panda_hand").pos + model.site_pos[site_id]
        self.tip_x, self.tip_z = tip[0], tip[2]

    def snapshot(self, live, finger_position=None, held_body=None):
        """Copy the scene for planning, leaving the live simulation untouched."""
        self.data.qpos[:] = live.qpos
        if finger_position is not None:
            self.data.qpos[self.fingers] = finger_position
        self.payload = None
        if held_body is not None:
            self.payload = self._payload_transform(live, held_body)

    def _payload_transform(self, data, body):
        address = self.model.jnt_qposadr[self.model.body_jntadr[body]]
        tool_rotation = data.site_xmat[self.site].reshape(3, 3)
        offset = tool_rotation.T @ (data.xpos[body] - data.site_xpos[self.site])
        rotation = tool_rotation.T @ data.xmat[body].reshape(3, 3)
        return body, address, offset, rotation

    def can_withdraw_with_payload(self, path, body):
        """Check an approach in reverse with the predicted grasp in the planning data."""
        self.data.qpos[self.joints] = path[0]
        mujoco.mj_kinematics(self.model, self.data)
        self.payload = self._payload_transform(self.data, body)
        address = self.payload[1]
        original = self.data.qpos[address:address + 7].copy()
        try:
            return all(self.edge_obstacle(a, b) is None for a, b in zip(path, path[1:]))
        finally:
            self.data.qpos[address:address + 7] = original
            self.payload = None

    def obstacle(self, data, grip_body=None, payload_body=None, *, arm_tolerance=0.0008):
        """Name an object that the arm or its load has started to penetrate."""
        for contact in data.contact:
            if contact.dist >= -arm_tolerance:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if a in self.robot_geoms and b in self.robot_geoms:
                return "arm_self"
            if b in self.arm_geoms:
                a, b = b, a
            body_a, body_b = self.model.geom_bodyid[[a, b]]
            if a in self.arm_geoms and b not in self.arm_geoms:
                if a in self.load_geoms and body_b == grip_body:
                    continue
                return self.model.body(body_b).name
            if payload_body is not None and contact.dist < -0.0025:
                if body_a == payload_body and b not in self.arm_geoms:
                    return self.model.body(body_b).name
                if body_b == payload_body and a not in self.arm_geoms:
                    return self.model.body(body_a).name
        return None

    def configuration_obstacle(self, joints):
        self.data.qpos[self.joints] = joints
        carried_body = None
        if self.payload is not None:
            carried_body, address, offset, rotation = self.payload
            mujoco.mj_kinematics(self.model, self.data)
            tool_rotation = self.data.site_xmat[self.site].reshape(3, 3)
            position = self.data.site_xpos[self.site] + tool_rotation @ offset
            frame = tool_rotation @ rotation
            if self.payload_clear is not None and not self.payload_clear(position, frame):
                return "conveyor_belt"
            self.data.qpos[address:address + 3] = position
            mujoco.mju_mat2Quat(self.data.qpos[address + 3:address + 7], frame.ravel())
        mujoco.mj_fwdPosition(self.model, self.data)
        if self.data.site_xpos[self.site, 2] > self.tip_height_limit:
            return "tool_height"
        return self.obstacle(self.data, grip_body=carried_body, payload_body=carried_body,
                             arm_tolerance=self.sweep_tolerance)

    @contextmanager
    def keep_payload_clear(self, clearance):
        """Check clearance for a free load as well as its nominal contacts."""
        previous = self.payload_clear
        self.payload_clear = clearance
        try:
            yield
        finally:
            self.payload_clear = previous

    @contextmanager
    def arm_contact_tolerance(self, tolerance):
        previous = self.sweep_tolerance
        self.sweep_tolerance = tolerance
        try:
            yield
        finally:
            self.sweep_tolerance = previous

    @contextmanager
    def below_tip_height(self, limit):
        """Keep the complete joint sweep inside the requested working height."""
        previous = self.tip_height_limit
        self.tip_height_limit = limit
        try:
            yield
        finally:
            self.tip_height_limit = previous

    def tip_height(self, joints):
        self.data.qpos[self.joints] = joints
        mujoco.mj_kinematics(self.model, self.data)
        return float(self.data.site_xpos[self.site, 2])

    def reaches_forward(self, joints):
        self.data.qpos[self.joints] = joints
        mujoco.mj_kinematics(self.model, self.data)
        offset = self.data.site_xpos[self.site, :2] - self.shoulder[:2]
        yaw = joints[0]
        return offset[0] * math.cos(yaw) + offset[1] * math.sin(yaw) >= 0.0

    def solve_position(self, position, seed, iterations=90, tolerance=0.0014):
        """Solve a position-only query without requiring a tool angle."""
        q = np.clip(seed, self.low, self.high)

        for _ in range(iterations):
            self.data.qpos[self.joints] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            error = position - self.data.site_xpos[self.site]
            if np.linalg.norm(error) <= tolerance:
                return q

            mujoco.mj_jacSite(self.model, self.data, self.jacp, None, self.site)
            jacobian = self.jacp[:, self.dofs]
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + self.position_damping, error)
            scale = min(0.85, 0.30 / max(np.max(np.abs(delta)), 1e-8))
            next_q = np.clip(q + scale * delta, self.low, self.high)
            if np.max(np.abs(next_q - q)) < 1e-6:
                break
            q = next_q
        return None

    def steer_tool(self, live, velocity, orientation_weight):
        """Resolve a small Cartesian move without committing to an IK branch."""
        mujoco.mj_jacSite(self.model, live, self.jacp, self.jacr, self.site)
        position = self.jacp[:, self.dofs]
        rotation = self.jacr[:, self.dofs]
        regularizer = orientation_weight**2 * (rotation.T @ rotation) + 0.0004 * np.eye(len(self.dofs))
        return np.linalg.solve(position.T @ position + regularizer, position.T @ velocity)

    def pose_solutions(self, position, rotation, reference):
        """Fit tool tilt and roll in the plane allowed by the five-axis arm."""
        dx, dy, z = position - self.shoulder
        radial_squared = dx * dx + dy * dy - self.wrist_offset**2
        if radial_squared < 0.0:
            return []
        radius = math.sqrt(radial_squared)
        bearing = math.atan2(dy, dx)
        solutions = []
        for radial in (radius, -radius):
            yaw = bearing - math.atan2(self.wrist_offset, radial)
            heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            lateral = np.array([-heading[1], heading[0], 0.0])
            tilt = math.atan2(rotation[:, 2] @ heading, rotation[2, 2])
            sin_tilt, cos_tilt = math.sin(tilt), math.cos(tilt)
            forward = sin_tilt * heading + np.array([0.0, 0.0, cos_tilt])
            across = np.cross(lateral, forward)
            roll = math.atan2(-rotation[:, 1] @ across, rotation[:, 1] @ lateral)
            rolled_lateral = math.cos(roll) * lateral - math.sin(roll) * across
            frame = np.column_stack((np.cross(rolled_lateral, forward), rolled_lateral, forward))

            # Subtract the wrist and tool from the target, then solve the two
            # remaining links in the shoulder and elbow plane.
            wrist_x = radial - (cos_tilt * self.tip_x + sin_tilt * self.tip_z)
            wrist_z = z - (cos_tilt * self.tip_z - sin_tilt * self.tip_x)
            cosine = (
                wrist_x**2 + wrist_z**2 - self.upper_length**2 - self.forearm_length**2
            ) / (2.0 * self.upper_length * self.forearm_length)
            if abs(cosine) > 1.0:
                continue
            for bend in (math.acos(cosine), -math.acos(cosine)):
                shoulder = math.atan2(wrist_x, wrist_z) - self.upper_angle - math.atan2(
                    self.forearm_length * math.sin(bend),
                    self.upper_length + self.forearm_length * math.cos(bend),
                )
                elbow = self.forearm_angle - self.upper_angle - bend
                pitch = tilt - shoulder + elbow
                angles = np.array([yaw, shoulder, elbow, pitch, roll])
                equivalent = (angles + math.pi) % (2.0 * math.pi) - math.pi
                for axis, angle in enumerate(equivalent):
                    allowed = [a for a in (angle, angle + 2.0 * math.pi, angle - 2.0 * math.pi)
                               if self.low[axis] <= a <= self.high[axis]]
                    if not allowed:
                        break
                    equivalent[axis] = min(allowed, key=lambda a: abs(a - reference[axis]))
                else:
                    solutions.append((equivalent, frame))
        return sorted(solutions, key=lambda solution: np.linalg.norm(solution[0] - reference))

    def edge_obstacle(self, start, goal, *, sweep_step=None):
        """Check the whole sweep between joint configurations."""
        step = self.sweep_step if sweep_step is None else sweep_step
        steps = max(1, math.ceil(np.sum(np.abs(goal - start)) / step))
        for q in np.linspace(start, goal, steps + 1)[1:]:
            obstacle = self.configuration_obstacle(q)
            if obstacle is not None:
                return obstacle
        return None

    def straight_path(self, start, position, rotation):
        """Follow a straight tool path with the nearest feasible tool orientation."""
        self.data.qpos[self.joints] = start
        mujoco.mj_kinematics(self.model, self.data)
        origin = self.data.site_xpos[self.site].copy()
        path = [start]
        segments = max(1, math.ceil(np.linalg.norm(position - origin) / 0.013))
        for point in np.linspace(origin, position, segments + 1)[1:]:
            previous = path[-1]
            # A change of IK branch can reach the same point by sweeping the
            # base or wrist around. Leave those moves to the joint path planner.
            clear = next(
                (q for q, _ in self.pose_solutions(point, rotation, previous)
                 if np.max(np.abs(q - previous)) <= math.pi / 2 and self.edge_obstacle(previous, q) is None),
                None,
            )
            if clear is None:
                return None
            path.append(clear)
        return path

    def blend_joint_path(self, path):
        """Round clear corners and keep a full stop wherever the sweep is blocked."""
        sections = [[path[0]]]
        fractions = np.linspace(0.0, 1.0, 9)[:, None]
        for before, corner, after in zip(path, path[1:], path[2:]):
            entry = corner + 0.22 * (before - corner)
            exit = corner + 0.22 * (after - corner)
            curve = (1.0 - fractions)**2 * entry + 2.0 * fractions * (1.0 - fractions) * corner + fractions**2 * exit
            if all(self.edge_obstacle(a, b, sweep_step=self.sweep_step / 2) is None for a, b in zip(curve, curve[1:])):
                sections[-1].extend(curve)
            else:
                sections[-1].append(corner)
                sections.append([corner])
        sections[-1].append(path[-1])
        return sections

    @staticmethod
    def path_length(path):
        return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())

    @staticmethod
    def has_short_turns(path):
        turns = np.asarray(path)[:, [0, 4]]
        travel = np.sum(np.abs(np.diff(turns, axis=0)), axis=0)
        direct = np.abs(turns[-1] - turns[0])
        return bool(np.all(travel <= direct + 0.45))

    def shortest_path(self, start, goals, *, search=True, short_turns=False):
        goals = sorted(goals, key=lambda goal: np.linalg.norm(goal - start))
        best_length = math.inf
        best_path = None
        for goal in goals:
            if np.linalg.norm(goal - start) >= best_length:
                break
            path = self.joint_path(start, goal, search=search)
            if path is not None and (not short_turns or self.has_short_turns(path)):
                length = self.path_length(path)
                if length < best_length:
                    best_path, best_length = path, length
        return best_path

    def joint_path(self, start, goal, *, search=True, attempts=230):
        """Try a direct sweep, then search for a route around obstructions."""
        start, goal = np.asarray(start), np.asarray(goal)
        if self.configuration_obstacle(goal) is not None:
            return None
        if self.edge_obstacle(start, goal) is None:
            return [start, goal]
        if math.isfinite(self.tip_height_limit):
            detour = self._coordinated_detour(start, goal)
            if detour is not None:
                return detour
        if not search:
            return None

        random = np.random.default_rng(21)
        trees = [([start], [-1]), ([goal], [-1])]
        for attempt in range(attempts):
            side = attempt % 2
            here, other = trees[side], trees[1 - side]
            target = other[0][0] if attempt % 7 == 0 else random.uniform(self.low, self.high)
            end = self._extend(here, target)
            if end is None:
                continue
            node = here[0][end]
            while (connection := self._extend(other, node)) is not None:
                if np.linalg.norm(other[0][connection] - node) <= 1e-6:
                    paths = [self._trace(here, end), self._trace(other, connection)]
                    route = paths[side] + paths[1 - side][-2::-1]
                    return self._shorten(route)
        return None

    def _coordinated_detour(self, start, goal):
        """Shift the timing of joint movements together to clear obstructions."""
        changed = np.flatnonzero(np.abs(goal - start) > 1e-6)
        delta = goal - start
        points = []
        for early in (0.24, 0.08):
            for mask in range(1, (1 << len(changed)) - 1):
                middle = start + early * delta
                for index, joint in enumerate(changed):
                    if mask & (1 << index):
                        middle[joint] = goal[joint] - early * delta[joint]
                points.append(middle)
        for fraction in (0.35, 0.65):
            for bend in (-0.70, -0.38, 0.38, 0.70):
                middle = start + fraction * delta
                middle[1] = np.clip(middle[1] + bend, self.low[1], self.high[1])
                points.append(middle)
        for middle in sorted(points, key=lambda q: np.linalg.norm(q - start) + np.linalg.norm(goal - q)):
            if self.edge_obstacle(start, middle) is None and self.edge_obstacle(middle, goal) is None:
                return [start, middle, goal]
        return None

    def folded_turn_path(self, start, goals):
        """Search turns that tuck the wrist near the base before rotating it."""
        yaw = start[0]
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        lateral = np.array([-heading[1], heading[0], 0.0])
        paths = []
        for radius in (0.19, 0.27, 0.34, -0.19, -0.27):
            for height in (0.42, 0.51, 0.60, 0.68):
                position = self.shoulder + radius * heading + self.wrist_offset * lateral
                position[2] = height
                for tilt in (0.0, -0.8, 0.8):
                    forward = math.sin(tilt) * heading + np.array([0.0, 0.0, -math.cos(tilt)])
                    frame = np.column_stack((np.cross(lateral, forward), lateral, forward))
                    for tuck, _ in self.pose_solutions(position, frame, start):
                        for goal in goals:
                            turned = tuck.copy()
                            turned[0] = goal[0]
                            paths.append([start, tuck, turned, goal])
        for path in sorted(paths, key=self.path_length):
            if self.has_short_turns(path) and all(self.edge_obstacle(a, b) is None for a, b in zip(path, path[1:])):
                return path
        return None

    def _extend(self, tree, target):
        nodes, parents = tree
        index = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
        delta = target - nodes[index]
        distance = np.linalg.norm(delta)
        if distance <= 1e-6:
            return index
        node = nodes[index] + delta * min(1.0, 0.35 / distance)
        if self.edge_obstacle(nodes[index], node) is not None:
            return None
        nodes.append(node)
        parents.append(index)
        return len(nodes) - 1

    @staticmethod
    def _trace(tree, index):
        nodes, parents = tree
        path = []
        while index != -1:
            path.append(nodes[index])
            index = parents[index]
        return path[::-1]

    def _shorten(self, path):
        """Find the shortest route through the sampled waypoints and clear shortcuts."""
        costs = [0.0]
        parents = [-1]
        for end in range(1, len(path)):
            options = sorted((costs[start] + np.linalg.norm(path[end] - path[start]), start) for start in range(end))
            for cost, start in options:
                if start == end - 1 or self.edge_obstacle(path[start], path[end]) is None:
                    costs.append(cost)
                    parents.append(start)
                    break
        return self._trace((path, parents), len(path) - 1)

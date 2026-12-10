"""Finite suction and magnetic forces acting on free inventory bodies."""

import math

import numpy as np

from warehouse_sim.layout_manager import ITEM_SHAPES


VACUUM_PRESSURE = 32_000.0  # Pa below ambient at a full seal
PUMP_TIME = 0.045
SEAL_GAP = 0.0025
LIP_STROKE = 0.0135
MAGNET_RANGE = 0.012
MAGNET_PULL = 30.0  # N at contact
MAGNET_DECAY_LENGTH = 0.004
FACE_ALIGNMENT = math.cos(math.radians(15.0))


class FaceGrip:
    """Check the sealing rim or pole face and apply an external wrench each step."""

    def __init__(self, model, tool, pad, site, bodies, shapes):
        self.tool = tool
        self.pad = pad
        self.site = site
        self.dt = model.opt.timestep
        self.objects = {sku: (body, ITEM_SHAPES[shapes[sku]]) for sku, body in bodies.items()}
        angles = np.arange(8) * (math.tau / 8)
        self.rim = tool.face_radius * np.column_stack((np.cos(angles), np.sin(angles)))
        self.area = math.pi * tool.face_radius**2
        self.release()

    def engage(self, sku=None):
        self.enabled = True
        self.requested_sku = sku

    def release(self):
        self.enabled = False
        self.requested_sku = None
        self.held_sku = None
        self.pressure = 0.0
        self.patch_sku = None

    def _sphere_gap(self, offset, frame, radius):
        local = frame.T @ offset
        rim_offset = local[:2] - self.rim
        squared = np.sum(rim_offset**2, axis=1)
        if local[2] <= 0.0 or np.max(squared) >= radius**2:
            return None
        rim_gaps = local[2] - np.sqrt(radius**2 - squared)
        if np.max(rim_gaps) > LIP_STROKE:
            return None
        return local[2] - math.sqrt(radius**2 - float(local[:2] @ local[:2]))

    def _flat_gap(self, tip, normal, position, rotation, shape):
        facing = rotation.T @ normal
        axis = max(shape.flat_face_axes, key=lambda index: abs(facing[index]))
        if abs(facing[axis]) < FACE_ALIGNMENT:
            return None
        local = rotation.T @ (tip - position)
        if facing[axis] * local[axis] >= 0.0:
            return None
        face = math.copysign(shape.half_extents[axis], local[axis])
        depth = (face - local[axis]) / facing[axis]
        center = np.delete(local + depth * facing, axis)
        edge = np.delete(shape.half_extents, axis)
        if shape.geom_type == "cylinder":
            fits = np.linalg.norm(center) + self.tool.face_radius <= edge[0] + 0.001
        else:
            fits = (np.abs(center) + self.tool.face_radius <= edge + 0.001).all()
        if fits:
            return depth
        return None

    def _patch_wrench(self, data, sku, body, point, normal, tip, pull):
        """Model rim shear and bending, or lateral attraction across a seated pole."""
        rotation = data.xmat[body].reshape(3, 3)
        position = data.xpos[body]
        if self.patch_sku != sku:
            self.patch_sku = sku
            self.patch_local = rotation.T @ (point - position)
            self.normal_local = rotation.T @ normal
            self.shear = np.zeros(3)
            self.bend = np.zeros(3)

        patch = position + rotation @ self.patch_local
        displacement = tip - patch
        shear = displacement - normal * (displacement @ normal)
        bend = np.cross(rotation @ self.normal_local, normal)
        shear_force = 3200.0 * shear + 17.0 * (shear - self.shear) / self.dt
        bend_torque = 2.2 * bend + 0.035 * (bend - self.bend) / self.dt
        self.shear, self.bend = shear, bend
        shear_limit = (0.4 if self.tool.magnetic else 0.7) * pull
        torque_limit = 0.5 * pull * self.tool.face_radius
        shear_force *= min(1.0, shear_limit / max(np.linalg.norm(shear_force), 1e-9))
        bend_torque *= min(1.0, torque_limit / max(np.linalg.norm(bend_torque), 1e-9))
        force = -pull * normal + shear_force
        torque = np.cross(patch - data.xipos[body], force) + bend_torque
        return force, torque

    def step(self, data):
        """Return the body and Cartesian wrench for the current physics step."""
        if not self.enabled:
            return None

        tip = data.site_xpos[self.site]
        frame = data.geom_xmat[self.pad].reshape(3, 3)
        normal = frame[:, 2]
        reach = MAGNET_RANGE if self.tool.magnetic else SEAL_GAP
        wanted = self.held_sku or self.requested_sku
        candidates = (wanted,) if wanted is not None else self.objects
        contact = None
        for sku in candidates:
            body, shape = self.objects[sku]
            if self.tool.magnetic and not shape.ferromagnetic:
                continue
            position = data.xpos[body]
            offset = position - tip
            if np.linalg.norm(offset) > np.linalg.norm(shape.half_extents) + reach:
                continue
            if shape.geom_type == "sphere":
                gap = self._sphere_gap(offset, frame, shape.geom_size[0])
            elif shape.flat_face_axes:
                rotation = data.xmat[body].reshape(3, 3)
                gap = self._flat_gap(tip, normal, position, rotation, shape)
            else:
                continue
            if gap is not None and -0.003 <= gap <= reach and (contact is None or gap < contact[2]):
                contact = sku, body, gap

        if contact is None:
            self.held_sku = None
            self.pressure = 0.0
            self.patch_sku = None
            return None

        sku, body, gap = contact
        if self.tool.magnetic:
            # Approximate the field's attraction across the air gap before contact.
            pull = MAGNET_PULL / (1.0 + max(gap, 0.0) / MAGNET_DECAY_LENGTH)**2
            contact_gap = 0.003 if self.held_sku == sku else 0.002
            self.held_sku = sku if gap <= contact_gap else None
        else:
            self.pressure += (VACUUM_PRESSURE - self.pressure) * (-math.expm1(-self.dt / PUMP_TIME))
            pull = self.pressure * self.area
            self.held_sku = sku

        point = tip + gap * normal
        if self.held_sku is None:
            self.patch_sku = None
            force = -pull * normal
            torque = np.cross(point - data.xipos[body], force)
        else:
            force, torque = self._patch_wrench(data, sku, body, point, normal, tip, pull)
        return body, np.concatenate((force, torque))

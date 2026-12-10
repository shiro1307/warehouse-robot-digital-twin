"""Drive conveyor contact patches and maintain spacing between items."""

from contextlib import contextmanager

import mujoco
import numpy as np


class ConveyorDrive:
    def __init__(self, model, geom, item_geoms, half_length, speed):
        self.model = model
        self.geom = geom
        self.item_geoms = np.array(item_geoms, dtype=int)
        self.item_radii = model.geom_rbound[self.item_geoms]
        self.half_width, moving_half_length = model.geom_size[geom, :2]
        self.half_length = half_length
        self.stop_edge = moving_half_length + min(0.032, (half_length - moving_half_length) * 0.25)
        self.target_speed = float(speed)
        self.speeds = np.zeros(model.ngeom)
        self.paused = False

    @contextmanager
    def pause_for_placement(self):
        was_paused = self.paused
        self.paused = True
        try:
            yield
        finally:
            self.paused = was_paused

    def reset(self):
        self.speeds.fill(0.0)
        self.paused = False

    def step(self, data, running):
        if not running and not self.speeds.any():
            mujoco.mj_step(self.model, data)
            return

        mujoco.mj_step1(self.model, data)
        target = self._target_speeds(data) if running and not self.paused else 0.0
        change = max(0.6, abs(self.target_speed) * 4.0) * self.model.opt.timestep
        self.speeds[self.item_geoms] += np.clip(target - self.speeds[self.item_geoms], -change, change)
        if self.speeds.any():
            self._move_contacts(data)
        mujoco.mj_step2(self.model, data)

    def _target_speeds(self, data):
        """Slow the surface under each item as it closes on the item ahead."""
        relative = data.geom_xpos[self.item_geoms] - data.geom_xpos[self.geom]
        on_deck = ((np.abs(relative[:, 0]) <= self.half_width)
                   & (np.abs(relative[:, 1]) <= self.half_length)
                   & (relative[:, 2] > 0.015) & (relative[:, 2] < 0.15))
        direction = np.sign(self.target_speed)
        position = relative[:, 1] * direction
        active = np.flatnonzero(on_deck)
        speeds = np.zeros(len(self.item_geoms))
        limit = self.stop_edge
        for index in active[np.argsort(position[active])[::-1]]:
            # Use the item's bounding radius so it has clearance at any yaw.
            radius = self.item_radii[index]
            room = limit - position[index] - radius
            speeds[index] = direction * min(abs(self.target_speed), max(0.0, 4.0 * room))
            limit = position[index] - radius - 0.015
        return speeds

    def _move_contacts(self, data):
        """Set the friction reference velocity at the contacts under each item."""
        pyramidal = self.model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        deck_contacts = np.flatnonzero((data.contact.geom == self.geom).any(axis=1))
        for index in deck_contacts:
            contact = data.contact[index]
            address = contact.efc_address
            if address < 0 or contact.dim <= 1:
                continue
            a, b = contact.geom
            sign = 1.0 if a == self.geom else -1.0
            speed = self.speeds[b if a == self.geom else a]
            if not speed:
                continue
            frame = contact.frame.reshape(3, 3)
            surface = sign * frame[1:, 1] * speed
            if pyramidal:
                for tangent, velocity in enumerate(surface * contact.friction[:2]):
                    row = address + 2 * tangent
                    data.efc_aref[row] += data.efc_KBIP[row, 1] * velocity
                    data.efc_aref[row + 1] -= data.efc_KBIP[row + 1, 1] * velocity
            else:
                rows = slice(address + 1, address + 3)
                data.efc_aref[rows] += data.efc_KBIP[rows, 1] * surface

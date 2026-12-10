"""
Warehouse Layout Manager.

Allows configuring, saving, loading, and validating custom factory layouts
where the arm, conveyor belt, industrial shelves, and boxes
can be positioned according to will.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Tuple
import numpy as np


DEFAULT_LAYOUT_FILE = "layout.json"
ARM_MODEL = "Five-axis warehouse arm"
BOX_HALF_SIZE = 0.035
GROUND_BOX_HEIGHT = 0.15
DEFAULT_BOX_POSITION = (0.39, 0.0, 0.40)
DEFAULT_SHELF_LEVELS = (0.26, 0.57, 0.77)
SHELF_DECK_OFFSET_X = 0.06
SHELF_DECK_HALF_DEPTH = 0.11
SHELF_DECK_HALF_WIDTH = 0.22
SHELF_DECK_HALF_THICKNESS = 0.008


@dataclass(frozen=True)
class ItemShape:
    label: str
    geom_type: str
    geom_size: tuple[float, ...]
    flat_face_axes: tuple[int, ...]
    ferromagnetic: bool = False

    @property
    def half_extents(self) -> tuple[float, float, float]:
        if self.geom_type == "box":
            return self.geom_size
        radius = self.geom_size[0]
        if self.geom_type == "sphere":
            return radius, radius, radius
        height = self.geom_size[1]
        return radius, radius, height + radius if self.geom_type == "capsule" else height

    def support_radius(self, axis) -> float:
        """Distance from the shape's center to its surface along a local axis."""
        if self.geom_type == "box":
            return float(np.abs(axis) @ self.geom_size)
        radius = self.geom_size[0]
        if self.geom_type == "sphere":
            return radius
        height = self.geom_size[1] * abs(axis[2])
        if self.geom_type == "capsule":
            return radius + height
        return radius * math.hypot(axis[0], axis[1]) + height

DEFAULT_ITEM_SHAPE = "box"
ITEM_SHAPES = {
    "box": ItemShape("Box", "box", (BOX_HALF_SIZE,) * 3, (0, 1, 2)),
    "cylinder": ItemShape("Cylinder", "cylinder", (BOX_HALF_SIZE,) * 2, (2,)),
    "sphere": ItemShape("Sphere", "sphere", (BOX_HALF_SIZE,), ()),
    "carton": ItemShape("Rectangular carton", "box", (0.042, 0.026, 0.035), (0, 1, 2)),
    "capsule": ItemShape("Capsule", "capsule", (0.025, 0.012), ()),
    "steel_puck": ItemShape("Steel puck", "cylinder", (0.032, 0.024), (2,), ferromagnetic=True),
    "iron_block": ItemShape("Iron block", "box", (0.033, 0.029, 0.031), (0, 1, 2), ferromagnetic=True),
}


class LayoutManager:
    """
    Manages custom layout configurations for the warehouse environment.
    """

    @staticmethod
    def shelf_at(shelves: List[Dict], position, match_height: bool = False, half_height=BOX_HALF_SIZE) -> Optional[int]:
        """Find the closest deck under a box. Read boxes saved at older shelf heights too."""
        x, y, z = position
        candidates = []
        for index, shelf in enumerate(shelves):
            shelf_x, shelf_y, _ = shelf.get("position", (0.30, 0.0, 0.30))
            dx = x - (shelf_x + SHELF_DECK_OFFSET_X)
            dy = y - shelf_y
            if abs(dx) > SHELF_DECK_HALF_DEPTH or abs(dy) > SHELF_DECK_HALF_WIDTH:
                continue
            if match_height and not any(
                abs(z - (level + SHELF_DECK_HALF_THICKNESS + half_height)) <= 0.024
                for level in shelf.get("levels", DEFAULT_SHELF_LEVELS)
            ):
                continue
            candidates.append((dx * dx + dy * dy, index))
        return min(candidates)[1] if candidates else None

    @staticmethod
    def item_shape_id(shape: str) -> str:
        """Resolve the block name used in older saved workcells."""
        return "iron_block" if shape == "steel_block" else shape

    @staticmethod
    def set_item_shape(item: Dict, shape: str):
        """Keep the item's bottom height when a different shape changes its center."""
        shape = LayoutManager.item_shape_id(shape)
        previous = ITEM_SHAPES[LayoutManager.item_shape_id(item.get("shape", DEFAULT_ITEM_SHAPE))]
        height_change = ITEM_SHAPES[shape].half_extents[2] - previous.half_extents[2]
        if height_change:
            position = list(item.get("spawn_position", DEFAULT_BOX_POSITION))
            position[2] = round(position[2] + height_change, 6)
            item["spawn_position"] = position
        item["shape"] = shape

    @staticmethod
    def nearest_shelf(shelves, position):
        """Find the shelf above the position, or the closest rack to a floor item."""
        index = LayoutManager.shelf_at(shelves, position)
        if index is not None or not shelves:
            return index
        x, y = position[:2]
        return min(range(len(shelves)), key=lambda i: math.hypot(
            x - shelves[i]["position"][0] - SHELF_DECK_OFFSET_X, y - shelves[i]["position"][1]
        ))

    @staticmethod
    def placement_surfaces(shelf):
        """Map position labels to actual support heights in the selected rack."""
        levels = sorted(set(shelf.get("levels", DEFAULT_SHELF_LEVELS)))
        surfaces = {}
        if levels:
            surfaces["Top shelf"] = levels[-1] + SHELF_DECK_HALF_THICKNESS
        if len(levels) > 2:
            surfaces["Middle shelf"] = levels[len(levels) // 2] + SHELF_DECK_HALF_THICKNESS
        if len(levels) > 1:
            surfaces["Bottom shelf"] = levels[0] + SHELF_DECK_HALF_THICKNESS
        surfaces["Floor below shelf"] = 0.0
        return surfaces

    @staticmethod
    def set_item_position(layout, sku, placement, *, live_objects=None, preferred_xy=None):
        """Set an item's spawn position on a free spot at the chosen rack level."""
        boxes = layout.get("boxes", [])
        item = next(box for box in boxes if box["sku"] == sku)
        anchor = np.asarray(live_objects[sku][0] if live_objects else item["spawn_position"])
        shelves = layout.get("shelves", [])
        index = LayoutManager.nearest_shelf(shelves, anchor)
        if index is None:
            raise ValueError("There is no storage rack in this workcell.")
        shelf = shelves[index]
        surfaces = LayoutManager.placement_surfaces(shelf)
        if placement not in surfaces:
            raise ValueError(f"{placement} is unavailable on this rack.")

        half = np.asarray(ITEM_SHAPES[LayoutManager.item_shape_id(item.get("shape", DEFAULT_ITEM_SHAPE))].half_extents)
        center = np.asarray(shelf["position"][:2]) + [SHELF_DECK_OFFSET_X, 0.0]
        clearance = np.array([SHELF_DECK_HALF_DEPTH, SHELF_DECK_HALF_WIDTH]) - half[:2] - 0.004
        if np.any(clearance < 0):
            raise ValueError(f"{sku} does not fit on this rack.")
        low, high = center - clearance, center + clearance
        preferred = np.clip(anchor[:2], low, high) if LayoutManager.shelf_at(shelves, anchor) is not None else center
        z = surfaces[placement] + half[2]
        if preferred_xy is not None and LayoutManager.shelf_at(shelves, [*preferred_xy, z]) == index:
            preferred = np.clip(preferred_xy, low, high)

        if live_objects is None:
            live_objects = {
                box["sku"]: (box["spawn_position"],
                             ITEM_SHAPES[LayoutManager.item_shape_id(box.get("shape", DEFAULT_ITEM_SHAPE))].half_extents)
                for box in boxes
            }
        neighbors = [(np.asarray(position), half + extent + 0.004)
                     for other, (position, extent) in live_objects.items() if other != sku]
        candidates = [preferred, *(np.array([x, y]) for x in np.linspace(low[0], high[0], 5)
                                    for y in np.linspace(low[1], high[1], 13))]
        for xy in sorted(candidates, key=lambda xy: np.linalg.norm(xy - preferred)):
            target = np.array([*xy, z])
            if all(np.any(np.abs(target - position) >= separation) for position, separation in neighbors):
                item["spawn_position"] = target.round(6).tolist()
                return item["spawn_position"]
        raise ValueError(f"No free space for {sku} at {placement.lower()}.")

    @staticmethod
    def get_default_layout() -> Dict:
        """Return the default factory layout dictionary."""
        return {
            "version": "1.0",
            "description": "Industrial Logistics Cell with Pallet Racks and Conveyor Belt",
            "arm": {
                "base_position": [0.70, 0.0, 0.0],
                "model": ARM_MODEL
            },
            "conveyor": {
                "position": [1.05, 0.0, 0.22],
                "length": 1.30,
                "width": 0.24,
                "height": 0.22,
                "speed": 0.25
            },
            "shelves": [
                {
                    "name": "Left Shelf Rack",
                    "position": [0.30, -0.30, 0.30],
                    "levels": [0.25, 0.40, 0.55]
                },
                {
                    "name": "Right Shelf Rack",
                    "position": [0.30, 0.30, 0.30],
                    "levels": [0.25, 0.40, 0.55]
                }
            ],
            "boxes": [
                {"sku": "TOOL-202", "name": "Precision Hand Tools", "spawn_position": [0.38, -0.18, 0.28], "category": 1},
                {"sku": "PHAR-505", "name": "First Aid & Safety", "spawn_position": [0.38, -0.42, 0.43], "category": 1},
                {"sku": "BOOK-303", "name": "Technical Manuals", "spawn_position": [0.38, -0.18, 0.58], "category": 2},
                {"sku": "AUTO-404", "name": "Robotic Sensors Pack", "spawn_position": [0.38, 0.18, 0.28], "category": 0},
                {"sku": "ELEC-101", "name": "Microcontroller Kits", "spawn_position": [0.38, 0.42, 0.43], "category": 0},
                {"sku": "PACK-606", "name": "Industrial Fasteners", "spawn_position": [0.38, 0.18, 0.58], "category": 2}
            ]
        }

    @staticmethod
    def load_layout(filepath: str = DEFAULT_LAYOUT_FILE) -> Dict:
        """
        Load factory layout from JSON file. If file does not exist,
        creates the default layout file.
        """
        try:
            with open(filepath, encoding="utf-8") as file:
                layout = json.load(file)
            for item in layout.get("boxes", []):
                if "shape" in item:
                    item["shape"] = LayoutManager.item_shape_id(item["shape"])
            return layout
        except FileNotFoundError:
            default_data = LayoutManager.get_default_layout()
            try:
                LayoutManager.save_layout(default_data, filepath)
            except OSError:
                pass
            return default_data
        except (OSError, ValueError) as exc:
            print(f"[WARN] Failed to load layout from '{filepath}': {exc}. Using default layout.")
            return LayoutManager.get_default_layout()

    @staticmethod
    def save_layout(layout_data: Dict, filepath: str = DEFAULT_LAYOUT_FILE):
        """Replace the saved layout only after the full JSON has been written."""
        path = Path(filepath)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
            ) as file:
                temporary_path = Path(file.name)
                json.dump(layout_data, file, indent=2, allow_nan=False)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        print(f"[OK] Layout saved to '{filepath}'")

    @staticmethod
    def validate(layout_data: Optional[Dict] = None) -> Tuple[bool, List[str]]:
        """
        Validate layout reachability. If layout_data is None, validates current loaded layout.
        Returns: (is_valid, list_of_warnings)
        """
        if layout_data is None:
            layout_data = LayoutManager.load_layout()
        warnings = LayoutManager.validate_reachability(layout_data)
        return len(warnings) == 0, warnings

    @staticmethod
    def validate_reachability(layout_data: Dict) -> List[str]:
        """
        Report placements outside the editor's nominal reach envelope.
        
        Returns:
            list: List of warning messages for unreachable or questionable placements.
        """
        warnings = []
        arm_base = np.array(layout_data.get("arm", {}).get("base_position", [0.70, 0.0, 0.0]))
        max_reach = 0.92
        min_reach = 0.22

        # Check conveyor drop point
        conv_pos = np.array(layout_data.get("conveyor", {}).get("position", [1.05, 0.0, 0.22]))
        conv_dist = float(np.linalg.norm(conv_pos[:2] - arm_base[:2]))
        if conv_dist > max_reach:
            warnings.append(f"Conveyor at {conv_pos[:2]} is {conv_dist:.2f}m from robot base (exceeds max reach {max_reach}m)")
        elif conv_dist < min_reach:
            warnings.append(f"Conveyor at {conv_pos[:2]} is {conv_dist:.2f}m from robot base (too close to base column)")

        # Check boxes
        boxes = layout_data.get("boxes", [])
        for box in boxes:
            pos = np.array(box.get("spawn_position", [0, 0, 0]))
            dist = float(np.linalg.norm(pos - arm_base))
            sku = box.get("sku", "Box")
            if dist > max_reach:
                warnings.append(f"Box {sku} at {pos} is {dist:.2f}m from arm base (out of reach: max {max_reach}m)")
            elif dist < min_reach:
                warnings.append(f"Box {sku} at {pos} is {dist:.2f}m from arm base (too close to base singularity)")

        return warnings

    @staticmethod
    def get_preset(name: str) -> Dict:
        """
        Get a predefined warehouse layout preset.
        
        Presets:
        - 'standard': Arm in middle (x=0.70), conveyor in front (x=1.05), shelves behind (x=0.30).
        - 'side_conveyor': 90-degree transfer cell (shelf on left, conveyor on right).
        - 'inline': Straight-line packaging cell.
        """
        preset = LayoutManager.get_default_layout()

        if name == "side_conveyor":
            preset["description"] = "90-Degree Workcell: Left Shelf to Right Conveyor"
            preset["arm"]["base_position"] = [0.50, 0.0, 0.0]
            # Conveyor on right side (along X axis)
            preset["conveyor"]["position"] = [0.50, 0.40, 0.22]
            # Shelves on left side (Y = -0.40)
            preset["shelves"] = [
                {"name": "Left Rack 1", "position": [0.40, -0.38, 0.30], "levels": [0.25, 0.40, 0.55]},
                {"name": "Left Rack 2", "position": [0.60, -0.38, 0.30], "levels": [0.25, 0.40, 0.55]}
            ]
            preset["boxes"] = [
                {"sku": "ELEC-101", "name": "Microcontrollers", "spawn_position": [0.40, -0.32, 0.58], "category": 0},
                {"sku": "TOOL-202", "name": "Hand Tools", "spawn_position": [0.40, -0.32, 0.43], "category": 1},
                {"sku": "BOOK-303", "name": "Manuals", "spawn_position": [0.40, -0.32, 0.28], "category": 2},
                {"sku": "AUTO-404", "name": "Sensors", "spawn_position": [0.60, -0.32, 0.58], "category": 0},
                {"sku": "PHAR-505", "name": "First Aid", "spawn_position": [0.60, -0.32, 0.43], "category": 1},
                {"sku": "PACK-606", "name": "Fasteners", "spawn_position": [0.60, -0.32, 0.28], "category": 2}
            ]

        elif name == "compact":
            preset["description"] = "Compact Industrial Cell: Tight reach for rapid cycle time"
            preset["arm"]["base_position"] = [0.60, 0.0, 0.0]
            preset["conveyor"]["position"] = [0.90, 0.0, 0.22]
            preset["shelves"] = [
                {"name": "Rear Shelf", "position": [0.35, 0.0, 0.30], "levels": [0.25, 0.40, 0.55]}
            ]
            preset["boxes"] = [
                {"sku": "ELEC-101", "name": "Microcontrollers", "spawn_position": [0.35, -0.06, 0.58], "category": 0},
                {"sku": "TOOL-202", "name": "Hand Tools", "spawn_position": [0.35, 0.06, 0.58], "category": 1},
                {"sku": "BOOK-303", "name": "Manuals", "spawn_position": [0.35, -0.06, 0.43], "category": 2},
                {"sku": "AUTO-404", "name": "Sensors", "spawn_position": [0.35, 0.06, 0.43], "category": 0},
                {"sku": "PHAR-505", "name": "First Aid", "spawn_position": [0.35, -0.06, 0.28], "category": 1},
                {"sku": "PACK-606", "name": "Fasteners", "spawn_position": [0.35, 0.06, 0.28], "category": 2}
            ]

        return preset

"""
RoboWarehouse Studio & Game Application.

A native desktop app providing:
1. Warehouse Fulfillment Game: Select cardboard boxes from industrial shelf
   to place on conveyor belt with scoring, sound/visual feedback, and stats.
2. Interactive 2D Workcell Builder: Click and drag robot arm, conveyor, and
   shelves anywhere on the factory floor with real-time kinematic reach checking.
3. 3D Digital Twin Viewer: Real-time MuJoCo PBR 3D visualization.
4. Physical Robot Hardware Deployment: Direct bridge to physical Franka Panda arm
   via FCI / frankapy.
"""

import sys
import os

# Configure High-Performance Discrete Dedicated GPU (NVIDIA RTX 2050)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["SHIM_MCCOMPAT"] = "0x800000001"
os.environ["__NV_PRIME_RENDER_OFFLOAD"] = "1"
os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"

if sys.platform == "win32":
    try:
        import ctypes
        _dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu_enable.dll")
        if os.path.exists(_dll_path):
            ctypes.CDLL(_dll_path)
    except Exception:
        pass

import copy
import time
import math
import queue
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

import tkinter as tk
from tkinter import ttk, messagebox

from warehouse_sim.arm_motion import MotionBlocked
from warehouse_sim.grippers import DEFAULT_GRIPPER, GRIPPERS
from warehouse_sim.mujoco_env import ARM_JOINT_NAMES, ARM_STANCES, DEFAULT_ARM_STANCE, GRIPPER_CAMERA, MuJoCoWarehouseEnv
from warehouse_sim.layout_manager import ARM_MODEL, DEFAULT_LAYOUT_FILE, GROUND_BOX_HEIGHT, ITEM_SHAPES, LayoutManager


# ---------------------------------------------------------------------------
# Background Simulation Engine Thread (MuJoCo Physics)
# ---------------------------------------------------------------------------

class SimEngine:
    """
    Background simulation worker that manages MuJoCo in a dedicated thread,
    keeping the Tkinter UI 100% responsive.
    Supports offscreen high-speed rendering streamed directly to Tkinter via PPM byte stream,
    or pop-out native GLFW OpenGL window.
    """

    CAMERA_COMMANDS = {"ORBIT_CAM", "PAN_CAM", "ZOOM_CAM", "SET_CAMERA"}
    CAMERA_PRESETS = {
        "isometric": (2.4, 135.0, -22.0, (0.55, 0.0, 0.35)),
        "top_down": (2.2, 90.0, -89.0, (0.55, 0.0, 0.35)),
        "conveyor": (1.4, 180.0, -18.0, (0.55, 0.35, 0.25)),
        "front": (2.1, 90.0, -15.0, (0.55, 0.0, 0.35)),
    }

    def __init__(self, ui_queue: queue.Queue, render_embedded: bool = True):
        self.ui_queue = ui_queue
        self.cmd_queue = queue.Queue()
        self.camera_queue = queue.Queue()
        self.render_embedded = render_embedded
        self.render_w = 580
        self.render_h = 440
        self.viewport_size = None
        self._last_resize = (None, -math.inf)
        self.env = None
        self.renderer = None
        self.cam = None
        self.opt = None
        self.camera_preset = "isometric"
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.is_busy = False
        self.manual_state = "idle"
        self.manual_direction = (0, 0, 0)
        self._manual_aim = np.zeros(2)
        self._manual_aim_lock = threading.Lock()
        self._reset_manual_motion = threading.Event()
        self._manual_tick_time = None
        self.manual_end_requested = threading.Event()
        self.manual_move_error = None
        self.current_layout_file = DEFAULT_LAYOUT_FILE
        self.last_render_time = 0.0
        self.last_telemetry_time = 0.0
        self.render_error = None

    def start(self, layout_file: str = DEFAULT_LAYOUT_FILE):
        """Start the background simulation engine thread."""
        if self.running:
            return
        self.current_layout_file = layout_file
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the background simulation engine."""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def send_command(self, cmd: str, data=None):
        """Send a thread-safe command to the simulation engine."""
        target_queue = self.camera_queue if cmd in self.CAMERA_COMMANDS else self.cmd_queue
        target_queue.put((cmd, data))

    def end_manual_control(self):
        self.stop_manual_input()
        self.manual_end_requested.set()

    def stop_manual_input(self):
        self.manual_direction = (0, 0, 0)
        self.clear_manual_aim()
        self._reset_manual_motion.set()

    def aim_manually(self, dx, dy):
        with self._manual_aim_lock:
            self._manual_aim += np.array([dx, dy]) * 0.0026
            np.clip(self._manual_aim, -0.12, 0.12, out=self._manual_aim)

    def clear_manual_aim(self):
        with self._manual_aim_lock:
            self._manual_aim.fill(0.0)

    def set_viewport_size(self, width, height):
        # Keep only the newest size while the sash or window is in motion.
        if width > 1 and height > 1:
            self.viewport_size = (width, height)

    @staticmethod
    def _create_renderer(model, size):
        width, height = size
        visual = model.vis.global_
        original_size = visual.offwidth, visual.offheight
        try:
            visual.offwidth, visual.offheight = size
            return mujoco.Renderer(model, height=height, width=width)
        finally:
            visual.offwidth, visual.offheight = original_size

    def _open_view(self, env, embedded):
        """Attach the requested viewer to an existing MuJoCo scene."""
        pose = self._camera_pose()
        if self.camera_preset == "arm" and self.env is not None and env is not self.env:
            old_base = self.env.model.body("panda_link0").pos
            new_base = env.model.body("panda_link0").pos
            pose = (*pose[:3], pose[3] + new_base - old_base)

        if not embedded:
            env._init_viewer()
            if env.viewer is None:
                raise RuntimeError("Could not open the MuJoCo pop-out viewer")
            with env.viewer.lock():
                self._position_camera(env.viewer.cam, pose)
            env.viewer.sync()
            return None, None, None

        cam = mujoco.MjvCamera()
        self._position_camera(cam, pose)
        opt = self.opt if self.opt is not None else mujoco.MjvOption()
        size = self.viewport_size or (self.render_w, self.render_h)
        renderer = self._create_renderer(env.model, size)
        return renderer, cam, opt

    def _camera_pose(self):
        cam = self.cam
        if cam is None and self.env is not None and self.env.viewer is not None:
            with self.env.viewer.lock():
                cam = self.env.viewer.cam
                return cam.distance, cam.azimuth, cam.elevation, cam.lookat.copy()
        if cam is not None:
            return cam.distance, cam.azimuth, cam.elevation, cam.lookat.copy()
        return self.CAMERA_PRESETS["isometric"]

    @staticmethod
    def _position_camera(cam, pose):
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation, lookat = pose
        cam.lookat[:] = lookat

    @staticmethod
    def _close_renderer(renderer):
        if renderer is None:
            return
        # Renderer.close frees OpenGL objects in the current context. Creating a
        # replacement renderer makes its context current on this same thread.
        context = getattr(renderer, "_gl_context", None)
        if context is not None:
            context.make_current()
        renderer.close()

    def _close_view(self):
        try:
            self._close_renderer(self.renderer)
        finally:
            self.renderer = None
            if self.env is not None:
                self.env.close()

    def _init_env(self, layout_data=None, gripper_type=None, *, preserve_state=False, layout_to_save=None,
                  relocated_sku=None):
        """Prepare the replacement scene before saving it or closing the active one."""
        starting = self.env is None
        stance = DEFAULT_ARM_STANCE if starting else self.env.arm_stance
        tool = gripper_type or (DEFAULT_GRIPPER if starting else self.env.gripper_type)
        if layout_data is None and not starting:
            layout_data = self.env.layout_data
        new_env = MuJoCoWarehouseEnv(
            gui=False, layout_file=self.current_layout_file, layout_data=layout_data, arm_stance=stance,
            gripper_type=tool,
        )
        renderer = None
        try:
            if preserve_state:
                new_env.copy_workcell_state(self.env, relocated_sku=relocated_sku)
            renderer, cam, opt = self._open_view(new_env, self.render_embedded)
            frame = self._capture_frame(new_env, renderer, cam, opt)
            if layout_to_save is not None:
                LayoutManager.save_layout(layout_to_save, self.current_layout_file)
        except Exception:
            try:
                self._close_renderer(renderer)
            finally:
                new_env.close()
            raise

        self._close_view()
        self.env = new_env
        self.renderer, self.cam, self.opt = renderer, cam, opt
        self.env.step_callback = self._on_env_step
        self.env.dispatch_callback = lambda message: self.ui_queue.put(("DISPATCH_PROGRESS", message))
        if starting:
            self._publish_view_mode()
        self._publish_frame(frame)
        self._send_telemetry()

    def _publish_view_mode(self):
        if self.render_embedded:
            gpu_name = "OpenGL renderer"
            try:
                from OpenGL import GL
                renderer_name = GL.glGetString(GL.GL_RENDERER)
                if renderer_name:
                    gpu_name = renderer_name.decode("utf-8", errors="replace")
            except Exception:
                pass
            self.ui_queue.put(("GPU_DETECTED", gpu_name))
        self.ui_queue.put(("VIEW_MODE_CHANGED", self.render_embedded))

    def _drain_camera_commands(self):
        """Handle camera gestures without consuming queued simulation actions."""
        changed = False
        while self.running:
            try:
                cmd, data = self.camera_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_command(cmd, data)
            changed = True
        return changed

    def _on_env_step(self, dt: float):
        """Update the camera and publish live telemetry during multi-step motions."""
        if not self.running:
            return
        has_cam_change = self._drain_camera_commands()
        now = time.monotonic()
        if self.render_embedded and (has_cam_change or now - self.last_render_time >= 0.016):
            self.last_render_time = now
            self._render_frame()
        if now - self.last_telemetry_time >= 0.066:
            self.last_telemetry_time = now
            self._send_telemetry()
        if self.render_embedded and self.is_busy:
            time.sleep(min(dt * 0.5, 0.008))

    def _capture_frame(self, env, renderer, cam, opt):
        if renderer is None:
            return None
        camera = GRIPPER_CAMERA if self.manual_state != "idle" else cam
        renderer.update_scene(env.data, camera=camera, scene_option=opt)
        pixels = renderer.render()
        if not pixels.any():
            raise RuntimeError("MuJoCo returned an empty 3D frame")
        height, width = pixels.shape[:2]
        if self.manual_state == "active" and min(height, width) >= 26:
            x, y = width // 2, height // 2
            color = (90, 238, 177) if env.get_gripped_sku() is not None else (242, 246, 250)
            outline = (16, 24, 32)
            for start, end in ((-11, -4), (5, 12)):
                pixels[y - 1:y + 2, x + start - 1:x + end + 1] = outline
                pixels[y + start - 1:y + end + 1, x - 1:x + 2] = outline
                pixels[y, x + start:x + end] = color
                pixels[y + start:y + end, x] = color
            pixels[y, x] = color
        header = f"P6 {width} {height} 255\n".encode("ascii")
        return header + pixels.tobytes()

    def _publish_frame(self, frame):
        if frame is None:
            return
        if self.render_error is not None:
            self.render_error = None
            self.ui_queue.put(("VIEW_RECOVERED", None))
        self.ui_queue.put(("FRAME", frame))

    def _render_frame(self):
        """Render offscreen frame and post PPM binary buffer to UI queue."""
        if self.renderer is None:
            return
        replacement = None
        try:
            size = self.viewport_size
            previous_size, attempted_at = self._last_resize
            now = time.monotonic()
            if (size is not None and size != (self.renderer.width, self.renderer.height)
                    and size != previous_size and now - attempted_at >= 0.10):
                self._last_resize = size, now
                replacement = self._create_renderer(self.env.model, size)

            frame = self._capture_frame(self.env, replacement or self.renderer, self.cam, self.opt)
            if replacement is not None:
                self._close_renderer(self.renderer)
                self.renderer = replacement
            self._publish_frame(frame)
        except Exception as exc:
            self._close_renderer(replacement)
            error = f"3D viewport error: {exc}"
            if error != self.render_error:
                self.render_error = error
                self.ui_queue.put(("VIEW_ERROR", error))

    def _run(self):
        """Main simulation thread loop."""
        try:
            self.ui_queue.put(("STATUS", "Starting MuJoCo 3D Engine..."))
            self._init_env()
            self.ui_queue.put(("SIM_READY", self._get_env_snapshot()))
            while self.running:
                if self.manual_end_requested.is_set():
                    self.manual_end_requested.clear()
                    self._finish_manual_control()
                while self.running and not self.manual_end_requested.is_set():
                    try:
                        cmd, data = self.cmd_queue.get_nowait()
                    except queue.Empty:
                        break
                    self._handle_command(cmd, data)

                if not self.running:
                    break
                if self.manual_end_requested.is_set():
                    continue

                viewer = self.env.viewer
                if viewer is not None and not viewer.is_running():
                    self._handle_command("TOGGLE_VIEW_MODE", None)
                    if not self.render_embedded:
                        self.env.close()
                if self.manual_state == "active":
                    self._step_manual_control()
                else:
                    self.env.step_simulation(1)
                time.sleep(0.006)
        except Exception as exc:
            self.running = False
            self.ui_queue.put(("ERROR", f"Simulation stopped: {exc}"))
        finally:
            self.running = False
            self._close_view()
            self.env = None

    def _handle_command(self, cmd: str, data):
        """Execute action requested by the UI."""
        if cmd == "START_MANUAL":
            self._start_manual_control()
        elif self.manual_state != "idle":
            if cmd == "MANUAL_GRIP" and self.manual_state == "active":
                self._toggle_manual_grip()
        elif cmd == "PICK_BOX":
            box_id = data
            self.is_busy = True
            self.ui_queue.put(("ACTION_START", f"Picking box {box_id}..."))
            try:
                success, msg = self.env.pick_box_to_conveyor(box_id)
                self.ui_queue.put(("ACTION_COMPLETE", {
                    "success": success,
                    "message": msg,
                    "box_id": box_id,
                    "snapshot": self._get_env_snapshot()
                }))
            except Exception as e:
                self.ui_queue.put(("ACTION_COMPLETE", {
                    "success": False,
                    "message": f"Pick failed: {e}",
                    "box_id": box_id,
                    "snapshot": self._get_env_snapshot()
                }))
            finally:
                self.is_busy = False

        elif cmd == "DISPATCH_ALL":
            self.is_busy = True
            self.ui_queue.put(("ACTION_START", "Dispatching all remaining shelf boxes..."))
            try:
                stats = self.env.execute_scripted_episode()
                self.ui_queue.put(("ALL_COMPLETE", {
                    "stats": stats,
                    "snapshot": self._get_env_snapshot()
                }))
            except Exception as e:
                self.ui_queue.put(("ACTION_COMPLETE", {
                    "success": False,
                    "message": f"Episode failed: {e}",
                    "snapshot": self._get_env_snapshot()
                }))
            finally:
                self.is_busy = False

        elif cmd == "RESET_SCENE":
            self.is_busy = True
            self.ui_queue.put(("ACTION_START", "Restocking warehouse shelf boxes..."))
            try:
                if hasattr(self.env, "reset"):
                    self.env.reset()
                self.ui_queue.put(("RESET_COMPLETE", self._get_env_snapshot()))
                self._render_frame()
            except Exception as e:
                self.ui_queue.put(("ERROR", f"Reset failed: {e}"))
            finally:
                self.is_busy = False

        elif cmd == "RELOAD_LAYOUT":
            self.is_busy = True
            self.ui_queue.put(("ACTION_START", "Applying new workcell layout to 3D world..."))
            try:
                self._init_env(data, layout_to_save=data)
                self.ui_queue.put(("LAYOUT_APPLIED", self._get_env_snapshot()))
            except Exception as e:
                self.ui_queue.put(("ERROR", f"Failed applying layout: {e}"))
            finally:
                self.is_busy = False

        elif cmd == "SET_OBJECT_SHAPE":
            self._apply_object_shape(*data)

        elif cmd == "SET_OBJECT_POSITION":
            self._apply_object_position(*data)

        elif cmd in ("SET_ARM_STANCE", "SET_ARM_GRIPPER", "SET_GRIPPER_TYPE", "ALIGN_BOX", "JOG_TOOL"):
            self._run_arm_command(cmd, data)

        elif cmd == "ORBIT_CAM":
            d_az, d_el = data
            if self.cam is not None:
                self.cam.azimuth = (self.cam.azimuth + d_az) % 360.0
                self.cam.elevation = max(-89.0, min(89.0, self.cam.elevation + d_el))

        elif cmd == "PAN_CAM":
            d_x, d_y = data
            if self.cam is not None:
                rad = math.radians(self.cam.azimuth)
                right = np.array([math.cos(rad), math.sin(rad), 0.0])
                up = np.array([0.0, 0.0, 1.0])
                self.cam.lookat += right * d_x + up * d_y

        elif cmd == "ZOOM_CAM":
            d_dist = data
            if self.cam is not None:
                self.cam.distance = max(0.6, min(6.0, self.cam.distance + d_dist))

        elif cmd == "TOGGLE_VIEW_MODE":
            embedded = not self.render_embedded
            renderer = None
            try:
                renderer, cam, opt = self._open_view(self.env, embedded)
                frame = self._capture_frame(self.env, renderer, cam, opt)
            except Exception as exc:
                self._close_renderer(renderer)
                if not embedded:
                    self.env.close()
                self.ui_queue.put(("ERROR", f"Could not switch views: {exc}"))
                return
            if embedded:
                self.env.close()
            else:
                self._close_renderer(self.renderer)
            self.renderer, self.cam, self.opt = renderer, cam, opt
            self.render_embedded = embedded
            self._publish_view_mode()
            self._publish_frame(frame)

        elif cmd == "SET_CAMERA":
            pose = self.CAMERA_PRESETS.get(data)
            if data == "arm":
                base = self.env.model.body("panda_link0").pos
                pose = (1.30, 130.0, -13.0, base + (0.12, 0.0, 0.47))
            if pose is None:
                return
            self.camera_preset = data
            if self.cam is not None:
                self._position_camera(self.cam, pose)
            elif self.env.viewer is not None:
                with self.env.viewer.lock():
                    self._position_camera(self.env.viewer.cam, pose)

    def _start_manual_control(self):
        if self.manual_state not in ("idle", "paused"):
            return
        if not self.render_embedded:
            self._handle_command("TOGGLE_VIEW_MODE", None)
            if not self.render_embedded:
                self.ui_queue.put(("MANUAL_STATE", ("idle", "Could not open the gripper camera.", None)))
                return
        if self.env.get_gripped_sku() is None:
            self.env.set_gripper_open(True)
        self.env.manual_velocity.fill(0.0)
        self._manual_tick_time = None
        self.manual_state = "active"
        self.manual_move_error = None
        self.ui_queue.put(("MANUAL_STATE", ("active", "Click the gripper view to aim with the mouse.", None)))
        self._render_frame()

    def _step_manual_control(self):
        now = time.monotonic()
        dt = self.env.model.opt.timestep
        elapsed = now - self._manual_tick_time if self._manual_tick_time is not None else 0.006
        interval = min(max(dt, elapsed), 0.024)
        steps = max(1, int(interval / dt))
        self._manual_tick_time = now - (interval - steps * dt)
        if self._reset_manual_motion.is_set():
            self._reset_manual_motion.clear()
            self.env.manual_velocity.fill(0.0)
        direction = self.manual_direction
        with self._manual_aim_lock:
            turn_limit = (1.4 if self.env.get_gripped_sku() is not None else 2.6) * steps * dt
            aim = np.clip(self._manual_aim, -turn_limit, turn_limit)
            self._manual_aim -= aim
        try:
            self.env.step_manual_control(direction, aim, steps=steps)
            if (any(direction) or any(aim)) and self.manual_move_error is not None:
                self.manual_move_error = None
                self.ui_queue.put(("MANUAL_STATUS", "Manual control active"))
        except MotionBlocked as error:
            message = str(error)
            if self.manual_move_error != message:
                self.manual_move_error = message
                self.ui_queue.put(("MANUAL_STATUS", message))
            self.env.step_simulation(steps)

    def _toggle_manual_grip(self):
        self.env.manual_velocity.fill(0.0)
        self._manual_tick_time = None
        self.is_busy = True
        try:
            if self.env.get_gripped_sku() is not None:
                sku = self.env.set_gripper_open(True)
                message = f"Released {sku}"
            else:
                self.ui_queue.put(("MANUAL_STATUS", "Aligning the gripper…"))
                sku = self.env.grab_manually(cancelled=self.manual_end_requested.is_set)
                if sku is None and not self.manual_end_requested.is_set():
                    self.env.set_gripper_open(True)
                message = f"Holding {sku}" if sku else "No grasp. Aim at an exposed part of the item and move closer."
        except MotionBlocked as error:
            message = str(error)
        finally:
            self.is_busy = False
        self.manual_move_error = None
        self.ui_queue.put(("MANUAL_STATUS", message))

    def _finish_manual_control(self):
        if self.manual_state == "idle":
            return
        self.manual_state = "returning"
        self.is_busy = True
        try:
            sku = self.env.return_from_manual_control()
            message = f"Returned {sku} to its pickup position. Arm is Ready." if sku else "Arm returned to Ready."
            self.manual_state = "idle"
        except MotionBlocked as error:
            self.manual_state = "paused"
            message = f"{error} Manual motion paused. Resume to reposition the arm."
        finally:
            self.is_busy = False
        self.ui_queue.put(("MANUAL_STATE", (self.manual_state, message, self._get_env_snapshot())))
        self._send_telemetry()
        self._render_frame()

    def _run_arm_command(self, command, data):
        self.is_busy = True
        gripper = self.env.gripper
        close_label = gripper.controls[0]
        labels = {
            "SET_ARM_STANCE": f"Moving to {data} stance",
            "SET_ARM_GRIPPER": "Releasing grip" if data else f"Gripping with {gripper.label.lower()}",
            "SET_GRIPPER_TYPE": "Changing gripper",
            "ALIGN_BOX": f"Finding a clear grasp path to {data}",
            "JOG_TOOL": "Moving tool",
        }
        self.ui_queue.put(("ACTION_START", labels[command]))
        try:
            if command == "SET_ARM_STANCE":
                self.env.set_arm_stance(data)
                message = f"Arm in {data.lower()} stance"
            elif command == "SET_GRIPPER_TYPE":
                if data != self.env.gripper_type:
                    self._init_env(gripper_type=data, preserve_state=True)
                message = f"{self.env.gripper.label} fitted"
            elif command == "ALIGN_BOX":
                self.env.approach_box(data)
                message = f"Aligned with {data}. Use {close_label} to grip it."
            elif command == "JOG_TOOL":
                self.env.jog_tool(data)
                message = "Tool moved"
            else:
                sku = self.env.set_gripper_open(data)
                if sku is None:
                    if data:
                        message = "Gripper ready"
                    elif gripper.magnetic:
                        message = "Magnet on. Waiting for a nearby iron block or steel puck."
                    elif gripper.face_radius:
                        message = "Vacuum on. Waiting for a seal."
                    else:
                        message = f"The {gripper.label.lower()} could not grip an item here"
                elif self.env.box_status[sku] == "DISPATCHED":
                    message = f"Placed {sku} on the conveyor"
                else:
                    message = f"Released {sku}" if data else f"Gripping {sku}"
        except MotionBlocked as exc:
            message = str(exc)
        except Exception as exc:
            self.ui_queue.put(("ERROR", f"Arm movement failed: {exc}"))
            return
        finally:
            self.is_busy = False
            self._send_telemetry()
        self.ui_queue.put(("ARM_COMPLETE", {"message": message, "snapshot": self._get_env_snapshot()}))

    def _apply_object_shape(self, sku, shape):
        self.is_busy = True
        self.ui_queue.put(("ACTION_START", f"Changing shape of {sku}"))
        changed = False
        try:
            shape = LayoutManager.item_shape_id(shape)
            if shape not in ITEM_SHAPES:
                raise ValueError(f"Unknown object shape {shape!r}.")
            if self.env.get_box_shelf(sku) is None:
                raise MotionBlocked(f"{sku} must be on a shelf to change its shape.")

            live_layout = copy.deepcopy(self.env.layout_data)
            item = next(item for item in live_layout["boxes"] if item["sku"] == sku)
            LayoutManager.set_item_shape(item, shape)

            # The saved layout may also contain changes from Save to Disk that are not live yet.
            saved_layout = LayoutManager.load_layout(self.current_layout_file)
            saved_item = next((item for item in saved_layout.get("boxes", []) if item["sku"] == sku), None)
            if saved_item is not None:
                LayoutManager.set_item_shape(saved_item, shape)
            self._init_env(live_layout, preserve_state=True, layout_to_save=saved_layout if saved_item else None)
            changed = True
            message = f"{sku} shape changed to {ITEM_SHAPES[shape].label.lower()}"
            if saved_item is None:
                message += " in the live workcell"
        except Exception as exc:
            message = f"Could not change shape. {exc}"
        finally:
            self.is_busy = False
        self.ui_queue.put(("OBJECT_SHAPE_COMPLETE", {
            "changed": changed, "sku": sku, "shape": shape, "message": message, "snapshot": self._get_env_snapshot(),
        }))

    def _apply_object_position(self, sku, placement, draft):
        self.is_busy = True
        self.ui_queue.put(("ACTION_START", f"Changing position of {sku}"))
        draft_position = None
        try:
            if self.env.box_status.get(sku) != "ON_SHELF" or self.env.get_gripped_sku() is not None:
                raise MotionBlocked("Choose an available object and release any held item first.")
            if self.env.get_box_shelf(sku) is None and self.env.get_box_position(sku)[2] >= GROUND_BOX_HEIGHT:
                raise MotionBlocked(f"{sku} must be on a rack or on the floor to change its position.")

            live_objects = {}
            for item_sku, body in self.env.box_bodies.items():
                shape = ITEM_SHAPES[self.env.item_shapes[item_sku]]
                frame = self.env.data.xmat[body].reshape(3, 3)
                live_objects[item_sku] = (self.env.get_box_position(item_sku),
                                          [shape.support_radius(axis) for axis in frame])
            live_layout = copy.deepcopy(self.env.layout_data)
            target = LayoutManager.set_item_position(live_layout, sku, placement, live_objects=live_objects)

            # Apply the same level to each layout using its own rack coordinates.
            saved = LayoutManager.load_layout(self.current_layout_file)
            save = any(item["sku"] == sku for item in saved.get("boxes", []))
            if save:
                LayoutManager.set_item_position(saved, sku, placement, preferred_xy=target[:2])
            if any(item["sku"] == sku for item in draft.get("boxes", [])):
                draft_position = LayoutManager.set_item_position(draft, sku, placement, preferred_xy=target[:2])
            self._init_env(live_layout, preserve_state=True, layout_to_save=saved if save else None,
                           relocated_sku=sku)
            message = f"Moved {sku} to {placement.lower()}"
        except Exception as exc:
            draft_position = None
            message = f"Could not move {sku}. {exc}"
        finally:
            self.is_busy = False
        self.ui_queue.put(("OBJECT_POSITION_COMPLETE", {
            "sku": sku, "position": draft_position, "message": message, "snapshot": self._get_env_snapshot(),
        }))

    def _get_env_snapshot(self) -> Dict:
        """Capture summary state of boxes and objects in MuJoCo."""
        if self.env is None:
            return {}
        boxes = []
        held_sku = self.env.get_gripped_sku()
        racks = self.env.layout_data.get("shelves", [])
        for b in self.env.layout_data.get("boxes", []):
            sku = b["sku"]
            is_on_conveyor = (self.env.box_status.get(sku) == "DISPATCHED")
            cur_pos = self.env.get_box_position(sku)
            held = sku == held_sku
            is_on_ground = not held and not is_on_conveyor and float(cur_pos[2]) < GROUND_BOX_HEIGHT
            shelf_index = self.env.get_box_shelf(sku)
            rack_index = LayoutManager.nearest_shelf(racks, cur_pos) if is_on_ground else shelf_index
            rack = racks[rack_index] if rack_index is not None else None
            surfaces = LayoutManager.placement_surfaces(rack) if rack is not None else {}
            placement = ""
            if surfaces:
                bottom = cur_pos[2] - ITEM_SHAPES[self.env.item_shapes[sku]].half_extents[2]
                placement = min(surfaces, key=lambda label: abs(surfaces[label] - bottom))
            boxes.append({
                "body_id": sku,
                "sku": sku,
                "name": b.get("name", sku),
                "category": b.get("category", 0),
                "shape": self.env.item_shapes[sku],
                "shelf": racks[shelf_index].get("name", f"Shelf {shelf_index + 1}") if shelf_index is not None else None,
                "rack": rack.get("name", f"Shelf {rack_index + 1}") if rack is not None else None,
                "placement": placement,
                "placement_options": tuple(surfaces),
                "on_conveyor": is_on_conveyor,
                "on_ground": is_on_ground,
                "held": held,
                "position": [round(float(v), 3) for v in cur_pos],
                "on_shelf": not held and not is_on_conveyor and not is_on_ground
            })
        return {
            "boxes": boxes,
            "total_boxes": len(boxes),
            "boxes_on_shelf": sum(1 for b in boxes if b["on_shelf"]),
            "boxes_on_conveyor": sum(1 for b in boxes if b["on_conveyor"])
        }

    def _send_telemetry(self):
        """Send joint angles and end effector position to UI."""
        if self.env is None:
            return
        gap = self.env.get_gripper_gap()
        face_grip = self.env.face_grip
        self.ui_queue.put(("TELEMETRY", {
            "joints": self.env.get_joint_positions().tolist(),
            "joint_limits": self.env.joint_limits.tolist(),
            "ee_pos": self.env.get_end_effector_pos().tolist(),
            "jaw_gap_mm": None if gap is None else gap * 1000,
            "gripper_type": self.env.gripper_type,
            "held_sku": self.env.get_gripped_sku(),
            "gripper_enabled": face_grip.enabled if face_grip is not None else False,
            "vacuum_kpa": face_grip.pressure / 1000.0 if face_grip is not None else 0.0,
            "stance": self.env.arm_stance,
            "is_busy": self.is_busy,
        }))


# ---------------------------------------------------------------------------
# Main Desktop App & Game UI
# ---------------------------------------------------------------------------

class RoboWarehouseApp:
    """
    Main desktop game and workcell studio window.
    """

    def __init__(self, root: tk.Tk, layout_file: str = DEFAULT_LAYOUT_FILE):
        self.root = root
        self.root.title("RoboWarehouse Studio")
        if sys.platform == "win32":
            icon = Path(__file__).with_name("assets") / "robowarehouse.ico"
            if icon.is_file():
                self.root.iconbitmap(default=str(icon))
        self.root.geometry("1360x840")
        self.root.minsize(1080, 680)

        # Game State
        self.score = 0
        self.combo = 1
        self.box_data: List[Dict] = []
        self.box_widgets: Dict[int, Dict] = {}

        # Workcell Builder State
        self.layout_file = layout_file
        self.current_layout = LayoutManager.load_layout(self.layout_file)
        self.canvas_scale = 220.0  # pixels per meter
        self.canvas_origin_x = 280
        self.canvas_origin_y = 230
        self.drag_item = None
        self.selected_item = "arm"
        self._is_updating_sliders = False
        self.box_shelf_map: Dict[str, int] = {}
        self.box_shelf_offsets: Dict[str, Tuple[float, float]] = {}
        self._map_boxes_to_shelves()

        # Viewport Mouse Interaction State
        self._embedded_view = True
        self._vp_drag = None
        self.sim_photo = None

        # Rolling Live FPS & GPU Stats
        self._fps_count = 0
        self._fps_last_time = time.monotonic()
        self._sim_ready = False
        self._sim_busy = False
        self._manual_state = "idle"
        self._manual_keys = set()
        self._manual_key_releases = {}
        self._manual_pointer_captured = False
        self._arm_stance = DEFAULT_ARM_STANCE
        self._gripper_type = DEFAULT_GRIPPER

        # UI Communication Queue
        self.ui_queue = queue.Queue()
        self.sim = SimEngine(self.ui_queue, render_embedded=True)

        # Setup Styles & UI Layout
        self._setup_theme()
        self._build_ui()
        self.root.bind("<KeyPress>", self._on_manual_key_press, add="+")
        self.root.bind("<KeyRelease>", self._on_manual_key_release, add="+")
        self.root.bind("<FocusOut>", self._clear_manual_keys, add="+")
        self.notebook.bind("<<NotebookTabChanged>>", self._clear_manual_input, add="+")

        # Start background simulation engine
        self.sim.start(self.layout_file)

        # Start UI event polling loop at 60 Hz
        self._poll_timer_id = self.root.after(16, self._poll_engine)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_theme(self):
        """Apply the workcell theme to classic Tk and themed controls."""
        self.colors = {
            "bg": "#101619",
            "sidebar": "#171F23",
            "card": "#1D282D",
            "card_hover": "#29383E",
            "card_border": "#35454C",
            "inset": "#121A1E",
            "accent": "#126C63",
            "accent_light": "#83D9CE",
            "accent_hover": "#0F7A6D",
            "accent_bg": "#1A3536",
            "green": "#93D9AB",
            "green_bg": "#20372C",
            "amber": "#EBC082",
            "amber_bg": "#423223",
            "red": "#F4A39D",
            "red_bg": "#46282A",
            "red_hover": "#813B3B",
            "text": "#EDF3F4",
            "text_muted": "#B6C5C9",
            "text_dim": "#94A7AD",
            "grid": "#1D282E",
            "grid_primary": "#2F4148",
        }
        colors = self.colors
        self.root.configure(bg=colors["bg"])
        for pattern, value in (
            ("*Button.disabledForeground", colors["text_dim"]),
            ("*Button.highlightColor", colors["accent_light"]),
            ("*Entry.selectBackground", colors["accent"]),
            ("*TCombobox*Listbox.background", colors["inset"]),
            ("*TCombobox*Listbox.foreground", colors["text"]),
            ("*TCombobox*Listbox.selectBackground", colors["accent"]),
            ("*TCombobox*Listbox.selectForeground", colors["text"]),
        ):
            self.root.option_add(pattern, value, "widgetDefault")

        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("TNotebook", background=colors["bg"], borderwidth=0,
                        bordercolor=colors["card_border"], lightcolor=colors["bg"],
                        darkcolor=colors["bg"], tabmargins=(0, 0, 0, 3))
        style.configure("TNotebook.Tab",
                        background=colors["sidebar"], foreground=colors["text_muted"],
                        bordercolor=colors["bg"], lightcolor=colors["sidebar"], darkcolor=colors["sidebar"],
                        padding=(9, 10),
                        font=("Segoe UI", 9, "bold"),
                        borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", colors["accent_bg"]), ("active", colors["card_hover"])],
                  foreground=[("selected", colors["accent_light"]), ("active", colors["text"])],
                  lightcolor=[("selected", colors["accent_light"])],
                  darkcolor=[("selected", colors["accent_bg"])])

        style.configure("TProgressbar",
                        background=colors["accent_light"], troughcolor=colors["inset"],
                        lightcolor=colors["accent_light"], darkcolor=colors["accent_light"],
                        bordercolor=colors["inset"], borderwidth=0, thickness=5)

        style.configure("TCombobox", padding=(6, 3), fieldbackground=colors["inset"],
                        background=colors["card_hover"], foreground=colors["text"],
                        arrowcolor=colors["text_muted"], bordercolor=colors["card_border"],
                        lightcolor=colors["card_border"], darkcolor=colors["card_border"],
                        selectbackground=colors["accent"], selectforeground=colors["text"])
        style.map("TCombobox",
                  fieldbackground=[("disabled", colors["sidebar"]), ("readonly", colors["inset"])],
                  foreground=[("disabled", colors["text_dim"])],
                  bordercolor=[("focus", colors["accent_light"])])
        style.configure("Vertical.TScrollbar", background=colors["card_hover"],
                        troughcolor=colors["inset"], arrowcolor=colors["text_muted"],
                        bordercolor=colors["inset"], lightcolor=colors["card_hover"],
                        darkcolor=colors["card_hover"])
        style.map("Vertical.TScrollbar", background=[("active", colors["card_border"])])

    def _build_ui(self):
        """Construct application layout with header, split viewport + studio pane, and status bar."""
        # Top Header Bar
        header = tk.Frame(self.root, bg=self.colors["sidebar"], height=60, padx=18, pady=10,
                          highlightthickness=1, highlightbackground=self.colors["card_border"])
        header.pack(fill=tk.X, side=tk.TOP)

        title_frame = tk.Frame(header, bg=self.colors["sidebar"])
        title_frame.pack(side=tk.LEFT)

        logo = tk.Frame(title_frame, bg=self.colors["accent_light"], width=3, height=24)
        logo.pack(side=tk.LEFT, padx=(0, 10))

        title_lbl = tk.Label(title_frame,
                             text="RoboWarehouse Studio",
                             font=("Segoe UI", 15, "bold"),
                             bg=self.colors["sidebar"],
                             fg=self.colors["text"])
        title_lbl.pack(side=tk.LEFT)

        badge_pro = tk.Label(title_frame, text="v2.4", font=("Consolas", 8),
                             bg=self.colors["card"], fg=self.colors["text_dim"], padx=6, pady=3)
        badge_pro.pack(side=tk.LEFT, padx=8)

        subtitle_lbl = tk.Label(title_frame,
                                text=ARM_MODEL,
                                font=("Segoe UI", 9),
                                bg=self.colors["sidebar"],
                                fg=self.colors["text_muted"])
        subtitle_lbl.pack(side=tk.LEFT, padx=4)

        # Right Action & Status Controls in Header
        right_hdr = tk.Frame(header, bg=self.colors["sidebar"])
        right_hdr.pack(side=tk.RIGHT)

        # Emergency Stop Button (Safety Halt)
        self.btn_estop = tk.Button(right_hdr,
                                   text="E-STOP",
                                   font=("Segoe UI", 8, "bold"),
                                   bg=self.colors["red_bg"],
                                   fg=self.colors["red"],
                                   activebackground=self.colors["red_hover"],
                                   activeforeground="#ffffff",
                                   relief=tk.FLAT,
                                   padx=10, pady=4,
                                   cursor="hand2",
                                   command=self._on_estop)
        self.btn_estop.pack(side=tk.RIGHT, padx=4)

        # Pop-out / Embedded View Mode Toggle Button
        self.btn_view_mode = tk.Button(right_hdr,
                                       text="Pop out 3D",
                                       font=("Segoe UI", 8, "bold"),
                                       bg=self.colors["card"],
                                       fg=self.colors["text"],
                                       relief=tk.FLAT,
                                       padx=10, pady=4,
                                       cursor="hand2",
                                       activebackground=self.colors["card_border"],
                                       command=self._toggle_view_mode)
        self.btn_view_mode.pack(side=tk.RIGHT, padx=4)

        # Dedicated MuJoCo Physics & GPU Pill
        self.engine_pill = tk.Label(right_hdr,
                                    text="MuJoCo",
                                    font=("Segoe UI", 8, "bold"),
                                    bg=self.colors["card"],
                                    fg=self.colors["text_muted"],
                                    padx=10, pady=4)
        self.engine_pill.pack(side=tk.RIGHT, padx=4)

        # Status Pill
        self.status_pill = tk.Label(right_hdr,
                                    text="Starting",
                                    font=("Segoe UI", 8, "bold"),
                                    bg=self.colors["accent_bg"],
                                    fg=self.colors["accent_light"],
                                    padx=10, pady=4)
        self.status_pill.pack(side=tk.RIGHT, padx=4)

        # Main Split Body: Left 3D Viewport Pane, Right Studio Tools Pane
        self.paned_window = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg=self.colors["bg"],
                                           sashrelief=tk.FLAT, sashwidth=6, sashcursor="sb_h_double_arrow")
        self.paned_window.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 6))

        # LEFT PANE: 3D Viewport Panel
        self.viewport_pane = tk.Frame(self.paned_window, bg=self.colors["card"],
                                      highlightbackground=self.colors["card_border"], highlightthickness=1)
        self.paned_window.add(self.viewport_pane, width=580, minsize=400)

        # RIGHT PANE: Studio Tools Notebook Panel
        self.studio_pane = tk.Frame(self.paned_window, bg=self.colors["bg"])
        self.paned_window.add(self.studio_pane, width=780, minsize=1)

        # Construct Left and Right Panes
        self._build_3d_viewport(self.viewport_pane)

        # Right Pane Tabs
        self.notebook = ttk.Notebook(self.studio_pane)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        self.tab_game = tk.Frame(self.notebook, bg=self.colors["bg"])
        self.tab_builder = tk.Frame(self.notebook, bg=self.colors["bg"])
        self.tab_objects = tk.Frame(self.notebook, bg=self.colors["bg"])
        self.tab_manual = tk.Frame(self.notebook, bg=self.colors["bg"])
        self.tab_hardware = tk.Frame(self.notebook, bg=self.colors["bg"])
        self.tab_telemetry = tk.Frame(self.notebook, bg=self.colors["bg"])

        self.notebook.add(self.tab_game, text="Dispatch")
        self.notebook.add(self.tab_builder, text="Workcell Layout Studio")
        self.notebook.add(self.tab_objects, text="Tools & Objects")
        self.notebook.add(self.tab_manual, text="Manual Control")
        self.notebook.add(self.tab_hardware, text="Hardware")
        self.notebook.add(self.tab_telemetry, text="Arm & Telemetry")

        self._build_game_tab()
        self._build_builder_tab()
        self._build_objects_tab()
        self._build_manual_tab()
        self._build_hardware_tab()
        self._build_telemetry_tab()

        # Bottom Status Bar
        self.bottom_bar = tk.Frame(self.root, bg=self.colors["sidebar"], height=28, padx=14, pady=4,
                                   highlightthickness=1, highlightbackground=self.colors["card_border"])
        self.bottom_bar.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_status = tk.Label(self.bottom_bar,
                                   text="Starting simulation…",
                                   font=("Segoe UI", 9),
                                   bg=self.colors["sidebar"],
                                   fg=self.colors["text_muted"])
        self.lbl_status.pack(side=tk.LEFT)

        self.lbl_busy = tk.Label(self.bottom_bar,
                                 text="Starting",
                                 font=("Segoe UI", 9, "bold"),
                                 bg=self.colors["sidebar"],
                                 fg=self.colors["green"])
        self.lbl_busy.pack(side=tk.RIGHT)

    def _on_estop(self):
        """Emergency stop: halts robot immediately and commands safe home pose."""
        if self._manual_state != "idle":
            self._on_end_manual_control()
            return
        self._log_event("EMERGENCY STOP TRIGGERED: Halting motion and restoring safe home posture.")
        self.sim.send_command("RESET_SCENE")
        self.lbl_busy.config(text="[E-STOP RESET]", fg=self.colors["red"])

    def _build_3d_viewport(self, parent):
        """Construct the live embedded 3D simulation viewport with interactive camera controls."""
        # Top Header Bar of 3D Viewport
        vp_head = tk.Frame(parent, bg=self.colors["card"], padx=12, pady=8)
        vp_head.pack(fill=tk.X)

        self.vp_title = tk.Label(vp_head, text="3D workcell",
                                 font=("Segoe UI", 12, "bold"), bg=self.colors["card"], fg=self.colors["text"])
        self.vp_title.pack(side=tk.LEFT)

        self.lbl_fps = tk.Label(vp_head, text="Starting MuJoCo", font=("Segoe UI", 8, "bold"),
                                bg=self.colors["sidebar"], fg=self.colors["text_muted"], padx=8, pady=2)
        self.lbl_fps.pack(side=tk.RIGHT)

        self.cam_bar = tk.Frame(parent, bg=self.colors["card"], padx=10)
        self.cam_bar.pack(fill=tk.X, pady=(0, 4))

        self.cam_preset_btns = {}
        for label, preset in [("Workcell", "isometric"), ("Arm", "arm"), ("Top", "top_down"),
                              ("Front", "front"), ("Conveyor", "conveyor")]:
            btn = tk.Button(self.cam_bar, text=label, font=("Segoe UI", 8, "bold"),
                            bg=self.colors["sidebar"], fg=self.colors["text_muted"],
                            activebackground=self.colors["accent"], activeforeground="#ffffff",
                            relief=tk.FLAT, padx=7, pady=2, cursor="hand2",
                            command=lambda p=preset: self._set_active_camera(p))
            btn.pack(side=tk.LEFT, padx=2)
            self.cam_preset_btns[preset] = btn

        self.cam_preset_btns["isometric"].config(bg=self.colors["accent"], fg="#ffffff")
        self._build_arm_controls(parent)

        # Main 3D Display Frame / Label
        self.viewport_container = tk.Frame(parent, bg=self.colors["inset"],
                                           highlightbackground=self.colors["card_border"], highlightthickness=1)
        self.viewport_container.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        self.viewport_container.pack_propagate(False)

        self.viewport_label = tk.Label(
            self.viewport_container,
            bg=self.colors["inset"],
            text="Starting MuJoCo…",
            font=("Segoe UI", 10),
            fg=self.colors["text_muted"],
            cursor="arrow",
            borderwidth=0,
            padx=0,
            pady=0,
        )
        self.viewport_label.pack(fill=tk.BOTH, expand=True)
        self.viewport_label.bind("<Configure>", self._on_vp_resize)

        # Mouse Bindings for Camera Controls on 3D Viewport
        self.viewport_label.bind("<Button-1>", self._on_vp_press)
        self.viewport_label.bind("<ButtonRelease-1>", self._on_vp_release)
        self.viewport_label.bind("<Button-3>", self._on_vp_press)
        self.viewport_label.bind("<ButtonRelease-3>", self._on_vp_release)
        self.viewport_label.bind("<B1-Motion>", self._on_vp_motion)
        self.viewport_label.bind("<B3-Motion>", self._on_vp_motion)
        self.viewport_label.bind("<Motion>", self._on_vp_hover)
        self.viewport_label.bind("<MouseWheel>", self._on_vp_zoom)
        self.viewport_label.bind("<FocusOut>", self._clear_manual_input)
        self.viewport_label.bind("<Unmap>", self._on_vp_unmap)

    def _build_arm_controls(self, parent):
        panel = tk.Frame(parent, bg=self.colors["sidebar"], padx=10, pady=8,
                         highlightthickness=1, highlightbackground=self.colors["card_border"])
        panel.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=(3, 6))

        heading = tk.Frame(panel, bg=self.colors["sidebar"])
        heading.pack(fill=tk.X)
        tk.Label(heading, text="Arm controls", font=("Segoe UI", 10, "bold"),
                 bg=self.colors["sidebar"], fg=self.colors["text"]).pack(side=tk.LEFT)
        self.lbl_arm_state = tk.Label(heading, text="Waiting for simulation", font=("Segoe UI", 8, "bold"),
                                      bg=self.colors["sidebar"], fg=self.colors["text_muted"])
        self.lbl_arm_state.pack(side=tk.RIGHT)

        controls = tk.Frame(panel, bg=self.colors["sidebar"])
        controls.pack(fill=tk.X, pady=6)
        self.stance_buttons = {}
        for stance in ARM_STANCES:
            button = tk.Button(controls, text=stance, relief=tk.FLAT, padx=8, pady=4, state=tk.DISABLED,
                               font=("Segoe UI", 8, "bold"), bg=self.colors["card"], fg=self.colors["text"],
                               activebackground=self.colors["accent"], activeforeground=self.colors["text"],
                               command=lambda name=stance: self._send_arm_command("SET_ARM_STANCE", name))
            button.pack(side=tk.LEFT, padx=(0, 4))
            self.stance_buttons[stance] = button

        self.gripper_buttons = []
        for text, opened in (("Close", False), ("Open", True)):
            button = tk.Button(controls, text=text, relief=tk.FLAT, padx=8, pady=4, state=tk.DISABLED,
                               font=("Segoe UI", 8), bg=self.colors["card"], fg=self.colors["text"],
                               activebackground=self.colors["card_border"], activeforeground=self.colors["text"],
                               command=lambda value=opened: self._send_arm_command("SET_ARM_GRIPPER", value))
            button.pack(side=tk.RIGHT, padx=(3, 0))
            self.gripper_buttons.append(button)
        tk.Label(controls, text="Gripper", font=("Segoe UI", 8), bg=self.colors["sidebar"],
                 fg=self.colors["text_muted"]).pack(side=tk.RIGHT, padx=(4, 3))

        readouts = tk.Frame(panel, bg=self.colors["sidebar"])
        readouts.pack(fill=tk.X)
        self.lbl_vp_ee = tk.Label(readouts, text="Tool tip  —", font=("Consolas", 8),
                                  bg=self.colors["sidebar"], fg=self.colors["accent_light"])
        self.lbl_vp_ee.pack(side=tk.LEFT)
        self.lbl_vp_grip = tk.Label(readouts, text="Jaw gap  —", font=("Consolas", 8),
                                    bg=self.colors["sidebar"], fg=self.colors["text_muted"])
        self.lbl_vp_grip.pack(side=tk.RIGHT)

    def _send_arm_command(self, command, data):
        if self._sim_ready and not self._sim_busy:
            self._set_sim_busy(True)
            self.sim.send_command(command, data)

    def _set_sim_busy(self, busy):
        busy = busy or self._manual_state != "idle"
        self._sim_busy = busy
        manual_status = {"starting": "Opening gripper camera", "active": "Manual control",
                         "returning": "Returning to Ready", "paused": "Manual control paused"}
        self.lbl_busy.config(text=manual_status.get(self._manual_state, "Moving or applying…" if busy else "Idle"),
                             fg=self.colors["amber"] if busy else self.colors["green"])
        state = tk.NORMAL if self._sim_ready and not busy else tk.DISABLED
        for button in (*self.stance_buttons.values(), *self.gripper_buttons):
            button.config(state=state)
        for button in self.jog_buttons:
            button.config(state=state)
        self.btn_align_box.config(state=state if self.manual_box_picker.get() else tk.DISABLED)
        self.gripper_picker.config(state="readonly" if state == tk.NORMAL else tk.DISABLED)
        if not busy:
            self.gripper_picker.set(GRIPPERS[self._gripper_type].label)
        self._update_shape_controls()
        self.btn_apply_layout.config(state=state)
        self.btn_start_manual.config(state=tk.NORMAL if self._sim_ready and (
            not busy or self._manual_state == "paused") else tk.DISABLED)
        self.btn_end_manual.config(state=tk.NORMAL if self._manual_state in ("active", "paused") else tk.DISABLED)
        self._update_arm_state()

    def _update_arm_state(self):
        if not self._sim_ready:
            self.lbl_arm_state.config(text="Simulation unavailable", fg=self.colors["text_muted"])
            return
        status = "Working" if self._sim_busy else "Idle"
        color = self.colors["amber"] if self._sim_busy else self.colors["green"]
        self.lbl_arm_state.config(text=f"{self._arm_stance} · {status}", fg=color)
        for stance, button in self.stance_buttons.items():
            button.config(bg=self.colors["accent"] if stance == self._arm_stance else self.colors["card"])

    def _set_active_camera(self, preset: str):
        """Set camera preset and highlight active button."""
        if self._manual_state != "idle":
            return
        self.sim.send_command("SET_CAMERA", preset)
        for p, btn in getattr(self, "cam_preset_btns", {}).items():
            if p == preset:
                btn.config(bg=self.colors["accent"], fg="#ffffff")
            else:
                btn.config(bg=self.colors["sidebar"], fg=self.colors["text_muted"])

    def _on_vp_press(self, event):
        if self._manual_state == "active" and self.notebook.select() == str(self.tab_manual) and event.num == 1:
            if self._manual_pointer_captured:
                self.sim.clear_manual_aim()
                self.sim.send_command("MANUAL_GRIP")
            else:
                self.viewport_label.focus_set()
                self._manual_pointer_captured = True
                self.viewport_label.config(cursor="none")
                self._center_manual_pointer()
                self.lbl_status.config(text="Mouse aim active. Left-click to grab or release, Esc for the pointer.")
            return "break"
        if self._manual_state == "idle" and self._embedded_view and self._vp_drag is None:
            self._vp_drag = (event.num, event.x_root, event.y_root)
            self.viewport_label.config(cursor="fleur")

    def _on_vp_release(self, event):
        if self._vp_drag is not None and self._vp_drag[0] == event.num:
            self._end_vp_drag()

    def _on_vp_motion(self, event):
        if self._manual_pointer_captured:
            x = self.viewport_label.winfo_width() // 2
            y = self.viewport_label.winfo_height() // 2
            dx, dy = event.x - x, event.y - y
            if dx or dy:
                self.sim.aim_manually(dx, dy)
                self._center_manual_pointer()
            return "break"
        if self._vp_drag is None:
            return

        # Tk delivers the drag to this widget until the button is released.
        # Screen coordinates keep the delta consistent if the pane resizes.
        button, previous_x, previous_y = self._vp_drag
        dx, dy = event.x_root - previous_x, event.y_root - previous_y
        self._vp_drag = (button, event.x_root, event.y_root)
        if button == 1:
            self.sim.send_command("ORBIT_CAM", (-dx * 0.45, -dy * 0.35))
        else:
            self.sim.send_command("PAN_CAM", (-dx * 0.003, dy * 0.003))

    def _on_vp_hover(self, event):
        if self._manual_pointer_captured:
            return self._on_vp_motion(event)
        self._end_vp_drag()

    def _on_vp_resize(self, event):
        self.sim.set_viewport_size(event.width, event.height)
        if self._manual_pointer_captured:
            self._center_manual_pointer()

    def _on_vp_unmap(self, event):
        self._clear_manual_input(event)
        self._end_vp_drag()

    def _center_manual_pointer(self):
        self.viewport_label.event_generate("<Motion>", warp=True, when="tail",
                                           x=self.viewport_label.winfo_width() // 2,
                                           y=self.viewport_label.winfo_height() // 2)

    def _on_vp_zoom(self, event):
        if self._manual_state == "idle" and self._embedded_view:
            d_dist = -0.15 if event.delta > 0 else 0.15
            self.sim.send_command("ZOOM_CAM", d_dist)

    def _end_vp_drag(self):
        if self._vp_drag is not None:
            self._vp_drag = None
            self.viewport_label.config(cursor="arrow")

    def _toggle_view_mode(self):
        """Toggle between unified embedded 3D viewport and floating native GLFW window."""
        if self._manual_state == "idle":
            self.sim.send_command("TOGGLE_VIEW_MODE")

    def _on_view_mode_changed(self, is_embedded: bool):
        """Update UI styling when switching between embedded and pop-out view modes."""
        self._embedded_view = is_embedded
        self._end_vp_drag()
        if is_embedded:
            self.btn_view_mode.config(text="Pop out 3D", bg=self.colors["card"], fg=self.colors["text"])
            self.lbl_fps.config(text="Embedded view", bg=self.colors["sidebar"], fg=self.colors["text_muted"])
            self.viewport_label.config(text="Loading 3D view…")
            self._fps_count = 0
            self._fps_last_time = time.monotonic()
        else:
            self.btn_view_mode.config(text="Embed 3D", bg=self.colors["accent_bg"], fg=self.colors["accent_light"])
            self.lbl_fps.config(text="Separate window", bg=self.colors["accent_bg"], fg=self.colors["accent_light"])
            self.viewport_label.config(
                image="",
                text="MuJoCo is open in a separate window."
            )

    def _build_manual_tab(self):
        panel = tk.Frame(self.tab_manual, bg=self.colors["card"], padx=16, pady=14,
                         highlightbackground=self.colors["card_border"], highlightthickness=1)
        panel.pack(fill=tk.X, padx=10, pady=10)
        keys = (("Mouse", "Click the view, then move to aim"), ("Left-click / G", "Grab / release"),
                ("W / S", "Forward / back"), ("A / D", "Left / right"),
                ("Shift / Ctrl", "Up / down"), ("Esc", "Release the mouse"))
        for row, (key, action) in enumerate(keys):
            tk.Label(panel, text=key, font=("Consolas", 10, "bold"), bg=self.colors["sidebar"],
                     fg=self.colors["accent_light"], padx=8, pady=4).grid(row=row, column=0, sticky="ew", pady=2)
            tk.Label(panel, text=action, font=("Segoe UI", 9), bg=self.colors["card"],
                     fg=self.colors["text"], anchor="w").grid(row=row, column=1, sticky="w", padx=(10, 0))

        actions = tk.Frame(panel, bg=self.colors["card"])
        actions.grid(row=len(keys), column=0, columnspan=2, sticky="w", pady=(14, 0))
        self.btn_start_manual = tk.Button(
            actions, text="Control manually", command=self._on_start_manual_control, state=tk.DISABLED,
            font=("Segoe UI", 9, "bold"), bg=self.colors["accent"], fg="#ffffff", relief=tk.FLAT, padx=10, pady=6,
        )
        self.btn_start_manual.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_end_manual = tk.Button(
            actions, text="End controlling", command=self._on_end_manual_control, state=tk.DISABLED,
            font=("Segoe UI", 9, "bold"), bg=self.colors["red_bg"], fg=self.colors["red"], relief=tk.FLAT, padx=10, pady=6,
        )
        self.btn_end_manual.pack(side=tk.LEFT)

    def _on_start_manual_control(self):
        if not self._sim_ready or (self._sim_busy and self._manual_state != "paused"):
            return
        self._set_manual_state("starting")
        self.sim.send_command("START_MANUAL")

    def _on_end_manual_control(self):
        if self._manual_state in ("active", "paused"):
            self._set_manual_state("returning")
            self.lbl_status.config(text="Returning any held item and moving to Ready…")
            self.sim.end_manual_control()

    def _set_manual_state(self, state):
        self._clear_manual_input()
        self._end_vp_drag()
        self._manual_state = state
        if state == "idle":
            self.cam_bar.pack(fill=tk.X, pady=(0, 4), before=self.viewport_container)
            self.vp_title.config(text="3D workcell")
            self.btn_view_mode.config(state=tk.NORMAL)
        else:
            self.cam_bar.pack_forget()
            self.vp_title.config(text="Gripper camera")
            self.btn_view_mode.config(state=tk.DISABLED)
        if state == "active" and self.notebook.select() == str(self.tab_manual):
            self.viewport_label.focus_set()
        self._set_sim_busy(False)

    def _on_manual_key_press(self, event):
        key = event.keysym.lower()
        if key == "escape" and self._manual_pointer_captured:
            self._clear_manual_input()
            self.lbl_status.config(text="Mouse released. Click the gripper view to aim again.")
            return "break"
        if (self._manual_state != "active" or self.notebook.select() != str(self.tab_manual)
                or key not in {"w", "s", "a", "d", "shift_l", "shift_r", "control_l", "control_r", "g"}):
            return
        release = self._manual_key_releases.pop(key, None)
        if release is not None:
            self.root.after_cancel(release)
        if key not in self._manual_keys:
            self._manual_keys.add(key)
            if key == "g":
                self.sim.send_command("MANUAL_GRIP")
            else:
                self._send_manual_direction()
        return "break"

    def _on_manual_key_release(self, event):
        key = event.keysym.lower()
        if key in self._manual_keys and key not in self._manual_key_releases:
            # Tk auto-repeat can produce a release immediately followed by a press.
            self._manual_key_releases[key] = self.root.after_idle(self._release_manual_key, key)
            return "break"

    def _release_manual_key(self, key):
        self._manual_key_releases.pop(key, None)
        self._manual_keys.discard(key)
        self._send_manual_direction()

    def _send_manual_direction(self):
        keys = self._manual_keys
        self.sim.manual_direction = (
            ("w" in keys) - ("s" in keys),
            ("d" in keys) - ("a" in keys),
            bool(keys & {"shift_l", "shift_r"}) - bool(keys & {"control_l", "control_r"}),
        )

    def _clear_manual_keys(self, _event=None):
        self.sim.manual_direction = (0, 0, 0)
        self._manual_keys.clear()
        for release in self._manual_key_releases.values():
            self.root.after_cancel(release)
        self._manual_key_releases.clear()

    def _clear_manual_input(self, event=None):
        self._clear_manual_keys(event)
        self.sim.stop_manual_input()
        if self._manual_pointer_captured:
            self._manual_pointer_captured = False
            self.viewport_label.config(cursor="arrow")

    # -----------------------------------------------------------------------
    # TAB 1: Warehouse Game & Dispatch Catalog
    # -----------------------------------------------------------------------
    def _build_game_tab(self):
        """Construct the Interactive Box Selection & Warehouse Dispatch Game."""
        # Top HUD Dashboard: 4 High-Tech Industrial Metric Cards
        hud_frame = tk.Frame(self.tab_game, bg=self.colors["bg"])
        hud_frame.pack(fill=tk.X, padx=12, pady=(10, 6))

        # 1. Total Score Card
        card_score = tk.Frame(hud_frame, bg=self.colors["card"], padx=14, pady=10,
                              highlightbackground=self.colors["card_border"], highlightthickness=1)
        card_score.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        tk.Label(card_score, text="Fulfillment score", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_muted"]).pack(anchor=tk.W)
        self.lbl_score_val = tk.Label(card_score, text="0", font=("Segoe UI", 18, "bold"),
                                      bg=self.colors["card"], fg=self.colors["text"])
        self.lbl_score_val.pack(anchor=tk.W)
        self.lbl_combo_badge = tk.Label(card_score, text="Multiplier: 1x (Standard)", font=("Segoe UI", 8),
                                        bg=self.colors["card"], fg=self.colors["text_muted"])
        self.lbl_combo_badge.pack(anchor=tk.W)

        # 2. Completed Orders Card
        card_orders = tk.Frame(hud_frame, bg=self.colors["card"], padx=14, pady=10,
                               highlightbackground=self.colors["card_border"], highlightthickness=1)
        card_orders.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        tk.Label(card_orders, text="Orders dispatched", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_muted"]).pack(anchor=tk.W)
        self.lbl_orders_val = tk.Label(card_orders, text=f"0 / {len(self.current_layout.get('boxes', []))}", font=("Segoe UI", 18, "bold"),
                                       bg=self.colors["card"], fg=self.colors["text"])
        self.lbl_orders_val.pack(anchor=tk.W)
        self.order_pbar = ttk.Progressbar(card_orders, orient=tk.HORIZONTAL, length=120, mode="determinate")
        self.order_pbar["maximum"] = 6
        self.order_pbar["value"] = 0
        self.order_pbar.pack(anchor=tk.W, fill=tk.X, pady=(4, 0))

        # 3. Motion Quality Card
        card_motion = tk.Frame(hud_frame, bg=self.colors["card"], padx=14, pady=10,
                               highlightbackground=self.colors["card_border"], highlightthickness=1)
        card_motion.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        tk.Label(card_motion, text="Motion quality", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_muted"]).pack(anchor=tk.W)
        tk.Label(card_motion, text="A+ Minimum jerk", font=("Segoe UI", 11, "bold"),
                 bg=self.colors["card"], fg=self.colors["accent_light"]).pack(anchor=tk.W)
        tk.Label(card_motion, text="Quintic spline", font=("Segoe UI", 8),
                 bg=self.colors["card"], fg=self.colors["text_dim"]).pack(anchor=tk.W)

        # 4. Workcell Status Card
        card_status = tk.Frame(hud_frame, bg=self.colors["card"], padx=14, pady=10,
                               highlightbackground=self.colors["card_border"], highlightthickness=1)
        card_status.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
        tk.Label(card_status, text="Workcell status", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_muted"]).pack(anchor=tk.W)
        self.lbl_cell_status = tk.Label(card_status, text="Operational", font=("Segoe UI", 11, "bold"),
                                        bg=self.colors["card"], fg=self.colors["green"])
        self.lbl_cell_status.pack(anchor=tk.W)
        tk.Label(card_status, text=ARM_MODEL, font=("Segoe UI", 8),
                 bg=self.colors["card"], fg=self.colors["text_dim"]).pack(anchor=tk.W)

        # Center: Order Selection Catalog Cards
        catalog_header = tk.Frame(self.tab_game, bg=self.colors["bg"])
        catalog_header.pack(fill=tk.X, padx=14, pady=(10, 4))

        tk.Label(catalog_header, text="Customer orders",
                 font=("Segoe UI", 11, "bold"), bg=self.colors["bg"], fg=self.colors["text"]).pack(side=tk.LEFT)

        # Quick Actions
        actions_bar = tk.Frame(catalog_header, bg=self.colors["bg"])
        actions_bar.pack(side=tk.RIGHT)

        btn_all = tk.Button(actions_bar, text="Fulfill all orders", font=("Segoe UI", 9, "bold"),
                            bg=self.colors["accent"], fg="#ffffff", relief=tk.FLAT, padx=12, pady=4,
                            activebackground=self.colors["accent_hover"], activeforeground="#ffffff",
                            cursor="hand2", command=self._on_fulfill_all)
        btn_all.pack(side=tk.LEFT, padx=3)

        btn_rand = tk.Button(actions_bar, text="Pick random", font=("Segoe UI", 9),
                             bg=self.colors["card"], fg=self.colors["text"], relief=tk.FLAT, padx=10, pady=4,
                             activebackground=self.colors["card_border"], cursor="hand2", command=self._on_pick_random)
        btn_rand.pack(side=tk.LEFT, padx=3)

        btn_reset = tk.Button(actions_bar, text="Restock shelves", font=("Segoe UI", 9),
                              bg=self.colors["card"], fg=self.colors["text"], relief=tk.FLAT, padx=10, pady=4,
                              activebackground=self.colors["card_border"], cursor="hand2", command=self._on_restock_shelf)
        btn_reset.pack(side=tk.LEFT, padx=3)

        # Grid of Box Cards
        self.cards_container = tk.Frame(self.tab_game, bg=self.colors["bg"])
        self.cards_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # Event Activity Log at Bottom of Game Tab
        log_frame = tk.Frame(self.tab_game, bg=self.colors["card"], height=110, padx=12, pady=8,
                             highlightbackground=self.colors["card_border"], highlightthickness=1)
        log_frame.pack(fill=tk.X, padx=12, pady=(4, 8))

        log_head = tk.Frame(log_frame, bg=self.colors["card"])
        log_head.pack(fill=tk.X)

        tk.Label(log_head, text="Activity log", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_muted"]).pack(side=tk.LEFT)

        btn_clear_log = tk.Button(log_head, text="Clear Log", font=("Segoe UI", 7),
                                  bg=self.colors["sidebar"], fg=self.colors["text_dim"],
                                  relief=tk.FLAT, padx=6, pady=1, cursor="hand2", command=self._clear_log)
        btn_clear_log.pack(side=tk.RIGHT)

        self.txt_log = tk.Text(log_frame, height=4, bg=self.colors["inset"], fg=self.colors["text_muted"],
                               font=("Consolas", 8), relief=tk.FLAT, wrap=tk.WORD, padx=8, pady=5,
                               insertbackground=self.colors["text"], selectbackground=self.colors["accent"])
        self.txt_log.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self._log_event("RoboWarehouse Game Engine initialized.")

    def _clear_log(self):
        """Clear the console log."""
        if hasattr(self, "txt_log"):
            self.txt_log.delete("1.0", tk.END)

    def _render_box_cards(self, boxes: List[Dict]):
        """Render inventory cards and derive fulfillment progress from their status."""
        delivered = sum(bool(box.get("on_conveyor")) for box in boxes)
        suffix = " [ALL DELIVERED]" if boxes and delivered == len(boxes) else ""
        self.lbl_orders_val.config(text=f"{delivered} / {len(boxes)}{suffix}")
        for widget in self.cards_container.winfo_children():
            widget.destroy()
        self.box_widgets.clear()
        self.box_data = boxes
        self._update_shelf_objects(boxes)
        available = [box["sku"] for box in boxes if not box.get("on_conveyor") and not box.get("held")]
        self.manual_box_picker.config(values=available)
        if self.manual_box_picker.get() not in available:
            self.manual_box_picker.set(available[0] if available else "")
        can_align = self._sim_ready and not self._sim_busy and bool(available)
        self.btn_align_box.config(state=tk.NORMAL if can_align else tk.DISABLED)

        # 3 columns, 2 rows
        for idx, box in enumerate(boxes):
            row = idx // 3
            col = idx % 3

            card = tk.Frame(self.cards_container, bg=self.colors["card"], padx=14, pady=12,
                            highlightbackground=self.colors["card_border"], highlightthickness=1)
            card.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")
            self.cards_container.grid_columnconfigure(col, weight=1)
            self.cards_container.grid_rowconfigure(row, weight=1)

            # Top SKU badge and category pill
            top_bar = tk.Frame(card, bg=self.colors["card"])
            top_bar.pack(fill=tk.X)

            cat_info = [
                ("Electronics", self.colors["accent_light"], self.colors["accent_bg"]),
                ("Precision tools", self.colors["green"], self.colors["green_bg"]),
                ("Pack & fasteners", self.colors["amber"], self.colors["amber_bg"]),
            ]
            cat_tag, cat_color, cat_bg = cat_info[box.get("category", 0) % len(cat_info)]

            lbl_cat = tk.Label(top_bar, text=f" {cat_tag} ", font=("Segoe UI", 7, "bold"),
                               bg=cat_bg, fg=cat_color, padx=3, pady=1)
            lbl_cat.pack(side=tk.LEFT)

            # Status badge
            if box.get("on_conveyor"):
                status_text = "DISPATCHED"
                status_bg = self.colors["green_bg"]
                status_fg = self.colors["green"]
                btn_state = tk.DISABLED
                btn_text = "Delivered to outfeed"
                btn_bg = self.colors["sidebar"]
                btn_fg = self.colors["text_dim"]
            elif box.get("held"):
                status_text = "IN GRIPPER"
                status_bg = self.colors["amber_bg"]
                status_fg = self.colors["amber"]
                btn_state = tk.NORMAL
                btn_text = "Place on conveyor"
                btn_bg = self.colors["accent"]
                btn_fg = "#ffffff"
            elif box.get("on_ground"):
                status_text = "FLOOR RETRIEVAL"
                status_bg = self.colors["amber_bg"]
                status_fg = self.colors["amber"]
                btn_state = tk.NORMAL
                btn_text = "Retrieve from floor"
                btn_bg = self.colors["amber"]
                btn_fg = self.colors["inset"]
            else:
                status_text = "ON SHELF"
                status_bg = self.colors["sidebar"]
                status_fg = self.colors["text_muted"]
                btn_state = tk.NORMAL
                btn_text = "Pick & dispatch"
                btn_bg = self.colors["accent"]
                btn_fg = "#ffffff"

            badge = tk.Label(top_bar, text=status_text.capitalize(), font=("Segoe UI", 8),
                             bg=status_bg, fg=status_fg, padx=4, pady=1)
            badge.pack(side=tk.RIGHT)

            # SKU and Box Name
            name_frame = tk.Frame(card, bg=self.colors["card"])
            name_frame.pack(fill=tk.X, pady=(8, 2))

            sku_lbl = tk.Label(name_frame, text=box["sku"], font=("Consolas", 10, "bold"),
                               bg=self.colors["card"], fg=self.colors["accent_light"])
            sku_lbl.pack(side=tk.LEFT)

            name_lbl = tk.Label(card, text=box["name"], font=("Segoe UI", 10, "bold"),
                                bg=self.colors["card"], fg=self.colors["text"], anchor=tk.W)
            name_lbl.pack(fill=tk.X, pady=(2, 4))

            # Coordinates / Storage Bay
            pos = box.get("position", [0, 0, 0])
            loc_label = {"DISPATCHED": "Conveyor belt", "IN GRIPPER": "Gripper",
                         "FLOOR RETRIEVAL": "Floor", "ON SHELF": "Shelf rack"}[status_text]
            loc_text = f"{loc_label} · ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m"
            loc_lbl = tk.Label(card, text=loc_text, font=("Segoe UI", 8),
                               bg=self.colors["card"], fg=self.colors["text_muted"], anchor=tk.W)
            loc_lbl.pack(fill=tk.X, pady=(0, 8))

            # Pick Button
            btn_pick = tk.Button(card, text=btn_text, font=("Segoe UI", 9, "bold"),
                                 bg=btn_bg, fg=btn_fg, relief=tk.FLAT, pady=6,
                                 activebackground="#F4D19F" if box.get("on_ground") else self.colors["accent_hover"],
                                 activeforeground=btn_fg,
                                 cursor="hand2" if btn_state == tk.NORMAL else "arrow",
                                 state=btn_state,
                                 command=lambda b_id=box["body_id"]: self._on_pick_box(b_id))
            btn_pick.pack(fill=tk.X)

            self.box_widgets[box["body_id"]] = {
                "badge": badge,
                "btn": btn_pick,
                "card": card
            }

    def _map_boxes_to_shelves(self):
        """Associate each box with the closest shelf rack and store relative offset."""
        self.box_shelf_map.clear()
        self.box_shelf_offsets.clear()
        shelves = self.current_layout.get("shelves", [])
        if not shelves:
            return
        for box in self.current_layout.get("boxes", []):
            sku = box.get("sku", "")
            bpos = box.get("spawn_position", [0, 0, 0])
            best_idx = 0
            best_dist = float("inf")
            for idx, s in enumerate(shelves):
                spos = s.get("position", [0, 0, 0])
                d = math.hypot(bpos[0] - spos[0], bpos[1] - spos[1])
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            self.box_shelf_map[sku] = best_idx
            spos = shelves[best_idx].get("position", [0, 0, 0])
            self.box_shelf_offsets[sku] = (round(bpos[0] - spos[0], 3), round(bpos[1] - spos[1], 3))

    # -----------------------------------------------------------------------
    # TAB 2: Interactive 2D Workcell Builder (Place Anywhere)
    # -----------------------------------------------------------------------
    def _build_builder_tab(self):
        """Construct the Interactive 2D drag-and-drop factory floor layout editor."""
        left_panel = tk.Frame(self.tab_builder, bg=self.colors["sidebar"], width=330, padx=14, pady=8)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 6), pady=10)

        # Header Title
        tk.Label(left_panel, text="Workcell layout", font=("Segoe UI", 11, "bold"),
                 bg=self.colors["sidebar"], fg=self.colors["text"]).pack(anchor=tk.W, pady=(0, 2))

        tk.Label(left_panel,
                 text="Drag elements on the floorplan to reposition them and check the arm's nominal reach.",
                 font=("Segoe UI", 8), bg=self.colors["sidebar"], fg=self.colors["text_muted"],
                 wraplength=290, justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 8))

        # Presets Card
        preset_card = tk.Frame(left_panel, bg=self.colors["card"], padx=8, pady=6,
                               highlightbackground=self.colors["card_border"], highlightthickness=1)
        preset_card.pack(fill=tk.X, pady=(0, 8))

        tk.Label(preset_card, text="Layout presets", font=("Segoe UI", 8, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_dim"]).pack(anchor=tk.W, pady=(0, 4))

        preset_box = tk.Frame(preset_card, bg=self.colors["card"])
        preset_box.pack(fill=tk.X)

        btn_p1 = tk.Button(preset_box, text="Standard Cell", font=("Segoe UI", 8, "bold"),
                           bg=self.colors["sidebar"], fg=self.colors["text"], relief=tk.FLAT, padx=7, pady=4,
                           activebackground=self.colors["accent"], activeforeground="#ffffff",
                           cursor="hand2", command=lambda: self._apply_preset("standard"))
        btn_p1.pack(side=tk.LEFT, padx=2)

        btn_p2 = tk.Button(preset_box, text="90° L-Cell", font=("Segoe UI", 8, "bold"),
                           bg=self.colors["sidebar"], fg=self.colors["text"], relief=tk.FLAT, padx=7, pady=4,
                           activebackground=self.colors["accent"], activeforeground="#ffffff",
                           cursor="hand2", command=lambda: self._apply_preset("side_conveyor"))
        btn_p2.pack(side=tk.LEFT, padx=2)

        btn_p3 = tk.Button(preset_box, text="Compact Cell", font=("Segoe UI", 8, "bold"),
                           bg=self.colors["sidebar"], fg=self.colors["text"], relief=tk.FLAT, padx=7, pady=4,
                           activebackground=self.colors["accent"], activeforeground="#ffffff",
                           cursor="hand2", command=lambda: self._apply_preset("compact"))
        btn_p3.pack(side=tk.LEFT, padx=2)

        # Coordinate adjustments container
        sliders_box = tk.Frame(left_panel, bg=self.colors["sidebar"])
        sliders_box.pack(fill=tk.X, pady=(0, 6))

        # Robot Arm Base X, Y
        tk.Label(sliders_box, text="Arm base (X, Y)", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["sidebar"], fg=self.colors["text"]).pack(anchor=tk.W, pady=(3, 1))

        arm_pos = self.current_layout.get("arm", {}).get("base_position", [0.70, 0.0, 0.0])
        self.slider_arm_x = self._create_slider(sliders_box, "Arm Base X", 0.1, 1.3, arm_pos[0], self._on_slider_change)
        self.slider_arm_y = self._create_slider(sliders_box, "Arm Base Y", -0.7, 0.7, arm_pos[1], self._on_slider_change)

        # Conveyor Belt X, Y
        tk.Label(sliders_box, text="Outfeed conveyor (X, Y)", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["sidebar"], fg=self.colors["text"]).pack(anchor=tk.W, pady=(5, 1))

        conv_pos = self.current_layout.get("conveyor", {}).get("position", [1.05, 0.0, 0.22])
        self.slider_conv_x = self._create_slider(sliders_box, "Conveyor X", 0.3, 1.6, conv_pos[0], self._on_slider_change)
        self.slider_conv_y = self._create_slider(sliders_box, "Conveyor Y", -0.8, 0.8, conv_pos[1], self._on_slider_change)

        # Shelf Controls
        tk.Label(sliders_box, text="Storage racks (X, Y)", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["sidebar"], fg=self.colors["text"]).pack(anchor=tk.W, pady=(5, 1))

        shelves = self.current_layout.get("shelves", [])
        s0_pos = shelves[0]["position"] if len(shelves) > 0 else [0.30, -0.30, 0.30]
        s1_pos = shelves[1]["position"] if len(shelves) > 1 else [0.30, 0.30, 0.30]

        self.slider_s0_x = self._create_slider(sliders_box, "Rack 1 X", 0.1, 1.3, s0_pos[0], self._on_slider_change)
        self.slider_s0_y = self._create_slider(sliders_box, "Rack 1 Y", -0.8, 0.8, s0_pos[1], self._on_slider_change)

        self.slider_s1_x = self._create_slider(sliders_box, "Rack 2 X", 0.1, 1.3, s1_pos[0], self._on_slider_change)
        self.slider_s1_y = self._create_slider(sliders_box, "Rack 2 Y", -0.8, 0.8, s1_pos[1], self._on_slider_change)

        # Selected Entity Inspector Card
        inspect_card = tk.Frame(left_panel, bg=self.colors["card"], padx=10, pady=8,
                                highlightbackground=self.colors["card_border"], highlightthickness=1)
        inspect_card.pack(fill=tk.X, pady=(4, 6))

        tk.Label(inspect_card, text="Selected element", font=("Segoe UI", 8, "bold"),
                 bg=self.colors["card"], fg=self.colors["text_muted"]).pack(anchor=tk.W)

        self.lbl_inspect_title = tk.Label(inspect_card, text=ARM_MODEL,
                                          font=("Segoe UI", 9, "bold"), bg=self.colors["card"], fg=self.colors["text"])
        self.lbl_inspect_title.pack(anchor=tk.W, pady=(2, 0))

        self.lbl_inspect_pos = tk.Label(inspect_card, text="Coordinates: [0.70m, 0.00m]",
                                        font=("Consolas", 8), bg=self.colors["card"], fg=self.colors["text_muted"])
        self.lbl_inspect_pos.pack(anchor=tk.W)

        self.lbl_inspect_reach = tk.Label(inspect_card, text="Working Reach: Center Base [0.00m]",
                                          font=("Segoe UI", 8), bg=self.colors["card"], fg=self.colors["green"])
        self.lbl_inspect_reach.pack(anchor=tk.W, pady=(1, 4))

        # Precision Nudge Buttons
        nudge_row = tk.Frame(inspect_card, bg=self.colors["card"])
        nudge_row.pack(fill=tk.X, pady=2)
        tk.Label(nudge_row, text="Nudge (20mm):", font=("Segoe UI", 7, "bold"), bg=self.colors["card"], fg=self.colors["text_dim"]).pack(side=tk.LEFT, padx=(0, 4))
        for label, dx, dy in [("◀ -X", -0.02, 0), ("▶ +X", 0.02, 0), ("▼ -Y", 0, -0.02), ("▲ +Y", 0, 0.02)]:
            btn = tk.Button(nudge_row, text=label, font=("Consolas", 7, "bold"), bg=self.colors["sidebar"], fg=self.colors["text"],
                            relief=tk.FLAT, padx=5, pady=2, activebackground=self.colors["accent"], cursor="hand2",
                            command=lambda x=dx, y=dy: self._nudge_selected(x, y))
            btn.pack(side=tk.LEFT, padx=1)

        # Action Buttons: Apply & Save
        self.btn_apply_layout = tk.Button(
            left_panel, text="Apply layout to 3D simulation", font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"], fg="#ffffff", relief=tk.FLAT, pady=7, state=tk.DISABLED,
            activebackground=self.colors["accent_hover"], cursor="hand2", command=self._apply_layout_to_sim,
        )
        self.btn_apply_layout.pack(fill=tk.X, pady=(4, 2))

        self.btn_save_layout = tk.Button(left_panel, text="Save to layout.json", font=("Segoe UI", 8, "bold"),
                             bg=self.colors["card"], fg=self.colors["text"], relief=tk.FLAT, pady=5,
                             highlightbackground=self.colors["card_border"], highlightthickness=1,
                             activebackground=self.colors["card_hover"], cursor="hand2", command=self._save_layout_to_disk)
        self.btn_save_layout.pack(fill=tk.X, pady=2)

        # Canvas on the Right
        canvas_frame = tk.Frame(self.tab_builder, bg=self.colors["card"],
                                highlightbackground=self.colors["card_border"], highlightthickness=1)
        canvas_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 10), pady=10)

        # Canvas Header
        c_head = tk.Frame(canvas_frame, bg=self.colors["card"], padx=12, pady=7)
        c_head.pack(fill=tk.X)
        tk.Label(c_head, text="Floor plan",
                 font=("Segoe UI", 9, "bold"), bg=self.colors["card"], fg=self.colors["text"]).pack(side=tk.LEFT)
        tk.Label(c_head, text="220 px/m",
                 font=("Consolas", 8), bg=self.colors["card"], fg=self.colors["text_dim"]).pack(side=tk.LEFT, padx=10)

        self.lbl_reach_status = tk.Label(c_head, text="● 100% KINEMATICALLY REACHABLE",
                                         font=("Segoe UI", 9, "bold"), bg=self.colors["card"], fg=self.colors["green"])
        self.lbl_reach_status.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(canvas_frame, bg=self.colors["inset"], highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Canvas Mouse Bindings for Drag & Drop
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Motion>", self._on_canvas_hover)
        self.canvas.bind("<Configure>", lambda e: self._draw_canvas())

        self._draw_canvas()
        self._update_inspector()

    def _create_slider(self, parent, label_text, from_val, to_val, init_val, callback):
        """Helper to create labeled slider with live telemetry coordinate readout."""
        f = tk.Frame(parent, bg=self.colors["sidebar"])
        f.pack(fill=tk.X)

        hdr = tk.Frame(f, bg=self.colors["sidebar"])
        hdr.pack(fill=tk.X)
        lbl_title = tk.Label(hdr, text=label_text, font=("Segoe UI", 8),
                             bg=self.colors["sidebar"], fg=self.colors["text_muted"])
        lbl_title.pack(side=tk.LEFT)

        lbl_val = tk.Label(hdr, text=f"{init_val:.2f} m", font=("Consolas", 8, "bold"),
                           bg=self.colors["sidebar"], fg=self.colors["accent_light"])
        lbl_val.pack(side=tk.RIGHT)

        def _on_move(v):
            lbl_val.config(text=f"{float(v):.2f} m")
            callback()

        scale = tk.Scale(f, from_=from_val, to=to_val, resolution=0.02, orient=tk.HORIZONTAL,
                         bg=self.colors["card_hover"], fg=self.colors["text"],
                         troughcolor=self.colors["inset"], highlightthickness=0,
                         activebackground=self.colors["accent_light"], bd=0,
                         sliderrelief=tk.FLAT, sliderlength=14, width=9,
                         showvalue=0, command=_on_move)
        scale.set(init_val)
        scale.pack(fill=tk.X, pady=(0, 2))
        return scale

    def _sync_sliders_from_layout(self):
        """Synchronize UI slider positions with current layout values without triggering loops."""
        self._is_updating_sliders = True
        try:
            arm_pos = self.current_layout.get("arm", {}).get("base_position", [0.70, 0.0, 0.0])
            self.slider_arm_x.set(arm_pos[0])
            self.slider_arm_y.set(arm_pos[1])
            conv_pos = self.current_layout.get("conveyor", {}).get("position", [1.05, 0.0, 0.22])
            self.slider_conv_x.set(conv_pos[0])
            self.slider_conv_y.set(conv_pos[1])

            shelves = self.current_layout.get("shelves", [])
            if len(shelves) > 0 and hasattr(self, "slider_s0_x"):
                self.slider_s0_x.set(shelves[0]["position"][0])
                self.slider_s0_y.set(shelves[0]["position"][1])
            if len(shelves) > 1 and hasattr(self, "slider_s1_x"):
                self.slider_s1_x.set(shelves[1]["position"][0])
                self.slider_s1_y.set(shelves[1]["position"][1])
        finally:
            self._is_updating_sliders = False

    def _on_slider_change(self):
        """Update layout when sliders are moved manually."""
        if self._is_updating_sliders:
            return

        self.current_layout["arm"]["base_position"][0] = float(self.slider_arm_x.get())
        self.current_layout["arm"]["base_position"][1] = float(self.slider_arm_y.get())
        self.current_layout["conveyor"]["position"][0] = float(self.slider_conv_x.get())
        self.current_layout["conveyor"]["position"][1] = float(self.slider_conv_y.get())

        shelves = self.current_layout.get("shelves", [])
        if len(shelves) > 0 and hasattr(self, "slider_s0_x"):
            new_x = float(self.slider_s0_x.get())
            new_y = float(self.slider_s0_y.get())
            shelves[0]["position"][0] = new_x
            shelves[0]["position"][1] = new_y
            for box in self.current_layout.get("boxes", []):
                sku = box["sku"]
                if self.box_shelf_map.get(sku) == 0:
                    off_x, off_y = self.box_shelf_offsets.get(sku, (0.09, 0.0))
                    box["spawn_position"][0] = round(new_x + off_x, 3)
                    box["spawn_position"][1] = round(new_y + off_y, 3)

        if len(shelves) > 1 and hasattr(self, "slider_s1_x"):
            new_x = float(self.slider_s1_x.get())
            new_y = float(self.slider_s1_y.get())
            shelves[1]["position"][0] = new_x
            shelves[1]["position"][1] = new_y
            for box in self.current_layout.get("boxes", []):
                sku = box["sku"]
                if self.box_shelf_map.get(sku) == 1:
                    off_x, off_y = self.box_shelf_offsets.get(sku, (0.09, 0.0))
                    box["spawn_position"][0] = round(new_x + off_x, 3)
                    box["spawn_position"][1] = round(new_y + off_y, 3)

        self._update_inspector()
        self._draw_canvas()

    def _update_inspector(self):
        """Update the selected object inspector panel with live metadata."""
        if not hasattr(self, "lbl_inspect_title"):
            return

        arm_base = self.current_layout.get("arm", {}).get("base_position", [0.70, 0.0, 0.0])
        sel = self.selected_item or "arm"

        if sel == "arm":
            self.lbl_inspect_title.config(text=ARM_MODEL)
            self.lbl_inspect_pos.config(text=f"Base Coordinates: [{arm_base[0]:.2f}m, {arm_base[1]:.2f}m]")
            self.lbl_inspect_reach.config(text="Status: Active Robot Center [0.00m]", fg=self.colors["green"])

        elif sel == "conveyor":
            pos = self.current_layout.get("conveyor", {}).get("position", [1.05, 0.0, 0.22])
            dist = math.hypot(pos[0] - arm_base[0], pos[1] - arm_base[1])
            is_ok = 0.22 <= dist <= 0.855
            self.lbl_inspect_title.config(text="Motorized Outfeed Conveyor")
            self.lbl_inspect_pos.config(text=f"Center Coordinates: [{pos[0]:.2f}m, {pos[1]:.2f}m]")
            status_text = f"Reach Distance: {dist:.2f}m ({'REACHABLE' if is_ok else 'OUT OF REACH'})"
            self.lbl_inspect_reach.config(text=status_text, fg=self.colors["green"] if is_ok else self.colors["red"])

        elif sel.startswith("shelf_"):
            idx = int(sel.split("_")[1])
            shelves = self.current_layout.get("shelves", [])
            if idx < len(shelves):
                s = shelves[idx]
                pos = s.get("position", [0.30, 0.0, 0.30])
                dist = math.hypot(pos[0] - arm_base[0], pos[1] - arm_base[1])
                is_ok = 0.22 <= dist <= 0.855
                self.lbl_inspect_title.config(text=f"{s.get('name', 'Industrial Shelf Rack')}")
                self.lbl_inspect_pos.config(text=f"Rack Coordinates: [{pos[0]:.2f}m, {pos[1]:.2f}m]")
                status_text = f"Reach Distance: {dist:.2f}m ({'REACHABLE' if is_ok else 'OUT OF REACH'})"
                self.lbl_inspect_reach.config(text=status_text, fg=self.colors["green"] if is_ok else self.colors["red"])

        elif sel.startswith("box_"):
            sku = sel[4:]
            box_found = None
            for b in self.current_layout.get("boxes", []):
                if b["sku"] == sku:
                    box_found = b
                    break
            if box_found:
                pos = box_found.get("spawn_position", [0, 0, 0])
                dist = math.hypot(pos[0] - arm_base[0], pos[1] - arm_base[1])
                is_ok = 0.22 <= dist <= 0.855
                self.lbl_inspect_title.config(text=f"Box {sku}: {box_found.get('name', '')}")
                self.lbl_inspect_pos.config(text=f"Shelf Position: [{pos[0]:.2f}m, {pos[1]:.2f}m, {pos[2]:.2f}m]")
                status_text = f"Reach Distance: {dist:.2f}m ({'REACHABLE' if is_ok else 'OUT OF REACH'})"
                self.lbl_inspect_reach.config(text=status_text, fg=self.colors["green"] if is_ok else self.colors["red"])

    def _nudge_selected(self, dx: float, dy: float):
        """Precision nudge selected object by small delta in meters."""
        sel = self.selected_item or "arm"
        if sel == "arm":
            pos = self.current_layout["arm"]["base_position"]
            pos[0] = round(max(0.1, min(1.3, pos[0] + dx)), 3)
            pos[1] = round(max(-0.7, min(0.7, pos[1] + dy)), 3)
        elif sel == "conveyor":
            pos = self.current_layout["conveyor"]["position"]
            pos[0] = round(max(0.3, min(1.6, pos[0] + dx)), 3)
            pos[1] = round(max(-0.8, min(0.8, pos[1] + dy)), 3)
        elif sel.startswith("shelf_"):
            idx = int(sel.split("_")[1])
            shelves = self.current_layout.get("shelves", [])
            if idx < len(shelves):
                spos = shelves[idx]["position"]
                spos[0] = round(max(0.1, min(1.3, spos[0] + dx)), 3)
                spos[1] = round(max(-0.8, min(0.8, spos[1] + dy)), 3)
                for box in self.current_layout.get("boxes", []):
                    sku = box["sku"]
                    if self.box_shelf_map.get(sku) == idx:
                        off_x, off_y = self.box_shelf_offsets.get(sku, (0.09, 0.0))
                        box["spawn_position"][0] = round(spos[0] + off_x, 3)
                        box["spawn_position"][1] = round(spos[1] + off_y, 3)
        elif sel.startswith("box_"):
            sku = sel[4:]
            for box in self.current_layout.get("boxes", []):
                if box["sku"] == sku:
                    box["spawn_position"][0] = round(box["spawn_position"][0] + dx, 3)
                    box["spawn_position"][1] = round(box["spawn_position"][1] + dy, 3)
                    shelf_idx = self.box_shelf_map.get(sku, 0)
                    if shelf_idx < len(self.current_layout.get("shelves", [])):
                        spos = self.current_layout["shelves"][shelf_idx]["position"]
                        self.box_shelf_offsets[sku] = (round(box["spawn_position"][0] - spos[0], 3),
                                                      round(box["spawn_position"][1] - spos[1], 3))
                    break

        self._sync_sliders_from_layout()
        self._update_inspector()
        self._draw_canvas()

    def _draw_canvas(self):
        """Redraw the 2D factory floor with CAD-grade blueprint grid, reach envelopes, and placed assets."""
        self.canvas.delete("all")
        w = self.canvas.winfo_width() or 600
        h = self.canvas.winfo_height() or 480

        cx = w // 2 - 30
        cy = h // 2
        self.canvas_origin_x = cx
        self.canvas_origin_y = cy

        # 1. High-Precision CAD Blueprint Grid
        # Minor Grid: every 0.1m (approx 22px)
        step_minor = int(0.1 * self.canvas_scale)
        if step_minor > 10:
            for x in range(cx % step_minor, w, step_minor):
                self.canvas.create_line(x, 0, x, h, fill=self.colors["grid"], width=1)
            for y in range(cy % step_minor, h, step_minor):
                self.canvas.create_line(0, y, w, y, fill=self.colors["grid"], width=1)

        # Major Grid: every 0.5m (110px) with metric coordinate readouts
        step_major = int(0.5 * self.canvas_scale)
        for x in range(cx % step_major, w, step_major):
            self.canvas.create_line(x, 0, x, h, fill=self.colors["grid_primary"], width=1)
            m_val = (x - cx) / self.canvas_scale
            if abs(m_val) > 0.05:
                self.canvas.create_text(x, h - 10, text=f"{m_val:+.1f}m", fill="#475569", font=("Consolas", 7))

        for y in range(cy % step_major, h, step_major):
            self.canvas.create_line(0, y, w, y, fill=self.colors["grid_primary"], width=1)
            m_val = (cy - y) / self.canvas_scale
            if abs(m_val) > 0.05:
                self.canvas.create_text(18, y, text=f"{m_val:+.1f}m", fill="#475569", font=("Consolas", 7))

        # Coordinate Axes Origin (World 0, 0)
        self.canvas.create_line(cx - 24, cy, cx + 24, cy, fill="#3b82f6", width=2)
        self.canvas.create_line(cx, cy - 24, cx, cy + 24, fill="#3b82f6", width=2)
        self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill="#38bdf8", outline="")
        self.canvas.create_text(cx + 12, cy - 12, text="(0.0, 0.0)m", fill="#64748b", font=("Consolas", 8, "bold"))

        # Helper coordinate conversion (Cartesian meters -> Canvas pixels)
        def to_canvas(wx, wy):
            return cx + wx * self.canvas_scale, cy - wy * self.canvas_scale

        # Get positions from layout
        arm_base = self.current_layout.get("arm", {}).get("base_position", [0.70, 0.0, 0.0])
        conv = self.current_layout.get("conveyor", {})
        conv_pos = conv.get("position", [1.05, 0.0, 0.22])
        conv_len = conv.get("length", 1.30)
        conv_wid = conv.get("width", 0.24)
        shelves = self.current_layout.get("shelves", [])
        boxes = self.current_layout.get("boxes", [])

        ax, ay = to_canvas(arm_base[0], arm_base[1])

        # 2. Multi-Tier Franka Kinematic Reach Envelopes
        # Outer Max Reach Circle (855mm max envelope)
        r_max = 0.855 * self.canvas_scale
        self.canvas.create_oval(ax - r_max, ay - r_max, ax + r_max, ay + r_max,
                                outline="#38bdf8", width=2, dash=(6, 4))
        self.canvas.create_text(ax, ay - r_max - 8, text="MAX REACH: 855mm",
                                fill="#38bdf8", font=("Consolas", 7, "bold"))

        # High-Dexterity Sweet Zone (650mm)
        r_sweet = 0.650 * self.canvas_scale
        self.canvas.create_oval(ax - r_sweet, ay - r_sweet, ax + r_sweet, ay + r_sweet,
                                outline="#1e40af", width=1, dash=(3, 3))

        # Inner Singularity Deadzone Circle (220mm)
        r_min = 0.220 * self.canvas_scale
        self.canvas.create_oval(ax - r_min, ay - r_min, ax + r_min, ay + r_min,
                                outline="#ef4444", width=1, dash=(4, 4))
        self.canvas.create_text(ax, ay + r_min + 8, text="DEADZONE: 220mm",
                                fill="#ef4444", font=("Consolas", 7, "bold"))

        # 3. Conveyor Belt
        conv_x, conv_y = to_canvas(conv_pos[0], conv_pos[1])
        c_hw = (conv_wid / 2.0) * self.canvas_scale
        c_hl = (conv_len / 2.0) * self.canvas_scale

        conv_dist = math.hypot(conv_pos[0] - arm_base[0], conv_pos[1] - arm_base[1])
        conv_valid = 0.22 <= conv_dist <= 0.855
        conv_color = "#1a2232" if conv_valid else "#3b1515"

        is_conv_selected = (self.selected_item == "conveyor")
        conv_border = "#f59e0b" if is_conv_selected else ("#10b981" if conv_valid else "#ef4444")
        conv_b_width = 3 if is_conv_selected else 2

        self.canvas.create_rectangle(conv_x - c_hw, conv_y - c_hl, conv_x + c_hw, conv_y + c_hl,
                                     fill=conv_color, outline=conv_border, width=conv_b_width,
                                     tags=("draggable", "conveyor"))

        # Conveyor roller details
        for step_r in range(int(conv_y - c_hl + 15), int(conv_y + c_hl), 24):
            self.canvas.create_line(conv_x - c_hw + 3, step_r, conv_x + c_hw - 3, step_r,
                                    fill="#334155", width=1, tags=("draggable", "conveyor"))

        # Directional feed chevrons
        for arrow_y in [conv_y - c_hl / 2, conv_y, conv_y + c_hl / 2]:
            self.canvas.create_line(conv_x - 6, arrow_y + 4, conv_x, arrow_y - 4, fill="#64748b", width=2,
                                    tags=("draggable", "conveyor"))
            self.canvas.create_line(conv_x + 6, arrow_y + 4, conv_x, arrow_y - 4, fill="#64748b", width=2,
                                    tags=("draggable", "conveyor"))

        self.canvas.create_text(conv_x, conv_y - 12, text="OUTFEED CONVEYOR",
                                fill="#ffffff", font=("Segoe UI", 8, "bold"), justify=tk.CENTER,
                                tags=("draggable", "conveyor"))
        self.canvas.create_text(conv_x, conv_y + 8, text=f"[{conv_pos[0]:.2f}m, {conv_pos[1]:.2f}m]",
                                fill="#94a3b8", font=("Consolas", 7), justify=tk.CENTER,
                                tags=("draggable", "conveyor"))

        # 4. Storage Rack Shelves
        for idx, shelf in enumerate(shelves):
            spos = shelf.get("position", [0.30, 0.0, 0.30])
            sx, sy = to_canvas(spos[0], spos[1])
            sw = 0.34 * self.canvas_scale
            sh = 0.44 * self.canvas_scale

            s_dist = math.hypot(spos[0] - arm_base[0], spos[1] - arm_base[1])
            s_valid = (0.22 <= s_dist <= 0.855)
            s_color = "#141b27" if s_valid else "#3b1515"

            is_shelf_selected = (self.selected_item == f"shelf_{idx}")
            s_border = "#f59e0b" if is_shelf_selected else ("#475569" if s_valid else "#ef4444")
            s_b_width = 3 if is_shelf_selected else 2

            self.canvas.create_rectangle(sx - sw / 2, sy - sh / 2, sx + sw / 2, sy + sh / 2,
                                         fill=s_color, outline=s_border, width=s_b_width,
                                         tags=("draggable", f"shelf_{idx}"))

            # Shelf upright column corner markers
            for ox in [-sw / 2 + 4, sw / 2 - 4]:
                for oy in [-sh / 2 + 4, sh / 2 - 4]:
                    self.canvas.create_rectangle(sx + ox - 3, sy + oy - 3, sx + ox + 3, sy + oy + 3,
                                                 fill="#38bdf8", outline="", tags=("draggable", f"shelf_{idx}"))

            # Shelf cantilever pick lip (amber indicator on pick-facing edge)
            lip_x = sx + sw / 2 - 2 if spos[0] < arm_base[0] else sx - sw / 2 + 2
            self.canvas.create_line(lip_x, sy - sh / 2 + 4, lip_x, sy + sh / 2 - 4,
                                    fill="#f59e0b", width=3, tags=("draggable", f"shelf_{idx}"))

            self.canvas.create_text(sx, sy - sh / 2 + 12, text=shelf.get("name", f"Rack {idx+1}").upper(),
                                    fill="#cbd5e1", font=("Segoe UI", 8, "bold"), tags=("draggable", f"shelf_{idx}"))
            self.canvas.create_text(sx, sy + sh / 2 - 10, text=f"[{spos[0]:.2f}m, {spos[1]:.2f}m]",
                                    fill="#64748b", font=("Consolas", 7), tags=("draggable", f"shelf_{idx}"))

        # 5. Inventory Boxes on Shelves
        for box in boxes:
            sku = box.get("sku", "")
            bpos = box.get("spawn_position", [0, 0, 0])
            bx, by = to_canvas(bpos[0], bpos[1])
            b_r = 9
            cat_colors = ["#38bdf8", "#34d399", "#f472b6"]
            b_color = cat_colors[box.get("category", 0) % 3]

            is_box_selected = (self.selected_item == f"box_{sku}")
            b_border = "#f59e0b" if is_box_selected else "#ffffff"
            b_border_w = 2 if is_box_selected else 1

            self.canvas.create_rectangle(bx - b_r, by - b_r, bx + b_r, by + b_r,
                                         fill=b_color, outline=b_border, width=b_border_w,
                                         tags=("draggable", f"box_{sku}"))
            short_sku = sku.split("-")[-1] if "-" in sku else sku[-3:]
            self.canvas.create_text(bx, by, text=short_sku, fill="#0b0e14", font=("Consolas", 7, "bold"),
                                    tags=("draggable", f"box_{sku}"))

        # 6. Franka Robot Arm Base
        is_arm_selected = (self.selected_item == "arm")
        arm_border = "#f59e0b" if is_arm_selected else "#60a5fa"
        arm_border_w = 3 if is_arm_selected else 2

        # Outer pedestal flange
        self.canvas.create_oval(ax - 24, ay - 24, ax + 24, ay + 24,
                                fill="#1e3a8a", outline=arm_border, width=arm_border_w, tags=("draggable", "arm"))
        # Inner rotor hub
        self.canvas.create_oval(ax - 16, ay - 16, ax + 16, ay + 16,
                                fill="#2563eb", outline="#93c5fd", width=1, tags=("draggable", "arm"))
        # Center pivot
        self.canvas.create_oval(ax - 4, ay - 4, ax + 4, ay + 4,
                                fill="#38bdf8", outline="", tags=("draggable", "arm"))

        self.canvas.create_text(ax, ay + 34, text=f"ARM BASE [{arm_base[0]:.2f}m, {arm_base[1]:.2f}m]",
                                fill="#94a3b8", font=("Consolas", 7, "bold"), justify=tk.CENTER, tags=("draggable", "arm"))

        # 7. Sleek Blueprint HUD Legend (bottom right)
        leg_x = w - 16
        leg_y = h - 22
        legend_items = [
            ("═ Outfeed", "#10b981"),
            ("📦 SKUs", "#38bdf8"),
            ("⭕ Singularity: 220mm", "#ef4444"),
            ("⭕ Reach: 855mm", "#38bdf8"),
            ("● Arm Base", "#60a5fa")
        ]
        curr_x = leg_x
        for text, col in legend_items:
            t_id = self.canvas.create_text(curr_x, leg_y, text=text, fill=col, font=("Segoe UI", 7, "bold"), anchor=tk.E)
            bbox = self.canvas.bbox(t_id)
            if bbox:
                curr_x = bbox[0] - 14

        # 8. Kinematics Validation Status
        warnings = LayoutManager.validate_reachability(self.current_layout)
        if len(warnings) == 0:
            self.lbl_reach_status.config(text="● 100% KINEMATICALLY REACHABLE", fg=self.colors["green"])
        else:
            self.lbl_reach_status.config(text=f"▲ {len(warnings)} ELEMENT(S) OUT OF REACH", fg=self.colors["red"])

    def _layout_item_at(self, x, y):
        """Find the uppermost draggable item under the pointer."""
        if not (0 <= x < self.canvas.winfo_width() and 0 <= y < self.canvas.winfo_height()):
            return None
        items = self.canvas.find_overlapping(x - 6, y - 6, x + 6, y + 6)
        for item_id in reversed(items):
            for tag in self.canvas.gettags(item_id):
                if tag in ("arm", "conveyor") or tag.startswith(("box_", "shelf_")):
                    return tag
        return None

    def _on_canvas_hover(self, event):
        self.drag_item = None
        cursor = "hand2" if self._layout_item_at(event.x, event.y) else "arrow"
        if self.canvas.cget("cursor") != cursor:
            self.canvas.config(cursor=cursor)

    def _on_canvas_press(self, event):
        self.drag_item = self._layout_item_at(event.x, event.y)
        if self.drag_item:
            self.selected_item = self.drag_item
            self.drag_start_x = event.x
            self.drag_start_y = event.y
            self.canvas.config(cursor="fleur")
            self._update_inspector()
            self._draw_canvas()

    def _on_canvas_drag(self, event):
        """Drag object and update coordinates dynamically with smooth responsive feedback."""
        if not self.drag_item:
            return

        dx = (event.x - self.drag_start_x) / self.canvas_scale
        dy = -(event.y - self.drag_start_y) / self.canvas_scale
        self.drag_start_x = event.x
        self.drag_start_y = event.y

        if self.drag_item == "arm":
            pos = self.current_layout["arm"]["base_position"]
            pos[0] = round(max(0.1, min(1.3, pos[0] + dx)), 3)
            pos[1] = round(max(-0.7, min(0.7, pos[1] + dy)), 3)
            self._sync_sliders_from_layout()

        elif self.drag_item == "conveyor":
            pos = self.current_layout["conveyor"]["position"]
            pos[0] = round(max(0.3, min(1.6, pos[0] + dx)), 3)
            pos[1] = round(max(-0.8, min(0.8, pos[1] + dy)), 3)
            self._sync_sliders_from_layout()

        elif self.drag_item.startswith("shelf_"):
            idx = int(self.drag_item.split("_")[1])
            shelves = self.current_layout.get("shelves", [])
            if idx < len(shelves):
                spos = shelves[idx]["position"]
                spos[0] = round(max(0.1, min(1.3, spos[0] + dx)), 3)
                spos[1] = round(max(-0.8, min(0.8, spos[1] + dy)), 3)
                # Synchronously move all boxes mapped to this shelf
                for box in self.current_layout.get("boxes", []):
                    sku = box["sku"]
                    if self.box_shelf_map.get(sku) == idx:
                        off_x, off_y = self.box_shelf_offsets.get(sku, (0.09, 0.0))
                        box["spawn_position"][0] = round(spos[0] + off_x, 3)
                        box["spawn_position"][1] = round(spos[1] + off_y, 3)
                self._sync_sliders_from_layout()

        elif self.drag_item.startswith("box_"):
            sku = self.drag_item[4:]
            for box in self.current_layout.get("boxes", []):
                if box["sku"] == sku:
                    box["spawn_position"][0] = round(box["spawn_position"][0] + dx, 3)
                    box["spawn_position"][1] = round(box["spawn_position"][1] + dy, 3)
                    # Update offset relative to its parent shelf
                    shelf_idx = self.box_shelf_map.get(sku, 0)
                    if shelf_idx < len(self.current_layout.get("shelves", [])):
                        spos = self.current_layout["shelves"][shelf_idx]["position"]
                        self.box_shelf_offsets[sku] = (round(box["spawn_position"][0] - spos[0], 3),
                                                      round(box["spawn_position"][1] - spos[1], 3))
                    break

        self._update_inspector()
        self._draw_canvas()

    def _on_canvas_release(self, event):
        """Finalize drag movement and refresh reachability status."""
        self.drag_item = None
        self._update_inspector()
        self._draw_canvas()
        self._on_canvas_hover(event)

    def _apply_preset(self, preset_name: str):
        """Load and apply workcell layout preset."""
        import copy
        preset = copy.deepcopy(LayoutManager.get_preset(preset_name))
        self.current_layout = preset
        self._map_boxes_to_shelves()
        self._sync_sliders_from_layout()
        self.selected_item = "arm"
        self._update_inspector()
        self._draw_canvas()
        self._log_event(f"Loaded preset: '{preset_name}'. Click 'Apply to 3D Simulation' to see changes in 3D!")

    def _save_layout_to_disk(self):
        try:
            LayoutManager.save_layout(self.current_layout, self.layout_file)
        except (OSError, ValueError, TypeError) as exc:
            messagebox.showerror("Save Failed", str(exc), parent=self.root)
            return
        messagebox.showinfo("Saved", f"Workcell layout saved to {self.layout_file}.", parent=self.root)
        self._log_event(f"Workcell layout saved to {self.layout_file}.")

    def _apply_layout_to_sim(self):
        if not self._sim_ready or self._sim_busy:
            return
        self._set_sim_busy(True)
        self.sim.send_command("RELOAD_LAYOUT", copy.deepcopy(self.current_layout))

    def _build_objects_tab(self):
        """Build the controls for choosing the fitted tool and shelf item shapes."""
        tool_panel = tk.Frame(self.tab_objects, bg=self.colors["card"], padx=14, pady=12,
                              highlightbackground=self.colors["card_border"], highlightthickness=1)
        tool_panel.pack(fill=tk.X, padx=12, pady=(12, 8))
        tool_row = tk.Frame(tool_panel, bg=self.colors["card"])
        tool_row.pack(fill=tk.X)
        tk.Label(tool_row, text="Fitted gripper", bg=self.colors["card"], fg=self.colors["text"],
                 font=("Segoe UI", 11, "bold")).pack(side=tk.LEFT)
        self.gripper_picker = ttk.Combobox(
            tool_row, values=[tool.label for tool in GRIPPERS.values()], state=tk.DISABLED, width=18,
        )
        self.gripper_picker.set(GRIPPERS[self._gripper_type].label)
        self.gripper_picker.pack(side=tk.RIGHT)
        self.gripper_picker.bind("<<ComboboxSelected>>", self._on_gripper_selected)
        self.lbl_tool_use = tk.Label(tool_panel, text=GRIPPERS[self._gripper_type].description,
                                     bg=self.colors["card"], fg=self.colors["text_muted"], font=("Segoe UI", 9))
        self.lbl_tool_use.pack(anchor=tk.W, pady=(6, 0))

        items_panel = tk.Frame(self.tab_objects, bg=self.colors["card"], padx=14, pady=12,
                               highlightbackground=self.colors["card_border"], highlightthickness=1)
        items_panel.pack(fill=tk.X, padx=12, pady=(4, 12))
        tk.Label(items_panel, text="Workcell objects", bg=self.colors["card"], fg=self.colors["text"],
                 font=("Segoe UI", 11, "bold")).pack(anchor=tk.W)
        listing = tk.Frame(items_panel, bg=self.colors["card"])
        listing.pack(fill=tk.X, pady=(8, 10))
        style = ttk.Style(self.root)
        style.configure("Shelf.Treeview", background=self.colors["inset"], fieldbackground=self.colors["inset"],
                        foreground=self.colors["text"], font=("Segoe UI", 9), rowheight=24, borderwidth=0,
                        bordercolor=self.colors["card_border"], lightcolor=self.colors["card_border"],
                        darkcolor=self.colors["card_border"])
        style.configure("Shelf.Treeview.Heading", background=self.colors["sidebar"], foreground=self.colors["text_muted"],
                        lightcolor=self.colors["sidebar"], darkcolor=self.colors["sidebar"],
                        bordercolor=self.colors["card_border"], relief=tk.FLAT, padding=(6, 4),
                        font=("Segoe UI", 9, "bold"))
        style.map("Shelf.Treeview.Heading", background=[("active", self.colors["card_hover"])])
        style.map("Shelf.Treeview", background=[("selected", self.colors["accent"])],
                  foreground=[("selected", "#ffffff")])
        self.object_table = ttk.Treeview(listing, columns=("sku", "name", "shelf", "shape", "placement"),
                                         show="headings", selectmode="browse", height=6, style="Shelf.Treeview")
        for key, title, width in (("sku", "SKU", 72), ("name", "Item", 132), ("shelf", "Rack", 98),
                                  ("shape", "Shape", 104), ("placement", "Position", 114)):
            self.object_table.heading(key, text=title, anchor=tk.W)
            self.object_table.column(key, width=width, minwidth=60, stretch=key in ("name", "shelf"))
        scrollbar = ttk.Scrollbar(listing, orient=tk.VERTICAL, command=self.object_table.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.object_table.config(yscrollcommand=scrollbar.set)
        self.object_table.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.object_table.bind("<<TreeviewSelect>>", self._on_object_selected)

        editor = tk.Frame(items_panel, bg=self.colors["card"])
        editor.pack(fill=tk.X)
        tk.Label(editor, text="Shape", bg=self.colors["card"], fg=self.colors["text"],
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 8))
        self.object_shape_picker = ttk.Combobox(editor, values=[shape.label for shape in ITEM_SHAPES.values()],
                                               width=18, state=tk.DISABLED)
        self.object_shape_picker.pack(side=tk.LEFT)
        self.object_shape_picker.bind("<<ComboboxSelected>>", self._update_shape_controls)
        self.btn_apply_shape = tk.Button(editor, text="Apply shape", state=tk.DISABLED, relief=tk.FLAT,
                                         bg=self.colors["accent"], fg="#ffffff", padx=12, pady=5,
                                         font=("Segoe UI", 9, "bold"), command=self._on_apply_shape)
        self.btn_apply_shape.pack(side=tk.LEFT, padx=8)
        self.lbl_no_shelf_items = tk.Label(editor, text="", bg=self.colors["card"], fg=self.colors["text_muted"],
                                           font=("Segoe UI", 9))
        self.lbl_no_shelf_items.pack(side=tk.RIGHT)

        position_row = tk.Frame(items_panel, bg=self.colors["card"])
        position_row.pack(fill=tk.X, pady=(8, 0))
        tk.Label(position_row, text="Position", bg=self.colors["card"], fg=self.colors["text"],
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 8))
        self.object_position_picker = ttk.Combobox(position_row, width=18, state=tk.DISABLED)
        self.object_position_picker.pack(side=tk.LEFT)
        self.object_position_picker.bind("<<ComboboxSelected>>", self._update_shape_controls)
        self.btn_apply_position = tk.Button(position_row, text="Apply position", state=tk.DISABLED,
                                            relief=tk.FLAT, bg=self.colors["accent"], fg="#ffffff",
                                            padx=12, pady=5, font=("Segoe UI", 9, "bold"),
                                            command=self._on_apply_position)
        self.btn_apply_position.pack(side=tk.LEFT, padx=8)

    def _update_shelf_objects(self, boxes):
        selected = self.object_table.selection()
        children = self.object_table.get_children()
        if children:
            self.object_table.delete(*children)
        for box in boxes:
            if box.get("rack") is not None:
                label = ITEM_SHAPES[box["shape"]].label
                self.object_table.insert("", tk.END, iid=box["sku"],
                                         values=(box["sku"], box["name"], box["rack"], label, box["placement"]))
        children = self.object_table.get_children()
        if children:
            self.object_table.selection_set(selected[0] if selected and selected[0] in children else children[0])
        self.lbl_no_shelf_items.config(text="" if children else "No objects near a rack")
        self._on_object_selected()

    def _on_object_selected(self, _event=None):
        selected = self.object_table.selection()
        self.object_shape_picker.set(self.object_table.set(selected[0], "shape") if selected else "")
        item = next((box for box in self.box_data if selected and box["sku"] == selected[0]), {})
        self.object_position_picker.config(values=item.get("placement_options", ()))
        self.object_position_picker.set(item.get("placement", ""))
        self._update_shape_controls()

    def _update_shape_controls(self, _event=None):
        selected = self.object_table.selection()
        enabled = self._sim_ready and not self._sim_busy and bool(selected)
        item = next((box for box in self.box_data if selected and box["sku"] == selected[0]), {})
        on_shelf = enabled and item.get("shelf") is not None
        self.object_shape_picker.config(state="readonly" if on_shelf else tk.DISABLED)
        changed = on_shelf and self.object_shape_picker.get() != self.object_table.set(selected[0], "shape")
        self.btn_apply_shape.config(state=tk.NORMAL if changed else tk.DISABLED)
        self.object_position_picker.config(state="readonly" if enabled else tk.DISABLED)
        moved = (enabled and self.object_position_picker.current() >= 0
                 and self.object_position_picker.get() != item.get("placement"))
        self.btn_apply_position.config(state=tk.NORMAL if moved else tk.DISABLED)

    def _on_apply_shape(self):
        selected = self.object_table.selection()
        index = self.object_shape_picker.current()
        if selected and index >= 0 and self._sim_ready and not self._sim_busy:
            self.btn_save_layout.config(state=tk.DISABLED)
            self._send_arm_command("SET_OBJECT_SHAPE", (selected[0], tuple(ITEM_SHAPES)[index]))

    def _on_apply_position(self):
        selected = self.object_table.selection()
        if selected and self.object_position_picker.current() >= 0 and self._sim_ready and not self._sim_busy:
            self.btn_save_layout.config(state=tk.DISABLED)
            self._send_arm_command("SET_OBJECT_POSITION", (
                selected[0], self.object_position_picker.get(), copy.deepcopy(self.current_layout),
            ))

    # -----------------------------------------------------------------------
    # Hardware deployment
    # -----------------------------------------------------------------------
    def _build_hardware_tab(self):
        """Construct the simulation export and Franka trajectory panel."""
        top_card = tk.Frame(self.tab_hardware, bg=self.colors["card"], padx=18, pady=16,
                            highlightbackground=self.colors["card_border"], highlightthickness=1)
        top_card.pack(fill=tk.X, padx=14, pady=10)

        tk.Label(top_card, text="Trajectory export",
                 font=("Segoe UI", 12, "bold"), bg=self.colors["card"], fg=self.colors["accent_light"]).pack(anchor=tk.W)

        tk.Label(top_card,
                 text="Export the simulated arm's five joint angles as JSON or CSV.",
                 font=("Segoe UI", 9), bg=self.colors["card"], fg=self.colors["text_muted"],
                 wraplength=800, justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 12))

        # Connection settings
        conn_frame = tk.Frame(top_card, bg=self.colors["card"])
        conn_frame.pack(fill=tk.X, pady=6)

        tk.Label(conn_frame, text="Robot Controller IP:", font=("Segoe UI", 9, "bold"),
                 bg=self.colors["card"], fg=self.colors["text"]).pack(side=tk.LEFT)

        self.entry_ip = tk.Entry(conn_frame, font=("Consolas", 10), bg=self.colors["sidebar"],
                                 fg=self.colors["text"], insertbackground=self.colors["text"], width=16,
                                 relief=tk.FLAT, highlightthickness=1,
                                 highlightbackground=self.colors["card_border"], highlightcolor=self.colors["accent_light"])
        self.entry_ip.insert(0, "172.16.0.2")
        self.entry_ip.pack(side=tk.LEFT, padx=10)

        self.lbl_hw_status = tk.Label(conn_frame, text="Standby",
                                      font=("Segoe UI", 9, "bold"), bg=self.colors["card"], fg=self.colors["amber"])
        self.lbl_hw_status.pack(side=tk.LEFT, padx=10)

        # Action Buttons
        btn_box = tk.Frame(top_card, bg=self.colors["card"])
        btn_box.pack(fill=tk.X, pady=(12, 4))

        btn_exp_json = tk.Button(btn_box, text="Export JSON", font=("Segoe UI", 9, "bold"),
                                 bg=self.colors["sidebar"], fg=self.colors["text"], relief=tk.FLAT, padx=12, pady=6,
                                 cursor="hand2", activebackground=self.colors["card_border"],
                                 command=self._on_export_trajectory_json)
        btn_exp_json.pack(side=tk.LEFT, padx=4)

        btn_exp_csv = tk.Button(btn_box, text="Export CSV", font=("Segoe UI", 9, "bold"),
                                bg=self.colors["sidebar"], fg=self.colors["text"], relief=tk.FLAT, padx=12, pady=6,
                                cursor="hand2", activebackground=self.colors["card_border"],
                                command=self._on_export_trajectory_csv)
        btn_exp_csv.pack(side=tk.LEFT, padx=4)

        btn_deploy_real = tk.Button(btn_box, text="Deploy to physical arm (FCI)", font=("Segoe UI", 9, "bold"),
                                    bg=self.colors["accent"], fg="#ffffff", relief=tk.FLAT, padx=16, pady=6,
                                    cursor="hand2", activebackground=self.colors["accent_hover"],
                                    command=self._on_deploy_physical_arm)
        btn_deploy_real.pack(side=tk.LEFT, padx=6)

        # Information / Guidance card
        info_card = tk.Frame(self.tab_hardware, bg=self.colors["card"], padx=18, pady=16,
                             highlightbackground=self.colors["card_border"], highlightthickness=1)
        info_card.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

        tk.Label(info_card, text="Franka deployment",
                 font=("Segoe UI", 10, "bold"), bg=self.colors["card"], fg=self.colors["text"]).pack(anchor=tk.W)

        guide_text = "The Franka driver reads exported_trajectory.json, which requires seven joint angles per waypoint."
        tk.Label(info_card, text=guide_text, font=("Segoe UI", 9),
                 bg=self.colors["card"], fg=self.colors["text_muted"],
                 wraplength=800, justify=tk.LEFT).pack(anchor=tk.W, pady=8)

    def _on_export_trajectory_json(self):
        """Export joint waypoints to JSON."""
        target_path = "simulated_trajectory.json"
        if self.sim.env and hasattr(self.sim.env, "hardware"):
            self.sim.env.hardware.export_trajectory_json(target_path)
            messagebox.showinfo("Export Successful", f"Trajectory exported to: {os.path.abspath(target_path)}")
            self._log_event(f"Simulation trajectory exported to {target_path}")
        else:
            messagebox.showwarning("Notice", "Run a pick action first to record trajectory waypoints!")

    def _on_export_trajectory_csv(self):
        """Export joint waypoints to CSV."""
        target_path = "simulated_trajectory.csv"
        if self.sim.env and hasattr(self.sim.env, "hardware"):
            self.sim.env.hardware.export_trajectory_csv(target_path)
            messagebox.showinfo("Export Successful", f"Trajectory CSV exported to: {os.path.abspath(target_path)}")
            self._log_event(f"Simulation trajectory CSV exported to {target_path}")
        else:
            messagebox.showwarning("Notice", "Run a pick action first to record trajectory waypoints!")

    def _on_deploy_physical_arm(self):
        """Deploy to physical robot arm."""
        trajectory = "exported_trajectory.json"
        if not os.path.isfile(trajectory):
            messagebox.showerror("Franka Trajectory Missing", f"Place a seven-axis Franka trajectory in {trajectory}.")
            return
        ip = self.entry_ip.get().strip() or "172.16.0.2"
        confirm = messagebox.askyesno(
            "Confirm Hardware Deployment",
            f"Are you connected to Franka Control Interface at {ip}?\n\n"
            "Ensure the physical robot workspace is clear and the E-Stop is ready. Proceed?"
        )
        if confirm:
            try:
                subprocess.Popen([sys.executable, "deploy_real_franka.py", "--trajectory", trajectory, "--robot-ip", ip])
            except OSError as exc:
                messagebox.showerror("Hardware Driver Failed", str(exc))
                return
            self._log_event(f"Connecting to physical Franka Panda arm at {ip} via FCI...")
            messagebox.showinfo("Hardware Deployment Initiated",
                                f"Hardware driver launched targeting Franka Panda at {ip}.\n"
                                "Check terminal logs for real-time FCI communication status.")

    # -----------------------------------------------------------------------
    # Robot telemetry
    # -----------------------------------------------------------------------
    def _build_telemetry_tab(self):
        """Display live tool measurements and each joint's position within its limits."""
        summary = tk.Frame(self.tab_telemetry, bg=self.colors["bg"])
        summary.pack(fill=tk.X, padx=12, pady=(12, 6))
        summary.columnconfigure((0, 1), weight=1, uniform="telemetry")

        for column, (title, attribute) in enumerate((
            ("Tool tip (X, Y, Z)", "lbl_ee_pos"), ("Gripper", "lbl_gripper"),
        )):
            card = tk.Frame(summary, bg=self.colors["card"], padx=12, pady=9,
                            highlightthickness=1, highlightbackground=self.colors["card_border"])
            card.grid(row=0, column=column, sticky="nsew", padx=(0, 5) if column == 0 else (5, 0))
            tk.Label(card, text=title, font=("Segoe UI", 9), bg=self.colors["card"],
                     fg=self.colors["text_muted"]).pack(anchor=tk.W)
            value = tk.Label(card, text="?", font=("Consolas", 11, "bold"), bg=self.colors["card"],
                             fg=self.colors["accent_light"])
            value.pack(anchor=tk.W, pady=(3, 0))
            setattr(self, attribute, value)

        joints = tk.Frame(self.tab_telemetry, bg=self.colors["sidebar"], padx=12, pady=10,
                          highlightthickness=1, highlightbackground=self.colors["card_border"])
        joints.pack(fill=tk.X, padx=12, pady=(6, 12))
        joints.columnconfigure(1, weight=1)
        for column, title in enumerate(("Joint", "Travel", "Angle", "Limits")):
            tk.Label(joints, text=title, font=("Segoe UI", 8, "bold"), bg=self.colors["sidebar"],
                     fg=self.colors["text_muted"]).grid(row=0, column=column, sticky=tk.W, pady=(0, 6))

        self.joint_labels = []
        self.joint_bars = []
        self.joint_limit_labels = []
        for number, joint in enumerate(ARM_JOINT_NAMES, 1):
            name = joint.replace("_", " ").capitalize()
            tk.Label(joints, text=f"J{number}  {name}", font=("Segoe UI", 9), bg=self.colors["sidebar"],
                     fg=self.colors["text"]).grid(row=number, column=0, sticky=tk.W, pady=5, padx=(0, 10))
            bar = ttk.Progressbar(joints, mode="determinate", maximum=100, length=90)
            bar.grid(row=number, column=1, sticky=tk.EW, padx=(0, 10))

            angle = tk.Label(joints, text="?", width=8, anchor=tk.W, font=("Consolas", 9, "bold"),
                             bg=self.colors["sidebar"], fg=self.colors["text"])
            angle.grid(row=number, column=2, sticky=tk.W)
            limits = tk.Label(joints, text="?", width=14, anchor=tk.W, font=("Consolas", 8),
                              bg=self.colors["sidebar"], fg=self.colors["text_muted"])
            limits.grid(row=number, column=3, sticky=tk.W)

            self.joint_labels.append(angle)
            self.joint_bars.append(bar)
            self.joint_limit_labels.append(limits)

        self._build_manual_grasp_controls()

    def _build_manual_grasp_controls(self):
        panel = tk.Frame(self.tab_telemetry, bg=self.colors["sidebar"], padx=12, pady=10,
                         highlightthickness=1, highlightbackground=self.colors["card_border"])
        panel.pack(fill=tk.X, padx=12, pady=(0, 10))
        heading = tk.Frame(panel, bg=self.colors["sidebar"])
        heading.pack(fill=tk.X)
        tk.Label(heading, text="Manual grasp", font=("Segoe UI", 10, "bold"),
                 bg=self.colors["sidebar"], fg=self.colors["text"]).pack(side=tk.LEFT)
        self.lbl_grasp = tk.Label(heading, text="Jaws empty", font=("Segoe UI", 8),
                                  bg=self.colors["sidebar"], fg=self.colors["text_muted"])
        self.lbl_grasp.pack(side=tk.RIGHT)

        alignment = tk.Frame(panel, bg=self.colors["sidebar"])
        alignment.pack(fill=tk.X, pady=(6, 8))
        self.manual_box_picker = ttk.Combobox(alignment, state="readonly", width=12)
        self.manual_box_picker.pack(side=tk.LEFT)
        self.btn_align_box = tk.Button(
            alignment, text="Align open jaws", state=tk.DISABLED, relief=tk.FLAT, padx=8, pady=3,
            bg=self.colors["card"], fg=self.colors["text"], font=("Segoe UI", 8),
            command=lambda: self._send_arm_command("ALIGN_BOX", self.manual_box_picker.get()),
        )
        self.btn_align_box.pack(side=tk.LEFT, padx=(6, 0))
        jog_row = tk.Frame(panel, bg=self.colors["sidebar"])
        jog_row.pack(fill=tk.X)
        tk.Label(jog_row, text="Jog tool 20 mm", font=("Segoe UI", 8), bg=self.colors["sidebar"],
                 fg=self.colors["text_muted"]).pack(side=tk.LEFT, padx=(0, 8))
        self.jog_buttons = []
        for axis, name in enumerate(("X", "Y", "Z")):
            for sign in (-1, 1):
                delta = tuple(0.02 * sign if i == axis else 0.0 for i in range(3))
                button = tk.Button(
                    jog_row, text=f"{'−' if sign < 0 else '+'}{name}", state=tk.DISABLED, relief=tk.FLAT,
                    padx=6, pady=3, bg=self.colors["card"], fg=self.colors["text"], font=("Consolas", 9),
                    command=lambda step=delta: self._send_arm_command("JOG_TOOL", step),
                )
                button.pack(side=tk.LEFT, padx=2)
                self.jog_buttons.append(button)

    def _on_gripper_selected(self, _event):
        index = self.gripper_picker.current()
        if index >= 0:
            self._send_arm_command("SET_GRIPPER_TYPE", tuple(GRIPPERS)[index])

    # -----------------------------------------------------------------------
    # Game Logic & Event Handling
    # -----------------------------------------------------------------------
    def _on_pick_box(self, box_id: str):
        """User clicked 'Pick This Box' button."""
        if not self._sim_ready or self._sim_busy:
            return
        self._set_sim_busy(True)
        self._log_event(f"Dispatching {box_id}…")
        self.sim.send_command("PICK_BOX", box_id)

    def _on_fulfill_all(self):
        """User clicked 'Fulfill All Orders'."""
        if self._manual_state != "idle":
            return
        self._log_event("Starting automated fulfillment sequence for all orders...")
        self.sim.send_command("DISPATCH_ALL")

    def _on_pick_random(self):
        """User clicked 'Pick Random'."""
        available = [b for b in self.box_data if not b.get("on_conveyor")]
        if not available:
            messagebox.showinfo("Shelf Empty", "All boxes have been dispatched! Click 'Restock Shelf' to play again.")
            return
        chosen = np.random.choice(available)
        self._on_pick_box(chosen["body_id"])

    def _on_restock_shelf(self):
        """Restock all boxes onto industrial shelf."""
        if self._manual_state != "idle":
            return
        self._log_event("Restocking industrial warehouse shelves...")
        self.sim.send_command("RESET_SCENE")

    def _log_event(self, text: str):
        """Append timestamped message to event log."""
        timestamp = time.strftime("%H:%M:%S")
        self.txt_log.insert(tk.END, f"[{timestamp}] {text}\n")
        self.txt_log.see(tk.END)

    def _poll_engine(self):
        """Poll events from background simulation engine."""
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return

        latest_frame = None
        try:
            while True:
                event, data = self.ui_queue.get_nowait()
                if event == "FRAME":
                    latest_frame = data
                elif event == "VIEW_MODE_CHANGED":
                    latest_frame = None
                    self._on_view_mode_changed(data)
                else:
                    self._handle_sim_event(event, data)
        except queue.Empty:
            pass

        if latest_frame is not None and getattr(self, "viewport_label", None) is not None:
            try:
                if self.viewport_label.winfo_exists():
                    if self.sim_photo is None:
                        self.sim_photo = tk.PhotoImage(data=latest_frame, format="PPM")
                    else:
                        self.sim_photo.configure(data=latest_frame, format="PPM")
                    self.viewport_label.config(image=self.sim_photo, text="")

                    # Rolling FPS calculation and HUD update
                    self._fps_count += 1
                    now = time.monotonic()
                    elapsed = now - self._fps_last_time
                    if elapsed >= 0.5:
                        fps = round(self._fps_count / elapsed)
                        self._fps_count = 0
                        self._fps_last_time = now
                        self.lbl_fps.config(text=f"{fps} FPS", bg=self.colors["green_bg"], fg=self.colors["green"])
            except tk.TclError as exc:
                self.lbl_status.config(text=f"3D image could not be displayed: {exc}")

        try:
            if self.root.winfo_exists():
                self._poll_timer_id = self.root.after(16, self._poll_engine)
        except Exception:
            pass

    def _handle_sim_event(self, event: str, data):
        """Process messages from simulation thread."""
        if event == "STATUS":
            self.lbl_status.config(text=str(data))

        elif event == "GPU_DETECTED":
            self._log_event(f"3D renderer: {data}")

        elif event == "SIM_READY":
            self._sim_ready = True
            self._set_sim_busy(False)
            self.status_pill.config(text="Simulation ready", bg=self.colors["green_bg"], fg=self.colors["green"])
            self.lbl_status.config(text="Simulation ready")
            if "boxes" in data:
                self._render_box_cards(data["boxes"])
            self._draw_canvas()

        elif event == "ACTION_START":
            self._set_sim_busy(True)
            self.lbl_status.config(text=str(data))
            self._log_event(str(data))

        elif event == "MANUAL_STATE":
            state, message, snapshot = data
            self._set_manual_state(state)
            self.lbl_status.config(text=message)
            if snapshot is not None:
                self._render_box_cards(snapshot["boxes"])
                self._log_event(message)

        elif event == "MANUAL_STATUS":
            if self._manual_state == "active":
                self.lbl_status.config(text=data)

        elif event == "DISPATCH_PROGRESS":
            self.lbl_status.config(text=data)

        elif event == "ACTION_COMPLETE":
            self._set_sim_busy(False)
            success = data.get("success", False)
            msg = data.get("message", "")
            self.lbl_status.config(text=msg)
            self._log_event(f"Action result: {msg}")

            if success:
                self.score += 150 * self.combo
                self.combo = min(5, self.combo + 1)
                self.lbl_score_val.config(text=str(self.score))

            if "snapshot" in data and "boxes" in data["snapshot"]:
                self._render_box_cards(data["snapshot"]["boxes"])

        elif event == "ALL_COMPLETE":
            self._set_sim_busy(False)
            stats = data.get("stats", {})
            placed = stats["successful_placements"]
            attempted = stats["total_boxes"]
            self.score += placed * 200
            self.lbl_score_val.config(text=str(self.score))
            message = f"Dispatched {placed} of {attempted} remaining boxes." if attempted else "No boxes left to dispatch."
            self.lbl_status.config(text=message)
            self._log_event(message)
            if "snapshot" in data and "boxes" in data["snapshot"]:
                self._render_box_cards(data["snapshot"]["boxes"])

        elif event == "RESET_COMPLETE":
            self._set_sim_busy(False)
            self.combo = 1
            self.lbl_status.config(text="Inventory reset to layout positions")
            self._log_event("Inventory reset to layout positions.")
            if "boxes" in data:
                self._render_box_cards(data["boxes"])

        elif event == "LAYOUT_APPLIED":
            self._set_sim_busy(False)
            self.lbl_status.config(text="Layout applied and saved")
            self._log_event("Layout applied and saved.")
            if "boxes" in data:
                self._render_box_cards(data["boxes"])
            self._draw_canvas()

        elif event == "ARM_COMPLETE":
            self._set_sim_busy(False)
            self.lbl_status.config(text=data["message"])
            self._log_event(data["message"])
            self._render_box_cards(data["snapshot"]["boxes"])

        elif event == "OBJECT_SHAPE_COMPLETE":
            if data["changed"]:
                for item in self.current_layout.get("boxes", []):
                    if item["sku"] == data["sku"]:
                        LayoutManager.set_item_shape(item, data["shape"])
                        break
            self.btn_save_layout.config(state=tk.NORMAL)
            self._set_sim_busy(False)
            self.lbl_status.config(text=data["message"])
            self._log_event(data["message"])
            self._render_box_cards(data["snapshot"]["boxes"])

        elif event == "OBJECT_POSITION_COMPLETE":
            if data["position"] is not None:
                for item in self.current_layout.get("boxes", []):
                    if item["sku"] == data["sku"]:
                        item["spawn_position"] = data["position"]
                        break
                self._map_boxes_to_shelves()
                self._update_inspector()
                self._draw_canvas()
            self.btn_save_layout.config(state=tk.NORMAL)
            self._set_sim_busy(False)
            self.lbl_status.config(text=data["message"])
            self._log_event(data["message"])
            self._render_box_cards(data["snapshot"]["boxes"])

        elif event == "TELEMETRY":
            self._update_telemetry(data)

        elif event == "VIEW_ERROR":
            self.lbl_fps.config(text="Frame paused", bg=self.colors["red_bg"], fg=self.colors["text"])
            self.lbl_status.config(text=data)
            self._log_event(data)

        elif event == "VIEW_RECOVERED":
            if not self._sim_busy:
                self.lbl_status.config(text="3D view restored")

        elif event == "ERROR":
            if not self.sim.running:
                self._sim_ready = False
                if self._manual_state != "idle":
                    self._set_manual_state("idle")
                self.status_pill.config(text="Simulation stopped", bg=self.colors["red_bg"], fg=self.colors["text"])
                if self.sim_photo is None:
                    self.viewport_label.config(text="3D view unavailable. See the status bar.")
            self.btn_save_layout.config(state=tk.NORMAL)
            self._set_sim_busy(False)
            self.lbl_busy.config(text="[ERROR]", fg=self.colors["red"])
            self.lbl_status.config(text=str(data))
            self._log_event(f"ERROR: {data}")

    def _update_telemetry(self, data):
        for i, (angle, (low, high)) in enumerate(zip(data["joints"], data["joint_limits"])):
            self.joint_labels[i].config(text=f"{math.degrees(angle):+.1f}°")
            self.joint_limit_labels[i].config(text=f"{math.degrees(low):+.0f}° to {math.degrees(high):+.0f}°")
            self.joint_bars[i]["value"] = max(0, min(100, 100 * (angle - low) / (high - low)))

        x, y, z = data["ee_pos"]
        gap = data["jaw_gap_mm"]
        tool = data["gripper_type"]
        gripper = GRIPPERS[tool]
        sku = data.get("held_sku")
        if tool != self._gripper_type:
            self._gripper_type = tool
            close_label, release_label, align_label = gripper.controls
            self.gripper_picker.set(gripper.label)
            self.lbl_tool_use.config(text=gripper.description)
            self.gripper_buttons[0].config(text=close_label)
            self.gripper_buttons[1].config(text=release_label)
            self.btn_align_box.config(text=align_label)

        self.lbl_ee_pos.config(text=f"{x:.3f}, {y:.3f}, {z:.3f} m")
        self.lbl_vp_ee.config(text=f"Tool tip  {x:.2f}, {y:.2f}, {z:.2f} m")
        if gap is None:
            enabled = data["gripper_enabled"]
            if gripper.magnetic:
                reading = "Magnet holding" if sku else ("Magnet on" if enabled else "Magnet off")
            elif data["vacuum_kpa"] > 0.1:
                reading = f"Vacuum −{data['vacuum_kpa']:.0f} kPa"
            else:
                reading = "Waiting for seal" if enabled else "Vacuum vented"
            self.lbl_gripper.config(text=reading)
            self.lbl_vp_grip.config(text=reading)
        else:
            opening = "Claw opening" if gripper.pivoting_fingers else "Jaw gap"
            self.lbl_gripper.config(text=f"{opening}  {gap:.1f} mm")
            self.lbl_vp_grip.config(text=f"{opening}  {gap:.0f} mm")
        self.lbl_grasp.config(text=f"Holding {sku}" if sku else "Gripper empty",
                              fg=self.colors["green"] if sku else self.colors["text_muted"])
        if data["stance"] != self._arm_stance:
            self._arm_stance = data["stance"]
            self._update_arm_state()

    def _on_close(self):
        """Clean shutdown of simulation and UI."""
        self._clear_manual_input()
        try:
            if hasattr(self, "_poll_timer_id") and self._poll_timer_id and self.root.winfo_exists():
                self.root.after_cancel(self._poll_timer_id)
        except Exception:
            pass
        self.sim.stop()
        try:
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------

def main():
    """Launch the RoboWarehouse Studio desktop application."""
    root = tk.Tk()
    app = RoboWarehouseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()


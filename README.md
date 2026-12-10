# RoboWarehouse Pro - Workcell Simulation Studio

A warehouse fulfillment simulator built with **MuJoCo**, featuring a five-axis arm and interchangeable grippers.

---

## 🎯 System Capabilities

- **Unified Robotics Workstation**: Complete desktop application built with Python Tkinter and MuJoCo PBR rendering, eliminating external GUI framework dependencies.
- **Dedicated GPU Acceleration**: Configured for high-performance GPU execution (NVIDIA GeForce RTX) providing smooth 60 FPS viewport rendering.
- **Physical Contact & Gravity Mechanics**: Full rigid-body contact physics, real cantilever shelving, zero box clipping, and ground recovery mechanics for dropped inventory.
- **Smooth Minimum-Jerk Cobot Kinematics**: Quintic polynomial S-curve trajectory planning with collision avoidance and bounded joint velocities.
- **Motorized Outfeed Conveyor** · Items settle onto the belt before the moving surface carries them to the stationary end section.
- **Interactive Workcell Layout**: Drag-and-drop floorplan editor with nominal reach indicators.
- **Trajectory Export**: Export five-axis simulation motion to JSON and CSV. The Franka launcher accepts seven-axis Franka trajectories.
- **Tools & Objects** · Switch grippers, change object shapes, and choose where objects sit on or below their rack.
- **Arm & Telemetry** · View live joint angles, joint limits, tool coordinates, and grip status.

---

## 📦 Installation & Setup

### Prerequisites

- Python 3.10 or higher
- Windows 10/11 (or Linux)
- Dedicated NVIDIA GPU (recommended for 60 FPS PBR rendering)

### Install Dependencies

```bash
pip install -r requirements.txt
```

*Requirements:*
- `mujoco>=3.0.0`
- `numpy>=1.24`

---

## 🚀 Quick Start

### 1. Launch RoboWarehouse Studio (Recommended)

After extracting the ZIP and installing the requirements, double-click **RoboWarehouse Studio.exe**, the application with the robot-arm icon. The Windows launcher starts the simulator from the extracted folder.

You can also launch it from a terminal:

```bash
python app.py
```

This launches the unified desktop studio:
- **Left Panel (3D Digital Twin Viewport)**: Embedded live 60 FPS MuJoCo PBR simulation with interactive camera controls (Left-Click drag to orbit, Right-Click drag to pan, scroll to zoom) and camera presets (`Isometric`, `Conveyor`, `Front`, `Top`).
- **Tab 1: Fulfillment Dispatch**: Pick customer order boxes, dispatch to conveyor, track orders, combos, and motion quality metrics.
- **Tab 2: Workcell Layout Studio** · Reposition the robot, conveyor, and storage racks with 2D drag-and-drop or sliders.
- **Tab 3: Tools & Objects** · Fit a gripper, edit shelf shapes, or move an object to the top, middle, bottom, or floor below its rack. Select the object, choose a **Position**, and click **Apply position**. The position appears in the running simulation and is saved to the workcell layout.
- **Tab 4: Manual Control** · Click **Control manually**, then click the gripper view and move the mouse to aim. Left-click or press **G** to grab or release. Hold **W/S** to move forward or back, **A/D** to move left or right, and **Shift/Ctrl** to move up or down. Press **Esc** to free the cursor. **End controlling** returns a held item to its pickup position and sends the arm to Ready.
- **Tab 5: Hardware** · Export simulation trajectories or launch a seven-axis Franka trajectory.
- **Tab 6: Arm & Telemetry** · View joint angles and control manual grasps.

The 48 mm vacuum cup builds a finite pressure difference when its flexible rim seals against a smooth sphere, a flat face, or a cylinder end. The 44 mm magnetic head attracts iron blocks and steel pucks across a short air gap. Venting the cup or switching off the magnet lets gravity release the item. In Ready the upper arm stands vertically and the gripper points straight down. The arm clears the rack before turning and lowers each item close to the paused conveyor. The belt starts gradually and slows each item as it approaches the item ahead or the end of the belt.

---

### 2. MuJoCo Interactive Terminal CLI

Run the simulation directly from the terminal:

```bash
# Interactive terminal inventory picker
python -m warehouse_sim.mujoco_main

# Pick a specific box directly (1-6) or by SKU
python -m warehouse_sim.mujoco_main --box 1
python -m warehouse_sim.mujoco_main --box ELEC-101
python -m warehouse_sim.mujoco_main --box ELEC-101 --gripper vacuum

# Automated full fulfillment episode
python -m warehouse_sim.mujoco_main --all

# Export the simulation trajectory
python -m warehouse_sim.mujoco_main --box 1 --export-trajectory
```

---

## 📁 Project Architecture

```
EDI_improved/
├── app.py                      # Desktop Studio root launcher
├── RoboWarehouse Studio.exe    # Windows launcher with embedded app icon
├── launcher/Program.cs         # Windows launcher source
├── requirements.txt            # Python dependencies (MuJoCo, NumPy)
├── layout.json                 # Workcell layout specification (arm, shelves, conveyor, boxes)
├── deploy_real_franka.py       # Physical Franka hardware deployment runner (FCI / frankapy)
├── exported_trajectory.json    # Exported joint trajectory data (JSON)
└── warehouse_sim/
    ├── __init__.py             # Package exports
    ├── assets/robowarehouse.ico # Windows launcher and window icon
    ├── app.py                  # RoboWarehouse Studio GUI & embedded 3D viewport
    ├── mujoco_env.py           # MuJoCo PBR simulation engine & kinematics
    ├── mujoco_main.py          # Standalone CLI simulation runner
    ├── arm_motion.py           # Inverse kinematics and collision-checked paths
    ├── grippers.py             # Tool geometry and controls
    ├── face_grip.py            # Vacuum and magnetic grip physics
    ├── conveyor.py             # Conveyor drive and item spacing
    ├── layout_manager.py       # Workcell layout validation & JSON persistence
    ├── hardware_bridge.py      # Trajectory recorder & physical hardware bridge
    └── config.py               # Geometric dimensions, physics constants & catalog
```

Rebuild the Windows launcher from the project root in PowerShell.

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /platform:anycpu /optimize+ `
    /reference:System.Windows.Forms.dll '/win32icon:warehouse_sim\assets\robowarehouse.ico' `
    '/out:RoboWarehouse Studio.exe' launcher\Program.cs
```

---

## 🦾 Physical Hardware Deployment

The simulation exports `simulated_trajectory.json` and `simulated_trajectory.csv` with five joint values per waypoint. The Franka launcher uses a separate seven-axis trajectory, such as `exported_trajectory.json`.

### 1. Export Trajectories
From the Studio's Hardware tab or CLI:
```bash
python -m warehouse_sim.mujoco_main --box 1 --export-trajectory
```

### 2. Execute on Real Robot
Connect your workstation to the Franka Control Box via Ethernet and provide a seven-axis trajectory:
```bash
python deploy_real_franka.py --trajectory exported_trajectory.json --robot-ip 172.16.0.2
```

---

## 📄 License
This project is developed for robotics research and educational simulation.

# Contributing to REROUTE

Thank you for contributing to **REROUTE**! Whether you are adding new PyBullet indoor rooms, building the ESP32 hardware bridge, wrapping ROS 2 topics, or improving uncertainty calibration, this guide will get you running quickly.

---

## 1. Local Development Setup

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/<your-username>/REROUTE.git
   cd REROUTE
   ```
2. **Create a Python 3.11 or 3.12 virtual environment** and install dependencies:
   ```bash
   python -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1

   python -m pip install -r requirements.txt
   ```
3. **Create a feature branch** from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```

---

## 2. Running the Test Suite

Every pull request must keep the headless regression suite green (`0` failures, sub-2s runtime, zero network calls required):

```bash
python -m unittest discover -v
```

To visually inspect changes in the 3D 4-room house simulator:

```bash
python test_pybullet.py
```

---

## 3. Adding New Indoor Rooms, Props, or Dynamic Obstacles

`PyBulletEnvironment` (`pybullet_environment.py`) separates mapped architectural layout from physical sensor discovery:

- **Walls & Doorways:** Edit `_indoor_wall_cells()` and `doorways` in `pybullet_environment.py`. Keep doorway clear widths $\ge 1.40\text{ m}$ (`DOORWAY_CLEAR_WIDTH`) so the scaled quadruped (`globalScaling=0.80`) clears jambs cleanly.
- **Mapped vs. Unmapped Props:**
  - Add known static furniture coordinates to `_indoor_mapped_furniture()`.
  - Spawn unmapped physical hazards via `self._spawn_unmapped_prop(position=(x, y), label=..., half_ext=[0.43, 0.43, h], color=...)` to test `0.800 m` proximity ray discovery and live A* replanning.
- **Dynamic Patrolling Obstacles:** Append a `PatrollingObstacle(name, body_id, waypoints, speed, base_z)` in `_spawn_patrolling_obstacles()`. Always use `baseMass > 0` and verify headless collision-free navigation in `test_pybullet.py`.
- **Headless Gate:** Gate all `p.addUserDebugLine`, `p.addUserDebugText`, `p.resetDebugVisualizerCamera`, and gait `setJointMotorControl2` calls behind `if self.gui:` so CI stays fast.

---

## 4. Coding & Safety Standards

- **Type Annotations & Schemas:** Use Python 3.10+ type hints and Pydantic v2 models (`llm_reasoning_adapter.py`) for external LLM boundaries.
- **Epistemic Safety:** Never convert uncalibrated 2D pixel bounding boxes directly into metric grid coordinates without depth/camera calibration.
- **Secrets Hygiene:** Never commit `.env` files, API keys, or personal file paths. Use `.env.example` for configuration templates.
- **Commit Messages:** Prefer Conventional Commits (`feat(sim): ...`, `fix(planner): ...`, `docs: ...`, `test: ...`).

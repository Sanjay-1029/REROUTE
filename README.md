<div align="center">

# REROUTE — Uncertainty-Aware Autonomous Quadruped Navigation

**Closed-loop autonomous navigation combining 0.800 m proximity sensor fusion, $O(1)$ A\* replanning, epistemic uncertainty gating, and Gemini structured reasoning for 16-DOF quadrupeds.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyBullet](https://img.shields.io/badge/Physics-PyBullet_3D-FF6F00?style=for-the-badge)](https://pybullet.org/)
[![Gemini API](https://img.shields.io/badge/Reasoning-Gemini_API-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Tests: 49 Passing](https://img.shields.io/badge/Tests-49_Passing-16A34A?style=for-the-badge)](tests/test_regression_audit.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-8B5CF6?style=for-the-badge)](CONTRIBUTING.md)

<br/>

![REROUTE 4-Room Quadruped Demo](assets/demo.gif)

*16-DOF quadruped autonomously navigating from **Living Room → Room 4**, discovering unmapped indoor obstructions via its `0.800 m` laser ray (red), avoiding patrolling dynamic obstacles, and dynamically rerouting through **Room 2** with `0` collisions.*

</div>

---

## Why REROUTE?

Classical grid planners assume a static, omniscient map; pure VLM/LLM controllers hallucinate metric coordinates and stall on network latency. **REROUTE** bridges deterministic robotics and structured foundation-model reasoning:

- **Calibrated `0.800 m` Sensor Fusion:** Multi-sample median-filtered ray sensors detect unmapped physical hazards in real time while rejecting single-frame sensor noise spikes.
- **Epistemic Uncertainty Gating:** Independently validates every AI recommendation against Wilson lower-confidence bounds and live physical feasibility—escalating cleanly to `GATHER_INFORMATION` or `REQUEST_HUMAN_HELP` when evidence conflicts.
- **Structured Gemini Reasoning (`google-genai`):** Enforces strict Pydantic JSON schemas (`REPLAN`, `GATHER_INFORMATION`, `REQUEST_HUMAN_HELP`, `CONTINUE`) with low thinking latency, a `10.0 s` hard timeout, and an instant deterministic offline fallback.
- **4-Room Dynamic Indoor Benchmark:** Ships with a full `18 m × 18 m` multi-room PyBullet house (`1.4 m` framed doorways, static furniture, unmapped obstacles, and `baseMass > 0` patrolling vacuum, service cart, and pedestrian bodies).

---

## System Architecture

```mermaid
flowchart LR
    S["0.800m Proximity Ray Sensor"] -->|"Median Noise Filter"| M["O(1) Versioned Occupancy Map"]
    M -->|"Live Costmap"| P["Manhattan A* Planner"]
    P -->|"Route Blocked / Stale"| U["Epistemic Uncertainty Gate"]
    U -->|"Structured Telemetry + Frame"| G["Gemini Structured Reasoning (Pydantic)"]
    G -->|"Validated Action + LCB Gate"| Q["16-DOF Quadruped / ESP32 Hardware Bridge"]
    Q -->|"Verified Pose & Outcome Memory"| M
```

---

## Verified Engineering Benchmarks

All metrics below are reproducible headlessly on CPU via `python -m unittest discover -v` (full audit details in [REROUTE_AUDIT_REPORT.md](REROUTE_AUDIT_REPORT.md)):

| Metric / Benchmark | Measured Result | Verification Target |
| :--- | :---: | :--- |
| **Engineering Audit Health Score** | **95 / 100** | Audited across physics, concurrency, API resilience & security |
| **4-Room Dynamic House Benchmark** | **100% Goal Completion (`0` Collisions)** | `Living Room → Room 4` (`25` moves, `2` unmapped props + `3` patrollers) |
| **60×60 Labyrinth Full Agent Run** | **`22.54 ms`** (`42.5×` speedup) | `1,711` obstacles, `1,770` steps with $O(1)$ `obstacles_version` caching |
| **Proximity Ray Calibration** | **`0.800 m` exact** (`0.000 m` error) | Verified against `1.5 m` cell geometry & multi-sample noise injection |
| **Automated Regression Suite** | **`49 / 49` Passing (`1.15 s` total)** | Covers 7 adversarial stress scenarios + Milestone 11 byte-reproducibility |
| **Gemini Client Timeout & Fallback** | **`10.0 s` cap / `< 1 ms` local fallback** | Zero crashes under HTTP `429`/`500`, timeouts, or unset `GEMINI_API_KEY` |

---

## 3-Command Quickstart

```bash
# 1. Clone and install dependencies inside a virtual environment
git clone https://github.com/Sanjay-1029/REROUTE.git && cd REROUTE
python -m venv .venv && source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run all 49 headless unit & stress-regression tests (~1.1s, no API key required)
python -m unittest discover -v

# 3. Launch the 3D 4-Room Quadruped PyBullet Simulation
python test_pybullet.py
```

### Optional: Enable Live Gemini Multimodal Reasoning

Copy `.env.example` to `.env` and add your Gemini API key (offline deterministic fallback runs automatically when unset):

```ini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-4-hydrogen        # Or gemini-3.5-flash-lite for ultra-low latency
```

```bash
# Run single-image multimodal check or Pygame live telemetry dashboard
python live_muse_test.py --image test_image.jpg
python dashboard.py
```

---

## Repository Structure

```text
REROUTE/
├── pybullet_environment.py     # 16-DOF quadruped gait, 4-room house, patrolling bodies & 3D overlays
├── environment.py              # O(1) version-cached occupancy grid & structured CollisionState
├── pathfinder.py               # Admissible 4-connected Manhattan A* & BFS planners
├── agent.py                    # Closed-loop sensor fusion, route verification & bounded recovery
├── llm_reasoning_adapter.py    # Official google-genai SDK client + Pydantic structured outputs
├── decision_pipeline.py        # Validation -> counterfactual utility -> Wilson LCB action selector
├── outcome_predictor.py        # Calibrated Wilson lower-bound risk & epistemic uncertainty gating
├── adaptive_learning.py        # Atomic, episode-namespaced persistent outcome memory
├── simulation_controller.py    # Thread-safe playback controller with Event cancellation tokens
├── dashboard.py                # Real-time Pygame telemetry & decision-intelligence UI
├── vision_engine.py            # OpenCV contour candidates + lazy optional Ultralytics YOLO
├── test_pybullet.py            # 4-Room GUI benchmark launcher + headless PyBullet smoke tests
└── tests/
    └── test_regression_audit.py # 7-scenario adversarial stress & regression test suite
```

---

## Roadmap & Open Contributor Tracks

We actively welcome pull requests! Check the open issues labeled `good first issue` and `help wanted`:

- [ ] **ESP32 Wi-Fi UDP Hardware Bridge (`hardware_environment.py`):** StreamREROUTE step primitives and ToF/ultrasonic `0.800 m` distance telemetry over low-latency UDP to physical 12/16-DOF ESP32 + PCA9685 quadrupeds.
- [ ] **ROS 2 Humble / Jazzy Node Wrapper:** Publish `/cmd_vel`, `/reroute/planned_path`, and `/reroute/recovery_event` topics while subscribing to `/scan` (`sensor_msgs/LaserScan`).
- [ ] **Multi-Robot Fleet Coordination:** Decentralized corridor reservation and deadlock-free doorway negotiation for 2–4 quadrupeds sharing the 4-room house.
- [ ] **3D Terrain & Multi-Floor Ramps:** Extend `build_indoor_house_scene` with sloped ramps, stairs, and IMU pitch/roll stability gating.

See [CONTRIBUTING.md](CONTRIBUTING.md) to get started in under 5 minutes.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Sanjay V.

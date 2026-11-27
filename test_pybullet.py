"""4-Room Indoor Floorplan & Dynamic Obstacle Benchmark demo and headless unit tests."""
from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

import pybullet as p

from agent import AgentEvent, AutonomousAgent
from decision_pipeline import run_decision_pipeline
import llm_reasoning_adapter as gemini_adapter
from pybullet_environment import PyBulletEnvironment, build_indoor_house_scene
from simulation_controller import reroute_decision_policy


def run_indoor_house_navigation(gui: bool = True, realtime: bool = True, live_gemini: bool = True):
    """Launch the 4-room house simulation (Living Room -> Room 4) with live telemetry."""
    env = build_indoor_house_scene(gui=gui, realtime=realtime)
    current_room = env.room_name_at(env.agent_position)
    live_call_used = False
    use_live_api = live_gemini and gemini_adapter.has_valid_api_key()

    def indoor_policy(context: dict) -> dict:
        nonlocal live_call_used
        call_gemini = use_live_api and not live_call_used
        if call_gemini:
            live_call_used = True
        provider = (
            gemini_adapter.get_recovery_recommendation
            if call_gemini
            else gemini_adapter.deterministic_local_fallback
        )
        res = run_decision_pipeline(context, recommendation_provider=provider)
        if res.get("status") != "EVALUATED":
            raise RuntimeError(f"Pipeline could not evaluate action: {res}")
        rec = res.get("original_recommendation", {})
        print(
            f"  [GEMINI/DECISION] provider={rec.get('_reroute_provider', 'MOCK')} | "
            f"recommended={rec.get('recommended_action')} (conf={rec.get('confidence')}) -> "
            f"selected={res.get('selected_action')} | reason={rec.get('reason')}"
        )
        return res

    def telemetry_observer(event: AgentEvent) -> bool:
        nonlocal current_room
        pos = event.payload["state"]["agent_position"]
        new_room = env.room_name_at(pos)
        if new_room != current_room:
            print(f"  [ROOM TRANSITION] {current_room} -> {new_room} at grid {pos}")
            current_room = new_room
        if event.activity == "PLANNING":
            print(
                f"  [A* PLANNER] {event.payload.get('path_length')} steps planned "
                f"({event.payload.get('nodes_explored')} nodes explored)"
            )
        elif event.activity == "FAILURE_DETECTED":
            failure = event.payload.get("failure")
            if failure is not None:
                print(f"  [EVENT] {failure.failure_type.value}: {failure.evidence}")
        return True

    def clean_logger(msg: str) -> None:
        if "SENSOR FUSION" in msg or "GOAL" in msg or "RECOVERY" in msg:
            print(f"  {msg}")

    agent = AutonomousAgent(
        environment=env,
        algorithm="astar",
        max_recovery_attempts=15,
        recovery_mode="m11",
        decision_policy=indoor_policy,
        event_callback=telemetry_observer,
        logger=clean_logger if gui else (lambda _: None),
    )
    outcome = agent.run(max_steps=80)
    return env, outcome


class PyBulletEnvironmentSmokeTests(unittest.TestCase):
    """Non-interactive headless verification safe for `python -m unittest discover -v`."""

    def test_headless_quadruped_movement_calibrated_ray_math_and_headless_safety(self):
        env = PyBulletEnvironment(
            width=5,
            height=5,
            agent_position=(0, 0),
            goal_position=(4, 4),
            obstacles=[(1, 0)],
            gui=False,
            realtime=False,
        )
        try:
            self.assertEqual(env.robot_urdf_used, "quadruped/quadruped.urdf")
            self.assertGreaterEqual(len(env.leg_joints), 4)

            sensors = env.read_proximity_sensors()
            self.assertEqual(sensors["front"], 0.800)

            with (
                patch.object(p, "addUserDebugLine") as mock_line,
                patch.object(p, "resetDebugVisualizerCamera") as mock_cam,
                patch.object(p, "setJointMotorControl2") as mock_motor,
            ):
                env.update_planned_path([[0, 0], [0, 1], [0, 2]])
                move_ok = env.move("down")
                self.assertTrue(move_ok.moved)
                self.assertEqual(env.agent_position, (0, 1))
                mock_line.assert_not_called()
                mock_cam.assert_not_called()
                mock_motor.assert_not_called()
        finally:
            env.close()

    def test_gui_overlays_walking_gait_laser_colors_path_replan_and_follow_camera(self):
        env = PyBulletEnvironment(
            width=4,
            height=4,
            agent_position=(0, 0),
            goal_position=(0, 3),
            obstacles=[],
            gui=False,
            realtime=False,
        )
        try:
            env.gui = True
            next_debug_id = 100
            laser_calls = []

            def fake_debug_line(**kwargs):
                nonlocal next_debug_id
                laser_calls.append(kwargs)
                if "replaceItemUniqueId" in kwargs:
                    return kwargs["replaceItemUniqueId"]
                next_debug_id += 1
                return next_debug_id

            with (
                patch.object(p, "addUserDebugLine", side_effect=fake_debug_line),
                patch.object(p, "removeUserDebugItem") as mock_remove_debug,
                patch.object(p, "resetDebugVisualizerCamera") as mock_cam,
                patch.object(p, "setJointMotorControl2", wraps=p.setJointMotorControl2) as spy_motor,
            ):
                res = env.move("down")
                self.assertTrue(res.moved)
                self.assertGreater(spy_motor.call_count, 100)
                self.assertGreater(mock_cam.call_count, 10)

                last_laser = laser_calls[-1]
                span = math.hypot(
                    last_laser["lineToXYZ"][0] - last_laser["lineFromXYZ"][0],
                    last_laser["lineToXYZ"][1] - last_laser["lineFromXYZ"][1],
                )
                self.assertAlmostEqual(span, 0.800, places=3)
                self.assertEqual(last_laser["lineColorRGB"], [0.12, 0.95, 0.35])

                env.add_dynamic_obstacle((0, 2))
                env._update_laser_overlay(env._heading_yaw)
                red_laser = laser_calls[-1]
                self.assertEqual(red_laser["lineColorRGB"], [1.0, 0.15, 0.15])
                red_span = math.hypot(
                    red_laser["lineToXYZ"][0] - red_laser["lineFromXYZ"][0],
                    red_laser["lineToXYZ"][1] - red_laser["lineFromXYZ"][1],
                )
                self.assertAlmostEqual(red_span, 0.800, places=3)

                env.update_planned_path([[0, 1], [1, 1], [1, 2], [0, 3]])
                first_ids_count = len(env._path_debug_ids)
                self.assertGreater(first_ids_count, 0)

                env.update_planned_path([[0, 1], [1, 1], [1, 3], [0, 3]])
                self.assertEqual(mock_remove_debug.call_count, first_ids_count)
        finally:
            env.gui = False
            env.close()

    def test_four_room_indoor_house_end_to_end_zero_collisions(self):
        """Headless integration test: quadruped navigates Living Room -> Room 4 with 0 collisions,
        discovering unmapped props via 0.800 m proximity rays and avoiding 3 moving dynamic obstacles.
        """
        env, outcome = run_indoor_house_navigation(gui=False, realtime=False, live_gemini=False)
        try:
            self.assertEqual(env.scene_mode, "indoor_house")
            self.assertEqual(len(env.patrolling_obstacles), 3)
            self.assertTrue(outcome.reached_goal, f"Failed to reach Room 4: {outcome.reason}")
            self.assertEqual(env.agent_position, env.INDOOR_GOAL)
            self.assertEqual(env.room_name_at(env.agent_position), "ROOM 4 (GOAL)")
            self.assertEqual(outcome.failed_moves, 0)
            # Both unmapped Living Room / Room 4 doorway props or dynamic encounters triggered clean replans
            self.assertGreaterEqual(len(env._detected_obstacles), 1)
            self.assertGreaterEqual(len(outcome.recoveries), 1)
        finally:
            env.close()


def run_interactive_demo() -> None:
    print("\n" + "=" * 68)
    print("  REROUTE 4-ROOM INDOOR FLOORPLAN & DYNAMIC OBSTACLE BENCHMARK")
    print("  Start: LIVING ROOM (1, 10)  --->  Target: ROOM 4 - GOAL (10, 2)")
    print("  Static Props: Sofa, Coffee Table, Console + 2 Unmapped Obstacles")
    print("  Moving Bodies: Robot Vacuum, Hallway Cart, Pedestrian Cylinder")
    print("=" * 68)

    env = None
    try:
        t0 = time.time()
        env, outcome = run_indoor_house_navigation(gui=True, realtime=True, live_gemini=True)
        elapsed = round(time.time() - t0, 2)
        print("\n" + "-" * 68)
        print(f"  BENCHMARK COMPLETE | Goal Reached: {outcome.reached_goal} ({outcome.reason})")
        print(f"  Final Zone: {env.room_name_at(env.agent_position)} at {env.agent_position}")
        print(f"  Verified Moves: {outcome.successful_moves} | Collisions/Failed Moves: {outcome.failed_moves}")
        print(f"  Unmapped Props Discovered via 0.800m Sensor: {sorted(env._detected_obstacles)}")
        print(f"  Dynamic/Sensor Replans Executed: {len(outcome.recoveries)} | Elapsed: {elapsed}s")
        print("-" * 68)
        try:
            input("\nPress ENTER to close the 4-room simulator...")
        except EOFError:
            pass
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    run_interactive_demo()

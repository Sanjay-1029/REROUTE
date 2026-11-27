"""End-to-end audit regression suite covering all 7 stress scenarios and Gemini SDK integration."""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pybullet as p

from adaptive_learning import AdaptiveOutcomeMemory
from agent import AutonomousAgent
from decision_pipeline import run_decision_pipeline
from environment import Environment
import llm_reasoning_adapter as gemini_adapter
from outcome_verifier import VerificationState
from pathfinder import astar_search
from pybullet_environment import PyBulletEnvironment
import run_pybullet_live_demo
from simulation_controller import SimulationController, reroute_decision_policy
from vision_engine import VisionEngine


def _mock_gemini_client_returning(action: str, alt: str = "GATHER_INFORMATION", conf: float = 0.85):
    client = MagicMock()
    payload = {
        "recommended_action": action,
        "alternative_action": alt,
        "target_coordinates": [9, 9],
        "parameters": {"wait_ticks": None, "reobserve_sensors": action == "GATHER_INFORMATION", "avoid_cells": []},
        "confidence": conf,
        "reason": f"Mocked Gemini structured output selecting {action}.",
        "required_checks": ["Verify cell occupancy prior to actuation."],
        "visual_summary": "Simulated hallway view.",
        "uncertainties": ["2D image coordinates uncalibrated."],
    }
    client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(payload), parsed=None)
    return client


class RerouteAuditRegressionTests(unittest.TestCase):
    """Promoted 7-scenario engineering audit stress tests compatible with `unittest discover`."""

    def test_scenario_1_baseline_velocity_zeroing_and_lazy_vision(self):
        env = PyBulletEnvironment(
            width=10,
            height=10,
            agent_position=(0, 0),
            goal_position=(9, 9),
            gui=False,
            realtime=False,
        )
        try:
            agent = AutonomousAgent(
                environment=env,
                algorithm="astar",
                recovery_mode="m11",
                decision_policy=reroute_decision_policy,
                logger=lambda _: None,
            )
            outcome = agent.run()
            self.assertTrue(outcome.reached_goal)
            self.assertEqual(outcome.successful_moves, 18)
            lin_vel, _ = p.getBaseVelocity(env.robot_id, physicsClientId=env.client)
            residual_speed = math.hypot(lin_vel[0], lin_vel[1])
            self.assertAlmostEqual(residual_speed, 0.0, places=5)
        finally:
            env.close()

        # VisionEngine imports and processes images without ultralytics installed
        engine = VisionEngine()
        if os.path.isfile("test_image.jpg"):
            img = engine.load_image("test_image.jpg")
            state = engine.build_environment_state(img)
            self.assertIn("perception_status", state)

    def test_scenario_2_exact_ray_math_sensor_noise_and_safety_action_reachability(self):
        env = PyBulletEnvironment(
            width=6,
            height=6,
            agent_position=(0, 0),
            goal_position=(5, 5),
            obstacles=[(1, 0)],
            gui=False,
            realtime=False,
        )
        try:
            clean = env.read_proximity_sensors()
            self.assertEqual(clean["front"], 0.800)

            rng = random.Random(7)
            sensor_calls = 0

            def noisy_reader():
                nonlocal sensor_calls
                sensor_calls += 1
                return {
                    k: round(max(0.0, v + rng.uniform(-1.2, 1.2)), 3)
                    for k, v in clean.items()
                }

            env.read_proximity_sensors = noisy_reader
            agent = AutonomousAgent(
                environment=env,
                algorithm="astar",
                recovery_mode="m11",
                decision_policy=reroute_decision_policy,
                logger=lambda _: None,
            )
            outcome = agent.run()
            self.assertGreater(sensor_calls, 0)
            self.assertTrue(outcome.reached_goal)
        finally:
            env.close()

        # Verify GATHER_INFORMATION and REQUEST_HUMAN_HELP trigger reliably under high uncertainty / dead ends
        uncertain_ctx = {
            "failure_type": "MOVEMENT_BLOCKED",
            "diagnosis": "INSUFFICIENT_INFORMATION",
            "confidence": 0.25,
            "safe_alternative_route": True,
            "obstacles_known": False,
            "path_blocked": True,
            "recovery_history": [],
            "environment_state": {"agent_position": (0, 0), "goal_position": (4, 4), "obstacles": ()},
        }
        gather_res = run_decision_pipeline(
            uncertain_ctx,
            recommendation_provider=lambda ctx: gemini_adapter.deterministic_local_fallback(ctx),
        )
        self.assertEqual(gather_res["status"], "EVALUATED")
        self.assertEqual(gather_res["selected_action"], "GATHER_INFORMATION")

        trapped_after_gather_ctx = {
            "failure_type": "NO_ROUTE",
            "diagnosis": "NO_VALID_ROUTE",
            "confidence": 0.30,
            "safe_alternative_route": False,
            "obstacles_known": True,
            "path_blocked": True,
            "temporary_obstacle": False,
            "recovery_history": ["GATHER_INFORMATION"],
            "environment_state": {"agent_position": (1, 1), "goal_position": (4, 4), "obstacles": ((0, 1), (2, 1), (1, 0), (1, 2))},
        }
        human_res = run_decision_pipeline(
            trapped_after_gather_ctx,
            recommendation_provider=lambda ctx: gemini_adapter.deterministic_local_fallback(ctx),
        )
        self.assertEqual(human_res["status"], "EVALUATED")
        self.assertEqual(human_res["selected_action"], "REQUEST_HUMAN_HELP")

    def test_scenario_3_sealed_dead_end_bounds_collision_state_and_scaling(self):
        # 3A: Sealed U-pocket terminates cleanly within max_recovery_attempts (no infinite loop, 0 wasted WAIT ticks)
        mem = AdaptiveOutcomeMemory()
        for i in range(5):
            mem.ingest([
                SimpleNamespace(
                    attempt_id=f"seed-{i}",
                    decision=SimpleNamespace(action="GATHER_INFORMATION"),
                    diagnosis=SimpleNamespace(cause="NO_VALID_ROUTE"),
                    verification_states=(VerificationState.ACTION_EXECUTED, VerificationState.OBSERVATION_REFRESHED),
                    succeeded=True,
                )
            ])
        trapped_env = Environment(
            width=6,
            height=6,
            agent_position=(1, 1),
            goal_position=(5, 5),
            obstacles=[(0, 1), (2, 1), (1, 0), (1, 2)],
        )
        trapped_agent = AutonomousAgent(
            trapped_env,
            algorithm="astar",
            max_recovery_attempts=3,
            recovery_mode="m11",
            decision_policy=reroute_decision_policy,
            adaptive_memory=mem,
            logger=lambda _: None,
        )
        trapped_out = trapped_agent.run(max_steps=10)
        self.assertFalse(trapped_out.reached_goal)
        self.assertEqual(trapped_out.reason, "no_route")
        self.assertLessEqual(len(trapped_out.recoveries), 4)
        self.assertEqual(sum(r.ticks_spent for r in trapped_out.recoveries), 0)

        # 3B: Dynamic obstacle moving onto agent cell records structured CollisionState instead of ValueError
        col_env = Environment(width=5, height=5, agent_position=(0, 0), goal_position=(4, 4), obstacles=[])
        col_env.add_dynamic_obstacle((1, 1))
        col_env.schedule_obstacle_event(2, "move", (1, 1), destination=(0, 1))
        col_agent = AutonomousAgent(
            col_env,
            algorithm="astar",
            recovery_mode="m11",
            decision_policy=reroute_decision_policy,
            logger=lambda _: None,
        )
        col_out = col_agent.run()
        self.assertTrue(col_out.reached_goal)
        self.assertIsNotNone(col_env.collision_state)
        self.assertEqual(col_env.collision_state.occupied_by, "agent")

        # 3C: 60x60 serpentine maze executes in < 250 ms (was 957 ms before get_state caching)
        size = 60
        obstacles = [
            (x, y)
            for x in range(1, size - 1, 2)
            for y in range(size)
            if y != (size - 1 if ((x // 2) % 2 == 0) else 0)
        ]
        t0 = time.perf_counter()
        maze_env = Environment(size, size, (0, 0), (size - 1, size - 1), obstacles)
        maze_out = AutonomousAgent(maze_env, algorithm="astar", recovery_mode="m11", logger=lambda _: None).run(max_steps=size * size)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(maze_out.reached_goal)
        self.assertLess(elapsed_ms, 250.0)

    def test_scenario_4_gemini_mocked_faults_alternative_promotion_and_cancellation_token(self):
        # 4A: Mocked Gemini Client structured output + alternative_action promotion
        bad_primary_client = _mock_gemini_client_returning(action="CONTINUE", alt="REPLAN", conf=0.82)
        blocked_ctx = {
            "failure_type": "MOVEMENT_BLOCKED",
            "diagnosis": "PERSISTENT_OBSTACLE",
            "confidence": 0.80,
            "safe_alternative_route": True,
            "obstacles_known": True,
            "path_blocked": True,
            "environment_state": {"agent_position": (0, 0), "goal_position": (9, 9), "obstacles": ((0, 1),)},
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "mock-key", "REROUTE_IMAGE_PATH": ""}, clear=False):
            res = run_decision_pipeline(
                blocked_ctx,
                recommendation_provider=lambda c: gemini_adapter.get_recovery_recommendation(c, client=bad_primary_client),
            )
        self.assertEqual(res["status"], "EVALUATED")
        self.assertEqual(res["selected_action"], "REPLAN")

        # 4B: Offline / Rate-Limit fallback on Gemini client error
        rate_limited_client = MagicMock()
        rate_limited_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        env = Environment()
        env.schedule_obstacle_event(1, "add", (0, 1))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "mock-key", "REROUTE_IMAGE_PATH": ""}, clear=False):
            agent = AutonomousAgent(
                env,
                algorithm="astar",
                recovery_mode="m11",
                decision_policy=lambda c: run_decision_pipeline(
                    c,
                    recommendation_provider=lambda ctx: gemini_adapter.get_recovery_recommendation(ctx, client=rate_limited_client),
                ),
                logger=lambda _: None,
            )
            out = agent.run()
        self.assertTrue(out.reached_goal)

        # 4C: SimulationController Event cancellation token prevents stale cancelled thread from corrupting new run
        def slow_provider(ctx):
            time.sleep(0.35)
            return gemini_adapter.deterministic_local_fallback(ctx)

        with patch.dict(os.environ, {"REROUTE_DISABLE_PERSISTENCE": "1"}, clear=False):
            with patch("simulation_controller.get_recovery_recommendation", side_effect=slow_provider):
                ctrl = SimulationController(live_reasoning=True)
                ctrl.set_speed(20.0)
                ctrl.start("M4 obstacle appears", start_paused=False)
                first_cancel = ctrl._cancel_event
                time.sleep(0.08)
                ctrl.reset("Default navigation")
                self.assertTrue(first_cancel.is_set())
                self.assertEqual(ctrl.get_snapshot().scenario, "Default navigation")
                self.assertEqual(ctrl.get_snapshot().status, "READY")

    def test_scenario_5_shape_reuse_and_multi_episode_adaptive_memory(self):
        created_shapes = 0
        orig_create_col = p.createCollisionShape

        def spy_create_col(*args, **kwargs):
            nonlocal created_shapes
            created_shapes += 1
            return orig_create_col(*args, **kwargs)

        with patch.object(p, "createCollisionShape", side_effect=spy_create_col):
            env = PyBulletEnvironment(width=5, height=5, agent_position=(0, 0), goal_position=(4, 4), obstacles=[], gui=False, realtime=False)
            try:
                shapes_at_init = created_shapes  # 1 obstacle box shape + 1 robot cylinder shape = 2
                env.add_dynamic_obstacle((2, 2))
                pos = (2, 2)
                for _ in range(30):
                    nxt = (2, 3) if pos == (2, 2) else (2, 2)
                    env.move_dynamic_obstacle(pos, nxt)
                    pos = nxt
                self.assertEqual(created_shapes, shapes_at_init)
            finally:
                env.close()

        # Multi-episode AdaptiveOutcomeMemory records all 5 consecutive episodes (no recovery-001 collision)
        memory = AdaptiveOutcomeMemory(persistent=False)
        for _ in range(5):
            ep_env = Environment()
            ep_env.schedule_obstacle_event(1, "add", (0, 1))
            AutonomousAgent(
                ep_env,
                algorithm="astar",
                recovery_mode="m11",
                decision_policy=reroute_decision_policy,
                adaptive_memory=memory,
                logger=lambda _: None,
            ).run()
        self.assertEqual(memory.total_verified_outcomes, 5)

    def test_scenario_6_sub_9x8_grid_transient_context_and_eof_cleanup(self):
        small_env = Environment(width=8, height=8, agent_position=(0, 0), goal_position=(7, 7))
        self.assertEqual(small_env.width, 8)
        self.assertNotIn((8, 7), set(map(tuple, small_env.obstacles)))

        captured = []

        def spy_policy(ctx):
            captured.append(dict(ctx))
            return reroute_decision_policy(ctx, live_reasoning=False)

        trans_env = Environment()
        trans_env.set_transient_move_failures(1)
        trans_out = AutonomousAgent(
            trans_env,
            algorithm="astar",
            recovery_mode="m11",
            decision_policy=spy_policy,
            logger=lambda _: None,
        ).run()
        self.assertTrue(trans_out.reached_goal)
        self.assertFalse(captured[0]["path_blocked"])
        self.assertIn("temporary_obstacle", captured[0])

        # Verify run_pybullet_live_demo closes PyBullet client even when input() raises EOFError
        clients = []
        orig_init = PyBulletEnvironment.__init__

        def spy_init(self_env, *a, **kw):
            kw["gui"] = False
            kw["realtime"] = False
            orig_init(self_env, *a, **kw)
            clients.append(self_env.client)

        with patch.object(PyBulletEnvironment, "__init__", spy_init):
            with patch("builtins.input", side_effect=EOFError("EOF")):
                with patch("run_pybullet_live_demo.Path.write_text"):
                    with patch.object(sys, "argv", ["run_pybullet_live_demo.py"]):
                        run_pybullet_live_demo.main()
        self.assertTrue(clients)
        self.assertEqual(p.isConnected(clients[-1]), 0)

    def test_scenario_7_unmapped_physical_obstacle_sensor_fusion_detour(self):
        env = PyBulletEnvironment(
            width=5,
            height=5,
            agent_position=(0, 0),
            goal_position=(0, 4),
            obstacles=[],
            gui=False,
            realtime=False,
        )
        try:
            # Place unmapped physical body directly on straight path at (0, 1)
            env._create_obstacle((0, 1))
            agent = AutonomousAgent(
                environment=env,
                algorithm="astar",
                max_recovery_attempts=3,
                recovery_mode="m11",
                decision_policy=reroute_decision_policy,
                logger=lambda _: None,
            )
            outcome = agent.run(max_steps=15)
            self.assertTrue(outcome.reached_goal)
            self.assertEqual(outcome.failed_moves, 0)
            self.assertIn((0, 1), env._detected_obstacles)
        finally:
            env.close()

    def test_optional_live_gemini_smoke(self):
        if not gemini_adapter.has_valid_api_key():
            self.skipTest("GEMINI_API_KEY not set in environment; skipping live Gemini smoke call.")
        res = gemini_adapter.get_recovery_recommendation(
            {
                "failure_type": "MOVEMENT_BLOCKED",
                "path_blocked": True,
                "safe_alternative_route": True,
                "obstacles_known": True,
                "confidence": 0.80,
                "environment_state": {"agent_position": [0, 0], "goal_position": [9, 9]},
            },
            timeout=10.0,
            fallback_on_error=False,
        )
        self.assertIn(res["recommended_action"], gemini_adapter.GEMINI_ACTIONS)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

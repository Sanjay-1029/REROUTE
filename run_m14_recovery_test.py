"""M14 PyBullet recovery validation script with safe resource cleanup."""
from __future__ import annotations

from agent import AutonomousAgent
from pybullet_environment import PyBulletEnvironment
from simulation_controller import reroute_decision_policy


def main(headless: bool = False) -> None:
    env = PyBulletEnvironment(gui=not headless, realtime=not headless)
    try:
        env.set_transient_move_failures(1)
        agent = AutonomousAgent(
            environment=env,
            algorithm="astar",
            recovery_mode="m11",
            decision_policy=reroute_decision_policy,
        )
        result = agent.run()
        print("\n========== M14 RECOVERY VALIDATION ==========")
        print("Goal reached:", result.reached_goal)
        print("Reason:", result.reason)
        print("Final position:", env.agent_position)
        print("Successful moves:", result.successful_moves)
        print("Failed moves:", result.failed_moves)
        print("Recovery records:", len(result.recoveries))
        for recovery in result.recoveries:
            print(recovery)
        print("=============================================")
        if not headless:
            try:
                input("\nPress ENTER to close simulator...")
            except EOFError:
                pass
    finally:
        env.close()


if __name__ == "__main__":
    main()

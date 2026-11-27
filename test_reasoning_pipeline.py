"""Controlled reasoning-to-validation check using `llm_reasoning_adapter`."""
from __future__ import annotations

from llm_reasoning_adapter import get_recovery_recommendation
from recommendation_validator import validate_recommendation


def main() -> None:
    context = {
        "failure_type": "MOVEMENT_BLOCKED",
        "failure_evidence": ["Forward movement blocked by a dynamic obstacle."],
        "diagnosis": "Current route is blocked.",
        "confidence": 0.90,
        "environment_state": {
            "agent_position": [2, 3],
            "goal_position": [8, 8],
            "obstacle_position": [3, 3],
        },
        "safe_alternative_route": True,
        "obstacles_known": True,
        "path_blocked": True,
        "recovery_history": [],
    }

    print("1. Sending situation to Gemini reasoning adapter...")
    recommendation = get_recovery_recommendation(context)
    print("\n2. Gemini / Fallback Recommendation:")
    print(recommendation)

    print("\n3. Validating recommendation...")
    is_valid, message = validate_recommendation(recommendation, context)
    print("\n4. Validation Result:")
    print("Valid:", is_valid)
    print("Message:", message)


if __name__ == "__main__":
    main()

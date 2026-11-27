"""Make a single multimodal Gemini reasoning request (with deterministic local fallback if offline)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_reasoning_adapter import get_configured_model, get_recovery_recommendation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send one image plus navigation context to Gemini."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to one local JPEG, PNG, WEBP, or GIF scene image.",
    )
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    context = {
        "test_type": "single_live_multimodal_validation",
        "agent_position": [0, 0],
        "goal_position": [9, 9],
        "grid_dimensions": [10, 10],
        "known_obstacles": [[0, 1]],
        "current_route": [[0, 0], [0, 1], [0, 2]],
        "failure_type": "MOVEMENT_BLOCKED",
        "path_blocked": True,
        "safe_alternative_route": True,
        "obstacles_known": True,
        "confidence": 0.75,
        "situation": (
            "The next planned cell is reported blocked. Inspect the attached image, "
            "compare visible evidence with the structured state, and recommend a "
            "safe recovery action. Do not infer metric distances or grid coordinates "
            "from image-relative positions."
        ),
        "image_path": str(image_path),
    }

    print(f"GEMINI TEST ({get_configured_model()}): requesting single multimodal evaluation.")
    print(f"Image: {image_path.name} ({image_path.stat().st_size:,} bytes)")
    result = get_recovery_recommendation(context, image_path=image_path)
    print("\nGEMINI REASONING RESPONSE:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("\nCompleted. This script does not execute the recommended action.")


if __name__ == "__main__":
    main()

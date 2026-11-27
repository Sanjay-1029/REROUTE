"""Controlled single-image multimodal reasoning check via `llm_reasoning_adapter`."""
from __future__ import annotations

import json
from pathlib import Path

from llm_reasoning_adapter import get_recovery_recommendation
from visual_evidence import assess_visual_evidence


def main() -> None:
    image_path = Path("test_image.jpg").resolve()

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    context = {
        "task": "Identify environmental obstacles and assess navigation safety.",
        "agent_status": "STATIONARY",
        "current_position": "Unknown",
        "visual_observations": [],
        "perception_status": "IMAGE_READY_FOR_GEMINI",
        "confidence": 0.40,
        "known_constraints": [
            "Do not invent navigation coordinates.",
            "Do not execute movement.",
            "Distinguish visible evidence from assumptions.",
        ],
    }

    print("\nREROUTE M4: MULTIMODAL VISUAL REASONING TEST (GEMINI)")
    print("Image:", image_path.name)

    recommendation = get_recovery_recommendation(
        context,
        image_path=image_path,
    )

    print("GEMINI RECOMMENDATION")
    print(json.dumps(recommendation, indent=2))

    if recommendation.get("_reroute_visual_analysis_completed"):
        context["perception_status"] = "IMAGE_ANALYZED"
        context["visual_observations"] = [recommendation.get("visual_summary", "")]

    evidence = assess_visual_evidence(context, recommendation)

    print("\nVISUAL EVIDENCE ASSESSMENT")
    print(json.dumps(evidence, indent=2))

    print("\nSAFETY CHECK")
    print("Recommendation received:", True)
    print("Action executed:", False)
    print("Agent movement:", False)
    print("Navigation coordinates verified:", evidence["navigation_coordinates_verified"])
    print("\nM4 CONTROLLED TEST COMPLETED")


if __name__ == "__main__":
    main()

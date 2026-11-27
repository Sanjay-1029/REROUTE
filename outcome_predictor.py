"""Context-aware recovery outcome estimates with calibrated uncertainty handling."""

from __future__ import annotations

from collections import defaultdict
import math
from math import sqrt

ALLOWED_ACTIONS = {
    "REPLAN",
    "WAIT",
    "RETRY",
    "CONTINUE",
    "GATHER_INFORMATION",
    "REQUEST_HUMAN_HELP",
}


def build_action_statistics(results):
    statistics = defaultdict(lambda: {"success": 0, "failure": 0})

    for trial in results:
        for action, succeeded in getattr(trial, "recovery_outcomes", ()):
            if action in ALLOWED_ACTIONS and action != "REQUEST_HUMAN_HELP":
                statistics[action]["success" if succeeded else "failure"] += 1

    return {action: dict(counts) for action, counts in statistics.items()}


def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0

    p = successes / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return max(0.0, (centre - margin) / denominator)


def _is_high_uncertainty(state: dict, uncertainties: list) -> bool:
    diag_conf = state.get("confidence")
    model_conf = state.get("model_confidence")
    low_diag = isinstance(diag_conf, (int, float)) and not isinstance(diag_conf, bool) and math.isfinite(diag_conf) and diag_conf < 0.45
    low_model = isinstance(model_conf, (int, float)) and not isinstance(model_conf, bool) and math.isfinite(model_conf) and model_conf < 0.45
    sensor_noise = bool(state.get("sensor_noise_detected", False))
    obstacles_unknown = state.get("obstacles_known") is False
    heavy_visual_uncertainty = len(uncertainties) >= 3 and (low_diag or low_model)
    return bool(low_diag or low_model or sensor_noise or obstacles_unknown or heavy_visual_uncertainty)


def predict_outcome(action, environment_state, statistics):
    """Return a conservative estimate with feasibility, uncertainty gating, and evidence."""
    if action not in ALLOWED_ACTIONS:
        return {
            "success_probability": 0.0,
            "lower_confidence_bound": 0.0,
            "risk_level": "HIGH",
            "expected_result": "Unsupported action.",
            "observations": 0,
            "feasible": False,
        }

    state = environment_state or {}
    recovery_history = state.get("recovery_history", ())
    if not isinstance(recovery_history, (list, tuple)):
        recovery_history = ()
    gather_already_attempted = "GATHER_INFORMATION" in recovery_history

    feasible = True
    constraint = "No immediate constraint detected."
    has_temp_obstacle = bool(state.get("temporary_obstacle", state.get("obstacle_temporary", False)))

    # Navigation safety constraints
    if action == "REPLAN" and not state.get("safe_alternative_route", False):
        feasible = False
        constraint = "No safe alternative route is confirmed."
    elif action == "REPLAN" and state.get("obstacles_known") is False:
        feasible = False
        constraint = "Obstacle map is incomplete; gather information before replanning."
    elif action in {"RETRY", "CONTINUE"} and state.get("path_blocked", False):
        feasible = False
        constraint = f"The target path is still blocked; {action.lower()} is unsafe."
    elif action == "WAIT":
        if state.get("wait_budget_exhausted", False):
            feasible = False
            constraint = "Wait budget is exhausted."
        elif not has_temp_obstacle and state.get("obstacles_known") is True and not state.get("safe_alternative_route", True):
            feasible = False
            constraint = "Obstacle is confirmed persistent with no detour; waiting cannot clear it."
        elif not has_temp_obstacle:
            constraint = "No temporary-obstacle evidence; waiting benefit is uncertain."
    elif action == "GATHER_INFORMATION" and gather_already_attempted:
        feasible = False
        constraint = "Information was already gathered without resolving the obstruction."
    elif action == "REQUEST_HUMAN_HELP":
        constraint = "Safe escalation option; holds position safely for operator assistance."

    # Inspect structured visual evidence
    visual_evidence = state.get("visual_evidence", {})
    if not isinstance(visual_evidence, dict):
        visual_evidence = {}

    evidence_status = visual_evidence.get("evidence_status", "NO_VERIFIED_VISUAL_INPUT")
    uncertainties = visual_evidence.get("uncertainties", [])
    if not isinstance(uncertainties, list):
        uncertainties = []

    analysis_completed = evidence_status == "VISUAL_EVIDENCE_ANALYZED"
    visual_warning = ""
    if not analysis_completed:
        visual_warning = " Visual analysis is unavailable or incomplete."
    elif uncertainties:
        visual_warning = f" Visual analysis contains {len(uncertainties)} unresolved uncertainties."

    uncertainty_reason = ""
    if uncertainties or not analysis_completed:
        if action == "RETRY":
            if not state.get("path_blocked", False):
                feasible = False
                uncertainty_reason = "Retry requires sufficient environmental evidence to confirm that the path is clear."
        elif action == "CONTINUE":
            if state.get("sensor_noise_detected", False) or state.get("obstacles_known") is False:
                feasible = False
                uncertainty_reason = "Continue requires consistent proximity/map evidence."
        elif action == "REPLAN":
            if not state.get("safe_alternative_route", False):
                feasible = False
                uncertainty_reason = "Replanning requires a confirmed safe alternative route."
        elif action == "WAIT":
            if not has_temp_obstacle:
                uncertainty_reason = "Waiting may be appropriate, but temporary-obstacle evidence is missing."
        elif action == "GATHER_INFORMATION":
            uncertainty_reason = "Gather information to reduce uncertainty before acting."
        elif action == "REQUEST_HUMAN_HELP":
            uncertainty_reason = "Human assistance remains available despite visual uncertainty."

    counts = statistics.get(action, {})
    successes = int(counts.get("success", 0))
    failures = int(counts.get("failure", 0))
    total = successes + failures

    if total == 0:
        probability = 0.5
        lower = 0.0
        risk = "UNKNOWN"
        expected = "No historical observations; probability is an uninformative prior, not evidence."
    else:
        probability = (successes + 1) / (total + 2)
        lower = _wilson_lower_bound(successes, total)
        risk = "LOW" if lower >= 0.60 else "MEDIUM" if lower >= 0.30 else "HIGH"
        expected = f"Historical estimate from {total} observations ({successes} successes, {failures} failures)."

    # High-uncertainty epistemic gating: prioritize GATHER_INFORMATION first, then REQUEST_HUMAN_HELP if unresolved
    high_uncertainty = _is_high_uncertainty(state, uncertainties)
    if feasible and high_uncertainty and total > 0:
        if action == "GATHER_INFORMATION" and not gather_already_attempted:
            risk = "LOW"
            lower = max(lower, 0.68)
            probability = max(probability, 0.86)
            uncertainty_reason = "High epistemic/sensor uncertainty; active re-observation is prioritized."
        elif action in {"REPLAN", "WAIT", "RETRY", "CONTINUE"}:
            if risk == "LOW":
                risk = "MEDIUM"
            uncertainty_reason = (uncertainty_reason + " Motion risk elevated due to high state uncertainty.").strip()
        elif action == "REQUEST_HUMAN_HELP" and gather_already_attempted:
            risk = "LOW" if not state.get("safe_alternative_route", False) else "MEDIUM"
            lower = max(lower, 0.62 if risk == "LOW" else 0.40)

    if not feasible:
        risk = "HIGH"
        probability = 0.0
        lower = 0.0

    return {
        "success_probability": round(probability, 3),
        "lower_confidence_bound": round(lower, 3),
        "risk_level": risk,
        "expected_result": f"{expected} {constraint} {visual_warning} {uncertainty_reason}".strip(),
        "observations": total,
        "feasible": feasible,
        "visual_evidence_status": evidence_status,
        "visual_uncertainty_count": len(uncertainties),
        "uncertainty_reason": uncertainty_reason,
    }

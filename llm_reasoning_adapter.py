"""Gemini API reasoning adapter (`google-genai`) with Pydantic structured outputs and deterministic fallback."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator

load_dotenv()

DEFAULT_MODEL = "gemini-4-hydrogen"
ULTRA_LOW_LATENCY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_INLINE_IMAGE_BYTES = 50_000_000

GEMINI_ACTIONS = ("REPLAN", "GATHER_INFORMATION", "REQUEST_HUMAN_HELP", "CONTINUE")
ALLOWED_ACTIONS = {
    "REPLAN",
    "GATHER_INFORMATION",
    "REQUEST_HUMAN_HELP",
    "CONTINUE",
    "WAIT",
    "RETRY",
}
SUPPORTED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/gif"}

GeminiActionLiteral = Literal["REPLAN", "GATHER_INFORMATION", "REQUEST_HUMAN_HELP", "CONTINUE"]


class ActionParameters(BaseModel):
    """Structured execution parameters accompanying a REROUTE action."""

    wait_ticks: int | None = Field(
        default=None,
        ge=0,
        le=20,
        description="Optional bounded wait duration in simulation ticks.",
    )
    reobserve_sensors: bool = Field(
        default=False,
        description="Whether proximity and visual sensors must be re-polled before moving.",
    )
    avoid_cells: list[list[int]] = Field(
        default_factory=list,
        description="Optional [x, y] grid coordinates flagged for avoidance if calibrated.",
    )


class RerouteRecommendationSchema(BaseModel):
    """Strict Pydantic schema enforced via Gemini Structured Outputs."""

    recommended_action: GeminiActionLiteral = Field(
        description="Primary recovery or continuation action to execute."
    )
    alternative_action: GeminiActionLiteral = Field(
        description="Safe fallback action if primary action fails validation."
    )
    target_coordinates: list[int] | None = Field(
        default=None,
        description="Target [x, y] grid coordinate from structured state, or null if unknown.",
    )
    parameters: ActionParameters = Field(
        default_factory=ActionParameters,
        description="Structured action parameters.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Calibrated epistemic confidence score between 0.0 and 1.0.",
    )
    reason: str = Field(
        min_length=1,
        description="Concise evidence-grounded explanation distinguishing observations from unknowns.",
    )
    required_checks: list[str] = Field(
        min_length=1,
        description="Non-empty list of concrete safety verification checks before execution.",
    )
    visual_summary: str = Field(
        default="No image supplied.",
        description="Summary of visual observations, or 'No image supplied.' when text-only.",
    )
    uncertainties: list[str] = Field(
        default_factory=list,
        description="Remaining environmental or perceptual uncertainties.",
    )

    @field_validator("confidence")
    @classmethod
    def _validate_finite_confidence(cls, value: float) -> float:
        if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("Confidence must be a finite number between 0.0 and 1.0.")
        return round(float(value), 4)

    @field_validator("reason")
    @classmethod
    def _validate_reason(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Reason must be non-empty text.")
        return cleaned

    @field_validator("required_checks")
    @classmethod
    def _validate_checks(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("required_checks must contain at least one non-empty string.")
        return cleaned

    @field_validator("target_coordinates")
    @classmethod
    def _validate_coordinates(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if len(value) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            raise ValueError("target_coordinates must be null or [x, y] integer coordinates.")
        return [int(value[0]), int(value[1])]


def get_configured_model() -> str:
    """Return active Gemini model name from GEMINI_MODEL or default `gemini-4-hydrogen`."""
    configured = (os.getenv("GEMINI_MODEL") or "").strip()
    return configured or DEFAULT_MODEL


def has_valid_api_key(api_key: str | None = None) -> bool:
    """Return True when a non-placeholder GEMINI_API_KEY is available."""
    key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY") or "").strip()
    return bool(key) and key.lower() not in {"your_key_here", "none", "null", "placeholder"}


def _load_image_bytes_and_mime(
    image_path: str | os.PathLike[str] | None,
    image_data_url: str | None,
) -> tuple[bytes, str] | None:
    if image_data_url:
        if not isinstance(image_data_url, str) or not image_data_url.startswith("data:image/"):
            raise ValueError("image_data_url must be a valid image data URL.")
        header, _, b64_payload = image_data_url.partition(",")
        if ";base64" not in header or not b64_payload:
            raise ValueError("image_data_url must be base64-encoded.")
        mime_type = header.split(":", 1)[1].split(";", 1)[0].strip().lower()
        if mime_type not in SUPPORTED_IMAGE_MIMES:
            raise ValueError(f"Unsupported image MIME type: {mime_type}")
        raw = base64.b64decode(b64_payload)
        if not raw:
            raise ValueError("Decoded image_data_url is empty.")
        if len(raw) > MAX_INLINE_IMAGE_BYTES:
            raise ValueError(f"Image exceeds {MAX_INLINE_IMAGE_BYTES:,}-byte inline limit.")
        return raw, mime_type

    if image_path:
        path = Path(image_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"REROUTE image not found: {path}")
        size = path.stat().st_size
        if size <= 0:
            raise ValueError("REROUTE image is empty.")
        if size > MAX_INLINE_IMAGE_BYTES:
            raise ValueError(f"Image exceeds the {MAX_INLINE_IMAGE_BYTES:,}-byte inline limit.")
        mime_type, _ = mimetypes.guess_type(path.name)
        if mime_type not in SUPPORTED_IMAGE_MIMES:
            raise ValueError("Unsupported image format. Use JPEG, PNG, WEBP, or GIF.")
        return path.read_bytes(), mime_type

    return None


def deterministic_local_fallback(
    context: dict[str, Any],
    fallback_reason: str = "GEMINI_API_KEY not configured; using deterministic local policy.",
    model_name: str | None = None,
) -> dict[str, Any]:
    """Deterministic, uncertainty-calibrated local fallback when Gemini API is offline or unset."""
    env_state = context.get("environment_state") if isinstance(context.get("environment_state"), dict) else {}
    goal_pos = env_state.get("goal_position") or context.get("goal_position")
    target_coords: list[int] | None = None
    if isinstance(goal_pos, (list, tuple)) and len(goal_pos) == 2 and all(isinstance(v, int) for v in goal_pos):
        target_coords = [int(goal_pos[0]), int(goal_pos[1])]

    path_blocked = bool(context.get("path_blocked", False))
    safe_alt = bool(context.get("safe_alternative_route", False))
    obstacles_known = bool(context.get("obstacles_known", True))
    sensor_noise = bool(context.get("sensor_noise_detected", False))
    diag_conf = context.get("confidence", 0.75)
    if not isinstance(diag_conf, (int, float)) or isinstance(diag_conf, bool) or not math.isfinite(diag_conf):
        diag_conf = 0.50

    history = context.get("recovery_history") if isinstance(context.get("recovery_history"), list) else []
    gather_done = "GATHER_INFORMATION" in history
    high_uncertainty = diag_conf < 0.45 or not obstacles_known or sensor_noise

    if high_uncertainty and not gather_done:
        action: GeminiActionLiteral = "GATHER_INFORMATION"
        alt: GeminiActionLiteral = "REPLAN" if safe_alt else "REQUEST_HUMAN_HELP"
        conf = max(0.35, min(0.65, float(diag_conf) + 0.15))
        reason = "Environmental or sensor uncertainty is elevated; re-observing before committing to motion."
        params = ActionParameters(reobserve_sensors=True)
        checks = ["Poll proximity and visual sensors to verify adjacent cell occupancy."]
    elif path_blocked and safe_alt:
        action = "REPLAN"
        alt = "GATHER_INFORMATION" if not gather_done else "REQUEST_HUMAN_HELP"
        conf = max(0.65, min(0.90, float(diag_conf)))
        reason = "Planned cell is obstructed and structured map state confirms a viable alternative route."
        params = ActionParameters(reobserve_sensors=False)
        checks = ["Verify replanned A* route avoids all known and sensor-detected obstacles."]
    elif not path_blocked and safe_alt:
        action = "CONTINUE"
        alt = "REPLAN"
        conf = max(0.60, min(0.88, float(diag_conf)))
        reason = "Target cell is clear in current state; safe continuation along verified route is supported."
        params = ActionParameters(reobserve_sensors=True)
        checks = ["Confirm target cell remains clear prior to movement execution."]
    elif not gather_done:
        action = "GATHER_INFORMATION"
        alt = "REQUEST_HUMAN_HELP"
        conf = 0.50
        reason = "No confirmed alternative route; refreshing observations once before escalating."
        params = ActionParameters(reobserve_sensors=True)
        checks = ["Re-scan surrounding grid cells for obstacle clearance."]
    else:
        action = "REQUEST_HUMAN_HELP"
        alt = "GATHER_INFORMATION"
        conf = 0.80
        reason = "No safe autonomous route is available after observation refresh; escalating safely."
        params = ActionParameters(reobserve_sensors=False)
        checks = ["Hold robot stationary and await operator intervention."]

    validated = RerouteRecommendationSchema(
        recommended_action=action,
        alternative_action=alt,
        target_coordinates=target_coords,
        parameters=params,
        confidence=round(conf, 2),
        reason=reason,
        required_checks=checks,
        visual_summary="Local deterministic fallback; no remote visual inference performed.",
        uncertainties=[
            f"Fallback policy engaged: {fallback_reason}",
            "Image-relative coordinates (if any) are uncalibrated.",
        ],
    )
    payload = validated.model_dump()
    payload["_reroute_provider"] = "LOCAL_FALLBACK"
    payload["_reroute_model"] = model_name or get_configured_model()
    payload["_reroute_fallback_used"] = True
    payload["_reroute_fallback_reason"] = fallback_reason
    payload["_reroute_visual_input_attached"] = False
    payload["_reroute_visual_analysis_completed"] = False
    return payload


def _build_prompt(prompt_context: dict[str, Any], image_attached: bool) -> str:
    visual_directive = (
        "An image is attached. Inspect visible hazards directly, distinguish direct visual observations "
        "from assumptions, and never convert uncalibrated pixel positions into grid coordinates."
        if image_attached
        else "No image attached; reason strictly from structured navigation and sensor telemetry."
    )
    return (
        "You are the uncertainty-aware navigation reasoning engine for REROUTE.\n"
        f"{visual_directive}\n"
        "Select exactly one recommended_action from: REPLAN, GATHER_INFORMATION, REQUEST_HUMAN_HELP, CONTINUE.\n"
        "- Choose CONTINUE only when path_blocked is false and forward route cells are clear.\n"
        "- Choose REPLAN when path_blocked is true and safe_alternative_route is true.\n"
        "- Choose GATHER_INFORMATION when confidence is low (<0.45), sensors conflict, or evidence is stale.\n"
        "- Choose REQUEST_HUMAN_HELP when trapped with no safe route after gathering information.\n"
        "Calibrate confidence in [0.0, 1.0] to match actual evidence strength.\n\n"
        f"STRUCTURED_CONTEXT:\n{json.dumps(prompt_context, indent=2, default=str)}"
    )


def _extract_response_json(response: Any) -> RerouteRecommendationSchema:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, RerouteRecommendationSchema):
        return parsed
    if isinstance(parsed, dict):
        return RerouteRecommendationSchema.model_validate(parsed)

    text = getattr(response, "text", None) or getattr(response, "output_text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gemini returned an empty structured response.")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    return RerouteRecommendationSchema.model_validate_json(cleaned)


def get_recovery_recommendation(
    context: dict[str, Any],
    image_path: str | os.PathLike[str] | None = None,
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    fallback_on_error: bool = True,
) -> dict[str, Any]:
    """Request a structured recovery decision from Gemini (`google-genai`), with deterministic local fallback."""
    if not isinstance(context, dict):
        raise TypeError("context must be a dictionary.")
    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    model_name = (model or get_configured_model()).strip()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()

    selected_image = image_path or context.get("image_path") or os.getenv("REROUTE_IMAGE_PATH")
    data_url = context.get("image_data_url")

    # Validate explicit local image inputs eagerly so caller configuration bugs surface clearly
    image_payload = _load_image_bytes_and_mime(selected_image, data_url)
    image_attached = image_payload is not None

    if client is None and not has_valid_api_key(api_key):
        if fallback_on_error:
            return deterministic_local_fallback(
                context,
                fallback_reason="GEMINI_API_KEY is unset or placeholder.",
                model_name=model_name,
            )
        raise RuntimeError("GEMINI_API_KEY not found in environment or .env")

    prompt_context = {
        k: v for k, v in context.items()
        if k not in {"image_path", "image_data_url", "image_bytes"}
    }
    prompt_text = _build_prompt(prompt_context, image_attached=image_attached)

    contents: list[Any] = [prompt_text]
    if image_payload is not None:
        raw_bytes, mime_type = image_payload
        contents.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime_type))

    timeout_ms = max(1, int(round(timeout * 1000)))
    http_opts = types.HttpOptions(timeout=timeout_ms)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=RerouteRecommendationSchema,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        http_options=http_opts,
    )

    try:
        active_client = client or genai.Client(api_key=api_key, http_options=http_opts)
        response = active_client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        validated = _extract_response_json(response)
        result = validated.model_dump()
        summary = result.get("visual_summary", "")
        summary_present = isinstance(summary, str) and bool(summary.strip()) and summary.strip() != "No image supplied."
        result["_reroute_provider"] = "GEMINI"
        result["_reroute_model"] = model_name
        result["_reroute_fallback_used"] = False
        result["_reroute_fallback_reason"] = None
        result["_reroute_visual_input_attached"] = image_attached
        result["_reroute_visual_analysis_completed"] = bool(image_attached and summary_present)
        return result
    except Exception as exc:
        if fallback_on_error:
            return deterministic_local_fallback(
                context,
                fallback_reason=f"{type(exc).__name__}: {exc}",
                model_name=model_name,
            )
        raise

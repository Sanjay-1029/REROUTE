"""Backward-compatible shim forwarding legacy imports to `llm_reasoning_adapter` (Gemini SDK)."""

from __future__ import annotations

from llm_reasoning_adapter import (
    ALLOWED_ACTIONS,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    GEMINI_ACTIONS,
    MAX_INLINE_IMAGE_BYTES,
    ULTRA_LOW_LATENCY_MODEL,
    ActionParameters,
    RerouteRecommendationSchema,
    deterministic_local_fallback,
    get_configured_model,
    get_recovery_recommendation,
    has_valid_api_key,
)

__all__ = [
    "ALLOWED_ACTIONS",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT_SECONDS",
    "GEMINI_ACTIONS",
    "MAX_INLINE_IMAGE_BYTES",
    "ULTRA_LOW_LATENCY_MODEL",
    "ActionParameters",
    "RerouteRecommendationSchema",
    "deterministic_local_fallback",
    "get_configured_model",
    "get_recovery_recommendation",
    "has_valid_api_key",
]

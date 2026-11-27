"""Offline tests for the Gemini (`google-genai`) multimodal reasoning adapter; no real HTTP calls."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import llm_reasoning_adapter as adapter
import meta_reasoning_adapter as legacy_shim


def _fake_gemini_response(action: str = "REPLAN", confidence: float = 0.88):
    payload = {
        "recommended_action": action,
        "alternative_action": "GATHER_INFORMATION",
        "target_coordinates": [9, 9],
        "parameters": {"wait_ticks": None, "reobserve_sensors": False, "avoid_cells": [[0, 1]]},
        "confidence": confidence,
        "reason": "Visible obstruction ahead; verified alternate route available.",
        "required_checks": ["Verify replanned path avoids known obstacles."],
        "visual_summary": "A hazard cone is visible ahead.",
        "uncertainties": ["Image coordinates are not calibrated map coordinates."],
    }
    return SimpleNamespace(text=json.dumps(payload), parsed=None)


class MultimodalGeminiAdapterTests(unittest.TestCase):
    def test_legacy_shim_reexports_gemini_adapter(self):
        self.assertIs(legacy_shim.get_recovery_recommendation, adapter.get_recovery_recommendation)
        self.assertEqual(legacy_shim.DEFAULT_MODEL, "gemini-4-hydrogen")

    def test_local_image_and_structured_schema_sent_to_gemini(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _fake_gemini_response()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.jpg"
            raw = b"\xff\xd8\xff\xe0offline-jpeg-bytes"
            path.write_bytes(raw)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-4-hydrogen"}, clear=False):
                result = adapter.get_recovery_recommendation(
                    {"failure_type": "MOVEMENT_BLOCKED", "path_blocked": True, "safe_alternative_route": True},
                    image_path=path,
                    client=mock_client,
                    fallback_on_error=False,
                )

        self.assertEqual(result["recommended_action"], "REPLAN")
        self.assertEqual(result["target_coordinates"], [9, 9])
        self.assertEqual(result["_reroute_provider"], "GEMINI")
        self.assertTrue(result["_reroute_visual_input_attached"])
        self.assertTrue(result["_reroute_visual_analysis_completed"])

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-4-hydrogen")
        cfg = call_kwargs["config"]
        self.assertEqual(cfg.response_mime_type, "application/json")
        self.assertIs(cfg.response_schema, adapter.RerouteRecommendationSchema)
        self.assertEqual(cfg.http_options.timeout, 10_000)
        self.assertEqual(len(call_kwargs["contents"]), 2)
        self.assertEqual(call_kwargs["contents"][1].inline_data.data, raw)

    def test_text_only_and_flash_lite_model_override(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _fake_gemini_response(action="CONTINUE", confidence=0.82)

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-3.5-flash-lite", "REROUTE_IMAGE_PATH": ""},
            clear=False,
        ):
            result = adapter.get_recovery_recommendation(
                {"failure_type": "NONE", "path_blocked": False, "safe_alternative_route": True},
                client=mock_client,
                fallback_on_error=False,
            )

        self.assertEqual(result["recommended_action"], "CONTINUE")
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(len(call_kwargs["contents"]), 1)

    def test_deterministic_fallback_when_api_key_unset_or_api_fails(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "REROUTE_IMAGE_PATH": ""}, clear=False):
            unset_res = adapter.get_recovery_recommendation(
                {"path_blocked": True, "safe_alternative_route": True, "confidence": 0.80}
            )
        self.assertTrue(unset_res["_reroute_fallback_used"])
        self.assertEqual(unset_res["recommended_action"], "REPLAN")

        failing_client = MagicMock()
        failing_client.models.generate_content.side_effect = TimeoutError("Simulated 10s Gemini timeout")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "REROUTE_IMAGE_PATH": ""}, clear=False):
            err_res = adapter.get_recovery_recommendation(
                {"path_blocked": False, "safe_alternative_route": False, "confidence": 0.25},
                client=failing_client,
            )
        self.assertTrue(err_res["_reroute_fallback_used"])
        self.assertEqual(err_res["recommended_action"], "GATHER_INFORMATION")


if __name__ == "__main__":
    unittest.main(verbosity=2)

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

from .features import VideoFeatures


@dataclass
class ClassificationResult:
    label: str
    scores: Dict[str, float]
    explanation: str


class HeuristicCrimeClassifier:
    classes = ("robbery", "theft", "assault", "normal")

    def classify(self, features: VideoFeatures) -> ClassificationResult:
        if features.frame_samples == 0:
            raise ValueError("No frames were analyzed. Provide a longer clip or adjust sampling.")

        motion_score = self._normalize_motion(features.average_motion, features.peak_motion)
        volatility_score = math.tanh(features.motion_std / 4.0)
        crowd_score = min(1.0, features.crowd_ratio)
        solo_motion_score = min(1.0, features.solo_motion_ratio)
        calm_score = max(0.0, min(1.0, features.calm_ratio))

        robbery_score = 0.45 * motion_score + 0.35 * crowd_score + 0.2 * volatility_score
        theft_score = 0.4 * solo_motion_score + 0.35 * motion_score + 0.25 * (1 - crowd_score)
        assault_score = 0.55 * motion_score + 0.35 * crowd_score + 0.1 * volatility_score
        normal_score = 0.6 * calm_score + 0.2 * (1 - crowd_score) + 0.2 * (1 - motion_score)

        scores = {
            "robbery": robbery_score,
            "theft": theft_score,
            "assault": assault_score,
            "normal": normal_score,
        }
        label = max(scores, key=scores.get)
        explanation = self._build_explanation(label, motion_score, crowd_score, calm_score)
        return ClassificationResult(label=label, scores=scores, explanation=explanation)

    @staticmethod
    def _normalize_motion(avg_motion: float, peak_motion: float) -> float:
        # Hyperbolic tan keeps values in [0, 1) without requiring dataset calibration.
        avg_component = math.tanh(avg_motion / 6.0)
        peak_component = math.tanh(peak_motion / 10.0)
        return min(1.0, 0.6 * avg_component + 0.4 * peak_component)

    @staticmethod
    def _build_explanation(label: str, motion: float, crowd: float, calm: float) -> str:
        template = {
            "robbery": "High motion combined with groups of people indicates a potential robbery scenario.",
            "theft": "Focused bursts of motion with fewer people suggests theft-like activity.",
            "assault": "Sustained aggressive movement with multiple participants resembles an assault.",
            "normal": "Overall calm motion and sparse groups make this clip look ordinary.",
        }.get(label, "Heuristic classification completed.")
        return (
            f"{template} (motion={motion:.2f}, crowd={crowd:.2f}, calm={calm:.2f})."
        )


__all__ = ["HeuristicCrimeClassifier", "ClassificationResult"]

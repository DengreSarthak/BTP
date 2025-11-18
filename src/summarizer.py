from __future__ import annotations

from typing import Iterable, List

from .features import VideoFeatures
from .video_processing import FrameStats


class VideoSummarizer:
    def summarize(
        self,
        label: str,
        features: VideoFeatures,
        frame_stats: Iterable[FrameStats],
    ) -> str:
        stats_list: List[FrameStats] = list(frame_stats)
        high_motion_events = [s for s in stats_list if s.motion_magnitude > features.average_motion * 1.5]
        crowd_events = [s for s in stats_list if s.person_count >= 3]

        summary_lines = [
            f"Predicted class: {label.upper()}.",
            f"Analyzed duration: {features.duration_seconds:.1f}s across {features.frame_samples} sampled frames.",
            f"Average detected people per frame: {features.mean_person_count:.1f} (median {features.median_person_count:.1f}).",
            f"Motion: avg {features.average_motion:.2f}, peak {features.peak_motion:.2f}, calm ratio {features.calm_ratio:.2f}.",
            f"Frames with crowds (>=3 people): {len(crowd_events)}.",
            f"Frames with spikes in motion: {len(high_motion_events)}.",
        ]

        summary_lines.append(self._label_specific_note(label, features, high_motion_events))
        return "\n".join(summary_lines)

    @staticmethod
    def _label_specific_note(
        label: str,
        features: VideoFeatures,
        high_motion_events: List[FrameStats],
    ) -> str:
        if label == "robbery":
            return (
                "Robbery indicators: crowd formation with elevated motion in "
                f"{len(high_motion_events)} sampled frames."
            )
        if label == "theft":
            return (
                "Theft indicators: concentrated motion while the scene stays relatively sparse."
            )
        if label == "assault":
            return (
                "Assault indicators: sustained bursts of motion coupled with multiple participants."
            )
        return "Normal activity indicators: calm frames dominate the clip."


__all__ = ["VideoSummarizer"]

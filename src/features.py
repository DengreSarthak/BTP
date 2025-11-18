from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .video_processing import FrameStats, VideoMetadata, extract_frame_stats


@dataclass
class VideoFeatures:
    average_motion: float
    peak_motion: float
    motion_std: float
    crowd_ratio: float
    solo_motion_ratio: float
    calm_ratio: float
    median_person_count: float
    mean_person_count: float
    duration_seconds: float
    frame_samples: int
    fps_estimate: float


class VideoFeatureExtractor:
    def __init__(self, sample_rate: float = 3.0, max_samples: int | None = None):
        self.sample_rate = sample_rate
        self.max_samples = max_samples

    def extract(self, video_path: Path) -> Tuple[VideoFeatures, List[FrameStats], VideoMetadata]:
        stats, metadata = extract_frame_stats(video_path, self.sample_rate, self.max_samples)
        features = self._aggregate(stats, metadata)
        return features, stats, metadata

    def _aggregate(self, stats: List[FrameStats], metadata: VideoMetadata) -> VideoFeatures:
        if not stats:
            return VideoFeatures(
                average_motion=0.0,
                peak_motion=0.0,
                motion_std=0.0,
                crowd_ratio=0.0,
                solo_motion_ratio=0.0,
                calm_ratio=1.0,
                median_person_count=0.0,
                mean_person_count=0.0,
                duration_seconds=metadata.duration_seconds,
                frame_samples=0,
                fps_estimate=metadata.fps,
            )

        motions = np.array([s.motion_magnitude for s in stats], dtype=float)
        people = np.array([s.person_count for s in stats], dtype=float)

        calm_threshold = 1.5
        solo_motion_threshold = 1.2

        calm_ratio = float(np.mean(motions < calm_threshold))
        solo_motion_ratio = float(np.mean((people <= 1) & (motions > solo_motion_threshold)))
        crowd_ratio = float(np.mean(people >= 3))

        return VideoFeatures(
            average_motion=float(np.mean(motions)),
            peak_motion=float(np.max(motions)),
            motion_std=float(np.std(motions)),
            crowd_ratio=crowd_ratio,
            solo_motion_ratio=solo_motion_ratio,
            calm_ratio=calm_ratio,
            median_person_count=float(np.median(people)),
            mean_person_count=float(np.mean(people)),
            duration_seconds=metadata.duration_seconds,
            frame_samples=len(stats),
            fps_estimate=metadata.fps,
        )


__all__ = ["VideoFeatures", "VideoFeatureExtractor"]

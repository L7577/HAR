"""Offline video analysis pipeline.

Orchestrates: extract frames -> pose estimation -> engine analysis -> report.
"""

import time
import json
from pathlib import Path

import cv2
import numpy as np

from har_engine.analyzers.squat import SquatAnalyzer
from har_engine.types import (
    AnalysisReport,
    ReportSummary,
    RepData,
)
from har_pose.mediapipe_estimator import MediaPipeEstimator


def run_offline_analysis(
    video_path: str | Path,
    exercise: str = "squat",
    sample_rate: int = 15,
) -> AnalysisReport:
    """Analyze a video file frame-by-frame and produce a full report.

    Args:
        video_path: Path to the video file.
        exercise: Exercise type (currently only "squat").
        sample_rate: Frames per second to sample.

    Returns:
        AnalysisReport with per-rep grades and angle timeline.
    """
    if exercise != "squat":
        raise ValueError(f"Unsupported exercise: {exercise}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_interval = max(1, int(fps / sample_rate))

    estimator = MediaPipeEstimator()
    analyzer = SquatAnalyzer()

    report = AnalysisReport(exercise=exercise, total_reps=0)
    frame_idx = 0
    prev_state = "standing"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % frame_interval != 0:
            continue

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = frame_idx / fps

        # Extract keypoints
        keypoints = estimator.extract(frame_rgb)

        # Check keypoint validity
        if not analyzer._check_keypoints_valid(keypoints):
            continue

        # Smooth and analyze
        smoothed = analyzer._kp_smoother.update(keypoints)
        angles = analyzer.calculate_angles(smoothed)
        avg_knee = (angles["left_knee"] + angles["right_knee"]) / 2.0

        # State machine
        state = analyzer.update_state(angles, timestamp)

        # Start new rep data collection on descent (clear pre-rep standing frames)
        if state == "descending" and prev_state == "standing":
            analyzer._rep_data = []
        prev_state = state

        # Collect rep data
        analyzer._rep_data.append({
            "avg_knee": avg_knee,
            "left_knee": angles["left_knee"],
            "right_knee": angles["right_knee"],
            "torso": angles["torso"],
            "state": state,
        })

        # Timeline
        analyzer._timeline.append({
            "frame": frame_idx,
            "timestamp": timestamp,
            "left_knee": angles["left_knee"],
            "right_knee": angles["right_knee"],
            "torso": angles["torso"],
            "state": state,
        })

        # Detect rep completion — full (ascending→standing) or partial
        # (ascending→bottom bounce). State machine counts both patterns.
        if analyzer._state_machine.rep_count > report.total_reps:
            rep_data = _build_rep_data(
                analyzer._rep_data, report.total_reps + 1
            )
            if rep_data:
                grade = analyzer.evaluate_rep(rep_data)
                report.reps.append(grade)
                report.total_reps = analyzer._state_machine.rep_count
            analyzer._rep_data = []

    cap.release()

    # Handle partial rep at end — only count if user actually descended
    if analyzer._rep_data:
        min_knee = min(f["avg_knee"] for f in analyzer._rep_data)
        if min_knee < 125:  # at least started descending (matches THRESHOLD_STANDING)
            rep_data = _build_rep_data(analyzer._rep_data, report.total_reps + 1)
            if rep_data:
                grade = analyzer.evaluate_rep(rep_data)
                report.reps.append(grade)
                report.total_reps += 1

    # Build summary
    report.angle_timeline = analyzer._timeline
    good = sum(1 for r in report.reps if r.grade == "good")
    shallow = sum(1 for r in report.reps if r.grade == "shallow")
    poor = sum(1 for r in report.reps if r.grade == "poor_form")
    depths = [r.depth_angle for r in report.reps]

    report.summary = ReportSummary(
        good_reps=good,
        shallow_reps=shallow,
        poor_form_reps=poor,
        avg_depth=round(sum(depths) / len(depths), 1) if depths else 0.0,
    )

    return report


def _build_rep_data(frames: list[dict], rep_number: int) -> RepData | None:
    """Build RepData from collected frame data for one rep."""
    if not frames:
        return None

    avg_knees = [f["avg_knee"] for f in frames]
    torsos = [f["torso"] for f in frames]

    return RepData(
        rep_number=rep_number,
        min_angles={"avg_knee": min(avg_knees)},
        max_torso_deviation=max(torsos),
        knee_over_toes_detected=False,  # Not yet tracked in offline pipeline
        frames=frames,
    )

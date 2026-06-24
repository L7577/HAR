#!/usr/bin/env bash
# Download MediaPipe models for local use.
# Models are mounted into containers at /opt/har-model — no need to bake into images.

set -euo pipefail

MODEL_DIR="$(cd "$(dirname "$0")/../models" && pwd)"

download_model() {
    local name="$1"
    local url="$2"
    local file="${MODEL_DIR}/${name}"

    if [ -f "$file" ]; then
        echo "Model already exists: $file"
        return
    fi

    echo "Downloading $name..."
    curl -sSL -o "$file" "$url"
    echo "Downloaded: $file ($(du -h "$file" | cut -f1))"
}

# Pose: body keypoint detection (33 keypoints)
download_model "pose_landmarker_heavy.task" \
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"

# Face: 468 facial keypoints
download_model "face_landmarker.task" \
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

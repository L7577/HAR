#!/usr/bin/env bash
# Download MediaPipe PoseLandmarker model for local use.
# Model is mounted into containers at /opt/har-model — no need to bake into images.

set -euo pipefail

MODEL_DIR="$(cd "$(dirname "$0")/../models" && pwd)"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
MODEL_FILE="${MODEL_DIR}/pose_landmarker_heavy.task"

if [ -f "$MODEL_FILE" ]; then
    echo "Model already exists: $MODEL_FILE"
    exit 0
fi

echo "Downloading MediaPipe PoseLandmarker model..."
curl -sSL -o "$MODEL_FILE" "$MODEL_URL"
echo "Downloaded: $MODEL_FILE ($(du -h "$MODEL_FILE" | cut -f1))"

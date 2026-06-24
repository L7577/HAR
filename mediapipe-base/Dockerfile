# ============================================================
# HAR MediaPipe — heavy ML framework base layer
# Built once; downstream har-pose inherits pre-installed mediapipe
# Rebuild only when mediapipe version changes
# ============================================================
FROM har-engine:0.2.0

# system libs required by mediapipe/opencv at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgles2 libgl1 libxcb1 libx11-6 libegl1 libglx0 \
    && rm -rf /var/lib/apt/lists/*

# 国内镜像加速 pip 下载
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/

# install mediapipe, then swap opencv-contrib → opencv-headless (saves ~200MB)
RUN pip install --no-cache-dir mediapipe>=0.10.0 \
    && pip uninstall -y opencv-contrib-python \
    && pip install --no-cache-dir opencv-python-headless

# Bake models — no volume mount needed in K8s
COPY models/ /opt/har-model/

CMD ["sleep", "infinity"]

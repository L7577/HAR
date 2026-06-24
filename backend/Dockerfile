# ============================================================
# HAR Backend — K8s deployment: all source baked in one layer
# Sibling images (engine-py, mediapipe-base) provide ONLY system deps
# ============================================================
FROM har-mediapipe:1.0.0
WORKDIR /app
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/

# Runtime deps
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# All application source — single layer, same as compose volume mounts
COPY backend/app/ ./app/
COPY engine-py/har_engine/ /opt/har-src/har_engine/
COPY pose-py/har_pose/ /opt/har-src/har_pose/

ENV PYTHONPATH=/opt/har-src:/app
EXPOSE 8000

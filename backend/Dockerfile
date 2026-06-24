# ============================================================
# HAR Backend — FastAPI + Celery worker
# Source mounted via volume, only third-party deps in image
# har-engine + har-pose inherited from har-pose base image
# Model at /opt/har-model mounted via volume
# ============================================================
FROM har-pose:0.2.0
WORKDIR /app
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/
COPY pose-py/har_pose/ /tmp/har_pose/
RUN pip install --no-cache-dir --no-deps /tmp/har_pose/ && rm -rf /tmp/har_pose
EXPOSE 8000
# CMD moved to K8s Deployment spec — different for backend vs celery-worker

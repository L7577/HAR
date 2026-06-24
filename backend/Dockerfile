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
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

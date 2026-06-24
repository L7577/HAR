# ============================================================
# HAR Engine — core analysis library
# Source mounted via volume, only third-party deps in image
# ============================================================
FROM python:3.12-slim
WORKDIR /app
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY har_engine/ ./har_engine/
CMD ["sleep", "infinity"]

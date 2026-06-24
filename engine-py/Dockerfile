# ============================================================
# HAR Engine — core analysis library
# Source mounted via volume (compose) or copied into backend image (K8s)
# This image only provides dependencies (numpy, pytest)
# ============================================================
FROM python:3.12-slim
WORKDIR /app
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
CMD ["sleep", "infinity"]

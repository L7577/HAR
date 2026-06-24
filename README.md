# HAR — Human Activity Recognition 运动训练分析平台

摄像头/视频 + MediaPipe AI → 实时/离线动作识别、计数、质量评估。目前支持**深蹲**和**面部肌肉训练**。

## 快速开始

```bash
# 1. 下载 AI 模型（一次性）
bash scripts/download-models.sh

# 2. 构建镜像（按顺序）
docker build -t har-engine:0.2.0 -f engine-py/Dockerfile engine-py/
docker build -t har-mediapipe:0.1.0 -f mediapipe-base/Dockerfile mediapipe-base/
docker build -t har-pose:0.2.0 -f pose-py/Dockerfile pose-py/
docker build -t har-backend:0.3.0 -f backend/Dockerfile backend/

# 3. 启动全部服务
docker compose up -d

# 4. 访问
# HTTP:  http://10.1.2.151:8080
# HTTPS: https://10.1.2.151:8443  （手机摄像头需要 HTTPS）
```

## 功能

### 深蹲分析

| 模式 | 说明 |
|------|------|
| **实时** | 浏览器摄像头 → 骨架渲染 → 次数统计 → 实时告警（蹲深一些/腰背挺直） |
| **离线** | 上传视频 → 逐帧分析 → 逐 rep 深度/躯干评分 → 完整报告 |

### 面部肌肉训练

| 模式 | 说明 |
|------|------|
| **拍照检测** | 面部拍照 → 12 区皮肤纹理分析 → 综合评分 + 个性化训练建议 |
| **实时训练** | 扭嘴/鼓腮/眯眼 → 面部关键点追踪 → 对称度 + 次数 + 质量评估 |

## 架构

```
浏览器                    后端
┌──────────────┐        ┌─────────────────────────┐
│ MediaPipe JS │        │ FastAPI + Celery         │
│ (GPU/WebGL)  │  HTTP  │   ├─ offline pipeline    │
│              │ ◄────► │   ├─ face detection API  │
│ engine-js    │        │   └─ report API          │
│ face-ui      │        │                          │
└──────────────┘        │ har-engine  (分析引擎)     │
                        │ har-pose    (姿态估计)     │
                        │ PostgreSQL + Redis + MinIO │
                        └─────────────────────────┘
```

镜像继承（按变更频率分层）：
```
python:3.12-slim → har-engine (numpy) → har-mediapipe (ML框架) → har-pose → har-backend
```

## 目录

```
HAR/
├── engine-py/         核心分析引擎（Python, 零 Web 依赖）
│   ├── har_engine/    types, angle, pipeline, analyzers/squat
│   ├── face_*.py      面部检测 + 建议引擎
│   └── tests/         115 测试
├── mediapipe-base/    重型 ML 框架层（极少重建）
├── pose-py/           服务端姿态估计（MediaPipe Python）
├── backend/           FastAPI + Celery 后端
├── frontend/          浏览器 UI（深蹲 + 面部训练）
├── engine-js/         浏览器端分析引擎（JS）
├── models/            AI 模型文件（本地 nginx 分发）
└── docs/              设计文档 + 实现计划
```

## 技术栈

| 层 | 选型 |
|----|------|
| AI | MediaPipe Pose + FaceMesh |
| 后端 | FastAPI + Celery + Redis |
| 数据库 | PostgreSQL（默认）/ SQLite |
| 前端 | Vanilla JS + Canvas + WebGL |
| 部署 | Docker Compose（本地）/ K8s（计划） |

## 开发

```bash
# 运行测试（全部通过 Docker）
docker run --rm -v $(pwd)/engine-py:/app har-engine:0.2.0 python -m pytest tests/ -v

# 查看日志
docker compose logs -f backend

# 重建镜像（仅改了代码不需要重建，volume 挂载）
docker build -t har-backend:0.3.0 -f backend/Dockerfile backend/
docker compose up -d --force-recreate backend
```

## HTTPS 配置（手机访问）

手机浏览器调用 `getUserMedia()` 需要 HTTPS：

```bash
# 生成自签名证书
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout frontend/ssl.key -out frontend/ssl.crt \
  -subj "/CN=10.1.2.151"

# 手机访问 https://10.1.2.151:8443
# 首次会提示不安全，点击「继续访问」
```

## 当前状态

- ✅ 深蹲实时 + 离线完整可用
- ✅ 面部检测后端 API（12 区纹理分析）
- ✅ 面部训练实时追踪（扭嘴/鼓腮/眯眼）
- ⚠️ 后端/前端测试待补
- ⬜ K8s 部署

# HAR K8s 部署设计

> 状态：已修正 | 日期：2026-06-24 | 基于 compose v1.0.0

## 1. 背景与目标

### 1.1 当前状态

HAR 项目 compose 版本（main 分支，tag v1.0.0-compose）6 个服务单机运行。源码通过 volume 挂载进容器。功能完整：

- 深蹲实时 + 离线分析
- 面部 12 区皮肤检测 API (`POST /api/face/detect`)
- 面部实时训练追踪（扭嘴/鼓腮/眯眼）
- 115 测试全过

### 1.2 目标

- **阶段一**：kind 单机模拟 3-4 节点 K8s 集群，Kustomize 管理多环境
- **阶段二**：3-5 台物理机生产集群，GitOps 全流程（代码 → CI → 镜像 → CD → 集群）

### 1.3 核心原则

- 代码与配置分离（ConfigMap / Secret）
- 不可变镜像（语义化版本 tag，禁止 `latest`）
- 一切变更走 Git（ArgoCD 同步，禁止 `kubectl edit`）
- 日志 stdout/stderr（`kubectl logs` / Loki）
- 模型文件 bake 进镜像（pose 30MB + face 3.6MB = 33.6MB，无独立 PVC 需求）

---

## 2. 镜像层次重构

compose 版核心差异：**源码 volume 挂载 → K8s 全部 COPY 进镜像**。

compose 版 4 层镜像 → K8s 版优化为 3 层（合并 har-pose 空层）：

```
python:3.12-slim
 └── har-engine:1.0.0           ← COPY har_engine/ + numpy
       └── har-mediapipe:1.0.0    ← + mediapipe + opencv-headless
                                    + 模型文件 (pose + face)
             └── har-backend:1.0.0  ← COPY app/ + har_pose/ + fastapi/celery

独立前端镜像:
 nginx:alpine
  └── har-frontend:1.0.0         ← COPY frontend/ + nginx.conf
```

> compose 版 har-pose 镜像只有 `FROM har-mediapipe + CMD sleep`，K8s 无需独立运行姿势估计容器（功能内嵌在 backend worker 中），合并到 har-backend 层。

### 2.1 engine-py/Dockerfile → har-engine:1.0.0

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY har_engine/ ./har_engine/     # ← K8s: 新增 COPY 源码
```

### 2.2 mediapipe-base/Dockerfile → har-mediapipe:1.0.0

```dockerfile
FROM har-engine:1.0.0
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgles2 libgl1 libxcb1 libx11-6 libegl1 libglx0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir mediapipe>=0.10.0 \
    && pip uninstall -y opencv-contrib-python \
    && pip install --no-cache-dir opencv-python-headless
# Bake both models (pose: 30MB + face: 3.6MB)
COPY models/ /opt/har-model/
```

### 2.3 backend/Dockerfile → har-backend:1.0.0

```dockerfile
FROM har-mediapipe:1.0.0
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/                              # ← K8s: 新增 COPY 源码
COPY har_pose/ /tmp/har_pose/                 # ← pose-py 源码临时拷贝
RUN pip install --no-cache-dir --no-deps /tmp/har_pose/ \
    && rm -rf /tmp/har_pose
# CMD 移入 K8s Deployment command 字段
```

### 2.4 frontend/Dockerfile → har-frontend:1.0.0（新建）

```dockerfile
FROM nginx:alpine
COPY frontend/ /usr/share/nginx/html/
COPY frontend/nginx-k8s.conf /etc/nginx/conf.d/default.conf
```

> K8s 用专用的 `nginx-k8s.conf`（见 §3.3），与 compose 版 `nginx.conf` 分开，避免互相干扰。

---

## 3. 配置分离

### 3.1 ConfigMap（非敏感）

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: har-config
  namespace: har
data:
  CELERY_BROKER_URL: "redis://redis:6379/0"
  CELERY_RESULT_BACKEND: "redis://redis:6379/1"
  DATABASE_URL: "postgresql://har:$(DB_PASSWORD)@postgres:5432/har"
  MINIO_ENDPOINT: "minio:9000"
  MINIO_ACCESS_KEY: "minioadmin"
  UPLOAD_DIR: "/tmp/har-uploads"
  CORS_ORIGINS: "*"
```

> K8s 镜像已 bake 源码到 site-packages，**不需要 PYTHONPATH**（compose 版需要是因为 volume 挂载）。

### 3.2 Secret（敏感信息）

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: har-secret
  namespace: har
type: Opaque
stringData:
  DB_PASSWORD: "har-prod-password"
  MINIO_SECRET_KEY: "minio-prod-password"
```

> kind 阶段用 `stringData` 明文。生产环境用 SealedSecrets 或外部 Vault。

### 3.3 前端 nginx-k8s.conf（新建，替代 compose 版 nginx.conf）

```nginx
server {
    listen 80;
    client_max_body_size 500M;

    location / {
        root /usr/share/nginx/html;
        index index.html;
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://backend:8000;          # K8s Service DNS
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 300s;
    }
}
```

> compose 版的 SSL 证书、`/models/` 路由在 K8s 中移除：TLS 由 Ingress + cert-manager 处理，模型已 bake 在镜像中不需要 nginx 分发。

### 3.4 TLS（cert-manager）

```yaml
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: har-tls
  namespace: har
spec:
  secretName: har-tls-secret
  dnsNames:
    - har.example.com
    - api.har.example.com
  issuerRef:
    name: letsencrypt-prod
    kind: ClusterIssuer
```

kind 环境跳过 cert-manager，使用 Ingress Controller 默认证书。

---

## 4. 存储设计

| 服务 | 方案 | 容量 | kind StorageClass |
|------|------|------|-------------------|
| PostgreSQL | StatefulSet + volumeClaimTemplate | 10Gi | standard |
| MinIO | **kind 阶段不部署**（compose 版也未实际使用） | — | — |
| 上传临时文件 | emptyDir（同 Pod） | — | — |
| 模型文件 (pose+face) | 镜像内置 `/opt/har-model/` | — | — |

> MinIO 在 compose 版只是预留，业务代码从未使用（上传文件存本地磁盘）。K8s 生产环境需要对象存储时再加。

---

## 5. K8s 资源清单

### 5.1 目录结构 (Kustomize)

```
deploy/k8s/
├── base/
│   ├── kustomization.yaml
│   ├── namespace.yaml
│   ├── configmap.yaml
│   ├── secret.yaml
│   ├── postgres-statefulset.yaml
│   ├── postgres-service.yaml
│   ├── redis-deployment.yaml
│   ├── redis-service.yaml
│   ├── backend-deployment.yaml
│   ├── backend-service.yaml
│   ├── celery-deployment.yaml
│   ├── frontend-deployment.yaml
│   ├── frontend-service.yaml
│   └── ingress.yaml
├── kind/
│   ├── kustomization.yaml
│   └── kind-cluster-config.yaml
└── production/
    ├── kustomization.yaml
    ├── certificate.yaml
    └── patches/
        ├── replicas.yaml
        ├── resources.yaml
        └── ingress.yaml
```

### 5.2 关键资源规格

#### PostgreSQL StatefulSet

```yaml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: postgres
  namespace: har
spec:
  serviceName: postgres
  replicas: 1
  selector:
    matchLabels:
      app: postgres
  template:
    spec:
      containers:
      - name: postgres
        image: postgres:16-alpine
        env:
        - name: POSTGRES_DB
          value: "har"
        - name: POSTGRES_USER
          value: "har"
        - name: POSTGRES_PASSWORD
          valueFrom:
            secretKeyRef:
              name: har-secret
              key: DB_PASSWORD
        ports:
        - containerPort: 5432
        volumeMounts:
        - name: data
          mountPath: /var/lib/postgresql/data
        resources:
          requests: { cpu: 100m, memory: 256Mi }
          limits:   { cpu: 500m, memory: 512Mi }
        livenessProbe:
          exec:
            command: ["pg_isready", "-U", "har"]
          initialDelaySeconds: 10
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      resources:
        requests:
          storage: 10Gi
---
apiVersion: v1
kind: Service
metadata:
  name: postgres
  namespace: har
spec:
  clusterIP: None
  ports:
  - port: 5432
  selector:
    app: postgres
```

#### Backend API Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: backend
  namespace: har
spec:
  replicas: 2    # kind overlay → 1
  selector:
    matchLabels:
      app: backend
  template:
    metadata:
      labels:
        app: backend
    spec:
      containers:
      - name: backend
        image: har-backend:1.0.0
        command: ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
        envFrom:
        - configMapRef:
            name: har-config
        env:
        - name: DB_PASSWORD
          valueFrom:
            secretKeyRef:
              name: har-secret
              key: DB_PASSWORD
        ports:
        - containerPort: 8000
        resources:
          requests: { cpu: 200m, memory: 512Mi }
          limits:   { cpu: 1000m, memory: 1Gi }
        livenessProbe:
          httpGet:
            path: /api/health
            port: 8000
          initialDelaySeconds: 15
        readinessProbe:
          httpGet:
            path: /api/health
            port: 8000
          initialDelaySeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: backend
  namespace: har
spec:
  ports:
  - port: 8000
  selector:
    app: backend
```

> backend 包含完整 API：深蹲 upload/task/report + 面部 detect。模型路径 `/opt/har-model/` 由 har-mediapipe 层提供。

#### Celery Worker Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: celery-worker
  namespace: har
spec:
  replicas: 2
  selector:
    matchLabels:
      app: celery-worker
  template:
    metadata:
      labels:
        app: celery-worker
    spec:
      containers:
      - name: worker
        image: har-backend:1.0.0
        command: ["celery", "-A", "app.tasks.worker", "worker", "--loglevel=info"]
        envFrom:
        - configMapRef:
            name: har-config
        env:
        - name: DB_PASSWORD
          valueFrom:
            secretKeyRef:
              name: har-secret
              key: DB_PASSWORD
        resources:
          requests: { cpu: 500m, memory: 1Gi }
          limits:   { cpu: 2000m, memory: 2Gi }
        livenessProbe:
          exec:
            command: ["celery", "-A", "app.tasks.worker", "inspect", "ping", "-d", "celery@$HOSTNAME"]
          initialDelaySeconds: 30
          periodSeconds: 60
```

> celery 加 liveness probe（原计划缺失）。模型同样由 har-mediapipe 层提供。

#### Frontend Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: frontend
  namespace: har
spec:
  replicas: 2
  selector:
    matchLabels:
      app: frontend
  template:
    metadata:
      labels:
        app: frontend
    spec:
      containers:
      - name: frontend
        image: har-frontend:1.0.0
        ports:
        - containerPort: 80
        resources:
          requests: { cpu: 50m, memory: 32Mi }
          limits:   { cpu: 200m, memory: 64Mi }
---
apiVersion: v1
kind: Service
metadata:
  name: frontend
  namespace: har
spec:
  ports:
  - port: 80
  selector:
    app: frontend
```

> 前端仅包含 face-ui.js（面部引擎已内联），不需要 har-face-engine.js 单独文件。

#### Redis Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: redis
  namespace: har
spec:
  replicas: 1
  selector:
    matchLabels:
      app: redis
  template:
    metadata:
      labels:
        app: redis
    spec:
      containers:
      - name: redis
        image: redis:7-alpine
        ports:
        - containerPort: 6379
        resources:
          requests: { cpu: 50m, memory: 64Mi }
          limits:   { cpu: 200m, memory: 128Mi }
---
apiVersion: v1
kind: Service
metadata:
  name: redis
  namespace: har
spec:
  ports:
  - port: 6379
  selector:
    app: redis
```

#### Ingress

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: har
  namespace: har
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  ingressClassName: nginx
  tls:
  - hosts:
    - har.example.com
    - api.har.example.com
    secretName: har-tls-secret
  rules:
  - host: har.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: frontend
            port:
              number: 80
  - host: api.har.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: backend
            port:
              number: 8000
```

---

## 6. Kustomize Overlay

### 6.1 kind overlay

```yaml
# deploy/k8s/kind/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

resources:
- ../base

patches:
- target:
    kind: Deployment
    name: backend
  patch: |
    - op: replace
      path: /spec/replicas
      value: 1
- target:
    kind: Deployment
    name: celery-worker
  patch: |
    - op: replace
      path: /spec/replicas
      value: 1
- target:
    kind: Deployment
    name: frontend
  patch: |
    - op: replace
      path: /spec/replicas
      value: 1
- target:
    kind: Ingress
    name: har
  patch: |
    - op: remove
      path: /metadata/annotations/cert-manager.io~1cluster-issuer
    - op: remove
      path: /spec/tls
```

### 6.2 production overlay

```yaml
# deploy/k8s/production/kustomization.yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

resources:
- ../base
- certificate.yaml

patches:
- target:
    kind: Deployment
    name: backend
  patch: |
    - op: replace
      path: /spec/replicas
      value: 3
- target:
    kind: Deployment
    name: celery-worker
  patch: |
    - op: replace
      path: /spec/replicas
      value: 3
- target:
    kind: Deployment
    name: frontend
  patch: |
    - op: replace
      path: /spec/replicas
      value: 2
```

---

## 7. kind 集群配置

```yaml
# deploy/k8s/kind/kind-cluster-config.yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
- role: control-plane
- role: worker
- role: worker
- role: worker
```

启动命令：
```bash
kind create cluster --name har-dev --config deploy/k8s/kind/kind-cluster-config.yaml
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml
kind load docker-image har-backend:1.0.0 --name har-dev
kind load docker-image har-frontend:1.0.0 --name har-dev
kubectl apply -k deploy/k8s/kind/
```

---

## 8. GitOps 工作流

```
源码仓库                制品仓库 (Harbor)       配置仓库                   K8s 集群
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐     ┌──────────────┐
│ har-engine/      │  │                  │  │ deploy/k8s/      │     │              │
│ har-pose/        │  │ har-engine:1.0.0 │  │   base/          │     │ Namespace:   │
│ har-backend/  CI─┼─→│ har-backend:1.0.0│  │   production/ CD─┼────→│   har         │
│ har-frontend/    │  │ har-frontend:1.0│  │                  │     │              │
│                  │  │ tag: 1.0.0-sha  │  │                  │     │              │
│ main → build+test│  └──────────────────┘  │ ArgoCD watch Git │     │ 自动同步      │
└──────────────────┘                        └──────────────────┘     └──────────────┘
```

1. **CI**（GitHub Actions / Gitea Actions）：
   - push main → `docker build` 全部镜像 → `docker push` 到 Harbor
   - 镜像 tag：`har-backend:1.0.0-${SHORT_SHA}`

2. **CD**（ArgoCD）：
   - 监控配置仓库中 `deploy/k8s/production/`
   - 检测到镜像 tag 变更 → 自动 apply Kustomize overlay
   - 集群偏离 Git 状态 → 告警 / 自动修复

---

## 9. 实施步骤

> `[kind]` = kind 本地模拟 | `[production]` = 物理集群 | `[通用]` = 两者均适用

### Phase 1: Dockerfile 改造 + 镜像构建 `[通用]`

1. 修改 engine-py/Dockerfile：加 `COPY har_engine/`
2. 修改 mediapipe-base/Dockerfile：加 `COPY models/`（两个模型）
3. 修改 backend/Dockerfile：加 `COPY app/` + `COPY har_pose/`
4. 新建 `frontend/Dockerfile` + `frontend/nginx-k8s.conf`
5. 构建全部镜像，验证本地 compose 仍可用

### Phase 2: K8s 清单编写 `[通用]`

6. 编写 `deploy/k8s/base/` 全部 YAML（不含 MinIO）
7. 编写 `deploy/k8s/kind/` overlay + kind 集群配置
8. 编写 `deploy/k8s/production/` overlay

### Phase 3: kind 验证 `[kind]`

9. `kind create cluster` → 4 节点（Docker 容器模拟）
10. 安装 ingress-nginx controller（kind 专用 deploy）
11. `kind load docker-image` 加载本地镜像
12. `kubectl apply -k deploy/k8s/kind/`
13. `kubectl port-forward` 访问 frontend，验证：
    - 深蹲实时分析（浏览器摄像头 + engine-js）
    - 面部拍照检测（POST /api/face/detect）
    - 离线视频上传分析（upload → Celery → report）

### Phase 4: 生产就绪 `[production]`

14. 搭建 Harbor 镜像仓库（替代 `kind load`）
15. 编写 CI pipeline（`docker build` + `docker push` 到 Harbor）
16. 安装 ArgoCD，连接配置仓库（替代 `kubectl apply`）
17. 安装 cert-manager + ClusterIssuer（替代 kind 的 port-forward + 跳过 TLS）
18. Secret 加密：明文 → SealedSecrets 或 SOPS
19. 配置 StorageClass（替代 kind 内置 standard）
20. 配置 imagePullSecret（从 Harbor 拉取镜像）
21. 资源调优、HPA、PodDisruptionBudget、节点亲和性
22. 按迁移清单逐项检查（见 K8S.md 最后一节）

---

## 10. 验证清单

| 检查项 | kind | production |
|--------|------|------------|
| 所有 Pod Running | ✓ | ✓ |
| Ingress 可访问 | ✓ (port-forward) | ✓ (域名) |
| 深蹲离线分析 API 正确 | ✓ | ✓ |
| POST /api/face/detect 返回报告 | ✓ | ✓ |
| 面部实时训练可用 | ✓ | ✓ |
| TLS 证书有效 | 跳过 | ✓ (Let's Encrypt) |
| 多节点 Pod 分布 | ✓ (3 worker) | ✓ (3-5 node) |
| ArgoCD Synced + Healthy | — | ✓ |
| 两个模型文件存在于 backend/worker Pod | ✓ | ✓ |

---

## 修正记录

| # | 修正前 | 修正后 |
|---|--------|--------|
| 1 | 只提及 pose 模型 | 两个模型（pose 30MB + face 3.6MB）都 bake 进 har-mediapipe 层 |
| 2 | 未提及 face API | 验证清单增加 `POST /api/face/detect` |
| 3 | 版本号 0.3.0/0.4.0 | 统一为 1.0.0 |
| 4 | nginx 有 `/models/` 路由 | 删除（模型在镜像里），SSL 移到 Ingress |
| 5 | ConfigMap 有 PYTHONPATH | 删除（bake 模式不需要） |
| 6 | celery 无 probe | 加 liveness probe |
| 7 | 4 层镜像含空 har-pose | 优化为 3 层，合并 pose 到 backend |
| 8 | 无说明 har-face-engine.js | 注明 frontend 仅需 face-ui.js |
| 9 | MinIO 完整部署 | kind 阶段不部署（compose 也从未使用） |
| 10 | 单 nginx.conf | K8s 用独立的 nginx-k8s.conf，与 compose 版分离 |

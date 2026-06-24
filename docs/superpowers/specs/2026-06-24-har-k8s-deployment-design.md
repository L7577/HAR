# HAR K8s 部署设计

> 状态：待审核 | 日期：2026-06-24

## 1. 背景与目标

### 1.1 当前状态

HAR 项目通过 `docker compose` 在单机部署 6 个服务。业务代码（engine-py / pose-py / backend）通过 volume 挂载进容器，仅适合开发调试。

### 1.2 目标

- **阶段一**：kind 单机模拟 3-4 节点 K8s 集群，Kustomize 管理多环境
- **阶段二**：3-5 台物理机生产集群，GitOps 全流程（代码 → CI → 镜像 → CD → 集群）

### 1.3 核心原则

- 代码与配置分离（ConfigMap / Secret）
- 不可变镜像（语义化版本 tag，禁止 `latest`）
- 一切变更走 Git（ArgoCD 同步，禁止 `kubectl edit`）
- 日志 stdout/stderr（`kubectl logs` / Loki）
- 模型文件 bake 进镜像（30MB 无独立 PVC 需求）

---

## 2. 镜像层次重构

当前 volume 挂载模式改为全部代码 bake 进镜像：

```
python:3.12-slim
 └── har-engine:0.3.0        ← COPY har_engine/ + numpy
       └── har-mediapipe:0.2.0  ← + mediapipe + opencv-headless
             └── har-pose:0.3.0    ← COPY har_pose/ + 模型文件
                   └── har-backend:0.4.0  ← COPY app/ + fastapi/celery
```

### 2.1 engine-py/Dockerfile → har-engine:0.3.0

```dockerfile
FROM python:3.12-slim
WORKDIR /app
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY har_engine/ ./har_engine/     # ← 新增
```

### 2.2 mediapipe-base/Dockerfile → har-mediapipe:0.2.0

仅 bump FROM，无业务代码变更：
```dockerfile
FROM har-engine:0.3.0
# ... apt-get + mediapipe install 不变 ...
```

### 2.3 pose-py/Dockerfile → har-pose:0.3.0

```dockerfile
FROM har-mediapipe:0.2.0
COPY har_pose/ ./har_pose/                              # ← 新增
COPY models/pose_landmarker_heavy.task /opt/har-model/  # ← 新增
```

### 2.4 backend/Dockerfile → har-backend:0.4.0

```dockerfile
FROM har-pose:0.3.0
WORKDIR /app
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple/
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ ./app/     # ← 新增
# CMD 移入 K8s Deployment command 字段
```

### 2.5 新增 frontend/Dockerfile → har-frontend:0.1.0

```dockerfile
FROM nginx:alpine
COPY frontend/ /usr/share/nginx/html/
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
# nginx.conf 中 proxy_pass 改为 K8s Service: http://backend:8000
```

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
  DATABASE_URL: "postgresql://har:${DB_PASSWORD}@postgres:5432/har"
  MINIO_ENDPOINT: "minio:9000"
  MINIO_ACCESS_KEY: "minioadmin"
  UPLOAD_DIR: "/tmp/har-uploads"
  CORS_ORIGINS: "*"
  PYTHONPATH: "/app/har-engine:/app/har-pose:/app"
```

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

### 3.3 TLS（cert-manager）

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
| MinIO | Deployment + PVC | 50Gi | standard |
| 上传临时文件 | emptyDir（同 Pod） | — | — |
| 模型文件 | 镜像内置 | — | — |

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
│   ├── minio-deployment.yaml
│   ├── minio-pvc.yaml
│   ├── minio-service.yaml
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
        image: har-backend:0.4.0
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
        image: har-backend:0.4.0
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
```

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
        image: har-frontend:0.1.0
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

#### MinIO Deployment

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: minio-data
  namespace: har
spec:
  accessModes: ["ReadWriteOnce"]
  resources:
    requests:
      storage: 50Gi
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: minio
  namespace: har
spec:
  replicas: 1
  selector:
    matchLabels:
      app: minio
  template:
    metadata:
      labels:
        app: minio
    spec:
      containers:
      - name: minio
        image: minio/minio:latest
        args: ["server", "/data", "--console-address", ":9001"]
        env:
        - name: MINIO_ROOT_USER
          valueFrom:
            configMapKeyRef:
              name: har-config
              key: MINIO_ACCESS_KEY
        - name: MINIO_ROOT_PASSWORD
          valueFrom:
            secretKeyRef:
              name: har-secret
              key: MINIO_SECRET_KEY
        ports:
        - containerPort: 9000
        - containerPort: 9001
        volumeMounts:
        - name: data
          mountPath: /data
        livenessProbe:
          httpGet:
            path: /minio/health/live
            port: 9000
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: minio-data
---
apiVersion: v1
kind: Service
metadata:
  name: minio
  namespace: har
spec:
  ports:
  - name: api
    port: 9000
  - name: console
    port: 9001
  selector:
    app: minio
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
kind load docker-image har-backend:0.4.0 --name har-dev
kind load docker-image har-frontend:0.1.0 --name har-dev
kubectl apply -k deploy/k8s/kind/
```

---

## 8. GitOps 工作流

```
源码仓库 (Gitea/GitHub)         制品仓库 (Harbor)         配置仓库 (Gitea/GitHub)        K8s 集群
┌─────────────────────┐      ┌─────────────────┐      ┌──────────────────────┐      ┌──────────────┐
│ har-engine/         │      │                  │      │ deploy/k8s/          │      │              │
│ har-pose/           │ CI   │ har-engine:0.3.0 │      │   base/              │ CD   │ Namespace:   │
│ har-backend/   ─────┼─────→│ har-pose:0.3.0   │      │   production/   ─────┼─────→│   har         │
│ har-frontend/       │      │ har-backend:0.4.0│      │                      │      │              │
│                      │      │ har-frontend:0.1 │      │                      │      │              │
│ main → 构建+测试     │      │ tag: 0.4.0-abc12 │      │ ArgoCD watch Git    │      │ 自动同步      │
└─────────────────────┘      └─────────────────┘      └──────────────────────┘      └──────────────┘
```

1. **CI**（GitHub Actions / Gitea Actions）：
   - push main → `docker build` 全部镜像 → `docker push` 到 Harbor
   - 镜像 tag：`har-backend:0.4.0-${SHORT_SHA}`

2. **CD**（ArgoCD）：
   - 监控配置仓库中 `deploy/k8s/production/`
   - 检测到镜像 tag 变更 → 自动 apply Kustomize overlay
   - 集群偏离 Git 状态 → 告警 / 自动修复

---

## 9. 实施步骤

### Phase 1: Dockerfile 改造 + 镜像构建

1. 修改 4 个 Dockerfile，添加 COPY 指令 bake 代码
2. 新建 `frontend/Dockerfile`
3. 构建全部镜像，`docker compose up` 验证本地开发仍可用

### Phase 2: K8s 清单编写

4. 编写 `deploy/k8s/base/` 全部 YAML
5. 编写 `deploy/k8s/kind/` overlay + kind 集群配置
6. 编写 `deploy/k8s/production/` overlay
7. 修改 nginx.conf：`proxy_pass http://backend:8000`（K8s Service DNS）

### Phase 3: kind 验证

8. `kind create cluster` → 4 节点
9. 安装 ingress-nginx controller
10. `kind load docker-image` 加载本地镜像
11. `kubectl apply -k deploy/k8s/kind/`
12. 端口转发访问 frontend，上传视频验证离线分析

### Phase 4: 生产就绪

13. 搭建 Harbor 镜像仓库
14. 编写 CI pipeline（镜像构建 + push）
15. 安装 ArgoCD，连接配置仓库
16. 安装 cert-manager + ClusterIssuer
17. 资源调优、HPA、PodDisruptionBudget

---

## 10. 验证清单

| 检查项 | kind | production |
|--------|------|------------|
| 所有 Pod Running | ✓ | ✓ |
| Ingress 可访问 | ✓ (port-forward) | ✓ (域名) |
| 离线分析 API 返回正确 reps | ✓ | ✓ |
| TLS 证书有效 | 跳过 | ✓ (Let's Encrypt) |
| 多节点 Pod 分布 | ✓ (3 worker) | ✓ (3-5 node) |
| ArgoCD Synced + Healthy | — | ✓ |

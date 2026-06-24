# HAR — Kubernetes 部署指南

> k8s 主分支 | compose v1.0.0 已归档到 main 分支 + tag

## 当前 K8s 进展

| 组件 | 状态 | 说明 |
|------|------|------|
| kind 集群 | ✅ Running | 4 节点 (1 control-plane + 3 worker) |
| 5 个 Pod | ✅ 全部 1/1 Ready | backend, celery, frontend, postgres, redis |
| NodePort | ✅ `http://127.0.0.1:8080` | `:30080` → host `:8080` |
| API 代理 | ✅ `/api/health → 200` | nginx → backend FQDN |
| 镜像构建 | ✅ 4/4 | engine, mediapipe, backend, frontend |
| Kustomize | ✅ 3 环境 | base/kind/production |
| 115 测试 | ✅ 全过 | engine-py |
| ingress-nginx | ❌ ImagePullBackOff | 网络不通 |
| 手机访问 | ⚠️ 宿主机 OK，手机 502 | 排查中 |

## 与 compose 版的核心差异

| | compose（main 分支） | K8s（k8s 分支） |
|--|---------------------|-----------------|
| 源码 | volume 挂载（热更新） | COPY 进镜像（不可变） |
| 模型 | nginx 静态文件分发 | bake 在镜像 `/opt/har-model/` |
| 配置 | docker-compose.yml env | ConfigMap + Secret |
| PYTHONPATH | compose env 注入 | 不需要（site-packages） |
| SSL | nginx 自签名证书 | Ingress + cert-manager `[production]` |
| 镜像层 | 4 层（含空 har-pose） | 3 层（pose 合并到 backend） |
| MinIO | 启动但不使用 | 不部署 |

---

## 环境要求与冲突处理

### 前置工具

| 工具 | 最低版本 | 检查命令 | 安装 |
|------|---------|---------|------|
| Docker | 24+ | `docker --version` | 已安装 |
| kind | 0.20+ | `kind version` | `go install sigs.k8s.io/kind@latest` |
| kubectl | 1.28+ | `kubectl version --client` | `curl -LO "https://dl.k8s.io/release/..."` |

### 磁盘空间

K8s 镜像（4 个）约 **2.5GB**，加上 kind 集群 overhead 约 1GB。确保至少 **10GB 可用空间**。

```bash
df -h / | tail -1    # 检查根分区
```

当前环境：18GB 可用，足够。

> 构建后运行 `docker image prune -f` 清理 dangling 层。

### kind 端口规划

kind 集群的 Ingress Controller 需要绑定主机端口。compose 版已占用以下端口，**运行 kind 前必须停止 compose**：

| 端口 | compose | kind | 说明 |
|------|---------|------|------|
| 8000 | backend (FastAPI) | — | kind 内部使用，不映射到宿主机 |
| 8080 | frontend HTTP | **kind Ingress HTTP** | 冲突！二选一 |
| 8443 | frontend HTTPS | **kind Ingress HTTPS** | 冲突！二选一 |
| 5432 | postgres | — | kind 内部使用 |
| 6379 | redis | — | kind 内部使用 |
| 9000 | minio | — | kind 不部署 minio |

### compose 与 kind 不能同时运行

```bash
# 切换到 kind 环境
docker compose down           # 停止 compose，释放端口
kind create cluster ...        # 启动 kind
kubectl apply -k ...           # 部署

# 切换回 compose
kind delete cluster --name har-dev
docker compose up -d
```

> compose 和 kind 都是本地开发工具，同时运行会产生端口冲突。生产集群在远程物理机上，不存在此问题。

---

## 快速开始

### kind（本地模拟）

> kind 用 Docker 容器模拟 K8s 节点，**仅用于开发验证**，不能用于生产。

```bash
# 1. 构建镜像                       [kind] 在本地 Docker daemon 构建
docker build -t har-engine:1.0.0 -f engine-py/Dockerfile engine-py/
docker build -t har-mediapipe:1.0.0 -f mediapipe-base/Dockerfile mediapipe-base/
docker build -t har-backend:1.0.0 -f backend/Dockerfile backend/
docker build -t har-frontend:1.0.0 -f frontend/Dockerfile frontend/

# 2. 创建集群                       [kind] docker 容器模拟节点
kind create cluster --name har-dev --config deploy/k8s/kind/kind-cluster-config.yaml

# 3. 安装 ingress-nginx              [kind] 需要手动安装；生产环境通常预装
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml

# 4. 加载镜像                       [kind] 镜像在本地 Docker，需要导入 kind 内部
kind load docker-image har-backend:1.0.0 --name har-dev
kind load docker-image har-frontend:1.0.0 --name har-dev

# engine 和 mediapipe 是中间层，如果未直接引用可跳过 load

# 5. 部署
kubectl apply -k deploy/k8s/kind/

# 6. 等待就绪                       [通用] kubectl 标准操作
kubectl -n har wait --for=condition=Ready pods --all --timeout=120s

# 7. 访问                           [kind] 无外部 Ingress IP，用 port-forward 代替
kubectl -n har port-forward svc/frontend 8080:80
# 浏览器打开 http://localhost:8080
```

### production（物理集群）

> 以下步骤假设集群已存在（kubeadm / k3s 搭建完毕），ingress-nginx 和 cert-manager 已安装。

```bash
# 1. 构建镜像                       [production] 在 CI 机器上构建
docker build -t har-engine:1.0.0 -f engine-py/Dockerfile engine-py/
docker build -t har-backend:1.0.0 -f backend/Dockerfile backend/
docker build -t har-frontend:1.0.0 -f frontend/Dockerfile frontend/

# 2. 推送到镜像仓库                  [production] 替代 kind load
docker tag har-backend:1.0.0 harbor.example.com/har/har-backend:1.0.0
docker tag har-frontend:1.0.0 harbor.example.com/har/har-frontend:1.0.0
docker push harbor.example.com/har/har-backend:1.0.0
docker push harbor.example.com/har/har-frontend:1.0.0

# 3. 部署                            [通用]
kubectl apply -k deploy/k8s/production/

# 4. 等待就绪
kubectl -n har wait --for=condition=Ready pods --all --timeout=120s

# 5. 获取访问地址                    [production] Ingress 分配外部 IP 或域名
kubectl -n har get ingress
# 浏览器打开 https://har.example.com
```

---

## 镜像层次

```
python:3.12-slim
 └── har-engine:1.0.0              ← numpy + pytest + har_engine/
       └── har-mediapipe:1.0.0      ← mediapipe + opencv-headless
                                      + 模型文件 (pose 30MB + face 3.6MB)
             └── har-backend:1.0.0   ← app/ + har_pose/ + fastapi + celery

nginx:alpine
  └── har-frontend:1.0.0            ← frontend/ + nginx-k8s.conf
```

---

## 服务清单

| Service | 类型 | 副本 | 端口 | 说明 |
|---------|------|------|------|------|
| frontend | Deployment | kind:1 prod:2 | 80 | nginx 静态文件 + API 代理 |
| backend | Deployment | kind:1 prod:3 | 8000 | FastAPI（深蹲 + 面部） |
| celery-worker | Deployment | kind:1 prod:3 | — | 离线视频分析 |
| redis | Deployment | 1 | 6379 | Celery broker + result backend |
| postgres | StatefulSet | 1 | 5432 | 主数据库 |

---

## kind 专用操作 vs 生产操作

> **标注说明**：`[kind]` = 仅限 kind 模拟环境 | `[production]` = 真实物理集群 | `[通用]` = 两种环境均适用

### 集群生命周期

```bash
# 创建集群
kind create cluster --name har-dev --config ...        # [kind]
# 生产：由集群管理员通过 kubeadm/k3s 搭建，开发者不执行

# 删除集群
kind delete cluster --name har-dev                      # [kind]
# 生产：不存在"删除集群"操作，只删除 namespace 或资源
```

### 镜像管理

```bash
# 构建（构建命令相同，但执行位置不同）
docker build -t har-backend:1.0.0 ...                  # [kind] 开发者本机
docker build -t har-backend:1.0.0 ...                  # [production] CI runner

# 加载到集群
kind load docker-image har-backend:1.0.0               # [kind] 导入本地 Docker 镜像
docker push harbor.example.com/har/har-backend:1.0.0  # [production] 推送到镜像仓库
                                                        # 集群通过 imagePullPolicy 自动拉取

# 查看镜像
docker images | grep har-                              # [kind] 看本地 Docker
# [production] 看 Harbor / 镜像仓库 Web UI
```

### 网络访问

```bash
# 暴露服务
kubectl -n har port-forward svc/frontend 8080:80       # [kind] 本地端口转发
                                                        # kind 的 Ingress Controller 没有外部 LB IP

# [production] Ingress Controller 有 NodePort / LoadBalancer IP
# 配合外部 DNS 解析到 Ingress，不需要 port-forward
kubectl -n har get ingress har                         # [production] 查看域名和 IP
```

### 存储

```yaml
# kind：使用默认 StorageClass（kind 内置的 standard）
# 数据存在 kind 容器内，集群删除后数据丢失

# production：使用集群管理员配置的 StorageClass
# 例如 local-path / nfs-client / rook-ceph
# 在 volumeClaimTemplates 中指定 storageClassName
```

### Secret 管理

```yaml
# kind：明文 base64
apiVersion: v1
kind: Secret
stringData:
  DB_PASSWORD: "har-dev-only"    # [kind] 明文，开发用

# production：加密存储
# 方案 A — SealedSecrets：加密后可以安全存入 Git
# 方案 B — External Secrets Operator：从 Vault/AWS Secrets Manager 同步
# 方案 C — SOPS + Age：文件级加密，适合 GitOps
```

### Ingress 与 TLS

```yaml
# kind：无 TLS，无 cert-manager
# kind overlay 删除了 annotations 和 tls 字段
# 通过 port-forward 访问，不经过 Ingress 也可以

# production：
# - Ingress 绑定域名 har.example.com
# - cert-manager 自动从 Let's Encrypt 申请证书
# - TLS 由 Ingress 终结，后端服务用 HTTP
```

### 资源限制

```yaml
# kind：可以宽松（本地开发，资源充足）
resources:
  requests: { cpu: 100m, memory: 256Mi }
  limits:   { cpu: 500m, memory: 512Mi }

# production：根据实际负载监控调优
# - celery-worker 处理视频时需要更多 CPU
# - 使用 HPA 根据 CPU/内存自动扩缩
# - 考虑 GPU 资源（如有 GPU worker 节点跑 mediapipe）
```

### 节点调度

```yaml
# kind：所有 Pod 可以在任意节点（都是 Docker 容器，无区别）

# production：可能需要节点选择
# - GPU 推理 Pod → 调度到 GPU 节点（nodeSelector: nvidia.com/gpu）
# - 数据库 Pod → 调度到 SSD 节点
# - 前端 Pod → 调度到任意节点
```

---

## 环境切换

```bash
# kind（单副本，无 TLS，本地镜像）
kubectl apply -k deploy/k8s/kind/                      # [kind]

# production（多副本，TLS，镜像仓库拉取）
kubectl apply -k deploy/k8s/production/                # [production]
```

---

## 日常操作 `[通用]`

```bash
# 查看状态
kubectl -n har get pods,svc,ingress

# 查看日志
kubectl -n har logs -f deployment/backend
kubectl -n har logs -f deployment/celery-worker

# 重启服务
kubectl -n har rollout restart deployment/backend

# 端口转发调试（kind 日常使用，production 临时调试）
kubectl -n har port-forward svc/backend 8000:8000
kubectl -n har port-forward svc/postgres 5432:5432

# 进入容器
kubectl -n har exec -it deployment/backend -- bash
```

---

## 镜像更新流程

### kind `[kind]`

```bash
# 1. 修改代码
# 2. 重新构建
docker build -t har-backend:1.0.1 -f backend/Dockerfile backend/
# 3. 重新加载到 kind
kind load docker-image har-backend:1.0.1 --name har-dev
# 4. 更新 Deployment image tag
kubectl -n har set image deployment/backend backend=har-backend:1.0.1
# 5. 等待滚动更新完成
kubectl -n har rollout status deployment/backend
```

### production `[production]`

```bash
# 1. 修改代码 + pyproject.toml version → 1.0.1
# 2. CI 构建并推送
docker build -t har-backend:1.0.1 -f backend/Dockerfile backend/
docker tag har-backend:1.0.1 harbor.example.com/har/har-backend:1.0.1
docker push harbor.example.com/har/har-backend:1.0.1
# 3. 更新 deploy/k8s/base/backend-deployment.yaml 中的 image tag
# 4. Git commit + push
# 5. ArgoCD 检测变更 → 自动同步到集群    [production]
#    或手动: kubectl apply -k deploy/k8s/production/
```

---

## 故障排查

```bash
# Pod 起不来                                          [通用]
kubectl -n har describe pod <pod-name>
kubectl -n har logs <pod-name> --previous

# ImagePullBackOff                                   [production]
# 检查镜像仓库认证、image tag 是否正确
kubectl -n har describe pod <pod-name> | grep -A5 "Events"

# 健康检查失败                                        [通用]
kubectl -n har port-forward svc/backend 8000:8000
curl http://localhost:8000/api/health

# 面部检测                                            [通用]
curl -X POST http://localhost:8000/api/face/detect \
  -H "Content-Type: application/json" \
  -d '{"frame":"...","keypoints":[...]}'

# 离线分析                                            [通用]
kubectl -n har logs -f deployment/celery-worker | grep -i error

# 数据库连接                                          [通用]
kubectl -n har exec -it statefulset/postgres -- psql -U har -c "\dt"

# 存储问题                                            [production]
kubectl -n har get pvc
kubectl -n har describe pvc data-postgres-0
```

---

## 从 kind 迁移到 production 检查清单

| 检查项 | 说明 |
|--------|------|
| ☐ 镜像仓库 | Harbor 或其它 registry 已部署，CI 可推送 |
| ☐ imagePullSecret | Deployment 中添加 `imagePullSecrets` |
| ☐ StorageClass | 确认集群有可用的 StorageClass，PVC 指定正确的 storageClassName |
| ☐ Secret 加密 | 替换明文 Secret 为 SealedSecrets / SOPS |
| ☐ Ingress 域名 | 将 `har.example.com` 替换为实际域名 |
| ☐ cert-manager | 确认已安装并配置 ClusterIssuer |
| ☐ 资源调优 | 根据实际负载调整 requests/limits |
| ☐ HPA | 为 backend 和 celery-worker 配置 HorizontalPodAutoscaler |
| ☐ 亲和性/反亲和性 | 确保 Pod 分散在不同节点，数据库固定在 SSD 节点 |
| ☐ 监控告警 | Prometheus + Grafana + Loki 日志采集 |
| ☐ 备份 | PostgreSQL 定期备份到对象存储 |

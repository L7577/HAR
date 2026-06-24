# HAR — Kubernetes 部署指南

> k8s 分支 | 基于 compose v1.0.0

## 与 compose 版的核心差异

| | compose（main 分支） | K8s（k8s 分支） |
|--|---------------------|-----------------|
| 源码 | volume 挂载（热更新） | COPY 进镜像（不可变） |
| 模型 | nginx 静态文件分发 | bake 在镜像 `/opt/har-model/` |
| 配置 | docker-compose.yml env | ConfigMap + Secret |
| PYTHONPATH | compose env 注入 | 不需要（site-packages） |
| SSL | nginx 自签名证书 | Ingress + cert-manager |
| 镜像层 | 4 层（含空 har-pose） | 3 层（pose 合并到 backend） |
| har-pose 服务 | 独立容器（sleep infinity） | 不部署（代码在 backend 镜像） |
| MinIO | 启动但不使用 | 不部署 |

## 快速开始（kind）

```bash
# 1. 构建镜像
docker build -t har-engine:1.0.0 -f engine-py/Dockerfile engine-py/
docker build -t har-mediapipe:1.0.0 -f mediapipe-base/Dockerfile mediapipe-base/
docker build -t har-backend:1.0.0 -f backend/Dockerfile backend/
docker build -t har-frontend:1.0.0 -f frontend/Dockerfile frontend/

# 2. 创建 kind 集群（4 节点：1 control-plane + 3 worker）
kind create cluster --name har-dev --config deploy/k8s/kind/kind-cluster-config.yaml

# 3. 安装 ingress-nginx
kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/main/deploy/static/provider/kind/deploy.yaml

# 4. 加载镜像到 kind
kind load docker-image har-engine:1.0.0 --name har-dev
kind load docker-image har-mediapipe:1.0.0 --name har-dev
kind load docker-image har-backend:1.0.0 --name har-dev
kind load docker-image har-frontend:1.0.0 --name har-dev

# 5. 部署
kubectl apply -k deploy/k8s/kind/

# 6. 等待就绪
kubectl -n har wait --for=condition=Ready pods --all --timeout=120s

# 7. 访问
kubectl -n har port-forward svc/frontend 8080:80
# 浏览器打开 http://localhost:8080
```

## 镜像层次

```
python:3.12-slim
 └── har-engine:1.0.0              ← numpy + pytest + har_engine/
       └── har-mediapipe:1.0.0      ← mediapipe + opencv-headless
                                      + pose_landmarker_heavy.task (30MB)
                                      + face_landmarker.task (3.6MB)
             └── har-backend:1.0.0   ← app/ + har_pose/ + fastapi + celery

nginx:alpine
  └── har-frontend:1.0.0            ← frontend/ + nginx-k8s.conf
```

## 服务清单

| Service | 类型 | 副本 (kind/prod) | 端口 |
|---------|------|-----------------|------|
| frontend | Deployment | 1 / 2 | 80 |
| backend | Deployment | 1 / 3 | 8000 |
| celery-worker | Deployment | 1 / 3 | — |
| redis | Deployment | 1 / 1 | 6379 |
| postgres | StatefulSet | 1 / 1 | 5432 |
| ingress | Ingress (nginx) | — | 80/443 |

## 环境切换

```bash
# kind（单副本，无 TLS）
kubectl apply -k deploy/k8s/kind/

# production（多副本，TLS）
kubectl apply -k deploy/k8s/production/
```

## 日常操作

```bash
# 查看状态
kubectl -n har get pods,svc,ingress

# 查看日志
kubectl -n har logs -f deployment/backend
kubectl -n har logs -f deployment/celery-worker

# 重启服务
kubectl -n har rollout restart deployment/backend

# 更新镜像（先构建新版本，修改 tag，然后 apply）
kubectl -n har set image deployment/backend backend=har-backend:1.0.1

# 端口转发调试
kubectl -n har port-forward svc/backend 8000:8000
kubectl -n har port-forward svc/postgres 5432:5432

# 进入容器
kubectl -n har exec -it deployment/backend -- bash
```

## 配置

| 资源 | 管理方式 |
|------|---------|
| 非敏感配置 | `deploy/k8s/base/configmap.yaml` |
| 密码/密钥 | `deploy/k8s/base/secret.yaml`（kind 明文，生产用 SealedSecrets） |
| TLS 证书 | `deploy/k8s/production/certificate.yaml`（cert-manager） |
| 副本数/资源 | `deploy/k8s/{kind,production}/` overlay patches |

## 镜像更新流程

```bash
# 1. 修改代码 + pyproject.toml version
# 2. 构建并打 tag
docker build -t har-backend:1.1.0 -f backend/Dockerfile backend/
docker tag har-backend:1.1.0 harbor.example.com/har/har-backend:1.1.0

# 3. 推送
docker push harbor.example.com/har/har-backend:1.1.0

# 4. 更新 deploy/k8s/base/backend-deployment.yaml 中的 image tag
# 5. Git commit + push → ArgoCD 自动同步
```

## 故障排查

```bash
# Pod 起不来
kubectl -n har describe pod <pod-name>
kubectl -n har logs <pod-name> --previous

# 健康检查失败
kubectl -n har port-forward svc/backend 8000:8000
curl http://localhost:8000/api/health

# 面部检测不通
curl -X POST http://localhost:8000/api/face/detect \
  -H "Content-Type: application/json" \
  -d '{"frame":"...","keypoints":[...]}'

# 离线分析结果
kubectl -n har logs -f deployment/celery-worker | grep -i error

# 数据库连接
kubectl -n har exec -it statefulset/postgres -- psql -U har -c "\dt"
```

# HAR — Human Activity Recognition 运动训练分析平台

## 1. 行动规则（每次必须执行）

**先通读本文件全部规则，遗漏任何一条即违规。**

### 1.1 改代码前三问

1. **缺什么依赖？** — 对照 `pyproject.toml` / `package.json` 确认
2. **缺什么镜像？** — `docker images` 查过没有？官方能用的不自建
3. **镜像是否需要重建？** — 依赖变了 → 改 Dockerfile；只改代码 → 挂载跑

未完成三步，禁止写代码。

### 1.2 环境铁律

**本地无任何运行时环境：没有 Python、Node、pip、npm、npx。一切操作通过 Docker。**

---

## 2. 镜像

### 2.1 已有镜像

| 镜像 | 来源 | 版本 | 内容 |
|------|------|------|------|
| `har-engine` | `engine-py/Dockerfile` | `pyproject.toml` → `1.0.0` | numpy, pytest, har-engine |
| `har-mediapipe` | `mediapipe-base/Dockerfile` | 跟随 har-engine 版本 | mediapipe, opencv-headless, GL 库 |
| `har-pose` | `pose-py/Dockerfile` | `pyproject.toml` → `1.0.0` | 代码挂载，依赖在 har-mediapipe |
| `har-backend` | `backend/Dockerfile` | `pyproject.toml` → `1.0.0` | fastapi, celery, redis, face API |

> 版本号以各组件 `pyproject.toml` 为准，Docker tag 与之保持一致。修改 `pyproject.toml` 版本后，重建镜像并更新 `docker-compose.yml` 中对应的 tag。
| `node:20-alpine` | 官方 | 前端 JS 测试与构建 |
| `nginx:alpine` | 官方 | 前端生产 |
| `redis:7-alpine` | 官方 | 消息队列/缓存 |
| `postgres:16-alpine` | 官方 | 主数据库 |
| `minio/minio:latest` | 官方 | 媒体文件 |

禁止自建已有官方镜像的重复品。禁止把所有依赖塞进一个镜像。

### 2.2 代码 vs 依赖在镜像中的处理

| 类型 | 处理 | 示例 |
|------|------|------|
| 第三方依赖 | Dockerfile 里 `pip install` | numpy, fastapi |
| 本地包依赖 | `COPY → pip install → rm`（临时拷贝安装后删除） | har-engine 被 har-pose 依赖 |
| 应用代码 | compose 里 `-v` 挂载，不进镜像 | backend/app/ |

### 2.3 版本号规则

**每个组件独立版本，以各自的 `pyproject.toml` 为源头。**

| 规则 | 说明 |
|------|------|
| 版本源头 | `pyproject.toml` 的 `version` 字段，Docker tag 与之保持一致 |
| 版本格式 | `MAJOR.MINOR.PATCH`（语义化版本） |
| MAJOR 升级 | 破坏性 API 变更、不向后兼容 |
| MINOR 升级 | 新增功能、新增端点、新增分析器 |
| PATCH 升级 | bug 修复、性能优化、阈值调整 |

**版本独立演进示例：**
```
har-engine:1.0.0  ──→ 1.0.1 (修 bug) ──→ 1.1.0 (加俯卧撑)
har-mediapipe:1.0.0 ──────────────────→ 1.1.0 (mediapipe 升级)
har-pose:1.0.0     ───────────────────→ 1.0.1 (只改代码，不改版本号因为挂载生效)
har-backend:1.0.0  ──→ 1.1.0 (加端点)
```

### 2.4 何时重建镜像

- 只改代码 → 不重建，挂载生效
- 改了 `pyproject.toml` / `Dockerfile` → 需要重建，版本号按上述规则升级
- **改 Dockerfile ≠ 立即重建。** 改动确认正确后，一次性重建，不要改一行试一次
- 重建后立即 `docker image prune -f`

---

## 3. 容器

### 3.1 核心原则

**禁止为每条命令启动新容器。** 两种模式：

**模式一（首选）：常驻容器 + exec**
```bash
docker run -d --name har-dev -v $(pwd)/engine-py:/app har-engine:1.0.0 sleep infinity
docker exec har-dev python -m pytest tests/ -v
# ... 后续全部 exec，复用同一容器 ...
```

**模式二：单次批量**
```bash
docker run --rm -v $(pwd)/engine-py:/app har-engine:1.0.0 bash -c "python -c 'import har_engine' && pytest tests/ -v"
```

### 3.2 何时重建容器

镜像变更后，旧容器必须销毁重建：
```bash
docker stop har-dev && docker rm har-dev
docker build -t har-engine:1.0.0 -f engine-py/Dockerfile engine-py/
docker run -d --name har-dev -v $(pwd)/engine-py:/app har-engine:1.0.0 sleep infinity
```

---

## 4. TDD 铁律

**没有失败的测试，禁止写一行实现代码。**

```
RED（写失败测试）→ 验证失败 → GREEN（最小实现）→ 验证通过 → REFACTOR
     ↑                                                          |
     └──────────────────────────────────────────────────────────┘
```

每步不可跳过。先写代码再补测试 = 自欺欺人。"太简单"不是借口。

---

## 5. 代码规范

### 5.1 必须

- `@dataclass` 定义数据类型，参照 `types.py`
- 所有函数标注类型（参数 + 返回值）
- numpy 在工具模块（angle.py, pipeline.py）可顶部 import，纯数据模块（types.py）延迟 import
- 只能 import 已存在的模块
- `__init__.py` 可选依赖用 `try/except ModuleNotFoundError`

### 5.2 Git

- 格式：`type(scope): description` — `feat(engine-py): add squat analyzer`
- 类型：`feat / fix / docs / refactor / test`
- 作用域：`engine-py / docs / frontend / infra`
- **禁止 `Co-Authored-By` 行**

### 5.3 禁止

- 本地执行 `pip / python / node / npm / npx`
- 逐条命令启动独立容器
- Poetry / Hatch / 非 setuptools 构建系统
- 跳过类型标注
- 编造 API / 类 / 函数名
- 测试通过前声称完成
- 容器运行时 `pip install` / `apt-get`

---

## 6. 验证

```bash
docker exec har-dev python -m pytest tests/ -v          # 全量
docker exec har-dev python -m pytest tests/test_xxx.py -v  # 单文件
docker exec har-dev python -m pytest tests/ -v --lf     # 仅失败
```

测试不通过 = 未完成。

---

## 7. 项目

### 7.1 概要

运动动作分析平台，摄像头/视频 + MediaPipe Pose → 实时/离线动作识别、计数、质量评估。

### 7.2 技术栈

| 维度 | 选择 |
|------|------|
| 语言 | Python ≥3.12 |
| 构建 | setuptools（非 Poetry/Hatch） |
| 类型 | `@dataclass` + `list[Type]` |
| 测试 | pytest ≥8.0 |
| 环境 | 仅 Docker |

### 7.3 组件

| 组件 | 关键文件 |
|------|----------|
| engine-py | `types.py`, `base.py`, `angle.py`, `pipeline.py`, `analyzers/squat.py` |
| face 子系统 | `face_skin.py`, `face_recommend.py`, `face_pipeline.py`, `face_quality.py` |
| pose-py | `har_pose/base.py`, `har_pose/mediapipe_estimator.py`, `har_pose/face_estimator.py` |
| backend | `app/main.py`, `app/config.py`, `app/api/face.py`, `app/tasks/worker.py` |
| frontend | `js/app.js`, `js/camera.js`, `js/face-ui.js`, `js/renderer.js`, `index.html` |
| engine-js | `har-engine.js`, `har-face-engine.js` |
| K8s 编排 | `deploy/k8s/` (Kustomize base/kind/production) |

### 7.4 当前状态

**代码与测试（2026-06-25）：**
- ✅ engine-py：115 测试全过（29 身体 + 86 面部）
- ✅ 深蹲实时 + 离线完整可用
- ✅ 面部 12 区皮肤检测 + 训练建议（后端 API）
- ✅ 面部实时训练追踪（扭嘴/鼓腮/眯眼）
- ⚠️ pose-py / backend / frontend / engine-js：零测试

**K8s 迁移（kind 验证通过）：**
- ✅ kind 集群 4 节点 Running
- ✅ 5 Pods 全部 1/1 Ready (backend, celery, frontend, postgres, redis)
- ✅ NodePort 访问 `http://127.0.0.1:8080` 正常
- ✅ API 代理 `/api/health → 200`
- ✅ Kustomize 3 环境 (base/kind/production)
- ⚠️ 手机 NodePort 访问 502（宿主机正常）
- ⬜ ingress-nginx（网络不通，ImagePullBackOff）
- ⬜ 生产级 Secret 加密
- ⬜ CI/CD (Harbor + ArgoCD)

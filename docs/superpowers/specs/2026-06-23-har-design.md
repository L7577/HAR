# HAR — 运动动作识别应用 设计文档

> 2026-06-23 | MVP v1 | 深蹲动作分析

## 一、项目目标

构建一个动作识别应用，帮助教练和运动员分析运动动作质量。MVP 阶段聚焦**深蹲**动作的实时分析与离线视频分析，后续扩展至俯卧撑、引体向上、网球、跑步、拳击等项目。

### MVP 成功标准

- [ ] 深蹲实时计数正确（±1 误差可接受）
- [ ] 显示膝关节角度、躯干倾角（实时数字）
- [ ] 深度不足时告警（如"蹲深一些"）
- [ ] 躯干前倾过大时告警（如"腰背挺直"）
- [ ] 上传深蹲视频 → 拿到逐 rep 详细报告
- [ ] `docker compose up` 一键启动全部服务

---

## 二、总体架构

三层分离设计，各层独立可替换：

```
┌─────────────────────────────────────────────────────────────────┐
│                      frontend（独立前端）                        │
│                                                                 │
│  实时链路（本地自闭环）：                                        │
│    摄像头 → MediaPipe JS(GPU/WebGL) → engine-js(角度+状态机)     │
│    → Canvas 骨架渲染 + 实时数据展示                              │
│                                                                 │
│  离线链路：                                                      │
│    上传视频 → HTTP POST → backend                                │
└─────────────────────────────────────────────────────────────────┘
                    │ HTTP REST
                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      backend（薄 API 层）                        │
│                                                                 │
│  FastAPI: 接收上传 / 返回报告 / 触发 Celery 任务                  │
│  不做任何分析逻辑，只做路由和序列化                                │
└─────────────────────────────────────────────────────────────────┘
                    │ 调用
                    ▼
┌──────────────┬──────────────────┬───────────────────────────────┐
│  engine-py   │     pose-py      │        engine-js              │
│  (Python)    │   (Python)       │       (JavaScript)            │
│              │                  │                               │
│  角度计算     │  MediaPipe       │  同 engine-py 算法             │
│  状态机       │  服务端实现       │  前端实时分析用               │
│  质量判定     │  离线视频逐帧提取  │  浏览器 GPU 推理              │
│  报告生成     │                  │                               │
└──────────────┴──────────────────┴───────────────────────────────┘
```

### 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 实时分析位置 | 前端（浏览器） | 利用 GPU/WebGL，零延迟，零后端压力 |
| 离线分析位置 | 后端 Celery | 视频逐帧处理，服务端可控 |
| 姿态估计 | MediaPipe（前端 JS + 后端 Python） | CPU/GPU 均可，33 关键点，开源 |
| 后端框架 | FastAPI | async 原生，WebSocket 和 REST 都支持 |
| 前后端关系 | 完全分离，独立部署 | 便于后续升级前端（Vue 3）或替换后端 |
| 分析引擎 | 独立库，零 Web 依赖 | 可替换为 ML 模型或第三方方案 |
| 部署 | Docker Compose（本地） | MVP 快速迭代，后续迁移 K8s |
| 用户系统 | MVP 暂不引入 | 纯工具形态，降低复杂度 |
| 数据库 | SQLite（仅存分析结果） | MVP 足够，后续换 PostgreSQL |

---

## 三、项目结构

```
HAR/
├── backend/                        # FastAPI 薄 API 层
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                 # CORS 配置、路由注册、启动
│   │   ├── config.py               # pydantic-settings 配置管理
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── upload.py           # POST /api/upload → Celery 任务
│   │   │   ├── task.py             # GET /api/task/{id} → 状态查询
│   │   │   └── report.py           # GET /api/report/{id} → 完整报告
│   │   └── tasks/
│   │       ├── __init__.py
│   │       └── worker.py           # Celery 任务：调 pose-py + engine-py
│   ├── tests/
│   │   ├── test_upload.py
│   │   └── test_report.py
│   ├── Dockerfile
│   └── pyproject.toml              # depends on har-engine, har-pose

├── engine-py/                      # Python 分析引擎（零 Web 依赖）
│   ├── pyproject.toml
│   └── har_engine/
│       ├── __init__.py
│       ├── types.py                # KeypointFrame, AngleResult, RepResult, AnalysisReport
│       ├── base.py                 # BaseAnalyzer 抽象类
│       ├── pipeline.py             # EMA 滤波、状态机框架
│       ├── angle.py                # 角度计算工具（向量的夹角）
│       └── analyzers/
│           ├── __init__.py
│           └── squat.py            # SquatAnalyzer(BaseAnalyzer)

├── engine-js/                      # JavaScript 分析引擎（前端实时用）
│   └── har-engine.js               # 同算法 JS 实现
│       ├── angleCalc()             # 角度计算
│       ├── emaFilter()             # EMA 平滑
│       ├── stateMachine()          # 通用状态机
│       └── squatAnalyzer()         # 深蹲规则

├── pose-py/                        # 服务端姿态估计（可替换）
│   ├── pyproject.toml
│   └── har_pose/
│       ├── __init__.py
│       ├── base.py                 # BasePoseEstimator 抽象类
│       ├── mediapipe_estimator.py  # MediaPipe Python 实现
│       └── schemas.py              # 关键点标准格式（33点，xyz+visibility）

├── frontend/                       # 独立前端（MVP: 纯 HTML/CSS/JS）
│   ├── index.html                  # 主页面（摄像头区域 + 控制按钮 + 数据面板）
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   ├── app.js                  # 入口：初始化、模式切换
│   │   ├── camera.js               # getUserMedia + MediaPipe JS 初始化
│   │   ├── renderer.js             # Canvas 骨架绘制 + 角度标注
│   │   ├── api.js                  # HTTP 上传 / 查询报告
│   │   └── ui.js                   # 数据面板更新、告警展示
│   ├── lib/
│   │   └── har-engine.js           # engine-js（本地引用或 npm link）
│   └── Dockerfile

├── docker-compose.yml              # backend + celery-worker + redis + frontend
├── README.md
└── docs/
    └── superpowers/
        └── specs/
            └── 2026-06-23-har-design.md
```

---

## 四、核心领域模型

### 4.1 BaseAnalyzer（分析引擎抽象）

所有运动项目实现同一接口，分析引擎不依赖具体动作：

```python
class BaseAnalyzer(ABC):
    """动作分析器抽象基类"""

    @property
    @abstractmethod
    def required_keypoints(self) -> list[int]:
        """返回需要的 MediaPipe 关键点 ID 列表"""
        ...

    @abstractmethod
    def calculate_angles(self, keypoints: KeypointFrame) -> dict[str, float]:
        """输入关键点 → 输出所有关节角度"""
        ...

    @abstractmethod
    def update_state(self, angles: dict[str, float], dt: float) -> StateTransition:
        """状态机核心：输入角度 + 时间差 → 更新状态并返回"""
        ...

    @abstractmethod
    def evaluate_rep(self, rep: RepData) -> RepGrade:
        """一次完整动作后，评估质量等级"""
        ...

    @abstractmethod
    def alerts(self, angles: dict[str, float], state: str) -> list[str]:
        """实时纠错提示"""
        ...
```

### 4.2 数据结构

```python
# types.py — 引擎通用类型

@dataclass
class Keypoint:
    x: float; y: float; z: float; visibility: float

KeypointFrame = list[Keypoint]  # 33 个关键点

@dataclass
class FrameResult:
    """单帧分析输出"""
    state: str                   # standing | descending | bottom | ascending
    rep_count: int
    angles: dict[str, float]     # {"left_knee": 112.5, "right_knee": 110.2, "torso": 8.3}
    alerts: list[str]            # ["蹲深一些", "腰背挺直"]
    timestamp: float

@dataclass
class RepGrade:
    """单次动作质量评定"""
    rep_number: int
    depth_angle: float           # 底部膝角
    torso_deviation: float       # 躯干偏离垂线角度
    knee_over_toes: bool         # 膝盖是否过脚尖
    grade: str                   # good | shallow | poor_form
    alerts: list[str]

@dataclass
class AnalysisReport:
    """离线完整报告"""
    exercise: str
    total_reps: int
    reps: list[RepGrade]
    angle_timeline: list[dict]   # 逐帧角度序列
    summary: ReportSummary

@dataclass
class ReportSummary:
    good_reps: int
    shallow_reps: int
    poor_form_reps: int
    avg_depth: float
```

### 4.3 BasePoseEstimator（姿态估计抽象）

```python
class BasePoseEstimator(ABC):
    """姿态估计器抽象基类"""

    @abstractmethod
    def extract(self, frame: np.ndarray) -> KeypointFrame:
        """输入 RGB 图像帧 → 输出 33 个标准关键点"""
        ...

    @abstractmethod
    def extract_batch(self, frames: list[np.ndarray]) -> list[KeypointFrame]:
        """批量提取（可选优化）"""
        ...
```

### 4.4 深蹲状态机

```
                    ┌──────────────────────────────────┐
                    │                                  │
                    ▼                                  │
              ┌──────────┐    膝角开始减小    ┌──────────────┐
              │ STANDING │ ───────────────▶ │ DESCENDING   │
              │ 膝角>155°│                   │ 155°>膝角>100°│
              └──────────┘                   └──────┬───────┘
                    ▲                               │ 膝角≤100°
                    │                               ▼
                    │                        ┌──────────┐
                    │                        │  BOTTOM  │
                    │                        │ 膝角≤100°│
                    │                        └────┬─────┘
                    │                             │ 膝角开始增大
                    │                             ▼
              ┌─────┴─────┐                ┌──────────────┐
              │ rep_count │◀───────────────│  ASCENDING   │
              │   += 1    │  膝角≥155°     │ 100°<膝角<155°│
              └───────────┘                └──────────────┘
```

### 4.5 深蹲质量判定阈值

| 指标 | 优秀 | 合格 | 需改进 |
|------|------|------|--------|
| 底部膝角 | 80-100° | 100-110° | >110°（深度不足） |
| 躯干倾角 | <10° | 10-20° | >20°（弯腰代偿） |
| 膝盖过脚尖 | 否 | 否 | 是（重心前移） |
| 左右膝角差 | <5° | 5-10° | >10°（不对称） |

---

## 五、数据流与通信协议

### 5.1 实时链路（前端自闭环）

```
浏览器内部流程（无后端参与）：

getUserMedia()
  → MediaPipe Pose (WebGL/GPU)
  → 每帧 33 个关键点 [x,y,z,v]
  → engine-js:
      ├─ EMA 平滑坐标
      ├─ 计算角度（膝角、躯干角）
      ├─ 状态机判定 + 防抖（3 帧窗口）
      ├─ 质量判定 + 告警生成
      └─ 计数更新
  → Canvas 绘制骨架 + 角度叠加
  → UI 更新（计数、角度数值、告警文字）
```

前端分析结果通过 HTTP POST 发送给后端用于存储（可选）：

```json
// POST /api/session
{
  "exercise": "squat",
  "duration_seconds": 120,
  "total_reps": 15,
  "avg_depth": 88.5,
  "good_reps": 12,
  "shallow_reps": 3
}
```

### 5.2 离线链路

```
前端 → HTTP POST /api/upload (multipart/form-data, video file)
  → FastAPI 存储视频到临时目录
  → 创建 Celery 任务 → 返回 {"task_id": "uuid"}
  → 前端轮询 GET /api/task/{task_id}
    ├── {"status": "processing", "progress": 45}
    └── {"status": "completed"}

  → 前端 GET /api/report/{task_id} → AnalysisReport JSON
```

### 5.3 REST API

| 方法 | 路径 | 请求 | 响应 |
|------|------|------|------|
| POST | `/api/upload` | multipart video | `{"task_id": "uuid"}` |
| GET | `/api/task/{id}` | — | `{"status", "progress"}` |
| GET | `/api/report/{id}` | — | `AnalysisReport` |
| POST | `/api/session` | 实时会话汇总（可选，MVP 不必须） | `{"saved": true}` |

---

## 六、数据平滑与容错

### 6.1 关键点缺失处理

```
每帧到达:
  ├── 必备关键点可见度 ≥ 0.5 → 正常分析
  ├── 部分缺失（如单侧膝被遮挡）
  │     → 用可见侧角度替代，标记 "asymmetric"
  └── 核心关键点缺失（双侧髋/膝全丢）
        → 跳过该帧，保持上一次状态
        → 连续跳帧 > 5 帧 → 状态机 RESET，告警"请正对摄像头"
```

### 6.2 EMA 平滑（两层）

```
第一层：关键点坐标 EMA（α=0.3）
  smoothed_kp = α * raw_kp + (1-α) * prev_kp

第二层：关节角度 EMA（α=0.5）
  smoothed_angle = α * raw_angle + (1-α) * prev_angle
```

### 6.3 状态机防抖（Hysteresis）

每个状态转换需**连续 ≥ 3 帧**满足条件才触发：

```
STANDING → DESCENDING: 膝角 < 155°, 连续 3 帧
DESCENDING → BOTTOM:   膝角 ≤ 100°, 连续 3 帧
BOTTOM → ASCENDING:    膝角 > 100°, 连续 3 帧
ASCENDING → STANDING:  膝角 ≥ 155°, 连续 3 帧 → count++
```

在 10fps 采样率下，3 帧 ≈ 0.3 秒，足以过滤抖动误触发。

---

## 七、可替换性验证矩阵

| 要替换的组件 | 影响范围 | 操作方式 |
|-------------|---------|---------|
| 深蹲判定规则 → ML 模型 | 仅 `engine-py/har_engine/analyzers/` | 新建 `squat_ml.py`，实现 `BaseAnalyzer` |
| MediaPipe → YOLO/RTMPose | 仅 `pose-py/` 和前端 `camera.js` | 实现 `BasePoseEstimator`，改配置 |
| 增加俯卧撑等新动作 | 仅 `engine-py/analyzers/` + `engine-js/` | 新建实现类 |
| FastAPI → 其他框架 | 仅 `backend/` | 重写 API 层，引擎和姿态层不动 |
| 前端 HTML → Vue 3 | 仅 `frontend/` | 后端无感知 |
| SQLite → PostgreSQL | 仅 `backend/config.py` | 改连接字符串 |

---

## 八、测试策略

### 8.1 引擎测试（纯单元测试，零 I/O）

```
engine-py/tests/
├── test_angle.py             # 向量夹角计算（手动验证的已知输入/输出）
├── test_state_machine.py     # 注入模拟角度序列 → 验证状态转换
├── test_squat.py             # 注入模拟关键点序列 → 验证计数与质量
├── test_smoothing.py         # EMA 滤波器正确性
└── fixtures/
    ├── squat_perfect.json    # 标准深蹲关键点序列
    └── squat_shallow.json    # 深度不足的关键点序列
```

运行方式：`cd engine-py && pytest`（无需摄像头、无需启动服务）

### 8.2 后端 API 测试

```
backend/tests/
├── test_upload.py            # 模拟上传 → 验证 task_id 返回
├── test_report.py            # 模拟分析结果 → 验证报告序列化
└── fixtures/
    └── sample_video.mp4      # 短测试视频（5 秒深蹲）
```

### 8.3 前端测试（浏览器手动验证）

- 打开页面 → 摄像头授权 → 做深蹲 → 看计数 + 骨架
- 上传测试视频 → 等待处理 → 看报告

---

## 九、开发顺序（MVP 里程碑）

```
Phase 1: engine-py        Python 分析引擎         pytest 全部通过
         → 注入关键点 JSON → 正确输出计数、角度、告警

Phase 2: pose-py          服务端姿态估计           图片 → 33 关键点坐标
         → MediaPipe Python 封装

Phase 3: backend           FastAPI + Celery        curl 上传视频 → JSON 报告
         → 离线链路端到端跑通

Phase 4: engine-js         JS 分析引擎            浏览器 console 可调
         → engine-py 算法翻译为 JS

Phase 5: frontend          前端 + 实时链路         摄像头 → 骨架 + 计数 + 告警
         → 集成 engine-js + MediaPipe JS
         → docker compose up 一键启动
```

Phase 1→4 的依赖链确保每一步都可独立验证，Phase 5 是在 1-4 全部通过后的集成。

---

## 十、依赖与部署

### docker-compose.yml 拓扑

```yaml
services:
  redis:
    image: redis:7-alpine

  celery-worker:
    build: ./backend
    command: celery -A app.tasks.worker worker
    depends_on: [redis]
    environment:
      - CELERY_BROKER_URL=redis://redis:6379/0

  backend:
    build: ./backend
    ports: ["8000:8000"]
    depends_on: [redis, celery-worker]
    volumes:
      - uploads:/tmp/har-uploads

  frontend:
    build: ./frontend
    ports: ["8080:80"]
    depends_on: [backend]
```

### Python 依赖（engine-py）

只有 `numpy`。分析引擎零第三方依赖，保证可移植性。

### Python 依赖（pose-py）

`mediapipe` + `opencv-python` + `numpy`。

---

## 十一、后续扩展路径

1. **更多动作** — 在 `engine-py/analyzers/` 和 `engine-js/` 中新增 `pushup.py`、`pullup.py`
2. **用户系统** — backend 新增 `auth.py`（JWT），引入 PostgreSQL
3. **前端升级** — `frontend/` 替换为 Vue 3 + TypeScript
4. **ML 模型替代规则引擎** — 在 `engine-py/analyzers/ml_based/` 实现 `BaseAnalyzer`
5. **网球/跑步/拳击** — 引入专项分析模块，参考 doit.md 中列出的开源项目
6. **K8s 部署** — 按 doit.md 的 K8s 架构迁移，GPU 节点调度推理服务
7. **更多姿态估计器** — YOLO/RTMPose 实现 `BasePoseEstimator`

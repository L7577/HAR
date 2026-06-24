# 面部分析与肌肉训练 — 设计文档

> 2026-06-24 | v0.1 | 面部皮肤检测 + 动作建议 + 训练追踪

## 一、目标

在现有深蹲分析平台上，增加面部分析子系统：
1. **静态检测** — 一键拍照分析面部皮肤状态（皱纹、毛孔、肤色、对称性）
2. **训练建议** — 根据检测结果推荐对应的面部肌肉训练动作
3. **动作追踪** — 实时追踪面部训练动作的完成次数和质量

## 二、检测完整覆盖

基于 MediaPipe FaceMesh 468 关键点 + OpenCV 纹理分析，覆盖 **12 区域 + 3 全局评估**：

### 2.1 皱纹 / 纹理检测

| # | 区域 | FaceMesh 关键点 | 检测方法 | 输出 |
|---|------|----------------|---------|------|
| 1 | **法令纹** (鼻唇沟) | 鼻翼 64/294 → 嘴角 61/291 | Canny 边缘密度 + LBP 纹理能量 | 0-100 评分 |
| 2 | **鱼尾纹** | 外眼角 33/263 外侧 40×60px | 边缘密度 + 各向异性方向一致性 | 0-100 评分 |
| 3 | **眉间纹** (川字纹) | 眉心 168 上下 30×50px | 垂直边缘占比 + 灰度方差 | 0-100 评分 |
| 4 | **抬头纹** (额纹) | 眉上 KP 8-10, 67-69, 108-110 连线带状区 | 水平边缘占比 + 线状连续性 | 0-100 评分 |
| 5 | **眼下纹** | 下眼睑 KP 27-30, 257-260 下方 50×30px | 边缘密度 | 0-100 评分 |
| 6 | **嘴角纹** (木偶纹) | 嘴角 61/291 → 下颌 147/377 连线中段 | 斜向边缘占比 | 0-100 评分 |

### 2.2 皮肤质地检测

| # | 区域 | 检测方法 | 输出 |
|---|------|---------|------|
| 7 | **面颊毛孔** | 颧骨区 KP 116-119, 345-348，高斯差分斑点检测 | 0-100 评分 |
| 8 | **鼻部毛孔/黑头** | 鼻翼区 KP 1-5, 44-49，暗斑密度 + 圆形度 | 0-100 评分 |
| 9 | **肤色均匀度** | 前额 vs 面颊 vs 下颌三区亮度标准差 | 0-100 均匀度指数 |
| 10 | **黑眼圈** | 下眼睑区亮度均值 vs 面颊基准亮度 | 轻微/中等/明显 |

### 2.3 面部结构检测

| # | 区域 | 检测方法 | 输出 |
|---|------|---------|------|
| 11 | **下颌线清晰度** | 轮廓 KP 0-16，Canny 边缘梯度强度 | 0-100 清晰度 |
| 12 | **面部对称性** | 12 对双侧关键点 (眉毛、眼角、嘴角、法令纹、下颌) | 0-100 对称度 |

### 2.4 全局评估

| # | 项目 | 方法 | 输出 |
|---|------|------|------|
| A | **综合评分** | 12 项加权平均 | 皮肤年龄指数 (20-70) |
| B | **问题热力图** | 每项标准化，叠加到面部模板图 | 可视化热点区域 |
| C | **改善建议** | 规则映射: 检测项 → 练习动作 → 次数/组数 | 个性化训练计划 |

---

## 三、训练建议规则

### 3.1 检测→动作映射

| 检测高分段 | 推荐动作 | 组/次 | 核心指标 |
|-----------|---------|-------|---------|
| 法令纹 ≥ 40 | 鼓腮 (PuffCheek) | 15×3 | 双颊鼓气幅度、对称性、保持时长 |
| 法令纹 ≥ 50 | 扭嘴 (MouthTwist) | 10×2 | 嘴角横向位移、左右交替完整度 |
| 法令纹 ≥ 50 | 鼻唇沟推压 (NlfPress) | 20×2 | 指尖按压+对抗力度 |
| 鱼尾纹 ≥ 50 | 眯眼 (EyeSquint) | 15×3 | 眼裂闭合度、放松阶段完整度 |
| 鱼尾纹 ≥ 40 | 睁眼放松 (EyeWiden) | 10×2 | 眼裂扩大幅度 |
| 眉间纹 ≥ 40 | 抬眉 (BrowLift) | 10×2 | 眉峰上抬高度、左右对称 |
| 眉间纹 ≥ 50 | 眉心放松 (GlabellaRelax) | 15×3 | 眉心间距变化 |
| 抬头纹 ≥ 40 | 额肌放松 (ForeheadRelax) | 10×2 | 眉毛下压幅度 |
| 嘴角纹 ≥ 40 | 嘴角提拉 (SmileLift) | 15×3 | 嘴角上移量、保持时长 |
| 嘴角纹 ≥ 50 | 撅嘴 (LipPout) | 10×2 | 唇前突幅度 |
| 下颌模糊 ≥ 40 | 下巴前伸 (ChinPush) | 10×2 | 下颌前伸距离 |
| 下颌模糊 ≥ 50 | 舌顶上颚 (TongueUp) | 15×3 | 下颌角变化 |
| 不对称 ≤ 85 | 单侧鼓腮 (UniPuff) | 10×2 | 弱侧鼓气体积 |
| 不对称 ≤ 85 | 单侧提拉 (UniSmile) | 15×2 | 弱侧嘴角位移 |
| 肤色不均 ≥ 40 | 面颊按摩 + 全脸鼓腮 | 20×2 | 血液循环改善 |
| 黑眼圈 ≥ 中等 | 眼周按摩 + 睁眼放松 | 15×3 | 眼周肌肉放松 |

### 3.2 动作库

```
face_exercise/
├── mouth_twist.py    扭嘴: 左右嘴角交替位移
├── puff_cheek.py     鼓腮: 双颊/单侧鼓气
├── nlf_press.py      鼻唇沟推压: 指尖推压+抵抗
├── eye_squint.py     眯眼: 眼裂闭合度变化
├── eye_widen.py      睁眼: 眼裂扩大
├── brow_lift.py      抬眉: 单侧/双侧眉峰上抬
├── glabella_relax.py 眉心放松: 眉心间距
├── forehead_relax.py 额肌放松: 眉毛下压
├── smile_lift.py     嘴角提拉: 嘴角上移
├── lip_pout.py       撅嘴: 唇前突
├── chin_push.py      下巴前伸: 下颌位移
├── tongue_up.py      舌顶上颚: 下颌角变化
└── uni_puff.py       单侧鼓腮: 不对称校正
```

---

## 四、动作质量评估维度

面部动作的质量评估与深蹲不同，有 **4 个独立维度**：

### 4.1 对称性 (Symmetry)

```
对称性评分 = 1 - |左位移 - 右位移| / max(左位移, 右位移)
> 0.9 = 优秀, 0.8-0.9 = 合格, < 0.8 = 需改善
```
适用动作: 鼓腮、扭嘴、眼周训练、嘴角提拉

### 4.2 幅度 (Range of Motion)

```
幅度评分 = 实际最大位移 / 目标位移
> 1.0 = 优秀 (超出目标), 0.7-1.0 = 合格, < 0.7 = 需改善
```
适用动作: 所有动作

### 4.3 保持时长 (Hold Duration)

```
时长评分 = 实际保持时间 / 目标保持时间
> 1.0 = 优秀, 0.7-1.0 = 合格, < 0.7 = 需改善
```
适用动作: 鼓腮、鼻唇沟推压、舌顶上颚、嘴角提拉等静态练习

### 4.4 节奏 (Rhythm / Tempo)

```
节奏变异度 = 相邻 rep 时间间隔的标准差 / 平均间隔
< 0.15 = 优秀 (稳定), 0.15-0.3 = 合格, > 0.3 = 不稳定
```
适用动作: 扭嘴、眯眼等动态练习

---

## 五、面部几何计算基元 (face_metrics.py)

不同于身体的角度计算，面部评测需要以下基元：

| 函数 | 输入 | 输出 | 公式 |
|------|------|------|------|
| `mouth_width(keypoints)` | 468 KP | float | 左嘴角(61)→右嘴角(291) 欧氏距离 |
| `eye_ratio(keypoints, side)` | 468 KP, "left"/"right" | float | 上睑→下睑 / 内眼角→外眼角 |
| `cheek_radial(keypoints, side)` | 468 KP, "left"/"right" | float | 颧骨区 KP 到中心平均距离变化率 |
| `mouth_corner_displacement(keypoints, side)` | 468 KP, "left"/"right" | float | 嘴角当前位置 vs 静止位置水平/垂直位移 |
| `brow_height(keypoints, side)` | 468 KP | float | 眉峰(65/295)→眉心(168)垂直差 |
| `nose_to_chin_distance(keypoints)` | 468 KP | float | 鼻尖→下颌尖 归一化距离 |
| `jaw_angle(keypoints)` | 468 KP | float | 耳前→下颌角→下巴三点角度 |
| `bilateral_symmetry(keypoints, indices)` | 468 KP, [左KP, 右KP] pairs | float | 多对双侧点水平位置对称度 |
| `normalize_distance(keypoints, raw_distance)` | 468 KP, float | float | 除以鼻梁高度或瞳距的归一化值 |
| `hold_detector(values, threshold, min_frames)` | float series | bool | 值稳定在阈值区间内超过 min_frames 帧 |

---

## 六、与现有系统集成

### 6.1 不新增服务

面部子系统与现有深蹲系统共享同一技术栈：
- 复用 `har-mediapipe` 镜像（MediaPipe 已包含 FaceLandmarker）
- 复用 `docker-compose` 现有服务
- 复用 `backend` 的 upload/task/report API 结构
- 前端新增面部模式 tab，与深蹲模式平行

### 6.2 新增文件清单

```
engine-py/har_engine/
├── face_types.py         面部分析数据类型
├── face_base.py          抽象基类 FaceExerciseAnalyzer
├── face_skin.py          静态皮肤检测 (12 区 + 3 全局)
├── face_recommend.py     检测→动作建议规则
├── face_metrics.py       面部几何计算基元 (10 函数)
├── face_pipeline.py      面部管线 (位移阈值 + 保持计时 + 对称)
├── face_quality.py       质量评估 (对称/幅度/时长/节奏)
└── face_exercise/
    ├── __init__.py
    ├── mouth_twist.py    扭嘴
    ├── puff_cheek.py     鼓腮
    ├── nlf_press.py      鼻唇沟推压
    ├── eye_squint.py     眯眼
    ├── eye_widen.py      睁眼放松
    ├── brow_lift.py      抬眉
    ├── glabella_relax.py 眉心放松
    ├── forehead_relax.py 额肌放松
    ├── smile_lift.py     嘴角提拉
    ├── lip_pout.py       撅嘴
    ├── chin_push.py      下巴前伸
    ├── tongue_up.py      舌顶上颚
    └── uni_puff.py       单侧鼓腮

pose-py/har_pose/
└── face_estimator.py     MediaPipe FaceLandmarker 封装

engine-js/
└── har-face-engine.js    浏览器端面部分析引擎

tests/ (engine-py)
├── test_face_skin.py     皮肤检测测试
├── test_face_recommend.py 建议规则测试
├── test_face_metrics.py  几何计算测试
├── test_face_pipeline.py 管线测试
├── test_face_quality.py  质量评估测试
└── test_face_exercise/
    ├── test_mouth_twist.py
    ├── test_puff_cheek.py
    └── ...

frontend/
├── 新增面部模式 HTML 区块
├── face-camera.js        面部 cam 管理
└── face-ui.js            面部 UI 控制
```

---

## 七、文件职责与接口

### 7.1 face_types.py — 数据类型

```python
@dataclass
class RegionScore:
    """单个皮肤区域的检测结果"""
    region: str           # e.g. "nasolabial_left"
    score: float          # 0-100
    grade: str            # "smooth" | "mild" | "moderate" | "pronounced"
    confidence: float     # 0-1, 检测置信度

@dataclass  
class SkinReport:
    """综合皮肤分析报告"""
    regions: list[RegionScore]        # 12 区域评分
    overall_score: float              # 加权综合分
    skin_age_index: int               # 估计皮肤年龄
    symmetry_score: float             # 对称度
    skin_tone_uniformity: float       # 肤色均匀度
    hot_spots: dict[str, float]       # 问题严重区域标记
    recommendations: list[ExercisePlan]
    raw_frame_path: str | None        # 原始帧路径

@dataclass
class ExercisePlan:
    """单个训练建议"""
    exercise_id: str
    display_name: str      # "扭嘴练习"
    target_area: str       # "法令纹"
    sets: int
    reps_per_set: int
    hold_seconds: int | None  # 静态保持类动作的秒数
    quality_targets: dict[str, float]  # 目标指标

@dataclass 
class FaceRepData:
    """面部单次 rep 数据"""
    max_displacement: float      # 最大位移
    symmetry_ratio: float        # 对称比
    hold_duration_ms: int        # 保持时长 (ms)
    rom_score: float             # 幅度评分
    timestamp_start: float
    timestamp_end: float
```

### 7.2 face_base.py — 抽象基类

```python
class FaceExerciseAnalyzer(ABC):
    required_keypoints: list[int]           # 依赖的 FaceMesh 关键点
    target_hold_ms: int = 3000              # 目标保持时间
    target_displacement: float = 0.05       # 归一化目标位移

    @abstractmethod
    def calculate_metrics(self, keypoints) -> dict[str, float]: ...
    
    @abstractmethod  
    def update_state(self, metrics) -> str: ...
    
    @abstractmethod
    def evaluate_rep(self, rep: FaceRepData) -> FaceRepGrade: ...
    
    @abstractmethod
    def alerts(self, metrics, state) -> list[str]: ...
```

### 7.3 face_skin.py — 核心接口

```python
class FaceSkinAnalyzer:
    def analyze(
        self,
        frame_rgb: np.ndarray,     # RGB 图像 (1080p 推荐)
        keypoints: list[Keypoint],  # 468 面部关键点
        light_condition: str = "auto"
    ) -> SkinReport:
        """
        完整面部分析：
        1. 定位 12 个 ROI 区域
        2. 逐个做纹理/边缘/颜色分析
        3. 生成问题热力图
        4. 触发建议规则
        """
```

### 7.4 face_metrics.py — 接口

```python
def mouth_width(keypoints: FaceMeshFrame) -> float: ...
def eye_ratio(keypoints: FaceMeshFrame, side: str) -> float: ...
def cheek_radial(keypoints: FaceMeshFrame, side: str) -> float: ...
def mouth_corner_displacement(keypoints, reference, side) -> dict[str, float]: ...
def brow_height(keypoints: FaceMeshFrame, side: str) -> float: ...
def normalise(keypoints: FaceMeshFrame, raw: float) -> float: ...
def bilateral_symmetry(keypoints: FaceMeshFrame, pairs: list[tuple[int,int]]) -> float: ...
```

---

## 八、技术限定与边界

| 条件 | 要求 |
|------|------|
| 图像分辨率 | ≥ 720p，1080p 达到最佳效果 |
| 光照 | 正面均匀白光；背光、黄光、暗光会降低精度 |
| 角度 | 正脸 ±15°；侧脸 >30° 不能检测 |
| 遮挡 | 口罩、墨镜、浓妆影响相关区域检测 |
| 精度 | 纹理评级 (光滑→明显)，不可量化到微米 |
| 参考标准 | 基于同一次拍摄内的区域对比，非绝对医学标准 |

---

## 九、实现分阶段

### Phase 1: 基础层 + 静态检测 (可独立演示)
- face_types.py
- face_metrics.py (10 个基函数 + 测试)
- face_skin.py (12 区域 + 3 全局 + 测试)
- face_recommend.py (规则映射 + 测试)

### Phase 2: 动作追踪管线
- face_pipeline.py (阈值检测 + 保持计时 + 测试)
- face_quality.py (对称/幅度/时长/节奏 + 测试)
- face_base.py + 3 个核心练习分析器 (mouth_twist, puff_cheek, eye_squint + 测试)

### Phase 3: 集成
- pose-py/face_estimator.py
- engine-js/har-face-engine.js
- frontend 面部模式
- 剩余 10 个练习分析器

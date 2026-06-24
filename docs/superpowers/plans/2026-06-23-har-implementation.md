# HAR 深蹲动作分析 MVP 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现深蹲动作实时分析与离线视频分析 MVP，包含角度计算、状态机计数、质量判定和 Docker Compose 一键部署。

**Architecture:** 五层分离 — engine-py（分析引擎）→ pose-py（姿态估计）→ backend（FastAPI + Celery）→ engine-js（前端引擎）→ frontend（浏览器 UI）。实时分析在前端浏览器自闭环完成（GPU/WebGL），离线分析在后端 Celery Worker 完成。

**Tech Stack:** Python 3.12, NumPy, FastAPI, Celery, Redis, MediaPipe, HTML/CSS/JavaScript, Docker Compose

## 全局约束

- Python 版本: >= 3.12
- engine-py 零 Web 依赖，仅依赖 numpy
- 所有 Python 服务使用相同的 pyproject.toml 模式
- API 路径前缀: `/api/`
- 前端和后端完全分离，独立部署，独立 Dockerfile
- CORS 配置允许前端跨域访问后端
- 数据库: SQLite（仅存离线分析结果）
- 所有测试用 pytest，无需启动服务或摄像头
- 状态机防抖窗口: 3 帧
- EMA 两层: 坐标层 α=0.3, 角度层 α=0.5
- 深蹲状态阈值: STANDING ≥ 155°, BOTTOM ≤ 100°

---

## Phase 1: engine-py — Python 分析引擎

### Task 1: 项目脚手架 — engine-py 包初始化

**Files:**
- Create: `engine-py/pyproject.toml`
- Create: `engine-py/har_engine/__init__.py`
- Create: `engine-py/har_engine/analyzers/__init__.py`
- Create: `engine-py/tests/__init__.py`
- Create: `engine-py/tests/conftest.py`

**Interfaces:**
- Produces: 包名 `har_engine`，可通过 `pip install -e .` 安装

- [ ] **Step 1: 创建 pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=75.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "har-engine"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["numpy>=2.0"]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
include = ["har_engine*"]
```

- [ ] **Step 2: 创建 `__init__.py` 文件**

`engine-py/har_engine/__init__.py`:
```python
"""HAR Engine — sports action analysis library."""

from har_engine.types import (
    Keypoint,
    KeypointFrame,
    FrameResult,
    RepData,
    RepGrade,
    AnalysisReport,
    ReportSummary,
)
from har_engine.base import BaseAnalyzer

__all__ = [
    "Keypoint",
    "KeypointFrame",
    "FrameResult",
    "RepData",
    "RepGrade",
    "AnalysisReport",
    "ReportSummary",
    "BaseAnalyzer",
]
```

`engine-py/har_engine/analyzers/__init__.py`:
```python
"""Built-in exercise analyzers."""
```

`engine-py/tests/__init__.py`:
```python
"""Tests for har-engine."""
```

`engine-py/tests/conftest.py`:
```python
import pytest
import json
from pathlib import Path


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    """Load a JSON fixture file."""
    path = FIXTURES_DIR / name
    if not path.exists():
        pytest.skip(f"Fixture {name} not found")
    with open(path) as f:
        return json.load(f)
```

- [ ] **Step 3: 安装并验证**

```bash
cd engine-py && pip install -e ".[dev]"
```

- [ ] **Step 4: 运行空测试验证**

```bash
cd engine-py && python -c "import har_engine; print(har_engine.__all__)"
```

Expected: `['Keypoint', 'KeypointFrame', 'FrameResult', 'RepData', 'RepGrade', 'AnalysisReport', 'ReportSummary', 'BaseAnalyzer']`

- [ ] **Step 5: 验证 pytest 可运行**

```bash
cd engine-py && pytest -v
```

Expected: no tests collected, exit code 5 (or 0 depending on pytest version)

- [ ] **Step 6: Commit**

```bash
git add engine-py/
git commit -m "feat(engine-py): scaffold package structure"
```

---

### Task 2: 数据类型定义

**Files:**
- Create: `engine-py/har_engine/types.py`

**Interfaces:**
- Produces: `Keypoint`, `KeypointFrame`, `FrameResult`, `RepData`, `RepGrade`, `AnalysisReport`, `ReportSummary`

- [ ] **Step 1: 创建 types.py**

```python
"""Core data types for HAR analysis engine."""

from dataclasses import dataclass, field


@dataclass
class Keypoint:
    """A single MediaPipe keypoint with 3D coordinates and visibility."""
    x: float
    y: float
    z: float
    visibility: float

    @classmethod
    def from_list(cls, data: list[float]) -> "Keypoint":
        """Create from [x, y, z, visibility] or [x, y, z]."""
        if len(data) == 3:
            return cls(x=data[0], y=data[1], z=data[2], visibility=1.0)
        return cls(x=data[0], y=data[1], z=data[2], visibility=data[3])

    def as_array(self):
        """Return xyz as a numpy array."""
        import numpy as np
        return np.array([self.x, self.y, self.z])


# A full frame is a list of 33 keypoints
KeypointFrame = list[Keypoint]


@dataclass
class FrameResult:
    """Single-frame analysis output."""
    state: str          # standing | descending | bottom | ascending
    rep_count: int
    angles: dict[str, float]
    alerts: list[str]
    timestamp: float


@dataclass
class RepData:
    """Raw data collected during one complete rep for quality evaluation."""
    rep_number: int
    min_angles: dict[str, float]      # Minimum angles achieved during the rep
    max_torso_deviation: float        # Max torso deviation during the rep
    knee_over_toes_detected: bool     # Whether knee went past toes at any point
    frames: list[dict[str, float]]    # Angle snapshots during the rep


@dataclass
class RepGrade:
    """Quality grade for a single completed rep."""
    rep_number: int
    depth_angle: float                # Minimum knee angle achieved
    torso_deviation: float            # Maximum torso lean from vertical
    knee_over_toes: bool              # True if knee went past toes
    grade: str                        # good | shallow | poor_form
    alerts: list[str]


@dataclass
class ReportSummary:
    """Aggregate summary of an analysis session."""
    good_reps: int = 0
    shallow_reps: int = 0
    poor_form_reps: int = 0
    avg_depth: float = 0.0


@dataclass
class AnalysisReport:
    """Complete analysis report for an offline session."""
    exercise: str
    total_reps: int
    reps: list[RepGrade] = field(default_factory=list)
    angle_timeline: list[dict] = field(default_factory=list)
    summary: ReportSummary = field(default_factory=ReportSummary)
```

- [ ] **Step 2: 验证导入**

```bash
cd engine-py && python -c "
from har_engine.types import Keypoint, FrameResult, RepGrade, AnalysisReport
k = Keypoint.from_list([0.5, 0.3, 0.1, 0.95])
print(f'Keypoint: x={k.x}, y={k.y}, z={k.z}, v={k.visibility}')
print(f'Array: {k.as_array()}')
r = AnalysisReport(exercise='squat', total_reps=0)
print(f'Report: {r}')
"
```

Expected: Keypoint and Report print correctly.

- [ ] **Step 3: Commit**

```bash
git add engine-py/har_engine/types.py
git commit -m "feat(engine-py): add core data types"
```

---

### Task 3: BaseAnalyzer 抽象基类

**Files:**
- Create: `engine-py/har_engine/base.py`

**Interfaces:**
- Produces: `BaseAnalyzer` 抽象类，定义 `required_keypoints`, `calculate_angles`, `update_state`, `evaluate_rep`, `alerts` 五个抽象方法

- [ ] **Step 1: 创建 base.py**

```python
"""Abstract base class for exercise analyzers."""

from abc import ABC, abstractmethod
from .types import KeypointFrame, FrameResult, RepData, RepGrade


class BaseAnalyzer(ABC):
    """Abstract base for all exercise-specific analyzers.

    Each exercise (squat, pushup, pullup, etc.) implements this interface.
    The analysis pipeline calls these methods in order:
      1. calculate_angles(keypoints) -> angles dict
      2. update_state(angles, dt) -> new state string
      3. alerts(angles, state) -> list of alert messages
      4. evaluate_rep(rep_data) -> RepGrade (on rep completion)
    """

    @property
    @abstractmethod
    def required_keypoints(self) -> list[int]:
        """Return list of MediaPipe keypoint indices needed by this exercise.

        MediaPipe Pose provides 33 keypoints (0-32).
        """
        ...

    @abstractmethod
    def calculate_angles(self, keypoints: KeypointFrame) -> dict[str, float]:
        """Compute all relevant joint angles from a keypoint frame.

        Args:
            keypoints: List of 33 Keypoint objects from a single frame.

        Returns:
            Dict mapping angle names to their values in degrees.
            e.g. {"left_knee": 112.5, "right_knee": 110.2, "torso": 8.3}
        """
        ...

    @abstractmethod
    def update_state(self, angles: dict[str, float], dt: float) -> str:
        """Update the exercise state machine.

        Args:
            angles: Angle dict from calculate_angles.
            dt: Time delta since last frame in seconds.

        Returns:
            Current state: one of standing, descending, bottom, ascending.
        """
        ...

    @abstractmethod
    def evaluate_rep(self, rep: RepData) -> RepGrade:
        """Evaluate the quality of a completed rep.

        Args:
            rep: Raw data collected during one rep cycle.

        Returns:
            RepGrade with quality assessment and alerts.
        """
        ...

    @abstractmethod
    def alerts(self, angles: dict[str, float], state: str) -> list[str]:
        """Generate real-time coaching alerts based on current angles and state.

        Args:
            angles: Current angle dict.
            state: Current state machine state.

        Returns:
            List of human-readable alert strings in Chinese.
            e.g. ["蹲深一些", "腰背挺直"]
        """
        ...
```

- [ ] **Step 2: 验证**

```bash
cd engine-py && python -c "
from har_engine.base import BaseAnalyzer
print('BaseAnalyzer defined:', BaseAnalyzer)
print('Abstract methods:', BaseAnalyzer.__abstractmethods__)
"
```

Expected: Shows 5 abstract methods.

- [ ] **Step 3: Commit**

```bash
git add engine-py/har_engine/base.py
git commit -m "feat(engine-py): add BaseAnalyzer abstract class"
```

---

### Task 4: 角度计算工具

**Files:**
- Create: `engine-py/har_engine/angle.py`
- Create: `engine-py/tests/test_angle.py`

**Interfaces:**
- Produces: `vector_angle(a, b, c)`, `midpoint(a, b)`, `torso_angle_from_vertical(mid_shoulder, mid_hip)`, `knee_over_toes(knee, ankle, foot_index)`

- [ ] **Step 1: 写失败的测试**

```python
"""Tests for angle calculation utilities."""

import numpy as np
import pytest
from har_engine.angle import (
    vector_angle,
    midpoint,
    torso_angle_from_vertical,
    knee_over_toes,
)


class TestVectorAngle:
    def test_right_angle(self):
        """90-degree angle at origin."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([0.0, 1.0, 0.0])
        assert pytest.approx(vector_angle(a, b, c), abs=0.001) == 90.0

    def test_straight_line(self):
        """Three collinear points = 180 degrees."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([-1.0, 0.0, 0.0])
        assert pytest.approx(vector_angle(a, b, c), abs=0.001) == 180.0

    def test_45_degree(self):
        """45-degree angle."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 0.0])
        c = np.array([1.0, 1.0, 0.0])
        assert pytest.approx(vector_angle(a, b, c), abs=0.001) == 45.0

    def test_acute_knee_angle(self):
        """Simulate a deep squat knee angle (~80 degrees)."""
        hip = np.array([0.5, 0.8, 0.0])
        knee = np.array([0.5, 0.5, 0.0])
        ankle = np.array([0.3, 0.2, 0.0])
        angle = vector_angle(hip, knee, ankle)
        assert 70 < angle < 90


class TestMidpoint:
    def test_midpoint_2d(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([2.0, 2.0, 0.0])
        m = midpoint(a, b)
        np.testing.assert_array_equal(m, np.array([1.0, 1.0, 0.0]))


class TestTorsoAngle:
    def test_vertical_torso(self):
        """Torso perfectly vertical = 0 degree deviation."""
        mid_shoulder = np.array([0.5, 0.8, 0.0])
        mid_hip = np.array([0.5, 0.5, 0.0])
        assert pytest.approx(torso_angle_from_vertical(mid_shoulder, mid_hip), abs=0.001) == 0.0

    def test_leaning_torso(self):
        """Torso leaning forward ~45 degrees."""
        mid_shoulder = np.array([0.3, 0.8, 0.0])
        mid_hip = np.array([0.5, 0.5, 0.0])
        angle = torso_angle_from_vertical(mid_shoulder, mid_hip)
        assert 30 < angle < 60


class TestKneeOverToes:
    def test_knee_behind_toes(self):
        """Knee x <= foot_index x, knee NOT over toes."""
        knee = np.array([0.4, 0.5, 0.0])
        ankle = np.array([0.45, 0.3, 0.0])
        foot_index = np.array([0.5, 0.28, 0.0])
        assert knee_over_toes(knee, ankle, foot_index) is False

    def test_knee_past_toes(self):
        """Knee x > foot_index x, knee IS over toes."""
        knee = np.array([0.6, 0.5, 0.0])
        ankle = np.array([0.45, 0.3, 0.0])
        foot_index = np.array([0.5, 0.28, 0.0])
        assert knee_over_toes(knee, ankle, foot_index) is True
```

- [ ] **Step 2: 运行测试，验证失败**

```bash
cd engine-py && pytest tests/test_angle.py -v
```

Expected: all tests FAIL with ImportError (module not yet created).

- [ ] **Step 3: 创建 angle.py**

```python
"""Angle calculation utilities for pose keypoints."""

import numpy as np


def vector_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calculate the angle ABC in degrees (angle at vertex B).

    Args:
        a: First point (e.g. hip).
        b: Vertex point (e.g. knee).
        c: Third point (e.g. ankle).

    Returns:
        Angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-9 or norm_bc < 1e-9:
        return 180.0
    cos_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the midpoint between two points."""
    return (a + b) / 2.0


def torso_angle_from_vertical(
    mid_shoulder: np.ndarray, mid_hip: np.ndarray
) -> float:
    """Calculate torso deviation from the vertical axis.

    The torso vector goes from mid_hip to mid_shoulder.
    0 degrees means perfectly upright.

    Args:
        mid_shoulder: Midpoint of left and right shoulders.
        mid_hip: Midpoint of left and right hips.

    Returns:
        Deviation angle in degrees [0, 180].
    """
    vertical = np.array([0.0, 1.0, 0.0])
    torso_vec = mid_shoulder - mid_hip
    norm = np.linalg.norm(torso_vec)
    if norm < 1e-9:
        return 0.0
    cos_angle = np.dot(torso_vec, vertical) / norm
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def knee_over_toes(
    knee: np.ndarray, ankle: np.ndarray, foot_index: np.ndarray
) -> bool:
    """Check if the knee projects forward past the toes.

    Compares the x-coordinate (horizontal position) of knee vs foot_index.
    Assumes the camera is viewing from the side.

    Args:
        knee: Knee keypoint coordinates.
        ankle: Ankle keypoint coordinates.
        foot_index: Foot index (toe) keypoint coordinates.

    Returns:
        True if knee is forward of the foot_index (poor form).
    """
    return knee[0] > foot_index[0]
```

- [ ] **Step 4: 运行测试，验证通过**

```bash
cd engine-py && pytest tests/test_angle.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add engine-py/har_engine/angle.py engine-py/tests/test_angle.py
git commit -m "feat(engine-py): add angle calculation utilities"
```

---

### Task 5: EMA 滤波和状态机

**Files:**
- Create: `engine-py/har_engine/pipeline.py`
- Create: `engine-py/tests/test_pipeline.py`

**Interfaces:**
- Produces: `EMAFilter(alpha)`, `KeypointSmoother(alpha)`, `StateMachine(hysteresis_frames)`

- [ ] **Step 1: 创建 pipeline.py**

```python
"""Analysis pipeline components: smoothing filters and state machine."""

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from .types import KeypointFrame, Keypoint


class EMAFilter:
    """Exponential Moving Average filter for scalar values."""

    def __init__(self, alpha: float = 0.5):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._value: float | None = None

    def update(self, value: float) -> float:
        """Feed a new value, return the smoothed value."""
        if self._value is None:
            self._value = value
            return value
        self._value = self.alpha * value + (1 - self.alpha) * self._value
        return self._value

    @property
    def value(self) -> float | None:
        return self._value

    def reset(self) -> None:
        self._value = None


class KeypointSmoother:
    """EMA smoothing for keypoint coordinates."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._smoothed: KeypointFrame | None = None

    def update(self, keypoints: KeypointFrame) -> KeypointFrame:
        """Return a smoothed copy of the keypoint frame."""
        if self._smoothed is None:
            self._smoothed = [
                Keypoint(k.x, k.y, k.z, k.visibility) for k in keypoints
            ]
            return self._smoothed

        result = []
        for i, kp in enumerate(keypoints):
            prev = self._smoothed[i]
            result.append(Keypoint(
                x=self.alpha * kp.x + (1 - self.alpha) * prev.x,
                y=self.alpha * kp.y + (1 - self.alpha) * prev.y,
                z=self.alpha * kp.z + (1 - self.alpha) * prev.z,
                visibility=kp.visibility,
            ))
        self._smoothed = result
        return result

    def reset(self) -> None:
        self._smoothed = None


@dataclass
class StateMachine:
    """Exercise state machine with hysteresis (debounce) for rep counting.

    States: standing -> descending -> bottom -> ascending -> standing (count++)
    """

    hysteresis_frames: int = 3
    _state: str = "standing"
    _rep_count: int = 0
    _buffer: deque = field(default_factory=lambda: deque(maxlen=3))

    def __post_init__(self):
        self._buffer = deque(maxlen=self.hysteresis_frames)

    @property
    def state(self) -> str:
        return self._state

    @property
    def rep_count(self) -> int:
        return self._rep_count

    THRESHOLD_STANDING = 155.0   # knee angle above this = standing
    THRESHOLD_BOTTOM = 100.0     # knee angle below this = bottom position

    def _next_state(self, knee_angle: float) -> str | None:
        """Determine the next state candidate based on current state and angle."""
        t_stand = self.THRESHOLD_STANDING
        t_bottom = self.THRESHOLD_BOTTOM

        if self._state == "standing":
            if knee_angle < t_stand:
                return "descending"
        elif self._state == "descending":
            if knee_angle <= t_bottom:
                return "bottom"
            elif knee_angle >= t_stand:
                return "standing"   # reversed — didn't reach depth (shallow)
        elif self._state == "bottom":
            if knee_angle > t_bottom:
                return "ascending"
        elif self._state == "ascending":
            if knee_angle >= t_stand:
                return "standing"   # completed one full rep
            elif knee_angle <= t_bottom:
                return "bottom"     # bounced back down before standing
        return None

    def update(self, knee_angle: float) -> str:
        """Feed one knee angle value, return current state.

        State transitions require `hysteresis_frames` consecutive frames
        agreeing on the same target state before committing.
        """
        candidate = self._next_state(knee_angle)
        self._buffer.append(candidate)

        if len(self._buffer) == self.hysteresis_frames:
            first = self._buffer[0]
            if first is not None and all(s == first for s in self._buffer):
                if first == "standing" and self._state == "ascending":
                    self._rep_count += 1
                self._state = first

        return self._state

    def reset(self) -> None:
        """Reset state machine to initial standing position."""
        self._state = "standing"
        self._rep_count = 0
        self._buffer.clear()
```

- [ ] **Step 2: 创建 pipeline 测试**

```python
"""Tests for pipeline components."""

import pytest
from har_engine.pipeline import EMAFilter, KeypointSmoother, StateMachine
from har_engine.types import Keypoint


class TestEMAFilter:
    def test_initial_value(self):
        f = EMAFilter(alpha=0.5)
        assert f.update(10.0) == 10.0

    def test_convergence(self):
        f = EMAFilter(alpha=0.5)
        f.update(0.0)
        smoothed = f.update(10.0)
        assert smoothed == 5.0  # 0.5*10 + 0.5*0

    def test_reset(self):
        f = EMAFilter(alpha=0.5)
        f.update(10.0)
        f.reset()
        assert f.value is None

    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            EMAFilter(alpha=0)
        with pytest.raises(ValueError):
            EMAFilter(alpha=1.5)


class TestKeypointSmoother:
    def test_first_frame_passthrough(self):
        smoother = KeypointSmoother(alpha=0.3)
        kps = [Keypoint(x=0.5, y=0.5, z=0.0, visibility=1.0)]
        result = smoother.update(kps)
        assert result[0].x == 0.5

    def test_smoothing_applied(self):
        smoother = KeypointSmoother(alpha=0.3)
        kps1 = [Keypoint(x=0.0, y=0.5, z=0.0, visibility=1.0)]
        kps2 = [Keypoint(x=1.0, y=0.5, z=0.0, visibility=1.0)]
        smoother.update(kps1)
        result = smoother.update(kps2)
        assert result[0].x == pytest.approx(0.3)  # 0.3*1.0 + 0.7*0.0


class TestStateMachine:
    def test_initial_state(self):
        sm = StateMachine()
        assert sm.state == "standing"
        assert sm.rep_count == 0

    def test_full_rep_cycle(self):
        """Simulate one complete squat cycle."""
        sm = StateMachine(hysteresis_frames=2)

        # Descend: 170 -> 140 -> 110 -> 90
        for _ in range(2):
            sm.update(170)  # still standing
        assert sm.state == "standing"

        for _ in range(2):
            sm.update(140)  # trigger descending
        assert sm.state == "descending"

        for _ in range(2):
            sm.update(90)   # trigger bottom
        assert sm.state == "bottom"

        # Ascend: 110 -> 150 -> 170
        for _ in range(2):
            sm.update(110)  # trigger ascending
        assert sm.state == "ascending"

        for _ in range(2):
            sm.update(160)  # trigger standing
        assert sm.state == "standing"
        assert sm.rep_count == 1

    def test_shallow_squat_no_count(self):
        """Shallow squat that never reaches bottom should not count."""
        sm = StateMachine(hysteresis_frames=2)

        for _ in range(2):
            sm.update(170)
        for _ in range(2):
            sm.update(130)  # descending, not deep enough
        for _ in range(2):
            sm.update(160)  # reverses back to standing
        assert sm.state == "standing"
        assert sm.rep_count == 0

    def test_reset(self):
        sm = StateMachine(hysteresis_frames=2)
        for _ in range(2):
            sm.update(130)
        sm.reset()
        assert sm.state == "standing"
        assert sm.rep_count == 0
```

- [ ] **Step 3: 运行测试**

```bash
cd engine-py && pytest tests/test_pipeline.py -v
```

Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add engine-py/har_engine/pipeline.py engine-py/tests/test_pipeline.py
git commit -m "feat(engine-py): add EMA filter and state machine"
```

---

### Task 6: SquatAnalyzer 实现

**Files:**
- Create: `engine-py/har_engine/analyzers/squat.py`
- Create: `engine-py/tests/test_squat.py`

**Interfaces:**
- Produces: `SquatAnalyzer` 实现 `BaseAnalyzer`，可以分析深蹲动作

- [ ] **Step 1: 创建 squat.py**

```python
"""Squat exercise analyzer."""

import numpy as np

from har_engine.base import BaseAnalyzer
from har_engine.types import KeypointFrame, FrameResult, RepData, RepGrade
from har_engine.angle import (
    vector_angle,
    midpoint,
    torso_angle_from_vertical,
    knee_over_toes,
)
from har_engine.pipeline import EMAFilter, KeypointSmoother, StateMachine


# MediaPipe Pose keypoint indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32


class SquatAnalyzer(BaseAnalyzer):
    """Deep squat action analyzer using rule-based angle thresholds."""

    REQUIRED_KP = [
        LEFT_SHOULDER, RIGHT_SHOULDER,   # torso calculation
        LEFT_HIP, RIGHT_HIP,             # torso + knee angle vertex
        LEFT_KNEE, RIGHT_KNEE,           # knee angle mid-point
        LEFT_ANKLE, RIGHT_ANKLE,         # knee angle end-point
        LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX,  # knee-over-toes check
    ]

    # Quality thresholds (degrees)
    GOOD_DEPTH_MAX = 100.0       # knee angle <= 100 = good depth
    OK_DEPTH_MAX = 110.0         # knee angle 100-110 = acceptable
    GOOD_TORSO_MAX = 10.0        # torso lean <= 10 = good
    OK_TORSO_MAX = 20.0          # torso lean 10-20 = acceptable

    def __init__(self):
        self._kp_smoother = KeypointSmoother(alpha=0.3)
        self._left_knee_ema = EMAFilter(alpha=0.5)
        self._right_knee_ema = EMAFilter(alpha=0.5)
        self._torso_ema = EMAFilter(alpha=0.5)
        self._state_machine = StateMachine(hysteresis_frames=3)
        self._rep_data: list[dict] = []      # collects angle snapshots for current rep
        self._completed_reps: list[RepData] = []
        self._timeline: list[dict] = []
        self._frame_timestamp: float = 0.0
        self._skip_count: int = 0            # consecutive skipped frames

    @property
    def required_keypoints(self) -> list[int]:
        return self.REQUIRED_KP

    def calculate_angles(self, keypoints: KeypointFrame) -> dict[str, float]:
        """Compute knee angles and torso angle from keypoints."""
        # Extract keypoint positions
        l_hip = keypoints[LEFT_HIP].as_array()
        r_hip = keypoints[RIGHT_HIP].as_array()
        l_knee = keypoints[LEFT_KNEE].as_array()
        r_knee = keypoints[RIGHT_KNEE].as_array()
        l_ankle = keypoints[LEFT_ANKLE].as_array()
        r_ankle = keypoints[RIGHT_ANKLE].as_array()
        l_shoulder = keypoints[LEFT_SHOULDER].as_array()
        r_shoulder = keypoints[RIGHT_SHOULDER].as_array()

        # Knee angles
        left_knee_angle = vector_angle(l_hip, l_knee, l_ankle)
        right_knee_angle = vector_angle(r_hip, r_knee, r_ankle)

        # Torso angle from vertical
        mid_shoulder = midpoint(l_shoulder, r_shoulder)
        mid_hip = midpoint(l_hip, r_hip)
        torso_angle = torso_angle_from_vertical(mid_shoulder, mid_hip)

        return {
            "left_knee": round(left_knee_angle, 1),
            "right_knee": round(right_knee_angle, 1),
            "torso": round(torso_angle, 1),
        }

    def _check_keypoints_valid(self, keypoints: KeypointFrame) -> bool:
        """Check if essential keypoints have sufficient visibility."""
        essential = [LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE]
        for idx in essential:
            if keypoints[idx].visibility < 0.5:
                return False
        return True

    def update_state(self, angles: dict[str, float], dt: float) -> str:
        """Update state machine using the average knee angle."""
        avg_knee = (angles["left_knee"] + angles["right_knee"]) / 2.0
        return self._state_machine.update(avg_knee)

    def evaluate_rep(self, rep: RepData) -> RepGrade:
        """Grade a completed rep based on depth, torso lean, and knee position."""
        depth = rep.min_angles.get("avg_knee", 180.0)

        # Grade depth
        if depth <= self.GOOD_DEPTH_MAX:
            depth_grade = "good"
        elif depth <= self.OK_DEPTH_MAX:
            depth_grade = "shallow"
        else:
            depth_grade = "poor_form"

        # Grade torso
        torso = rep.max_torso_deviation
        if torso > self.OK_TORSO_MAX:
            torso_grade = "poor_form"
        elif torso > self.GOOD_TORSO_MAX:
            torso_grade = "ok"
        else:
            torso_grade = "good"

        # Overall grade: worst of the two
        grade_order = {"good": 0, "shallow": 1, "ok": 2, "poor_form": 3}
        if grade_order.get(depth_grade, 0) >= grade_order.get(torso_grade, 0):
            overall = depth_grade
        else:
            overall = torso_grade
        if rep.knee_over_toes_detected:
            overall = "poor_form"

        alerts = []
        if depth > self.GOOD_DEPTH_MAX:
            alerts.append("蹲深一些")
        if depth > self.OK_DEPTH_MAX:
            alerts.append("深度严重不足")
        if torso > self.GOOD_TORSO_MAX:
            alerts.append("腰背挺直")
        if rep.knee_over_toes_detected:
            alerts.append("膝盖不要超过脚尖")

        return RepGrade(
            rep_number=rep.rep_number,
            depth_angle=round(depth, 1),
            torso_deviation=round(rep.max_torso_deviation, 1),
            knee_over_toes=rep.knee_over_toes_detected,
            grade=overall,
            alerts=alerts,
        )

    def alerts(self, angles: dict[str, float], state: str) -> list[str]:
        """Generate real-time coaching alerts."""
        result = []
        avg_knee = (angles["left_knee"] + angles["right_knee"]) / 2.0
        torso = angles["torso"]

        # Form alerts during descent and bottom
        if state in ("descending", "bottom"):
            if torso > self.GOOD_TORSO_MAX:
                result.append("腰背挺直")

        if state == "bottom":
            if avg_knee > self.GOOD_DEPTH_MAX:
                result.append("蹲深一些")

        return result
```

- [ ] **Step 2: 创建 squat 测试**

```python
"""Tests for SquatAnalyzer."""

import pytest
import numpy as np
from har_engine.analyzers.squat import SquatAnalyzer
from har_engine.types import Keypoint, RepData


def make_keypoint(x: float, y: float, z: float = 0.0, v: float = 1.0) -> Keypoint:
    return Keypoint(x=x, y=y, z=z, visibility=v)


def make_standing_pose() -> list[Keypoint]:
    """Create a standing pose with body upright."""
    kps = [Keypoint(0.0, 0.0, 0.0, 0.0)] * 33
    # Shoulders
    kps[11] = make_keypoint(0.42, 0.80)  # left shoulder
    kps[12] = make_keypoint(0.58, 0.80)  # right shoulder
    # Hips
    kps[23] = make_keypoint(0.44, 0.55)  # left hip
    kps[24] = make_keypoint(0.56, 0.55)  # right hip
    # Knees (straight legs)
    kps[25] = make_keypoint(0.45, 0.30)  # left knee
    kps[26] = make_keypoint(0.55, 0.30)  # right knee
    # Ankles
    kps[27] = make_keypoint(0.44, 0.05)  # left ankle
    kps[28] = make_keypoint(0.56, 0.05)  # right ankle
    # Feet
    kps[31] = make_keypoint(0.46, 0.03)  # left foot index
    kps[32] = make_keypoint(0.54, 0.03)  # right foot index
    return kps


def make_squat_bottom_pose() -> list[Keypoint]:
    """Create a deep squat pose (~90 degree knee angle)."""
    kps = [Keypoint(0.0, 0.0, 0.0, 0.0)] * 33
    kps[11] = make_keypoint(0.40, 0.65)
    kps[12] = make_keypoint(0.60, 0.65)
    kps[23] = make_keypoint(0.42, 0.40)
    kps[24] = make_keypoint(0.58, 0.40)
    # Knees forward and bent
    kps[25] = make_keypoint(0.48, 0.25)
    kps[26] = make_keypoint(0.52, 0.25)
    # Ankles
    kps[27] = make_keypoint(0.44, 0.05)
    kps[28] = make_keypoint(0.56, 0.05)
    kps[31] = make_keypoint(0.46, 0.03)
    kps[32] = make_keypoint(0.54, 0.03)
    return kps


class TestSquatAnalyzerAngles:
    def test_standing_angles(self):
        analyzer = SquatAnalyzer()
        kps = make_standing_pose()
        angles = analyzer.calculate_angles(kps)
        # Standing legs should be close to 180 degrees
        assert angles["left_knee"] > 160
        assert angles["right_knee"] > 160
        # Torso should be nearly vertical
        assert angles["torso"] < 10

    def test_squat_bottom_angles(self):
        analyzer = SquatAnalyzer()
        kps = make_squat_bottom_pose()
        angles = analyzer.calculate_angles(kps)
        # Deep squat: knee angle should be acute
        assert angles["left_knee"] < 120
        assert angles["right_knee"] < 120


class TestSquatAnalyzerAlerts:
    def test_no_alerts_standing(self):
        analyzer = SquatAnalyzer()
        kps = make_standing_pose()
        angles = analyzer.calculate_angles(kps)
        result = analyzer.alerts(angles, "standing")
        assert result == []


class TestSquatAnalyzerRepGrading:
    def test_good_rep(self):
        analyzer = SquatAnalyzer()
        rep = RepData(
            rep_number=1,
            min_angles={"avg_knee": 90.0},
            max_torso_deviation=5.0,
            knee_over_toes_detected=False,
            frames=[],
        )
        grade = analyzer.evaluate_rep(rep)
        assert grade.grade == "good"
        assert grade.alerts == []

    def test_shallow_rep(self):
        analyzer = SquatAnalyzer()
        rep = RepData(
            rep_number=1,
            min_angles={"avg_knee": 105.0},
            max_torso_deviation=8.0,
            knee_over_toes_detected=False,
            frames=[],
        )
        grade = analyzer.evaluate_rep(rep)
        assert grade.grade == "shallow"
        assert "蹲深一些" in grade.alerts

    def test_poor_form_knee_over_toes(self):
        analyzer = SquatAnalyzer()
        rep = RepData(
            rep_number=1,
            min_angles={"avg_knee": 85.0},
            max_torso_deviation=5.0,
            knee_over_toes_detected=True,
            frames=[],
        )
        grade = analyzer.evaluate_rep(rep)
        assert grade.grade == "poor_form"
        assert any("膝盖" in a for a in grade.alerts)
```

- [ ] **Step 3: 运行测试**

```bash
cd engine-py && pytest tests/test_squat.py -v
```

Expected: all tests PASS.

- [ ] **Step 4: 运行全部 engine-py 测试**

```bash
cd engine-py && pytest -v
```

Expected: all tests across test_angle.py, test_pipeline.py, test_squat.py PASS.

- [ ] **Step 5: Commit**

```bash
git add engine-py/har_engine/analyzers/squat.py engine-py/tests/test_squat.py
git commit -m "feat(engine-py): add SquatAnalyzer implementation"
```

---

## Phase 2: pose-py — 服务端姿态估计

### Task 7: pose-py 抽象层

**Files:**
- Create: `pose-py/pyproject.toml`
- Create: `pose-py/har_pose/__init__.py`
- Create: `pose-py/har_pose/base.py`
- Create: `pose-py/har_pose/schemas.py`

**Interfaces:**
- Produces: `BasePoseEstimator` 抽象类, `KeypointSchema` (33关键点格式定义)
- Consumes: `har_engine.types.KeypointFrame`, `har_engine.types.Keypoint`

- [ ] **Step 1: 创建 pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=75.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "har-pose"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "numpy>=2.0",
    "mediapipe>=0.10.0",
    "opencv-python>=4.10",
    "har-engine",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
include = ["har_pose*"]
```

- [ ] **Step 2: 创建 schemas.py**

```python
"""Standard keypoint format shared between frontend and backend.

MediaPipe Pose provides 33 keypoints. This module documents the indices
and provides conversion helpers.
"""

# MediaPipe Pose keypoint index reference
KEYPOINT_NAMES = {
    0: "nose",
    1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear",
    9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index",
}

NUM_KEYPOINTS = 33
```

- [ ] **Step 3: 创建 base.py**

```python
"""Abstract base for pose estimators."""

from abc import ABC, abstractmethod
import numpy as np
from har_engine.types import KeypointFrame


class BasePoseEstimator(ABC):
    """Abstract interface for pose estimation backends.

    Implementations can use MediaPipe, YOLO, RTMPose, etc.
    """

    @abstractmethod
    def extract(self, frame: np.ndarray) -> KeypointFrame:
        """Extract 33 keypoints from a single RGB image frame.

        Args:
            frame: RGB image as numpy array (H, W, 3), uint8.

        Returns:
            List of 33 Keypoint objects.
        """
        ...

    @abstractmethod
    def extract_batch(
        self, frames: list[np.ndarray]
    ) -> list[KeypointFrame]:
        """Extract keypoints from multiple frames (may be optimized).

        Args:
            frames: List of RGB image arrays.

        Returns:
            List of KeypointFrame (one per input frame).
        """
        ...
```

- [ ] **Step 4: 创建 `__init__.py`**

```python
"""HAR Pose — pose estimation abstraction layer."""

from har_pose.base import BasePoseEstimator
from har_pose.schemas import KEYPOINT_NAMES, NUM_KEYPOINTS

__all__ = ["BasePoseEstimator", "KEYPOINT_NAMES", "NUM_KEYPOINTS"]
```

- [ ] **Step 5: 安装并验证**

```bash
cd pose-py && pip install -e ".[dev]"
cd pose-py && python -c "
from har_pose import BasePoseEstimator, KEYPOINT_NAMES, NUM_KEYPOINTS
print('NUM_KEYPOINTS:', NUM_KEYPOINTS)
print('Left knee index:', [k for k,v in KEYPOINT_NAMES.items() if 'knee' in v])
"
```

Expected: `NUM_KEYPOINTS: 33`, `Left knee index: [25, 26]`.

- [ ] **Step 6: Commit**

```bash
git add pose-py/
git commit -m "feat(pose-py): add BasePoseEstimator and keypoint schemas"
```

---

### Task 8: MediaPipe 服务端实现

**Files:**
- Create: `pose-py/har_pose/mediapipe_estimator.py`

**Interfaces:**
- Produces: `MediaPipeEstimator(BasePoseEstimator)` — 服务端姿态估计实现

- [ ] **Step 1: 创建 mediapipe_estimator.py**

```python
"""MediaPipe Pose implementation for server-side keypoint extraction."""

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from har_engine.types import Keypoint, KeypointFrame
from .base import BasePoseEstimator
from .schemas import NUM_KEYPOINTS


class MediaPipeEstimator(BasePoseEstimator):
    """MediaPipe Pose estimator for server-side (offline video analysis).

    Uses MediaPipe's Python API with the PoseLandmarker task.
    """

    def __init__(
        self,
        model_path: str | None = None,
        num_poses: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize the MediaPipe pose estimator.

        Args:
            model_path: Path to pose landmarker .task file.
                        If None, downloads the default heavy model.
            num_poses: Maximum number of poses to detect.
            min_detection_confidence: Minimum confidence for detection.
            min_tracking_confidence: Minimum confidence for tracking.
        """
        base_options = python.BaseOptions(
            model_asset_path=model_path or "pose_landmarker_heavy.task"
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentations=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def extract(self, frame: np.ndarray) -> KeypointFrame:
        """Extract keypoints from a single frame."""
        # MediaPipe expects RGB
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self._landmarker.detect(mp_image)

        keypoints = [Keypoint(0.0, 0.0, 0.0, 0.0) for _ in range(NUM_KEYPOINTS)]

        if result.pose_landmarks:
            for i, lm in enumerate(result.pose_landmarks[0]):
                if i < NUM_KEYPOINTS:
                    keypoints[i] = Keypoint(
                        x=lm.x, y=lm.y, z=lm.z,
                        visibility=lm.visibility if hasattr(lm, 'visibility') else 1.0,
                    )

        return keypoints

    def extract_batch(
        self, frames: list[np.ndarray]
    ) -> list[KeypointFrame]:
        """Extract keypoints from multiple frames."""
        return [self.extract(frame) for frame in frames]
```

- [ ] **Step 2: 验证导入**

```bash
cd pose-py && python -c "
from har_pose.mediapipe_estimator import MediaPipeEstimator
print('MediaPipeEstimator imported successfully')
"
```

Expected: import succeeds (MediaPipe model downloads on first use, not import).

- [ ] **Step 3: Commit**

```bash
git add pose-py/har_pose/mediapipe_estimator.py
git commit -m "feat(pose-py): add MediaPipe server-side estimator"
```

---

## Phase 3: backend — FastAPI + Celery 离线分析

### Task 9: Backend 脚手架和配置

**Files:**
- Create: `backend/pyproject.toml`
- Create: `backend/app/__init__.py`
- Create: `backend/app/config.py`
- Create: `backend/app/main.py`
- Create: `backend/app/api/__init__.py`
- Create: `backend/app/tasks/__init__.py`

**Interfaces:**
- Produces: FastAPI app with CORS, health check, router placeholders

- [ ] **Step 1: 创建 pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=75.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "har-backend"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.34",
    "python-multipart>=0.0.18",
    "celery[redis]>=5.4",
    "redis>=5.0",
    "har-engine",
    "har-pose",
    "aiosqlite>=0.20",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "httpx>=0.28"]

[tool.setuptools.packages.find]
include = ["app*"]
```

- [ ] **Step 2: 创建 config.py**

```python
"""Application configuration via environment variables."""

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

# Celery
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

# Upload
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/tmp/har-uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Database (SQLite)
DATABASE_PATH = os.getenv("DATABASE_PATH", str(BASE_DIR / "har.db"))

# CORS
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
```

- [ ] **Step 3: 创建 main.py**

```python
"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .config import CORS_ORIGINS


app = FastAPI(
    title="HAR Backend",
    description="Human Action Recognition — sports motion analysis API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


# Routers will be registered here after creation
# from .api import upload, task, report
# app.include_router(upload.router)
# app.include_router(task.router)
# app.include_router(report.router)
```

- [ ] **Step 4: 验证启动**

```bash
cd backend && pip install -e ".[dev]"
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 &
sleep 2
curl http://localhost:8000/api/health
kill %1
```

Expected: `{"status":"ok"}`.

- [ ] **Step 5: Commit**

```bash
git add backend/pyproject.toml backend/app/__init__.py backend/app/config.py \
        backend/app/main.py backend/app/api/__init__.py backend/app/tasks/__init__.py
git commit -m "feat(backend): scaffold FastAPI app with config and health check"
```

---

### Task 10: 离线分析 Pipeline

**Files:**
- Create: `backend/app/tasks/worker.py`
- Create: `backend/app/pipeline.py`

**Interfaces:**
- Produces: `run_offline_analysis(video_path, exercise)` → `AnalysisReport`
- Produces: Celery task `analyze_video_task(task_id, video_path)`

- [ ] **Step 1: 创建 pipeline.py — 离线分析流程编排**

```python
"""Offline video analysis pipeline.

Orchestrates: extract frames -> pose estimation -> engine analysis -> report.
"""

import time
import json
from pathlib import Path

import cv2
import numpy as np

from har_engine.analyzers.squat import SquatAnalyzer
from har_engine.types import (
    AnalysisReport,
    ReportSummary,
    RepData,
)
from har_pose.mediapipe_estimator import MediaPipeEstimator


def run_offline_analysis(
    video_path: str | Path,
    exercise: str = "squat",
    sample_rate: int = 10,
) -> AnalysisReport:
    """Analyze a video file frame-by-frame and produce a full report.

    Args:
        video_path: Path to the video file.
        exercise: Exercise type (currently only "squat").
        sample_rate: Frames per second to sample.

    Returns:
        AnalysisReport with per-rep grades and angle timeline.
    """
    if exercise != "squat":
        raise ValueError(f"Unsupported exercise: {exercise}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_interval = max(1, int(fps / sample_rate))

    estimator = MediaPipeEstimator()
    analyzer = SquatAnalyzer()

    report = AnalysisReport(exercise=exercise, total_reps=0)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % frame_interval != 0:
            continue

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = frame_idx / fps

        # Extract keypoints
        keypoints = estimator.extract(frame_rgb)

        # Check keypoint validity
        if not analyzer._check_keypoints_valid(keypoints):
            continue

        # Smooth and analyze
        smoothed = analyzer._kp_smoother.update(keypoints)
        angles = analyzer.calculate_angles(smoothed)
        avg_knee = (angles["left_knee"] + angles["right_knee"]) / 2.0

        # State machine
        state = analyzer.update_state(angles, timestamp)

        # Collect rep data
        analyzer._rep_data.append({
            "avg_knee": avg_knee,
            "left_knee": angles["left_knee"],
            "right_knee": angles["right_knee"],
            "torso": angles["torso"],
            "state": state,
        })

        # Timeline
        analyzer._timeline.append({
            "frame": frame_idx,
            "timestamp": timestamp,
            "left_knee": angles["left_knee"],
            "right_knee": angles["right_knee"],
            "torso": angles["torso"],
            "state": state,
        })

        # Detect rep completion
        if (
            state == "standing"
            and analyzer._state_machine.rep_count > report.total_reps
        ):
            rep_data = _build_rep_data(
                analyzer._rep_data, report.total_reps + 1
            )
            if rep_data:
                grade = analyzer.evaluate_rep(rep_data)
                report.reps.append(grade)
                report.total_reps = analyzer._state_machine.rep_count
            analyzer._rep_data = []

    cap.release()

    # Handle partial rep at end (if any data collected without completion)
    if analyzer._rep_data:
        rep_data = _build_rep_data(analyzer._rep_data, report.total_reps + 1)
        if rep_data:
            grade = analyzer.evaluate_rep(rep_data)
            report.reps.append(grade)
            report.total_reps += 1

    # Build summary
    report.angle_timeline = analyzer._timeline
    good = sum(1 for r in report.reps if r.grade == "good")
    shallow = sum(1 for r in report.reps if r.grade == "shallow")
    poor = sum(1 for r in report.reps if r.grade == "poor_form")
    depths = [r.depth_angle for r in report.reps]

    report.summary = ReportSummary(
        good_reps=good,
        shallow_reps=shallow,
        poor_form_reps=poor,
        avg_depth=round(sum(depths) / len(depths), 1) if depths else 0.0,
    )

    return report


def _build_rep_data(frames: list[dict], rep_number: int) -> RepData | None:
    """Build RepData from collected frame data for one rep."""
    if not frames:
        return None

    avg_knees = [f["avg_knee"] for f in frames]
    torsos = [f["torso"] for f in frames]

    return RepData(
        rep_number=rep_number,
        min_angles={"avg_knee": min(avg_knees)},
        max_torso_deviation=max(torsos),
        knee_over_toes_detected=False,  # Not yet tracked in offline pipeline
        frames=frames,
    )
```

- [ ] **Step 2: 创建 Celery worker**

```python
"""Celery worker for offline video analysis tasks."""

import json
import sqlite3
from pathlib import Path

from celery import Celery
from celery.result import AsyncResult

from app.config import CELERY_BROKER_URL, CELERY_RESULT_BACKEND, DATABASE_PATH
from app.pipeline import run_offline_analysis


celery_app = Celery(
    "har_worker",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
)


def _init_db():
    """Initialize SQLite database for storing analysis results."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            task_id TEXT PRIMARY KEY,
            exercise TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'processing',
            progress INTEGER DEFAULT 0,
            report_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


_init_db()


@celery_app.task(bind=True)
def analyze_video_task(self, task_id: str, video_path: str, exercise: str = "squat"):
    """Celery task: analyze a video file and store results."""
    conn = sqlite3.connect(DATABASE_PATH)

    try:
        # Update status to processing
        conn.execute(
            "INSERT OR REPLACE INTO reports (task_id, exercise, status, progress) VALUES (?, ?, 'processing', 0)",
            (task_id, exercise),
        )
        conn.commit()

        # Run analysis
        report = run_offline_analysis(video_path, exercise)

        # Serialize and store
        report_json = json.dumps(report, default=str, ensure_ascii=False)
        conn.execute(
            "UPDATE reports SET status='completed', progress=100, report_json=? WHERE task_id=?",
            (report_json, task_id),
        )
        conn.commit()

        return {"task_id": task_id, "status": "completed", "total_reps": report.total_reps}

    except Exception as e:
        conn.execute(
            "UPDATE reports SET status='failed', report_json=? WHERE task_id=?",
            (json.dumps({"error": str(e)}), task_id),
        )
        conn.commit()
        raise

    finally:
        conn.close()
```

- [ ] **Step 3: 验证导入**

```bash
cd backend && python -c "
from app.pipeline import run_offline_analysis
from app.tasks.worker import celery_app, analyze_video_task
print('Pipeline and worker import successfully')
"
```

Expected: import succeeds.

- [ ] **Step 4: Commit**

```bash
git add backend/app/pipeline.py backend/app/tasks/worker.py
git commit -m "feat(backend): add offline analysis pipeline and Celery worker"
```

---

### Task 11: REST API 端点

**Files:**
- Create: `backend/app/api/upload.py`
- Create: `backend/app/api/task.py`
- Create: `backend/app/api/report.py`
- Modify: `backend/app/main.py` — 注册路由

**Interfaces:**
- Consumes: `analyze_video_task` from worker, SQLite reports table
- Produces: `POST /api/upload`, `GET /api/task/{task_id}`, `GET /api/report/{task_id}`

- [ ] **Step 1: 创建 upload.py**

```python
"""Video upload endpoint."""

import uuid
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import UPLOAD_DIR
from app.tasks.worker import analyze_video_task

router = APIRouter(prefix="/api", tags=["upload"])


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    exercise: str = "squat",
):
    """Upload a video for offline analysis.

    Accepts video files, saves them, and triggers Celery analysis.
    """
    # Validate file type
    allowed_types = {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Allowed: mp4, webm, mov, avi",
        )

    task_id = uuid.uuid4().hex
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_path = UPLOAD_DIR / f"{task_id}{ext}"

    # Save file
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Trigger async analysis
    analyze_video_task.delay(
        task_id=task_id,
        video_path=str(video_path),
        exercise=exercise,
    )

    return {"task_id": task_id, "status": "processing"}
```

- [ ] **Step 2: 创建 task.py**

```python
"""Task status endpoint."""

import sqlite3

from fastapi import APIRouter, HTTPException

from app.config import DATABASE_PATH

router = APIRouter(prefix="/api", tags=["task"])


@router.get("/task/{task_id}")
async def get_task_status(task_id: str):
    """Get the status of an offline analysis task."""
    conn = sqlite3.connect(DATABASE_PATH)
    row = conn.execute(
        "SELECT status, progress FROM reports WHERE task_id=?",
        (task_id,),
    ).fetchone()
    conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Task not found")

    return {"task_id": task_id, "status": row[0], "progress": row[1]}
```

- [ ] **Step 3: 创建 report.py**

```python
"""Report endpoint."""

import json
import sqlite3

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from app.config import DATABASE_PATH

router = APIRouter(prefix="/api", tags=["report"])


@router.get("/report/{task_id}")
async def get_report(task_id: str):
    """Get the full analysis report for a completed task."""
    conn = sqlite3.connect(DATABASE_PATH)
    row = conn.execute(
        "SELECT status, report_json FROM reports WHERE task_id=?",
        (task_id,),
    ).fetchone()
    conn.close()

    if row is None:
        raise HTTPException(status_code=404, detail="Task not found")

    status, report_json = row
    if status != "completed":
        return {"task_id": task_id, "status": status}

    return JSONResponse(content=json.loads(report_json))
```

- [ ] **Step 4: 更新 main.py 注册路由**

Replace the commented router lines with actual imports:

```python
"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .config import CORS_ORIGINS


app = FastAPI(
    title="HAR Backend",
    description="Human Action Recognition — sports motion analysis API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


from .api import upload, task, report
app.include_router(upload.router)
app.include_router(task.router)
app.include_router(report.router)
```

- [ ] **Step 5: 验证路由注册**

```bash
cd backend && python -c "
from app.main import app
routes = [r.path for r in app.routes]
print('Routes:', routes)
"
```

Expected: show `/api/health`, `/api/upload`, `/api/task/{task_id}`, `/api/report/{task_id}`.

- [ ] **Step 6: Commit**

```bash
git add backend/app/api/upload.py backend/app/api/task.py backend/app/api/report.py backend/app/main.py
git commit -m "feat(backend): add REST API endpoints for upload, task status, report"
```

---

### Task 12: Docker 化

**Files:**
- Create: `backend/Dockerfile`
- Create: `frontend/Dockerfile`
- Create: `docker-compose.yml`

**Interfaces:**
- Produces: `docker compose up` 启动全部服务

- [ ] **Step 1: 创建 backend/Dockerfile**

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install engine-py and pose-py first (they're local packages)
COPY ../engine-py /tmp/engine-py
COPY ../pose-py /tmp/pose-py
RUN pip install /tmp/engine-py /tmp/pose-py

# Install backend
COPY pyproject.toml .
RUN pip install -e ".[dev]" && pip install celery[redis]

COPY app/ ./app/

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: 创建 frontend/Dockerfile**

```dockerfile
FROM nginx:alpine

COPY . /usr/share/nginx/html

# Add backend proxy config
RUN echo 'server { \
    listen 80; \
    location / { \
        root /usr/share/nginx/html; \
        index index.html; \
        try_files $uri $uri/ /index.html; \
    } \
    location /api/ { \
        proxy_pass http://backend:8000/api/; \
        proxy_http_version 1.1; \
        proxy_set_header Upgrade $http_upgrade; \
        proxy_set_header Connection "upgrade"; \
    } \
}' > /etc/nginx/conf.d/default.conf
```

- [ ] **Step 3: 创建 docker-compose.yml**

```yaml
services:
  redis:
    image: redis:7-alpine
    restart: unless-stopped

  celery-worker:
    build:
      context: ./backend
      dockerfile: Dockerfile
    command: celery -A app.tasks.worker worker --loglevel=info
    depends_on:
      - redis
    environment:
      - CELERY_BROKER_URL=redis://redis:6379/0
      - CELERY_RESULT_BACKEND=redis://redis:6379/1
      - DATABASE_PATH=/data/har.db
    volumes:
      - uploads:/tmp/har-uploads
      - data:/data

  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    depends_on:
      - redis
      - celery-worker
    environment:
      - CELERY_BROKER_URL=redis://redis:6379/0
      - CELERY_RESULT_BACKEND=redis://redis:6379/1
      - DATABASE_PATH=/data/har.db
      - CORS_ORIGINS=*
    volumes:
      - uploads:/tmp/har-uploads
      - data:/data

  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    ports:
      - "8080:80"
    depends_on:
      - backend

volumes:
  uploads:
  data:
```

- [ ] **Step 4: Commit**

```bash
git add backend/Dockerfile frontend/Dockerfile docker-compose.yml
git commit -m "feat: add Dockerfiles and docker-compose for all services"
```

---

## Phase 4: engine-js — 前端分析引擎

### Task 13: JS 引擎核心

**Files:**
- Create: `engine-js/har-engine.js`

**Interfaces:**
- Produces: `window.HarEngine` 全局对象，包含 `angleCalc`, `emaFilter`, `stateMachine`, `squatAnalyzer`

- [ ] **Step 1: 创建 har-engine.js**

```javascript
/**
 * HAR Engine JS — Browser-side action analysis engine.
 *
 * Provides the same analysis algorithms as engine-py,
 * ported to JavaScript for in-browser real-time use.
 * All classes are exposed via window.HarEngine for non-module script access.
 *
 * Usage:
 *   const analyzer = new HarEngine.SquatAnalyzer();
 *   const result = analyzer.process(keypoints, dt);
 */

// ---------- Angle Calculation ----------

/**
 * Calculate angle ABC in degrees (angle at vertex B).
 * @param {number[]} a - Point A [x, y, z]
 * @param {number[]} b - Point B (vertex) [x, y, z]
 * @param {number[]} c - Point C [x, y, z]
 * @returns {number} Angle in degrees.
 */
function vectorAngle(a, b, c) {
    const ba = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    const dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2];
    const normBA = Math.sqrt(ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2]);
    const normBC = Math.sqrt(bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2]);
    if (normBA < 1e-9 || normBC < 1e-9) return 180.0;
    const cos = Math.max(-1, Math.min(1, dot / (normBA * normBC)));
    return Math.acos(cos) * (180 / Math.PI);
}

/**
 * Midpoint of two points.
 */
function midpoint(a, b) {
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

/**
 * Torso deviation from vertical axis.
 * @param {number[]} midShoulder
 * @param {number[]} midHip
 * @returns {number} Angle in degrees from vertical.
 */
function torsoAngleFromVertical(midShoulder, midHip) {
    const vertical = [0, 1, 0];
    const torso = [midShoulder[0] - midHip[0], midShoulder[1] - midHip[1], midShoulder[2] - midHip[2]];
    const norm = Math.sqrt(torso[0] * torso[0] + torso[1] * torso[1] + torso[2] * torso[2]);
    if (norm < 1e-9) return 0;
    const cos = Math.max(-1, Math.min(1, (torso[0] * vertical[0] + torso[1] * vertical[1] + torso[2] * vertical[2]) / norm));
    return Math.acos(cos) * (180 / Math.PI);
}

// ---------- EMA Filter ----------

class EMAFilter {
    constructor(alpha = 0.5) {
        this.alpha = alpha;
        this.value = null;
    }

    update(v) {
        if (this.value === null) {
            this.value = v;
        } else {
            this.value = this.alpha * v + (1 - this.alpha) * this.value;
        }
        return this.value;
    }

    reset() {
        this.value = null;
    }
}

// ---------- Keypoint Smoother ----------

class KeypointSmoother {
    constructor(alpha = 0.3) {
        this.alpha = alpha;
        this.smoothed = null;
    }

    update(keypoints) {
        if (!this.smoothed) {
            this.smoothed = keypoints.map(kp => ({ ...kp }));
            return this.smoothed;
        }
        const a = this.alpha;
        this.smoothed = keypoints.map((kp, i) => ({
            x: a * kp.x + (1 - a) * this.smoothed[i].x,
            y: a * kp.y + (1 - a) * this.smoothed[i].y,
            z: a * kp.z + (1 - a) * this.smoothed[i].z,
            visibility: kp.visibility,
        }));
        return this.smoothed;
    }

    reset() {
        this.smoothed = null;
    }
}

// ---------- State Machine ----------

class StateMachine {
    static THRESHOLD_STANDING = 155;
    static THRESHOLD_BOTTOM = 100;

    constructor(hysteresisFrames = 3) {
        this.hysteresisFrames = hysteresisFrames;
        this.state = 'standing';
        this.repCount = 0;
        this.buffer = [];
    }

    _nextState(kneeAngle) {
        const tStand = StateMachine.THRESHOLD_STANDING;
        const tBottom = StateMachine.THRESHOLD_BOTTOM;
        const s = this.state;

        if (s === 'standing' && kneeAngle < tStand) return 'descending';
        if (s === 'descending') {
            if (kneeAngle <= tBottom) return 'bottom';
            if (kneeAngle >= tStand) return 'standing';
        }
        if (s === 'bottom' && kneeAngle > tBottom) return 'ascending';
        if (s === 'ascending') {
            if (kneeAngle >= tStand) return 'standing';
            if (kneeAngle <= tBottom) return 'bottom';
        }
        return null;
    }

    update(kneeAngle) {
        const candidate = this._nextState(kneeAngle);
        this.buffer.push(candidate);

        if (this.buffer.length >= this.hysteresisFrames) {
            // Keep only the last N frames
            if (this.buffer.length > this.hysteresisFrames) {
                this.buffer.shift();
            }
            const first = this.buffer[0];
            if (first !== null && this.buffer.every(s => s === first)) {
                if (first === 'standing' && this.state === 'ascending') {
                    this.repCount++;
                }
                this.state = first;
            }
        }
        return this.state;
    }

    reset() {
        this.state = 'standing';
        this.repCount = 0;
        this.buffer = [];
    }
}

// ---------- Squat Analyzer ----------

const KP = {
    LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
    LEFT_HIP: 23, RIGHT_HIP: 24,
    LEFT_KNEE: 25, RIGHT_KNEE: 26,
    LEFT_ANKLE: 27, RIGHT_ANKLE: 28,
    LEFT_FOOT_INDEX: 31, RIGHT_FOOT_INDEX: 32,
};

const QUALITY = {
    GOOD_DEPTH_MAX: 100,
    OK_DEPTH_MAX: 110,
    GOOD_TORSO_MAX: 10,
    OK_TORSO_MAX: 20,
};

class SquatAnalyzer {
    constructor() {
        this.kpSmoother = new KeypointSmoother(0.3);
        this.leftKneeEMA = new EMAFilter(0.5);
        this.rightKneeEMA = new EMAFilter(0.5);
        this.torsoEMA = new EMAFilter(0.5);
        this.stateMachine = new StateMachine(3);
        this.repData = [];
        this.completedReps = [];
        this.timeline = [];
        this.skipCount = 0;
        this.repCount = 0;
    }

    get requiredKeypoints() {
        return [
            KP.LEFT_SHOULDER, KP.RIGHT_SHOULDER,
            KP.LEFT_HIP, KP.RIGHT_HIP,
            KP.LEFT_KNEE, KP.RIGHT_KNEE,
            KP.LEFT_ANKLE, KP.RIGHT_ANKLE,
            KP.LEFT_FOOT_INDEX, KP.RIGHT_FOOT_INDEX,
        ];
    }

    _checkKeypointsValid(keypoints) {
        const essential = [KP.LEFT_HIP, KP.RIGHT_HIP, KP.LEFT_KNEE, KP.RIGHT_KNEE];
        return essential.every(i => keypoints[i] && keypoints[i].visibility > 0.5);
    }

    calculateAngles(keypoints) {
        const lHip = [keypoints[KP.LEFT_HIP].x, keypoints[KP.LEFT_HIP].y, keypoints[KP.LEFT_HIP].z];
        const rHip = [keypoints[KP.RIGHT_HIP].x, keypoints[KP.RIGHT_HIP].y, keypoints[KP.RIGHT_HIP].z];
        const lKnee = [keypoints[KP.LEFT_KNEE].x, keypoints[KP.LEFT_KNEE].y, keypoints[KP.LEFT_KNEE].z];
        const rKnee = [keypoints[KP.RIGHT_KNEE].x, keypoints[KP.RIGHT_KNEE].y, keypoints[KP.RIGHT_KNEE].z];
        const lAnkle = [keypoints[KP.LEFT_ANKLE].x, keypoints[KP.LEFT_ANKLE].y, keypoints[KP.LEFT_ANKLE].z];
        const rAnkle = [keypoints[KP.RIGHT_ANKLE].x, keypoints[KP.RIGHT_ANKLE].y, keypoints[KP.RIGHT_ANKLE].z];
        const lShoulder = [keypoints[KP.LEFT_SHOULDER].x, keypoints[KP.LEFT_SHOULDER].y, keypoints[KP.LEFT_SHOULDER].z];
        const rShoulder = [keypoints[KP.RIGHT_SHOULDER].x, keypoints[KP.RIGHT_SHOULDER].y, keypoints[KP.RIGHT_SHOULDER].z];

        const leftKnee = vectorAngle(lHip, lKnee, lAnkle);
        const rightKnee = vectorAngle(rHip, rKnee, rAnkle);
        const ms = midpoint(lShoulder, rShoulder);
        const mh = midpoint(lHip, rHip);
        const torso = torsoAngleFromVertical(ms, mh);

        return {
            left_knee: Math.round(leftKnee * 10) / 10,
            right_knee: Math.round(rightKnee * 10) / 10,
            torso: Math.round(torso * 10) / 10,
        };
    }

    alerts(angles, state) {
        const result = [];
        const avgKnee = (angles.left_knee + angles.right_knee) / 2;

        if (state === 'descending' || state === 'bottom') {
            if (angles.torso > QUALITY.GOOD_TORSO_MAX) result.push('腰背挺直');
        }
        if (state === 'bottom') {
            if (avgKnee > QUALITY.GOOD_DEPTH_MAX) result.push('蹲深一些');
        }
        return result;
    }

    /**
     * Process one frame of keypoints and return analysis result.
     * @param {Array} keypoints - Array of 33 {x, y, z, visibility} objects.
     * @param {number} dt - Time delta in seconds since last frame.
     * @returns {object} { state, repCount, angles, alerts }
     */
    process(keypoints, dt) {
        if (!this._checkKeypointsValid(keypoints)) {
            this.skipCount++;
            if (this.skipCount > 5) {
                this.stateMachine.reset();
                this.skipCount = 0;
            }
            return {
                state: this.stateMachine.state,
                repCount: this.stateMachine.repCount,
                angles: null,
                alerts: ['请正对摄像头'],
            };
        }
        this.skipCount = 0;

        // Smooth keypoints
        const smoothed = this.kpSmoother.update(keypoints);

        // Calculate angles
        const rawAngles = this.calculateAngles(smoothed);

        // EMA smooth the angles
        const angles = {
            left_knee: this.leftKneeEMA.update(rawAngles.left_knee),
            right_knee: this.rightKneeEMA.update(rawAngles.right_knee),
            torso: this.torsoEMA.update(rawAngles.torso),
        };

        // State machine
        const avgKnee = (angles.left_knee + angles.right_knee) / 2;
        const state = this.stateMachine.update(avgKnee);

        // Track rep completion
        if (this.stateMachine.repCount > this.repCount) {
            this.repCount = this.stateMachine.repCount;
            this.repData = [];
        }

        // Accumulate rep data
        this.repData.push({
            avg_knee: avgKnee,
            left_knee: angles.left_knee,
            right_knee: angles.right_knee,
            torso: angles.torso,
        });

        // Alerts
        const alertList = this.alerts(angles, state);

        return {
            state,
            repCount: this.repCount,
            angles,
            alerts: alertList,
        };
    }

    reset() {
        this.kpSmoother.reset();
        this.leftKneeEMA.reset();
        this.rightKneeEMA.reset();
        this.torsoEMA.reset();
        this.stateMachine.reset();
        this.repData = [];
        this.completedReps = [];
        this.timeline = [];
        this.skipCount = 0;
        this.repCount = 0;
    }
}

// Export as global for non-module usage
if (typeof window !== 'undefined') {
    window.HarEngine = {
        vectorAngle,
        midpoint,
        torsoAngleFromVertical,
        EMAFilter,
        KeypointSmoother,
        StateMachine,
        SquatAnalyzer,
    };
}
```

- [ ] **Step 2: 验证 JS 语法**

```bash
node -c engine-js/har-engine.js
```

Expected: no syntax errors (exit 0).

- [ ] **Step 3: Commit**

```bash
git add engine-js/har-engine.js
git commit -m "feat(engine-js): add JavaScript analysis engine"
```

---

## Phase 5: frontend — 浏览器前端

### Task 14: 相机与 MediaPipe JS 集成

**Files:**
- Create: `frontend/js/camera.js`

**Interfaces:**
- Produces: `initCamera(videoElement)` → 启动摄像头 + MediaPipe → 每帧回调 `onPose(keypoints)`

- [ ] **Step 1: 创建 camera.js**

```javascript
/**
 * Camera module — getUserMedia + MediaPipe Pose.
 *
 * Dependencies: @mediapipe/tasks-vision (loaded via CDN in index.html)
 */

window.Camera = (() => {
    let poseLandmarker = null;
    let lastVideoTime = -1;
    let onPoseCallback = null;
    let animationFrameId = null;
    let videoElement = null;

    /**
     * Initialize camera and MediaPipe pose detection.
     * @param {HTMLVideoElement} video - Video element to use.
     * @param {function} onPose - Callback receiving keypoints array each frame.
     * @param {object} options
     * @param {number} options.sampleRate - Pose detection FPS (default 10).
     */
    async function init(video, onPose, options = {}) {
        const sampleRate = options.sampleRate || 10;
        videoElement = video;
        onPoseCallback = onPose;

        // Get camera
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'user', width: 640, height: 480 },
            audio: false,
        });
        video.srcObject = stream;
        video.play();

        // Initialize MediaPipe
        const vision = await window.FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm'
        );
        poseLandmarker = await window.PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task',
                delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
        });

        // Start detection loop
        const frameInterval = 1000 / sampleRate;
        let lastDetectTime = 0;

        function detectLoop() {
            animationFrameId = requestAnimationFrame(detectLoop);
            const now = Date.now();

            if (now - lastDetectTime < frameInterval) return;
            if (video.readyState < 2) return;
            if (video.currentTime === lastVideoTime) return;

            lastDetectTime = now;
            lastVideoTime = video.currentTime;

            const result = poseLandmarker.detectForVideo(video, performance.now());
            if (result.landmarks && result.landmarks.length > 0) {
                const keypoints = result.landmarks[0].map(lm => ({
                    x: lm.x,
                    y: lm.y,
                    z: lm.z,
                    visibility: lm.visibility || 1.0,
                }));
                if (onPoseCallback) onPoseCallback(keypoints);
            }
        }

        detectLoop();
    }

    function stop() {
        if (animationFrameId) {
            cancelAnimationFrame(animationFrameId);
            animationFrameId = null;
        }
        if (videoElement && videoElement.srcObject) {
            videoElement.srcObject.getTracks().forEach(t => t.stop());
        }
        poseLandmarker = null;
        onPoseCallback = null;
    }

    return { init, stop };
})();
```

- [ ] **Step 2: Commit**

```bash
git add frontend/js/camera.js
git commit -m "feat(frontend): add camera module with MediaPipe JS integration"
```

---

### Task 15: Canvas 渲染器

**Files:**
- Create: `frontend/js/renderer.js`

**Interfaces:**
- Produces: `Renderer` — 在 Canvas 上绘制骨架、角度标注

- [ ] **Step 1: 创建 renderer.js**

```javascript
/**
 * Canvas renderer — draws skeleton overlay and angle annotations.
 */

window.Renderer = (() => {
    let canvas = null;
    let ctx = null;

    // MediaPipe pose connections for drawing skeleton
    const CONNECTIONS = [
        [11, 12], [11, 23], [12, 24], [23, 24],  // upper body
        [23, 25], [24, 26], [25, 27], [26, 28],  // legs
        [11, 13], [12, 14], [13, 15], [14, 16],  // arms
    ];

    // Keypoints to label with angle values
    const ANGLE_LABELS = {
        leftKnee: { vertex: 25, points: [23, 27], color: '#00ff00' },
        rightKnee: { vertex: 26, points: [24, 28], color: '#00ff00' },
    };

    function init(canvasEl) {
        canvas = canvasEl;
        ctx = canvas.getContext('2d');
    }

    function clear() {
        if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
    }

    function draw(keypoints, angles) {
        if (!ctx || !keypoints || keypoints.length < 33) return;

        const w = canvas.width;
        const h = canvas.height;
        clear();

        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 2;
        ctx.fillStyle = '#00ff00';

        // Draw connections
        for (const [a, b] of CONNECTIONS) {
            const p1 = keypoints[a];
            const p2 = keypoints[b];
            if (!p1 || !p2 || p1.visibility < 0.5 || p2.visibility < 0.5) continue;

            ctx.beginPath();
            ctx.moveTo(p1.x * w, p1.y * h);
            ctx.lineTo(p2.x * w, p2.y * h);
            ctx.stroke();
        }

        // Draw keypoints
        for (const kp of keypoints) {
            if (!kp || kp.visibility < 0.5) continue;
            ctx.beginPath();
            ctx.arc(kp.x * w, kp.y * h, 4, 0, Math.PI * 2);
            ctx.fill();
        }

        // Draw angle annotations
        if (angles) {
            ctx.font = '14px monospace';
            ctx.fillStyle = '#00ff00';

            // Left knee angle
            const lk = keypoints[25];
            if (lk && lk.visibility > 0.5) {
                ctx.fillText(
                    `${angles.left_knee || '--'}°`,
                    lk.x * w + 10, lk.y * h - 10
                );
            }

            // Right knee angle
            const rk = keypoints[26];
            if (rk && rk.visibility > 0.5) {
                ctx.fillText(
                    `${angles.right_knee || '--'}°`,
                    rk.x * w + 10, rk.y * h - 10
                );
            }
        }
    }

    return { init, draw, clear };
})();
```

- [ ] **Step 2: Commit**

```bash
git add frontend/js/renderer.js
git commit -m "feat(frontend): add canvas skeleton renderer"
```

---

### Task 16: API 客户端

**Files:**
- Create: `frontend/js/api.js`

**Interfaces:**
- Produces: `API.uploadVideo(file, exercise)` → `{task_id}`, `API.getTaskStatus(taskId)` → `{status, progress}`, `API.getReport(taskId)` → `AnalysisReport`

- [ ] **Step 1: 创建 api.js**

```javascript
/**
 * API client — communicates with backend REST API.
 */

window.API = (() => {
    const BASE_URL = window.HAR_CONFIG?.backendUrl || 'http://localhost:8000';

    async function uploadVideo(file, exercise = 'squat') {
        const formData = new FormData();
        formData.append('file', file);
        const resp = await fetch(`${BASE_URL}/api/upload?exercise=${encodeURIComponent(exercise)}`, {
            method: 'POST',
            body: formData,
        });
        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: resp.statusText }));
            throw new Error(err.detail || 'Upload failed');
        }
        return resp.json();
    }

    async function getTaskStatus(taskId) {
        const resp = await fetch(`${BASE_URL}/api/task/${encodeURIComponent(taskId)}`);
        if (!resp.ok) throw new Error('Failed to get task status');
        return resp.json();
    }

    async function getReport(taskId) {
        const resp = await fetch(`${BASE_URL}/api/report/${encodeURIComponent(taskId)}`);
        if (!resp.ok) throw new Error('Failed to get report');
        return resp.json();
    }

    async function pollUntilComplete(taskId, intervalMs = 1000) {
        while (true) {
            const status = await getTaskStatus(taskId);
            if (status.status === 'completed' || status.status === 'failed') {
                return status;
            }
            await new Promise(r => setTimeout(r, intervalMs));
        }
    }

    return { uploadVideo, getTaskStatus, getReport, pollUntilComplete };
})();
```

- [ ] **Step 2: Commit**

```bash
git add frontend/js/api.js
git commit -m "feat(frontend): add REST API client"
```

---

### Task 17: UI 控制器

**Files:**
- Create: `frontend/js/ui.js`

**Interfaces:**
- Produces: `UI` — 更新 DOM 元素显示计数、角度、告警

- [ ] **Step 1: 创建 ui.js**

```javascript
/**
 * UI controller — updates DOM with analysis results.
 */

window.UI = (() => {
    function updateStats(state, repCount, angles, alerts) {
        const stateEl = document.getElementById('state-display');
        const countEl = document.getElementById('rep-count');
        const leftKneeEl = document.getElementById('left-knee-angle');
        const rightKneeEl = document.getElementById('right-knee-angle');
        const torsoEl = document.getElementById('torso-angle');
        const alertsEl = document.getElementById('alerts');

        if (stateEl) stateEl.textContent = state || '--';
        if (countEl) countEl.textContent = repCount || 0;
        if (leftKneeEl && angles) leftKneeEl.textContent = `${angles.left_knee || '--'}°`;
        if (rightKneeEl && angles) rightKneeEl.textContent = `${angles.right_knee || '--'}°`;
        if (torsoEl && angles) torsoEl.textContent = `${angles.torso || '--'}°`;

        if (alertsEl) {
            if (alerts && alerts.length > 0) {
                alertsEl.innerHTML = alerts.map(a => `<div class="alert">⚠ ${a}</div>`).join('');
                alertsEl.style.display = 'block';
            } else {
                alertsEl.style.display = 'none';
            }
        }
    }

    function showMode(mode) {
        const realtimePanel = document.getElementById('realtime-panel');
        const uploadPanel = document.getElementById('upload-panel');
        if (mode === 'realtime') {
            if (realtimePanel) realtimePanel.style.display = 'block';
            if (uploadPanel) uploadPanel.style.display = 'none';
        } else {
            if (realtimePanel) realtimePanel.style.display = 'none';
            if (uploadPanel) uploadPanel.style.display = 'block';
        }
    }

    function setUploadProgress(percent) {
        const bar = document.getElementById('progress-bar');
        if (bar) bar.style.width = `${percent}%`;
    }

    function showReport(report) {
        const reportEl = document.getElementById('report-content');
        if (!reportEl) return;

        const s = report.summary;
        reportEl.innerHTML = `
            <h3>分析完成</h3>
            <p>总次数: ${report.total_reps}</p>
            <p>优秀: ${s.good_reps} | 深度不足: ${s.shallow_reps} | 姿态不佳: ${s.poor_form_reps}</p>
            <p>平均深度: ${s.avg_depth}°</p>
            <div class="rep-list">
                ${report.reps.map((r, i) => `
                    <div class="rep-item ${r.grade}">
                        <span>#${r.rep_number}</span>
                        <span>深度: ${r.depth_angle}°</span>
                        <span>躯干: ${r.torso_deviation}°</span>
                        <span class="grade">${r.grade === 'good' ? '✓ 优秀' : r.grade === 'shallow' ? '△ 深度不足' : '✗ 姿态不佳'}</span>
                        ${r.alerts.length ? `<span class="alerts">${r.alerts.join(', ')}</span>` : ''}
                    </div>
                `).join('')}
            </div>
        `;
    }

    return { updateStats, showMode, setUploadProgress, showReport };
})();
```

- [ ] **Step 2: Commit**

```bash
git add frontend/js/ui.js
git commit -m "feat(frontend): add UI controller"
```

---

### Task 18: App 入口和 HTML 页面

**Files:**
- Create: `frontend/js/app.js`
- Create: `frontend/index.html`
- Create: `frontend/css/style.css`

**Interfaces:**
- Consumes: Camera, Renderer, API, UI, SquatAnalyzer (from engine-js)

- [ ] **Step 1: 创建 app.js**

```javascript
/**
 * Main application — wires camera, engine, renderer, and UI together.
 */
(() => {
    const { SquatAnalyzer } = window.HarEngine;
    // State
    let analyzer = new SquatAnalyzer();
    let mode = 'realtime'; // 'realtime' | 'upload'
    let lastTimestamp = 0;

    // DOM elements
    const videoEl = document.getElementById('video');
    const canvasEl = document.getElementById('overlay');
    const modeBtns = document.querySelectorAll('.mode-btn');
    const resetBtn = document.getElementById('reset-btn');
    const uploadInput = document.getElementById('upload-input');
    const uploadBtn = document.getElementById('upload-btn');

    // Initialize canvas
    Renderer.init(canvasEl);

    // Mode switching
    modeBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            mode = btn.dataset.mode;
            modeBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            UI.showMode(mode);
            if (mode === 'realtime') {
                startRealtime();
            } else {
                stopRealtime();
            }
        });
    });

    // Reset button
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            analyzer.reset();
            lastTimestamp = 0;
            UI.updateStats('standing', 0, null, []);
            Renderer.clear();
        });
    }

    // Upload
    if (uploadBtn) {
        uploadBtn.addEventListener('click', async () => {
            const file = uploadInput?.files?.[0];
            if (!file) return alert('请选择视频文件');

            try {
                uploadBtn.disabled = true;
                UI.setUploadProgress(10);
                const { task_id } = await API.uploadVideo(file, 'squat');
                UI.setUploadProgress(30);

                const status = await API.pollUntilComplete(task_id);
                if (status.status === 'completed') {
                    UI.setUploadProgress(100);
                    const report = await API.getReport(task_id);
                    UI.showReport(report);
                } else {
                    alert('分析失败，请重试');
                }
            } catch (e) {
                alert('上传或分析出错: ' + e.message);
            } finally {
                uploadBtn.disabled = false;
            }
        });
    }

    // Pose callback
    function onPose(keypoints) {
        if (mode !== 'realtime') return;

        const now = performance.now();
        const dt = lastTimestamp ? (now - lastTimestamp) / 1000 : 0.033;
        lastTimestamp = now;

        const result = analyzer.process(keypoints, dt);
        UI.updateStats(result.state, result.repCount, result.angles, result.alerts);
        Renderer.draw(keypoints, result.angles);
    }

    function startRealtime() {
        analyzer.reset();
        lastTimestamp = 0;
        Camera.init(videoEl, onPose, { sampleRate: 10 });
    }

    function stopRealtime() {
        Camera.stop();
    }

    // Start in realtime mode
    UI.showMode('realtime');
    startRealtime();
})();
```

- [ ] **Step 2: 创建 index.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HAR — 动作分析</title>
    <link rel="stylesheet" href="css/style.css">
</head>
<body>
    <header>
        <h1>🏋️ 动作分析</h1>
        <div class="mode-tabs">
            <button class="mode-btn active" data-mode="realtime">📷 实时分析</button>
            <button class="mode-btn" data-mode="upload">📤 离线分析</button>
        </div>
    </header>

    <main>
        <!-- Real-time panel -->
        <div id="realtime-panel">
            <div class="camera-container">
                <video id="video" autoplay playsinline></video>
                <canvas id="overlay"></canvas>
            </div>
            <div class="stats-panel">
                <div class="stat">
                    <span class="label">状态</span>
                    <span id="state-display" class="value">--</span>
                </div>
                <div class="stat">
                    <span class="label">次数</span>
                    <span id="rep-count" class="value big">0</span>
                </div>
                <div class="stat">
                    <span class="label">左膝角</span>
                    <span id="left-knee-angle" class="value">--°</span>
                </div>
                <div class="stat">
                    <span class="label">右膝角</span>
                    <span id="right-knee-angle" class="value">--°</span>
                </div>
                <div class="stat">
                    <span class="label">躯干倾角</span>
                    <span id="torso-angle" class="value">--°</span>
                </div>
                <div id="alerts" class="alerts-container" style="display:none"></div>
                <button id="reset-btn" class="btn">🔄 重置</button>
            </div>
        </div>

        <!-- Upload panel -->
        <div id="upload-panel" style="display:none">
            <div class="upload-area">
                <input type="file" id="upload-input" accept="video/mp4,video/webm,video/quicktime">
                <button id="upload-btn" class="btn btn-primary">📤 上传并分析</button>
                <div class="progress-container">
                    <div id="progress-bar" class="progress-bar"></div>
                </div>
            </div>
            <div id="report-content" class="report-container"></div>
        </div>
    </main>

    <!-- MediaPipe Vision -->
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
            crossorigin="anonymous"></script>

    <!-- App scripts -->
    <script src="lib/har-engine.js"></script>
    <script src="js/camera.js"></script>
    <script src="js/renderer.js"></script>
    <script src="js/api.js"></script>
    <script src="js/ui.js"></script>
    <script src="js/app.js"></script>
</body>
</html>
```

- [ ] **Step 3: 创建 style.css**

```css
* { box-sizing: border-box; margin: 0; padding: 0; }

body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #1a1a2e;
    color: #e0e0e0;
    min-height: 100vh;
}

header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 20px;
    background: #16213e;
    border-bottom: 1px solid #0f3460;
}

header h1 { font-size: 1.2rem; }

.mode-tabs { display: flex; gap: 8px; }
.mode-btn {
    padding: 6px 14px;
    border: 1px solid #0f3460;
    border-radius: 6px;
    background: transparent;
    color: #e0e0e0;
    cursor: pointer;
    font-size: 0.85rem;
}
.mode-btn.active {
    background: #0f3460;
    border-color: #00ff00;
    color: #00ff00;
}

main {
    max-width: 900px;
    margin: 0 auto;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 16px;
}

.camera-container {
    position: relative;
    width: 100%;
    max-width: 640px;
    border-radius: 12px;
    overflow: hidden;
    background: #000;
}

#video, #overlay {
    width: 100%;
    display: block;
}
#overlay {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
}

.stats-panel {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    padding: 12px;
    background: #16213e;
    border-radius: 12px;
}

.stat {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
}
.stat .label { font-size: 0.75rem; color: #888; }
.stat .value { font-size: 1.1rem; font-weight: 600; }
.stat .value.big { font-size: 2rem; color: #00ff00; }

.alerts-container {
    grid-column: 1 / -1;
    padding: 8px;
    background: #3a1a1a;
    border-radius: 8px;
    border: 1px solid #ff4444;
}
.alert { color: #ff6666; font-size: 0.9rem; padding: 2px 0; }

.btn {
    grid-column: 1 / -1;
    padding: 10px;
    background: #0f3460;
    color: #e0e0e0;
    border: 1px solid #1a5276;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.95rem;
}
.btn-primary { background: #1a6b3c; border-color: #00ff00; color: #00ff00; }
.btn:hover { opacity: 0.85; }

.upload-area {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 24px;
    background: #16213e;
    border-radius: 12px;
    align-items: center;
}

.progress-container {
    width: 100%;
    height: 8px;
    background: #0f3460;
    border-radius: 4px;
    overflow: hidden;
}
.progress-bar {
    height: 100%;
    width: 0%;
    background: #00ff00;
    transition: width 0.3s;
}

.report-container {
    padding: 16px;
    background: #16213e;
    border-radius: 12px;
}
.report-container h3 { margin-bottom: 10px; color: #00ff00; }
.rep-list { display: flex; flex-direction: column; gap: 6px; margin-top: 10px; }
.rep-item {
    display: flex; gap: 12px; padding: 8px 12px;
    background: #0f3460; border-radius: 6px;
    font-size: 0.85rem; align-items: center;
}
.rep-item.good { border-left: 3px solid #00ff00; }
.rep-item.shallow { border-left: 3px solid #ffaa00; }
.rep-item.poor_form { border-left: 3px solid #ff4444; }
.rep-item .grade { margin-left: auto; font-weight: 600; }
```

- [ ] **Step 4: Copy engine-js to frontend lib**

```bash
cp engine-js/har-engine.js frontend/lib/har-engine.js
```

- [ ] **Step 5: Commit**

```bash
cp engine-js/har-engine.js frontend/lib/har-engine.js
git add frontend/js/app.js frontend/index.html frontend/css/style.css frontend/lib/har-engine.js
git commit -m "feat(frontend): add main app, HTML page, and styles"
```

---

### Task 19: 集成验证

**Files:**
- Modify: `docker-compose.yml` — 确认所有服务可启动

- [ ] **Step 1: 确认所有目录和文件就位**

```bash
find . -type f \( -name "*.py" -o -name "*.js" -o -name "*.html" -o -name "*.css" -o -name "*.toml" -o -name "Dockerfile" -o -name "*.yml" \) | sort
```

Expected: 所有计划的文件都存在。

- [ ] **Step 2: 运行 engine-py 全量测试**

```bash
cd engine-py && pip install -e ".[dev]" && pytest -v
```

Expected: all tests PASS.

- [ ] **Step 3: 验证 backend 可导入**

```bash
cd backend && pip install -e ".[dev]" 2>&1 | tail -5
cd backend && python -c "
from app.main import app
from app.tasks.worker import celery_app
from app.pipeline import run_offline_analysis
print('All backend modules import successfully')
"
```

Expected: import succeeds.

- [ ] **Step 4: 验证 engine-js 语法**

```bash
node -c engine-js/har-engine.js && echo "JS syntax OK"
```

Expected: `JS syntax OK`.

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "chore: final integration verification and cleanup"
```

---

## 最终验证清单

全部任务完成后，按以下顺序验证：

1. `cd engine-py && pytest -v` — 引擎测试全部通过
2. `cd backend && python -c "from app.main import app"` — Backend 导入无错
3. `node -c engine-js/har-engine.js` — JS 语法正确
4. `docker compose up` — 所有容器启动
5. 浏览器打开 `http://localhost:8080` — 前端页面加载
6. 摄像头授权 → 做深蹲 → 看到实时骨架叠加、角度数字和计数
7. 上传深蹲视频 → 拿到逐 rep 分析报告

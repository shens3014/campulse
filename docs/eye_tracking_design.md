# 眼动模块详细设计

| 项 | 内容 |
|----|------|
| 状态 | 设计稿 v0.2，已按 M0–M3 落地实现（见 `eye/` + `scripts/eye_*.py`） |
| 范围 | 眨眼、粗略注视方向、屏幕注视点（需校准）、瞳孔相对指标、注视/扫视事件 |
| 运行形态 | 实时摄像头 + 离线视频 |
| 不在范围 | 与 rPPG / 血压管线融合（后续单独设计） |

> 研究原型，非医疗设备。全部推理在本地设备完成，不上传视频帧。

阅读建议：只想知道“能做到什么程度”看 §2；要实现看 §3–§5；要接数据看 §7。

---

## 1. 背景与目标

### 1.1 现状

仓库已有：

- 人脸视频心率估计（`open-rppg` / FacePhys），离线与实时两种脚本
- 个人校准血压估计（[`bp/`](../bp/) 包 + `scripts/*_bp*.py`）

（以上为立项时现状；眼部模块此后已按 M0–M3 落地，见 `eye/`。）

### 1.2 目标

在普通 RGB 摄像头（Mac 内置或 USB，30 fps）上本地完成：

| 能力 | 输出 |
|------|------|
| 眨眼 | 开闭眼状态、眨眼次数/频率、单次时长、长闭眼、PERCLOS |
| 粗略注视方向 | 五类：左 / 右 / 上 / 下 / 中（正视屏幕） |
| 屏幕注视点 | 9 点校准后的屏幕坐标 |
| 瞳孔相对指标 | 瞳孔/虹膜直径比及其会话内相对变化（实验性） |
| 注视 / 扫视事件 | I-VT 分类结果（实验性，受帧率限制） |

### 1.3 非目标

- 与 rPPG / SQI / 血压的联合质量门控或联合状态推断
- 实验室眼动仪级精度（红外光源、角膜反射、高帧率）
- 任何临床、驾驶安全或注意力障碍判定
- 云端推理、上传视频

### 1.4 设计原则

1. **结构对齐 `bp/`**：独立 `eye/` 包 + `scripts/` 入口；数据 `data/eye/`，模型 `models/eye/`（均已被 `.gitignore` 忽略）。
2. **分级承诺**：眨眼、粗方向先落地；屏幕注视点必须校准；瞳孔与扫视标为实验性。
3. **失败可见**：每帧带质量分与无效原因；低质量时不输出结论，而不是输出错误结论。
4. **纯函数核心 + 薄 I/O 层**：算法模块只吃数组、吐 dataclass，不碰摄像头和文件，便于用合成数据做单元测试。
5. **隐私默认**：默认不落盘视频，只导出特征。

---

## 2. 能力范围与精度预期

| 能力 | 成熟度 | 预期表现（正常光照、正脸、50–60 cm） | 主要限制 |
|------|--------|--------------------------------------|----------|
| 眨眼 | 可用 | 事件级 F1 ≥ 0.90 | 低头时 EAR 下降易误判；强反光眼镜 |
| 粗略注视方向 | 可用 | 五类帧级准确率 ≥ 0.85 | 大头姿、人脸过小 |
| 屏幕注视点 | 需校准 | 角误差中位数约 **3–5°**，即 55 cm 视距下约 **3–5 cm** | 每人每次坐姿需校准；头部移动后精度下降 |
| 瞳孔相对指标 | 实验性 | 能反映明暗变化引起的相对趋势 | RGB 下深色虹膜几乎无法分出瞳孔；绝对值无意义 |
| 扫视 | 实验性 | 能检出大幅扫视（约 > 8°） | 30 fps 下典型扫视只持续 1–3 帧；微扫视不可检 |

换算参考：视距 \(D\) 下角误差 \(\theta\) 对应屏幕偏移约 \(D \tan\theta\)，55 cm 时 1° ≈ 0.96 cm。

**输入条件**

| 项 | 要求 |
|----|------|
| 分辨率 | ≥ 720p，推荐 1080p |
| 帧率 | 30 fps；所有时间阈值按秒定义，运行时按实测 fps 换算帧数 |
| 人脸尺寸 | 双眼瞳距 ≥ 60 px（低于此值禁用瞳孔，≥ 40 px 仍可做眨眼） |
| 光照 | 正面均匀光；避免背光与镜片高光 |

---

## 3. 总体架构

### 3.1 代码布局

```text
eye/
  __init__.py
  types.py          # 所有 dataclass
  config.py         # 默认参数（集中定义，脚本可覆盖）
  paths.py          # 目录约定，对齐 bp/paths.py
  landmarks.py      # MediaPipe 适配层（唯一依赖 mediapipe 的模块）
  filters.py        # One Euro Filter
  head_pose.py      # 头部姿态
  quality.py        # 帧级质量门
  blink.py          # EAR / 眨眼状态机 / PERCLOS
  gaze.py           # 虹膜相对位置 → 方向 + 校准特征
  calibration.py    # 屏幕映射模型
  pupil.py          # 瞳孔分割（实验性）
  events.py         # I-VT（实验性）
  tracker.py        # EyeTracker：按顺序串联上述模块
  summary.py        # 会话汇总

scripts/
  eye_realtime.py
  analyze_eye_video.py
  calibrate_gaze.py

tests/eye/          # 合成关键点驱动的单元测试
```

### 3.2 单帧处理流水线

每帧按固定顺序执行；质量门在特征计算之前，决定后续模块是否运行。

```mermaid
flowchart TD
  frame[Frame_and_timestamp]
  lm[landmarks_MediaPipe]
  pose[head_pose]
  qc[quality_gate]
  rawEye[raw_eye_points]
  smoothEye[OneEuro_smoothed_iris]
  blink[blink_state_machine]
  gaze[gaze_direction]
  calib[screen_mapping]
  pupil[pupil_experimental]
  evt[events_IVT_experimental]
  state[FrameEyeState]
  sinks[Overlay_or_CSV]

  frame --> lm
  lm --> pose
  lm --> qc
  pose --> qc
  qc -->|valid| rawEye
  qc -->|valid| smoothEye
  rawEye --> blink
  smoothEye --> gaze
  pose --> gaze
  gaze --> calib
  calib --> evt
  rawEye --> pupil
  blink --> state
  gaze --> state
  calib --> state
  pupil --> state
  evt --> state
  qc --> state
  state --> sinks
```

关键约束：

- **眨眼和事件检测使用未平滑（或极轻平滑）的信号**。一次眨眼只有 3–12 帧，扫视只有 1–3 帧，One Euro 平滑会把它们抹掉。平滑只用于注视方向和屏幕点的显示稳定。
- 无效帧也产出 `FrameEyeState`（字段为 `None`/`unknown`），保证时间序列连续、可审计。

### 3.3 核心接口

```python
class EyeTracker:
    def __init__(self, config: EyeConfig, gaze_model: GazeModel | None = None): ...
    def process(self, frame_rgb: np.ndarray, t: float) -> FrameEyeState: ...
    def summary(self) -> SessionSummary: ...
    def reset(self) -> None: ...
```

- `t` 由调用方提供：实时用 `time.monotonic()`，离线用 `cv2.CAP_PROP_POS_MSEC / 1000`（兼容可变帧率视频）。
- `EyeTracker` 内部持有各模块的状态（滤波器、眨眼状态机、滑动窗口）；三个脚本只负责取帧和输出。

### 3.4 与现有代码的关系

| 现有组件 | 关系 |
|----------|------|
| `open-rppg` / FacePhys | 独立进程运行；两者同时开会抢摄像头，本期不处理 |
| [`bp/model.py`](../bp/model.py) | 屏幕映射复用其“标准化 + 岭回归 + JSON 持久化”写法 |
| [`bp/paths.py`](../bp/paths.py) | `eye/paths.py` 照抄其目录约定 |
| [`scripts/realtime_webcam.py`](../scripts/realtime_webcam.py) | 实时脚本的交互范式（OpenCV 窗口、`q` 退出） |
| [`scripts/analyze_video.py`](../scripts/analyze_video.py) | 离线脚本的 CLI 与 CSV/JSON 导出范式 |

---

## 4. 模块设计

### 4.1 公共类型（`eye/types.py`）

```text
LandmarkFrame
  face_present: bool
  points: ndarray (478, 3)        # 像素 x, y + MediaPipe 相对深度 z
  transform: ndarray (4, 4) | None # MediaPipe 输出的人脸变换矩阵
  image_size: (w, h)

HeadPose
  yaw, pitch, roll: float          # 度；yaw 右转为正，pitch 抬头为正
  source: "mediapipe" | "pnp"
  ok: bool

QualityState
  score: float                     # [0, 1]
  valid: bool
  reasons: list[str]

BlinkState
  ear: float | None                # 左右眼平均
  openness: float | None           # 归一化睁眼程度 [0, 1]，0 = 全闭
  phase: "open" | "closing" | "closed" | "opening"
  blink_completed: bool            # 本帧恰好结束一次眨眼
  last_blink_duration_s: float | None
  long_closure: bool               # 闭眼超过 max_blink_s
  blink_rate_per_min: float | None
  perclos: float | None

GazeState
  iris_rel: (x, y) | None          # 双眼平均，约 [-1, 1]，x 向被试右、y 向下为正
  direction: left|right|up|down|center|unknown
  screen_xy: (x, y) | None         # 归一化屏幕坐标 [0, 1]
  angle_deg: (h, v) | None         # 校准后的视线角，供事件检测

PupilState
  ratio_l, ratio_r: float | None   # 瞳孔直径 / 虹膜直径
  ok: bool

EventState
  label: fixation|saccade|unknown
  velocity_deg_s: float | None

FrameEyeState
  t, frame_idx, quality, pose, blink, gaze, pupil, event
```

方向约定统一使用**被试视角**（被试的左 = 画面右侧）。MediaPipe 关键点的“left/right”同样是被试视角，实现时在 `landmarks.py` 一处做映射，其他模块不再关心镜像问题。

### 4.2 `landmarks.py` — 关键点

| 项 | 内容 |
|----|------|
| 模型 | MediaPipe Tasks **Face Landmarker**（`.task` 模型文件放 `models/eye/`，不入库） |
| 输出 | 478 个点（含虹膜 10 点）+ 人脸变换矩阵（开启 `output_facial_transformation_matrixes`） |
| 运行模式 | 实时用 `LIVE_STREAM` 或 `VIDEO`；离线用 `VIDEO`（需要单调递增时间戳） |
| 关键参数 | `num_faces=1`、`min_face_detection_confidence=0.5`、`min_tracking_confidence=0.5` |
| 失败 | 无人脸 → `face_present=false` |

用到的关键点索引统一定义在本模块常量中，实现时以 MediaPipe 官方索引表核对：

| 用途 | 索引（被试右眼 / 左眼） |
|------|------------------------|
| 虹膜中心 | 468 / 473 |
| 虹膜轮廓 | 469–472 / 474–477 |
| EAR 六点 | 33, 160, 158, 133, 153, 144 / 362, 385, 387, 263, 373, 380 |
| 眼角（眼眶坐标系） | 33, 133 / 362, 263 |

### 4.3 `filters.py` — 平滑

One Euro Filter，参数 `min_cutoff=1.0`、`beta=0.01`、`d_cutoff=1.0`（初值，实测调整）。

- 只作用于虹膜相对位置和屏幕点
- 人脸丢失或闭眼时冻结，重新出现时重置，避免从旧值“滑”过来

### 4.4 `head_pose.py` — 头部姿态

| 项 | 内容 |
|----|------|
| 首选 | 直接分解 MediaPipe 的人脸变换矩阵得到欧拉角，无需额外计算 |
| 备选 | `cv2.solvePnP`（6 点：鼻尖、颏、双外眦、双嘴角）+ 近似内参 `fx=fy=w`，主点取图像中心 |
| 用途 | 注视方向的头姿补偿；质量门 |
| 失败 | 两种方法都失败或重投影误差 > 阈值 → `ok=false` |

### 4.5 `quality.py` — 质量门

在特征计算之前执行。硬失败直接判无效；软问题扣分。

| 条件 | 标签 | 类型 | 阈值（默认） |
|------|------|------|--------------|
| 无人脸 | `no_face` | 硬 | — |
| 头姿过大 | `pose_extreme` | 硬 | \|yaw\| > 30° 或 \|pitch\| > 25° |
| 人脸过小 | `face_too_small` | 硬 | 瞳距 < 40 px |
| 过暗 / 过亮 | `dark` / `bright` | 软 | 人脸 ROI 灰度均值 < 50 或 > 210 |
| 眼周高光 | `glare` | 软 | 眼部 ROI 中灰度 > 245 的像素占比 > 5% |
| 运动模糊 | `blur` | 软 | 眼部 ROI 的 Laplacian 方差低于会话基线的 40% |

```text
score = 1 - 0.35*pose_pen - 0.25*size_pen - 0.20*light_pen - 0.10*glare_pen - 0.10*blur_pen
valid = no_hard_fail and score >= 0.5
```

各 `*_pen ∈ [0,1]` 为线性惩罚（在“理想值”与“硬阈值”之间线性插值）。

各模块对质量的依赖不同：

| 模块 | 运行条件 |
|------|----------|
| 眨眼 | `valid` |
| 注视方向 / 屏幕点 | `valid` 且双眼可见 |
| 瞳孔 | `valid` 且无 `glare`、瞳距 ≥ 60 px、未闭眼 |
| 事件 | 屏幕点连续有效 |

统计口径：眨眼频率、PERCLOS、方向占比的分母**只算有效帧**；无效时段超过 2 s 视为中断，眨眼状态机复位。

### 4.6 `blink.py` — 眨眼

**EAR**

\[
\mathrm{EAR} = \frac{\lVert p_2 - p_6 \rVert + \lVert p_3 - p_5 \rVert}{2\,\lVert p_1 - p_4 \rVert}
\]

左右眼取平均；单眼不可用时用另一只眼。

**个体归一化**：EAR 绝对值因人差异大，因此换算为睁眼程度：

\[
\mathrm{openness} = \mathrm{clip}\left(\frac{\mathrm{EAR} - \mathrm{EAR}_{\min}}{\mathrm{EAR}_{\mathrm{open}} - \mathrm{EAR}_{\min}}, 0, 1\right)
\]

- \(\mathrm{EAR}_{\mathrm{open}}\)：有效帧 EAR 的滑动 90 分位（窗口 30 s），持续自适应，不依赖开场静止
- \(\mathrm{EAR}_{\min}\)：会话中观测到的稳健最小值（5 分位），初值取 \(0.4 \times \mathrm{EAR}_{\mathrm{open}}\)

**状态机**

```mermaid
stateDiagram-v2
  [*] --> Open
  Open --> Closing: openness below close_th
  Closing --> Closed: stays below for 2 frames
  Closing --> Open: recovers above open_th
  Closed --> Opening: openness above open_th
  Opening --> Open: duration check
```

- 闭合时长在 `[min_blink_s, max_blink_s]` 内 → `blink_completed=true`
- 超过 `max_blink_s` → `long_closure=true`，不计入眨眼次数（疲劳分析可单独统计）
- 短于 `min_blink_s` → 视为噪声丢弃

**低头误判抑制**：低头或向下看时上眼睑下垂，EAR 会持续偏低，容易被当成闭眼。处理方式：

1. 用 pitch 与 `iris_rel_y` 对 EAR 做线性校正（系数在会话前 30 s 有效帧上拟合）
2. 眨眼要求 EAR 先快速下降再快速回升；缓慢、持续的下降不算眨眼

**PERCLOS**：采用 P80 定义，即滑动窗口（默认 60 s）内 `openness < 0.2`（眼睑闭合超过 80%）的有效帧占比。

| 参数 | 默认 | 说明 |
|------|------|------|
| `close_th` | 0.35 | openness 低于此值进入闭合 |
| `open_th` | 0.55 | openness 高于此值视为睁开（与 `close_th` 形成滞回） |
| `min_blink_s` | 0.05 | 最短眨眼 |
| `max_blink_s` | 0.50 | 最长眨眼；超过算长闭眼 |
| `perclos_window_s` | 60 | PERCLOS 窗口 |
| `rate_window_s` | 60 | 眨眼频率窗口 |

### 4.7 `gaze.py` — 粗略注视方向与校准特征

**虹膜相对位置**：以内外眼角连线为 x 轴、其中点为原点、半眼宽为单位，建立每只眼的局部坐标系；y 方向用上下眼睑中点距离归一化。虹膜中心在此坐标系中的坐标即 `iris_rel`。双眼取平均。

**头姿补偿**：

\[
g_x = \mathrm{iris\_rel}_x + a_x \cdot \mathrm{yaw}, \qquad g_y = \mathrm{iris\_rel}_y + a_y \cdot \mathrm{pitch}
\]

\(a_x, a_y\) 默认取经验值，校准后由屏幕映射模型隐式吸收。

**五类判定**（`c` 默认 0.25，带 0.05 滞回避免边界抖动）：

| 条件 | 结果 |
|------|------|
| \(\max(\lvert g_x \rvert, \lvert g_y \rvert) < c\) | center |
| \(\lvert g_x \rvert \ge \lvert g_y \rvert\)，\(g_x < 0\) / \(g_x > 0\) | left / right |
| \(\lvert g_y \rvert > \lvert g_x \rvert\)，\(g_y < 0\) / \(g_y > 0\) | up / down |
| 闭眼、单眼丢失、质量无效 | unknown |

另做 200 ms 多数投票平滑，避免方向在相邻帧间跳动。

**校准特征向量**（供 §4.8）：

```text
[ix, iy, yaw, pitch, ix*ix, iy*iy, ix*iy, ix*yaw, iy*pitch]
```

其中 `ix, iy` 为未补偿的 `iris_rel`，由模型自己学习头姿影响。

### 4.8 `calibration.py` — 屏幕映射

**采集流程**

1. 全屏黑底，按随机顺序显示 3×3 网格目标点（距屏幕边缘 10%）
2. 每点显示 2.0 s：前 0.6 s 丢弃（眼睛跳过去 + 稳定），后 1.4 s 采样（约 40 帧）
3. 另显示 4 个不在网格上的验证点，不参与训练
4. 采样期间若闭眼或质量无效则丢弃该帧；单点有效帧 < 15 则重测该点

**模型**

- 用**逐帧样本**训练（约 9 × 40 = 360 个样本），而不是每点一个中位数，避免 9 个样本拟合 9 维特征的过拟合
- 特征标准化 + 岭回归，x、y 分别拟合；`alpha` 在 {0.1, 1, 10} 中用留一点交叉验证选取
- 输出归一化屏幕坐标 `[0,1]²`，再按需乘分辨率

**接受条件**：验证点平均误差 ≤ 5°（视距按 55 cm 估算，可用 `--distance-cm` 覆盖）。不达标则拒绝保存并提示重新校准。

**模型文件**：`models/eye/<subject_id>_gaze.json`

```json
{
  "kind": "gaze_ridge_v1",
  "subject_id": "self",
  "screen_px": [1920, 1080],
  "distance_cm": 55,
  "feature_names": ["ix", "iy", "yaw", "pitch", "ix2", "iy2", "ixiy", "ix_yaw", "iy_pitch"],
  "mean": [],
  "scale": [],
  "coef_x": [], "intercept_x": 0.0,
  "coef_y": [], "intercept_y": 0.0,
  "alpha": 1.0,
  "train_err_deg": 2.8,
  "val_err_deg": 3.9,
  "pose_ref": {"yaw_mean": 0.0, "pitch_mean": 0.0, "yaw_std": 3.0, "pitch_std": 3.0},
  "trained_at": "2026-11-09T15:00:00Z"
}
```

**漂移提示**：推理时若头姿均值偏离 `pose_ref` 超过 2 个标准差持续 5 s，界面提示“姿势变化，建议重新校准”。

### 4.9 `pupil.py` — 瞳孔相对指标（实验性）

| 步骤 | 做法 |
|------|------|
| ROI | 以虹膜中心为圆心、1.2 倍虹膜半径裁剪；放大到固定 64×64 |
| 预处理 | 取红色通道（虹膜色素在红通道对比度更好）+ CLAHE |
| 分割 | ROI 内自适应阈值找最暗连通域；面积须在虹膜面积的 5%–60% |
| 拟合 | `cv2.fitEllipse`；长短轴比 < 1.5 才接受 |
| 输出 | 瞳孔长轴 / 虹膜直径 → `ratio`；同会话内用中位数归一得相对变化 |
| 时间平滑 | 中位数滤波 0.5 s（瞳孔变化本身较慢） |

**必须写进 UI 与输出的声明**：仅用于同一会话内的相对趋势；深色虹膜下大量帧会返回 `ok=false`，这是预期行为。

### 4.10 `events.py` — 注视 / 扫视（实验性）

| 项 | 内容 |
|----|------|
| 输入 | 校准后的视线角 `angle_deg`，未平滑 |
| 速度 | 中心差分，\(v_t = \lVert \theta_{t+1} - \theta_{t-1} \rVert / (t_{t+1} - t_{t-1})\) |
| 分类 | \(v < 30\,°/\mathrm{s}\) → fixation；\(v > 100\,°/\mathrm{s}\) → saccade；之间沿用前一状态 |
| 后处理 | fixation 短于 100 ms 并入相邻段；相邻 fixation 间距 < 1° 且间隔 < 75 ms 合并 |
| 无校准时 | 只输出“大幅眼动”标志（`iris_rel` 速度超阈值），不输出 fixation 统计 |

扫视阈值取 100 °/s 而不是常见的 30–70 °/s，是因为 30 fps 下逐帧角度噪声约 0.5–1°，差分后噪声速度就有 15–30 °/s。实际阈值应在 M3 用静止注视数据的噪声分布重新标定（取噪声速度的 99 分位以上）。

### 4.11 `config.py` 与 `paths.py`

- 本文出现的所有数值参数集中定义在 `EyeConfig` dataclass 中，脚本通过 `--config path.json` 覆盖；会话 `meta.json` 记录完整参数快照
- `paths.py` 提供 `DATA_ROOT`、`MODELS_ROOT`、`subject_dir`、`new_session_dir`、`new_calib_dir`、`gaze_model_path`、`landmarker_model_path`

---

## 5. 脚本

### 5.1 实时：`scripts/eye_realtime.py`

```bash
python scripts/eye_realtime.py --camera 0 --subject self
python scripts/eye_realtime.py --camera 0 --subject self --record-csv outputs/eye_live.csv
```

- 自动加载 `models/eye/<subject>_gaze.json`（存在时显示屏幕注视点）
- 叠加：眼眶轮廓、虹膜中心、方向、openness 条、眨眼计数、PERCLOS、质量分；质量 < 0.5 显示 `low quality`
- 前 5 s 显示 `warming up`（EAR 基线、低头校正系数尚未稳定）
- `--experimental` 才计算并显示瞳孔与事件
- 按 `q` 退出，退出时打印会话汇总

### 5.2 离线：`scripts/analyze_eye_video.py`

```bash
python scripts/analyze_eye_video.py /path/to/face.mp4 \
  --subject self \
  --csv-out outputs/eye_frames.csv \
  --json-out outputs/eye_summary.json
```

- 用视频自带时间戳推进，不按固定帧率假设
- 无校准模型时，`screen_x/y` 与事件列留空
- 注意：屏幕注视点只对**校准时同一台设备、同样坐姿**录制的视频有意义
- 退出码与 `analyze_video.py` 保持一致：0 成功，1 输入错误，2 无可用信号（有效帧 < 20%）

### 5.3 校准：`scripts/calibrate_gaze.py`

```bash
python scripts/calibrate_gaze.py --subject self --camera 0 --distance-cm 55
```

- 屏幕分辨率默认自动读取，可用 `--screen-w/--screen-h` 覆盖
- 校准 UI 用 OpenCV 全屏窗口（`WND_PROP_FULLSCREEN`），不引入额外 GUI 依赖
- 结束打印训练/验证误差（度与厘米），达标才写模型
- 原始样本保存到 `data/eye/subjects/<id>/calib_*/samples.json`，便于离线换模型重训

---

## 6. 存储布局

```text
data/eye/subjects/<subject_id>/
  calib_<UTC时间戳>/
    samples.json      # 逐帧特征 + 目标点
    meta.json
  session_<UTC时间戳>/
    eye_frames.csv
    summary.json
    meta.json

models/eye/
  face_landmarker.task
  <subject_id>_gaze.json
```

---

## 7. 数据格式

### 7.1 逐帧 CSV

空值写空字符串。屏幕坐标统一为**归一化** `[0,1]`，像素分辨率写在 `meta.json`。

| 列 | 类型 | 说明 |
|----|------|------|
| `frame_idx` | int | |
| `t` | float | 秒，相对会话起点 |
| `valid` | 0/1 | |
| `quality` | float | [0, 1] |
| `reasons` | str | 分号分隔 |
| `yaw` / `pitch` / `roll` | float | 度 |
| `ear` | float | |
| `openness` | float | [0, 1] |
| `blink_phase` | str | open/closing/closed/opening |
| `blink_completed` | 0/1 | |
| `long_closure` | 0/1 | |
| `iris_rel_x` / `iris_rel_y` | float | |
| `direction` | str | left/right/up/down/center/unknown |
| `screen_x` / `screen_y` | float | 归一化，未校准为空 |
| `pupil_ratio_l` / `pupil_ratio_r` | float | 实验性 |
| `event` | str | fixation/saccade/unknown，实验性 |
| `velocity_deg_s` | float | 实验性 |

### 7.2 会话汇总 `summary.json`

```json
{
  "schema": "eye_summary_v1",
  "subject_id": "self",
  "source": "camera:0",
  "duration_s": 60.0,
  "fps_est": 29.8,
  "n_frames": 1788,
  "valid_ratio": 0.92,
  "blink": {
    "count": 17,
    "rate_per_min": 18.5,
    "mean_duration_s": 0.15,
    "long_closures": 0,
    "perclos_p80": 0.04
  },
  "direction_ratio": {"center": 0.62, "left": 0.09, "right": 0.11, "up": 0.04, "down": 0.08, "unknown": 0.06},
  "gaze": {"calibrated": true, "model": "self_gaze.json"},
  "experimental": {
    "enabled": false,
    "pupil_ratio_median": null,
    "fixation_count": null,
    "saccade_count": null
  },
  "disclaimer": "research prototype, not a medical device"
}
```

比例类字段的分母均为有效帧（`unknown` 除外，它以全部帧为分母）。

### 7.3 `meta.json`

记录：软件 git 版本、MediaPipe 版本与模型文件哈希、输入源、相机分辨率、屏幕分辨率、视距、完整 `EyeConfig` 快照、是否保存视频（默认 `false`）。

---

## 8. 依赖与性能

### 8.1 依赖

当前环境：Python 3.12、numpy 2.x、opencv-python 5.x。新增 `mediapipe`，需注意两点：

1. **版本下限要按 numpy 2 定**：较早的 mediapipe 0.10.x 要求 `numpy<2`，会与现有 `open-rppg` 环境冲突。实现第一步先在 `.venv` 中验证能与 numpy 2 共存的最低版本，再写入 `requirements.txt`。
2. **OpenCV 重复安装**：mediapipe 可能依赖 `opencv-contrib-python`，与已装的 `opencv-python` 同时存在会互相覆盖 `cv2`。验证后二选一保留。

若兼容性无法解决，退路是为眼动单独建 venv（两个模块本期本就独立运行）。

其余只用 numpy 与 OpenCV；岭回归仿 `bp/model.py` 纯 numpy 实现，不引入 scikit-learn。

### 8.2 性能目标（Apple Silicon）

| 指标 | 目标 |
|------|------|
| 实时吞吐 | 稳定 30 fps |
| 单帧处理（不含绘制） | p95 < 25 ms |
| 其中 landmark 推理 | 约占 70–80% |

手段：

- 送入 MediaPipe 前把最长边缩到 960 px，坐标再映射回原图；瞳孔 ROI 从**原图**裁剪以保留细节
- 瞳孔与事件仅在 `--experimental` 时运行
- 实时脚本取帧与处理分线程，丢弃积压帧而不是排队（保证延迟不累积）
- 每帧耗时写入调试日志，便于定位瓶颈

---

## 9. 测试与验证

### 9.1 单元测试（无需摄像头）

`tests/eye/` 用合成关键点驱动纯算法模块：

| 模块 | 用例 |
|------|------|
| `blink` | 合成 EAR 序列：标准眨眼、过短抖动、长闭眼、缓慢低头下降 → 期望计数与状态 |
| `gaze` | 虹膜在眼眶内各位置 → 期望五类方向；边界滞回 |
| `calibration` | 已知线性映射生成样本 + 噪声 → 拟合误差小于阈值；样本不足时拒绝 |
| `events` | 合成阶跃视线角 → 一段 saccade 夹在两段 fixation 之间 |
| `quality` | 各硬/软条件触发对应标签 |

### 9.2 实测验证

| 能力 | 方法 | 通过标准 |
|------|------|----------|
| 眨眼 | 5 段 60 s 视频人工标注眨眼起止；事件匹配容差 ±2 帧 | 正常光照 F1 ≥ 0.90；戴眼镜 ≥ 0.80；含 20 s 低头阅读段时误报 ≤ 2 次/分钟 |
| 粗方向 | 按口令依次看左/右/上/下/中各 8 s，丢弃每段前 1 s | 有效帧准确率 ≥ 0.85 |
| 屏幕点 | 校准后看 4 个验证点 + 一条缓慢移动的目标 | 验证点误差中位数 ≤ 5° |
| 瞳孔 | 同会话切换屏幕全白/全黑各 10 s | 暗段 ratio 中位数高于亮段；记录 `ok` 比例 |
| 扫视 | 两点间往返跳视 20 次 | 检出率 ≥ 70%；静止注视 30 s 误报 ≤ 1 次 |

验证数据与标注存 `data/eye/eval/`，结果写入本文附录以便版本对比。

---

## 10. 隐私

与根目录 README 的约定一致：

- 推理与视频只在本机；脚本无任何网络调用
- 默认不保存视频；`--save-video` 需显式开启，写入 `data/eye/`（已被忽略）
- 注视轨迹、PERCLOS、瞳孔变化属于敏感行为与生理数据：导出到设备外前，需要数据主体明确、知情、可撤销的同意
- CSV / JSON 中不写入任何人脸图像或关键点原始坐标（只写派生特征）

---

## 11. 里程碑

| 阶段 | 交付 | 验收 |
|------|------|------|
| **M0** | mediapipe 兼容性验证（§8.1）；`landmarks` 适配层 + 关键点叠加演示 | 30 fps 显示关键点；依赖锁定 |
| **M1** | `quality`、`head_pose`、`blink`、`gaze`；实时与离线脚本；单元测试 | 眨眼、粗方向达 §9.2 标准 |
| **M2** | `calibration` + `calibrate_gaze.py`；屏幕点叠加 | 验证点误差达标；CSV/JSON schema 冻结为 v1 |
| **M3** | `pupil`、`events`（`--experimental`）；扫视阈值按噪声重标定 | 瞳孔明暗趋势、扫视检出达 §9.2 标准 |

按 M0 → M3 顺序推进；M0 不通过（依赖冲突无法解决）时先决定是否拆分 venv，再继续。

---

## 12. 风险与已定决策

### 12.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| mediapipe 与 numpy 2 / opencv 冲突 | 无法与现有环境共存 | M0 先验证；必要时独立 venv |
| 低头 / 向下看 | 眨眼误报 | §4.6 的姿态校正 + 速度形态判定 |
| 眼镜反光、厚框 | 虹膜与瞳孔劣化 | `glare` 检测；瞳孔直接禁用 |
| 暗光、背光 | 关键点抖动 | 质量门；提示补光 |
| 深色虹膜 | 瞳孔基本不可用 | 明确为实验性；接受高 `ok=false` 比例 |
| 坐姿变化 | 屏幕点漂移 | `pose_ref` 漂移提示；快速重校准 |
| 30 fps | 扫视漏检、眨眼时长量化误差 ±33 ms | 降级承诺；阈值按实测噪声标定 |
| 与 rPPG 实时脚本同时开 | 摄像头被占用 | 本期不支持同时运行，在 README 说明 |

### 12.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| CSV 屏幕坐标单位 | 归一化 `[0,1]` | 跨分辨率可比；像素信息在 meta |
| 校准 UI | OpenCV 全屏窗口 | 不新增 GUI 依赖 |
| 回放视频能否校准 | 不支持 | 需要实时显示目标点，回放无法得到真值 |
| 头姿来源 | 优先 MediaPipe 变换矩阵 | 免去 PnP 的 3D 模型与内参假设 |
| 瞳孔与事件 | 默认关闭 | 精度不可靠，避免误导 |

### 12.3 待定

1. 是否需要多显示器支持（当前只针对主屏）
2. 是否把长闭眼和 PERCLOS 组合成一个疲劳分（需要数据支撑后再定，避免拍脑袋权重）

---

## 附录 A. 与 `bp/` 的对照

| BP | Eye |
|----|-----|
| `bp/paths.py` | `eye/paths.py` |
| `bp/model.py` `PersonalBPModel` | `eye/calibration.py` `GazeModel` |
| `data/bp/subjects/<id>/session_*` | `data/eye/subjects/<id>/calib_*`、`session_*` |
| `models/bp/<id>.json` | `models/eye/<id>_gaze.json` |
| `scripts/collect_bp_session.py` | `scripts/calibrate_gaze.py` |
| `scripts/estimate_bp.py` | `scripts/analyze_eye_video.py` |

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| EAR | Eye Aspect Ratio，眼睛纵横比，睁眼大、闭眼小 |
| openness | 本文定义的个体归一化睁眼程度，0 全闭、1 正常睁眼 |
| PERCLOS (P80) | 一段时间内眼睑闭合超过 80% 的时间占比，常用于疲劳研究 |
| 注视 fixation | 视线相对稳定停留，通常 ≥ 100 ms |
| 扫视 saccade | 视线快速跳转，通常 20–80 ms |
| I-VT | 用角速度阈值区分注视与扫视的算法 |
| One Euro Filter | 速度自适应低通滤波器：慢时平滑强，快时延迟小 |

## 附录 C. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿 |
| v0.2 | 修正精度表述与 PERCLOS 定义；增加低头误判抑制、眨眼状态机、核心接口、单元测试、M0 依赖验证；明确平滑与原始信号的使用边界；收敛开放问题为已定决策 |

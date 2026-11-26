# 眼动应用与多模态融合详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1 |
| 前置文档 | [`eye_tracking_design.md`](eye_tracking_design.md)（眼动模块 v0.2，已实现） |
| 适用范围 | 本仓库 `eye/`、`bp/`、`open-rppg`（FacePhys）之上的应用层与融合层 |
| 性质 | 研究原型，不是医疗器械；所有状态输出均为**个人、相对、非诊断**指标 |

---

## 1. 背景与目标

### 1.1 现状

| 模块 | 状态 | 说明 |
|------|------|------|
| 心率 rPPG | 可用 | `scripts/realtime_webcam.py` 通过 `rppg.Model.video_capture` 自己开摄像头；离线 `analyze_video.py` |
| 血压 | 框架可用，缺数据 | `bp/` + `scripts/*_bp*.py`；`models/bp/` 目前只有 `smoke.json` |
| 眼动 | 已实现 | `eye/` 全部模块、三个脚本、单元测试；眨眼、方向、瞳孔/事件（实验性）可运行 |
| 屏幕校准 | **未达标** | 最近一次 `calib_20261110T144338Z`：训练 2.43°、验证 5.84° > 5° 阈值，模型未保存 |

已确认的 `open-rppg` 内部行为（读 `rppg/main.py` 得出，决定了本设计的融合方式）：

| 事实 | 影响 |
|------|------|
| `Model.update_frame(frame_rgb, ts)` 可由外部逐帧喂入 RGB 图像 | 可以与眼动共用一路摄像头 |
| 模型固定 `fps=30`、输入 `(1, 36, 36, 3)`，逐帧流式、带递归状态 | 不能靠"跳过坏帧"做门控，会破坏状态；要在**输出端**掩蔽 |
| 内部按时间戳重采样：帧太密跳过（`skipped`），帧太稀前向填充（`filled`） | 两路消费者用同一个 `t` 即可对齐，丢帧不致命 |
| 人脸框来自 BlazeFace，每 5 帧检测一次，其余帧 Kalman 平滑 | 头动时人脸框滞后，是运动伪影的来源之一 |
| `bvp(start, end)` 返回 `(bvp, ts)`，`ts` 相对首帧 | 需要记录首帧绝对时间，换算回统一时间轴 |
| `hr()` 内部：Welch 求 HR、自相关求 SQI、heartpy 求 HRV | 门控后需要自己重算，模块级函数 `get_hr` / `SQI` / `get_prv` 可直接复用 |

### 1.2 目标

在**一路普通 RGB 摄像头、全部本机运行**的前提下，交付 8 项能力。编号贯穿全文。

| 编号 | 能力 | 一句话 | 主要输入 |
|------|------|--------|----------|
| **A1** | 眼动门控 rPPG / BP | 用眨眼、扫视、头动等事件剔除 BVP 伪影段，提高心率、HRV、血压特征的稳定性 | 眼动 + BVP |
| **A2** | 疲劳 / 困倦评估 | 会话内相对疲劳指数与"微睡眠征兆"提示 | 眼动 + HR/HRV |
| **A3** | 用眼健康助手 | 低眨眼率提醒、20-20-20 休息提醒、屏幕距离提醒 | 眼动 |
| **A4** | 专注 / 负荷 / 紧张 | 投入度与唤醒度两个维度的相对状态 | 眼动 + HR/HRV |
| **A5** | 注视热力图与 AOI 分析 | 刺激图上的热力图、兴趣区停留、首次注视时间、转移矩阵 | 校准注视点 |
| **A6** | 阅读行为分析 | 段落级阅读进度、回读、跳读、阅读速度、走神段 | 校准注视点 + 原始虹膜 |
| **A7** | 注视交互 | 驻留点击、眨眼指令、离屏暂停、自动滚动（演示 / 辅助功能级） | 校准注视点 + 眨眼 |
| **A8** | 活体检测 | 视线追随 + 眨眼挑战 + 脉搏存在，区分真人与照片 / 回放 | 眼动 + BVP |

### 1.3 非目标

- 临床判断（干眼症、ADHD、帕金森、自闭症、抑郁等筛查或诊断）
- 驾驶或作业安全判定；A2 的提示只用于自我觉察
- 安全级身份认证；A8 只防照片和简单回放，不防实时深度伪造与 3D 面具
- 用鼠标替代级的注视交互；A7 的目标必须很大
- 跨人通用的状态模型；所有状态模型都是**个人模型**
- 云端推理、上传视频或派生特征

### 1.4 设计原则

1. **共享一路摄像头，统一时间轴**：所有模块使用同一个 `time.monotonic()` 时间戳；融合发生在时间轴上，而不是靠"同时启动两个进程"。
2. **先改善已有能力，再做新应用**：A1 让心率和血压直接变好，并为后面所有状态推断提供干净的生理信号。
3. **个人基线 + 相对指标**：生理与眼动指标的个体差异远大于状态差异。一律用个人基线做稳健 z 分数，不输出"绝对正常值"。
4. **权重来自数据，而不是拍脑袋**：A2/A4 第一阶段用透明的规则指数，权重明确标为"暂定"；收集到自评标签后，用个人回归模型替换（与 `bp/` 一致的"标准化 + 岭回归 + JSON"路线）。
5. **可解释**：每个状态输出都附带覆盖率、置信度和贡献最大的前三个特征。
6. **失败可见**：沿用眼动文档的原则，低覆盖率时不输出结论。
7. **纯函数核心 + 薄 I/O 层**：融合与应用算法只吃时间序列，吐 dataclass，便于用合成数据测试。
8. **精度承诺随依赖降级**：依赖校准的应用（A5–A7）在校准未达标时拒绝运行或降级为方向级，而不是给出错误结果。

---

## 2. 能力范围、依赖与精度预期

### 2.1 依赖矩阵

| 能力 | rPPG | 屏幕校准 | 实验性眼动（瞳孔 / 事件） | 自评标签 | 成熟度 |
|------|------|----------|---------------------------|----------|--------|
| A1 门控 | 必需 | 否 | 可选（扫视掩蔽） | 否；需要参考心率设备做验证 | 可用 |
| A2 疲劳 | 推荐 | 否 | 否 | 第二阶段需要 KSS | 第一阶段可用，第二阶段需数据 |
| A3 用眼健康 | 否 | 推荐（离屏判定更准） | 否 | 否 | 可用 |
| A4 专注 / 负荷 | 必需 | 推荐 | 可选（瞳孔） | 需要 NASA-TLX / 任务标签 | 实验性 |
| A5 热力图 | 否 | **必需** | 否 | 否 | 校准达标后可用 |
| A6 阅读 | 否 | **必需** | 否 | 走神探针（可选） | 实验性 |
| A7 交互 | 否 | **必需** | 否 | 否 | 演示级 |
| A8 活体 | 必需 | 否（有则更好） | 否 | 否 | 可用（有限威胁模型） |

### 2.2 精度预期与空间分辨率换算

所有屏幕类应用的空间分辨率受校准误差约束。设视距 \(D\)、角误差中位数 \(\theta\)，屏幕上的误差半径约为

\[
r = D \tan\theta
\]

本文统一采用**兴趣区最小边长 \(\ge 2r\)** 的规则。以 MacBook Pro 14 英寸（可视区约 30.4 cm × 19.7 cm）、\(D = 55\) cm 为例：

| 校准误差 \(\theta\) | \(r\) | 最小格子边长 \(2r\) | 可用网格（列 × 行） |
|---------------------|-------|---------------------|---------------------|
| 3° | 2.9 cm | 5.8 cm | 5 × 3 |
| 4° | 3.8 cm | 7.7 cm | 3 × 2 |
| 5° | 4.8 cm | 9.6 cm | 3 × 2 |

结论：校准误差每降 1°，可用兴趣区数量大约翻倍。因此 §5.4 的校准改进是 A5–A7 的前置工作，不是可选优化。网格由程序按上式自动推导，不写死。

### 2.3 各能力的预期表现

| 能力 | 预期 | 主要限制 |
|------|------|----------|
| A1 | 眨眼、头动多的场景，心率平均绝对误差下降；静止场景覆盖率损失小 | 收益大小未知，需要实测（§6.7）；可能只在伪影多的场景有效 |
| A2 | 同一人"清醒 vs 困倦"会话间的指数差异显著；与 KSS 的个人内相关 | 生理指标方向因人而异（困倦时 HR 可升可降） |
| A3 | 眨眼率与距离可靠；20-20-20 只能验证"视线离开屏幕"，无法验证"看了 6 米远" | 无法测量调节（对焦距离） |
| A4 | 静息 vs 高负荷任务的区分（个人内 AUC 目标 ≥ 0.7） | 瞳孔受亮度强烈干扰；HRV 需要 ≥ 60 s 窗口 |
| A5 | 区域级热力图与停留时长 | 网格受 §2.2 约束；坐姿变化导致漂移 |
| A6 | 段落级进度、换行扫视计数、阅读速度 | 行级定位不可靠；只支持横排从左到右 |
| A7 | 3 × 2 或 3 × 3 大目标选择 | Midas touch（看哪儿都被点）；疲劳 |
| A8 | 防照片、防预录回放 | 不防实时换脸与面具 |

---

## 3. 总体架构

### 3.1 代码布局

```text
fusion/                     # 融合层：共享取帧、时间轴、门控、窗口特征、状态推断
  __init__.py
  types.py                  # 融合层 dataclass
  config.py                 # FusionConfig（集中参数，可 --config 覆盖）
  paths.py                  # data/fusion、models/fusion 目录约定
  capture.py                # CaptureHub：单摄像头取帧，分发给多个消费者
  rppg_stream.py            # RppgStream：包装 rppg.Model 的喂帧与取 BVP
  timeline.py               # Timeline：按时间戳存放眼动帧、BVP 样本、事件
  intervals.py              # IntervalSet：区间并、交、膨胀、覆盖率
  artifacts.py              # A1：眼动 / 头动 → 伪影区间
  gated_hr.py               # A1：门控后的 HR / SQI / HRV
  motion.py                 # 头部角速度、人脸平移速度、张嘴程度序列
  windows.py                # 多分辨率滑动窗口特征引擎
  baseline.py               # 个人基线（稳健统计量）
  labels.py                 # KSS / NASA-TLX / 走神探针 的采集与存储
  states/
    __init__.py
    fatigue.py              # A2
    load.py                 # A4
  summary.py                # 融合会话汇总
  offline.py                # 离线：视频 → 眼动 + rPPG → 门控 → 窗口特征

apps/                       # 应用层：只依赖 eye/ 与 fusion/ 的公共接口
  __init__.py
  ui/
    text.py                 # Pillow 渲染中文（OpenCV putText 不支持中文）
    fullscreen.py           # 全屏刺激窗口、按键读取（复用校准 UI 范式）
    notify.py               # macOS 通知（osascript），无新增依赖
  eye_health/               # A3
    distance.py
    screen_time.py
    blink_health.py
    scheduler.py            # 低功耗占空比调度
  aoi/                      # A5
    grid.py                 # 按误差自动推导网格
    fixations.py            # I-DT 注视聚类（区域级应用专用）
    heatmap.py
    metrics.py
  reading/                  # A6
    layout.py               # 文本排版与段落 / 行框
    sweeps.py               # 换行扫视检测
    tracker.py              # 段落 HMM（在线前向滤波 / 离线 Viterbi）
    metrics.py
  interact/                 # A7
    dwell.py
    blink_commands.py
    actions.py
  liveness/                 # A8
    challenge.py
    checks.py

scripts/
  fusion_realtime.py        # A1 + A2 + A4 实时面板
  analyze_fusion_video.py   # 离线融合分析
  eval_gating.py            # A1 对照参考心率评估
  regate_bp_sessions.py     # A1 对已采集 BP 会话离线重算特征
  task_protocol.py          # A4 验证用任务范式（静息 / n-back / 心算）
  eye_health.py             # A3 常驻助手
  gaze_heatmap.py           # A5
  reading_session.py        # A6
  gaze_control_demo.py      # A7
  liveness_check.py         # A8

tests/fusion/  tests/apps/  # 合成时间序列驱动的单元测试
```

包之间的依赖方向固定为：`apps/` → `fusion/` → `eye/`、`bp/`、`rppg`。`eye/` 不反向依赖 `fusion/`；对 `eye/` 的修改只做增量字段（§5）。

### 3.2 运行时数据流

```mermaid
flowchart TD
  cam[Camera_reader_thread]
  hub[CaptureHub_t_monotonic]
  rq[rPPG_queue_drop_oldest]
  eslot[Eye_latest_slot_drop_backlog]
  rppg[RppgStream_update_frame]
  eye[EyeTracker_process]
  bvp[BVP_pull_every_1s]
  tl[Timeline]
  mot[motion_series]
  art[artifacts_to_IntervalSet]
  ghr[gated_HR_HRV]
  win[WindowFeatureEngine]
  base[PersonalBaseline]
  st[States_fatigue_load]
  apps[Apps_A3_to_A8]
  ui[Overlay_notify_storage]

  cam --> hub
  hub --> rq
  hub --> eslot
  rq --> rppg
  eslot --> eye
  rppg --> bvp
  bvp --> tl
  eye --> tl
  tl --> mot
  tl --> art
  mot --> art
  art --> ghr
  tl --> ghr
  ghr --> win
  tl --> win
  win --> base
  base --> st
  win --> st
  tl --> apps
  st --> ui
  apps --> ui
  ghr --> ui
```

### 3.3 时间基准与对齐

| 时间 | 定义 | 来源 |
|------|------|------|
| `t_abs` | `time.monotonic()`，取帧时刻 | `CaptureHub` 在读到帧的瞬间打戳，**同一帧给两个消费者用同一个值** |
| `t` | `t_abs - t0`，会话相对秒 | 所有存储与窗口计算使用 |
| rPPG `ts` | `rppg.Model` 内部相对其首帧 | `RppgStream` 记录首帧 `t_abs`，换算 \(t = ts + t^{\mathrm{rppg}}_0 - t_0\) |
| 离线 | 视频容器时间 | 眼动用 `CAP_PROP_POS_MSEC`；rPPG 的 `process_video` 用 PyAV `frame.time`。两者都是视频时间，可直接对齐；启动时校验两者首帧差 < 1 帧 |

对齐的关键选择：**掩蔽以时间区间表示，而不是以帧索引表示**。眼动可能只跑到 25 fps，BVP 固定 30 Hz，两者帧序号不对应，但区间与采样率无关。

### 3.4 核心接口

```python
class CaptureHub:
    def __init__(self, camera: int, config: FusionConfig): ...
    def start(self) -> None: ...
    def latest_for_eye(self) -> tuple[np.ndarray, float] | None: ...   # 取走最新帧，丢弃积压
    def subscribe_all_frames(self, maxsize: int) -> "queue.Queue": ...  # rPPG 用，满了丢最旧
    def stop(self) -> None: ...

class RppgStream:
    def __init__(self, model_name: str = "FacePhys.rlap"): ...
    def push(self, frame_rgb: np.ndarray, t_abs: float) -> None: ...
    def pull_bvp(self, since_t_abs: float | None) -> BvpChunk: ...      # 增量取新 BVP 样本
    def stats(self) -> dict: ...                                         # frames/skipped/filled/null/latency

class Timeline:
    def add_eye(self, state: FrameEyeState, extras: EyeExtras) -> None: ...
    def add_bvp(self, chunk: BvpChunk) -> None: ...
    def add_event(self, event: TimelineEvent) -> None: ...               # 标签、提示、任务分段
    def eye_slice(self, t0: float, t1: float) -> EyeSeries: ...
    def bvp_slice(self, t0: float, t1: float) -> BvpSeries: ...
    def trim(self, keep_s: float) -> None: ...                           # 环形保留，默认 300 s

def artifact_intervals(eye: EyeSeries, motion: MotionSeries, cfg: FusionConfig) -> IntervalSet: ...
def gated_hr(bvp: BvpSeries, mask: IntervalSet, cfg: FusionConfig) -> GatedHR: ...

class WindowFeatureEngine:
    def step(self, timeline: Timeline, now: float) -> WindowFeatures: ...

class StateModel(Protocol):
    def estimate(self, feats: WindowFeatures, baseline: PersonalBaseline) -> StateEstimate: ...
```

---

## 4. 融合层公共设施

### 4.1 `capture.py` — 共享取帧

现有两个实时脚本各自开摄像头，无法同时运行（眼动文档 §12.1）。`CaptureHub` 统一取帧：

| 项 | 设计 |
|------|------|
| 取帧线程 | `cv2.VideoCapture.read()` → BGR 转 RGB **一次** → `t_abs = time.monotonic()` |
| rPPG 通道 | 每一帧都入队；有界队列 `maxsize=5`，满了丢最旧。rPPG 内部按时间戳前向填充，偶尔丢帧影响很小 |
| 眼动通道 | 只保留最新一帧（与 `eye_realtime.py` 当前做法一致），处理慢时丢积压，保证延迟不累积 |
| 分辨率 | 请求 1280×720（眼动瞳距需要；FacePhys 只需要 36×36 人脸块，不受影响） |
| 曝光 | 启动后丢弃前 10 帧（与 `collect_bp_session.py` 一致）；macOS 无法稳定锁曝光，自动曝光跳变记录为事件（人脸 ROI 平均亮度一帧内变化 > 15 灰度级），A1 中作为伪影来源 |

**为什么 rPPG 不能和眼动共享"最新帧"策略**：rPPG 需要尽量连续的 30 Hz 采样，丢帧过多会使内部前向填充变多，相当于降低采样率；眼动只关心低延迟。两种策略必须分开。

**不保存视频**为默认。若需要保存（例如为离线复现），使用 MJPG 或全关键帧编码：`open-rppg` 在离线处理含帧间预测的视频时会警告"non-key frames will damage the rPPG signal"，现有 `collect_bp_session.py` 用的 `mp4v` 正是这种情况（见 §21.1）。

### 4.2 `rppg_stream.py` — rPPG 流

- 构造时进入 `rppg.Model` 的上下文（`with model:` 启动其推理线程），之后由专用线程从队列取帧调用 `update_frame(rgb, t_abs)`。
- `pull_bvp` 每 1 s 调用一次 `model.bvp(start=-window, raw=True)` 与 `raw=False` 两个版本：
  - `raw=True` 用于 SQI 与门控后自行滤波（避免先滤波后掩蔽引起的边缘振铃）
  - `raw=False` 仅用于显示
  - 只把时间戳晚于上次已取样本的部分追加到 `Timeline`
- 同时记录 `model.latency`（推理落后取帧的秒数），超过 2 s 在界面提示"rPPG 落后"。
- `stats()` 暴露 `rppg.Model.statistic` 的 `frames / skipped / filled / null`，写入会话 `meta.json`，用于判断喂帧是否健康（目标：`filled / frames < 5%`）。

### 4.3 `timeline.py` 与 `intervals.py`

`Timeline` 是融合层唯一的共享状态，按类型分三条环形缓冲：

| 缓冲 | 元素 | 默认保留 |
|------|------|----------|
| 眼动 | `FrameEyeState` + `EyeExtras`（§5.1 新字段） | 300 s |
| BVP | `(t, bvp_raw, bvp_filtered)` | 300 s |
| 事件 | `TimelineEvent(t, kind, payload)`：眨眼事件、提示、标签、任务分段、曝光跳变 | 整个会话 |

`IntervalSet` 是排序、不重叠的 `[start, end)` 区间列表，提供：`union`、`intersect`、`dilate(pre, post)`、`coverage(t0, t1)`、`contains(t)`、`mask_samples(ts) -> bool[]`。所有门控规则产出 `IntervalSet`，最后取并集。

### 4.4 `windows.py` — 窗口特征引擎

不同信号需要不同窗口长度：HR 10 s 够用，HRV 至少 60 s，PERCLOS 默认 60 s。引擎按固定步长（默认 5 s）在多个窗口上计算特征：

| 窗口 | 长度 | 特征族 |
|------|------|--------|
| `w10` | 10 s | 门控 HR、SQI、覆盖率 |
| `w30` | 30 s | 注视分散度、离屏比例、方向切换率、头动统计 |
| `w60` | 60 s | 眨眼率、眨眼时长、PERCLOS、部分眨眼比例、打哈欠、点头、RMSSD、SDNN |
| `w300` | 300 s | 趋势（斜率）：眨眼时长斜率、HR 斜率，用于 A2 |

每个特征都带 `coverage`（窗口内有效数据占比）。`coverage < 0.6` 时该特征置空，状态模型跳过它并按剩余特征重新归一化权重。特征完整清单见附录 A。

### 4.5 `baseline.py` — 个人基线

对每个特征 \(x\) 维护稳健统计量，换算稳健 z 分数：

\[
z = \frac{x - \mathrm{median}}{1.4826 \cdot \mathrm{MAD} + \epsilon}
\]

| 项 | 设计 |
|------|------|
| 来源一：会话内基线 | 会话开始后的 `baseline_s`（默认 180 s）"安静基线段"；脚本提示"请自然地看屏幕、放松" |
| 来源二：跨会话基线 | 被标为"清醒 / 静息"的历史窗口（KSS ≤ 3 或任务分段为 rest）滚动累积，保留最近 `baseline_max_windows`（默认 2000）个窗口 |
| 合并 | 跨会话基线可用（≥ 200 个窗口）时优先使用；否则用会话内基线；两者都没有时状态输出 `warming_up` |
| 时间段 | 眨眼率与 HR 存在昼夜差异；基线按"上午 / 下午 / 晚上"分桶，桶内样本不足时回退到全局 |
| 持久化 | `models/fusion/<subject>_baseline.json`（格式见 §16.4） |
| 截断 | z 分数截断到 [-4, 4]，避免单个离群值主导 |

### 4.6 `labels.py` — 标签采集

状态模型的第二阶段依赖自评标签。所有标签都以 `TimelineEvent(kind="label")` 进入时间轴，并写入 `labels.jsonl`。

| 标签 | 量表 | 触发方式 | 用途 |
|------|------|----------|------|
| KSS | Karolinska 困倦量表 1–9（1 非常清醒，9 非常困、极力保持清醒） | 每 `kss_interval_s`（默认 600 s）在界面弹出，按数字键 1–9 作答；10 s 不答则跳过 | A2 |
| NASA-TLX（简化版） | 6 个维度各 0–100，取平均（Raw TLX） | `task_protocol.py` 每个任务段结束后 | A4 |
| 任务分段 | `rest / 0back / 2back / arithmetic / video / reading` | 任务脚本自动打 | A4、A6 |
| 走神探针 | "刚才在想文章内容吗？" Y / N | 阅读中每 2–4 min 随机一次 | A6 |
| 手动标记 | 任意文本 | 实时界面按 `m` | 调试 |

标签对应的特征窗口取**标签时刻之前**的 60 s（自评描述的是刚刚过去的状态）。

### 4.7 `config.py` 与 `paths.py`

- 本文所有数值参数集中在 `FusionConfig` 中，子配置按能力分组（`gating`、`fatigue`、`health`、`load`、`aoi`、`reading`、`interact`、`liveness`），用法与 `EyeConfig` 相同：`--config path.json` 覆盖，`meta.json` 记录完整快照。
- `paths.py` 对齐 `eye/paths.py`：`DATA_ROOT = data/fusion`、`MODELS_ROOT = models/fusion`、`new_session_dir(subject, kind)`，其中 `kind` 是会话类型前缀（`fusion`、`health`、`heatmap`、`reading`、`interact`、`liveness`、`task`）。

### 4.8 UI 与通知

| 组件 | 做法 | 理由 |
|------|------|------|
| 实时面板 | OpenCV 窗口；左侧摄像头画面 + 眼部叠加（复用 `eye/overlay.py`），右侧 HR / BVP 波形 / 状态仪表 | 不引入 GUI 依赖 |
| 中文文本 | Pillow 渲染到 numpy 再贴进 OpenCV 画面；字体默认 `/System/Library/Fonts/PingFang.ttc` | `cv2.putText` 不支持中文；Pillow 已在环境中（matplotlib 依赖） |
| 全屏刺激 | `cv2.WND_PROP_FULLSCREEN`，与 `calibrate_gaze.py` 相同 | 统一范式 |
| 系统通知 | `osascript -e 'display notification ...'` | macOS 自带，无需额外权限 |
| 系统动作（A7 可选） | `pmset displaysleepnow` 关屏；媒体暂停等需要辅助功能权限的动作默认关闭 | 最小权限 |

---

## 5. 对 `eye/` 的增量修改

所有修改都是**新增字段或新方法**，不改变已有字段语义；CSV 只追加列；`summary.json` 的 `schema` 升为 `eye_summary_v1.1`。

### 5.1 新增派生量 `EyeExtras`

为避免改动 `FrameEyeState` 的既有结构，新增一个并列 dataclass，由 `EyeTracker.process` 一并产出（`state.extras`）：

| 字段 | 定义 | 用途 |
|------|------|------|
| `openness_l` / `openness_r` | 单眼归一化睁眼程度（复用双眼的归一化方法，各自维护基线） | A7 单眼眨眼、A3 部分眨眼 |
| `canthal_px` | 双眼外眼角（33、263）距离，像素 | A3 距离估计；比瞳距稳定，不随注视方向变化 |
| `ipd_px` | 现有 `inter_pupillary_distance` 的值 | 质量门已在用，补充输出 |
| `mar` | 嘴部纵横比：内唇上下中点（13、14）距离 / 内嘴角（78、308）距离；实现时以官方索引表核对 | A2 打哈欠、A1 说话伪影 |
| `face_center_norm` | 鼻尖（1）坐标 / 图像尺寸 | A1 人脸平移速度；**不写入 CSV**（只写速度） |
| `face_roi_luma` | 质量门已计算的人脸 ROI 灰度均值 | A1 曝光跳变、A4 瞳孔亮度校正 |

隐私约定不变：CSV 中不写原始关键点坐标，只写派生量（`face_center_norm` 只在内存中用于计算速度）。

### 5.2 眨眼事件记录

`BlinkDetector` 目前只累计次数与时长。新增事件列表 `blink_events: list[BlinkEvent]`：

```text
BlinkEvent
  t_start, t_end: float        # closing 开始到 opening 结束
  duration_s: float
  min_openness: float          # 闭合最深处；> partial_th（默认 0.25）记为部分眨眼
  closing_s: float             # open → 最深处
  opening_s: float             # 最深处 → open；困倦时通常变长
  kind: "blink" | "partial" | "long_closure" | "intentional"
```

- `intentional`：0.6–1.5 s 的闭眼，供 A7 的"长眨眼确认"使用（现有逻辑把 > 0.5 s 的闭眼全部记为长闭眼，这里只是再细分，不改变长闭眼计数）
- 每个事件同时写入 `Timeline` 事件缓冲，A1 用它生成掩蔽区间

### 5.3 屏幕距离估计（A3 依赖）

针孔模型下，距离与眼角距像素成反比。头部偏转会让投影变短，需要按偏航角校正：

\[
D \approx \frac{k}{\mathrm{canthal\_px} / \cos(\mathrm{yaw})}
\]

| 情况 | \(k\) 的来源 | 精度 |
|------|--------------|------|
| 有校准 | 校准时记录 `canthal_px_ref` 中位数，\(k = D_{\mathrm{calib}} \cdot \mathrm{canthal\_px\_ref}\) | 好（相对校准时的距离） |
| 无校准 | \(k \approx f_{\mathrm{px}} \cdot 9.0\) cm（成人外眼角距约 8.5–9.5 cm），\(f_{\mathrm{px}} \approx\) 图像宽度 | 粗，约 ±20%，界面只显示"偏近 / 正常 / 偏远" |

`GazeModel` 的 JSON 新增 `canthal_px_ref` 字段（旧模型缺省时回退到无校准公式）。

### 5.4 校准达标与漂移校正（A5–A7 的前置）

当前验证误差 5.84°（训练 2.43°）。训练与验证差距大，说明问题更可能是**过拟合或校准期间头部移动**，而不是特征本身不够。按成本从低到高改进：

| 编号 | 改进 | 预期作用 |
|------|------|----------|
| C1 | 采样期间检测头动：单点采样帧的 yaw / pitch 标准差 > 1.5° 时提示"请保持头部不动"并重测该点 | 减少训练样本噪声 |
| C2 | 逐帧离群剔除：单点内按特征的中位数绝对偏差剔除 > 3 MAD 的帧 | 去掉扫视过渡与微眨眼帧 |
| C3 | 左右眼分开作特征（`ix_l, iy_l, ix_r, iy_r` 替代双眼平均） | 双眼不对称（尤其斜视、眼镜折射）时更准 |
| C4 | 网格从 3×3 增加到 4×4（验证点仍 4 个） | 训练样本覆盖更均匀，岭回归二次项更稳 |
| C5 | 验证点误差按点报告，单点 > 8° 时只重测该点 | 避免一个坏点拖垮整体 |
| C6 | 应用级阈值：`calib_accept_err_deg` 默认仍为 5°，A5/A6 可在 6° 内运行但自动减少网格数（§2.2） | 允许分级使用 |

**一点漂移校正**（新增 `GazeModel.recenter(dx, dy)`）：应用开始时显示一个中心点 1.5 s，用预测值与真值之差作为常数偏移叠加到输出。坐姿小幅变化时，误差主要表现为整体平移，一点校正就能去掉大部分。A5、A6、A7 每次会话开始都执行一次，并在结束时再测一次，用于估计会话内漂移（§10.5）。

---

## 6. A1 眼动门控 rPPG / BP

### 6.1 问题

FacePhys 的输入是 BlazeFace 人脸框裁出的 36×36 整脸图像。以下事件会在这个小图上产生与脉搏无关的像素变化：

| 事件 | 机理 | 典型时长 |
|------|------|----------|
| 眨眼 | 眼睑覆盖巩膜，眼区亮度突变 | 0.1–0.4 s |
| 长闭眼 | 同上，持续 | > 0.5 s |
| 扫视 / 大幅眼动 | 虹膜位置变化，眼区像素分布改变 | 30–100 ms |
| 头部转动 | 人脸框每 5 帧检测一次再 Kalman 平滑，框与脸短暂错位；光照角度改变 | 0.2–2 s |
| 人脸平移 | 同上 | 不定 |
| 说话 / 张嘴 | 下半脸形变 | 不定 |
| 自动曝光跳变 | 整体亮度阶跃，高通滤波后产生瞬态 | 0.3–1 s |

### 6.2 方案选择

| 方案 | 做法 | 结论 |
|------|------|------|
| A. 输出端掩蔽 | 照常喂所有帧；在 BVP 上标记伪影区间，计算 HR / HRV 时剔除或插值 | **采用**。不干扰模型状态，可离线复现，可做消融 |
| B. 输入端屏蔽 | 坏帧调用 `update_face(None, hasface=False)`，模型收到全零图像 | 不采用。全零输入对递归状态是更大的扰动，掩码只在输出端把值乘零，等价于方案 A 但更差 |
| C. 换 ROI | 用 MediaPipe 关键点裁出不含眼睛的额头 + 脸颊区域，经 `update_face` 喂入 | 列为实验（§6.8）。FacePhys 是在整脸裁剪上训练的，改变输入分布可能变差 |

### 6.3 伪影区间规则（`artifacts.py`）

每条规则产出一个 `IntervalSet`，按"前扩 / 后扩"膨胀后取并集。后扩通常大于前扩，因为模型是递归的，伪影会向后拖尾。

| 规则 | 条件（初值） | 前扩 | 后扩 |
|------|--------------|------|------|
| `blink` | `BlinkEvent` 的 `[t_start, t_end]`，类型为 blink / partial | 0.10 s | 0.20 s |
| `long_closure` | 长闭眼事件 | 0.10 s | 0.30 s |
| `quality` | 眼动质量门 `valid = false` | 0 | 0.20 s |
| `head_rotation` | 头部角速度 \(\omega > 20\,°/\mathrm{s}\) | 0.10 s | 0.30 s |
| `face_translation` | 鼻尖速度 > 0.5 个眼角距 / s | 0.10 s | 0.30 s |
| `eye_movement` | 实验性事件为 saccade，或未校准时 `iris_rel` 速度 > 阈值 | 0.07 s | 0.10 s |
| `speech` | `mar` 的 1 s 滑动标准差 > 0.05 | 0 | 0.20 s |
| `exposure` | 人脸 ROI 亮度一帧内变化 > 15 灰度级 | 0 | 0.80 s |
| `rppg_no_face` | `rppg` 内部 `hasface = 0` | 0 | 0.30 s |

头部角速度（`motion.py`）：

\[
\omega_t = \frac{\lVert (\mathrm{yaw}, \mathrm{pitch}, \mathrm{roll})_{t+1} - (\mathrm{yaw}, \mathrm{pitch}, \mathrm{roll})_{t-1} \rVert}{t_{t+1} - t_{t-1}}
\]

先对姿态做 3 帧中位数滤波，再差分，避免关键点抖动造成虚假高速。

**扩展量不靠猜，用数据定**：对大量自然眨眼做"事件相关平均"——以每次眨眼起点为零点，把前后 2 s 的 BVP 偏差（原始 BVP 减去 0.7–3 Hz 带通后的局部正弦拟合残差）的绝对值叠加平均。残差回落到基线水平（基线均值 + 2 倍标准差以内）的时刻就是合理的后扩量。头动、曝光同理。这一步在 §6.7 的实验中完成，结果回写 `FusionConfig` 默认值。

### 6.4 门控后的心率（`gated_hr.py`）

对每个 `w10` 窗口：

1. 取原始 BVP（`raw=True`）与掩码；计算覆盖率 \(c = 1 - \frac{\lvert \text{窗口} \cap \text{掩码} \rvert}{\lvert \text{窗口} \rvert}\)
2. 若 \(c < 0.7\)：沿用上一个有效 HR，标记 `stale=true`；连续 stale 超过 5 s 则输出空
3. 掩蔽段处理：
   - 单段 ≤ 0.5 s：三次样条插值补齐，然后带通（0.5–3 Hz，与 `rppg` 一致）+ Welch 求峰，与 `rppg.get_hr` 结果可直接比较
   - 存在 > 0.5 s 的掩蔽段：不插值，对干净样本用 Lomb–Scargle 周期图（`scipy.signal.lombscargle`，适合不等间隔采样）在 0.5–3 Hz 内求峰
4. SQI：只在干净片段（≥ 3 s）上计算 `rppg.SQI`，按片段长度加权平均
5. 输出 `GatedHR(hr, sqi, coverage, method, stale)`；同时保留未门控的 `rppg.hr()` 结果，便于对比

### 6.5 门控后的 HRV

HRV 对单个错误心搏非常敏感，因此**只剔除、不插值**：

1. 在完整（已带通的）BVP 上检测心搏峰（沿用 `rppg.get_prv` 所用的 heartpy，参数一致）
2. 一个心搏间期 \([p_i, p_{i+1}]\) 只要与掩码相交，就标记为不可用
3. RMSSD 只用相邻两个间期都可用的差值；SDNN 用全部可用间期
4. 可用间期数 < `hrv_min_ibi`（默认 30）时输出空
5. 呼吸率、LF/HF 需要等间隔重采样，掩蔽后可靠性下降，只在 `w60` 覆盖率 ≥ 0.85 时输出

### 6.6 BP 离线重算（`regate_bp_sessions.py`）

已采集的 BP 会话目录里有 `face.mp4` 与 `bvp.csv`，可以完全离线补做门控：

1. 对 `face.mp4` 运行眼动离线分析，写 `eye_frames.csv` 到同一会话目录
2. 两者都用视频时间，按 §3.3 对齐
3. 生成掩码，`bp/features.py` 新增 `extract_features_from_bvp(..., mask=None)`：
   - 峰值类特征（`peak_amp_*`、`rise_time_mean`、`pulse_width_mean`）只统计不与掩码相交的心搏
   - 分布类特征（`bvp_std`、`bvp_skew` 等）只在干净样本上计算
   - HRV 类特征按 §6.5 重算
4. 新增会话级特征 `artifact_ratio`，并写入 `meta.json`；`artifact_ratio > 0.3` 的会话在训练时默认排除
5. 特征版本号 `bp_features_v2`；`features.json` 保留 v1，另写 `features_v2.json`；`train_bp_model.py` 用 `--features v1|v2` 选择

### 6.7 验证方案（`eval_gating.py`）

**参考设备**：任何能导出逐秒心率的设备（胸带最佳，指夹血氧仪次之；手表采样较稀，只作参考）。参考文件格式为 `t_unix,hr` 的 CSV。时钟对齐：在 ±30 s 内搜索使两条 HR 曲线互相关最大的偏移量。

**录制协议**（每段 2 min，共 10 min，至少 3 次独立会话）：

| 段 | 内容 | 目的 |
|----|------|------|
| P1 静止 | 正视屏幕、自然眨眼 | 测覆盖率损失 |
| P2 频繁眨眼 | 每 2 s 主动眨眼一次 | 测眨眼伪影 |
| P3 阅读 | 阅读屏幕文字 | 测扫视 + 低头 |
| P4 头动 | 每 10 s 缓慢转头看左右 | 测头动伪影 |
| P5 说话 | 朗读文字 | 测说话伪影 |

**指标与判定**：

| 指标 | 定义 | 接受门槛（暂定） |
|------|------|------------------|
| HR 平均绝对误差（MAE） | 与参考 HR 的逐秒误差 | P2–P5 平均相对下降 ≥ 15% |
| 覆盖率 | 有输出的时间占比 | P1 下降 ≤ 10 个百分点 |
| RMSSD 误差 | 与胸带 RMSSD 的 60 s 窗口误差 | 只在有胸带时评估；不劣化即可 |
| 消融 | 逐条关闭 §6.3 的规则重新评估 | 对 MAE 无贡献且覆盖率损失明显的规则默认关闭 |

**如果收益不显著**：门控仍保留为"覆盖率 / 伪影比例"的质量指标，供 A2/A4 判断生理特征是否可信，但不再改变 HR 输出。

### 6.8 实验：不含眼区的 ROI（方案 C）

- 用关键点生成额头 + 双颊的凸包掩模，外接矩形裁剪后，把眼睛和嘴的区域涂成该 ROI 的平均色，经 `update_face` 喂入
- 与默认 BlazeFace 路径在 §6.7 的同一批录像上离线 A/B
- 只有在 P1 不劣化、P2/P3 明显改善时才考虑设为可选模式；默认不启用

---

## 7. A2 疲劳 / 困倦评估

### 7.1 特征与方向

| 特征 | 窗口 | 疲劳时的变化 | 说明 |
|------|------|--------------|------|
| `perclos` | w60 | ↑ | 已有（P80） |
| `blink_dur_mean` / `blink_dur_p90` | w60 | ↑ | 来自 `BlinkEvent` |
| `opening_s_mean` | w60 | ↑ | 睁眼变慢是困倦的敏感指标 |
| `long_closure_rate` | w60 | ↑ | 次 / 分钟 |
| `blink_rate` | w60 | 通常 ↑ | 个体差异大，权重低 |
| `yawn_rate` | w300 | ↑ | `mar > 0.6` 持续 1.5–8 s 记为一次哈欠 |
| `nod_rate` | w300 | ↑ | pitch 在 1 s 内下降 > 10° 后在 2 s 内回升，记为一次点头 |
| `gaze_offscreen_ratio` | w30 | ↑ | 未校准时用 `direction != center` |
| `head_pitch_mean` | w60 | ↓（低头） | 相对基线 |
| `blink_dur_slope` | w300 | > 0 | 趋势特征 |
| `hr_gated` | w60 | 方向因人而异 | 只在门控覆盖率 ≥ 0.7 时使用 |
| `rmssd` | w60 | 方向因人而异 | 同上 |

### 7.2 第一阶段：透明规则指数

\[
\mathrm{FI} = \frac{\sum_i w_i \, s_i \, \tilde z_i}{\sum_i w_i}
\]

其中 \(\tilde z_i\) 是相对个人基线的截断 z 分数，\(s_i \in \{+1, -1\}\) 是表中的方向符号，求和只包括覆盖率达标的特征。

| 特征 | 暂定权重 \(w_i\) |
|------|------------------|
| `perclos` | 0.25 |
| `blink_dur_mean` | 0.15 |
| `opening_s_mean` | 0.15 |
| `long_closure_rate` | 0.15 |
| `yawn_rate` | 0.10 |
| `nod_rate` | 0.10 |
| `gaze_offscreen_ratio` | 0.05 |
| `blink_rate` | 0.05 |

生理特征（HR、RMSSD）在第一阶段**不进入指数**，因为方向不确定；只作为面板上的辅助显示。

| FI | 等级 | 界面 |
|----|------|------|
| < 1.0 | 正常 | 绿色 |
| 1.0–2.0 | 轻度疲劳 | 黄色，提示"可以考虑休息" |
| > 2.0 持续 2 min | 明显疲劳 | 橙色，系统通知 |

**即时提示（不依赖指数）**：单次闭眼 ≥ 1.0 s 视为"微睡眠征兆"，立即通知。重复声明：这只是自我觉察提示，不能用于驾驶或作业安全。

### 7.3 第二阶段：个人模型

- 数据：KSS 标签 ≥ 30 个，来自 ≥ 6 个会话，且覆盖 KSS 至少 4 个不同取值（需要专门在困倦时段录，例如午饭后、深夜）
- 模型：附录 A 中全部 A2 特征（含 HR、RMSSD）的 z 分数 → 岭回归预测 KSS；实现复用 `bp/model.py` 的标准化 + 岭回归 + JSON 写法
- 评估：留一会话交叉验证，个人内 Spearman 相关
- 替换条件：留一会话的 Spearman ≥ 0.5 且优于第一阶段指数时，才在界面切换为"个人模型"，否则继续用规则指数
- 文件：`models/fusion/<subject>_fatigue.json`，`kind = "fatigue_ridge_v1"`

### 7.4 输出

```text
StateEstimate
  name: "fatigue"
  value: float              # FI 或预测 KSS
  scale: "z" | "kss"
  level: normal | mild | marked | warming_up | insufficient
  confidence: float         # [0,1]，由覆盖率与特征数决定
  coverage: float
  contributors: list[(feature, signed_contribution)]   # 绝对值前三
```

### 7.5 验证

| 测试 | 方法 | 通过标准 |
|------|------|----------|
| 会话间区分 | 同一人分别在精神好的上午与熬夜后 / 午饭后各录 3 次 30 min | 困倦会话 FI 中位数高于清醒会话，Mann–Whitney 单侧检验 p < 0.05 |
| 与 KSS 相关 | §7.3 的数据 | 第一阶段 Spearman ≥ 0.4；第二阶段 ≥ 0.5 |
| 误报 | 清醒会话中"明显疲劳"通知次数 | ≤ 1 次 / 小时 |

---

## 8. A3 用眼健康助手

### 8.1 功能

| 功能 | 判定 | 提示 |
|------|------|------|
| 低眨眼率 | 5 min 内眨眼率 < `max(6/min, 0.5 × 个人基线)` | "已经很久没怎么眨眼了，眨几下眼" |
| 部分眨眼偏多 | 5 min 内部分眨眼占比 > 50% | 同上，提示做几次完整闭眼 |
| 20-20-20 | 连续看屏幕累计 20 min | "看看 6 米外 20 秒"；视线离开屏幕满 20 s 后自动确认，否则 5 min 后再次提醒 |
| 距离过近 | 估计距离 < 40 cm 持续 30 s | "离屏幕有点近了" |
| 姿势（可选） | pitch 相对基线 < -15° 或 \|roll\| > 15° 持续 2 min | "低头 / 歪头时间较长" |

### 8.2 "看屏幕"的判定（`screen_time.py`）

| 条件 | 判定 |
|------|------|
| 有校准 | 注视点在屏幕范围外扩 10% 内 |
| 无校准 | `direction == center`，或 `up / down` 但头部 pitch 在基线 ±10° 内（看屏幕上下边缘） |
| 无人脸 | 不看屏幕（人离开） |

连续计时允许短暂中断：离开屏幕 < 5 s 不清零（看一眼手机或键盘不算休息）；离开 ≥ 20 s 视为完成一次休息，计时清零。

诚实的边界：摄像头只能验证"视线离开了屏幕"，无法验证是否在看远处（那需要测晶状体调节）。提示文案里不写"检测到您看了远处"。

### 8.3 低功耗占空比（`scheduler.py`）

常驻运行时，全速 30 fps 跑 MediaPipe 太耗电。眨眼统计需要 30 fps（最短眨眼只有 2–3 帧），而屏幕时间与距离只需要低帧率，因此分两档：

| 模式 | 帧率 | 时长 | 计算内容 |
|------|------|------|----------|
| 低速 | 5 fps | 常驻 | 人脸存在、方向 / 注视点、距离、姿势 |
| 采样 | 30 fps | 每 2 min 采 30 s | 眨眼率、部分眨眼、眨眼时长 |

眨眼率由采样段估计，并按"眨眼率受任务影响"的事实，只与**同类时段**（都在看屏幕）的个人基线比较。

无人脸持续 5 min 时进入休眠模式（1 fps），检测到人脸后恢复。

### 8.4 统计与报告

- 不写逐帧 CSV（常驻场景数据量大且敏感），只写 1 min 粒度的汇总到 `health_minutes.csv`
- 每天生成 `daily_<日期>.json`：屏幕时间、完成的休息次数、各时段眨眼率、距离分布、提醒次数及响应率
- 默认保留 30 天（`retention_days`），过期自动删除

### 8.5 验证

| 测试 | 方法 | 通过标准 |
|------|------|----------|
| 距离 | 在 35 / 45 / 55 / 70 cm 处各坐 30 s（卷尺测量） | 有校准时误差中位数 ≤ 10%；无校准时三档分类正确 ≥ 80% |
| 看屏幕判定 | 按口令看屏幕 / 看窗外 / 看手机 / 离开，各 60 s | 帧级准确率 ≥ 90% |
| 低功耗 | 常驻 1 h 的 CPU 占用 | 平均 < 15%（单核） |

---

## 9. A4 专注 / 负荷 / 紧张

### 9.1 两维状态

单一"专注分"会混淆两种完全不同的状态：认真做难题（投入高、负荷高）与焦虑地刷手机（投入低、负荷高）。因此输出两个维度：

| 维度 | 含义 | 特征（方向） |
|------|------|--------------|
| **投入度 E** | 视线是否稳定地停留在任务上 | 屏幕停留比例 ↑、注视分散度 ↓、方向切换率 ↓、头部稳定性 ↑ |
| **唤醒 / 负荷 L** | 交感神经激活程度与认知负荷 | 门控 HR ↑、RMSSD ↓、眨眼率 ↓（视觉任务中）、瞳孔相对直径 ↑（实验性）、实验性注视时长 ↑ |

注视分散度用二元正态等高椭圆面积（BCEA，68% 等高线）：

\[
\mathrm{BCEA} = 2 k \pi \sigma_x \sigma_y \sqrt{1 - \rho^2}, \quad k = 1.14
\]

在屏幕厘米坐标下计算；未校准时用 `iris_rel` 坐标，只做个人内相对比较。

### 9.2 瞳孔亮度校正（实验性）

瞳孔对亮度的反应远大于对认知负荷的反应。屏幕内容变亮会直接压过负荷信号。校正方法：会话内对 `pupil_ratio` 与 `face_roi_luma` 做线性回归，取残差作为负荷特征。人脸亮度能部分反映屏幕光，但不能完全代表进入眼睛的光量，所以瞳孔特征的权重始终较低，并在 UI 标注"实验性"。`task_protocol.py` 中的任务界面统一使用中灰背景，减少亮度混杂。

### 9.3 状态组合

E、L 各自按 §7.2 的形式计算加权 z 分数（第一阶段暂定等权），然后映射为象限标签，仅作为辅助文字显示：

| E | L | 标签 |
|---|---|------|
| 高 | 中 | 专注 |
| 高 | 高 | 高负荷投入 |
| 低 | 高 | 紧张 / 分心 |
| 低 | 低 | 走神 / 放松 |
| — | — | 离开（无人脸或持续离屏） |

窗口与刷新：E 用 w30，L 中的 HR 用 w10、RMSSD 用 w60；每 5 s 刷新一次。HRV 未就绪时 L 只用 HR 与眼动特征，并降低置信度。

### 9.4 任务范式（`task_protocol.py`）

用标准任务制造已知的负荷差异，既用于验证，也用于第二阶段个人模型的训练标签。

| 段 | 时长 | 内容 |
|----|------|------|
| 静息 | 3 min | 看中灰屏幕中央十字 |
| 0-back | 3 min | 屏幕依次出现字母，看到 X 时按空格 |
| 2-back | 3 min | 当前字母与两个之前的相同时按空格 |
| 心算 | 3 min | 从 1000 连续减 7，按回车提交答案 |
| 被动视频（可选） | 3 min | 播放平静视频，用于"投入但低负荷"对照 |
| 恢复 | 2 min | 同静息 |

- 刺激间隔 2.5 s，背景统一中灰，字号统一
- 每段结束弹出简化 NASA-TLX（键盘输入 6 个 0–10 分，乘以 10）
- 记录正确率与反应时，写入 `task_results.json`；任务分段写入时间轴事件
- 段的顺序在静息之后随机，减少顺序效应

### 9.5 第二阶段个人模型

- 二分类：`rest` vs `2back / arithmetic`，逻辑回归（纯 numpy 实现，带 L2）
- 留一会话交叉验证 AUC；≥ 0.7 才启用
- 文件：`models/fusion/<subject>_load.json`，`kind = "load_logreg_v1"`

### 9.6 验证

| 测试 | 通过标准 |
|------|----------|
| 方向一致性 | ≥ 70% 的会话中，2-back / 心算段的 HR 中位数高于静息段、眨眼率低于静息段 |
| 分类 | 个人内留一会话 AUC ≥ 0.7（静息 vs 高负荷） |
| 投入度 | 被动视频段 E 高于"边做任务边看手机"的对照段 |

---

## 10. A5 注视热力图与 AOI 分析

### 10.1 两种模式

| 模式 | 做法 | 本期 |
|------|------|------|
| 刺激图模式 | 程序全屏显示一张给定图片（网页截图、设计稿、海报），注视点精确映射到图片坐标 | **实现** |
| 自由桌面模式 | 正常使用电脑，定时截屏叠加注视点 | 不实现：需要屏幕录制权限，截屏内容高度敏感，且需要新增依赖 |

### 10.2 流程（`gaze_heatmap.py`）

```bash
python scripts/gaze_heatmap.py --subject self --image design.png --duration 30 \
  [--aoi aoi.json] [--grid auto]
```

1. 加载校准模型；校准缺失或验证误差 > 6° 时拒绝运行
2. 一点漂移校正（§5.4）
3. 全屏显示图片（保持比例，黑边填充），记录 `duration` 秒
4. 结束时再显示中心点 1.5 s，估计会话内漂移
5. 生成结果

### 10.3 注视点聚类（`fixations.py`）

区域级应用使用 **I-DT**（离散度阈值）而不是眼动模块的 I-VT。原因：30 fps 下速度噪声大（眼动文档 §4.10），而区域级分析只需要"在某处停留了多久"，离散度判据对噪声更稳健。

| 参数 | 默认 | 说明 |
|------|------|------|
| 离散度阈值 | \(1.5 r\)（\(r\) 为 §2.2 的误差半径） | 窗口内 \((\max x - \min x) + (\max y - \min y)\) |
| 最短时长 | 0.2 s | |
| 闭眼帧 | 跳过，不打断聚类 | 眨眼不应切断一次注视 |

### 10.4 AOI 与指标

AOI 来源：

- `--aoi aoi.json`：用户定义的矩形列表（图片像素坐标），程序检查每个 AOI 是否满足 \(\ge 2r\)，不满足的给出警告
- `--grid auto`：按 §2.2 推导最大可用网格

| 指标 | 定义 |
|------|------|
| 停留时长 | 落入 AOI 的注视总时长，及占比 |
| 首次进入时间（TTFF） | 从刺激出现到第一次注视落入该 AOI |
| 访问次数 | 进入该 AOI 的次数 |
| 转移矩阵 | AOI i → j 的转移次数 |
| 未被注视的 AOI | 停留时长为 0 的 AOI 列表 |

### 10.5 热力图

- 高斯核叠加，\(\sigma = r\)（像素），按注视时长加权
- 输出：`heatmap.png`（叠加在原图上，透明度 0.5）、`scanpath.png`（注视点按时间编号连线，圆半径正比于时长）、`aoi_stats.json`
- 若会话前后漂移 > \(1.5 r\)，结果标记 `drift_warning=true`，图上加注"结果可能偏移"

### 10.6 验证

| 测试 | 方法 | 通过标准 |
|------|------|----------|
| 已知目标 | 刺激图上依次高亮 N 个按 auto 网格放置的目标，被试按提示看 | 停留时长最多的 AOI 与目标一致 ≥ 90% |
| 漂移 | 30 s 会话前后中心点误差差值 | 中位数 ≤ 1.5° |

---

## 11. A6 阅读行为分析

### 11.1 思路

行级定位需要约 1° 精度，摄像头达不到。本设计组合三种信号，绕开绝对精度不足的问题：

1. **相对运动比绝对位置准**：校准误差主要表现为整体偏移，会话内的相对移动更可靠；配合一点漂移校正
2. **换行扫视是大幅眼动**：一行 25 cm 宽的文字在 55 cm 视距下张角约 25°，换行时视线一次跳回约 20°，30 fps 下也能检出，而且不依赖校准
3. **阅读有顺序先验**：大多数时候按顺序读，偶尔回读或跳读，可以用隐马尔可夫模型（HMM）把噪声大的注视点约束到合理的段落序列上

### 11.2 排版（`layout.py`）

- Pillow 渲染中文文本到全屏图像；字体苹方，字号默认 28 px，行距 2.0 倍，段落间距 1.5 行
- 每段的行数与外框由排版引擎记录，作为 AOI；段落高度需 \(\ge 2r\)，不足时增大字号 / 段距或提示"段落过短，只做页面级统计"
- 文本来源：`--text file.txt`（UTF-8，空行分段）；只支持横排、从左到右

### 11.3 换行扫视检测（`sweeps.py`）

使用未平滑的 `iris_rel_x`（方向约定见眼动文档：x 向被试右为正，屏幕右侧即被试右侧）。阅读一行时视线缓慢向 +x 移动，换行时快速跳到 -x。

| 步骤 | 规则 |
|------|------|
| 候选 | 0.2 s 内 x 位移 < \(-0.6 A\)，其中 \(A\) 是自适应的"一行幅度"（最近 10 次候选位移的中位数，初值来自校准数据中屏幕宽度对应的 `iris_rel` 跨度 × 行宽占比） |
| 前置条件 | 候选之前 ≥ 1.0 s 内 x 整体呈正向漂移（线性拟合斜率 > 0） |
| 排除 | 候选区间内有眨眼或质量无效；跳后 y 向上移动（那是回读到上一行附近而不是换行） |
| 输出 | `ReturnSweep(t, amplitude)` 事件 |

### 11.4 段落跟踪（`tracker.py`）

隐状态为当前段落 \(k \in \{1..K\}\) 外加"离开文本"状态 \(\varnothing\)。

| 组成 | 设计 |
|------|------|
| 发射概率 | 注视点 y 与段落纵向范围的距离，高斯，\(\sigma = r\)；x 在文本区外时偏向 \(\varnothing\) |
| 转移概率（每 0.2 s 一步） | 停留 0.97；下一段 0.02；回到前面任一段共 0.005；跳过一段以上共 0.003；进出 \(\varnothing\) 0.002 |
| 换行扫视 | 观测到换行扫视时，提高"停留或下一段"的权重（换行意味着在线性推进） |
| 实时 | 前向滤波，输出当前最可能段落 |
| 离线 | Viterbi 求最优段落序列，作为最终统计依据 |

### 11.5 指标（`metrics.py`）

| 指标 | 定义 |
|------|------|
| 段落停留时长 | 每段的总时长与访问次数 |
| 阅读速度 | 已完成段落的字数 / 在这些段落上的总时长（字 / 分钟）；"完成"定义为状态离开该段进入下一段 |
| 行数估计 | 段内换行扫视次数 + 1，与排版的实际行数对比，得到"读完程度" |
| 回读 | 从段 k 转移到段 j < k 的次数 |
| 跳读 | 跳过 ≥ 1 段的转移次数 |
| 走神段 | 见 §11.6 |

### 11.6 走神检测

| 信号 | 规则（初值） |
|------|--------------|
| 停滞 | 视线在文本区内，但 ≥ 8 s 无换行扫视，且 x 方向无正向漂移 |
| 离开 | 处于 \(\varnothing\) 状态 ≥ 3 s |
| 眨眼率升高（辅助） | 当前 w30 眨眼率高于本次阅读的中位数 1.5 倍 |

前两条任一成立即记为"疑似走神段"，第三条只用于提高置信度。走神探针（§4.6）的回答用于评估：探针前 10 s 内是否被标记为走神段，与被试回答"在走神"的一致率。数据积累后可训练个人逻辑回归替换规则。

### 11.7 验证

| 测试 | 方法 | 通过标准 |
|------|------|----------|
| 换行扫视 | 阅读已知行数的文本 5 篇 | 检出率 ≥ 80%，每分钟误检 ≤ 2 次 |
| 段落定位 | 3–5 段文本，人工按段口头报告（或按键）对照 | Viterbi 段落序列与真值的时间重叠率 ≥ 85% |
| 速度 | 与"手动计时 + 字数"对比 | 误差 ≤ 20% |
| 走神 | 探针一致率 | 作为研究指标记录，不设通过门槛 |

---

## 12. A7 注视交互

### 12.1 驻留点击（`dwell.py`）

| 项 | 设计 |
|------|------|
| 光标 | 已平滑的 `screen_xy`（One Euro），显示为空心圆 |
| 目标 | 按 §2.2 推导，最多 3 × 3；目标间留 ≥ \(0.5r\) 的空隙 |
| 进入 | 光标进入目标外扩 10% 的范围 |
| 离开 | 光标离开目标外扩 20% 的范围并持续 0.15 s（滞回，防止边缘抖动） |
| 触发 | 连续停留 `dwell_s`（默认 0.8 s）；进度以圆环显示 |
| 眨眼 | 眨眼期间计时冻结，不清零 |
| 冷却 | 触发后 1.0 s 内不再触发任何目标 |

### 12.2 眨眼指令（`blink_commands.py`）

| 指令 | 判定 | 默认用途 |
|------|------|----------|
| 长眨眼 | `BlinkEvent.kind == "intentional"`（0.6–1.5 s） | 确认（可作为驻留的替代或二次确认） |
| 双眨眼 | 两次完整眨眼，间隔 < 0.5 s | 返回 / 取消 |
| 单眼眨（实验性） | 一眼 `openness < 0.2` 而另一眼 > 0.6，持续 0.3–1.0 s | 左 / 右翻页；很多人做不到单眼眨，默认关闭 |

自然眨眼大多 < 0.4 s，长眨眼阈值从 0.6 s 起，留出余量。"驻留 + 长眨眼确认"的组合模式可以基本消除 Midas touch 问题，代价是速度变慢。

### 12.3 其他交互

| 功能 | 规则 | 范围 |
|------|------|------|
| 自动滚动 | 注视点在内容区底部 20% 停留 1.0 s → 向下滚 1/3 屏；顶部 20% 停留 1.5 s → 向上滚 | 仅限 A6 阅读器与演示程序内部 |
| 离屏暂停 | 无人脸或离屏 ≥ 2 s → 暂停演示程序内的视频；回来后 1 s 恢复 | 演示程序内部 |
| 离开关屏（可选） | 无人脸 ≥ 60 s → `pmset displaysleepnow` | `--system-actions` 显式开启 |

不做系统级鼠标模拟：需要辅助功能权限，精度也不足以替代鼠标。

### 12.4 演示程序（`gaze_control_demo.py`）

- 页面 1：3 × 3（或自动推导）的大按钮，随机提示目标，测选择正确率与耗时
- 页面 2：自由注视 2 min 不做任何选择，测误触发率
- 页面 3：用 A6 阅读器测自动滚动

### 12.5 验证

| 指标 | 通过标准 |
|------|----------|
| 选择正确率（驻留模式） | ≥ 90% |
| 平均选择耗时 | ≤ 2.0 s（含驻留 0.8 s） |
| 自由注视误触发 | ≤ 1 次 / 2 min；"驻留 + 长眨眼"模式 ≤ 1 次 / 10 min |
| 长眨眼识别 | 主动长眨眼检出 ≥ 90%；自然眨眼误判为长眨眼 ≤ 1 次 / 5 min |

---

## 13. A8 活体检测

### 13.1 威胁模型

| 攻击 | 本设计 | 依据 |
|------|--------|------|
| 打印或屏幕上的静态照片 | 防 | 无眨眼、视线不动、无脉搏 |
| 预录视频回放 | 防 | 无法响应随机挑战 |
| 实时换脸 / 驱动的虚拟人 | 不防 | 可以响应挑战并保留脉搏信号 |
| 3D 面具 | 不防 | 超出 RGB 摄像头能力 |

### 13.2 挑战流程（约 12 s，`challenge.py`）

| 阶段 | 时长 | 内容 |
|------|------|------|
| 准备 | 2 s | 正视屏幕；同时开始积累 rPPG |
| 视线追随 | 5 s | 一个点沿随机相位、随机频率（0.2–0.4 Hz）的利萨如曲线移动 |
| 眨眼挑战 | 随机 1–3 次 | 在随机时刻显示"请眨眼" |
| 结束 | 剩余时间 | 正视，补足 rPPG 窗口 |

### 13.3 判定（`checks.py`）

| 检查 | 规则（初值） |
|------|--------------|
| 视线追随 | 在 0–300 ms 延迟范围内搜索，目标 x(t)、y(t) 与视线代理信号的最大皮尔逊相关均 ≥ 0.6。视线代理：有校准用 `screen_xy`；无校准用头姿补偿后的 `iris_rel`（只需相关，不需要绝对精度） |
| 眨眼响应 | 每次提示后 0.15–1.5 s 内开始一次眨眼 |
| 脉搏存在 | 门控后的 SQI ≥ 0.5，且 HR 在 40–150 bpm |
| 一致性 | 整个过程中人脸不能丢失超过 0.5 s（防止中途切换） |

全部通过才判定为真人；失败时给出具体原因，并允许重试一次。HR 只有约 10 s 数据，精度有限，这里只要求"存在可信的周期性脉搏信号"，不要求准确。

### 13.4 验证

| 测试 | 样本 | 通过标准（暂定） |
|------|------|------------------|
| 真人 | 20 次（含戴眼镜、不同光照） | 通过率 ≥ 95% |
| 照片 | 打印照片 + 手机屏幕照片各 10 次 | 通过率 0 |
| 回放 | 平板播放预录的本人视频 20 次 | 通过率 ≤ 5% |

样本量小，结果只说明"在这个威胁模型下大体有效"，不能当作安全评估。

---

## 14. 脚本汇总

```bash
# A1 + A2 + A4 实时面板（替代同时开两个脚本）
python scripts/fusion_realtime.py --camera 0 --subject self [--no-gating] [--kss-interval 600]

# 离线：一段视频 → 眼动 + rPPG + 门控 + 窗口特征
python scripts/analyze_fusion_video.py face.mp4 --subject self --out-dir outputs/fusion_x

# A1 评估：对照参考心率
python scripts/eval_gating.py --session data/fusion/subjects/self/fusion_<ts> --reference ref_hr.csv

# A1：对已有 BP 会话离线补做门控并输出 v2 特征
python scripts/regate_bp_sessions.py --subject self

# A4：任务范式
python scripts/task_protocol.py --subject self [--blocks rest,0back,2back,arith,rest]

# A3：常驻用眼健康助手
python scripts/eye_health.py --camera 0 --subject self [--preview] [--no-notify]

# A5
python scripts/gaze_heatmap.py --subject self --image design.png --duration 30 [--aoi aoi.json]

# A6
python scripts/reading_session.py --subject self --text article.txt [--probes]

# A7
python scripts/gaze_control_demo.py --subject self [--confirm blink] [--system-actions]

# A8
python scripts/liveness_check.py --camera 0
```

统一约定：

- 按 `q` 退出；退出时打印汇总
- 退出码与现有脚本一致：0 成功，1 输入或环境错误，2 无可用信号；新增 3 = 前置条件不满足（例如校准缺失或不达标）
- 依赖校准的脚本（A5–A7）启动时检查 `models/eye/<subject>_gaze.json`，缺失时提示先运行 `calibrate_gaze.py`

---

## 15. 存储布局

```text
data/fusion/subjects/<subject_id>/
  fusion_<UTC>/             # fusion_realtime / analyze_fusion_video
    eye_frames.csv          # 眼动逐帧（eye_summary_v1.1 列）
    bvp.csv                 # t, bvp_raw, bvp_filtered
    mask.csv                # 伪影区间
    hr_windows.csv          # 门控前后 HR 对比
    windows.csv             # 窗口特征 + 状态
    labels.jsonl
    alerts.jsonl
    summary.json
    meta.json
  task_<UTC>/               # task_protocol（同上 + task_results.json）
  health/                   # eye_health 常驻
    health_minutes_<日期>.csv
    daily_<日期>.json
  heatmap_<UTC>/            # gaze_heatmap
    gaze.csv  fixations.csv  aoi_stats.json  heatmap.png  scanpath.png  meta.json
  reading_<UTC>/            # reading_session
    gaze.csv  sweeps.csv  paragraphs.csv  layout.json  reading_summary.json  meta.json
  interact_<UTC>/           # gaze_control_demo
    trials.csv  summary.json  meta.json
  liveness_<UTC>/           # liveness_check（默认只写判定结果，不写逐帧）
    result.json

data/bp/subjects/<subject_id>/session_*/
  eye_frames.csv            # regate_bp_sessions 新增
  mask.csv                  # 新增
  features_v2.json          # 新增；features.json 保持不变

models/fusion/
  <subject_id>_baseline.json
  <subject_id>_fatigue.json
  <subject_id>_load.json

models/eye/
  <subject_id>_gaze.json    # 新增字段 canthal_px_ref
```

`data/`、`models/` 已被 `.gitignore` 忽略，无需改动。

---

## 16. 数据格式

### 16.1 `mask.csv`

| 列 | 说明 |
|----|------|
| `start` / `end` | 秒，会话相对时间，`[start, end)` |
| `rules` | 触发的规则名，分号分隔（膨胀合并后可能有多个） |

### 16.2 `hr_windows.csv`

| 列 | 说明 |
|----|------|
| `t` | 窗口结束时刻 |
| `hr_raw` / `sqi_raw` | `rppg.hr()` 原始输出 |
| `hr_gated` / `sqi_gated` | 门控后 |
| `coverage` | [0, 1] |
| `method` | `welch_interp` / `lombscargle` / `stale` / `none` |
| `rmssd` / `sdnn` / `n_clean_ibi` | 仅 w60 刷新时有值 |

### 16.3 `windows.csv`

每 5 s 一行。列 = `t` + 附录 A 全部特征（每个特征附 `<name>_cov` 覆盖率列）+ 状态列：`fatigue_value`、`fatigue_level`、`fatigue_conf`、`engagement_z`、`load_z`、`load_label`、`load_conf`。

### 16.4 `<subject>_baseline.json`

```json
{
  "kind": "fusion_baseline_v1",
  "subject_id": "self",
  "updated_at": "2026-11-10T15:00:00Z",
  "n_windows": 1240,
  "buckets": {
    "global":    {"perclos": {"median": 0.03, "mad": 0.012, "n": 1240}},
    "morning":   {},
    "afternoon": {},
    "evening":   {}
  },
  "feature_version": "fusion_features_v1"
}
```

### 16.5 `labels.jsonl` / `alerts.jsonl`

每行一个 JSON 对象：

```json
{"t": 612.4, "kind": "kss", "value": 6, "latency_s": 2.1}
{"t": 900.0, "kind": "task_segment", "value": "2back", "phase": "start"}
{"t": 1033.7, "kind": "alert", "value": "microsleep", "detail": {"closure_s": 1.3}}
```

### 16.6 融合会话 `summary.json`

```json
{
  "schema": "fusion_summary_v1",
  "subject_id": "self",
  "duration_s": 1800.0,
  "eye": {"valid_ratio": 0.95, "blink_rate_per_min": 17.2, "perclos_p80": 0.05},
  "rppg": {
    "frames": 54000, "filled_ratio": 0.012, "skipped_ratio": 0.004,
    "hr_raw_median": 72.4, "hr_gated_median": 71.8,
    "gated_coverage": 0.88, "artifact_ratio": 0.12,
    "artifact_by_rule": {"blink": 0.05, "head_rotation": 0.04, "speech": 0.02, "exposure": 0.01}
  },
  "states": {
    "fatigue": {"model": "rule_v1", "median": 0.4, "time_in_level": {"normal": 0.82, "mild": 0.15, "marked": 0.03}},
    "load":    {"model": "rule_v1", "engagement_median": 0.3, "load_median": -0.1}
  },
  "labels": {"kss": 3},
  "alerts": {"microsleep": 0, "fatigue_marked": 1},
  "disclaimer": "research prototype, not a medical device"
}
```

### 16.7 `meta.json`

在眼动 `meta.json` 的基础上增加：`FusionConfig` 完整快照、rPPG 模型名与 `statistic`、基线与个人模型文件哈希、校准模型的验证误差、会话类型、是否保存视频（默认 `false`）。

---

## 17. 依赖与性能

### 17.1 依赖

不新增第三方依赖。用到的都已在环境中：

| 用途 | 包 |
|------|----|
| Lomb–Scargle、样条插值、统计检验 | scipy（open-rppg 已依赖） |
| 心搏检测 | heartpy（open-rppg 已依赖） |
| 中文渲染 | Pillow（matplotlib 已依赖） |
| 通知 | macOS `osascript` |

`requirements.txt` 中把 `scipy`、`pillow` 显式写出，避免将来 open-rppg 或 matplotlib 变更依赖时缺失。

### 17.2 单进程性能预算（Apple Silicon）

眼动和 rPPG 现在要在同一个进程里跑：

| 负载 | 预估 | 说明 |
|------|------|------|
| MediaPipe Face Landmarker | 眼动 p95 < 25 ms（眼动文档目标） | 主线程 |
| BlazeFace | 每 5 帧一次 | rPPG 内部线程池 |
| FacePhys | 36×36 单帧，很轻 | rPPG 推理线程 |
| 融合窗口计算 | 每 5 s 一次，< 20 ms | HRV（heartpy）最重 |

| 指标 | 目标 |
|------|------|
| 眼动处理帧率 | ≥ 25 fps |
| rPPG 喂帧 | `filled / frames < 5%` |
| rPPG 延迟（`latency`） | < 1.5 s |
| 端到端 CPU | < 200%（2 核） |

线程争用风险：onnxruntime（rPPG）与 MediaPipe 的 XNNPACK 都会按核数开线程。F0 阶段先测；若互相拖慢，限制 onnxruntime 的线程数（`rppg.Model` 的 `face_detection_threads` 等属性可在构造后、进入上下文前修改）。

### 17.3 环境隐患（F0 处理）

- 当前 `.venv` 同时装了 `opencv-python` 与 `opencv-contrib-python`（README 已提示只保留一个）
- `cv2` 与 `av`（PyAV）各自打包了 `libavdevice`，启动时 objc 报 "Class AVFFrameReceiver is implemented in both"，可能导致偶发崩溃。现在单独运行眼动或 rPPG 时都会加载两者，融合后同一进程长时间运行，风险更高。F0 先长时间（≥ 1 h）稳定性测试；若出现崩溃，实时路径只用 `cv2` 取帧，`av` 只在离线路径（`process_video`）中延迟导入

---

## 18. 测试与验证

### 18.1 单元测试（无需摄像头）

| 模块 | 用例 |
|------|------|
| `intervals` | 并、交、膨胀、覆盖率；空集与边界 |
| `artifacts` | 合成眨眼事件 / 姿态阶跃 / 亮度阶跃 → 期望区间 |
| `gated_hr` | 合成 72 bpm 正弦 BVP + 在掩蔽区间注入大幅噪声 → 门控后误差 < 1 bpm，未门控误差明显更大；覆盖率 < 0.7 时 stale |
| `gated_hr` HRV | 合成已知 RR 序列 → RMSSD 正确；与掩码相交的间期被剔除 |
| `timeline` | 两路不同采样率输入后按时间切片；rPPG 时间换算 |
| `windows` | 覆盖率不足时特征置空 |
| `baseline` | 稳健 z 分数；分桶回退 |
| `states.fatigue` | 合成"PERCLOS 逐渐上升"序列 → 等级从 normal 到 marked；缺特征时权重重归一化 |
| `aoi.grid` | 给定屏幕尺寸、视距、误差 → 期望网格 |
| `aoi.fixations` | 合成注视 + 噪声 + 眨眼 → I-DT 段数与时长 |
| `reading.sweeps` | 合成锯齿形 x 序列 → 换行次数 |
| `reading.tracker` | 合成有偏、有噪声的 y 序列 → Viterbi 恢复真实段落序列 |
| `interact.dwell` | 光标轨迹 → 触发时刻；眨眼冻结；冷却 |
| `liveness.checks` | 追随正弦目标的合成信号通过；静止信号不通过 |

### 18.2 实测验证汇总

| 能力 | 章节 | 关键通过标准 |
|------|------|--------------|
| F0 单进程 | §17.2 | 眼动 ≥ 25 fps，rPPG 填充率 < 5%，1 h 无崩溃 |
| 校准 | §5.4 | 验证误差中位数 ≤ 5° |
| A1 | §6.7 | 伪影场景 HR 平均绝对误差下降 ≥ 15%，静止场景覆盖率损失 ≤ 10 个百分点 |
| A2 | §7.5 | 困倦 vs 清醒会话显著差异；KSS 相关 ≥ 0.4 |
| A3 | §8.5 | 距离误差 ≤ 10%；看屏幕判定 ≥ 90% |
| A4 | §9.6 | 留一会话 AUC ≥ 0.7 |
| A5 | §10.6 | 已知目标 AOI 一致率 ≥ 90% |
| A6 | §11.7 | 换行扫视检出 ≥ 80%；段落重叠率 ≥ 85% |
| A7 | §12.5 | 选择正确率 ≥ 90%；误触发 ≤ 1 次 / 2 min |
| A8 | §13.4 | 真人 ≥ 95%；照片 0；回放 ≤ 5% |

实测数据与标注放在 `data/fusion/eval/`，结果写入本文附录 D，便于版本对比。

---

## 19. 隐私

沿用根目录 README 与眼动文档 §10 的约定，并针对新能力补充：

- **全部本机**：推理、存储都在本机，无网络调用
- **状态推断属于高度敏感数据**：疲劳、负荷、走神、阅读行为可以反映健康状况与工作表现。导出到设备外之前，需要数据主体明确、知情、可撤销的同意；任何情况下都不应用于对他人的考核或监控
- **常驻助手（A3）**：摄像头指示灯会持续亮起，这是预期行为，不尝试绕过；启动时打印数据保存位置与保留期限；默认只存 1 分钟粒度汇总，保留 30 天
- **热力图（A5）**：只处理用户主动提供的刺激图，不截取桌面
- **活体检测（A8）**：默认只写判定结果，不写逐帧数据
- **不保存视频**为所有脚本的默认值；`--save-video` 需显式开启

---

## 20. 里程碑

| 阶段 | 交付 | 验收 |
|------|------|------|
| **F0 基础** | `CaptureHub`、`RppgStream`、`Timeline`、`intervals`；`eye/` 增量字段（§5.1–5.3）；校准改进 C1–C5 与一点漂移校正；`fusion_realtime.py` 仅显示眼动 + 未门控 HR | §17.2 性能达标；校准验证误差 ≤ 5°；环境隐患（§17.3）处理完毕 |
| **F1 门控** | `motion`、`artifacts`、`gated_hr`；`eval_gating.py`；`regate_bp_sessions.py` 与 `bp_features_v2` | §6.7 协议跑完；按结果确定规则开关与扩展量 |
| **F2 状态框架 + 疲劳 + 用眼健康** | `windows`、`baseline`、`labels`、`states/fatigue`；`eye_health.py` | §7.5、§8.5 |
| **F3 负荷** | `states/load`、`task_protocol.py` | §9.6 |
| **F4 屏幕分析** | `apps/aoi`、`apps/reading`、`apps/ui/text` | §10.6、§11.7 |
| **F5 交互与活体** | `apps/interact`、`apps/liveness` | §12.5、§13.4 |

顺序理由：

- F0 是所有后续工作的前提：没有共享摄像头就无法融合，没有达标的校准就无法做屏幕类应用
- F1 优先，因为它直接改善已有能力，而且 A2/A4/A8 都要用门控后的生理信号
- F2 的 A3 只依赖眼动，可以和 F1 并行
- 状态模型的第二阶段（个人模型）不单独设里程碑：标签在 F2、F3 中持续积累，达到 §7.3、§9.5 的数据量后再训练
- F4、F5 之间相互独立，可以按兴趣调换顺序

---

## 21. 风险与决策

### 21.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| 校准无法稳定达到 5° | A5–A7 只能用很粗的网格 | §5.4 改进；§2.2 自动降级网格；A6 主要依赖不需要校准的换行扫视 |
| 门控收益不显著 | A1 价值下降 | 消融实验决定规则；收益不足时保留为质量指标（§6.7） |
| 单进程性能不足 | 眼动掉帧或 rPPG 落后 | 线程数限制；眼动降到 960 px 输入（已有）；必要时眼动每 2 帧处理 1 帧 |
| `cv2` 与 `av` 的 `libavdevice` 冲突 | 长时间运行偶发崩溃 | §17.3 |
| BP 采集视频为 `mp4v`（含帧间预测） | rPPG 信号受损，影响 BP 特征 | 建议 `collect_bp_session.py` 改用 MJPG 或全关键帧编码（不在本文范围内实现，列为相关改进） |
| 生理指标方向因人而异 | 规则指数误判 | 第一阶段不把 HR/HRV 计入疲劳指数；第二阶段个人模型学习方向 |
| 个人模型标签不足 | 第二阶段无法启用 | 规则指数长期可用；任务范式与 KSS 提示降低采集成本 |
| 屏幕亮度干扰瞳孔 | A4 负荷误判 | 亮度回归校正；瞳孔权重低；任务界面中灰背景 |
| 自动曝光跳变 | BVP 瞬态伪影 | `exposure` 门控规则 |
| 常驻助手耗电 | 用户关掉不用 | §8.3 占空比 |
| 状态数据被滥用 | 隐私与伦理问题 | §19；文档与输出中反复声明非诊断、仅自我觉察 |

### 21.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| 融合方式 | 单进程共享摄像头 + 统一时间轴 | 两个进程无法同时占用摄像头，也无法对齐 |
| 门控位置 | 输出端掩蔽（方案 A） | FacePhys 是递归模型，输入端屏蔽会扰动状态 |
| 掩码表示 | 时间区间而不是帧索引 | 两路采样率不同 |
| HRV 掩蔽 | 只剔除、不插值 | 插值会伪造心搏间期 |
| 状态维度 | A4 用投入度与负荷两个维度 | 单一"专注分"混淆不同状态 |
| 状态权重 | 第一阶段暂定、透明；第二阶段由个人数据拟合 | 回应眼动文档 §12.3 第 2 条"避免拍脑袋权重" |
| 区域级注视聚类 | I-DT | 30 fps 下速度判据噪声大 |
| 热力图模式 | 只做刺激图模式 | 不截取桌面，无需屏幕录制权限 |
| 中文渲染 | Pillow | `cv2.putText` 不支持中文，不引入 GUI 框架 |
| 新依赖 | 不新增 | 所需功能已在现有依赖中 |

### 21.3 待定

1. A1 的扩展量与规则开关，等 §6.7 实验结果
2. A2 第二阶段是否需要按时段分别建模（取决于数据量）
3. A3 是否做成菜单栏应用（需要 `rumps` 等新依赖），目前为终端常驻进程
4. A6 是否支持竖排或从右到左文本
5. 是否支持外接显示器（与眼动文档 §12.3 第 1 条同一问题）

---

## 附录 A. 特征字典（`fusion_features_v1`）

| 特征 | 窗口 | 来源 | 单位 | 用于 |
|------|------|------|------|------|
| `hr_gated` | w10 | §6.4 | bpm | A2、A4、A8 |
| `sqi_gated` | w10 | §6.4 | [0,1] | 质量 |
| `gated_coverage` | w10 | §6.4 | [0,1] | 质量 |
| `rmssd` / `sdnn` | w60 | §6.5 | ms | A2、A4 |
| `perclos` | w60 | 眼动 | [0,1] | A2 |
| `blink_rate` | w60 | 眼动 | 次/分 | A2、A3、A4 |
| `blink_dur_mean` / `blink_dur_p90` | w60 | §5.2 | s | A2 |
| `opening_s_mean` | w60 | §5.2 | s | A2 |
| `partial_blink_ratio` | w60 | §5.2 | [0,1] | A3 |
| `long_closure_rate` | w60 | 眼动 | 次/分 | A2 |
| `yawn_rate` | w300 | §5.1 `mar` | 次/5 分 | A2 |
| `nod_rate` | w300 | 头姿 | 次/5 分 | A2 |
| `gaze_offscreen_ratio` | w30 | §8.2 | [0,1] | A2、A3、A4 |
| `gaze_bcea` | w30 | §9.1 | cm² 或 iris² | A4 |
| `direction_switch_rate` | w30 | 眼动方向 | 次/分 | A4 |
| `head_speed_mean` | w30 | §6.3 \(\omega\) | °/s | A4 |
| `head_pitch_mean` | w60 | 头姿 | ° | A2 |
| `distance_cm` | w30 | §5.3 | cm | A3 |
| `pupil_resid` | w30 | §9.2 | 相对值 | A4（实验性） |
| `fixation_dur_mean` | w30 | 眼动事件 | s | A4（实验性） |
| `blink_dur_slope` / `hr_slope` | w300 | 线性拟合 | 每分钟变化量 | A2 |

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| BVP | 血容量脉搏波，rPPG 输出的脉搏波形 |
| SQI | 信号质量指数，`open-rppg` 用自相关峰值计算 |
| 覆盖率 | 窗口内未被掩蔽的时间占比 |
| RMSSD | 相邻心搏间期差值的均方根，反映副交感活动 |
| Lomb–Scargle | 适用于不等间隔采样的周期图方法 |
| KSS | Karolinska 困倦量表，1–9 分 |
| NASA-TLX | 主观工作负荷量表；本文用 6 维平均的简化版 |
| n-back | 工作记忆任务，n 越大负荷越高 |
| AOI | 兴趣区 |
| TTFF | 首次注视时间 |
| BCEA | 二元正态等高椭圆面积，衡量注视分散度 |
| I-DT | 按离散度阈值划分注视的算法 |
| 换行扫视 | 阅读时从一行末尾跳到下一行开头的大幅扫视 |
| Midas touch | 注视交互中"看到哪里就误触发哪里"的问题 |
| MAR | 嘴部纵横比 |
| 事件相关平均 | 以事件发生时刻对齐、多次叠加平均，用来估计事件引起的平均响应 |

## 附录 C. 与现有代码的对照

| 现有 | 本文 |
|------|------|
| `scripts/realtime_webcam.py`（`video_capture` 自己开摄像头） | `fusion/capture.py` + `fusion/rppg_stream.py`（外部喂帧） |
| `scripts/eye_realtime.py` 的最新帧缓冲 | `CaptureHub.latest_for_eye` |
| `rppg.Model.hr()` | `fusion/gated_hr.py`（复用 `get_hr`、`SQI`、heartpy） |
| `bp/features.py` v1 | `extract_features_from_bvp(..., mask)` → `bp_features_v2` |
| `bp/model.py` 岭回归 | `states/fatigue.py` 第二阶段个人模型 |
| `eye/paths.py` | `fusion/paths.py` |
| `eye/calibration.py` `GazeModel` | 新增 `recenter`、`canthal_px_ref` |
| `eye/blink.py` 计数 | 新增 `BlinkEvent` 列表 |

## 附录 D. 实测结果

（各里程碑验收后填写）

## 附录 E. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿：A1–A8 八项能力；共享摄像头融合层；门控方案与验证协议；状态模型两阶段路线；屏幕类应用的精度约束与校准前置 |

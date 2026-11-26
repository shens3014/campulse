# 情绪识别（A9）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1，E0–E5 已按文档落地（见 `affect/` + `fusion/states/affect.py` + `scripts/affect_*.py`） |
| 前置文档 | [`eye_tracking_design.md`](eye_tracking_design.md)（眼动 v0.2）、[`eye_applications_design.md`](eye_applications_design.md)（融合层 A1–A8） |
| 范围 | 面部动作单元（AU）代理、表情事件、效价 × 唤醒两维情绪状态、个人校准与个人模型 |
| 运行形态 | 并入 `fusion_realtime.py` 的单进程实时管线 + 离线视频 |
| 性质 | 研究原型，不是医疗器械；输出为**个人、相对、非诊断**的自我觉察指标 |

> 全部推理在本机完成，不上传视频帧或派生特征。

阅读建议：先读 §1.4（科学前提），它决定了全文的取舍；只想知道“能做到什么程度”看 §2；要实现看 §3–§7；要验证看 §8 与 §12。

---

## 1. 背景与目标

### 1.1 现状

| 已有能力 | 与情绪识别的关系 |
|----------|------------------|
| MediaPipe Face Landmarker（`eye/landmarks.py`，478 点 + 变换矩阵） | 同一模型可直接输出 52 个 blendshape 表情系数，当前被关闭（`output_face_blendshapes=False`） |
| 头姿、质量门（`eye/head_pose.py`、`eye/quality.py`） | 表情特征同样需要姿态补偿和质量门控 |
| 眨眼状态机（`eye/blink.py`） | 眨眼会污染眼周 AU（眯眼、颊部上提），需要互相屏蔽 |
| `EyeExtras.mar` + 说话伪影规则（`fusion/artifacts.py`） | 说话会污染嘴部 AU，可以直接复用说话检测 |
| 门控 HR / RMSSD（A1）、负荷维度 L（A4） | 生理唤醒的来源 |
| 疲劳指数（A2） | 用于区分“低落”与“困倦” |
| 个人基线、窗口特征、标签采集（`fusion/baseline.py`、`windows.py`、`labels.py`） | 情绪状态层直接复用 |

环境中已有 `onnxruntime 1.31`（`open-rppg` 的依赖）与 `mediapipe 1.2.2`，因此**第一阶段不需要任何新模型文件或新依赖**。

### 1.2 目标

在一路普通 RGB 摄像头上，本机实时输出四层结果，从可靠到不可靠排列：

| 层 | 输出 | 时间尺度 | 说明 |
|----|------|----------|------|
| L1 面部动作 | 17 个 AU 代理强度 [0, 1] | 逐帧 | 描述“脸做了什么”，不涉及情绪推断 |
| L2 表情事件 | 微笑、皱眉、抿嘴等事件的起止、峰值、时长、对称性 | 0.3–10 s | 可人工标注验证 |
| L3 情绪状态 | 效价 V、唤醒 A 两个连续维度（个人 z 分数）+ 象限标签 + 置信度 | 每 5 s 刷新，窗口 30–60 s | 本文核心 |
| L4 原型表情 | “类似高兴 / 悲伤 / 惊讶 / 愤怒 / 厌恶 / 恐惧 / 轻蔑”的软分数 | 逐帧，窗口汇总 | 仅辅助显示，**不作为情绪结论** |

### 1.3 非目标

- 测谎、意图识别、“微表情”分析（30 fps + 关键点噪声下不可行，见 §2.2）
- 抑郁、焦虑、自闭症等任何临床筛查或诊断
- 对他人的情绪监控、考核、筛选（见 §13 的法规约束）
- 跨人通用的“情绪真值”；所有状态模型都是**个人模型**
- 多人场景；只处理画面中一张脸（与 `num_faces=1` 一致）
- 语音情绪；本设计不使用麦克风

### 1.4 科学前提与设计原则

**前提一：表情 ≠ 情绪。** 面部动作与内在情绪之间是多对多、强依赖情境的关系（Barrett et al., 2019, *Psychological Science in the Public Interest*）。皱眉可能是愤怒，也可能是专注或看不清屏幕；独处时人很少做出表情（观众效应）。因此：

- L1/L2 只陈述面部动作事实；L3 才做状态推断，并且必须结合生理与情境
- 输出文字统一使用“表情显示 / 状态倾向”，不使用“你很愤怒”这类断言

**前提二：离散类别不如维度可靠。** 效价（愉悦—不愉悦）与唤醒（平静—激活）两个维度在个人内比较时更稳定，也更容易用自评量表（SAM）验证。离散类别降为 L4 辅助信息。

**前提三：两个维度的信息来源不同。**

| 维度 | 可靠来源 | 不可靠来源 |
|------|----------|------------|
| 效价 V | 面部表情（尤其微笑与眉区） | 生理信号（心率升高可以是兴奋也可以是恐惧） |
| 唤醒 A | 生理信号（HR、HRV）、面部活动总量、头动 | 单帧表情 |

**设计原则**（沿用融合文档 §1.4，并补充）：

1. **AU 优先，情绪其次**：所有上层推断都以可解释的 AU 代理为中间表示，不直接从像素到“情绪标签”。
2. **个人中性脸**：每个人的静息脸不同（天生眉低、嘴角下垂），所有 AU 强度都相对个人中性脸归一化。
3. **情境修正**：同一 AU 在不同情境下含义不同（§7.3），状态层必须读取任务分段、投入度 E、疲劳等级。
4. **失败可见**：说话、侧脸、遮挡时降低置信度或输出 `unknown`，而不是输出错误情绪。
5. **透明规则先行，个人模型替换**：第一阶段权重标为“暂定”；收集 SAM 标签后用个人岭回归替换（与 `bp/`、A2、A4 同一路线）。
6. **纯函数核心 + 薄 I/O 层**：`affect/` 算法模块只吃数组和 dataclass，便于用合成 blendshape 序列测试。

---

## 2. 能力范围与精度预期

### 2.1 依赖矩阵

| 层 | blendshapes | rPPG | 屏幕校准 | 个人校准（§5） | 自评标签 | 成熟度 |
|----|-------------|------|----------|----------------|----------|--------|
| L1 AU 代理 | 必需 | 否 | 否 | 推荐 | 否 | 可用 |
| L2 表情事件 | 必需 | 否 | 否 | 推荐 | 否 | 可用 |
| L3 效价 V | 必需 | 否 | 否 | 推荐 | 第二阶段需要 SAM | 实验性 |
| L3 唤醒 A | 可选 | **必需** | 否 | 否 | 第二阶段需要 SAM | 实验性（与 A4 的 L 同源） |
| L4 原型表情 | 必需 | 否 | 否 | 推荐 | 否 | 辅助显示 |
| L4 学习分类器（可选，§4.9） | 否（用人脸裁剪图） | 否 | 否 | 否 | 否 | 实验性 |

### 2.2 精度预期

| 能力 | 预期表现（正常光照、正脸、50–60 cm） | 主要限制 |
|------|--------------------------------------|----------|
| 微笑（AU12）检测 | 事件级 F1 ≥ 0.85 | 说话时嘴角运动；单侧微笑 |
| 眉区 AU（AU1/2/4） | 摆拍下目标 AU 进入强度前二 ≥ 90% | 刘海遮挡、粗框眼镜；AU4 与看不清屏幕时的眯眼混淆 |
| 下半脸负性 AU（AU9/10/15/17/23/24） | 摆拍可分；自然场景信号弱、稀疏 | blendshape 对这些动作灵敏度低；说话污染 |
| 效价 V | 个人内“愉悦视频 vs 悲伤视频”段 AUC ≥ 0.75 | 独处时表情稀少；负性情绪的面部表达弱于正性 |
| 唤醒 A | 个人内“静息 vs 压力任务”段 AUC ≥ 0.7 | 与 A4 相同：HRV 需要 ≥ 60 s；运动与说话会压低覆盖率 |
| 微表情 | **不支持** | 微表情持续 1/25–1/5 s，30 fps 下只有 1–6 帧，且幅度低于 blendshape 噪声 |

**为什么不追求“七类情绪准确率”**：公开数据集上的高准确率大多来自摆拍或网络图片（AffectNet、FER2013），换到真实桌面场景、自发表情、单一被试时会大幅下降。本文的验收全部采用**个人内、诱发范式下的区分能力**，并在 §12 给出具体协议。

### 2.3 输入条件

在眼动文档 §2 的输入条件基础上增加：

| 项 | 要求 |
|----|------|
| 头姿 | 表情计算要求 \|yaw\| ≤ 20°、\|pitch\| ≤ 20°（比眼动的 30° / 25° 更严，blendshape 在侧脸时偏差明显） |
| 人脸尺寸 | 瞳距 ≥ 60 px（下半脸细节需要分辨率） |
| 遮挡 | 手托腮、口罩、吃东西会使嘴部 AU 失效；由 §4.2 的异常检测降级 |

---

## 3. 总体架构

### 3.1 代码布局

```text
eye/                        # 增量修改（§3.4）
  landmarks.py              # 打开 output_face_blendshapes；LandmarkFrame 增加 blendshapes
  types.py                  # LandmarkFrame.blendshapes: ndarray (52,) | None
  tracker.py                # 暴露 last_landmarks，供 affect 复用，避免二次推理

affect/                     # 新包：帧级表情特征
  __init__.py
  types.py                  # AUFrame、ExpressionEvent、AffectFrame、NeutralModel
  config.py                 # AffectConfig（集中参数）
  paths.py                  # data/affect、models/affect 目录约定，对齐 eye/paths.py
  au_map.py                 # blendshape → AU 代理映射表（§4.3）
  neutral.py                # 个人中性脸 + 姿态回归（§4.4–4.5）
  expression.py             # 单帧：质量门、区域屏蔽、激活度、原型分数
  events.py                 # 表情事件（起始 / 峰值 / 结束）状态机（§4.7）
  classifier.py             # 可选 ONNX 分类器（§4.9），默认关闭
  tracker.py                # AffectTracker：按顺序串联上述模块
  summary.py                # 会话汇总

fusion/                     # 增量修改
  timeline.py               # 增加 affect 环形缓冲
  windows.py                # 增加情绪窗口特征（附录 A）
  config.py                 # FusionConfig.affect 子配置
  states/affect.py          # 效价 × 唤醒状态模型（§7）

scripts/
  affect_calibrate.py       # 个人校准：中性脸 + 摆拍（§5）
  affect_protocol.py        # 情绪诱发范式 + SAM 自评（§8）
  analyze_affect_video.py   # 离线：视频 → AU / 事件 / 状态
  fusion_realtime.py        # 增加 --affect 开关与情绪面板

tests/affect/               # 合成 blendshape 序列驱动的单元测试
```

包依赖方向：`apps/` → `fusion/` → `affect/` → `eye/`。`affect/` 不依赖 `fusion/`；`eye/` 不依赖 `affect/`。

### 3.2 运行时数据流

```mermaid
flowchart TD
  hub[CaptureHub]
  eyeT[EyeTracker_process]
  lm[LandmarkFrame_with_blendshapes]
  eyeS[FrameEyeState]
  affT[AffectTracker_process]
  qc[affect_quality_and_region_mask]
  neu[NeutralModel_pose_correction]
  au[AU_activation]
  evt[expression_events]
  proto[prototype_scores]
  cls[optional_ONNX_classifier]
  afr[AffectFrame]
  tl[Timeline]
  win[WindowFeatureEngine]
  base[PersonalBaseline]
  st[AffectStateModel]
  ctx[context_A2_fatigue_A4_E_task_segment]
  ui[Panel_storage]

  hub --> eyeT
  eyeT --> lm
  eyeT --> eyeS
  lm --> affT
  eyeS --> affT
  affT --> qc
  qc --> neu
  neu --> au
  au --> evt
  au --> proto
  hub -.->|5Hz_face_crop| cls
  au --> afr
  evt --> afr
  proto --> afr
  cls -.-> afr
  afr --> tl
  eyeS --> tl
  tl --> win
  win --> base
  base --> st
  win --> st
  ctx --> st
  st --> ui
  afr --> ui
```

关键约束：

- **Face Landmarker 只跑一次**。blendshape 是同一次推理的附加输出，`AffectTracker` 从 `EyeTracker.last_landmarks` 取，不再调用 MediaPipe。
- `AffectTracker` 需要 `FrameEyeState`（头姿、质量、眨眼相位）与 `EyeExtras.mar`（说话检测），因此在 `EyeTracker.process` 之后执行。
- 无效帧同样产出 `AffectFrame`（字段为 `None`），保持时间序列连续。

### 3.3 核心接口

```python
class AffectTracker:
    def __init__(self, config: AffectConfig, neutral: NeutralModel | None = None,
                 classifier: ExpressionClassifier | None = None): ...
    def process(self, lm: LandmarkFrame, eye: FrameEyeState, t: float,
                frame_rgb: np.ndarray | None = None) -> AffectFrame: ...
    def summary(self) -> dict: ...
    def reset(self) -> None: ...

class NeutralModel:
    def activation(self, au_raw: np.ndarray, yaw: float, pitch: float) -> np.ndarray: ...
    def update_online(self, au_raw: np.ndarray, yaw: float, pitch: float, t: float) -> None: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "NeutralModel": ...

class AffectStateModel:  # 实现融合文档 §3.4 的 StateModel 协议
    def estimate(self, feats: WindowFeatures, baseline: PersonalBaseline, *,
                 context: AffectContext, hour: int | None = None) -> AffectEstimate: ...
```

`frame_rgb` 只在启用可选分类器时需要；默认路径只处理关键点与 blendshape。

### 3.4 对 `eye/` 的增量修改

| 文件 | 修改 | 兼容性 |
|------|------|--------|
| `eye/landmarks.py` | `output_face_blendshapes=True`；按 `category_name` 把 52 个分数排成固定顺序的 `ndarray (52,)`；名称表作为模块常量 `BLENDSHAPE_NAMES` | 关闭时 `blendshapes=None`，眼动管线行为不变 |
| `eye/types.py` | `LandmarkFrame.blendshapes: np.ndarray \| None = None` | 默认值保证旧调用方不受影响 |
| `eye/config.py` | `EyeConfig.output_blendshapes: bool = False` | 默认关闭，眼动单独运行时零开销 |
| `eye/tracker.py` | `process` 内把局部变量 `lm` 存为 `self.last_landmarks` | 只读属性 |

按名称而不是按下标取 blendshape：MediaPipe 版本升级时类别顺序可能变化，名称更稳定。

---

## 4. 帧级处理（`affect/`）

### 4.1 公共类型（`affect/types.py`）

```text
AUFrame
  raw: ndarray (17,) | None           # 映射后的原始 AU 代理值（未归一化）
  act: ndarray (17,) | None           # 相对个人中性脸的激活度 [0, 1]
  region_valid: {upper: bool, lower: bool}
  smile_asym: float | None            # (右 - 左) / (右 + 左)，[-1, 1]

ExpressionEvent
  kind: smile | duchenne_smile | frown | brow_raise | lip_press | nose_wrinkle | sad_brow
  t_start, t_apex, t_end: float
  peak: float                         # 峰值激活度
  asym: float | None
  speech_overlap: float               # 与说话区间的重叠比例

AffectFrame
  t, frame_idx
  valid: bool
  reasons: list[str]                  # pose_extreme / face_too_small / speech / occlusion_suspect / ...
  au: AUFrame
  expr_valence: float | None          # 单帧表情效价 [-1, 1]（§4.8）
  facial_activity: float | None       # 面部活动量（§4.8）
  proto: dict[str, float] | None      # L4 原型分数
  cls: dict | None                    # 可选分类器输出
  event_completed: ExpressionEvent | None
```

### 4.2 质量门与区域屏蔽

在眼动质量门（`FrameEyeState.quality`）之上追加表情专用条件。表情把脸分成**上半脸**（眉、眼周）与**下半脸**（鼻、嘴、下巴）两个区域，可以单独失效。

| 条件 | 标签 | 影响 | 判定（默认） |
|------|------|------|--------------|
| 眼动质量无效 | `eye_invalid` | 全脸失效 | `eye.quality.valid == False` |
| 头姿过大 | `pose_extreme` | 全脸失效 | \|yaw\| > 20° 或 \|pitch\| > 20° |
| 人脸过小 | `face_too_small` | 下半脸失效 | 瞳距 < 60 px |
| 说话 | `speech` | 下半脸失效 | 复用 A1 规则：`mar` 的 1 s 滑动标准差 > 0.05，前后各扩展 0.2 s |
| 眨眼 | `blink` | 眼周 AU（AU6、AU7、AU5）失效 | `eye.blink.phase != "open"`，前后各扩展 0.1 s |
| 疑似遮挡 | `occlusion_suspect` | 下半脸失效 | 下半脸关键点帧间抖动（相对瞳距归一化）超过会话 99 分位，或嘴部 blendshape 总和突变 > 0.6 且 MAR 不变 |
| 打哈欠 | `yawn` | 下半脸失效 | 复用 A2：`mar > 0.6` 持续 ≥ 1.5 s |

`valid = 上半脸或下半脸至少一个区域有效`。统计口径：各 AU 的窗口统计只在其所属区域有效的帧上计算。

**为什么说话只屏蔽下半脸而不是整帧**：说话时眉毛运动大多是语言伴随动作，但微笑、皱眉仍然能被看到；整帧丢弃会让“边聊边笑”这类最常见的正性场景完全失明。上半脸在说话时保留，但窗口特征会记录说话占比，供状态层降低置信度。

### 4.3 AU 代理映射（`au_map.py`）

MediaPipe 的 52 个 blendshape 来自 ARKit 命名体系，不是经过 FACS 认证的 AU 检测器，但多数可以一一或近似对应。本文称其为 **AU 代理**，并在输出中保留 `proxy` 字样。

| AU | FACS 名称 | blendshape 组合 | 区域 | 主要用途 |
|----|-----------|-----------------|------|----------|
| AU1 | 内侧眉上扬 | `browInnerUp` | 上 | 悲伤、惊讶、担忧 |
| AU2 | 外侧眉上扬 | mean(`browOuterUpLeft`, `browOuterUpRight`) | 上 | 惊讶 |
| AU4 | 皱眉（眉下压） | mean(`browDownLeft`, `browDownRight`) | 上 | 负性情绪 **或** 专注（§7.3） |
| AU5 | 上睑提升 | mean(`eyeWideLeft`, `eyeWideRight`) | 上（眼周） | 惊讶、恐惧 |
| AU6 | 颊部上提 | mean(`cheekSquintLeft`, `cheekSquintRight`) | 上（眼周） | 真笑（Duchenne） |
| AU7 | 眼睑收紧 | mean(`eyeSquintLeft`, `eyeSquintRight`) | 上（眼周） | 愤怒、专注、眯眼看 |
| AU9 | 皱鼻 | mean(`noseSneerLeft`, `noseSneerRight`) | 下 | 厌恶 |
| AU10 | 上唇上提 | mean(`mouthUpperUpLeft`, `mouthUpperUpRight`) | 下 | 厌恶 |
| AU12 | 嘴角上扬 | mean(`mouthSmileLeft`, `mouthSmileRight`) | 下 | 微笑 |
| AU14 | 酒窝（嘴角收紧） | mean(`mouthDimpleLeft`, `mouthDimpleRight`) | 下 | 轻蔑（单侧时） |
| AU15 | 嘴角下拉 | mean(`mouthFrownLeft`, `mouthFrownRight`) | 下 | 悲伤 |
| AU17 | 下巴上抬 | `mouthShrugLower` | 下 | 悲伤、怀疑 |
| AU20 | 嘴唇横向拉伸 | mean(`mouthStretchLeft`, `mouthStretchRight`) | 下 | 恐惧 |
| AU23/24 | 嘴唇收紧 / 抿嘴 | mean(`mouthPressLeft`, `mouthPressRight`) | 下 | 克制、愤怒、紧张 |
| AU25/26 | 张嘴 / 下颌下降 | `jawOpen` | 下 | 惊讶；也用于说话判定的交叉验证 |
| AU28 | 唇内卷 | mean(`mouthRollLower`, `mouthRollUpper`) | 下 | 紧张 |
| AU43 | 闭眼 | mean(`eyeBlinkLeft`, `eyeBlinkRight`) | 上 | 仅用于和眼动 openness 交叉校验，不进入情绪计算 |

共 17 维（AU23/24、AU25/26 合并）。左右分开的 blendshape 另保留左右值，用于对称性计算：

\[
\mathrm{asym} = \frac{s_R - s_L}{s_R + s_L + \epsilon}
\]

实现时以 MediaPipe 官方 `category_name` 核对名称；映射表作为常量写在 `au_map.py`，版本号 `au_proxy_v1` 写入 `meta.json`。

### 4.4 头姿校正

blendshape 在头部转动时会产生系统偏差（例如低头时 `browDown` 偏高、抬头时 `jawOpen` 偏高）。处理方式与眨眼的低头校正（眼动文档 §4.6）一致：

\[
\hat{x}_k = x_k - (b_{k,1} \cdot \mathrm{yaw} + b_{k,2} \cdot \mathrm{pitch} + b_{k,3} \cdot \lvert \mathrm{yaw} \rvert)
\]

- 系数 \(b_k\) 在个人校准的“中性脸 + 缓慢转头”段（§5.2 第 2 步）拟合，岭回归，`alpha = 1.0`
- 没有校准文件时，在会话前 `neutral_fit_s`（默认 60 s）中**低表情帧**（所有 AU 原始值都低于各自会话 50 分位）上在线拟合
- \(\lvert\mathrm{yaw}\rvert\) 项吸收左右对称的透视收缩；roll 由 MediaPipe 的人脸对齐基本消除，不进入模型

### 4.5 个人中性脸归一化（`neutral.py`）

每个人的静息脸不同：有人眉毛天生低（`browDown` 静息值高），有人嘴角天生下垂（`mouthFrown` 静息值高）。不做归一化会把长相当成情绪。

\[
\mathrm{act}_k = \mathrm{clip}\left(\frac{\hat{x}_k - n_k}{m_k - n_k + \epsilon}, 0, 1\right)
\]

| 量 | 含义 | 来源（按优先级） |
|----|------|------------------|
| \(n_k\) 中性值 | 静息时的 AU 代理值 | ① 个人校准中性段中位数；② 会话前 60 s 的 20 分位；③ 之后在线更新（见下） |
| \(m_k\) 满量程 | 该人做到明显表情时的值 | ① 个人校准摆拍段的 95 分位；② 无校准时取 \(n_k + 0.5\)（暂定，依据 blendshape 典型动态范围） |

**在线漂移跟踪**：光照、坐姿变化会让中性值缓慢漂移。在**下半脸与上半脸都有效、且无说话、无表情事件**的帧上，用长窗口（300 s）20 分位以极慢速率更新 \(n_k\)：

\[
n_k \leftarrow (1 - \beta)\, n_k + \beta \cdot q_{20}(\hat{x}_k), \quad \beta = 0.01 \text{（每 5 s 一次）}
\]

更新幅度限制在校准值 ±0.1 以内，避免长时间持续的表情（例如整段都在笑）被“学”成中性。

**为什么用 20 分位而不是中位数**：人在桌面前大部分时间是中性脸，但有一部分时间带轻微表情；低分位更接近真正的静息状态，又比最小值稳健。

### 4.6 眨眼与眼周 AU 的耦合

眨眼时 `cheekSquint`、`eyeSquint` 会被一起带高，导致每次眨眼都像一次“真笑”或“眯眼”。处理：

1. 眨眼相位非 `open` 时，AU5/6/7 置为 `None`，前后各扩展 0.1 s
2. Duchenne 判定（§4.7）要求 AU6 在微笑事件期间持续 ≥ 0.3 s，单次眨眼的 0.1–0.3 s 不足以满足
3. AU43 与眼动 `openness` 相关性在会话汇总中报告（应 < -0.7）；相关性异常低时提示“blendshape 与关键点不一致，检查光照或眼镜”

### 4.7 平滑与表情事件（`events.py`）

**平滑**：显示用 One Euro Filter（复用 `eye/filters.py`，`min_cutoff=1.5`、`beta=0.05`）；事件检测与窗口统计使用**未平滑**的激活度，与眼动文档“事件用原始信号”的约束一致。

**事件状态机**（每种事件独立一个实例）：

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Onset: score above on_th
  Onset --> Idle: falls below off_th within min_s
  Onset --> Active: lasts min_s
  Active --> Active: track apex
  Active --> Idle: score below off_th, emit event
  Active --> Idle: exceeds max_s, emit event with sustained flag
```

| 事件 | 分数 | `on_th` / `off_th` | `min_s` | `max_s` | 附加条件 |
|------|------|--------------------|---------|---------|----------|
| `smile` | AU12 | 0.35 / 0.20 | 0.30 | 30 | — |
| `duchenne_smile` | min(AU6, AU12) | 0.30 / 0.18 | 0.30 | 30 | 是 `smile` 的子类型；AU6 有效帧占比 ≥ 60% |
| `frown` | AU4 | 0.40 / 0.25 | 0.50 | 60 | 记录同期 AU7、AU15、AU9 均值，供 §7.3 判定含义 |
| `brow_raise` | min(AU1, AU2) | 0.40 / 0.25 | 0.20 | 5 | 同期 AU5、AU26 均值（惊讶证据） |
| `sad_brow` | AU1 − 0.5·AU2，且 AU4 > 0.15 | 0.30 / 0.18 | 0.50 | 60 | “八字眉”：内眉上扬 + 皱眉，悲伤的特异性线索 |
| `lip_press` | AU23/24 | 0.40 / 0.25 | 0.50 | 30 | — |
| `nose_wrinkle` | max(AU9, AU10) | 0.35 / 0.20 | 0.20 | 5 | 厌恶线索 |

- 事件区间与说话区间的重叠比例写入 `speech_overlap`；下半脸事件在重叠 > 50% 时标记 `low_confidence`
- 区域失效（例如眨眼、侧脸）短于 0.3 s 时保持当前状态不中断；超过则强制结束当前事件

**为什么阈值要滞回**：AU 代理在阈值附近帧间抖动约 ±0.05，单阈值会把一次微笑切成多段。

### 4.8 帧级派生量

**单帧表情效价**（L3 的输入之一，不直接展示）：

\[
P = \mathrm{AU12} + 0.5\cdot\min(\mathrm{AU6}, \mathrm{AU12})
\]
\[
N = w_4\cdot\mathrm{AU4} + \mathrm{AU15} + \mathrm{sad\_brow} + 0.7\cdot\max(\mathrm{AU9}, \mathrm{AU10}) + 0.5\cdot\mathrm{AU20} + 0.3\cdot\mathrm{AU23/24}
\]
\[
\mathrm{expr\_valence} = \tanh(P - N)
\]

- \(w_4\) 是情境权重，默认 1.0，由 §7.3 在窗口层下调；帧级计算时先按 1.0 记，同时单独保存 AU4，窗口层可重算
- 下半脸无效时，\(P\)、\(N\) 只用上半脸项（AU6、AU4、sad_brow），并在帧上标记 `upper_only`
- 权重为第一阶段暂定值

**面部活动量**（唤醒的辅助证据）：激活度向量的帧间变化能量，

\[
\mathrm{facial\_activity}_t = \frac{1}{\Delta t}\left\lVert \mathrm{act}_t - \mathrm{act}_{t-1} \right\rVert_1
\]

只在两帧同一区域都有效时计算；说话段的下半脸不计入（否则说话会被当成高唤醒）。

**L4 原型分数**：参考 EMFACS 的典型 AU 组合，取组合内 AU 激活度的几何平均（任一缺失则该原型为 `None`）：

| 原型 | AU 组合 | 备注 |
|------|---------|------|
| 高兴 | 6 + 12 | — |
| 悲伤 | 1 + 4 + 15 | 或 sad_brow + 15 |
| 惊讶 | 1 + 2 + 5 + 26 | — |
| 恐惧 | 1 + 2 + 4 + 5 + 20 | — |
| 愤怒 | 4 + 5 + 7 + 23/24 | AU4 + AU7 单独出现更常见于专注 |
| 厌恶 | 9 + 10（+ 15） | — |
| 轻蔑 | 单侧 12 + 14 | 要求 \|asym\| > 0.4 |

界面上只显示分数最高且 > 0.3 的原型，文字为“表情类似：高兴”。不参与 L3 计算。

### 4.9 可选：学习式表情分类器（`classifier.py`）

blendshape 路线的短板是下半脸负性 AU 灵敏度低。可选接入一个本地 ONNX 模型作为第二意见。

| 项 | 设计 |
|----|------|
| 默认 | 关闭；`--affect-classifier path.onnx` 启用 |
| 候选模型 | 在 AffectNet 上训练、输出 8 类 + 效价 / 唤醒的轻量模型（如 HSEmotion 的 EfficientNet-B0 系列）；**使用前核对模型与训练数据的许可证**，AffectNet 仅限非商业研究 |
| 运行时 | `onnxruntime`（已在环境中），CPU，线程数 1，避免与 rPPG、MediaPipe 争抢 |
| 输入 | 用 478 关键点做相似变换对齐（双眼中心 + 嘴中心），裁剪 224×224；从原图裁剪 |
| 频率 | 5 Hz（每 6 帧一次），结果在时间轴上前向保持 ≤ 0.4 s |
| 门控 | 与 §4.2 同一质量门；下半脸失效时不运行（分类器无法只看上半脸） |
| 输出使用 | 只写入 `AffectFrame.cls` 与窗口特征 `cls_valence_mean`；第一阶段不进入规则状态，第二阶段由个人模型决定其权重 |
| 模型文件 | `models/affect/` 下，不入库；`meta.json` 记录文件哈希 |

**为什么不作为主路径**：跨库泛化差、对个人静息脸没有归一化、可解释性弱；作为个人模型的一个候选特征，由数据决定它是否有用。

---

## 5. 个人校准（`scripts/affect_calibrate.py`）

### 5.1 目的

1. 测量个人中性值 \(n_k\) 与满量程 \(m_k\)（§4.5）
2. 拟合头姿校正系数（§4.4）
3. 检查 AU 映射在这个人身上是否“对得上”（例如让他抬眉，AU1/2 必须是最高的）

### 5.2 流程（约 3 分钟）

全屏中灰背景，Pillow 渲染中文提示（复用 `apps/ui/`），每步前 1 s 倒计时。

| 步 | 内容 | 时长 | 采样规则 |
|----|------|------|----------|
| 1 | 中性脸，自然看屏幕中央十字 | 30 s | 丢弃前 3 s |
| 2 | 中性脸，跟随缓慢移动的目标转头（左右 ±15°、上下 ±10°） | 20 s | 全部用于姿态回归 |
| 3 | 摆拍 9 个动作，随机顺序，每个 3 s × 2 轮，动作之间 3 s 中性恢复 | 约 110 s | 每次丢弃前 1 s |
| 4 | 中性脸复测 | 15 s | 与第 1 步比较，差异过大提示“表情未放松” |

第 3 步的 9 个动作与期望 AU：

| 提示 | 期望最高 AU |
|------|-------------|
| 轻轻微笑 | AU12 |
| 开怀大笑（露齿、眼睛眯起） | AU12、AU6 |
| 皱眉 | AU4 |
| 抬眉 | AU1、AU2 |
| 嘴角向下（难过的嘴） | AU15 |
| 皱鼻子 | AU9 |
| 抿紧嘴唇 | AU23/24 |
| 睁大眼睛 | AU5 |
| 张嘴 | AU25/26 |

### 5.3 接受条件与输出

- 每个动作的期望 AU 在该段激活度排名前二的比例 ≥ 2/2 轮；9 个动作中至少 7 个通过
- 未通过的 AU 在 `NeutralModel` 中标为 `unreliable`，状态层把它的权重置 0，而不是整体拒绝
- 中性复测与第 1 步每个 AU 的中位数差 < 0.08

模型文件 `models/affect/<subject_id>_neutral.json`：

```json
{
  "kind": "affect_neutral_v1",
  "subject_id": "self",
  "au_proxy": "au_proxy_v1",
  "au_names": ["AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23_24", "AU25_26", "AU28", "AU43"],
  "neutral": [],
  "full_scale": [],
  "pose_coef": [[0.0, 0.0, 0.0]],
  "unreliable": ["AU14"],
  "posed_rank_pass": {"AU12": 2, "AU4": 2, "AU9": 1},
  "pose_ref": {"yaw_mean": 0.0, "pitch_mean": 0.0},
  "mediapipe_version": "1.2.2",
  "landmarker_sha256": "",
  "trained_at": "2026-11-12T15:00:00Z"
}
```

原始样本保存到 `data/affect/subjects/<id>/calib_<UTC>/samples.npz`（只存 blendshape 与头姿，不存图像），便于换映射版本后重算。

**校准有效期**：建议每 2 周或换眼镜、换发型（刘海）、换摄像头后重做。`AffectTracker` 发现会话前 60 s 的中性 20 分位与校准值偏差 > 0.15 的 AU 超过 3 个时，提示“建议重新校准”。

---

## 6. 窗口特征（`fusion/windows.py` 增量）

沿用融合文档 §4.4 的多分辨率窗口与覆盖率规则（`coverage < 0.6` 置空）。新增特征见附录 A，要点：

| 特征族 | 窗口 | 计算 |
|--------|------|------|
| 表情效价 | w30 | `expr_valence` 有效帧均值、正 / 负部分各自的时间占比（\|值\| > 0.2） |
| 微笑 | w60 | 微笑次数 / 分、微笑时间占比、Duchenne 占比、平均峰值、平均不对称度 |
| 负性线索 | w60 | 皱眉时间占比（按 §7.3 拆成“专注型”和“负性型”）、sad_brow 时间占比、皱鼻次数、抿嘴时间占比 |
| 面部活动 | w30 | `facial_activity` 中位数；AU 激活度向量的总方差 |
| 表情可见度 | w30 | 下半脸有效占比、说话占比、上半脸有效占比 |
| 分类器（可选） | w30 | `cls_valence_mean`、`cls_arousal_mean` |

**为什么效价用 w30、微笑统计用 w60**：效价需要较快跟随（一段对话、一个视频片段的情绪变化在数十秒量级）；事件率需要更长窗口才稳定（微笑在独处时可能每分钟只有 0–3 次）。

---

## 7. 情绪状态层（`fusion/states/affect.py`）

### 7.1 唤醒 A

唤醒与 A4 的负荷维度 L 高度重叠。为避免两套口径，**生理唤醒只计算一次**：把 A4 的 L 特征合成拆成可复用的 `arousal_physio` 函数，A4 与 A9 共同调用。

\[
A = \frac{\sum_i w_i \, s_i \, z_i}{\sum_i w_i}
\]

| 特征 | 方向 \(s_i\) | 权重（暂定） | 来源 |
|------|--------------|--------------|------|
| `hr_gated` | + | 0.30 | A1 |
| `rmssd` | − | 0.25 | A1 |
| `facial_activity_med` | + | 0.15 | §4.8 |
| `head_speed_mean` | + | 0.10 | A4 |
| `blink_rate` | + | 0.10 | 眼动（注意：情绪唤醒时眨眼率上升，与 A4 视觉任务负荷中“眨眼率下降”方向相反，见下） |
| `pupil_resid` | + | 0.10 | A4（实验性，默认 0 权重直到 `--experimental`） |

`blink_rate` 的方向依情境切换：任务分段为 `0back / 2back / arithmetic / reading` 或 A4 投入度 E ≥ 0.5 时，视觉注意抑制眨眼，方向取 −，权重降到 0.05；其余情境取 +。这是第一阶段规则，第二阶段由个人模型学习。

HRV 未就绪（会话前 60 s）时，A 只用 HR 与面部 / 头动特征，置信度乘 0.6。

### 7.2 效价 V

\[
V = \frac{\sum_j w_j \, s_j \, z_j}{\sum_j w_j}
\]

| 特征 | 方向 | 权重（暂定） |
|------|------|--------------|
| `expr_valence_mean`（窗口内按 §7.3 重算 \(w_4\)） | + | 0.40 |
| `smile_ratio` | + | 0.20 |
| `duchenne_ratio` | + | 0.10 |
| `frown_neg_ratio` | − | 0.10 |
| `sad_brow_ratio` | − | 0.10 |
| `nose_wrinkle_rate` | − | 0.05 |
| `lip_press_ratio` | − | 0.05 |

所有 z 分数相对个人基线（`PersonalBaseline`），基线段要求“中性 / 静息”，与 A2、A4 共用。

**说话降级**：窗口内说话占比 \(r_s\) 越高，下半脸特征越不可靠：

- \(r_s > 0.5\)：只用上半脸特征（`expr_valence_mean` 用 `upper_only` 版本、`sad_brow_ratio`、`frown_neg_ratio`），置信度乘 \((1 - 0.6\, r_s)\)
- \(r_s > 0.8\)：V 置空，标签附加 `talking`

### 7.3 情境修正：皱眉不等于不高兴

AU4（皱眉）是本文最大的歧义来源：在屏幕前工作时，AU4 绝大多数情况下反映的是专注、困惑或看不清，而不是愤怒。窗口层把每个 `frown` 事件分成两类：

| 类型 | 判定（全部满足） | 计入 |
|------|------------------|------|
| 专注型 `frown_effort` | ① 视线在屏幕上（`gaze_offscreen_ratio` < 0.2）；② 同期 AU15、AU9/10、AU23/24 均值都 < 0.2；③ 处于任务分段，或 A4 投入度 E ≥ 0.5 | 作为唤醒 / 负荷的辅助证据，不计入效价 |
| 负性型 `frown_neg` | 其余情况，尤其是同期出现 AU15、AU9/10、AU23/24，或视线离屏 | 计入效价 − |

同理，**AU7 + 屏幕距离偏远**（`distance_cm` > 基线 + 2 MAD）时视为“眯眼看屏幕”，不计入任何情绪证据，并可交给 A3 提示“距离屏幕过远”。

其他情境规则：

| 情境 | 规则 |
|------|------|
| A2 疲劳等级 ≥ mild | V 低 + A 低时标签显示“疲惫”而不是“低落”；疲劳本身会让嘴角下垂、表情减少 |
| A4 标签为 `away` | 不输出情绪（`label = away`） |
| 打哈欠 | 窗口内哈欠时段从所有表情特征中剔除 |
| 任务分段为 `video`（被动观看） | 观众效应：表情会少于社交场景；V 的 z 分数阈值不变，但界面提示“独处时表情偏少，结果偏中性属正常” |

### 7.4 状态标签

V、A 映射到圆环模型（circumplex）的象限，中心留死区，`thr = 0.5`（z 单位）：

| V | A | 标签 | 界面文字 |
|---|---|------|----------|
| > thr | > thr | `pleasant_activated` | 愉快、兴奋 |
| > thr | < −thr | `pleasant_calm` | 放松、满足 |
| < −thr | > thr | `unpleasant_activated` | 紧张、烦躁 |
| < −thr | < −thr | `unpleasant_calm` | 低落（疲劳时显示“疲惫”） |
| 只有一维越过阈值 | | `pleasant` / `unpleasant` / `activated` / `calm` | 只描述越过的那一维 |
| 都在死区内 | | `neutral` | 平静 |
| 特殊 | | `away` / `warming_up` / `insufficient` / `talking` | — |

**稳定性**：

- 标签必须连续 2 个刷新步（10 s）一致才切换
- V、A 数值本身用指数平滑显示（时间常数 15 s），原始值写入 `windows.csv`
- 象限之间直接跳转（例如愉快 → 紧张）需要经过一个 `neutral` 或单维标签，除非 \(\lvert\Delta V\rvert > 1.5\)（真正的突变，例如被惊吓）

### 7.5 置信度与可解释性

\[
\mathrm{conf} = \mathrm{clip}\left(0.4\cdot\mathrm{cov} + 0.3\cdot\frac{n_{\mathrm{used}}}{n_{\mathrm{total}}} + 0.3\cdot\mathrm{agree}, 0, 1\right)\cdot (1 - 0.6\, r_s)
\]

- `cov`：所用特征覆盖率均值
- `agree`：通道一致性。对 V：表情效价与（若启用）分类器效价同号为 1，异号为 0，无分类器时取 0.5；对 A：生理唤醒与面部活动同号为 1，异号为 0
- 每个输出附带贡献最大的前三个特征（与 A2、A4 相同），例如“效价偏高：微笑占比 +1.2、Duchenne +0.6、皱眉 −0.1”
- `conf < 0.3` 时界面只显示灰色“不确定”，不显示标签

### 7.6 第二阶段：个人模型

| 项 | 设计 |
|----|------|
| 标签 | SAM 效价与唤醒（各 1–9，§8.2）；对应特征窗口取标签前 60 s |
| 模型 | 效价、唤醒各一个岭回归（标准化 + 岭回归 + JSON，同 `bp/model.py`）；特征为附录 A 全部情绪特征 + `arousal_physio` 各分量 + 可选分类器特征 |
| 数据量 | ≥ 8 次诱发范式会话（§8.1）或 ≥ 150 个 SAM 标签，以先到者为准 |
| 评估 | 留一会话交叉验证；Spearman ρ ≥ 0.4 且预测方向与规则指数一致的会话 ≥ 70% 时启用 |
| 文件 | `models/affect/<subject_id>_affect.json`，`kind = "affect_ridge_v1"`；记录特征名、标准化参数、系数、交叉验证结果 |
| 回退 | 个人模型输出与规则指数长期反号（连续 3 个会话）时自动回退到规则并提示重新收集标签 |

---

## 8. 标签与情绪诱发范式

### 8.1 诱发范式（`scripts/affect_protocol.py`）

用已知会引起情绪差异的材料制造对照，既用于验证，也用于第二阶段训练标签。仿 `task_protocol.py` 的结构。

| 段 | 时长 | 内容 | 目标象限 |
|----|------|------|----------|
| 静息基线 | 3 min | 中灰屏幕中央十字 | 中性 |
| 中性视频 | 3 min | 风景、纪录片片段 | 中性 |
| 愉悦视频 | 3 min | 喜剧片段 | V+，A 中到高 |
| 洗脱 | 2 min | 中灰十字 | 回到中性 |
| 悲伤视频 | 3 min | 悲伤电影片段 | V−，A 低 |
| 洗脱 | 2 min | 中灰十字 | — |
| 压力任务 | 3 min | 限时连续减 13，答错时短促提示音并重置进度 | V−，A+ |
| 放松恢复 | 3 min | 舒缓视频或腹式呼吸引导 | V+，A− |

- **视频由用户自行提供**，通过 `--clips clips.json` 指定本地文件与段落映射；仓库不包含任何影视素材
- 三个情绪段（愉悦、悲伤、压力）之间随机顺序，每段之间插入洗脱
- 每段结束后弹出 SAM（§8.2），以及一个开放问题“这段让你主要感到什么？”（可跳过）
- 被试随时可按 `s` 跳过当前段，按 `q` 终止；不使用强烈令人不适的内容
- 任务分段写入时间轴事件（`kind="label"`，`value` 为段名），与 A4 共用分段名空间，新增 `neutral_video / amuse_video / sad_video / stress / relax`

### 8.2 自评量表

| 量表 | 形式 | 触发 |
|------|------|------|
| SAM 效价 | 1–9（1 非常不愉快，9 非常愉快），按数字键 | 范式每段结束；日常使用时每 `sam_interval_s`（默认 900 s）弹一次，10 s 不答跳过 |
| SAM 唤醒 | 1–9（1 非常平静 / 困倦，9 非常兴奋 / 紧张） | 同上 |
| 情绪词（可选） | 从“愉快、放松、平静、无聊、烦躁、紧张、难过、疲惫”中选 0–2 个 | 同上，可跳过 |

标签写入 `labels.jsonl`：

```json
{"t": 1260.3, "kind": "sam", "valence": 7, "arousal": 6, "words": ["愉快"], "latency_s": 3.4}
```

**为什么不用 PANAS 等长量表**：日常弹窗必须在 5 s 内答完，否则用户会关闭提示，标签数量不足。

---

## 9. 脚本

### 9.1 实时：`scripts/fusion_realtime.py --affect`

```bash
python scripts/fusion_realtime.py --camera 0 --subject self --affect
python scripts/fusion_realtime.py --camera 0 --subject self --affect --affect-classifier models/affect/enet_b0.onnx
```

- `--affect` 时把 `EyeConfig.output_blendshapes` 设为 `True`，加载 `models/affect/<subject>_neutral.json`（不存在则在线拟合并提示“未校准”）
- 面板新增：17 个 AU 激活条（按上 / 下半脸分组，失效区域灰色）、最近表情事件、V–A 平面上的当前点与 60 s 轨迹、状态标签、置信度、前三贡献特征
- 前 60 s 显示 `warming_up`（中性值与姿态回归尚未稳定）；基线不足时同 A2/A4 的规则
- 按 `m` 手动标记，按 `e` 立即弹出 SAM

### 9.2 离线：`scripts/analyze_affect_video.py`

```bash
python scripts/analyze_affect_video.py /path/to/face.mp4 \
  --subject self \
  --csv-out outputs/affect_frames.csv \
  --json-out outputs/affect_summary.json \
  --with-rppg
```

- 不加 `--with-rppg` 时只输出 L1、L2、L4 与效价 V，唤醒 A 置空
- 退出码与 `analyze_video.py` 一致：0 成功，1 输入错误，2 无可用信号（任一区域有效帧 < 20%）

### 9.3 校准与范式

```bash
python scripts/affect_calibrate.py --subject self --camera 0
python scripts/affect_protocol.py --subject self --camera 0 --clips my_clips.json
```

---

## 10. 存储与数据格式

### 10.1 目录

```text
data/affect/subjects/<subject_id>/
  calib_<UTC>/
    samples.npz             # blendshape (N,52) + 头姿 + 步骤标签；无图像
    report.json             # 各动作排名结果
    meta.json

data/fusion/subjects/<subject_id>/
  fusion_<UTC>/             # 已有目录，--affect 时新增：
    affect_frames.csv       # 仅当 --save-affect-frames（默认关闭，§13）
    affect_events.csv
  affect_<UTC>/             # affect_protocol 会话（含上面全部 + protocol_results.json）

models/affect/
  <subject_id>_neutral.json
  <subject_id>_affect.json
  <可选分类器>.onnx
```

`data/`、`models/` 已被 `.gitignore` 忽略。

### 10.2 `affect_frames.csv`（默认不写）

| 列 | 说明 |
|----|------|
| `frame_idx` / `t` | 与 `eye_frames.csv` 对齐 |
| `valid` / `upper_valid` / `lower_valid` | 0/1 |
| `reasons` | 分号分隔 |
| `au01` … `au43` | 17 列激活度 [0, 1]，失效为空 |
| `smile_asym` | [-1, 1] |
| `expr_valence` | [-1, 1] |
| `facial_activity` | 每秒 |
| `proto_top` / `proto_score` | 最高原型及分数 |
| `cls_valence` / `cls_arousal` / `cls_top` | 可选分类器 |

### 10.3 `affect_events.csv`

| 列 | 说明 |
|----|------|
| `kind` | §4.7 事件名 |
| `t_start` / `t_apex` / `t_end` | 秒 |
| `peak` | 峰值激活度 |
| `asym` | 不对称度 |
| `speech_overlap` | [0, 1] |
| `subtype` | `frown` 的 `effort` / `neg`；`smile` 的 `duchenne` / `social` |

### 10.4 `windows.csv` 新增列

附录 A 全部特征（带 `_cov`）+ 状态列：`valence_z`、`arousal_z`、`affect_label`、`affect_conf`、`affect_top3`（JSON 字符串）、`affect_model`（`rule_v1` / `affect_ridge_v1`）。

### 10.5 融合会话 `summary.json` 新增

```json
{
  "states": {
    "affect": {
      "model": "rule_v1",
      "valence_median": 0.2,
      "arousal_median": -0.1,
      "time_in_label": {"neutral": 0.61, "pleasant_calm": 0.18, "pleasant_activated": 0.07, "unpleasant_activated": 0.05, "unpleasant_calm": 0.02, "talking": 0.04, "insufficient": 0.03},
      "smile_per_min": 1.4,
      "duchenne_ratio": 0.45,
      "speech_ratio": 0.12,
      "calibrated": true
    }
  }
}
```

---

## 11. 依赖与性能

### 11.1 依赖

**不新增第三方依赖。**

| 用途 | 包 | 状态 |
|------|----|------|
| blendshape | mediapipe 1.2.2（Face Landmarker 自带 blendshape 头） | 已有；`face_landmarker.task` 已包含 blendshape 模型 |
| 可选分类器 | onnxruntime 1.31 | 已有（`open-rppg` 依赖）；建议在 `requirements.txt` 中显式写出，避免上游变更后缺失 |
| 岭回归、统计 | numpy、scipy | 已有 |

### 11.2 性能预算（Apple Silicon）

| 负载 | 预估 | 说明 |
|------|------|------|
| blendshape 头 | +1–2 ms / 帧 | 基于关键点的小网络，与 Face Landmarker 同一次调用 |
| `AffectTracker`（映射、归一化、事件） | < 1 ms / 帧 | 纯 numpy，17 维 |
| 窗口特征与状态 | 每 5 s < 5 ms | — |
| 可选分类器 | 5–15 ms / 次，5 Hz | 单线程 CPU；放在独立线程，取最新帧，不阻塞眼动 |

目标：开启 `--affect` 后眼动处理帧率下降不超过 2 fps（仍满足融合文档 §17.2 的 ≥ 25 fps）；开启分类器后 rPPG `filled / frames` 仍 < 5%。

---

## 12. 测试与验证

### 12.1 单元测试（`tests/affect/`，无需摄像头）

| 模块 | 用例 |
|------|------|
| `au_map` | 按名称取值；缺失名称时报错而不是错位；左右合并与不对称度 |
| `neutral` | 合成“静息偏置 + 表情脉冲”序列 → 激活度在静息时 ≈ 0、脉冲处 ≈ 1；姿态回归能消除注入的线性姿态偏差；在线更新不吸收持续 60 s 的表情 |
| `expression` | 说话区间只屏蔽下半脸；眨眼只屏蔽 AU5/6/7；侧脸全脸失效 |
| `events` | 标准微笑 → 一个事件；阈值附近抖动 → 不被切分；单次眨眼不触发 Duchenne；超长持续触发 `sustained` |
| `states.affect` | 合成窗口特征：高微笑 + 高 HR → `pleasant_activated`；专注型皱眉不降低 V；说话占比 > 0.8 → `talking`；疲劳时低落显示为疲惫；标签切换需要 2 步一致 |
| `arousal_physio` | A4 与 A9 调用结果一致（回归测试，防止两边口径分叉） |

### 12.2 实测验证

| 能力 | 方法 | 通过标准 |
|------|------|----------|
| AU 代理 | §5.2 摆拍，3 名被试 × 2 天 | 期望 AU 进入排名前二 ≥ 90% |
| 微笑事件 | 3 段 10 min 自然桌面视频（含交谈），人工逐帧标注微笑起止；事件匹配要求时间重叠 ≥ 50% | F1 ≥ 0.85；说话段误报 ≤ 1 次 / 分 |
| 皱眉分类 | 2-back 任务段 vs 观看令人反感的图片段 | 任务段中 `frown_effort` 占皱眉时间 ≥ 70% |
| 说话鲁棒性 | 朗读中性文本 5 min | 非 `talking` 窗口中 \|V\| > thr 的比例 ≤ 10% |
| 效价 | §8.1 范式 ≥ 5 次会话 | 个人内“愉悦段 vs 悲伤段”窗口级 AUC ≥ 0.75；V 与 SAM 效价 Spearman ≥ 0.4 |
| 唤醒 | 同上 | “压力段 vs 静息段” AUC ≥ 0.7；A 与 SAM 唤醒 Spearman ≥ 0.4 |
| 稳定性 | 静坐看中性视频 10 min | 标签切换 ≤ 2 次 / 分；`neutral` 占比 ≥ 60% |
| 性能 | §11.2 | 帧率下降 ≤ 2 fps |

**可选的公开数据集对照**：若取得 DISFA 或 BP4D 的学术使用授权，可离线评估 AU 代理的逐帧 F1 与强度相关，结果写入附录 C 作为参考，**不作为验收门槛**（数据集被试、相机、光照都与本场景不同）。

**人群差异**：blendshape 在不同肤色、年龄、性别、面部特征（胡须、皱纹）上的表现没有公开评估。个人中性脸与个人模型能缓解静息差异，但无法保证灵敏度一致。实测时记录被试基本信息（自愿提供），按人报告结果，不汇总成单一准确率。

验证数据放在 `data/affect/eval/`，结果写入附录 C。

---

## 13. 隐私、伦理与合规

情绪推断是本仓库中最敏感的输出，在眼动文档 §10、融合文档 §19 的基础上加严：

| 约定 | 做法 |
|------|------|
| 全部本机 | 推理、存储都在本机，无网络调用；可选 ONNX 模型由用户手动放入 `models/affect/` |
| 默认不存逐帧 | `affect_frames.csv` 默认不写（`--save-affect-frames` 显式开启）。逐帧 AU 足以重建表情动画，属于生物特征派生数据 |
| 默认存窗口级 | `windows.csv` 与事件表只含聚合量，便于自我回顾 |
| 校准样本 | 只存 blendshape 与头姿，不存图像 |
| 仅限自用 | 文档、CLI 帮助、面板中声明：仅用于本人的自我觉察。**不得用于监控、评估、筛选他人**，包括员工、学生、面试者、家人 |
| 法规 | 欧盟 AI 法案第 5 条禁止在工作场所与教育机构使用情绪识别系统（医疗与安全用途除外）；中国《个人信息保护法》将生物识别信息列为敏感个人信息，处理需单独同意。本项目不面向这些场景，任何二次开发需自行合规评估 |
| 同意 | 导出到设备外前，需要数据主体明确、知情、可撤销的同意 |
| 表述 | 界面与报告使用“表情显示”“状态倾向”，不使用“你很生气 / 你在撒谎”这类断言；`unpleasant_*` 标签旁始终附置信度与“仅供参考” |
| 删除 | `scripts/affect_calibrate.py --forget` 删除该被试全部情绪校准、模型与会话数据 |

---

## 14. 里程碑

| 阶段 | 交付 | 验收 |
|------|------|------|
| **E0 管线接入** | §3.4 的 `eye/` 增量；`affect/types`、`au_map`；面板显示原始 blendshape 与 AU 代理条 | 眼动单独运行行为不变（现有测试全过）；开启后帧率下降 ≤ 2 fps |
| **E1 帧级特征** | `neutral`（在线版）、`expression`、`events`；`affect_calibrate.py`；单元测试 | §12.2 的 AU 代理、微笑事件、说话鲁棒性 |
| **E2 状态第一阶段** | `arousal_physio` 从 A4 抽出；窗口特征；`states/affect.py`；`--affect` 面板；`analyze_affect_video.py` | §12.2 的稳定性、皱眉分类；A4 回归测试通过 |
| **E3 范式与标签** | `affect_protocol.py`；SAM 采集；首轮效价 / 唤醒验证 | §12.2 的效价、唤醒（规则版） |
| **E4 个人模型** | `affect_ridge_v1`；自动回退 | §7.6 的启用条件 |
| **E5 可选分类器** | `classifier.py`；作为个人模型候选特征做消融 | 有分类器 vs 无分类器的留一会话 ρ 对比，写入附录 C |

顺序理由：E0–E1 只依赖眼动，可与融合文档的 F1–F3 并行；E2 依赖 A1 门控 HR 与 A4 的 L；E4 需要 E3 积累的标签；E5 收益不确定，放在最后由数据决定是否保留。

---

## 15. 风险与决策

### 15.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| 表情与情绪关系弱、依赖情境 | 效价误判 | §1.4 分层；§7.3 情境修正；个人模型；措辞不做断言 |
| 独处时表情稀少 | V 长期接近中性，区分度低 | 接受这一事实，`neutral` 是合理输出；唤醒主要靠生理；验收用诱发范式 |
| 下半脸负性 AU 灵敏度低 | 负性情绪漏检 | `sad_brow` 等上半脸线索；可选分类器；个人满量程归一化放大弱信号 |
| 说话污染嘴部 | 误判微笑或厌恶 | §4.2 区域屏蔽；§7.2 说话降级 |
| 皱眉的歧义（专注 vs 负性） | 工作时被误判为烦躁 | §7.3 拆分 `frown_effort` / `frown_neg` |
| 眼镜、刘海、胡须 | 特定 AU 失效 | 校准标 `unreliable`，权重置 0 |
| 中性值漂移（光照、坐姿） | 激活度偏移 | 在线慢速更新 + 幅度限制；偏差过大提示重校准 |
| MediaPipe 升级改变 blendshape 行为 | 校准与个人模型失效 | 按名称取值；`meta.json` 记录版本与模型哈希；版本变化时提示重新校准 |
| 人群差异 | 某些人效果差 | 个人基线；按人报告；不宣称通用准确率 |
| 被用于监控他人 | 伦理与法律风险 | §13；默认不存逐帧；文档与界面反复声明 |
| 唤醒与 A4 负荷口径分叉 | 两个面板互相矛盾 | `arousal_physio` 单一实现 + 回归测试 |

### 15.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| 主路径 | MediaPipe blendshape → AU 代理 → 规则状态 | 零新增依赖与模型；与现有关键点同一次推理；可解释 |
| 情绪表示 | 效价 × 唤醒连续维度为主，离散原型仅辅助 | 维度在个人内更稳定，可用 SAM 验证 |
| 唤醒来源 | 以生理为主，面部活动为辅 | 单帧表情对唤醒的信息量低 |
| 效价来源 | 只用表情 | 生理信号不区分正负 |
| 说话处理 | 屏蔽下半脸，不屏蔽整帧 | 保留“边说边笑”场景 |
| 学习分类器 | 可选、默认关闭，只作为个人模型候选特征 | 跨库泛化差、许可证限制 |
| 微表情 | 不做 | 30 fps 与噪声水平下不可行 |
| 逐帧数据 | 默认不保存 | 生物特征敏感性 |
| 新依赖 | 不新增 | 所需功能均在现有环境中 |

### 15.3 待定

1. 是否加入头部动作语义（点头 / 摇头作为同意 / 否定的社交信号）作为效价特征，需要数据支撑
2. 日常使用中 SAM 弹窗频率与用户负担的平衡（默认 15 分钟，待实际使用反馈）
3. 第二阶段是否按“工作 / 娱乐 / 交谈”情境分别建模（取决于标签数量）
4. 是否为可选分类器提供一个许可证友好的默认模型

---

## 附录 A. 情绪特征字典（并入 `fusion_features_v2`）

| 特征 | 窗口 | 来源 | 单位 | 用于 |
|------|------|------|------|------|
| `expr_valence_mean` | w30 | §4.8 | [-1, 1] | V |
| `expr_valence_upper_mean` | w30 | §4.8 仅上半脸 | [-1, 1] | V（说话时） |
| `expr_pos_ratio` / `expr_neg_ratio` | w30 | §4.8 | [0, 1] | V |
| `smile_rate` | w60 | §4.7 | 次/分 | V |
| `smile_ratio` | w60 | §4.7 | [0, 1] | V |
| `duchenne_ratio` | w60 | §4.7 | [0, 1]（占微笑时间） | V |
| `smile_peak_mean` / `smile_asym_mean` | w60 | §4.7 | [0, 1] / [-1, 1] | 辅助 |
| `frown_effort_ratio` | w60 | §7.3 | [0, 1] | A、A4 |
| `frown_neg_ratio` | w60 | §7.3 | [0, 1] | V |
| `sad_brow_ratio` | w60 | §4.7 | [0, 1] | V |
| `nose_wrinkle_rate` | w60 | §4.7 | 次/分 | V |
| `lip_press_ratio` | w60 | §4.7 | [0, 1] | V |
| `facial_activity_med` | w30 | §4.8 | 每秒 | A |
| `au_total_var` | w30 | §4.8 | — | A（辅助） |
| `upper_valid_ratio` / `lower_valid_ratio` | w30 | §4.2 | [0, 1] | 置信度 |
| `speech_ratio` | w30 | §4.2 | [0, 1] | 置信度、V 降级 |
| `cls_valence_mean` / `cls_arousal_mean` | w30 | §4.9 | 模型输出 | 第二阶段（可选） |

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| FACS | 面部动作编码系统（Ekman & Friesen），把面部运动分解为动作单元 |
| AU | 动作单元，例如 AU12 = 嘴角上扬 |
| AU 代理 | 本文用 blendshape 近似的 AU，未经 FACS 认证 |
| blendshape | MediaPipe / ARKit 定义的 52 个表情系数，0–1 |
| Duchenne 微笑 | 同时有 AU6（颊部上提、眼角皱起）与 AU12 的微笑，通常与真实愉悦更相关 |
| 效价（valence） | 情绪的愉悦—不愉悦维度 |
| 唤醒（arousal） | 情绪的平静—激活维度 |
| 圆环模型 | Russell 提出的以效价、唤醒为两轴的情绪空间 |
| SAM | Self-Assessment Manikin，用图形 1–9 分自评效价、唤醒 |
| EMFACS | 只编码与情绪相关 AU 组合的 FACS 简化版 |
| 观众效应 | 有他人在场时表情更多、独处时更少的现象 |
| 洗脱 | 两段情绪诱发之间让情绪回到基线的中性间隔 |

## 附录 C. 实测结果

（各里程碑验收后填写）

## 附录 D. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿：四层输出（AU 代理 / 表情事件 / 效价 × 唤醒 / 原型表情）；blendshape 零依赖主路径；个人中性脸与姿态校正；说话与眨眼区域屏蔽；皱眉情境修正；与 A2、A4 的口径共享；诱发范式与 SAM 标签；个人模型路线；隐私与合规约束 |

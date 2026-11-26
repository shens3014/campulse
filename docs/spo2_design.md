# 血氧探索（A12）详细设计

| 项 | 内容 |
|----|------|
| 状态 | 草案 v0.1；**仅 O0（本文 + 评估计划）**；产品实现与 UI 默认延期 |
| 前置文档 | [`eye_applications_design.md`](eye_applications_design.md)（融合层 A1–A8）、[`affect_design.md`](affect_design.md)（A9）、血压采集惯例（`scripts/collect_bp_session.py`） |
| 范围 | 研究用：从 FacePhys ROI 的 R/G/B 通道提取相对 AC/DC 比率特征；可选的指夹血氧仪配对采集与个人校准评估 |
| 运行形态 | **不**并入默认 `fusion_realtime.py` 面板；O1 起才允许离线 / 显式脚本脚手架 |
| 性质 | **研究探索，不是医疗器械**；不得输出“血氧饱和度 %”作为产品结论；不得用于缺氧筛查或健康声明 |

> 全部推理与存储在本机完成，不上传视频帧或派生特征。  
> **科学诚实声明**：消费级单路 RGB 摄像头没有双波长（红光 + 近红外）硬件；文献中 RGB 相机 SpO₂ 证据薄弱、条件苛刻、跨人泛化差。本文默认假设是**可能做不成绝对 SpO₂**，只允许在严格伦理框架下研究相对比率与校准相关性。

阅读建议：先读 §1.4（为什么绝对 SpO₂ 不可靠）与 §1.3（非目标）；只想知道“还能研究什么”看 §2；要评估看 §8 与 §12；要实现看 §14（里程碑闸门）与 §16（实现清单）。**当前编码阶段：延期**（见 §16）。

---

## 1. 背景与目标

### 1.1 现状

| 已有能力 | 与 A12 的关系 |
|----------|----------------|
| FacePhys / `open-rppg`（`rppg.Model`，默认 `FacePhys.rlap`） | 已从整脸 36×36 RGB 块估计 BVP / HR；**不**输出 SpO₂ |
| `fusion/rppg_stream.py` | 外部喂帧；可旁路旁听同一人脸 ROI，但当前只抽 BVP |
| A1 门控（眨眼、头动、曝光跳变） | 任何光体积描记比率都对运动与曝光敏感，必须复用伪影掩蔽 |
| `bp/` + `collect_bp_session.py` | 个人校准 + 参考设备标签的采集范式可对照；血氧标签换成指夹脉搏血氧仪 |
| 融合窗口 / 基线 | 若未来有相对比率特征，可挂在窗口层；**不**进入状态产品（疲劳 / 负荷 / 情绪） |

本仓库**没有任何**血氧、双波长、或相机 SpO₂ 模型。环境中的摄像头是普通 RGB（Bayer），无 NIR 通道、无窄带滤光、无接触式探头。

### 1.2 目标（研究口径）

在**不宣称医疗血氧**的前提下，回答两个可证伪问题：

| 问题 | 成功时意味着什么 | 失败时意味着什么 |
|------|------------------|------------------|
| Q1：同一人、稳定光照、静息下，FacePhys ROI 的相对 AC/DC 比率是否与指夹 SpO₂（或诱导的相对变化）有可重复相关？ | 值得保留特征钩子与个人校准脚手架 | **停止**产品化路径；文档归档为负结果 |
| Q2：跨会话、跨光照、跨摄像头时，该相关是否崩溃？ | 若崩溃 → 仅限实验室协议；不得进实时面板 | 预期默认答案是“会崩溃” |

交付物按可靠程度从高到低：

| 层 | 输出 | 时间尺度 | 说明 |
|----|------|----------|------|
| L0 文档与评估计划 | 本文 + §12 协议 | — | **O0 唯一强制交付** |
| L1 通道比率特征 | R/G/B 的 AC、DC、\(R_{\mathrm{RG}}\)、\(R_{\mathrm{RB}}\) 等 | 滑动窗口 10–60 s | 描述光学相对量，**不是 SpO₂** |
| L2 配对会话 | 视频 ROI 特征 + 指夹读数时间序列 | 会话级 | 仅研究采集；需知情同意 |
| L3 个人映射（可选） | 岭回归：比率特征 → 指夹 SpO₂ | 会话后离线 | 仅当 Q1 通过闸门；输出标为 `spo2_proxy_personal`，永不写 `%` 医疗口径 |

### 1.3 非目标

- **医疗级 SpO₂**：不输出 FDA / CE / NMPA 意义上的血氧饱和度，不做临床精度声明
- **缺氧筛查 / 睡眠呼吸暂停 / COVID 或任何疾病产品声明**
- **无校准的绝对 SpO₂ 数字**展示在默认 UI
- **跨人通用血氧模型**；不做“一个权重跑所有人”
- 用手机闪光灯 + 指尖接触式相机血氧（那是另一类硬件与协议，不在 FacePhys 面部 ROI 路径内）
- 改造摄像头硬件、加 NIR LED、双相机分光
- 将 SpO₂ 代理并入 A2 / A4 / A9 / A10 的状态融合权重（除非未来有独立验证文档推翻本前提）
- 诱导危险低氧（见 §13）；不做屏息至不适、不做氮气低氧舱、不做未成年人受试

### 1.4 科学前提与设计原则

**前提一：临床脉搏血氧依赖双波长差分吸收。**  
透射 / 反射式脉搏血氧仪使用约 660 nm（红）与约 940 nm（近红外）两路，利用氧合血红蛋白与还原血红蛋白的吸收差，再经经验校准曲线得到 SpO₂。消费者 Webcam：

- 只有宽带 R / G / B，光谱重叠大，**没有**独立 NIR 通道
- 照明是环境光（色温、闪烁、屏幕反光均不可控）
- 自动曝光 / 白平衡 / AGC 会破坏 DC 与通道间比率的物理含义
- 黑色素、肤色、胡须、化妆品、摄像头 ISP 非线性都会改变表观比率

因此：**从单路 RGB 直接报绝对 SpO₂ 在物理上与计量学上都不可靠**；公开文献中的“RGB 相机血氧”多为受控实验、小样本、接触校准或专用滤光，**弱验证、难复现、不宜产品化**。

**前提二：相对量仍可能有研究价值。**  
对每个通道 \(\lambda \in \{R,G,B\}\)，在脉搏频带内估计交流分量 AC 与直流分量 DC，构造

\[
r_\lambda = \frac{\mathrm{AC}_\lambda}{\mathrm{DC}_\lambda + \epsilon},\qquad
R_{\lambda_1\lambda_2} = \frac{r_{\lambda_1}}{r_{\lambda_2} + \epsilon}
\]

这类 **ratio-of-ratios** 是经典脉搏血氧的形式化祖先，但在 RGB 上只是**启发式特征**，不是经过计量溯源的 \(R\) 值。研究问题限于：在固定人、固定相机、固定光照下，\(R_{\lambda_1\lambda_2}\) 是否随指夹 SpO₂（或可控的相对变化）单调变化。

**前提三：个人校准不能补硬件缺失。**  
指夹血氧仪标签可以把个人映射学到“在你这台机器、这间屋里、你今天这种坐姿”下的相关；它**不能**把 Bayer RGB 变成 660/940 nm 传感器。校准有效域必须写进 `meta.json`（相机、分辨率、平均 ROI 亮度、色温代理），域外立即失效。

**设计原则**：

1. **物理诚实优先**：界面与 CSV 列名禁止单独出现误导性的 `spo2` 绝对值；特征用 `rgb_ror_*` / `spo2_proxy_*` 前缀，并带 `research_only` 标记。
2. **先证伪，再脚手架**：O0 评估计划通过前，不写实时面板、不进融合状态。
3. **复用门控，不复用结论**：A1 伪影掩蔽可用于比率窗口；心率结论 ≠ 血氧结论。
4. **失败可见**：曝光跳变、运动、ROI 过小、通道饱和时输出 `insufficient`，不外推。
5. **伦理默认拒绝危险协议**：健康成年人静息区间采集；不追求低氧动态范围。
6. **纯函数核心**：特征提取只吃 `ROI RGB 时间序列 + 掩码`，便于合成正弦脉搏做单测。

---

## 2. 能力范围与精度预期

### 2.1 依赖矩阵

| 层 | FacePhys / ROI RGB | A1 门控 | 指夹血氧仪 | 个人映射 | 成熟度 |
|----|--------------------|---------|------------|----------|--------|
| L0 文档 | 否 | 否 | 否 | 否 | **当前** |
| L1 比率特征 | 必需 | 强烈推荐 | 否 | 否 | 实验性（O1） |
| L2 配对采集 | 必需 | 推荐 | **必需** | 否 | 实验性（O1，伦理门控） |
| L3 个人映射 | 必需 | 推荐 | 必需（训练标签） | 必需 | **默认不做**；仅 Q1 闸门通过后 |
| 产品 UI / 医疗声明 | — | — | — | — | **明确不做** |

### 2.2 精度预期（诚实上限）

| 能力 | 预期表现 | 主要限制 |
|------|----------|----------|
| 绝对 SpO₂（无接触、无校准、跨人） | **不支持**；不设 MAE 目标 | 无 NIR；ISP / 光照破坏计量 |
| 个人内、静息、固定光照下比率–指夹相关 | 探索目标：Spearman \|ρ\| ≥ 0.3 视为“值得继续记笔记”，**不是**产品门槛 | 健康人 SpO₂ 多在 95–100%，动态范围极窄 → 相关易虚假或不可估 |
| 健康人静息区间区分（如 96% vs 99%） | **预期失败或极弱** | 指夹本身在该区间误差可达 ±2%；相机噪声更大 |
| 运动 / 说话 / 光照变化 | 比率特征覆盖率骤降 | 与 rPPG 相同，且对 DC 更敏感 |
| 缺氧检测灵敏度 / 特异度 | **不评估、不宣称** | 非目标；伦理禁止危险诱导 |

**为什么健康人动态范围是致命问题**：若受试者几乎总在 97–99%，任何映射的表观误差都可以“看起来还行”，却对真实低氧毫无信息量。O0 评估计划必须预先声明：**本项目不以健康静息区间的 MAE 作为成功标准**；若无法在伦理允许范围内获得足够变异，则结论写“无法验证”，而不是“误差很小所以可用”。

### 2.3 输入条件（若进入 O1）

| 项 | 要求 |
|----|------|
| 摄像头 | 固定机位；关闭或尽量锁定曝光 / 白平衡（macOS 上常做不到 → 必须记录曝光跳变事件） |
| 人脸 | 正脸，\|yaw\| / \|pitch\| 与 A1 一致；瞳距足够（与眼动质量门对齐） |
| ROI | FacePhys 使用的人脸块，或关键点额头 + 双颊实验 ROI（与融合文档 §6.8 同类，标记 `experimental`） |
| 时长 | 单段 ≥ 60 s 有效覆盖（`coverage ≥ 0.6`）才计算窗口比率 |
| 参考 | 医用或消费级指夹脉搏血氧仪；记录型号、固件、采样方式（屏幕读数 / 蓝牙导出） |
| 受试 | 成人、知情同意、自用或明确研究协议；排除已知严重心肺疾病的诱导性试验（本仓库不做） |

---

## 3. 总体架构

### 3.1 代码布局（规划；O0 不创建）

```text
spo2/                         # 新包（仅 O1+；默认不导入 fusion 主路径）
  __init__.py                 # 导出极少；模块文档字符串含 research-only 警告
  types.py                    # Spo2RoiFrame、RatioWindow、Spo2ProxyEstimate
  config.py                   # Spo2Config；默认 enabled=False
  paths.py                    # data/spo2、models/spo2（对齐 bp/paths.py）
  roi_rgb.py                  # 从帧 + 人脸框 / 关键点提取 ROI 均值 R/G/B 时间序列
  ratios.py                   # AC/DC、ratio-of-ratios、质量门（纯函数）
  map_model.py                # 可选个人岭回归（O2，默认不启用）

fusion/                       # 增量（仅闸门通过后）
  rppg_stream.py              # 可选钩子：旁路输出 last_face_rgb_36（若可从 Model 取得）
  config.py                   # FusionConfig.spo2 子配置，默认关闭

scripts/
  collect_spo2_session.py     # O1：配对采集（伦理文案强制打印）
  analyze_spo2_session.py     # O1：离线重算比率 vs 标签（不做实时面板）

tests/spo2/                   # 合成 RGB 脉搏序列；无摄像头
```

包依赖方向：`scripts/` → `spo2/` →（可选）`eye/` 关键点 / `fusion` 伪影掩码。**`spo2/` 不得被默认 `fusion_realtime` 导入。**

### 3.2 运行时数据流（O1 研究路径）

```mermaid
flowchart TD
  cam[CaptureHub_or_script_capture]
  face[Face_crop_36x36_or_landmark_ROI]
  rgbTS[ROI_mean_RGB_timeseries]
  mask[A1_artifact_mask]
  ratio[ratios_AC_DC_RoR]
  label[Fingertip_oximeter_labels]
  store[data_spo2_session]
  eval[Offline_correlation_report]

  cam --> face
  face --> rgbTS
  rgbTS --> ratio
  mask --> ratio
  label --> store
  ratio --> store
  store --> eval
```

关键约束：

- FacePhys 的 BVP 网络**不是**血氧估计器；BVP 仅可用于对齐脉搏相位或辅助 SQI，**禁止**把 `hr()` 输出改名为血氧。
- 若无法从 `rppg.Model` 稳定取出内部 36×36 脸图，O1 允许在脚本侧用 BlazeFace / MediaPipe 框**独立**裁剪同尺寸块，并在 `meta.json` 记录 `roi_source = independent_crop`，与 FacePhys 训练分布可能不一致——这是实验变量，不是 silently 忽略。
- 无效窗口产出空特征，保持时间轴连续。

### 3.3 核心接口（规划签名）

```python
@dataclass
class Spo2Config:
    enabled: bool = False                 # 默认关闭
    research_only: bool = True            # 不可关闭；序列化时强制 True
    window_s: float = 30.0
    bandpass_hz: tuple[float, float] = (0.7, 3.0)  # 与脉搏带一致的暂定值
    min_coverage: float = 0.6
    allow_proxy_model: bool = False       # O2 闸门

class RoiRgbExtractor:
    def push(self, frame_rgb: np.ndarray, t: float, face_box: tuple | None) -> None: ...
    def series(self) -> RoiRgbSeries: ...  # t, R, G, B, valid

def compute_ratio_window(
    series: RoiRgbSeries,
    mask: np.ndarray | None,
    config: Spo2Config,
) -> RatioWindow:
    """Pure function: AC/DC and ratio-of-ratios. Never returns medical SpO2%."""
    ...

class PersonalSpo2Proxy:  # O2 only
    def predict(self, feats: dict) -> Spo2ProxyEstimate: ...
    # Spo2ProxyEstimate.value 语义：个人代理分数，单位标注 unit="proxy_vs_fingertip"
```

---

## 4. 特征定义（L1）

### 4.1 ROI 均值时间序列

对每帧人脸 ROI（默认 36×36，与 FacePhys 输入对齐）：

\[
\bar{R}_t, \bar{G}_t, \bar{B}_t = \mathrm{mean}_{x,y}\,\mathrm{ROI}_t
\]

质量门（任一触发则 `valid=False`）：

| 条件 | 标签 |
|------|------|
| 无人脸 / 框过小 | `no_face` |
| A1 伪影掩蔽 | 复用 `blink` / `saccade` / `head_motion` / `exposure` |
| 任一通道均值 < 15 或 > 240 | `sat_or_dark` |
| 帧间 ROI 亮度跳变 > 15 灰度 | `exposure`（与融合文档一致） |

### 4.2 AC / DC 与 ratio-of-ratios

在窗口 \(W\) 内，对每个通道：

1. 仅用 `valid` 样本；覆盖率 \(c = n_{\mathrm{valid}} / n_{\mathrm{total}}\)
2. DC：稳健位置统计（中位数）
3. AC：带通（暂定 0.7–3.0 Hz）后的标准差，或与 BVP 同频的峰值振幅；实现时固定一种并写入 `ratio_version`
4. \(r_\lambda = \mathrm{AC}/\mathrm{DC}\)；\(R_{RG}=r_R/r_G\)，\(R_{RB}=r_R/r_B\)，\(R_{GB}=r_G/r_B\)

**明确不计算**：把 \(R\) 代入临床校准曲线得到的“SpO₂%”。仓库内禁止出现硬编码的经验公式（如伪 \(SpO_2 = a - b R\)）除非放在 `research/` 笔记且默认不执行。

### 4.3 与 FacePhys BVP 的关系

| 用途 | 允许 | 禁止 |
|------|------|------|
| 用 BVP SQI 作为窗口置信度的参考 | 是 | — |
| 用 BVP 峰值位置对齐 AC 估计 | 是（实验） | — |
| 声称 FacePhys 权重编码了血氧 | — | **禁止** |
| 用 HR 高低推断 SpO₂ | — | **禁止** |

---

## 5. 可选 Stage-0 / O1 脚手架：配对采集

### 5.1 伦理框架（硬约束）

`collect_spo2_session.py` **仅当**满足下列全部条件时才允许进入实现清单；否则保持“设计存在、代码不写”：

1. 启动时打印并要求确认的声明，至少包含：
   - 非医疗设备；不能替代指夹 / 医疗血氧仪
   - 不能用于判断缺氧、高原反应、睡眠呼吸暂停或任何急症
   - 数据仅本机、可删除；默认自用
2. 不提供“屏息直到血氧下降”的引导文案；协议只有**静息坐姿、正常呼吸**
3. 拒绝采集未成年人（CLI 检查确认项）
4. 不展示实时“SpO₂%”大字；最多显示指夹人工录入值与光学比率曲线（研究调试）
5. README / 帮助字符串使用“光学比率研究采集”，不使用“测血氧”

### 5.2 会话流程（对照 `collect_bp_session.py`）

| 步 | 内容 | 时长 |
|----|------|------|
| 0 | 打印伦理声明，`--i-understand-research-only` 必需 | — |
| 1 | 佩戴指夹，稳定读数 | 30 s 准备 |
| 2 | 录制面部视频 + ROI RGB 序列；用户每隔 ~15 s 录入或导入指夹 SpO₂（及可选脉率） | 默认 90–180 s |
| 3 | 写 `labels.jsonl`、`roi_rgb.npz`（无原始视频为默认；`--save-video` 显式才存，编码 MJPG/全关键帧） | — |
| 4 | 离线 `analyze_spo2_session.py` 产出相关报告，**不**训练模型除非 `--train-proxy` 且配置允许 | — |

指夹录入格式示例：

```json
{"t": 45.2, "kind": "fingertip_spo2", "spo2_pct": 98, "pr_bpm": 72, "device": "Generic-Fingertip", "latency_s": 2.0}
```

`spo2_pct` 仅表示**参考设备读数**，不是相机估计。

### 5.3 目录

```text
data/spo2/subjects/<subject_id>/
  session_<UTC>/
    meta.json              # research_only=true；相机；roi_source；伦理确认时间戳
    roi_rgb.npz            # t, R, G, B, valid；默认无图像
    labels.jsonl           # 指夹读数
    ratios.csv             # 窗口特征（分析后）
    report.json            # ρ、覆盖率、负结果也要写清
    video.avi              # 仅 --save-video

models/spo2/               # 默认空；O2 才出现 *_spo2_proxy.json
```

`data/`、`models/` 已被 `.gitignore` 忽略。

---

## 6. 与融合层的关系

| 融合组件 | A12 策略 |
|----------|----------|
| `fusion_realtime.py` | **默认不增加**血氧面板或 `--spo2` 产品开关 |
| `windows.csv` | O1 后可选离线列 `rgb_ror_rg` 等；不进入疲劳 / 负荷 / 情绪公式 |
| `states/*` | 不新增 `states/spo2.py` 产品状态，直至独立验证文档推翻 §1.4 |
| A1 门控 | 可复用掩码计算覆盖率 |
| 血压 `bp/` | 仅借鉴采集与岭回归文件格式；**不**共享模型或特征字典名称，避免“BP 能校准所以 SpO₂ 也能”的暗示 |

---

## 7. 个人映射（L3，默认关闭）

仅当 §12 的 Q1 闸门通过后开启设计实现：

| 项 | 设计 |
|----|------|
| 标签 | 指夹 `spo2_pct`；窗口取标签时刻前 30–60 s 比率特征 |
| 模型 | 标准化 + 岭回归 + JSON（同 `bp/model.py`） |
| 启用条件 | ≥ N 个会话（暂定 N=10）且留一会话 Spearman ρ 与符号一致性达标；**且**标签 SpO₂ 范围达到预先登记的最小跨度（否则拒绝训练并写明“动态范围不足”） |
| 输出 | `unit: "proxy_vs_fingertip"`；CLI 打印警告 |
| 回退 | 域外（新相机、亮度分布偏移）自动禁用 |

在健康静息区间动态范围不足时，**正确行为是拒绝训练**，不是硬拟合一条几乎水平的线再宣称低 MAE。

---

## 8. 评估计划（O0 核心交付）

### 8.1 预先登记的问题

1. 在伦理允许的静息协议下，个人内 \(R_{RG}\)（或最佳通道对）与指夹 SpO₂ 的 Spearman ρ 是否显著异于 0？
2. 打乱标签后的置换检验是否仍显著？（防止虚假相关）
3. 改变桌面灯光色温后，ρ 是否崩溃？
4. 换摄像头后映射是否失效？

### 8.2 通过 / 失败标准

| 结果 | 标准 | 后续 |
|------|------|------|
| 负结果（默认预期） | ρ 不显著，或仅光照变化即崩溃 | **归档**；O1 代码若已存在则标 deprecated；不进入产品 |
| 弱正结果 | 固定条件下 ρ 可重复，但域外失败 | 仅保留离线研究脚本；文档写清有效域 |
| 强正结果（低概率） | 跨会话、跨中等光照仍稳定，且动态范围足够 | 另开设计修订版，仍不做医疗声明 |

O0 阶段不要求真的跑完实验，但必须写好协议，使后人不能把“还没做”说成“已经证明可用”。

### 8.3 报告字段（`report.json` 草案）

```json
{
  "kind": "spo2_rgb_ror_eval_v1",
  "research_only": true,
  "claims_forbidden": ["medical_spo2", "hypoxia_screening"],
  "n_sessions": 0,
  "label_spo2_range": null,
  "spearman_rho": null,
  "permutation_p": null,
  "verdict": "not_run",
  "notes": "O0: evaluation plan only"
}
```

---

## 9. 脚本（规划）

### 9.1 采集

```bash
python scripts/collect_spo2_session.py \
  --subject self --camera 0 --duration 120 \
  --i-understand-research-only
```

无该旗标则立即退出码 2，并打印非目标列表。

### 9.2 分析

```bash
python scripts/analyze_spo2_session.py \
  data/spo2/subjects/self/session_<UTC> \
  --json-out outputs/spo2_report.json
```

默认只出比率与相关；`--train-proxy` 在 `allow_proxy_model=False` 时拒绝。

### 9.3 明确不提供

- `fusion_realtime.py --spo2`
- 任何 “live SpO2%” 面板小部件
- 应用商店式健康文案

---

## 10. 存储与数据格式

见 §5.3。`ratios.csv` 列建议：

| 列 | 说明 |
|----|------|
| `t` | 窗口中心秒 |
| `coverage` | [0, 1] |
| `ac_r` / `dc_r` / `r_r` | 红通道 |
| `ac_g` / `dc_g` / `r_g` | 绿通道 |
| `ac_b` / `dc_b` / `r_b` | 蓝通道 |
| `ror_rg` / `ror_rb` / `ror_gb` | ratio-of-ratios |
| `ref_spo2_pct` | 窗口内指夹标签（若有），参考值 |
| `reasons` | 质量标签 |

禁止列名：`spo2`、`spo2_pred`、`oxygen_sat`（易被误读为产品输出）。代理预测若存在，必须用 `spo2_proxy_personal`。

---

## 11. 依赖与性能

| 项 | 设计 |
|----|------|
| 新第三方依赖 | **不新增**（numpy / scipy / opencv / 现有 rppg） |
| 性能 | O1 脚本路径；ROI 均值 < 0.5 ms / 帧量级；不挤占实时融合预算 |
| 模型文件 | 无官方 SpO₂ 权重；禁止从网上下载“摄像头血氧”黑盒 ONNX 作为默认 |

---

## 12. 测试与验证

### 12.1 单元测试（O1，合成数据）

| 模块 | 用例 |
|------|------|
| `ratios` | 合成：DC 常数 + 单频正弦 AC → \(r\) 与振幅成比例；掩码把覆盖率打到阈值以下 → 特征为空 |
| `ratios` | 通道饱和 → `sat_or_dark` |
| `map_model` | 动态范围不足 → `fit` 拒绝 |
| CLI | 无 `--i-understand-research-only` → 非零退出 |

### 12.2 实测（仅研究，非产品验收）

| 项 | 方法 | 说明 |
|----|------|------|
| 重复性 | 同一人同一天两段静息 | 报告 ICC 或 ρ，不设产品门槛 |
| 光照敏感性 | 暖光 vs 冷光 | 预期特征漂移大 |
| 与指夹一致 | 静息配对 | 见 §8；动态范围不足则记 `inconclusive` |

验证数据放在 `data/spo2/eval/`，结果写入附录 C。**负结果与 inconclusive 必须保留。**

---

## 13. 隐私、伦理与合规

| 约定 | 做法 |
|------|------|
| 全部本机 | 同其他模块 |
| 研究声明 | 所有入口强制 `research_only` |
| 非医疗 | 文档、CLI、报告页眉重复声明；禁止缺氧筛查文案 |
| 危险协议 | 禁止低氧诱导；禁止鼓励屏息至 SpO₂ 明显下降 |
| 未成年人 | 不采集 |
| 默认不存视频 | 与 BP 采集一致；需要时显式开关 |
| 敏感健康数据 | 指夹 SpO₂ 属健康信息；导出需同意；`--forget` 删除该被试 `data/spo2` 与 `models/spo2` |
| 法规 | 不作为医疗器械软件（SaMD）开发；任何二次开发自行合规 |

---

## 14. 里程碑

| 阶段 | 交付 | 验收 / 闸门 | 状态 |
|------|------|-------------|------|
| **O0 文档 + 评估计划** | 本文；§8 预先登记问题；非目标与伦理 | 文档审阅；无代码要求 | **本版本完成** |
| **O1 最小脚手架** | `spo2/ratios.py` + `roi_rgb.py` + `collect_spo2_session.py` + `analyze_spo2_session.py` + 单测 | 伦理旗标强制；无实时面板；合成测试通过 | **闸门：O0 接受后可选**；默认仍建议延期至有人真正要跑实验 |
| **O2 个人代理映射** | `map_model.py`；训练脚本 | §8 弱正结果 + 动态范围检查 | 默认不做 |
| **O3 产品化** | 融合面板、健康声明 | — | **明确取消 / 永久非目标**，除非硬件前提改变（双波长） |

顺序理由：绝对 SpO₂ 的物理前提不成立时，过早写 UI 会造成虚假产品能力。O1 只服务“可证伪实验”，不服务“可演示卖点”。

---

## 15. 风险与决策

### 15.1 风险

| 风险 | 影响 | 缓解 |
|------|------|------|
| 无 NIR，绝对 SpO₂ 不可得 | 产品承诺破产 | 本文非目标；禁止 UI `%` |
| 健康人动态范围极窄 | 虚假低误差或无法估相关 | 拒绝训练；`inconclusive` 裁决 |
| AGC / 白平衡 | DC 与比率无物理意义 | 记录曝光事件；覆盖率门控；锁定曝光（尽力） |
| 肤色 / 化妆 / 胡须 | 通道偏差 | 个人模型有效域；不宣称跨人 |
| 伦理误用（屏息、缺氧挑战） | 伤害受试者 | CLI 无诱导；文档禁止 |
| 与 HR 能力混淆 | 用户以为“能测心率就能测血氧” | 文案隔离；不同包名与列名 |
| 文献过度乐观 | 研发误判优先级 | §1.4 写明弱验证 |

### 15.2 已定决策

| 问题 | 决定 | 理由 |
|------|------|------|
| 是否做产品 SpO₂ | **否** | 硬件与证据不足 |
| O0 是否写代码 | **否** | 先文档与评估计划 |
| O1 脚手架 | 可选，伦理门控；本编码周期默认延期 | 避免半成品暗示能力 |
| 特征命名 | `rgb_ror_*` / `spo2_proxy_*` | 防止误读 |
| 参考设备 | 指夹脉搏血氧仪 | 可得；理解其自身误差 |
| 低氧诱导 | 禁止 | 伦理 |
| 新依赖 | 不新增 | 研究脚手架足够 |

### 15.3 待定

1. 能否从 `rppg.Model` 稳定导出内部脸图，还是始终独立裁剪（影响与 FacePhys 分布一致性）
2. AC 估计用标准差还是与 BVP 相干振幅（等 O1 有数据再定）
3. 若未来接入外置双波长探头，是否单开 A12-HW 文档（与 RGB 路径分离）

---

## 16. 实现清单（编码阶段）

> **本设计周期结论：编码延期（deferred）。**  
> 不实现 O1 / O2；不创建 `spo2/` 包；不添加 `collect_spo2_session.py`。  
> 唯一落地产物为本文（O0）。

| 项 | 动作 | 是否在本阶段做 |
|----|------|----------------|
| O0 `docs/spo2_design.md` | 撰写并入库 | **是（本文）** |
| O1 `spo2/` 最小特征钩子 | 仅当明确启动研究采集且接受 §5.1 | **否（延期）** |
| O1 `collect_spo2_session.py` | 同上，且强制伦理旗标 | **否（延期）** |
| O1 单测 | 随 O1 | **否** |
| O2 个人映射 | 需 §8 闸门 | **否** |
| 融合实时面板 | 永久非目标（除非硬件前提变更） | **否** |

若未来打开 O1，实现范围严格限制为：

1. `spo2/types.py`、`config.py`、`paths.py`、`roi_rgb.py`、`ratios.py`
2. `scripts/collect_spo2_session.py`、`scripts/analyze_spo2_session.py`
3. `tests/spo2/test_ratios.py`（合成数据）
4. **不**修改 `fusion_realtime.py` 默认行为

---

## 附录 A. 特征字典（研究用，不并入 `fusion_features` 产品集）

| 特征 | 窗口 | 单位 | 说明 |
|------|------|------|------|
| `rgb_ac_r` / `rgb_dc_r` / `rgb_r_r` | w30 | 灰度 / 比率 | 红通道 |
| `rgb_ac_g` / `rgb_dc_g` / `rgb_r_g` | w30 | 灰度 / 比率 | 绿通道（rPPG 常最强） |
| `rgb_ac_b` / `rgb_dc_b` / `rgb_r_b` | w30 | 灰度 / 比率 | 蓝通道 |
| `rgb_ror_rg` / `rgb_ror_rb` / `rgb_ror_gb` | w30 | 无量纲 | ratio-of-ratios |
| `rgb_ror_coverage` | w30 | [0, 1] | 有效覆盖率 |
| `ref_spo2_pct` | 点标签 | % | **仅参考设备** |
| `spo2_proxy_personal` | 会话后 | proxy | O2 可选；非医疗 |

## 附录 B. 术语

| 术语 | 含义 |
|------|------|
| SpO₂ | 脉搏血氧饱和度（外周），通常由双波长脉搏血氧仪估计 |
| SaO₂ | 动脉血氧饱和度（血气分析），本项目不涉及 |
| AC / DC | 光体积描记信号的脉动分量与直流分量 |
| ratio-of-ratios | \((\mathrm{AC}/\mathrm{DC})_{\lambda_1}/(\mathrm{AC}/\mathrm{DC})_{\lambda_2}\)，临床血氧的光学中间量；在 RGB 上仅为启发式 |
| NIR | 近红外；临床血氧第二波长所在波段；消费 Webcam 通常无此通道 |
| ISP / AGC | 图像信号处理器 / 自动增益；破坏光度计量 |
| 指夹血氧仪 | 指端脉搏血氧仪，作参考标签；自身亦有误差与运动伪影 |
| FacePhys ROI | open-rppg 送入 FacePhys 的人脸 RGB 块（典型 36×36） |

## 附录 C. 实测结果

（O1+ 实验后填写；允许且鼓励填写负结果 / inconclusive）

## 附录 D. 变更记录

| 版本 | 变更 |
|------|------|
| v0.1 | 初稿：A12 研究-only 血氧探索；论证 RGB 绝对 SpO₂ 不可靠；限定相对 AC/DC 与个人校准研究方向；非目标含医疗血氧与缺氧筛查；O0 文档 + 评估计划；O1 脚手架伦理门控且本编码周期延期；取消产品化里程碑 |

# 功能缺口与设计文档索引

| 项 | 内容 |
|----|------|
| 状态 | 索引 v0.1 |
| 性质 | 研究原型，不是医疗器械 |
| 用途 | 说明哪些能力已经有设计、哪些该先做完、哪些值得新开、哪些明确不做 |

全部推理留在本机。新增能力沿用现有原则：个人相对指标、失败可见、不输出诊断。

---

## 1. 已有设计文档

| 文档 | 编号 | 落地 |
|------|------|------|
| [`eye_tracking_design.md`](eye_tracking_design.md) | 眼动 M0–M3 | 已实现（`eye/`） |
| [`eye_applications_design.md`](eye_applications_design.md) | A1–A8 | 融合、疲劳规则、用眼健康、负荷、热力图、阅读、注视交互、活体已有脚本 |
| [`fatigue_personal_design.md`](fatigue_personal_design.md) | A2 第二阶段 | `train_fatigue_model.py` 已有；是否攒够 KSS 另说 |
| [`affect_design.md`](affect_design.md) | A9 | E0–E5 已落地 |
| [`stress_design.md`](stress_design.md) | A10 | S0–S1 已落地；S2 探针有了，协议脚本没有；S3–S4 未开始 |
| [`respiration_hrv_design.md`](respiration_hrv_design.md) | R0–R3 | R0–R2 已落地；R3 验证未开始 |
| [`spo2_design.md`](spo2_design.md) | A12 | 只停留在评估计划，默认不做产品 |
| [`glucose_design.md`](glucose_design.md) | — | 边界文档：摄像头血糖不做 |
| [`recovery_design.md`](recovery_design.md) | A11 | 已编码：`fusion/states/recovery.py`，`--recovery`，压力协议块结束会标记 |
| [`breathing_coach_design.md`](breathing_coach_design.md) | A13 | 已编码：`scripts/breathing_coach.py`（B1，个人频率搜索仍不做） |
| [`session_review_design.md`](session_review_design.md) | A14 | 已编码：`scripts/review_sessions.py`（浏览器历史表未做） |
| [`setup_coach_design.md`](setup_coach_design.md) | A15 | 已编码：血压采集默认检查；融合会话用 `--setup` |

`LoadConfig.recovery_s` 只是任务协议里休息块的时长，不是测出来的恢复指标。A11 补的是这件事。

---

## 2. 先做完已有设计，再开新传感

这些不需要新文档，按原里程碑编码即可。

| 优先级 | 项 | 缺什么 | 依据 |
|--------|----|--------|------|
| 高 | 压力个人模型 | S2 协议脚本已有；`PersonalStressModel`、`train_stress_model.py` 仍未做 | [`stress_design.md`](stress_design.md) S3–S4 |
| 高 | 呼吸率对照 | `eval_respiration.py`、引导呼吸小样本、写入附录 C | [`respiration_hrv_design.md`](respiration_hrv_design.md) R3 |
| 中 | 任务视频块 | `task_protocol.py` 的 `video` 块仍是静止占位，不播诱发片段 | README、`scripts/task_protocol.py` |
| 低 | 血氧 | 只有 O0 评估计划通过才允许往下走 | [`spo2_design.md`](spo2_design.md) |

A13 的节拍器可以先做，但在 R3 写出偏差之前，界面不得把呼吸率写成已验证数值。

---

## 3. 建议新增的四项

都复用现有 BVP、门控 HRV、眼动质量和会话文件，不增加摄像头以外的传感器，也不新增 Python 依赖。

| 编号 | 文档 | 用户能做什么 | 为什么现在值得做 |
|------|------|----------------|------------------|
| **A11** | [`recovery_design.md`](recovery_design.md) | 一段用力或紧张结束后，看心率和 RMSSD 多久回到这段开始前的水平 | 压力指数只描述“现在高不高”，不描述“休息有没有起作用” |
| **A13** | [`breathing_coach_design.md`](breathing_coach_design.md) | 跟着 6 次/分的视觉节拍呼吸，看脉搏间隔有没有跟上节拍 | 呼吸率已经在估，但没有闭环练习；这是 rPPG 最站得住的日常用法之一 |
| **A14** | [`session_review_design.md`](session_review_design.md) | 在本机翻多天的融合会话和袖带血压，而不是只看单次面板 | `PersonalBaseline` 已分早晚，但没有给人看的回顾 |
| **A15** | [`setup_coach_design.md`](setup_coach_design.md) | 开测前 8 秒检查脸大小、姿态、晃动和曝光，不过关就不记入样本 | 质量门现在在测量中途才失败，浪费整段采集 |

CamPulse（`web/`）只覆盖单次测量。A14 的浏览器部分只把已算出的摘要存进本机，不把 FacePhys 权重或血压模型搬进页面。

---

## 4. 明确不做

| 想法 | 决定 | 理由 |
|------|------|------|
| 摄像头血糖 | 不做 | [`glucose_design.md`](glucose_design.md) |
| 产品化血氧 | 默认不做 | [`spo2_design.md`](spo2_design.md)；无近红外，ISP 破坏计量 |
| 心律不齐 / 房颤筛查 | 不做 | 摄像头脉搏间隔噪声大于可诊断的早搏差异；假阳性伤害大 |
| 体温、补水、卡路里 | 不做 | 可见光人脸没有对应的选择性测量 |
| 微表情测谎 | 不做 | [`affect_design.md`](affect_design.md) 已排除微表情；本仓库禁止“你在撒谎”类断言 |
| 看别人、会议监控、考核 | 不做 | 状态推断只用于本人自我觉察 |
| 驾驶困倦报警 | 不做 | [`fatigue_personal_design.md`](fatigue_personal_design.md) |
| 用摄像头替代袖带的绝对血压 | 维持现状 | 只保留已有的个人袖带校准研究管线 |
| 系统级鼠标 | 不做 | [`eye_applications_design.md`](eye_applications_design.md) A7 |

---

## 5. 建议顺序

1. 做完 A10 的 S2（压力协议），否则 A11 没有稳定的“事件结束”标记。
2. A15 开测向导：短、纯规则、立刻提高后面所有采集的质量。
3. A14 会话回顾：不改实时环，先把已有 CSV / JSON 读出来。
4. A13 节拍器（开环 + 吻合分）。个人共振频率搜索放到 R3 之后。
5. A11 恢复曲线，接在压力协议的块边界上。

---

## 附录. 变更记录

| 版本 | 日期 | 说明 |
|------|------|------|
| v0.1 | 2026-11-13 | 索引已有文档；登记 A11、A13、A14、A15；写明不做清单 |

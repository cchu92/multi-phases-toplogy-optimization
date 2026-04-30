# Runbook

## 文档用途
- 本文件是跨 milestone 通用的轻量级执行手册。
- 它只保留每轮都应遵守的核心 SOP。
- 它不定义当前阶段目标；当前 scientific state 应写在 `research/Plan.md`。

## 每轮开始前
1. 阅读 `research/Spec.md`。
2. 阅读 `research/Plan.md`。
3. 阅读 `engineering/Code_Plan.md`。
4. 阅读 `research/Runbook.md`。
5. 确认当前激活 milestone 及冻结假设。
6. 判断本轮是文档、配置、代码还是实验回合。

## 核心执行原则
1. 从 `research/Plan.md` 的当前计划出发。
2. 优先修改最小必要对象。
3. 长期定义变化先改 `research/Spec.md`。
4. 当前阶段变化改 `research/Plan.md`。
5. 当前实现范围与验证路径改 `engineering/Code_Plan.md`。
6. 每次有意义改动后更新 `research/Log.md`。
7. 纯文档回合允许不跑实验，但要明确说明。

## AI 与人工分工
- AI 负责起草、实现、执行最小验证并整理证据。
- 人工负责 milestone、验收标准、预算和科研结论确认。

## Night Mode
- 如果项目需要 night mode，具体 SOP 写在 `research/Runbook_Night.md`。
- 本文件只保留入口关系，不展开具体 manifest 规则。

## 停止规则
- 完成一组连贯更新或一轮有意义实验后就停下。
- 若改动会改变长期定义、成功标准或测试集政策，应停下等待人工指示。

## 必要记录
- `research/Plan.md`：唯一的当前 scientific state。
- `engineering/Code_Plan.md`：唯一的当前 code execution state。
- `research/Log.md`：追加式历史记录。


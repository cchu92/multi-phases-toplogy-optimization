# (auto)-research-template

这个目录是一个可复制的新项目研究骨架。

## 如何开始
1. 复制本目录到新项目位置，并重命名为真实项目名。
2. 先替换这些核心占位符：
   - `AGENTS.md`
   - `research/Spec.md`
   - `research/Plan.md`
   - `engineering/Code_Plan.md`
3. 再补充运行环境、验证命令、配置路径、输出路径。
4. 真正开始做事前，先确认当前 milestone、成功标准和保护边界。

## 推荐启动顺序
- 先写 `research/Spec.md`：固定长期目标、验收口径、里程碑含义。
- 再写 `research/Plan.md`：定义当前阶段、当前 gap、退出条件。
- 再写 `engineering/Code_Plan.md`：定义当前实现计划和验证路径。
- 然后更新 `AGENTS.md`：补真实环境与入口命令。

## 目录说明
- `research/`: 长期定义、当前计划、执行规则、日志
- `engineering/`: 当前唯一 active 的代码执行计划
- `configs/`: 日常 case 与 night manifest
- `src/`: 代码实现
- `notebook/`: 交互式实验入口
- `tests/`: 测试入口
- `results/`: 日常输出
- `result/night_runs/`: night mode 输出

## 使用原则
- 长期定义改 `research/Spec.md`
- 当前 scientific state 改 `research/Plan.md`
- 当前实现计划改 `engineering/Code_Plan.md`
- 历史记录追加到 `research/Log.md`


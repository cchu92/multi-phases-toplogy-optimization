# Configs

## Canonical Cases

日常可复现实验、训练、分析或运行配置放在 `configs/cases/`。

建议原则：
- 一个 case 对应一个独立配置文件
- 文件命名可读、稳定、可比较
- 配置字段与项目代码中的配置加载器保持一致

## Night

`configs/night/` 用于 night mode manifest。

建议原则：
- 一个 manifest 对应一组 bounded 的夜间任务
- manifest 明确记录状态、基础配置、变体、预期输出与备注


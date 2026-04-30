# Runbook Night

## 文档用途
- 本文件定义 night mode 的具体 SOP。
- night mode 只用于白天协商后的局部参数探索、批量运行或自动化汇总。
- night mode 不得改变长期科研定义、milestone 含义、测试集政策或保护边界。

## 进入条件
- 用户明确要求进入 night mode。
- 当前任务是 bounded 的，且可通过 manifest 清晰描述。
- 用户已审核并明确 armed 某个 manifest。

## manifest 约定
- 建议路径：`configs/night/<task_name>.json`
- 建议状态流转：`draft -> armed -> running -> done`
- manifest 至少应包含：
  - `name`
  - `purpose`
  - `status`
  - `base_config`
  - `variants`
  - `expected_outputs`
  - `notes`

## 执行限制
- 不修改 `research/Spec.md`
- 不改变 `research/Plan.md` 中的方向性 scientific 结论
- 不修改核心算法或主系统定义，除非白天已明确授权
- 不把未审核 manifest 直接执行

## 结果要求
- 输出目录可追踪到 manifest 名称
- 保留原始结果、配置快照和简要汇总
- 第二天应能快速看懂“跑了什么、结论是什么、下一步建议是什么”

## 结束条件
- 预定 variants 全部跑完；或
- 命中停止条件；或
- 用户显式取消 night mode。


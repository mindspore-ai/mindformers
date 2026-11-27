---
name: mindformers-version-migration
description: 迁移 MindFormers 模型版本，检查配置、权重和并行兼容，完成验证与回退。
---

# MindFormers 模型版本迁移

## 1. 确认输入

从仓库、配置和日志确认模型、源/目标提交、推理/训练/精确续训、权重与固定样本、设备和并行拓扑。仅询问仍缺失且影响执行的信息。

核对两端模型实现与注册，以及配置中的 `model_type`/`architectures`。可用 `scripts/preflight.py --help` 检查模型标识和资产完整性；检索结果仍需实际加载验证，外部插件需另查。缺实现或权重时记录阻塞，不用名称相近的模型代替。

## 2. 保存基线并迁移

固定两端完整提交、依赖版本、输入与权重哈希、seed、dtype、batch/seq_len 和并行度。先运行旧版，约定精度与性能指标、样本和阈值。

按 [兼容性清单](references/mindformers.md) 检查差异，在独立目录或 worktree 修改。优先验证直接加载；需要转换时核对参数名、shape、dtype、别名和分片覆盖，解释所有 missing/unexpected keys。保留原始权重及旧环境。

精确续训还须恢复优化器、FP32主权重、学习率、步数、随机状态和数据位置；仅加载模型权重不能算等价续训。

## 3. 验证与回退

按 [验收规则](references/acceptance.md) 执行配置/加载、数值、训练/续训、目标拓扑、性能和回退测试。记录命令、退出码、日志与指标；失败后定位、修复并重测同一用例。受阻项保留未完成状态。

可用脚本生成并检查迁移记录（`SKILL_DIR` 为本 Skill 目录）：

```bash
python "$SKILL_DIR/scripts/migration_case.py" init --out "$CASE_DIR" \
  --model "$MODEL" --source "$SOURCE_COMMIT" --target "$TARGET_COMMIT" \
  --workload resume --distributed
python "$SKILL_DIR/scripts/migration_case.py" digest "$CASE_DIR/evidence/run.log"
python "$SKILL_DIR/scripts/migration_case.py" check "$CASE_DIR/case.json"
```

`--workload` 取 `inference`、`train` 或 `resume`；按实际情况设置 `--distributed`、`--topology-changed`。确认工作负载和拓扑后才将 `scope_confirmed` 设为 true。初始化拒绝覆盖已有目录。

填写 `case.json` 和 `record.md`。检查器校验记录、哈希与阈值，不能代替真实模型运行或实质审查。通过返回 `ACCEPTED`，否则返回 `INCOMPLETE`。

交付变更、复现命令、验证结论、回退步骤和剩余问题；明确区分工具测试通过与模型迁移通过。

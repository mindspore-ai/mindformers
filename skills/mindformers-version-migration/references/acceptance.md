# 验收规则

按实际工作负载选择检查项：

| 检查项 | 要求 |
|---|---|
| baseline | 固定提交、环境、输入与权重，保留旧版结果和预定阈值 |
| compatibility | 逐项解释配置、接口、tokenizer和数据语义差异 |
| implementation | 变更/转换及验证；直接兼容时保留核验记录 |
| load | 完整加载，核对键名、shape、dtype、别名及分片 |
| precision | 同输入同权重数值对比、非有限值检查、任务指标 |
| performance | 同环境/输入/拓扑，固定预热和重复次数，比较延迟/吞吐/内存 |
| rollback | 实际恢复旧代码、环境、配置和原权重，重跑最小用例 |
| train_step | 训练/续训必需：loss、梯度有限，参数实际更新 |
| resume | 精确续训必需：连续与恢复后逐步对比，核对优化器/主权重/RNG/步数/数据位置 |
| distributed | 多卡或拓扑变化必需：目标拓扑、各rank完整性、分片覆盖和重切分 |

精度阈值按模型、dtype与任务预定；同时关注绝对/相对误差和非有限值。跨拓扑或硬件改变时说明可比性。失败后保留原日志，追加修复与复测结果。

## 记录与脚本

脚本使用 Python 3.9+ 标准库。`init` 生成 schema_version=2 的案例。确认工作负载与拓扑后设置 `scope_confirmed: true`。

检查项状态取 `pending`、`blocked`、`fail`、`pass`；未通过项填写 `next_action`。通过项须附非空证据，路径相对案例目录，SHA-256由 `digest` 生成：

```json
{"status":"pass","evidence":[{"path":"evidence/run.log","sha256":"替换为实际哈希","kind":"measured"}],"metrics":[{"name":"max_abs_error","value":0.0002,"op":"<=","limit":0.001,"unit":"absolute"}],"next_action":""}
```

数值仅为格式示例。`precision`、`performance`、`resume` 至少需要一个有限数值指标；支持 `<=`、`>=`，全部指标须通过。

`measured` 表示真实执行/实际审阅；`dry_run`、`synthetic` 分别表示未执行的预演、人造数据，不能用于通过验收。所有已附证据均检查路径与哈希；哈希不能证明内容真实或指标充分。

- `ACCEPTED` / 退出码0：所需检查项通过。
- `INCOMPLETE` / 退出码1：存在未完成项、缺证据或阈值失败。
- 退出码2：输入格式错误。

检查器不执行模型命令；模型验收仍须审核原始结果。

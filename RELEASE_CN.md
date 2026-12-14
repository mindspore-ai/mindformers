## MindSpore Transformers 2.2.0 Release Notes

2.2.0 统一使用动态图（PyNative）运行训练和推理任务，新增 Xing4 模型适配，并扩展长序列训练、专家并行和权重转换能力。 本草稿以 `v2.1.0` 为基线，涵盖截至 2026-12-14 的 `r2.2.0` 快照 `8221cceb`。正式标签、发布日期和配套版本待发布确认。 [v2.1.0](https://atomgit.com/mindspore/mindformers/tree/v2.1.0) · [r2.2.0 快照 `8221cceb`](https://atomgit.com/mindspore/mindformers/commit/8221cceb94c27e49b10939161096b3f45b7d7b32) · [发布计划 RFC #2613](https://atomgit.com/mindspore/mindformers/issues/2613)

### 新特性

* **动态图训练与监控**

    * `training.use_skip_step_on_nan` 启用后，将非有限 loss 和梯度范数一并纳入跳步判定。累计和连续跳步次数写入 checkpoint，续训时一并恢复。压缩 EOD 训练增加日志。 [!8753](https://atomgit.com/mindspore/mindformers/merge_requests/8753) · [!8837](https://atomgit.com/mindspore/mindformers/merge_requests/8837)

* **DSA 长序列训练**

    * `dsa_indexer_layerwise_backward` 扩展到稠密预热和稀疏训练两个阶段，按层或按 IndexShare 分组提前反传 Indexer loss，及时释放激活，并适配 FSDP 的梯度归约和预取。MTP 层可以通过 `mtp_enable_dsa` 和 `mtp_enable_hyper_connections` 独立选择 DSA 和 mHC，省略时继承主干设置。 [!8877](https://atomgit.com/mindspore/mindformers/merge_requests/8877) · [!8878](https://atomgit.com/mindspore/mindformers/merge_requests/8878)

* **注意力算子与并行**

    * 新增 PyNative Kimi Delta Attention（KDA）融合后端，支持固定长度输入的张量并行和同步 Ulysses、Colossal、Hybrid 上下文并行。序列上下文并行路径要求 BF16、安全门控、注意力头维度 128 和分块大小 64，并依赖匹配的 HyperParallel 扩展与 FLA-NPU 算子包。 [RFC #2610](https://atomgit.com/mindspore/mindformers/issues/2610) · [!8872](https://atomgit.com/mindspore/mindformers/merge_requests/8872) · [!8881](https://atomgit.com/mindspore/mindformers/merge_requests/8881) · [!8912](https://atomgit.com/mindspore/mindformers/merge_requests/8912)
    * 通过 `moe_shared_expert_overlap` 将专家 All-to-All 通信与共享专家前向、反向计算重叠。在 `PP=1`、`EP>1` 且 dispatcher 为 `alltoall` 时，还可通过 `parallelism.expert_parallel_comm_overlap` 将 token 分发通信与路由准备计算重叠。 [!8883](https://atomgit.com/mindspore/mindformers/merge_requests/8883) · [!8880](https://atomgit.com/mindspore/mindformers/merge_requests/8880)

* **权重转换与迁移工具**

    * 支持 29B 和 285B 在 Hugging Face safetensors 与 MindFormers checkpoint 之间按层离线转换，可从带元数据的分布式 checkpoint 导出。导出后使用对应模型版本的 tokenizer 及自定义 Hugging Face 代码文件。 [转换指南](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/toolkit/weight_convert/xing4/README.md) · [!8971](https://atomgit.com/mindspore/mindformers/merge_requests/8971) · [!8973](https://atomgit.com/mindspore/mindformers/merge_requests/8973)
    * 离线工具支持将 Dense 和 MoE 专家的 LoRA 权重合入基座，可利用 `metadata.json` 重组混合并行保存的分片，并导出为单个 safetensors 文件。 [合并工具](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/mindformers/tools/transform_safetensors_lora.py) · [!8837](https://atomgit.com/mindspore/mindformers/merge_requests/8837)
    * 新增迁移 Skill，提供模型资产、配置、权重和并行参数的预检，以及验证结果和回退记录模板。 [RFC #2666](https://atomgit.com/mindspore/mindformers/issues/2666) · [!8984](https://atomgit.com/mindspore/mindformers/merge_requests/8984)

### 新模型

| 模型 | 规格 |
| --- | --- |
| Xing4.1-Preview（PyNative） | 285B。初步支持预训练和全参数监督微调。提供 4K 样例、指令数据打包脚本和 Arrow 校验，默认结构与公开 MindSpore 权重对齐。 [模型指南](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/configs/xing4/README.md) · [!8965](https://atomgit.com/mindspore/mindformers/merge_requests/8965) · [!8973](https://atomgit.com/mindspore/mindformers/merge_requests/8973) |
| Xing4（PyNative） | 29B。提供 4K 预训练样例，与 285B 共用 `Xing4ForCausalLM`。早期 TeleChat4 适配中的 `mindformers.models.telechat4_moe` 路径已迁至 `mindformers.models.xing4`。 [RFC #2662](https://atomgit.com/mindspore/mindformers/issues/2662) · [预训练配置](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/configs/xing4/pretrain_xing4_29b.yaml) · [!8965](https://atomgit.com/mindspore/mindformers/merge_requests/8965) |

### Bugfix

修复 LoRA 初始化随并行拓扑变化及断点续训精度偏差。仅保存可训练参数时补齐 MoE 路由状态，并在完整续训时恢复各 rank 的随机数状态。修复 Muon 对 MoE LoRA 参数的处理。 [!8860](https://atomgit.com/mindspore/mindformers/merge_requests/8860) · [!8868](https://atomgit.com/mindspore/mindformers/merge_requests/8868) · [!8846](https://atomgit.com/mindspore/mindformers/merge_requests/8846)

修复完整优化器续训时已恢复的 FP32 主权重被低精度权重覆盖的问题。流水线 checkpoint 现在记录 MoE 检测策略，完整续训时恢复该策略。对于已知按局部检测保存且缺少策略元数据的旧 checkpoint，首次完整续训可设置 `parallelism.pipeline_parallel_moe_detection: local`。 [!8859](https://atomgit.com/mindspore/mindformers/merge_requests/8859) · [!9006](https://atomgit.com/mindspore/mindformers/merge_requests/9006)

修复 MoE 和 Dense LoRA 合并时优化器状态过滤、张量形状及溢出校验的问题，并保护输入 checkpoint 分片免于被输出覆盖。 [!8970](https://atomgit.com/mindspore/mindformers/merge_requests/8970)

修复数据预处理时编码器初始化顺序错误、Hugging Face Dataset 映射缓存跨 rank 重复计算，以及上下文并行下非首流水线阶段重复切分输入的问题。 [!8902](https://atomgit.com/mindspore/mindformers/merge_requests/8902) · [!8912](https://atomgit.com/mindspore/mindformers/merge_requests/8912)

修复 Muon QK clipping 在 TND 布局下的注意力头统计错位，并接入 DSA 稠密和稀疏路径的统计。DeepSeek-V4 Pro Reduction 样例将 CP 从 1 调至 4、EP 从 8 调至 16，以缓解原配置的显存压力。 [!8840](https://atomgit.com/mindspore/mindformers/merge_requests/8840) · [!8961](https://atomgit.com/mindspore/mindformers/merge_requests/8961)

加固模型加载、本地权重路径检查和构建启动脚本。训练日志与落盘配置会脱敏 Hub token，CI 在执行 CANN 安装包前校验 SHA-256 摘要。修正安全声明中的文档和 CI 安装包链接。 [!8828](https://atomgit.com/mindspore/mindformers/merge_requests/8828) · [!9003](https://atomgit.com/mindspore/mindformers/merge_requests/9003) · [!9008](https://atomgit.com/mindspore/mindformers/merge_requests/9008)

### 变更说明

| 变更内容 | 变更说明 |
| --- | --- |
| 静态图下架 | 移除 `GRAPH_MODE` 的训练、评估和推理实现，以及 `use_legacy`、`research/`、静态图模型配置和基于 strategy 的权重处理及转换工具。依赖这些功能或历史静态图权重的作业，请继续使用对应的历史版本及其配套环境。 [实施 RFC #2639](https://atomgit.com/mindspore/mindformers/issues/2639) · [静态图归档标签](https://atomgit.com/mindspore/mindformers/tree/static-graph-final) · [!8892](https://atomgit.com/mindspore/mindformers/merge_requests/8892) · [!8989](https://atomgit.com/mindspore/mindformers/merge_requests/8989) · [!8994](https://atomgit.com/mindspore/mindformers/merge_requests/8994) |
| 启动入口 | 使用 `python run_mindformer.py --config <config.yaml>` 启动。脚本只接受 `--config` 和可选的 `--register_path`。从旧脚本中删除 `--mode 1` 等命令行覆盖参数。若旧 YAML 使用 `mode: 0` 或 `context.mode: 0`，请切换到该模型的 PyNative 配置。前向推理在 YAML 中设置 `run_mode: predict` 和 `inference`。DeepSeek-V3 1B 八卡样例改名为 `configs/deepseek3/pretrain_deepseek3_1b_8p.yaml`。 [!9005](https://atomgit.com/mindspore/mindformers/merge_requests/9005) |
| Python 导入 | `mindformers.pynative` 包已移除。将 `mindformers.pynative.trainer.Trainer` 更新为 `mindformers.trainer.Trainer`，并将旧的 `mindformers.pynative.config`、`distributed`、`callback` 和 `pet` 导入改为 `mindformers` 下的同名子包。DeepSeek-V3、DeepSeek-V4 和 Qwen3 的动态图实现改用统一的模型类名，例如 `Qwen3ForCausalLM`。Tokenizer 统一通过 Hugging Face `AutoTokenizer` 构建。 [!8988](https://atomgit.com/mindspore/mindformers/merge_requests/8988) · [!8997](https://atomgit.com/mindspore/mindformers/merge_requests/8997) · [!8998](https://atomgit.com/mindspore/mindformers/merge_requests/8998) · [!9000](https://atomgit.com/mindspore/mindformers/merge_requests/9000) · [!9002](https://atomgit.com/mindspore/mindformers/merge_requests/9002) · [!9004](https://atomgit.com/mindspore/mindformers/merge_requests/9004) · [!8894](https://atomgit.com/mindspore/mindformers/merge_requests/8894) |
| Python | 最低安装版本从 3.10 提升至 3.11。 [!9007](https://atomgit.com/mindspore/mindformers/merge_requests/9007) |
| 第三方依赖 | `transformers` 最低版本提高到 `5.25.0`，`datasets` 提高到 `5.1.0`。更新为 `tokenizers>=0.23.3`、`safetensors>=0.8.0`、`regex>=2025.10.22` 和 `jinja2>=3.1.6`，固定 `pyarrow==25.0.1`，新增 `pandas==2.2.3`。 [依赖清单](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/requirements.txt) · [!8876](https://atomgit.com/mindspore/mindformers/merge_requests/8876) · [!8828](https://atomgit.com/mindspore/mindformers/merge_requests/8828) · [!9007](https://atomgit.com/mindspore/mindformers/merge_requests/9007) |
| 运行环境 | 请按发布配套关系单独安装 MindSpore、HyperParallel、CANN 和昇腾驱动及固件。 |
| DSA IndexShare `dsa_index_topk_freq` | 改为 `dsa_indexer_topk_freq`。沿用原值。 [设计 RFC #2580](https://atomgit.com/mindspore/mindformers/issues/2580) · [!8814](https://atomgit.com/mindspore/mindformers/merge_requests/8814) |
| DSA IndexShare `dsa_index_skip_topk_offset` | 改为 `dsa_indexer_skip_topk_offset`。原值为 0 时继续使用 0，正整数加 1 以保持原分组。 |
| DSA IndexShare `dsa_index_share_loss` | 改为 `dsa_indexer_share_loss`。沿用原值。 |
| DSA IndexShare `dsa_index_share_topk_offload` | 改为 `dsa_indexer_share_topk_offload`。沿用原值。 |

### 贡献者

感谢在本次版本增量中提交合入 PR 的开发者。

@jimmyisme1、@lanshaozuishuai、@senzhen-town、@smallsilly、@wei_zhuoyi、@wujinyuan1、@zhangyihuiben、@zzzkeke

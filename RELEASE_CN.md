## MindSpore Transformers 2.2.0 Release Notes

以下为MindSpore Transformers套件2.2.0版本的变更日志，相较于2.1.0版本有以下关键新特性和bugfix。

### 新特性

* **动态图训练与监控**

    * 扩展 NaN/Inf 跳步保护。启用 `training.use_skip_step_on_nan` 后，若当前步的损失值或全局梯度范数为 NaN 或 Inf，`Trainer` 将跳过本次优化器更新。累计跳步次数和连续跳步次数随检查点保存，断点续训时自动恢复（[!8753](https://atomgit.com/mindspore/mindformers/pull/8753)）。
    * 新增压缩 EOD 掩码的启用日志，便于确认 TND 布局下的训练是否使用了压缩掩码（[!8837](https://atomgit.com/mindspore/mindformers/pull/8837)）。

* **DSA 长序列训练**

    * 将 DeepSeek 稀疏注意力（DSA）的逐层反向传播从稠密预热阶段扩展至稀疏训练阶段。启用 `dsa_indexer_layerwise_backward` 后，可按层或按 IndexShare 分组提前计算 Indexer 梯度并释放激活值，降低长序列训练的显存占用。该功能支持 FSDP 梯度归约和参数预取（[!8877](https://atomgit.com/mindspore/mindformers/pull/8877)）。
    * 多 Token 预测（MTP）层默认继承主干网络的 DSA 和 mHC 设置。通过 `mtp_enable_dsa` 和 `mtp_enable_hyper_connections` 可分别控制这两项功能。MTP 层只能启用主干网络已启用的功能（[!8878](https://atomgit.com/mindspore/mindformers/pull/8878)）。

* **注意力算子与并行优化**

    * 新增 [Kimi Delta Attention（KDA）融合算子](https://atomgit.com/mindspore/mindformers/issues/2610)，支持张量并行及同步 Ulysses、Colossal 和 Hybrid 上下文并行（[!8872](https://atomgit.com/mindspore/mindformers/pull/8872)、[!8881](https://atomgit.com/mindspore/mindformers/pull/8881)、[!8912](https://atomgit.com/mindspore/mindformers/pull/8912)）。
    * 优化 MoE 专家并行通信。使用 `alltoall` 分发器时，可通过 `model.moe_shared_expert_overlap` 将路由专家的 All-to-All 通信与共享专家的前向、反向计算重叠（[!8883](https://atomgit.com/mindspore/mindformers/pull/8883)）。
    * 在 `PP=1`、`EP>1` 且分发器为 `alltoall` 时，可通过 `parallelism.expert_parallel_comm_overlap` 将 Token 分发通信与路由准备计算重叠。若两项同时启用，则优先采用共享专家计算与通信重叠的方式（[!8880](https://atomgit.com/mindspore/mindformers/pull/8880)）。

* **权重转换与版本迁移**

    * 新增 [Xing4 权重转换工具](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/toolkit/weight_convert/xing4/README.md)，支持 29B 和 285B 模型在 Hugging Face safetensors 与 MindFormers 检查点之间双向转换。转换在 CPU 上逐层进行，导出分布式检查点时根据 `metadata.json` 重组权重分片。导出后请从对应版本的原始模型目录复制分词器文件和自定义 Python 文件（[!8971](https://atomgit.com/mindspore/mindformers/pull/8971)、[!8973](https://atomgit.com/mindspore/mindformers/pull/8973)）。
    * 新增 [LoRA 权重合并工具](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/mindformers/tools/transform_safetensors_lora.py)，支持将稠密层和 MoE 专家层的 LoRA 权重合入基座模型。工具可根据 `metadata.json` 重组混合并行训练保存的权重分片，并导出为单个 safetensors 文件（[!8837](https://atomgit.com/mindspore/mindformers/pull/8837)）。
    * 新增[模型版本迁移 Skill](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/skills/mindformers-version-migration/SKILL.md)，提供模型标识和文件完整性检查脚本，说明配置、权重和并行策略的兼容性检查方法，以及迁移验证和回退流程（[RFC #2666](https://atomgit.com/mindspore/mindformers/issues/2666)、[!8984](https://atomgit.com/mindspore/mindformers/pull/8984)）。

### 新模型

| 模型 | 规格 | 说明 |
| --- | --- | --- |
| [Xing4.1-Preview](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/README.md)（PyNative） | 285B | 初步支持预训练和全参数监督微调。提供适用于 4K 序列的[预训练](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/pretrain_xing4_285b.yaml)和[微调](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/finetune_xing4_285b.yaml)配置，以及[指令数据打包与 Arrow 数据校验脚本](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/toolkit/data_preprocess/xing4/pack_sft_data.py)（[!8965](https://atomgit.com/mindspore/mindformers/pull/8965)、[!8973](https://atomgit.com/mindspore/mindformers/pull/8973)）。 |
| Xing4（PyNative） | 29B | 提供 [4K 序列预训练配置](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/pretrain_xing4_29b.yaml)，支持直接加载 Hugging Face 权重及双向权重转换（[RFC #2662](https://atomgit.com/mindspore/mindformers/issues/2662)、[!8965](https://atomgit.com/mindspore/mindformers/pull/8965)、[!8971](https://atomgit.com/mindspore/mindformers/pull/8971)）。 |

### Bugfix

[!8792](https://atomgit.com/mindspore/mindformers/pull/8792) 修复启用 `calculate_per_token_loss` 后，微批次间有效 Token 数量不均导致梯度偏差的问题。梯度现按全局参与损失计算的 Token 总数归一化。

[!8859](https://atomgit.com/mindspore/mindformers/pull/8859)、[!9006](https://atomgit.com/mindspore/mindformers/pull/9006) 修复断点续训时低精度权重覆盖已恢复的 FP32 主权重，以及流水线并行训练中 MoE 检测策略与保存检查点时不一致的问题。

[!8860](https://atomgit.com/mindspore/mindformers/pull/8860)、[!8868](https://atomgit.com/mindspore/mindformers/pull/8868) 修复并行拓扑变化导致 LoRA 初始化结果不一致的问题。仅保存可训练参数时，检查点会保留 MoE 路由状态。恢复优化器状态时同步恢复各进程的随机数生成器状态，避免续训精度偏差。

[!8970](https://atomgit.com/mindspore/mindformers/pull/8970) 修复合并 LoRA 权重时优化器状态过滤不完整、张量形状和数值溢出校验不足的问题，并防止合并结果覆盖输入分片。

[!8846](https://atomgit.com/mindspore/mindformers/pull/8846)、[!8840](https://atomgit.com/mindspore/mindformers/pull/8840) 修复 Muon 优化器无法正确识别 MoE 专家层 LoRA 参数的问题。修正 TND 布局下 QK 裁剪统计量与注意力头的对应关系，补齐 DSA 稠密和稀疏阶段的统计。

[!8902](https://atomgit.com/mindspore/mindformers/pull/8902) 修复数据预处理时编码器初始化顺序错误，以及多个进程重复执行 Hugging Face 数据集映射的问题。

[!8858](https://atomgit.com/mindspore/mindformers/pull/8858)、[!8854](https://atomgit.com/mindspore/mindformers/pull/8854) 修复上下文并行下未打包的监督微调数据缺少 `position_ids` 导致训练失败的问题，以及流水线并行下切分 `actual_seq_len` 引发的类型错误。

[!8912](https://atomgit.com/mindspore/mindformers/pull/8912) 修复同时启用上下文并行和流水线并行时，第二个及后续流水线阶段重复切分输入的问题。

[!8961](https://atomgit.com/mindspore/mindformers/pull/8961) 将 [DeepSeek-V4 Pro Reduction 预训练样例](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/deepseek4/pretrain_deepseek4_pro_reduction.yaml)的上下文并行度从 1 调整为 4，专家并行度从 8 调整为 16，以解决原配置下显存不足的问题。

[!8828](https://atomgit.com/mindspore/mindformers/pull/8828)、[!9003](https://atomgit.com/mindspore/mindformers/pull/9003) 限制 `auto_register` 仅从 `REGISTER_PATH` 加载本地模块，加强本地权重路径和启动参数校验。持续集成环境在执行 CANN 安装包前校验其 SHA-256 摘要。

[!9008](https://atomgit.com/mindspore/mindformers/pull/9008) 修正[安全声明](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/docs/security_statement.md)中的文档和安装包链接。

### 变更说明

自 2.2.0 版本起，MindSpore Transformers 统一使用动态图（PyNative）执行训练和推理。从 2.1.0 升级时，请检查运行环境、启动脚本和模型配置。

| 变更内容 | 变更说明 |
| --- | --- |
| 静态图支持 | 移除静态图（`GRAPH_MODE`）训练、评估和推理功能，以及 `use_legacy`、`research/` 目录、静态图模型配置和基于切分策略的权重处理工具。依赖静态图的任务请继续使用对应的历史版本及配套环境。静态图代码归档于 `static-graph-final` 标签（[RFC #2639](https://atomgit.com/mindspore/mindformers/issues/2639)、[!8892](https://atomgit.com/mindspore/mindformers/pull/8892)、[!8989](https://atomgit.com/mindspore/mindformers/pull/8989)、[!8994](https://atomgit.com/mindspore/mindformers/pull/8994)）。 |
| 运行环境 | Python 最低版本由 3.10 提升至 3.11（[!9007](https://atomgit.com/mindspore/mindformers/pull/9007)）。`requirements.txt` 不再包含 MindSpore 和 HyperParallel，请单独安装，并确认与 CANN、昇腾驱动及固件版本兼容。 |
| 第三方依赖 | `transformers` 最低版本由 `5.3.0` 提升至 `5.25.0`，`datasets` 最低版本由 `5.0.1` 提升至 `5.1.0`。固定 `pyarrow==25.0.1`，新增 `pandas==2.2.3`。其他版本要求包括 `tokenizers>=0.23.3`、`safetensors>=0.8.0`、`regex>=2025.10.22` 和 `jinja2>=3.1.6`，详见[依赖清单](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/requirements.txt)（[!8876](https://atomgit.com/mindspore/mindformers/pull/8876)、[!8828](https://atomgit.com/mindspore/mindformers/pull/8828)、[!9007](https://atomgit.com/mindspore/mindformers/pull/9007)）。 |
| 启动命令 | [启动脚本](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/run_mindformer.py)仅接受必选参数 `--config` 和可选参数 `--register_path`。请从原启动命令中移除 `--mode 1` 等参数，使用 `python run_mindformer.py --config <config.yaml>` 启动（[!9005](https://atomgit.com/mindspore/mindformers/pull/9005)）。 |
| 任务配置 | 若旧配置包含 `mode: 0` 或 `context.mode: 0`，请改用对应模型的动态图配置。前向推理需在 YAML 文件中设置 `run_mode: predict` 并配置 `inference`。DeepSeek-V3 1B [八卡预训练配置](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/deepseek3/pretrain_deepseek3_1b_8p.yaml)已更名为 `pretrain_deepseek3_1b_8p.yaml`（[!9005](https://atomgit.com/mindspore/mindformers/pull/9005)）。 |
| Python 导入路径 | 移除 `mindformers.pynative` 包。请从 `mindformers.trainer` 导入 `Trainer`，并将 `mindformers.pynative` 下的 `config`、`distributed`、`callback` 和 `pet` 导入路径改为 `mindformers` 下的同名子包（[!9002](https://atomgit.com/mindspore/mindformers/pull/9002)、[!8997](https://atomgit.com/mindspore/mindformers/pull/8997)、[!8998](https://atomgit.com/mindspore/mindformers/pull/8998)、[!9000](https://atomgit.com/mindspore/mindformers/pull/9000)、[!9004](https://atomgit.com/mindspore/mindformers/pull/9004)）。 |
| 模型与分词器 | DeepSeek-V3、DeepSeek-V4 和 Qwen3 的模型类名移除 `PyNative` 前缀，例如将 `PyNativeQwen3ForCausalLM` 改为 `Qwen3ForCausalLM`。`build_tokenizer` 统一使用 Hugging Face `AutoTokenizer` 从本地目录加载分词器，可通过 `pretrained_model_dir` 指定目录（[!8988](https://atomgit.com/mindspore/mindformers/pull/8988)、[!8894](https://atomgit.com/mindspore/mindformers/pull/8894)）。 |
| KDA 融合算子 | 仅支持未打包的定长序列。请使用 BF16，将 `kda_safe_gate` 设为 `true`、`kda_chunk_size` 设为 `64`，并将 Key 和 Value 的单头维度均设为 128。需安装提供 `npu_chunk_kda` 的 HyperParallel 和配套的 FLA-NPU 算子包（[!8872](https://atomgit.com/mindspore/mindformers/pull/8872)）。 |
| 流水线并行续训 | 新训练任务默认使用 `global` 策略检测 MoE。恢复优化器状态时，优先使用检查点中记录的策略。若旧检查点未记录该策略，且确认保存时使用了 `local`，请在首次恢复优化器状态时设置 `parallelism.pipeline_parallel_moe_detection: local`（[!9006](https://atomgit.com/mindspore/mindformers/pull/9006)）。 |

如使用 DSA，请按下表更新 `model` 下的配置项。为保持原有 IndexShare 分组，需同步调整非零偏移量（[RFC #2580](https://atomgit.com/mindspore/mindformers/issues/2580)、[!8814](https://atomgit.com/mindspore/mindformers/pull/8814)、[!8877](https://atomgit.com/mindspore/mindformers/pull/8877)）。

| 2.1.0 配置项 | 2.2.0 配置项 | 迁移说明 |
| --- | --- | --- |
| `dsa_warmup_layerwise_backward` | `dsa_indexer_layerwise_backward` | 默认关闭。启用后同时适用于稠密预热和稀疏训练。 |
| `dsa_index_topk_freq` | `dsa_indexer_topk_freq` | 保持原值。 |
| `dsa_index_skip_topk_offset` | `dsa_indexer_skip_topk_offset` | 0 保持不变，正整数加 1。例如，将 2 改为 3。 |
| `dsa_index_share_loss` | `dsa_indexer_share_loss` | 保持原值。 |
| `dsa_index_share_topk_offload` | `dsa_indexer_share_topk_offload` | 保持原值。 |

### 贡献者

感谢在本次版本增量中提交合入 PR 的开发者。

@husichao、@jimmyisme1、@lanshaozuishuai、@senzhen-town、@smallsilly、@wei_zhuoyi、@wujinyuan1、@zhangyihuiben、@zzzkeke

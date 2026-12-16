## MindSpore Transformers 2.2.0 Release Notes

The following is the changelog for MindSpore Transformers 2.2.0 compared with 2.1.0, including key new features and bug fixes.

### New Features

* **PyNative Training and Monitoring**

    * Extended NaN/Inf detection to the training loss. With `training.use_skip_step_on_nan` enabled, `Trainer` skips the optimizer update if either the loss or the global gradient norm is NaN or infinite. Checkpoints now preserve both the total and consecutive skip counts across restarts ([!8753](https://atomgit.com/mindspore/mindformers/pull/8753)).
    * Added a log message to confirm when training with the TND layout uses compressed end-of-document (EOD) masks ([!8837](https://atomgit.com/mindspore/mindformers/pull/8837)).

* **Long-Sequence Training with DSA**

    * Extended layer-wise backpropagation for DeepSeek Sparse Attention (DSA) from dense warm-up to sparse training. With `dsa_indexer_layerwise_backward` enabled, the trainer computes indexer gradients and releases activations after each layer or IndexShare group to reduce peak memory use. This feature supports FSDP gradient reduction and parameter prefetching ([!8877](https://atomgit.com/mindspore/mindformers/pull/8877)).
    * Multi-token prediction (MTP) layers inherit the backbone's DSA and mHC settings by default. Use `mtp_enable_dsa` and `mtp_enable_hyper_connections` to disable either feature independently. MTP layers can enable a feature only if the backbone also enables it ([!8878](https://atomgit.com/mindspore/mindformers/pull/8878)).

* **Attention and Parallelism**

    * Added a [fused Kimi Delta Attention (KDA) operator](https://atomgit.com/mindspore/mindformers/issues/2610) with support for tensor parallelism and synchronous Ulysses, Colossal, and Hybrid context parallelism ([!8872](https://atomgit.com/mindspore/mindformers/pull/8872), [!8881](https://atomgit.com/mindspore/mindformers/pull/8881), [!8912](https://atomgit.com/mindspore/mindformers/pull/8912)).
    * With the `alltoall` dispatcher, enable `model.moe_shared_expert_overlap` to overlap All-to-All communication for routed experts with the forward and backward passes of shared experts ([!8883](https://atomgit.com/mindspore/mindformers/pull/8883)).
    * With `PP=1`, `EP>1`, and the `alltoall` dispatcher, enable `parallelism.expert_parallel_comm_overlap` to overlap token dispatch with routing preparation. Shared expert overlap takes precedence when both options are enabled ([!8880](https://atomgit.com/mindspore/mindformers/pull/8880)).

* **Weight Conversion and Version Migration**

    * Added [bidirectional weight conversion for Xing4](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/toolkit/weight_convert/xing4/README.md) between Hugging Face safetensors and MindFormers checkpoints for the 29B and 285B models. The tool processes one layer at a time on the CPU and uses `metadata.json` to reconstruct shards when exporting distributed checkpoints. After export, copy the tokenizer files and custom Python files from the matching source model directory ([!8971](https://atomgit.com/mindspore/mindformers/pull/8971), [!8973](https://atomgit.com/mindspore/mindformers/pull/8973)).
    * Added a [LoRA merge tool](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/mindformers/tools/transform_safetensors_lora.py) for dense layers and MoE experts. The tool uses `metadata.json` to reconstruct shards from mixed-parallel training, merges LoRA weights into the base model, and writes a single safetensors file ([!8837](https://atomgit.com/mindspore/mindformers/pull/8837)).
    * Added a [model version migration skill](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/skills/mindformers-version-migration/SKILL.md) with a script to check model identifiers and file completeness. The skill covers compatibility checks for configurations, weights, and parallelism strategies, along with validation and rollback procedures ([RFC #2666](https://atomgit.com/mindspore/mindformers/issues/2666), [!8984](https://atomgit.com/mindspore/mindformers/pull/8984)).

### New Models

| Model | Variant | Description |
| --- | --- | --- |
| [Xing4.1-Preview](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/README.md) (PyNative) | 285B | Preliminary support for pretraining and full-parameter supervised fine-tuning. Includes [pretraining](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/pretrain_xing4_285b.yaml) and [fine-tuning](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/finetune_xing4_285b.yaml) configurations for 4K sequences and a [script for packing instruction data and validating Arrow datasets](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/toolkit/data_preprocess/xing4/pack_sft_data.py) ([!8965](https://atomgit.com/mindspore/mindformers/pull/8965), [!8973](https://atomgit.com/mindspore/mindformers/pull/8973)). |
| Xing4 (PyNative) | 29B | Includes a [pretraining configuration for 4K sequences](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/xing4/pretrain_xing4_29b.yaml). Supports direct loading of Hugging Face weights and bidirectional weight conversion ([RFC #2662](https://atomgit.com/mindspore/mindformers/issues/2662), [!8965](https://atomgit.com/mindspore/mindformers/pull/8965), [!8971](https://atomgit.com/mindspore/mindformers/pull/8971)). |

### Bug Fixes

[!8792](https://atomgit.com/mindspore/mindformers/pull/8792) Fixed gradient normalization with `calculate_per_token_loss` enabled. Gradients are now normalized by the global number of tokens that contribute to the loss, so uneven token counts across micro-batches no longer skew the result.

[!8859](https://atomgit.com/mindspore/mindformers/pull/8859), [!9006](https://atomgit.com/mindspore/mindformers/pull/9006) Fixed two issues when resuming training. Low-precision weights could overwrite restored FP32 master weights, and the pipeline could use a different MoE detection policy from the one in effect when the checkpoint was saved.

[!8860](https://atomgit.com/mindspore/mindformers/pull/8860), [!8868](https://atomgit.com/mindspore/mindformers/pull/8868) Fixed inconsistent LoRA initialization across parallel topologies. Checkpoints that save only trainable parameters now also preserve MoE routing state. When resuming training, the trainer restores each rank's random number generator state along with optimizer states to prevent accuracy drift.

[!8970](https://atomgit.com/mindspore/mindformers/pull/8970) Fixed incomplete optimizer-state filtering and checks for tensor shapes and numerical overflow when merging LoRA weights. The merge tool now prevents output files from overwriting input shards.

[!8846](https://atomgit.com/mindspore/mindformers/pull/8846), [!8840](https://atomgit.com/mindspore/mindformers/pull/8840) Fixed an issue that prevented the Muon optimizer from recognizing LoRA parameters in MoE experts. Corrected the mapping of QK clipping statistics to attention heads in TND layout and enabled statistics collection in both dense and sparse DSA stages.

[!8902](https://atomgit.com/mindspore/mindformers/pull/8902) Fixed the encoder initialization order during data preprocessing and eliminated redundant Hugging Face dataset mapping across ranks.

[!8858](https://atomgit.com/mindspore/mindformers/pull/8858), [!8854](https://atomgit.com/mindspore/mindformers/pull/8854) Fixed failures during supervised fine-tuning when unpacked data lacked `position_ids` under context parallelism. Fixed a type error when slicing `actual_seq_len` under pipeline parallelism.

[!8912](https://atomgit.com/mindspore/mindformers/pull/8912) Fixed repeated input slicing on the second and subsequent pipeline stages when both context and pipeline parallelism are enabled.

[!8961](https://atomgit.com/mindspore/mindformers/pull/8961) Increased the degree of context parallelism from 1 to 4 and expert parallelism from 8 to 16 in the [DeepSeek-V4 Pro Reduction pretraining example](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/deepseek4/pretrain_deepseek4_pro_reduction.yaml) to address out-of-memory errors.

[!8828](https://atomgit.com/mindspore/mindformers/pull/8828), [!9003](https://atomgit.com/mindspore/mindformers/pull/9003) Restricted `auto_register` to local modules under `REGISTER_PATH` and strengthened validation of local weight paths and launcher arguments. CI now verifies SHA-256 checksums before running CANN installers.

[!9008](https://atomgit.com/mindspore/mindformers/pull/9008) Corrected documentation and installer links in the [security statement](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/docs/security_statement.md).

### Change Notes

Starting with 2.2.0, MindSpore Transformers uses PyNative mode for all training and inference. When upgrading from 2.1.0, review your runtime environment, launch scripts, and model configurations.

| Change | Description |
| --- | --- |
| Graph mode | Removed graph-mode (`GRAPH_MODE`) training, evaluation, and inference, along with `use_legacy`, the `research/` directory, graph-mode model configurations, and strategy-based checkpoint tools. For workloads that require graph mode, continue using the corresponding earlier release and its matching environment. The `static-graph-final` tag archives the graph-mode code ([RFC #2639](https://atomgit.com/mindspore/mindformers/issues/2639), [!8892](https://atomgit.com/mindspore/mindformers/pull/8892), [!8989](https://atomgit.com/mindspore/mindformers/pull/8989), [!8994](https://atomgit.com/mindspore/mindformers/pull/8994)). |
| Runtime environment | Raised the minimum Python version from 3.10 to 3.11 ([!9007](https://atomgit.com/mindspore/mindformers/pull/9007)). The `requirements.txt` file no longer includes MindSpore or HyperParallel. Install them separately and verify compatibility with CANN, the Ascend driver, and firmware. |
| Third-party dependencies | Raised the minimum version of `transformers` from `5.3.0` to `5.25.0` and that of `datasets` from `5.0.1` to `5.1.0`. Pinned `pyarrow==25.0.1` and added `pandas==2.2.3`. The [requirements file](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/requirements.txt) also specifies `tokenizers>=0.23.3`, `safetensors>=0.8.0`, `regex>=2025.10.22`, and `jinja2>=3.1.6` ([!8876](https://atomgit.com/mindspore/mindformers/pull/8876), [!8828](https://atomgit.com/mindspore/mindformers/pull/8828), [!9007](https://atomgit.com/mindspore/mindformers/pull/9007)). |
| Launch command | The [launcher](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/run_mindformer.py) accepts only the required `--config` argument and the optional `--register_path` argument. Remove legacy overrides such as `--mode 1` and run `python run_mindformer.py --config <config.yaml>` ([!9005](https://atomgit.com/mindspore/mindformers/pull/9005)). |
| Task configuration | For tasks using `mode: 0` or `context.mode: 0`, switch to the model's PyNative configuration. For forward inference, set `run_mode: predict` and configure the `inference` section in YAML. The [eight-device pretraining configuration for DeepSeek-V3 1B](https://atomgit.com/mindspore/mindformers/blob/r2.2.0/configs/deepseek3/pretrain_deepseek3_1b_8p.yaml) has been renamed to `pretrain_deepseek3_1b_8p.yaml` ([!9005](https://atomgit.com/mindspore/mindformers/pull/9005)). |
| Python imports | Removed the `mindformers.pynative` package. Import `Trainer` from `mindformers.trainer`. Update imports of `config`, `distributed`, `callback`, and `pet` to use the corresponding subpackages under `mindformers` ([!9002](https://atomgit.com/mindspore/mindformers/pull/9002), [!8997](https://atomgit.com/mindspore/mindformers/pull/8997), [!8998](https://atomgit.com/mindspore/mindformers/pull/8998), [!9000](https://atomgit.com/mindspore/mindformers/pull/9000), [!9004](https://atomgit.com/mindspore/mindformers/pull/9004)). |
| Models and tokenizers | Removed the `PyNative` prefix from the DeepSeek-V3, DeepSeek-V4, and Qwen3 model class names. For example, replace `PyNativeQwen3ForCausalLM` with `Qwen3ForCausalLM`. The `build_tokenizer` function now uses Hugging Face `AutoTokenizer` to load a tokenizer from a local directory. Specify the directory with `pretrained_model_dir` ([!8988](https://atomgit.com/mindspore/mindformers/pull/8988), [!8894](https://atomgit.com/mindspore/mindformers/pull/8894)). |
| Fused KDA | Only fixed-length, unpacked sequences are supported. Use BF16, set `kda_safe_gate` to `true` and `kda_chunk_size` to `64`, and set both key and value head dimensions to 128. Install a HyperParallel build that provides `npu_chunk_kda` and the matching FLA-NPU operators ([!8872](https://atomgit.com/mindspore/mindformers/pull/8872)). |
| Resuming pipeline training | New training runs use the `global` MoE detection policy by default. When restoring optimizer states, the trainer uses the policy recorded in the checkpoint. If a legacy checkpoint lacks this metadata and was saved with the `local` policy, set `parallelism.pipeline_parallel_moe_detection: local` the first time you restore optimizer states ([!9006](https://atomgit.com/mindspore/mindformers/pull/9006)). |

For models that use DSA, update the following options under `model`. Adjust nonzero offsets to preserve the original IndexShare groups ([RFC #2580](https://atomgit.com/mindspore/mindformers/issues/2580), [!8814](https://atomgit.com/mindspore/mindformers/pull/8814), [!8877](https://atomgit.com/mindspore/mindformers/pull/8877)).

| 2.1.0 option | 2.2.0 option | Migration instructions |
| --- | --- | --- |
| `dsa_warmup_layerwise_backward` | `dsa_indexer_layerwise_backward` | Disabled by default. When enabled, it applies to both dense warm-up and sparse training. |
| `dsa_index_topk_freq` | `dsa_indexer_topk_freq` | Keep the original value. |
| `dsa_index_skip_topk_offset` | `dsa_indexer_skip_topk_offset` | Leave 0 unchanged. Add 1 to positive values. For example, change 2 to 3. |
| `dsa_index_share_loss` | `dsa_indexer_share_loss` | Keep the original value. |
| `dsa_index_share_topk_offload` | `dsa_indexer_share_topk_offload` | Keep the original value. |

### Contributors

Thank you to the developers whose PRs were merged during this release cycle.

@husichao, @jimmyisme1, @lanshaozuishuai, @senzhen-town, @smallsilly, @wei_zhuoyi, @wujinyuan1, @zhangyihuiben, @zzzkeke

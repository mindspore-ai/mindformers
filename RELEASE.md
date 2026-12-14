## MindSpore Transformers 2.2.0 Release Notes

Version 2.2.0 runs training and inference exclusively in PyNative mode, adds Xing4 models, and extends long-sequence training, expert parallelism, and weight conversion. This draft covers changes from `v2.1.0` through the `r2.2.0` snapshot `8221cceb` as of December 14, 2026. The release tag, date, and compatibility matrix are pending confirmation. [v2.1.0](https://atomgit.com/mindspore/mindformers/tree/v2.1.0) · [r2.2.0 snapshot `8221cceb`](https://atomgit.com/mindspore/mindformers/commit/8221cceb94c27e49b10939161096b3f45b7d7b32) · [Release plan RFC #2613](https://atomgit.com/mindspore/mindformers/issues/2613)

### New Features

* **PyNative Training and Monitoring**

    * With `training.use_skip_step_on_nan` enabled, step skipping checks both loss and gradient norm for non-finite values. Checkpoints preserve the cumulative and consecutive skip counts for resume. Added logging for training with compressed EOD masks. [!8753](https://atomgit.com/mindspore/mindformers/merge_requests/8753) · [!8837](https://atomgit.com/mindspore/mindformers/merge_requests/8837)

* **DSA Long-Sequence Training**

    * Extended `dsa_indexer_layerwise_backward` to both dense warm-up and sparse training. The indexer loss backpropagates by layer or IndexShare group to release activations early, with support for FSDP gradient reduction and prefetching. MTP layers can configure DSA and mHC independently through `mtp_enable_dsa` and `mtp_enable_hyper_connections`. If omitted, these options inherit the backbone settings. [!8877](https://atomgit.com/mindspore/mindformers/merge_requests/8877) · [!8878](https://atomgit.com/mindspore/mindformers/merge_requests/8878)

* **Attention and Parallelism**

    * Added a fused PyNative Kimi Delta Attention (KDA) backend for fixed-length inputs with tensor parallelism and synchronous Ulysses, Colossal, and Hybrid context parallelism. The sequence context parallel path requires BF16, safe gating, head dimension 128, and chunk size 64, along with matching HyperParallel extensions and FLA-NPU operators. [RFC #2610](https://atomgit.com/mindspore/mindformers/issues/2610) · [!8872](https://atomgit.com/mindspore/mindformers/merge_requests/8872) · [!8881](https://atomgit.com/mindspore/mindformers/merge_requests/8881) · [!8912](https://atomgit.com/mindspore/mindformers/merge_requests/8912)
    * Use `moe_shared_expert_overlap` to overlap expert All-to-All communication with shared expert forward and backward computation. With `PP=1`, `EP>1`, and the `alltoall` dispatcher, `parallelism.expert_parallel_comm_overlap` can also overlap token dispatch with routing preparation. [!8883](https://atomgit.com/mindspore/mindformers/merge_requests/8883) · [!8880](https://atomgit.com/mindspore/mindformers/merge_requests/8880)

* **Weight Conversion and Migration Tools**

    * The 29B and 285B variants support layer-wise offline conversion between Hugging Face safetensors and MindFormers checkpoints, including export from distributed checkpoints with metadata. Use the tokenizer and custom Hugging Face code files from the corresponding source model version with the exported weights. [Conversion guide](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/toolkit/weight_convert/xing4/README.md) · [!8971](https://atomgit.com/mindspore/mindformers/merge_requests/8971) · [!8973](https://atomgit.com/mindspore/mindformers/merge_requests/8973)
    * The offline tool merges Dense and MoE expert LoRA weights into the base model, reconstructs checkpoint shards from mixed-parallel training using `metadata.json`, and writes a single safetensors file. [Merge tool](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/mindformers/tools/transform_safetensors_lora.py) · [!8837](https://atomgit.com/mindspore/mindformers/merge_requests/8837)
    * Added a migration skill with preflight checks for model assets, configuration, weights, and parallelism, plus a template for recording validation and rollback details. [RFC #2666](https://atomgit.com/mindspore/mindformers/issues/2666) · [!8984](https://atomgit.com/mindspore/mindformers/merge_requests/8984)

### New Models

| Model | Variants |
| --- | --- |
| Xing4.1-Preview (PyNative) | 285B. Preliminary support for pretraining and full-parameter supervised fine-tuning. Includes 4K examples, instruction data packing, and Arrow validation. The default architecture matches the published MindSpore weights. [Model guide](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/configs/xing4/README.md) · [!8965](https://atomgit.com/mindspore/mindformers/merge_requests/8965) · [!8973](https://atomgit.com/mindspore/mindformers/merge_requests/8973) |
| Xing4 (PyNative) | 29B. Includes a 4K pretraining example and shares `Xing4ForCausalLM` with the 285B variant. The initial TeleChat4 integration moved from `mindformers.models.telechat4_moe` to `mindformers.models.xing4`. [RFC #2662](https://atomgit.com/mindspore/mindformers/issues/2662) · [Pretraining configuration](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/configs/xing4/pretrain_xing4_29b.yaml) · [!8965](https://atomgit.com/mindspore/mindformers/merge_requests/8965) |

### Bug Fixes

Fixed topology-dependent LoRA initialization and resume accuracy drift. Trainable-only checkpoints now include mutable MoE routing state, and full resume restores each rank's RNG state. Fixed Muon handling of MoE LoRA parameters. [!8860](https://atomgit.com/mindspore/mindformers/merge_requests/8860) · [!8868](https://atomgit.com/mindspore/mindformers/merge_requests/8868) · [!8846](https://atomgit.com/mindspore/mindformers/merge_requests/8846)

Fixed low-precision weights overwriting restored FP32 master weights during full optimizer resume. Pipeline checkpoints now record the MoE detection policy and restore it during full resume. For a legacy checkpoint known to use local detection and lacking policy metadata, set `parallelism.pipeline_parallel_moe_detection: local` on the first full resume. [!8859](https://atomgit.com/mindspore/mindformers/merge_requests/8859) · [!9006](https://atomgit.com/mindspore/mindformers/merge_requests/9006)

Fixed optimizer-state filtering, shape checks, and overflow validation during Dense and MoE LoRA merging. The tool now protects input checkpoint shards from being overwritten by the output. [!8970](https://atomgit.com/mindspore/mindformers/merge_requests/8970)

Fixed encoder initialization in dataset preprocessing, redundant Hugging Face Dataset mapping across ranks, and repeated input slicing on non-first pipeline stages when context parallelism is active. [!8902](https://atomgit.com/mindspore/mindformers/merge_requests/8902) · [!8912](https://atomgit.com/mindspore/mindformers/merge_requests/8912)

Fixed Muon QK clipping statistics for attention heads in TND layout and enabled statistics collection for both dense and sparse DSA. The DeepSeek-V4 Pro Reduction example changes CP from 1 to 4 and EP from 8 to 16 to address memory pressure in the previous configuration. [!8840](https://atomgit.com/mindspore/mindformers/merge_requests/8840) · [!8961](https://atomgit.com/mindspore/mindformers/merge_requests/8961)

Hardened model loading, local checkpoint path validation, and build and launch scripts. Training logs and saved configurations redact Hub tokens, and CI verifies SHA-256 digests before running CANN installers. Fixed documentation and CI package links in the security statement. [!8828](https://atomgit.com/mindspore/mindformers/merge_requests/8828) · [!9003](https://atomgit.com/mindspore/mindformers/merge_requests/9003) · [!9008](https://atomgit.com/mindspore/mindformers/merge_requests/9008)

### Change Notes

| Change | Description |
| --- | --- |
| Static graph removal | Removed `GRAPH_MODE` training, evaluation, and inference, along with `use_legacy`, the `research/` directory, static graph model configurations, and strategy-based checkpoint handling and conversion tools. For jobs that depend on these features or historical static graph weights, use the corresponding earlier release and its matching environment. [Implementation RFC #2639](https://atomgit.com/mindspore/mindformers/issues/2639) · [Graph-mode archive tag](https://atomgit.com/mindspore/mindformers/tree/static-graph-final) · [!8892](https://atomgit.com/mindspore/mindformers/merge_requests/8892) · [!8989](https://atomgit.com/mindspore/mindformers/merge_requests/8989) · [!8994](https://atomgit.com/mindspore/mindformers/merge_requests/8994) |
| Launcher | Run `python run_mindformer.py --config <config.yaml>`. The launcher accepts `--config` and the optional `--register_path`. Remove `--mode 1` and other legacy CLI overrides from launch scripts. If an older YAML uses `mode: 0` or `context.mode: 0`, switch to the PyNative configuration for that model. For forward inference, set `run_mode: predict` and supply the `inference` section. The eight-device DeepSeek-V3 1B example is now `configs/deepseek3/pretrain_deepseek3_1b_8p.yaml`. [!9005](https://atomgit.com/mindspore/mindformers/merge_requests/9005) |
| Python imports | The `mindformers.pynative` package has been removed. Import `Trainer` from `mindformers.trainer` and switch the old `mindformers.pynative.config`, `distributed`, `callback`, and `pet` imports to the corresponding subpackages under `mindformers`. DeepSeek-V3, DeepSeek-V4, and Qwen3 use unified model class names such as `Qwen3ForCausalLM`. Tokenizer construction uses Hugging Face `AutoTokenizer`. [!8988](https://atomgit.com/mindspore/mindformers/merge_requests/8988) · [!8997](https://atomgit.com/mindspore/mindformers/merge_requests/8997) · [!8998](https://atomgit.com/mindspore/mindformers/merge_requests/8998) · [!9000](https://atomgit.com/mindspore/mindformers/merge_requests/9000) · [!9002](https://atomgit.com/mindspore/mindformers/merge_requests/9002) · [!9004](https://atomgit.com/mindspore/mindformers/merge_requests/9004) · [!8894](https://atomgit.com/mindspore/mindformers/merge_requests/8894) |
| Python | Raised the minimum Python version from 3.10 to 3.11. [!9007](https://atomgit.com/mindspore/mindformers/merge_requests/9007) |
| Third-party dependencies | Raised the minimum versions of `transformers` to `5.25.0` and `datasets` to `5.1.0`. Updated requirements to `tokenizers>=0.23.3`, `safetensors>=0.8.0`, `regex>=2025.10.22`, and `jinja2>=3.1.6`, pinned `pyarrow==25.0.1`, and added `pandas==2.2.3`. [Requirements](https://atomgit.com/mindspore/mindformers/blob/8221cceb94c27e49b10939161096b3f45b7d7b32/requirements.txt) · [!8876](https://atomgit.com/mindspore/mindformers/merge_requests/8876) · [!8828](https://atomgit.com/mindspore/mindformers/merge_requests/8828) · [!9007](https://atomgit.com/mindspore/mindformers/merge_requests/9007) |
| Runtime dependencies | Install MindSpore, HyperParallel, CANN, and the Ascend driver and firmware separately using the release compatibility matrix. |
| DSA IndexShare `dsa_index_topk_freq` | Rename to `dsa_indexer_topk_freq`. Keep the value. [Design RFC #2580](https://atomgit.com/mindspore/mindformers/issues/2580) · [!8814](https://atomgit.com/mindspore/mindformers/merge_requests/8814) |
| DSA IndexShare `dsa_index_skip_topk_offset` | Rename to `dsa_indexer_skip_topk_offset`. Keep 0 as 0 and add 1 to a positive value to preserve the grouping. |
| DSA IndexShare `dsa_index_share_loss` | Rename to `dsa_indexer_share_loss`. Keep the value. |
| DSA IndexShare `dsa_index_share_topk_offload` | Rename to `dsa_indexer_share_topk_offload`. Keep the value. |

### Contributors

Thank you to the developers whose PRs were merged during this release cycle.

@jimmyisme1, @lanshaozuishuai, @senzhen-town, @smallsilly, @wei_zhuoyi, @wujinyuan1, @zhangyihuiben, @zzzkeke

# 兼容性检查

固定源/目标完整提交，比较模型实现、配置及调用链中的公共组件。先确认下列入口在对应提交中存在，再沿调用链检查。

| 检查面 | 关注内容 | 检索入口 |
|---|---|---|
| 实现与配置 | 模型构建、配置字段/默认值、配置解析与入口参数 | `mindformers/models/`、`mindformers/pynative/config/`、`mindformers/pynative/trainer/`、`run_mindformer.py` |
| 数学语义 | QKV/GQA、RoPE、Norm、mask、残差精度、共享嵌入、MoE | `mindformers/pynative/base_models/`、`mindformers/pynative/transformers/`、`mindformers/parallel_core/` |
| 权重 | 参数名、shape/dtype、拼接/重排、别名、分片与去冗余 | `mindformers/checkpoint/`、`toolkit/safetensors/` |
| 并行 | TP/PP/EP/CP/DP、优化器布局、拓扑变化和重切分 | `mindformers/pynative/distributed/`、`mindformers/checkpoint/layout_adapter.py` |
| 续训 | 优化器、主权重、计步、学习率、随机状态、数据游标 | `mindformers/checkpoint/`、`mindformers/pynative/trainer/trainer.py` |
| 环境 | MindSpore/CANN/驱动/HyperParallel配套及实际导入路径 | `requirements.txt`、`setup.py` |

通过 `python run_mindformer.py --config <config.yaml>` 启动，运行参数写入配置文件；依据目标提交的配置定义和 Trainer 实现核对字段语义。

- 同架构更新先尝试直接加载，所有缺失/新增参数逐项解释。
- 词表、层数、head_dim或专家数变化可能改变模型结构，不能靠reshape或截断假装兼容。
- 版本号相同也可能接口不同；需要时同时固定依赖的源码提交。
- 测试配置可能有假callback或仅权重加载选项，使用前逐项核实。
- 权重导出/中转可能丢失优化器、别名和并行布局，不能据此宣称精确续训。

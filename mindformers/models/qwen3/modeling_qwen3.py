# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen3 models' APIs."""
from mindspore import Tensor

from mindformers.distributed import register_parallelize
from mindformers.base_models.gpt.parallelize import parallelize_gptmodel
from mindformers.parallel_core.transformer_config import TransformerConfig
from mindformers.base_models.gpt.gpt_model import GPTModel
from mindformers.base_models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from mindformers.parallel_core.utils.model_mixin import TrainModelMixin
from mindformers.tools.register import MindFormerModuleType, MindFormerRegister

from .configuration_qwen3 import Qwen3Config
from .utils import Qwen3PreTrainedModel


__all__ = ['Qwen3ForCausalLM']


@MindFormerRegister.register(MindFormerModuleType.MODELS, search_names=Qwen3Config.model_type)
@register_parallelize(parallelize_gptmodel)
class Qwen3ForCausalLM(TrainModelMixin, Qwen3PreTrainedModel):
    """
    Qwen3 causal language model for training.

    Args:
        config (Qwen3Config): Configuration for the Qwen3 model.
        **kwargs (Any): Optional pipeline stage settings. Supported keys are ``pre_process``, ``post_process``,
            ``layer_start``, ``layer_end``, ``stage_idx`` and ``vp_size``.

    Returns:
        A Qwen3 model instance.

    :rtype: Qwen3ForCausalLM
    """

    def __init__(self, config: Qwen3Config, **kwargs):
        super().__init__(config, auto_prefix=False)
        config: TransformerConfig = self.convert_to_transformer_config(self.config)

        self.model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_local_spec(
                normalization=config.normalization,
                qk_layernorm=True,
            ),
            vocab_size=config.vocab_size,
            max_sequence_length=config.max_position_embeddings,
            position_embedding_type=config.position_embedding_type,
            rotary_base=config.rotary_base,
            share_embeddings_and_output_weights=config.tie_word_embeddings,
            pre_process=kwargs.get("pre_process", True),
            post_process=config.post_process and kwargs.get("post_process", True),
            layer_start=kwargs.get("layer_start", 0),
            layer_end=kwargs.get("layer_end", None),
            stage_idx=kwargs.get("stage_idx", 0),
            vp_size=kwargs.get("vp_size", 1),
        )

    def construct(
            self,
            stage_input: Tensor = None,
            position_ids: Tensor = None,
            attention_mask: Tensor = None,
            decoder_input: Tensor = None,
            labels: Tensor = None,
            loss_mask=None,
            actual_seq_len=None,
            *,
            input_ids: Tensor = None,
    ):
        """Accept positional token IDs or the pipeline's positional activation."""
        if input_ids is None:
            input_ids = stage_input
        elif decoder_input is None:
            decoder_input = stage_input
        return self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=decoder_input,
            labels=labels,
            loss_mask=loss_mask,
            actual_seq_len=actual_seq_len
        )

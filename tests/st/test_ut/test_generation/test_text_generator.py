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
"""Generation cache layout follows the model configuration without static parallel state."""

from types import SimpleNamespace
from unittest.mock import Mock

import mindspore as ms
import pytest

from mindformers.generation.text_generator import GenerationMixin


def _make_generator(**config_overrides):
    """Isolate cache layout decisions from model execution and device allocation."""
    config = SimpleNamespace(
        num_attention_heads=8, num_query_groups=8, hidden_size=64,
        tensor_model_parallel_size=1, num_blocks=2, block_size=4,
        multi_latent_attention=False, kv_lora_rank=4, qk_pos_emb_head_dim=2,
    )
    for name, value in config_overrides.items():
        setattr(config, name, value)
    generator = GenerationMixin.__new__(GenerationMixin)
    generator.key_cache = None
    generator.value_cache = None
    generator.get_gpt_model = Mock(return_value=SimpleNamespace(config=config))
    generator._generate_kv_cache = Mock(return_value=(
        [ms.Tensor([1.0], ms.float32)], [ms.Tensor([2.0], ms.float32)],
    ))
    return generator, config


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("heads,groups,tp,local_groups", [
    (8, 8, 1, 8), (8, 4, 2, 2), (8, 1, 4, 1),
])
def test_kv_cache_uses_configured_tensor_parallel_size(heads, groups, tp, local_groups):
    """Cover MHA, GQA and replicated KV heads with no static group initialization."""
    generator, config = _make_generator(
        num_attention_heads=heads, num_query_groups=groups,
        tensor_model_parallel_size=tp,
    )
    generator._set_kv_cache()
    generator._generate_kv_cache.assert_called_once_with(config, (2, 4, local_groups, 8), False)
    assert generator.key_cache is not None
    assert generator.value_cache is not None
    generator._set_kv_cache()
    assert generator._generate_kv_cache.call_count == 1


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("tp,use_ringmla", [(8, True), (16, False)])
def test_mla_cache_uses_same_configured_tp_for_ring_threshold(tp, use_ringmla):
    """Ring MLA's TP=16 boundary agrees with the cache partition configuration."""
    generator, config = _make_generator(
        tensor_model_parallel_size=tp, multi_latent_attention=True,
    )
    generator.use_fused_mla = True
    generator._set_kv_cache()
    generator._generate_kv_cache.assert_called_once_with(config, (2, 4, 1, 6), use_ringmla)
    assert (generator.value_cache is not None) == use_ringmla


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_kv_cache_rejects_nondivisible_head_groups():
    """The shared divide helper preserves cache-layout validation."""
    generator, _ = _make_generator(num_query_groups=3, tensor_model_parallel_size=2)
    with pytest.raises(ValueError, match="3 is not divisible by 2"):
        generator._set_kv_cache()
    generator._generate_kv_cache.assert_not_called()

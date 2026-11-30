# Copyright 2025 Huawei Technologies Co., Ltd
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
"""Test FusedNorm with various configurations"""
import pytest
import mindspore as ms
from mindspore import context
import numpy as np
from mindformers.parallel_core.transformer_config import TransformerConfig
from mindformers.pynative.layers.layer_norm import get_norm_cls as get_pynative_norm_cls
from .data_gen_utils import get_init_params


# pylint: disable=attribute-defined-outside-init
class TestFusedNorm:
    """A test class for testing Fused Norm"""

    def setup_method(self):
        """Setup method to prepare test environment"""
        init_params = get_init_params()
        # Use the same deterministic input for the layer and NumPy reference.
        self.inputs = ms.Tensor(init_params.get("inputs"), dtype=ms.float32)

    def run_norm(self, normalization: str, dtype: str, hidden_size=32):
        """Run the PyNative layer and return its output and numerical reference."""
        context.set_context(mode=context.PYNATIVE_MODE)

        # Update config with current dtype - both params_dtype and layernorm_compute_dtype are set to the same value
        config = TransformerConfig(
            normalization=normalization,
            params_dtype=dtype,
            layernorm_compute_dtype=dtype,
            num_layers=1,
            num_attention_heads=2
        )
        norm_cls = get_pynative_norm_cls(normalization=normalization, fused_norm=True)
        norm = norm_cls(dim=hidden_size, compute_dtype=config.layernorm_compute_dtype)
        norm.reset_parameter()

        # Use the same input, cast to appropriate dtype if needed
        # For bfloat16, cast the input to bfloat16 before passing to norm
        if dtype == 'bfloat16':
            inputs = ms.ops.cast(self.inputs, ms.bfloat16)
        else:
            inputs = self.inputs

        output = norm(inputs).astype(ms.float32).asnumpy()
        reference_input = inputs.astype(ms.float32).asnumpy()
        if normalization == "LayerNorm":
            centered = reference_input - reference_input.mean(axis=-1, keepdims=True)
            reference = centered / np.sqrt((centered ** 2).mean(axis=-1, keepdims=True) + norm.eps)
        else:
            reference = reference_input / np.sqrt((reference_input ** 2).mean(axis=-1, keepdims=True) + norm.eps)
        return output, reference

    @pytest.mark.level0
    @pytest.mark.platform_arm_ascend910b_training
    @pytest.mark.env_onecard
    @pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
    @pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
    def test_norm_precision(self, normalization: str, dtype: str):
        """Compare PyNative normalization against NumPy for both compute dtypes."""
        output, reference = self.run_norm(normalization, dtype)
        tolerance = 1e-2 if dtype == "bfloat16" else 1e-5
        np.testing.assert_allclose(output, reference, rtol=tolerance, atol=tolerance)

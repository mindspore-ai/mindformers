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
"""Tests for LoRA safetensors merge behavior."""
import json
from pathlib import Path
import stat
from unittest import mock

import numpy as np
import pytest
import mindspore as ms
from safetensors.numpy import load_file, save_file

from mindformers.tools import transform_safetensors_lora as lora_transform
from mindformers.checkpoint.metadata import save_metadata
from mindformers.checkpoint.safetensors_utils import load_safetensors_file
from mindformers.checkpoint.sharded_tensor import build_sharded_tensor


def _write_checkpoint(path, params, streamed):
    if streamed:
        save_file(params, str(path))
    else:
        path.mkdir()
        first_name, *other_names = params
        save_file({first_name: params[first_name]}, str(path / "model-1.safetensors"))
        save_file({name: params[name] for name in other_names}, str(path / "model-2.safetensors"))
    return str(path)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("optimizer_adapter_suffixes", [
    (), ("lora_A.weight",), ("lora_A.weight", "lora_B.weight"),
])
def test_merge_paths_discard_optimizer_state(tmp_path, optimizer_adapter_suffixes):
    """Both routes remove optimizer state and keep parameters with similar names."""
    untouched = {
        "layer.bias": np.array([2, 3], dtype=np.float32),
        "model.opt.momentum": np.array([7, 11], dtype=np.float32),
        "state.opt.weight": np.array([13, 17], dtype=np.float32),
        "adam_model.weight": np.array([19, 23], dtype=np.float32),
        "adam_value.weight": np.array([29, 31], dtype=np.float32),
    }
    params = {
        "layer.weight": np.zeros((2, 2), dtype=np.float32),
        "layer.lora_A.weight": np.ones((1, 2), dtype=np.float32),
        "layer.lora_B.weight": np.ones((2, 1), dtype=np.float32),
        "model.opt.weight": np.full((2, 2), 3, dtype=np.float32),
        "model.opt.lora_A.weight": np.ones((1, 2), dtype=np.float32),
        "model.opt.lora_B.weight": np.ones((2, 1), dtype=np.float32),
        "layer.weight.opt.momentum": np.zeros((2, 2), dtype=np.float32),
        "model.opt.weight.opt.momentum": np.zeros((2, 2), dtype=np.float32),
        **untouched,
    }
    for prefix in ("adam_m.", "adam_v.", "state.opt."):
        params[prefix + "layer.weight"] = np.zeros((2, 2), dtype=np.float32)
        for suffix in optimizer_adapter_suffixes:
            params[prefix + "layer." + suffix] = params["layer." + suffix].copy()
    single_shard = _write_checkpoint(tmp_path / "source.safetensors", params, streamed=True)
    multiple_shards = _write_checkpoint(tmp_path / "shards", params, streamed=False)
    with mock.patch.object(lora_transform, "_stream_merge_single_file",
                           wraps=lora_transform._stream_merge_single_file) as stream_merge, \
            mock.patch.object(lora_transform, "_load_checkpoint_params",
                              wraps=lora_transform._load_checkpoint_params) as full_load:
        stream_file = lora_transform.merge_lora(single_shard, str(tmp_path / "stream"), lora_alpha=1)
        stream_merge.assert_called_once()
        full_load.assert_not_called()
        full_file = lora_transform.merge_lora(multiple_shards, str(tmp_path / "full"), lora_alpha=1)
        stream_merge.assert_called_once()
        full_load.assert_called_once()

    expected = {
        "layer.weight": np.ones((2, 2), dtype=np.float32),
        "model.opt.weight": np.full((2, 2), 4, dtype=np.float32),
        **untouched,
    }
    for output in (stream_file, full_file):
        merged = load_safetensors_file(output)
        assert set(merged) == set(expected)
        for name, value in expected.items():
            np.testing.assert_array_equal(merged[name], value)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_separate_adapter_merge_preserves_moe_routing_state(tmp_path, monkeypatch):
    """Adapter routing state overrides stale base values in a merged export."""
    weight_prefix = "model.layers.0.mlp.linear"
    weight_name = f"{weight_prefix}.weight"
    lora_a_name = f"{weight_prefix}.lora_A.weight"
    lora_b_name = f"{weight_prefix}.lora_B.weight"
    expert_bias_name = "model.layers.0.mlp.router.expert_bias"
    tokens_name = "model.layers.0.mlp.router.tokens_per_expert"
    base_params = {
        weight_name: np.zeros((2, 2), dtype=np.float32),
        expert_bias_name: np.zeros(2, dtype=np.float32),
        tokens_name: np.zeros(2, dtype=np.int64),
    }
    adapter_params = {
        lora_a_name: np.ones((1, 2), dtype=np.float32),
        lora_b_name: np.ones((2, 1), dtype=np.float32),
        expert_bias_name: np.array([0.2, -0.2], dtype=np.float32),
        tokens_name: np.array([7, 9], dtype=np.int64),
    }
    dtypes = {
        weight_name: ms.float32,
        lora_a_name: ms.float32,
        lora_b_name: ms.float32,
        expert_bias_name: ms.float32,
        tokens_name: ms.int64,
    }

    def fake_load(path, out_file):
        assert out_file == str(tmp_path / "merged.safetensors")
        params = base_params if path == "base" else adapter_params
        return params.copy(), {name: dtypes[name] for name in params}, [path]

    saved = {}
    monkeypatch.setattr(lora_transform, "_read_adapter_config", lambda _: lora_transform.AdapterConfig(
        {"lora_alpha": 1}, None, None))
    monkeypatch.setattr(lora_transform, "_load_checkpoint_params", fake_load)
    monkeypatch.setattr(lora_transform, "_atomic_save_checkpoint", lambda values, _: saved.update(
        {item["name"]: item["data"].asnumpy() for item in values}))

    lora_transform.merge_lora(
        base_ckpt_path="base",
        adapter_ckpt_path="adapter",
        dst_ckpt_path=str(tmp_path / "merged"),
    )

    np.testing.assert_allclose(saved[expert_bias_name], adapter_params[expert_bias_name])
    np.testing.assert_array_equal(saved[tokens_name], adapter_params[tokens_name])
    assert lora_a_name not in saved
    assert lora_b_name not in saved


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("streamed", [False, True], ids=["multi-shard", "single-file"])
@pytest.mark.parametrize("base_value", [60000, 65504], ids=["finite", "overflow"])
def test_merge_checks_finite_storage_range(tmp_path, streamed, base_value):
    """Both backends validate FP32 results before writing FP16 weights."""
    params = {
        "layer.weight": np.full((2, 2), base_value, dtype=np.float16),
        "layer.lora_A.weight": np.full((1, 2), 2, dtype=np.float16),
        "layer.lora_B.weight": np.full((2, 1), 3, dtype=np.float16),
    }
    source = _write_checkpoint(tmp_path / "source.safetensors", params, streamed)
    destination = tmp_path / "merged.safetensors"
    previous = {"sentinel": np.array([7], dtype=np.int64)}
    save_file(previous, str(destination))
    original_bytes = destination.read_bytes()

    if base_value == 65504:
        with pytest.raises(ValueError, match=r"layer\.lora_A\.weight.*finite range of Float16"):
            lora_transform.merge_lora(source, str(destination), lora_alpha=16)
        assert destination.read_bytes() == original_bytes
    else:
        lora_transform.merge_lora(source, str(destination), lora_alpha=16)
        expected = (params["layer.weight"].astype(np.float32) + 96).astype(np.float16)
        actual = load_safetensors_file(str(destination))["layer.weight"]
        assert actual.dtype == np.float16
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("streamed", [False, True], ids=["multi-shard", "single-file"])
@pytest.mark.parametrize(("a_shape", "b_shape", "message"), [
    ((2, 3, 0), (2, 0, 4), r"LoRA ranks A=0, B=0.*positive"),
    ((2, 3, 1), (2, 4, 4), r"mismatched LoRA ranks A=1, B=4"),
    ((2, 3, 4), (3, 4, 4), r"mismatched expert counts A=2, B=3"),
    ((2, 2, 4), (2, 4, 4), r"Cannot reconcile shapes.*base=\(2, 3, 4\)"),
    ((2, 3, 1), None, r"Missing paired B-adapter.*m\.experts\.weight1_lora_b"),
    ((3, 1), (2, 1, 4), r"requires 3-D A and B tensors"),
])
def test_merge_reports_invalid_moe_adapter(tmp_path, streamed, a_shape, b_shape, message):
    """Invalid dimensions and missing pairs raise targeted errors in both paths."""
    base_name = "m.experts.weight1"
    params = {
        base_name: np.zeros((2, 3, 4), dtype=np.float32),
        base_name + "_lora_a": np.zeros(a_shape, dtype=np.float32),
    }
    if b_shape is not None:
        params[base_name + "_lora_b"] = np.zeros(b_shape, dtype=np.float32)
    source = _write_checkpoint(tmp_path / "source.safetensors", params, streamed)
    destination = tmp_path / "merged.safetensors"

    with pytest.raises(ValueError, match=message):
        lora_transform.merge_lora(source, str(destination), lora_alpha=1)
    assert not destination.exists()
    assert not list(tmp_path.glob(".lora-*.safetensors"))


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("streamed", [False, True], ids=["multi-shard", "single-file"])
@pytest.mark.parametrize("rank", [1, 4])
def test_merge_accepts_positive_moe_ranks(tmp_path, streamed, rank):
    """The merge accepts any positive rank compatible with A, B, and the base."""
    base_name = "m.experts.weight1"
    params = {
        base_name: np.zeros((2, 3, 4), dtype=np.float32),
        base_name + "_lora_a": np.ones((2, 3, rank), dtype=np.float32),
        base_name + "_lora_b": np.ones((2, rank, 4), dtype=np.float32),
    }
    source = _write_checkpoint(tmp_path / "source.safetensors", params, streamed)
    output = lora_transform.merge_lora(source, str(tmp_path / "merged"), lora_alpha=2)
    np.testing.assert_array_equal(load_safetensors_file(output)[base_name], np.full((2, 3, 4), 2))


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("from_config", [False, True], ids=["argument", "config"])
@pytest.mark.parametrize("alpha", [1.5, 0, -1, True])
def test_merge_rejects_invalid_lora_alpha(tmp_path, from_config, alpha):
    """Invalid alpha values produce an error before any result is written."""
    source = str(tmp_path / "source.safetensors")
    save_file({"layer.weight": np.zeros((1, 1), dtype=np.float32)}, source)
    if from_config:
        (tmp_path / "adapter_config.json").write_text(json.dumps({"lora_alpha": alpha}), encoding="utf-8")
    destination = tmp_path / "merged.safetensors"

    with pytest.raises(ValueError, match="lora_alpha must be a positive integer"):
        lora_transform.merge_lora(source, str(destination), lora_alpha=None if from_config else alpha)
    assert not destination.exists()


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("separate_adapter", [False, True], ids=["base-shard", "adapter-shard"])
@pytest.mark.parametrize("streamed", [False, True], ids=["multi-shard", "single-file"])
def test_merge_cannot_overwrite_input_checkpoint(tmp_path, separate_adapter, streamed):
    """Input files remain byte-for-byte identical when a destination aliases a shard."""
    base_params = {"layer.weight": np.zeros((2, 2), dtype=np.float32)}
    adapter_params = {
        "layer.lora_A.weight": np.ones((1, 2), dtype=np.float32),
        "layer.lora_B.weight": np.ones((2, 1), dtype=np.float32),
    }
    adapter_path = None
    if separate_adapter:
        adapter_path = _write_checkpoint(tmp_path / "adapter", adapter_params, streamed=False)
        destination = tmp_path / "adapter" / "model-2.safetensors"
        base_params["layer.bias"] = np.zeros(2, dtype=np.float32)
    else:
        base_params.update(adapter_params)
        destination = tmp_path / "base" if streamed else tmp_path / "base" / "model-2.safetensors"
    # Single-file destinations omit the suffix to exercise path normalization.
    base_path = _write_checkpoint(tmp_path / ("base.safetensors" if streamed else "base"), base_params, streamed)

    source_files = {path: path.read_bytes() for path in tmp_path.rglob("*.safetensors")}
    with pytest.raises(ValueError, match="dst_ckpt_path must not overwrite a base or adapter checkpoint"):
        lora_transform.merge_lora(base_path, str(destination), lora_alpha=1, adapter_ckpt_path=adapter_path)
    assert all(path.read_bytes() == old_bytes for path, old_bytes in source_files.items())


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize("streamed", [False, True], ids=["multi-shard", "single-file"])
def test_merge_keeps_transposed_dense_layout(tmp_path, streamed):
    """A valid transposed base layout still produces the expected merged weights."""
    params = {
        "layer.weight": np.zeros((3, 2), dtype=np.float32),
        "layer.lora_A.weight": np.array([[1, 2, 3]], dtype=np.float32),
        "layer.lora_B.weight": np.array([[1], [2]], dtype=np.float32),
    }
    source = _write_checkpoint(tmp_path / "source.safetensors", params, streamed)
    (tmp_path / "adapter_config.json").write_text('{"lora_alpha": 2.0}', encoding="utf-8")
    output = lora_transform.merge_lora(source, str(tmp_path / "merged"))
    expected = (params["layer.lora_B.weight"] @ params["layer.lora_A.weight"]).T * 2
    np.testing.assert_array_equal(load_safetensors_file(output)["layer.weight"], expected)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_merge_uses_distributed_metadata_to_identify_source_shards(tmp_path):
    """A metadata-backed shard cannot be overwritten and its optimizer tensors stay excluded."""
    params = {
        "layer.weight": np.zeros((2, 2), dtype=np.float32),
        "layer.lora_A.weight": np.ones((1, 2), dtype=np.float32),
        "layer.lora_B.weight": np.ones((2, 1), dtype=np.float32),
        "layer.weight.opt.momentum": np.ones((2, 2), dtype=np.float32),
        "model.opt.weight": np.array([17, 23], dtype=np.float32),
        "adam_model.weight": np.array([29, 31], dtype=np.float32),
    }
    checkpoint = tmp_path / "distributed"
    checkpoint.mkdir()
    shard = checkpoint / "model.safetensors"
    save_file(params, str(shard))
    sharded_tensors = {}
    file_mappings = []
    for name, value in params.items():
        offsets = (0,) * value.ndim
        sharded_tensors[name] = build_sharded_tensor(
            param_name=name, param_dtype=ms.float32, local_shape=value.shape, global_shape=value.shape,
            global_offset=offsets, axis_fragmentations=(1,) * value.ndim,
        )
        file_mappings.append((shard.name, 0, [0], (name, offsets)))
    save_metadata({0: sharded_tensors}, file_mappings, str(checkpoint / "metadata.json"))

    original_shard = shard.read_bytes()
    with pytest.raises(ValueError, match="dst_ckpt_path must not overwrite a base or adapter checkpoint"):
        lora_transform.merge_lora(str(checkpoint), str(shard), lora_alpha=1)
    assert shard.read_bytes() == original_shard

    output = lora_transform.merge_lora(str(checkpoint), str(tmp_path / "merged"), lora_alpha=1)
    merged = load_safetensors_file(output)
    assert set(merged) == {"layer.weight", "model.opt.weight", "adam_model.weight"}
    np.testing.assert_array_equal(merged["layer.weight"], np.ones((2, 2), dtype=np.float32))
    for name in ("model.opt.weight", "adam_model.weight"):
        np.testing.assert_array_equal(merged[name], params[name])

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_streaming_lora_merge_publishes_private_weights(tmp_path):
    """Stream the merged weights through the owner-only temporary file."""
    source = tmp_path / "source.safetensors"
    save_file({
        "dense.weight": np.ones((2, 2), dtype=np.float32),
        "dense.lora_A.weight": np.ones((1, 2), dtype=np.float32),
        "dense.lora_B.weight": np.ones((2, 1), dtype=np.float32),
    }, str(source))

    result = lora_transform.merge_lora(str(source), str(tmp_path / "merged.safetensors"), lora_alpha=1)

    assert stat.S_IMODE(Path(result).stat().st_mode) == 0o600
    np.testing.assert_array_equal(load_file(result)["dense.weight"], np.full((2, 2), 2, dtype=np.float32))
    assert not list(tmp_path.glob(".lora-stream-*"))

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
"""Configuration and parameter planning for LoRA checkpoint merging."""

import json
import os
from dataclasses import dataclass
from numbers import Real
from typing import Dict, Iterable, List, Optional, Set, Tuple

import mindspore as ms
import numpy as np

from mindformers.checkpoint.utils import get_base_checkpoint_fingerprint
from mindformers.tools.logger import logger


MIND_FORMERS_ADAPTER_FORMAT = "mindformers_pynative_lora_adapter_v1"
MOE_ADAPTER_LABEL = "pynative_moe"

_MAX_FINITE_WEIGHT = {
    ms.float16: np.finfo(np.float16).max,
    ms.bfloat16: float.fromhex("0x1.fep127"),
    ms.float32: np.finfo(np.float32).max,
}

# Most-specific suffix first. (rank-reduction suffix, rank-expansion suffix,
# implementation label). The suffix strings retain each checkpoint format's
# external A/B naming contract.
ADAPTER_CONVENTIONS: Tuple[Tuple[str, str, str], ...] = (
    (".lora_A.weight", ".lora_B.weight", "parallel_core"),
    (".mindpet_delta_lora_a", ".mindpet_delta_lora_b", "mindpet"),
    (".lora_a", ".lora_b", "pynative"),
    ("_lora_a", "_lora_b", MOE_ADAPTER_LABEL),
)


@dataclass(frozen=True)
class AdapterSpec:
    """One validated low-rank adapter pair and its target base parameter."""

    rank_reduction_name: str
    rank_expansion_name: str
    base_name: str
    label: str


@dataclass(frozen=True)
class AdapterConfig:
    """Resolved adapter configuration and optional MindFormers manifest."""

    values: Optional[dict]
    manifest: Optional[dict]
    path: Optional[str]


def get_optimizer_param_names(names: Iterable[str]) -> Set[str]:
    """Find optimizer tensors using their checkpoint naming conventions."""
    tensor_names = set(names)
    legacy_prefix = "state.opt."
    momentum_suffix = ".opt.momentum"
    optimizer_names = {
        name for name in tensor_names
        if name.startswith(("adam_m.", "adam_v."))
        or (name.startswith(legacy_prefix) and name[len(legacy_prefix):] in tensor_names)
        or (name.endswith(momentum_suffix) and name[:-len(momentum_suffix)] in tensor_names)
    }
    if optimizer_names:
        logger.debug("Excluding %d optimizer tensors from LoRA merge, e.g. %s.",
                     len(optimizer_names), sorted(optimizer_names)[:4])
    return optimizer_names


def classify_adapter(name: str) -> Optional[Tuple[str, str, Tuple[str, str, str]]]:
    """Return ``(prefix, kind, convention)`` for a supported adapter name."""
    for convention in ADAPTER_CONVENTIONS:
        rank_reduction_suffix, rank_expansion_suffix, _ = convention
        if name.endswith(rank_reduction_suffix):
            return name[:-len(rank_reduction_suffix)], "A", convention
        if name.endswith(rank_expansion_suffix):
            return name[:-len(rank_expansion_suffix)], "B", convention
    return None


def adapter_base_key(prefix: str, label: str) -> str:
    """Return the base parameter name for an adapter prefix."""
    return prefix if label == MOE_ADAPTER_LABEL else prefix + ".weight"


def normalize_lora_alpha(value) -> int:
    """Accept positive integral values without silently truncating a fractional alpha."""
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError(f"lora_alpha must be a positive integer, got {value!r}.")
    try:
        alpha = int(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"lora_alpha must be a positive integer, got {value!r}.") from exc
    if alpha <= 0 or (not isinstance(value, str) and alpha != value):
        raise ValueError(f"lora_alpha must be a positive integer, got {value!r}.")
    return alpha


def validate_adapter_pair(a_shape, b_shape, base_shape, label: str, adapter_name: str) -> Tuple[int, bool]:
    """Return the LoRA rank and whether the delta needs to be transposed."""
    moe = label == MOE_ADAPTER_LABEL
    expected_ndim = 3 if moe else 2
    if len(a_shape) != expected_ndim or len(b_shape) != expected_ndim:
        raise ValueError(
            f"Adapter '{adapter_name}' requires {expected_ndim}-D A and B tensors, "
            f"got A={a_shape}, B={b_shape}."
        )

    rank_a = a_shape[-1] if moe else a_shape[0]
    rank_b = b_shape[1]
    if rank_a <= 0 or rank_b <= 0:
        raise ValueError(
            f"Adapter '{adapter_name}' has invalid LoRA ranks A={rank_a}, B={rank_b}; "
            "rank must be positive."
        )
    if rank_a != rank_b:
        raise ValueError(f"Adapter '{adapter_name}' has mismatched LoRA ranks A={rank_a}, B={rank_b}.")
    if moe and a_shape[0] != b_shape[0]:
        raise ValueError(
            f"Adapter '{adapter_name}' has mismatched expert counts A={a_shape[0]}, B={b_shape[0]}."
        )

    delta_shape = (a_shape[0], a_shape[1], b_shape[2]) if moe else (b_shape[0], a_shape[1])
    if delta_shape == base_shape:
        return rank_a, False
    transposed_shape = (*delta_shape[:-2], delta_shape[-1], delta_shape[-2])
    if transposed_shape == base_shape:
        return rank_a, True
    raise ValueError(
        f"Cannot reconcile shapes for adapter '{adapter_name}': "
        f"delta={delta_shape}, delta.T={transposed_shape}, base={base_shape}."
    )


def validate_merged_weight(value: np.ndarray, dtype, adapter_name: str) -> None:
    """Reject weights that cannot be stored as finite values in the base dtype."""
    if value.size == 0:
        return
    lower, upper = value.min(), value.max()
    limit = _MAX_FINITE_WEIGHT[dtype]
    if not np.isfinite(lower) or not np.isfinite(upper) or lower < -limit or upper > limit:
        raise ValueError(
            f"Merged weight for adapter '{adapter_name}' contains non-finite values or "
            f"exceeds the finite range of {dtype} (±{limit:g})."
        )


def build_adapter_plan(names: Iterable[str]) -> List[AdapterSpec]:
    """Build and validate all adapter pairs before any weight is changed."""
    name_set = set(names)
    rank_reduction_entries: Dict[Tuple[str, str], Tuple[str, Tuple[str, str, str]]] = {}
    rank_expansion_entries: Dict[Tuple[str, str], Tuple[str, Tuple[str, str, str]]] = {}

    for name in name_set:
        classified = classify_adapter(name)
        if classified is None:
            continue
        prefix, kind, convention = classified
        key = (prefix, convention[2])
        target = rank_reduction_entries if kind == "A" else rank_expansion_entries
        target[key] = (name, convention)

    unpaired_rank_expansions = sorted(
        value[0] for key, value in rank_expansion_entries.items()
        if key not in rank_reduction_entries
    )
    if unpaired_rank_expansions:
        raise ValueError(
            "Found LoRA B adapter(s) without matching A adapter: "
            f"{unpaired_rank_expansions[:4]}."
        )

    specs = []
    targeted_bases = {}
    for key, (rank_reduction_name, convention) in sorted(rank_reduction_entries.items()):
        prefix, label = key
        _, rank_expansion_suffix, _ = convention
        rank_expansion_name = prefix + rank_expansion_suffix
        base_name = adapter_base_key(prefix, label)
        if rank_expansion_name not in name_set:
            raise ValueError(
                f"Missing paired B-adapter for '{rank_reduction_name}': "
                f"expected '{rank_expansion_name}' "
                f"(convention '{label}')."
            )
        if base_name not in name_set:
            raise ValueError(
                f"Cannot locate the base weight for adapter '{rank_reduction_name}': "
                f"expected '{base_name}'."
            )
        if base_name in targeted_bases:
            raise ValueError(
                f"Multiple LoRA adapters target the same base weight '{base_name}': "
                f"'{targeted_bases[base_name]}' and '{rank_reduction_name}'."
            )
        targeted_bases[base_name] = rank_reduction_name
        specs.append(AdapterSpec(rank_reduction_name, rank_expansion_name, base_name, label))

    return specs


def _load_json_object(path: str) -> dict:
    """Load a JSON object; a present but invalid file is always an error."""
    try:
        with open(path, "r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read adapter configuration '{path}': {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Adapter configuration '{path}' must contain a JSON object.")
    return value


def _candidate_directories(src_path: str) -> List[str]:
    """Return the source directory and up to three ancestors without duplicates."""
    if os.path.isfile(src_path):
        current = os.path.dirname(os.path.abspath(src_path))
    elif os.path.isdir(src_path):
        current = os.path.abspath(src_path)
    else:
        return []
    result = []
    for _ in range(4):
        if current and current not in result:
            result.append(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return result


def read_adapter_config(src_path: str) -> AdapterConfig:
    """Resolve a MindFormers manifest first, then a generic adapter config.

    A file is skipped only when it does not exist. A present malformed file or
    an incompatible MindFormers manifest is rejected instead of silently using
    a default alpha.
    """
    directories = _candidate_directories(src_path)
    for directory in directories:
        path = os.path.join(directory, "mindformers_adapter_config.json")
        if not os.path.isfile(path):
            continue
        manifest = _load_json_object(path)
        if manifest.get("format") != MIND_FORMERS_ADAPTER_FORMAT:
            raise ValueError(
                f"Unsupported MindFormers adapter manifest format in '{path}': "
                f"{manifest.get('format')!r}."
            )
        config = manifest.get("lora_config")
        if not isinstance(config, dict):
            raise ValueError(f"MindFormers adapter manifest '{path}' has no valid 'lora_config' object.")
        return AdapterConfig(config, manifest, path)

    for directory in directories:
        path = os.path.join(directory, "adapter_config.json")
        if os.path.isfile(path):
            return AdapterConfig(_load_json_object(path), None, path)
    return AdapterConfig(None, None, None)


def validate_adapter_base(manifest: Optional[dict], base_path: str, manifest_path: Optional[str]) -> None:
    """Validate an adapter-only checkpoint against its recorded base fingerprint."""
    if manifest is None:
        return
    expected = manifest.get("base_fingerprint")
    if not isinstance(expected, str) or not expected:
        raise ValueError(
            f"MindFormers adapter manifest '{manifest_path}' has no valid 'base_fingerprint'."
        )
    actual = get_base_checkpoint_fingerprint(base_path)
    if actual is None:
        raise ValueError(f"Cannot fingerprint base checkpoint '{base_path}'.")
    if actual != expected:
        raise ValueError(
            f"Base checkpoint fingerprint does not match adapter manifest '{manifest_path}'."
        )

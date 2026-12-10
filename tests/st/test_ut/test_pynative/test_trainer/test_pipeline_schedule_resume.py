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
"""Preserve pipeline MoE scheduling across checkpoint resume."""
# pylint: disable=protected-access
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mindformers.checkpoint.checkpoint import CommonInfo
from mindformers.config.config import ParallelismConfig
from mindformers.base_models.gpt.parallelize import _detect_pipeline_moe
from mindformers.callback.checkpoint_callback import CheckpointCallback
from mindformers.callback import checkpoint_callback as callback_module
from mindformers.distributed import pipeline_parallel as pipeline_module
from mindformers.trainer import trainer as trainer_module
from mindformers.trainer.trainer import Trainer

pytestmark = [pytest.mark.level0, pytest.mark.platform_x86_cpu, pytest.mark.env_onecard]


def _model(moe_layers):
    """Build dense/MoE layer descriptors for the real scheduling gate."""
    layers = [SimpleNamespace(mlp=SimpleNamespace(**({'experts': object()} if moe else {})))
              for moe in moe_layers]
    return SimpleNamespace(model=SimpleNamespace(decoder=SimpleNamespace(layers=layers)))


@pytest.mark.parametrize('policy,expected', [('global', True), ('local', False)])
def test_dense_virtual_stage_preserves_legacy_gate(policy, expected):
    """Rank 0 of PP4/VPP2 has one dense-only and one MoE virtual stage."""
    model = _model([False, False] + [True] * 14)
    assert _detect_pipeline_moe(model, [_model([False, False]), _model([True, True])], policy) is expected


@pytest.mark.parametrize('policy', ['global', 'local'])
def test_mixed_virtual_stages_enable_overlap(policy):
    """Both policies enable overlap when every local chunk contains MoE."""
    assert _detect_pipeline_moe(_model([False, True]), [_model([False, True]), _model([True])], policy) is True


@pytest.mark.parametrize("has_moe", [False, True])
@pytest.mark.parametrize("policy,expected_transport", [("local", "plain"), ("global", "auto")])
def test_auto_transport_is_pinned_only_for_local_policy(monkeypatch, has_moe, policy, expected_transport):
    """Local overlap may differ by rank, but global detection leaves auto to the scheduler."""
    class Schedule:
        def __init__(self, stages, micro_batch_num, p2p_transport, overlap_b_f):
            self.stages = stages
            self.micro_batch_num = micro_batch_num
            self.p2p_transport = p2p_transport
            self.overlap_b_f = overlap_b_f

    monkeypatch.setattr(pipeline_module, "_resolve_schedule_cls", lambda _: Schedule)
    parallelism = ParallelismConfig(pipeline_parallel=4, pipeline_parallel_overlap_b_f=True,
                                   pipeline_parallel_moe_detection=policy, pipeline_parallel_p2p_transport="auto")
    stages = [object()]
    schedule = pipeline_module._create_schedule("1f1b", stages, 8, parallelism, has_moe=has_moe)
    assert schedule.stages is stages
    assert schedule.micro_batch_num == 8
    assert schedule.p2p_transport == expected_transport
    assert schedule.overlap_b_f is has_moe


def test_invalid_policy_rejected():
    """A misspelled compatibility policy must not silently change the schedule."""
    with pytest.raises(ValueError, match='pipeline_parallel_moe_detection'):
        ParallelismConfig(pipeline_parallel_moe_detection='legacy_typo')


def _trainer(monkeypatch, tmp_path, saved_policy, requested='global'):
    """Use real CommonInfo IO with mocked checkpoint-path resolution."""
    data = {} if saved_policy is None else {'pipeline_parallel_moe_detection': saved_policy}
    (tmp_path / 'common.json').write_text(json.dumps(data), encoding='utf-8')
    monkeypatch.setattr(trainer_module, 'get_checkpoint_path', lambda path, **_: path)
    monkeypatch.setattr(trainer_module, 'is_checkpoint_path_valid', lambda _: True)
    monkeypatch.setattr(trainer_module, 'is_hf_checkpoint', lambda _: False)
    monkeypatch.setattr(trainer_module, 'get_rank', lambda: 0)
    monkeypatch.setattr(trainer_module, 'broadcast_object_list', Mock())
    trainer = Trainer.__new__(Trainer)
    trainer.is_inference = False
    trainer.config = SimpleNamespace(checkpoint=SimpleNamespace(load_path=str(tmp_path), no_load_optim=False))
    parallelism = ParallelismConfig(pipeline_parallel=4, pipeline_parallel_overlap_b_f=True,
                                   pipeline_parallel_moe_detection=requested)
    return trainer, parallelism


@pytest.mark.parametrize('saved,requested,expected', [
    ('local', 'global', 'local'), ('global', 'local', 'global'),
    (None, 'local', 'local'), (None, 'global', 'global'),
])
def test_restore_saved_policy_or_explicit_legacy_policy(monkeypatch, tmp_path, saved, requested, expected):
    """Metadata wins on optimizer resume; metadata-free checkpoints use explicit policy."""
    trainer, parallelism = _trainer(monkeypatch, tmp_path, saved, requested)
    trainer._restore_pipeline_moe_detection(parallelism)
    assert parallelism.pipeline_parallel_moe_detection == expected


@pytest.mark.parametrize("missing", [False, True])
def test_rank_zero_broadcasts_checkpoint_selection(monkeypatch, tmp_path, missing):
    """Followers use the root decision even if the tracker changes or the path is absent."""
    root, root_parallelism = _trainer(monkeypatch, tmp_path, 'local')
    follower = Trainer.__new__(Trainer)
    follower.is_inference = False
    follower.config = root.config
    follower_parallelism = ParallelismConfig(pipeline_parallel=4)
    rank = Mock(return_value=0)
    monkeypatch.setattr(trainer_module, "get_rank", rank)
    valid_path = Mock(return_value=not missing)
    monkeypatch.setattr(trainer_module, "is_checkpoint_path_valid", valid_path)
    resolve_path = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(trainer_module, "get_checkpoint_path", resolve_path)
    broadcast = Mock()
    monkeypatch.setattr(trainer_module, "broadcast_object_list", broadcast)

    root._restore_pipeline_moe_detection(root_parallelism)
    broadcast.assert_called_once()
    sent, = broadcast.call_args.args
    assert broadcast.call_args.kwargs == {"src": 0}
    rank.return_value = 1
    resolve_path.return_value = str(tmp_path / "newer_iteration")

    def receive(selection, src):
        assert src == 0
        selection[0] = sent[0]

    broadcast.side_effect = receive
    follower._restore_pipeline_moe_detection(follower_parallelism)

    assert follower._pipeline_resume_checkpoint == root._pipeline_resume_checkpoint
    assert follower._pipeline_resume_checkpoint == ("" if missing else str(tmp_path))
    assert follower_parallelism.pipeline_parallel_moe_detection == ("global" if missing else "local")
    assert root_parallelism.pipeline_parallel_moe_detection == follower_parallelism.pipeline_parallel_moe_detection
    valid_path.assert_called_once_with(str(tmp_path))
    if missing:
        resolve_path.assert_not_called()
    else:
        resolve_path.assert_called_once_with(str(tmp_path), require_optimizer=True)


@pytest.mark.parametrize("rank", [0, 1])
def test_checkpoint_resolution_error_reaches_all_ranks(monkeypatch, tmp_path, rank):
    """An invalid checkpoint stops all ranks before any rank enters pipeline setup."""
    trainer, parallelism = _trainer(monkeypatch, tmp_path, 'local')
    monkeypatch.setattr(trainer_module, "get_rank", lambda: rank)
    resolve_path = Mock(side_effect=FileNotFoundError("missing optimizer shard"))
    monkeypatch.setattr(trainer_module, "get_checkpoint_path", resolve_path)

    def broadcast(selection, src):
        assert src == 0
        failure = (None, None, "FileNotFoundError: missing optimizer shard")
        if rank == 0:
            assert selection[0] == failure
        else:
            selection[0] = failure

    monkeypatch.setattr(trainer_module, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="FileNotFoundError: missing optimizer shard"):
        trainer._restore_pipeline_moe_detection(parallelism)
    assert resolve_path.call_count == (1 if rank == 0 else 0)


@pytest.mark.parametrize('skip', ['inference', 'weights_only', 'no_checkpoint', 'no_pipeline'])
def test_non_resume_does_not_read_schedule_metadata(monkeypatch, tmp_path, skip):
    """Weights-only initialization and inference may choose a new execution policy."""
    trainer, parallelism = _trainer(monkeypatch, tmp_path, 'local')
    if skip == 'inference':
        trainer.is_inference = True
    elif skip == 'weights_only':
        trainer.config.checkpoint.no_load_optim = True
    elif skip == 'no_checkpoint':
        trainer.config.checkpoint.load_path = ''
    else:
        parallelism.pipeline_parallel = 1
    loader = Mock()
    monkeypatch.setattr(trainer_module, 'get_checkpoint_path', loader)
    trainer._restore_pipeline_moe_detection(parallelism)
    loader.assert_not_called()
    assert parallelism.pipeline_parallel_moe_detection == 'global'


def test_invalid_saved_policy_rejected(monkeypatch, tmp_path):
    """Invalid checkpoint policy fails before the schedule is constructed."""
    trainer, parallelism = _trainer(monkeypatch, tmp_path, 'unknown')
    with pytest.raises(ValueError, match='Invalid checkpoint pipeline'):
        trainer._restore_pipeline_moe_detection(parallelism)


def test_restore_happens_before_parallelize_model(monkeypatch, tmp_path):
    """Restoring after schedule construction would leave the incorrect backward path active."""
    trainer, parallelism = _trainer(monkeypatch, tmp_path, 'local')
    trainer.world_size = 8
    trainer.num_accumulation_steps = 8
    trainer.config.recompute = trainer.config.recompute_comm = trainer.config.swap = None
    monkeypatch.setattr(trainer_module.ParallelDims, 'from_config', lambda *_: object())
    observed = []

    def parallelize(**kwargs):
        observed.append(kwargs['parallelism'].pipeline_parallel_moe_detection)
        return [object()], object(), True, False

    monkeypatch.setattr(trainer_module, 'parallelize_model', parallelize)
    trainer._apply_parallelism(object(), parallelism)
    assert observed == ['local']


def test_reject_optimizer_resume_with_different_active_policy(monkeypatch, tmp_path):
    """A checkpoint passed after construction cannot change the active schedule."""
    trainer, parallelism = _trainer(monkeypatch, tmp_path, 'local')
    trainer.config.parallelism = parallelism
    trainer.config.checkpoint.base_load_path = ""
    load_checkpoint = Mock()
    monkeypatch.setattr(trainer_module, "load_checkpoint", load_checkpoint)
    with pytest.raises(ValueError, match="differs from the active policy"):
        trainer._load_checkpoint(str(tmp_path), object(), object())
    load_checkpoint.assert_not_called()


@pytest.mark.parametrize('policy', ['local', 'global'])
def test_save_roundtrip_records_resolved_policy(monkeypatch, tmp_path, policy):
    """A resumed legacy run records its resolved policy in the next checkpoint."""
    monkeypatch.setattr(callback_module, 'get_real_group_size', lambda: 1)
    monkeypatch.setattr(callback_module, 'get_real_rank', lambda: 0)
    captured = {}
    monkeypatch.setattr(callback_module, 'save_checkpoint', lambda **kwargs: captured.update(kwargs))
    callback = CheckpointCallback(save_path=str(tmp_path))
    args = SimpleNamespace(parallelism=ParallelismConfig(pipeline_parallel=4,
                                                       pipeline_parallel_moe_detection=policy))
    state = SimpleNamespace(global_step=101, consumed_samples=808)
    callback._save_checkpoint(args, state, model=_model([True]))
    info = captured['common_info']
    path = tmp_path / 'common.json'
    info.save_common(str(path))
    assert CommonInfo.load_common(str(path)).pipeline_parallel_moe_detection == policy

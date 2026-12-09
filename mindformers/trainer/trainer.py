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
"""Trainer for training models with MindFormers."""

import os
import enum
from typing import Optional, Callable, List, Dict, Any, Union
import json
import numpy as np

# mindspore modules
import mindspore as ms
from mindspore import Tensor, ops, manual_seed, set_deterministic
from mindspore.dataset import Dataset
from mindspore.common import set_seed
from mindspore.mint.distributed import (
    init_process_group,
    destroy_process_group,
    get_world_size,
    get_rank,
    all_reduce,
    new_group,
    broadcast_object_list,
)
from mindspore.graph.api import _no_grad
from mindspore.ops.communication import barrier
from hyper_parallel.platform.mindspore.pipeline_parallel._utils import _MicroBatch
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.platform.mindspore.autograd_compat import enable_mindspore_backward_compat

from mindformers.tools.logger import logger
from mindformers.config import TrainConfig
from mindformers.models import PreTrainedModel
from mindformers.checkpoint.checkpoint import load_checkpoint, load_hf_checkpoint
from mindformers.checkpoint.utils import (
    get_adapter_manifest_path,
    get_base_checkpoint_fingerprint,
    has_optimizer_ckpt,
    is_checkpoint_path_valid,
    is_hf_checkpoint,
    restore_checkpoint_rng_state,
)
from mindformers.callback import (
    CallbackHandler,
    TrainerCallback,
    LossCallback,
    CheckpointCallback,
    MonitorCallback,
    configure_max_logits_tracking,
    ensure_max_logits_reset_callback,
)
from mindformers.tools.profiler import Profiler
from mindformers.tools.monitor import MonitorGroup
from mindformers.distributed.parallel_dims import ParallelDims
from mindformers.distributed.parallelize import parallelize_model
from mindformers.distributed.utils import get_loss_sense
from mindformers.pet.lora_adapter import freeze_base_params
from mindformers.pet import reinitialize_lora_parameters
from mindformers.transformers.experimental_attention_variant.indexer import (
    layerwise_indexer_backward,
)

from mindformers.checkpoint.checkpoint import CommonInfo, get_checkpoint_path
from mindformers.version_control import skip_barrier_controller

from .dynamic_batch import build_dynamic_scheduler
from .train_state import TrainerState
from .utils import (
    _build_model,
    _build_dataset,
    validate_balance_config,
    _build_optimizer,
    _build_lr_scheduler,
    _build_callback,
    _build_lora_model,
    _calculate_global_grad_norm,
    scale_grads_,
    compute_parameters,
    set_auxiliary_loss_backward_scale,
    _sync_mtp_embedding_weights_after_init,
    _DistributedDatasetReceiver,
)
from .inference import (
    build_inference_tokenizer,
    configure_inference,
    generate_from_records,
    normalize_input,
    PipelineInferenceContext,
)


class TrainMode(enum.Enum):
    """Training mode enumeration."""

    FINETUNE = "finetune"
    PRETRAIN = "pretrain"


def _to_local(value):
    """Return the local tensor of a DTensor-like value, or the value itself."""
    return value.to_local() if isinstance(value, DTensor) else value


def _as_loss_scalar(value):
    """Normalise a per-token numerator/denominator to a float32 tensor of shape (1,)."""
    if not isinstance(value, Tensor):
        value = Tensor([float(value)], dtype=ms.float32)
    return ops.cast(ops.reshape(value, (1,)), ms.float32)


def _is_per_token_pair(outputs):
    """Whether a model output is the ``(token-loss sum, token count)`` per-token pair."""
    return isinstance(outputs, (tuple, list)) and len(outputs) == 2


def _cast_grad_to_fp32(grad):
    """Backward hook: cast gradient to fp32 if it is in a lower-precision dtype."""
    if grad.dtype in (ms.bfloat16, ms.float16):
        return ops.cast(grad, ms.float32)
    return grad


def _keep_actual_seq_len_on_host(batch: Dict[str, Any], is_dryrun: bool = False) -> Dict[str, Any]:
    """Carry the TND ``actual_seq_len`` column as host data.

    ``actual_seq_len`` is metadata, not activation data: FlashAttention reads its
    values on the host to build the TND cu_seqlens. Every device op it passes
    through on the way to the kernel (the micro-batch ``concat``/``strided_slice``
    and the model-entry ``reshape``) produces a buffer that is never filled under
    ``MS_SIMULATION_LEVEL`` -- dryrun launches no kernels -- so the cu_seqlens
    reaching FlashAttentionScore are all-zero and it raises "must be increasing
    array and the last number is equal to T". Keeping the column on the host lets
    those steps run in numpy and the value survive; the Tensor is built once, at
    the model boundary.
    """
    value = batch.get("actual_seq_len")
    if is_dryrun and value is not None and hasattr(value, "asnumpy"):
        batch["actual_seq_len"] = value.asnumpy()
    return batch


class Trainer:
    """
    Trainer for training models in MindFormers.
    """

    # Class-level default so paths that bypass ``__init__`` (``Trainer.__new__`` in tests,
    # subclasses that build their own state) still see the flag.
    calculate_per_token_loss = False

    def __init__(
            self,
            config: Optional[Union[str, dict]] = None,
            model: PreTrainedModel = None,
            run_mode: Optional[str] = None,
            train_dataset: Optional[Dataset] = None,
            eval_dataset: Optional[Dataset] = None,
            optimizer: Optional[Any] = None,
            lr_scheduler: Optional[Any] = None,
            callbacks: Optional[List] = None,
            compute_loss_func: Optional[Callable] = None,
    ):
        """
        Initialize the Trainer.

        Args:
            config (Union[str, dict], optional): The configuration of the trainer.
                It can be a path to a yaml file or a dictionary. Defaults to None.
            model (PreTrainedModel, optional): The model to train. Defaults to None.
            run_mode (str, optional): The running mode, ``"train"`` or
                ``"predict"``. When set, it overrides the config's top-level
                ``run_mode`` field; when omitted, routing follows the config
                value. Defaults to None.
            train_dataset (Dataset, optional): The training dataset. Defaults to None.
            eval_dataset (Dataset, optional): The evaluation dataset. Defaults to None.
            optimizer (Any, optional): The optimizer. Defaults to None.
            lr_scheduler (Any, optional): The learning rate scheduler. Defaults to None.
            callbacks (List, optional): The list of callbacks. Defaults to None.
            compute_loss_func (Callable, optional): The function to compute loss. Defaults to None.
        """
        # Verify instance validity when config is yaml file
        if isinstance(config, str) and any(
                [model, train_dataset, eval_dataset, optimizer, lr_scheduler, callbacks]
        ):
            logger.warning(
                "When config is a yaml file, (model, dataset, optimizer, lr_scheduler, callbacks) "
                "instances should not be provided. They will be built from config."
            )

        # apply backward compat for `loss.backward()`
        enable_mindspore_backward_compat()

        # Initialize config
        self.config = self._init_config(config)
        if run_mode is not None:
            self.config.run_mode = run_mode
        if self.config.run_mode not in ("train", "predict"):
            raise ValueError(
                f"Invalid run mode: {self.config.run_mode!r}. Must be "
                f"'train' or 'predict'."
            )

        self.is_inference = self.config.run_mode == "predict"
        if self.is_inference and self.config.inference is None:
            raise ValueError(
                "run_mode='predict' requires an `inference:` "
                "section in the config."
            )
        if self.is_inference:
            # configure_inference must run before the model is built;
            # so must the tokenizer (pad_token_id feeds the build).
            configure_inference(self.config)
            self.tokenizer = build_inference_tokenizer(self.config)
        else:
            self.tokenizer = None

        configure_max_logits_tracking(self.config, callbacks, optimizer)

        self._setup_seed_and_determinism()

        self.world_size = get_world_size()
        logger.info(f"Current world size: {self.world_size}.")
        self.enable_parallel = self.world_size > 1

        self.communication_init = False
        if self.enable_parallel:
            init_process_group()
            self.communication_init = True
            logger.info("Distributed communication is initialized.")

        # init states for pipeline parallel
        self.schedule = None
        self._pipeline_resume_checkpoint = None
        self.metric_reduce_group = None
        self.metric_reduce_group_size = None
        self.pp_metric_reduce_group = None
        self.pp_metric_reduce_group_size = None
        # On the single-card / non-PP path there is no pipeline split, so the
        # only stage is also the last stage. ``_apply_parallelism`` overwrites
        # these when PP is enabled.
        self.has_first = True
        self.has_last = True

        self.global_batch_size = self.config.training.global_batch_size
        # NaN/Inf step skipping (static-graph parity, see TrainingConfig).
        self.use_skip_step_on_nan = self.config.training.use_skip_step_on_nan
        self.max_consecutive_skipped_steps = self.config.training.max_consecutive_skipped_steps
        self.dynamic_scheduler = None
        self._dataset_iter = None
        # consumed_samples: total samples processed so far.
        self._consumed_samples = 0
        self._base_units = 0  # data_parallel * local_batch_size
        # True when resuming (set in _load_checkpoint). On epoch-wrap iterator
        # recreate, a resumed DYNAMIC run resets the dataset offset to 0
        # (set_init_step(0)) so the new epoch starts at item 0 — otherwise the
        # persisted resume offset makes the recreated iterator restart at the
        # checkpoint position and diverge from fresh training after the first epoch.
        self._resumed = False
        rampup = getattr(self.config.training, "rampup_batch_size", None)
        self.dynamic_batch_enabled = rampup is not None
        self._compute_data_parallel_size()

        # init data broadcast group
        if self.is_inference:
            self.enable_data_broadcast = False
        else:
            self.enable_data_broadcast = getattr(self.config.train_dataset, "use_distribute_dataset", False)
        self._init_distributed_dataset_group()
        self._distributed_dataset_receiver = None

        # Per-token loss changes how micro-batches and ranks are combined: each contributes
        # an unnormalised token-loss sum and a token count, and the division happens once per
        # optimizer step by the globally reduced count. This makes the loss independent of the
        # micro-batch grouping, which is what makes cross-parallelism comparisons meaningful.
        self.calculate_per_token_loss = bool(
            getattr(self.config.model, "calculate_per_token_loss", False))

        # Create model
        self.model = self._create_model(model, self.config.model)
        # Read the two-stage indexer-backward switch once rather than per micro-batch.
        model_cfg = self.config.model
        # Per-layer indexer backward, in either DSA stage.
        self._dsa_indexer_layerwise_backward = layerwise_indexer_backward(model_cfg)
        # Only the dense warm-up stage loses its step-end backward with it -- there the trunk
        # is frozen and every layer has already been back-propagated inside the forward.
        self._dsa_frozen_trunk_layerwise = (
            self._dsa_indexer_layerwise_backward
            and not bool(getattr(model_cfg, "dsa_indexer_use_sparse_loss", True))
        )
        self.parallel_dims = None
        if self.enable_parallel:
            # Apply parallelism to model
            self._apply_parallelism(self.model, self.config.parallelism)

        # Set the backward scale for auxiliary losses (aux/mtp/index) once, for
        # every code path. These losses inject their gradient through dedicated
        # autoscalers (not the main ``loss.backward``), so the scale must fold in
        # ``1 / num_accumulation_steps`` to stay aligned with the main loss. The
        # single-card path skips ``parallelize_model`` entirely, so without this
        # the autoscalers keep their default ``1.0`` and gradient accumulation
        # diverges from the no-accumulation run.
        if not self.is_inference:
            set_auxiliary_loss_backward_scale(
                parallelism=self.config.parallelism,
                enable_parallel=self.enable_parallel,
                gradient_accumulation_steps=self.num_accumulation_steps,
                calculate_per_token_loss=self.calculate_per_token_loss,
            )

        # After parallelism, parameters will be reset
        self.model = self.model if isinstance(self.model, list) else [self.model]
        for m in self.model:
            m.to_empty()
            with _no_grad():
                m.init_states()

        lora_config = getattr(self.config, "lora_config", None)
        if not self.is_inference and lora_config is not None:
            with _no_grad():
                reinitialize_lora_parameters(
                    self.model,
                    seed=self.config.training.seed,
                    lora_a_std=lora_config.lora_a_std,
                    lora_b_std=lora_config.lora_b_std,
                )

        # PP rebuilds separate input-embedding copies for the first stage and
        # the MTP stage. Delayed initialization above gives those replicas
        # different values even though their gradients are synchronized and
        # checkpoint metadata treats them as one shared parameter. Canonicalize
        # the initialized local shards before optimizer states are derived.
        # (Inference drops the MTP branch, so there is nothing to sync.)
        if not self.is_inference:
            with _no_grad():
                _sync_mtp_embedding_weights_after_init(self.model)

        # LoRA: freeze base params AFTER parallelism + init_states. During distribute_module
        # all params must be trainable so they materialise as DTensors (including frozen
        # norms/biases and NoParallel base weights, whose TP layout inference needs DTensor
        # gamma); freezing earlier leaves them as plain Tensors and breaks TP. Only
        # lora_a/lora_b stay trainable, so the optimizer (built below) sees adapters only.
        if not self.is_inference and lora_config is not None:
            # Under pipeline parallelism freeze runs per stage; a stage may legitimately hold
            # no adapters, so aggregate the trainable count and only error if NO stage has any.
            total_trainable = 0
            for m in self.model:
                trainable, _ = freeze_base_params(m)
                total_trainable += trainable
            if total_trainable == 0:
                raise RuntimeError(
                    "LoRA enabled but no trainable adapters were found across any pipeline "
                    "stage. Check lora_config.target_modules and exclude_layers "
                    "against the model's module names."
                )
            compute_parameters(self.model[0])

        # Inference skips all training-only setup below (datasets, optimizer,
        # scheduler, callbacks, monitor).
        if self.is_inference:
            self.train_dataset = None
            self.eval_dataset = None
            self.optimizer = None
            self.lr_scheduler = None
            self.callback_handler = None
            self.monitor = None
            self.state = None
            return

        # Create train dataset
        self.train_dataset = self._create_dataset(
            train_dataset,
            getattr(self.config, "train_dataset", None),
            use_data_broadcast=self.enable_data_broadcast,
        )
        self._balance_source = getattr(self.train_dataset, '_balance_plan_source', None)
        if self.train_dataset is not None:
            self.train_epoch_step = self._get_dataset_size(self.train_dataset)
        else:
            self.train_epoch_step = self.config.training.steps
        # One optimizer step consumes num_accumulation_steps micro-batches while
        # train_epoch_step counts micro-batches, so num_epochs must be sized in
        # micro-batches: steps // train_epoch_step would under-count the iterator
        # capacity by exactly the accumulation factor.
        # A mid-run StopIteration would force an iterator recreate that restarts
        # the data stream and diverge fresh vs resumed training (the data
        # position is driven by consumed_samples on the trainer, not by the
        # iterator's internal offset). The bound is safe because num_epochs only
        # caps capacity (the iterator is lazy); the loop still stops at max_steps,
        # and consumed + remaining <= max_steps * max_accum <= (num_epochs-1)*E.
        if self.dynamic_batch_enabled and self.dynamic_scheduler is not None:
            # Dynamic batch grows the accumulation over time; bound it with the maximum.
            max_accum = self.dynamic_scheduler.max_gbs // self._base_units
        else:
            max_accum = self.num_accumulation_steps
        max_total_micros = self.config.training.steps * max_accum
        self.train_num_epochs = max(
            (max_total_micros + self.train_epoch_step - 1)
            // self.train_epoch_step + 1, 1)

        # Create evaluate dataset
        self.eval_dataset = self._create_dataset(
            eval_dataset,
            getattr(self.config, "eval_dataset", None),
        )

        # Create optimizer and scheduler
        self.optimizer, self.lr_scheduler = self._create_optimizer_and_scheduler(
            optimizer,
            lr_scheduler,
            getattr(self.config, "optimizer", None),
            getattr(self.config, "lr_scheduler", None),
        )

        # Create callback handler
        self.callback_handler = self._create_callback_handler(callbacks, self.config)

        # Store other parameters
        self.compute_loss_func = compute_loss_func

        # Initialize monitor
        self.monitor = MonitorGroup(self.config, model=self.model)

        # Initialize training state
        self.state = None

    def _init_distributed_dataset_group(self):
        """Initialize per-data-shard batch broadcast group."""
        self.data_broadcast_group = None
        self.data_broadcast_src_rank = None
        self.data_broadcast_group_ranks = None

        if not self.enable_data_broadcast:
            return

        parallelism = self.config.parallelism
        data_domain_size = parallelism.context_parallel * parallelism.tensor_parallel
        if self.world_size <= 1 or data_domain_size <= 1:
            logger.info(
                "use_distribute_dataset is enabled but no cross-rank data domain exists; "
                "fall back to normal dataset iteration."
            )
            self.enable_data_broadcast = False
            return

        if not self.enable_parallel:
            raise RuntimeError("Data broadcast requires distributed communication.")

        pp_domain_size = self.world_size // parallelism.pipeline_parallel
        rank = get_rank()
        pp_rank = rank // pp_domain_size
        rank_in_pp = rank % pp_domain_size
        data_domain_id = rank_in_pp // data_domain_size
        start = pp_rank * pp_domain_size + data_domain_id * data_domain_size
        self.data_broadcast_group_ranks = list(range(start, start + data_domain_size))
        self.data_broadcast_src_rank = self.data_broadcast_group_ranks[0]
        self.data_broadcast_group = new_group(self.data_broadcast_group_ranks)
        if not self.data_broadcast_group:
            raise RuntimeError(
                f"Failed to create data broadcast group for ranks "
                f"{self.data_broadcast_group_ranks}."
            )
        logger.info(
            "Distributed dataset broadcast is enabled: group ranks=%s, src_rank=%s.",
            self.data_broadcast_group_ranks,
            self.data_broadcast_src_rank,
        )

    @staticmethod
    def _init_config(config: Union[str, dict]) -> TrainConfig:
        """
        Initialize trainer config from yaml file or dict instance.

        Args:
            config (Union[str, dict]): The configuration of the trainer.

        Returns:
            TrainConfig: The initialized trainer configuration.

        Raises:
            ValueError: If config is None or invalid type.
            FileNotFoundError: If config file not found.
        """
        if config is None:
            raise ValueError(
                "config cannot be None. Please provide a yaml file path or dict."
            )

        if isinstance(config, str):
            if not os.path.exists(config):
                raise FileNotFoundError(f"Config file not found: {config}")

            logger.info(f"Loading config from yaml file: {config}")
            config = TrainConfig.load_from_yaml(config)

        elif isinstance(config, dict):
            config = TrainConfig.from_dict(config)

        else:
            raise ValueError(
                f"Invalid config type: {type(config)}, expected str or dict."
            )

        logger.info(f"Current config: {json.dumps(config.to_dict(), indent=2)}")
        return config

    def _setup_seed_and_determinism(self):
        """Set random seed and deterministic mode."""
        # Set deterministic mode
        if self.config.training.deterministic:
            set_deterministic(True)

        # Set random seed
        seed = self.config.training.seed
        set_seed(seed)
        manual_seed(seed)
        np.random.seed(seed)

    def _apply_parallelism(self, model, parallelism):
        """
        Apply parallelism strategies (FSDP/TP/CP/AC) to the model.
        This follows TorchTitan's parallelization order.
        """
        logger.info("Applying parallelism to model...")
        self._restore_pipeline_moe_detection(parallelism)

        # Build ParallelDims (dp_replicate / dp_shard derived inside from_config)
        self.parallel_dims = ParallelDims.from_config(parallelism, self.world_size)

        # Apply unified parallelization
        self.model, self.schedule, self.has_first, self.has_last = parallelize_model(
            model=model,
            parallel_dims=self.parallel_dims,
            parallelism=parallelism,
            recompute=self.config.recompute,
            recompute_comm=self.config.recompute_comm,
            swap=self.config.swap,
            gradient_accumulation_steps=self.num_accumulation_steps,
            forward_only=self.is_inference,
        )

    def _restore_pipeline_moe_detection(self, parallelism):
        """Resolve the configured optimizer checkpoint before building the pipeline."""
        checkpoint = self.config.checkpoint
        if (parallelism.pipeline_parallel <= 1 or self.is_inference
                or checkpoint.no_load_optim or not checkpoint.load_path):
            return
        # A tracker can move between rank-local reads. Share one selection,
        # including failures, before any rank starts building its schedule.
        selection = [(None, None, None)]
        if get_rank() == 0:
            try:
                path, policy = self._read_pipeline_resume_checkpoint(checkpoint.load_path)
                selection[0] = (path, policy, None)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                selection[0] = (None, None, f"{type(exc).__name__}: {exc}")
        broadcast_object_list(selection, src=0)

        checkpoint_path, saved_policy, error = selection[0]
        if error is not None:
            raise RuntimeError(f"Cannot resolve pipeline checkpoint {checkpoint.load_path!r}: {error}")
        self._pipeline_resume_checkpoint = checkpoint_path
        if not checkpoint_path:
            return

        if saved_policy is None:
            if parallelism.pipeline_parallel_overlap_b_f:
                logger.warning(
                    "Checkpoint has no pipeline MoE policy. Using '%s'. If it was saved with rank-local MoE "
                    "detection, set parallelism.pipeline_parallel_moe_detection to 'local'.",
                    parallelism.pipeline_parallel_moe_detection,
                )
        elif saved_policy not in ("global", "local"):
            raise ValueError(f"Invalid checkpoint pipeline MoE detection policy: {saved_policy!r}.")
        elif saved_policy != parallelism.pipeline_parallel_moe_detection:
            logger.info("Restoring checkpoint pipeline MoE detection policy: %s.", saved_policy)
            parallelism.pipeline_parallel_moe_detection = saved_policy

    @staticmethod
    def _read_pipeline_resume_checkpoint(load_path):
        """Read the native checkpoint selection on rank 0."""
        if not is_checkpoint_path_valid(load_path):
            # Pin the decision to skip loading on all ranks.
            return "", None
        checkpoint_path = get_checkpoint_path(load_path, require_optimizer=True)
        if is_hf_checkpoint(checkpoint_path):
            return None, None

        common_info = CommonInfo.load_common(os.path.join(checkpoint_path, "common.json"))
        return checkpoint_path, common_info.pipeline_parallel_moe_detection

    def _create_model(self, model, model_config: Optional[Dict]) -> Any:
        """
        Create or validate model instance.

        Args:
            model (PreTrainedModel): The model instance.
            model_config (Optional[Dict]): The model configuration.

        Returns:
            Any: The created or validated model instance.

        Raises:
            ValueError: If neither model instance nor model config is provided.
        """
        # If user provided model instance, use it directly
        if model is not None:
            logger.info("Using user-provided model instance.")
            return model

        # Build model from config
        if model_config is None:
            raise ValueError("Either model instance or config.model must be provided.")

        logger.info("Building model from config...")
        with ms.DeviceCtx("meta"):
            logger.info("[DelayInit] Using meta device for model construction (PyNative mode).")
            model = _build_model(self.config)

        # Apply LoRA if provided (after base model is built)
        lora_config = getattr(self.config, "lora_config", None)
        if model is not None and lora_config is not None:
            logger.info("Applying LoRA configuration to model...")
            _build_lora_model(model, lora_config)

        # Compute parameters of the model
        compute_parameters(model)
        return model

    def _compute_data_parallel_size(self):
        """
        Compute the data parallel size based on the parallelism settings.
        """
        parallelism = self.config.parallelism
        tensor_parallel = parallelism.tensor_parallel
        pipeline_parallel = parallelism.pipeline_parallel
        context_parallel = parallelism.context_parallel

        data_parallel = self.world_size // (
                tensor_parallel * pipeline_parallel * context_parallel
        )
        if data_parallel <= 0:
            raise ValueError(
                f"tensor_parallel({tensor_parallel}) * pipeline_parallel({pipeline_parallel}) * "
                f"context_parallel({context_parallel}) must be less than or equal to world_size({self.world_size})."
            )

        parallelism.data_parallel = data_parallel
        if parallelism.data_parallel_shard < 0:
            dp_replicate = 1
        else:
            dp_replicate = max(data_parallel // parallelism.data_parallel_shard, 1)
        parallelism.data_parallel_replicate = dp_replicate
        parallelism.data_parallel_shard = data_parallel // dp_replicate

        logger.info(
            f"Got parallelism settings: {data_parallel=}"
            f"(dp_shard[{parallelism.data_parallel_shard}] * dp_replicate[{dp_replicate}]), "
            f"{tensor_parallel=}, {pipeline_parallel=}, {context_parallel=}"
        )

        # calculate gradient accumulation steps
        base_units = parallelism.data_parallel * self.config.training.local_batch_size
        self._base_units = base_units
        if self.global_batch_size % base_units != 0:
            raise ValueError(
                f"global_batch_size({self.global_batch_size}) must be divisible by "
                f"data_parallel({parallelism.data_parallel}) * "
                f"local_batch_size({self.config.training.local_batch_size})."
            )
        if self.is_inference:
            self.num_accumulation_steps = 1
        elif self.dynamic_batch_enabled:
            # Dynamic batch : the scheduler maps
            # consumed_samples -> GBS. Initial values come from consumed_samples=0.
            self.dynamic_scheduler = build_dynamic_scheduler(self.config, self.global_batch_size, base_units)
            self.num_accumulation_steps = self.dynamic_scheduler.num_accum_at_consumed(0)
            self.global_batch_size = self.dynamic_scheduler.gbs_at_consumed(0)
            logger.info(
                "Dynamic batch enabled: initial global_batch_size=%d, "
                "num_accumulation_steps=%d.",
                self.global_batch_size, self.num_accumulation_steps,
            )
        else:
            self.num_accumulation_steps = self.global_batch_size // base_units
            logger.info(
                f"Calculate global_batch_size={self.global_batch_size}, "
                f"num_accumulation_steps={self.num_accumulation_steps}."
            )
        parallelism.pipeline_parallel_microbatch_size = self.num_accumulation_steps

    def _create_dataset(
            self,
            dataset,
            dataset_config: Optional[Dict],
            use_data_broadcast: bool = False,
    ) -> Optional[Any]:
        """
        Create or validate dataset instance.

        Args:
            dataset (Dataset): The dataset instance.
            dataset_config (Optional[Dict]): The dataset configuration.
            use_data_broadcast (bool): Whether only the source rank should
                construct the configured dataset.

        Returns:
            Optional[Any]: The created or validated dataset instance.
        """
        # If user provided dataset instance, use it directly
        if dataset is not None:
            if (dataset_config is not None and getattr(dataset_config, 'balance_enabled', False)
                    and self.config.parallelism.data_parallel > 1
                    and getattr(dataset, '_balance_plan_source', None) is None):
                raise ValueError('Custom balanced dataset must expose a validated balance plan source.')
            logger.info("Using user-provided dataset instance.")
            return dataset

        # If no config, return None
        if dataset_config is None:
            return None

        validate_balance_config(dataset_config)

        # With batch broadcast enabled, only the source rank in each TP×CP
        # domain should construct the configured dataset.  Other ranks receive
        # the resulting dataset size and use an empty facade; their iterator is
        # never advanced because ``_get_batch_data_broadcast`` receives the
        # batch from the source rank.
        if use_data_broadcast and get_rank() != self.data_broadcast_src_rank:
            logger.info(
                "Rank %s skips train dataset construction; receiving batches from source rank %s.",
                get_rank(), self.data_broadcast_src_rank,
            )
            # Pair exactly the configured source's world-scope build barriers.
            # Megatron counts depend on single-prefix/blend and active splits.
            loader_cfg = self._get_dataloader_config(dataset_config) or {}
            loader_type = loader_cfg.get("type")
            if loader_type == "BlendedMegatronDatasetDataLoader":
                from mindformers.dataset.dataloader.blended_megatron_dataloader import (
                    BlendedMegatronDatasetDataLoader,
                )
                skip_barrier_controller(times=BlendedMegatronDatasetDataLoader.distributed_build_barriers(loader_cfg))
            elif loader_type == "HFDataLoader":
                skip_barrier_controller(times=1)
            elif loader_type == "OrderedIndexDataLoader":
                if loader_cfg.get("use_cache", True) and loader_cfg.get("cache_dir"):
                    skip_barrier_controller(times=1)
            self._sync_distributed_dataset_size(None)
            return self._distributed_dataset_receiver

        # Build dataset from config
        logger.info("Building dataset from config...")
        model_config = (self.model[0].get_gpt_transformer_config()
                        if hasattr(self.model[0], "get_gpt_transformer_config") else None)
        dataset = _build_dataset(
            dataset_config,
            self.config.parallelism,
            local_batch_size=self.config.training.local_batch_size,
            model_config=model_config,
            balance_scheduler=self.dynamic_scheduler,
        )

        if use_data_broadcast:
            logger.info(
                "Rank %s constructed the source train dataset; broadcasting its size.",
                get_rank(),
            )
            self._sync_distributed_dataset_size(dataset)

        return dataset

    @staticmethod
    def _get_dataloader_config(dataset_config):
        """Return the dataloader sub-config from a dataset config.

        Supports both dict and object config forms. Returns ``None`` if the
        dataloader config cannot be determined.
        """
        if isinstance(dataset_config, dict):
            return dataset_config.get("dataloader")
        return getattr(dataset_config, "dataloader", None)

    def _sync_distributed_dataset_size(self, dataset_or_config):
        """Broadcast the source dataset size to the receive-only ranks."""
        if get_rank() == self.data_broadcast_src_rank:
            dataset_size = self._get_dataset_size(dataset_or_config)
            payload = [dataset_size]
        else:
            payload = [None]
        barrier()
        logger.info("Rank %s passed pre-broadcast barrier.", get_rank())
        broadcast_object_list(
            payload,
            src=self.data_broadcast_src_rank,
            group=self.data_broadcast_group,
        )
        if get_rank() != self.data_broadcast_src_rank:
            self._distributed_dataset_receiver = _DistributedDatasetReceiver(payload[0])
            logger.info(
                "Rank %s received source dataset size %s.", get_rank(), payload[0]
            )

    @staticmethod
    def _get_dataset_size(dataset) -> int:
        """
        Get the size of a dataset.
        """
        if hasattr(dataset, "get_dataset_size"):
            return dataset.get_dataset_size()
        if hasattr(dataset, "__len__"):
            return len(dataset)
        # Cannot determine dataset size; raise error per spec
        raise ValueError("Unable to determine dataset size from the provided dataset.")

    def _create_optimizer_and_scheduler(
            self,
            optimizer,
            lr_scheduler,
            optim_config: Optional[Dict],
            lr_config: Optional[Dict],
    ) -> tuple:
        """
        Create optimizer and learning rate scheduler.

        Args:
            optimizer (Any): The optimizer instance.
            lr_scheduler (Any): The learning rate scheduler instance.
            optim_config (Optional[Dict]): The optimizer configuration.
            lr_config (Optional[Dict]): The learning rate scheduler configuration.

        Returns:
            tuple: A tuple containing the optimizer and learning rate scheduler.
        """
        # If user provided instances, use them directly
        if optimizer is not None and lr_scheduler is not None:
            logger.info("Using user-provided optimizer and lr_scheduler instances.")
            return optimizer, lr_scheduler

        # Build from config
        if optim_config is None or lr_config is None:
            logger.warning("No optimizer or lr_scheduler config provided.")
            return None, None

        logger.info("Building optimizer and lr_scheduler from config...")

        # Build learning rate scheduler
        lr_scheduler = _build_lr_scheduler(lr_config, self.config.training.steps)

        # Build optimizer
        optimizer = _build_optimizer(optim_config, self.model, lr_scheduler)
        return optimizer, lr_scheduler

    def _create_built_in_callbacks(self) -> List[TrainerCallback]:
        """
        Create default callbacks.
        """
        checkpoint = self.config.checkpoint
        if not checkpoint.enable_save:
            return [MonitorCallback(), LossCallback()]

        # build checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_path=checkpoint.save_path,
            save_max=checkpoint.save_max,
            save_interleaved_steps=checkpoint.save_interleaved_steps,
            no_save_optim=checkpoint.no_save_optim,
            async_save=checkpoint.async_save,
            prefix=checkpoint.prefix,
            remove_redundancy=checkpoint.remove_redundancy,
            save_global_layout_cache=checkpoint.save_global_layout_cache,
            save_trainable_only=checkpoint.save_trainable_only,
            base_load_path=checkpoint.base_load_path,
            lora_config=getattr(self.config, "lora_config", None),
        )

        return [
            MonitorCallback(),
            LossCallback(),
            checkpoint_callback,
        ]

    def _create_callback_handler(
            self, callbacks: Optional[List], config: Any
    ) -> CallbackHandler:
        """
        Create callback handler.

        Args:
            callbacks (Optional[List]): The list of callbacks.
            config (Any): The configuration.

        Returns:
            CallbackHandler: The created callback handler.
        """
        # Prepare initial callback list
        callback_list = self._create_built_in_callbacks()
        if callbacks:
            callback_list.extend(callbacks)

        # Build callbacks from config and extend
        callback_config = getattr(config, "callbacks", [])
        for callback in callback_config:
            callback_list.append(_build_callback(callback))

        callback_list = ensure_max_logits_reset_callback(
            callback_list,
            getattr(self.config.model, "track_max_attention_logit", False),
        )

        # Create handler with complete list
        cb_handler = CallbackHandler(
            callbacks=callback_list,
            model=self.model,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
        )

        return cb_handler

    def _init_train_state(self):
        """Initialize training state."""
        return TrainerState(
            epoch_step=self.train_epoch_step,
            max_steps=self.config.training.steps,
            save_steps=self.config.checkpoint.save_interleaved_steps,
            global_batch_size=self.global_batch_size,
            num_accumulation_steps=self.num_accumulation_steps,
            is_train_begin=True,
            is_train_end=False,
        )

    def _register_grad_hooks(self):
        """Register backward hooks to cast low-precision gradients to fp32 (single-card only).

        bf16/fp16 parameter gradients are cast to fp32 during backward so that
        gradient accumulation operates in fp32 precision.

        Multi-card runs go through ``fully_shard`` instead, where HSDP's
        ``apply_grad_on_fp32_main_grad`` policy accumulates the reduced gradient onto
        a fp32 ``param.main_grad`` buffer, so these hooks are unnecessary there.
        """
        if self.enable_parallel:
            return

        low_precision_types = (ms.bfloat16, ms.float16)
        hook_count = 0
        for m in self.model:
            for param in m.trainable_params():
                if param.dtype in low_precision_types:
                    hook_count += 1
                    param.register_hook(_cast_grad_to_fp32)

        if hook_count > 0:
            logger.info(
                "[GradReduceFP32] Registered fp32-cast hooks on %d low-precision parameters",
                hook_count,
            )

    def train(
            self,
            checkpoint_path: Optional[str] = None,
            mode: str = "pretrain",
    ):
        """
        Execute the training loop.

        Args:
            checkpoint_path (Optional[str], optional): Path to load checkpoint from. Defaults to None.
            mode (str, optional): Training mode, can be "pretrain" or "finetune". Defaults to "pretrain".

        Raises:
            ValueError: If mode is not "pretrain" or "finetune".
        """
        # Validate mode
        if mode not in ["pretrain", "finetune"]:
            raise ValueError(f"mode must be 'pretrain' or 'finetune', got: {mode}")

        # Initialize training state
        self.state = self._init_train_state()
        # Sync dynamic fields that were computed before state existed.
        self.state.num_accumulation_steps = self.num_accumulation_steps
        self.state.global_batch_size = self.global_batch_size

        if self.parallel_dims is not None and self.parallel_dims.pp_enabled:
            pp_mesh = self.parallel_dims.get_mesh("pp")
            self.pp_metric_reduce_group_size = pp_mesh.size()
            self.pp_metric_reduce_group = pp_mesh.get_group()

        # ``loss_mesh`` is the dp x cp domain and is the right group to all-reduce
        # per-step metric statistics over (loss, MoE aux loss, MoE tokens_per_expert
        # for the auxiliary-loss-free expert_bias update). It must be set even when
        # PP is disabled, otherwise multi-card DP / CP runs would compute the
        # expert_bias delta from per-rank local token counts instead of the
        # global-batch counts, diverging from the single-card baseline.
        if self.parallel_dims is not None and (
                self.parallel_dims.pp_enabled or self.parallel_dims.dp_cp_enabled):
            loss_mesh = self.parallel_dims.get_mesh("loss")
            self.metric_reduce_group_size = loss_mesh.size()
            self.metric_reduce_group = loss_mesh.get_group()

        # Load checkpoint
        configured_path = self.config.checkpoint.load_path
        checkpoint_path = checkpoint_path or configured_path
        if not checkpoint_path and self.config.checkpoint.base_load_path:
            self._load_base_checkpoint(self.config.checkpoint.base_load_path, self.model)
        if checkpoint_path == configured_path and self._pipeline_resume_checkpoint is not None:
            checkpoint_path = self._pipeline_resume_checkpoint
        if checkpoint_path:
            # A pipeline-parallel trainer shares one optimizer across all model
            # stages. Pass the complete stage list so _load_checkpoint can manage
            # the fp32 master-weight lifecycle around the whole load.
            self._load_checkpoint(checkpoint_path, self.model, self.optimizer)

        # A resumed run whose step already reached training.steps would fall through
        # the training loop and exit successfully without a single step, which always
        # means a misconfiguration (most often global_batch_size changed on resume,
        # which rescales the checkpoint's step -- see _load_checkpoint).
        if self._resumed and self.state.global_step >= self.state.max_steps:
            logger.warning(
                "Resumed global_step (%d) >= training.steps (%d): the training loop "
                "will run 0 steps and exit immediately. If global_batch_size was changed "
                "on resume, the checkpoint's step was rescaled by (ckpt_gbs / current_gbs) "
                "to keep the sample budget -- increase training.steps (and "
                "lr_scheduler.total_steps) accordingly, or set checkpoint.no_load_optim=True "
                "to load weights only without restoring the step.",
                self.state.global_step, self.state.max_steps,
            )

        # Register gradient hooks for fp32 accumulation
        self._register_grad_hooks()

        self.monitor.setup(self.config, self.state)

        # Call train begin callback
        self.callback_handler.on_train_begin(self.config, self.state)

        # Execute training loop
        try:
            self._inner_train_loop()
        finally:
            source = getattr(self, '_balance_source', None)
            if source is not None:
                source.close()

        # Call train end callback
        self.callback_handler.on_train_end(self.config, self.state)

        self.monitor.close()

        if self.communication_init:
            destroy_process_group()

    def inference(self, input_data=None, max_new_tokens=None,
                  output=None, batch_size=None, dataset_field="instruction"):
        """Run greedy text generation with the PyNative model.

        Requires ``run_mode: predict`` in the config;
        optional arguments override their ``inference.*`` config values.

        Args:
            input_data (str, dict, or list, optional): The inference
                prompt(s) (see ``InferenceConfig.input_data``). Defaults to
                ``inference.input_data``.
            max_new_tokens (int, optional): Number of tokens to generate.
            output (str, optional): Result dump path (format by extension).
            batch_size (int, optional): Samples decoded per forward.
            dataset_field (str, optional): JSON key holding the prompt text
                in each record. Defaults to ``"instruction"``.

        Returns:
            ``list[(sample_idx, generated_ids)]``; failed samples are
            recorded as ``{"error": ...}`` lines in the output.
        """
        if not self.is_inference:
            raise RuntimeError(
                "Trainer.inference() requires `run_mode: predict` "
                "in the config."
            )
        inference_config = self.config.inference
        if input_data is None:
            input_data = inference_config.input_data
        if output is None:
            output = inference_config.output
        if max_new_tokens is None:
            max_new_tokens = inference_config.max_new_tokens
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if batch_size is None:
            batch_size = inference_config.batch_size
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        records = normalize_input(input_data)

        rank = get_rank()

        pp_ctx = None
        if self.parallel_dims is not None and self.parallel_dims.pp_enabled:
            self._validate_pp_inference()
            pp_mesh = self.parallel_dims.get_mesh("pp")
            pp_ranks = pp_mesh.get_rank_list_along_axis("pp")
            pp_ctx = PipelineInferenceContext(
                schedule=self.schedule,
                is_last_stage=self.has_last,
                group=pp_mesh.get_group(),
                # Global rank of this line's last stage: the rank list is
                # stage-ordered, and MindSpore's broadcast src is a global
                # rank even under a sub group.
                src=pp_ranks[-1],
            )

        model = self.model[0]
        for m in self.model:
            # construct returns logits (not loss) once set_train(False).
            m.set_train(False)
        gpt_model = getattr(model, "model", None)
        if getattr(gpt_model, "mtp_process", False):
            raise RuntimeError(
                "The inference model still has its training-only MTP loss branch "
                "enabled. Set model.num_nextn_predict_layers to 0 before building "
                "the model."
            )

        self._load_inference_checkpoint(model)

        parallelism = self.config.parallelism
        sequence_divisor = parallelism.tensor_parallel * parallelism.context_parallel

        sample_results = generate_from_records(
            model=self.model,
            tokenizer=self.tokenizer,
            records=records,
            instruction_field=dataset_field,
            sequence_divisor=sequence_divisor,
            parallel_dims=self.parallel_dims,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            max_seq_length=self.config.model.seq_length,
            rank=rank,
            output_path=output,
            pp_ctx=pp_ctx,
        )
        if self.communication_init:
            barrier()
            destroy_process_group()
        return sample_results

    def _load_base_checkpoint(self, base_path, models):
        """Load a complete base model without touching the optimizer or train state."""
        if not base_path or not os.path.exists(base_path):
            raise ValueError(f"base_load_path does not exist: {base_path!r}")
        stages = models if isinstance(models, (list, tuple)) else [models]
        if is_hf_checkpoint(base_path):
            for stage in stages:
                load_hf_checkpoint(
                    pretrained_model_dir=base_path,
                    network=stage,
                    balanced_load=self.config.checkpoint.load_balanced,
                    reshard_worker_num=self.config.checkpoint.reshard_worker_num,
                )
            return
        base_checkpoint = get_checkpoint_path(base_path)
        for stage in stages:
            load_checkpoint(
                checkpoint=base_checkpoint,
                network=stage,
                balanced_load=self.config.checkpoint.load_balanced,
                reshard_worker_num=self.config.checkpoint.reshard_worker_num,
            )

    def _prepare_adapter_load(self, checkpoint_path, models):
        """Validate an adapter manifest and load its required base checkpoint."""
        manifest_path = get_adapter_manifest_path(checkpoint_path)
        if manifest_path is None:
            return False

        base_path = self.config.checkpoint.base_load_path
        if not base_path:
            raise ValueError("An adapter-only checkpoint requires checkpoint.base_load_path.")
        with open(manifest_path, "r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        expected_fingerprint = manifest.get("base_fingerprint")
        actual_fingerprint = get_base_checkpoint_fingerprint(base_path)
        if expected_fingerprint is None or actual_fingerprint is None:
            logger.warning(
                "Cannot fully verify adapter base checkpoint fingerprint: expected=%s, actual=%s. "
                "Loading will continue using base_load_path='%s'.",
                expected_fingerprint, actual_fingerprint, base_path,
            )
        elif expected_fingerprint != actual_fingerprint:
            raise ValueError("base_load_path fingerprint does not match the adapter checkpoint.")
        self._load_base_checkpoint(base_path, models)
        return True

    def _validate_pp_inference(self):
        """Reject PP schedule features that assume backward.

        Forward-only stages turn every BWD step into a no-op, so features
        built around backward are meaningless or unsafe. Fail fast instead
        of hanging in a collective.
        """
        parallelism = self.config.parallelism
        if parallelism.pipeline_parallel_interleave_num > 1:
            raise NotImplementedError(
                "PP inference requires pipeline_parallel_interleave_num=1, got "
                f"{parallelism.pipeline_parallel_interleave_num}."
            )
        if parallelism.pipeline_parallel_overlap_b_f:
            raise NotImplementedError(
                "PP inference does not support pipeline_parallel_overlap_b_f; "
                "set it to False."
            )
        if self.config.swap.enable:
            raise NotImplementedError(
                "PP inference does not support activation swap; set swap.enable "
                "to False."
            )

    def _load_inference_checkpoint(self, model):
        """Load weights for inference (HF safetensors or MindFormers format).

        Separate from the resume-oriented ``_load_checkpoint``: optimizer
        snapshots and step restore do not apply to a forward-only run. The
        weights path is the training knob ``checkpoint.load_path``; a
        missing path raises (random weights would produce garbage), and
        the format is detected automatically.
        """
        checkpoint_config = self.config.checkpoint
        checkpoint_dir = checkpoint_config.load_path
        if not is_checkpoint_path_valid(checkpoint_dir):
            raise ValueError(
                f"Inference requires valid weights under checkpoint.load_path "
                f"(got {checkpoint_dir!r}); a forward-only run on random "
                f"initialization would produce garbage output."
            )
        is_adapter = self._prepare_adapter_load(checkpoint_dir, model)
        if not is_adapter and is_hf_checkpoint(checkpoint_dir):
            load_hf_checkpoint(
                pretrained_model_dir=checkpoint_dir,
                network=model,
                balanced_load=checkpoint_config.load_balanced,
                reshard_worker_num=checkpoint_config.reshard_worker_num,
            )
        else:
            load_checkpoint(
                # Forward-only run: the optimizer side of the checkpoint is never read.
                checkpoint=get_checkpoint_path(checkpoint_dir, require_optimizer=False),
                network=model,
                balanced_load=checkpoint_config.load_balanced,
                reshard_worker_num=checkpoint_config.reshard_worker_num,
            )

    def _load_checkpoint(
            self,
            checkpoint_path: str,
            model,
            optimizer=None,
            global_step: Optional[int] = None,
    ):
        """
        Load checkpoint from file.

        Args:
            checkpoint_path (str): The path to the checkpoint file.
            model (PreTrainedModel or list[PreTrainedModel]): The model instance,
                or all pipeline stages sharing the optimizer.
            optimizer (Any, optional): The optimizer instance. Defaults to None.
            global_step (Optional[int], optional): The global step. Defaults to None.

        Raises:
            ValueError: If model is None.
        """
        if model is None:
            raise ValueError("model is None, cannot load checkpoint.")

        models = model if isinstance(model, (list, tuple)) else [model]
        if not models or any(stage is None for stage in models):
            raise ValueError("model contains None, cannot load checkpoint.")

        if not is_checkpoint_path_valid(checkpoint_path):
            return

        self._prepare_adapter_load(checkpoint_path, models)

        checkpoint = self.config.checkpoint
        loaded_optimizer_names = None if checkpoint.no_load_optim else set()
        # With `no_load_optim=True` only the model weights are read back, so the optimizer
        # files must not take part in the integrity check of the checkpoint directory.
        checkpoint_path = get_checkpoint_path(
            checkpoint_path, require_optimizer=not checkpoint.no_load_optim
        )
        logger.info(f"Loading checkpoint from: {checkpoint_path}")

        if is_hf_checkpoint(checkpoint_path):
            if not checkpoint.no_load_optim:
                raise ValueError(
                    "Resume training (no_load_optim=False) is not supported for HuggingFace checkpoints."
                )
            for stage in models:
                load_hf_checkpoint(
                    pretrained_model_dir=checkpoint_path,
                    network=stage,
                    balanced_load=checkpoint.load_balanced,
                    reshard_worker_num=checkpoint.reshard_worker_num
                )
        else:
            common_file = os.path.join(checkpoint_path, "common.json")
            common_info = CommonInfo.load_common(common_file)

            if not checkpoint.no_load_optim:
                # An explicit train(checkpoint_path=...) can select a checkpoint
                # after the schedule has already been built.
                saved_policy = common_info.pipeline_parallel_moe_detection
                parallelism = getattr(self.config, "parallelism", None)
                if (saved_policy is not None and getattr(parallelism, "pipeline_parallel", 1) > 1
                        and saved_policy != parallelism.pipeline_parallel_moe_detection):
                    raise ValueError(
                        f"Checkpoint pipeline MoE policy {saved_policy!r} differs from the active policy "
                        f"{parallelism.pipeline_parallel_moe_detection!r}. Set checkpoint.load_path before "
                        "constructing Trainer so it can restore the checkpoint's pipeline policy."
                    )
                if optimizer is None:
                    raise ValueError("If no_load_optim is False, optimizer is required.")

                if not has_optimizer_ckpt(checkpoint_path):
                    raise ValueError(
                        f"no_load_optim is False but no optimizer checkpoint found in {checkpoint_path}. "
                        "Please ensure the checkpoint directory contains optimizer weight files "
                        "(*-opt-*.safetensors), or set no_load_optim=True to skip optimizer loading."
                    )

                global_step = common_info.global_step
                self._resumed = True
                balance_source = getattr(self, '_balance_source', None)
                balanced = self._uses_data_balance()
                if balanced:
                    consumed = getattr(common_info, 'consumed_samples', None)
                    if consumed is None:
                        consumed = (self.dynamic_scheduler.consumed_samples_at_step(global_step)
                                    if self.dynamic_batch_enabled else global_step * self.global_batch_size)
                    self._consumed_samples = int(consumed)
                    self.state.consumed_samples = self._consumed_samples
                    if balance_source is not None:
                        balance_source.restore(self._consumed_samples, int(global_step))
                elif self.dynamic_batch_enabled:
                    # Dynamic: skip consumed_samples // base_units micro-batches. Use the
                    # persisted consumed_samples; fall back to recomputing from global_step
                    # for old checkpoints without the field.
                    saved_consumed = getattr(common_info, "consumed_samples", None)
                    if saved_consumed is not None:
                        self._consumed_samples = int(saved_consumed)
                    else:
                        self._consumed_samples = self.dynamic_scheduler.consumed_samples_at_step(global_step)
                    self.state.consumed_samples = self._consumed_samples
                    skip_micros = self._consumed_samples // self._base_units
                    if skip_micros > 0:
                        self.train_dataset.set_init_step(skip_micros)
                    logger.info(
                        "Resume dataset (dynamic batch): skip %d micro-batches "
                        "(consumed_samples=%d, global_step=%d).",
                        skip_micros, self._consumed_samples, global_step,
                    )
                else:
                    saved_consumed = getattr(common_info, "consumed_samples", None)
                    if saved_consumed is None:
                        saved_global_batch_size = common_info.global_batch_size or self.global_batch_size
                        saved_consumed = common_info.global_step * saved_global_batch_size
                        logger.info(
                            "Checkpoint has no consumed_samples; inferred %d from "
                            "global_step=%d and global_batch_size=%d.",
                            saved_consumed, common_info.global_step, saved_global_batch_size,
                        )
                    self._consumed_samples = int(saved_consumed)

                    if common_info.global_batch_size and common_info.global_batch_size != self.global_batch_size:
                        global_step = int(
                            common_info.global_step
                            * (common_info.global_batch_size / self.global_batch_size)
                        )
                        logger.warning(
                            f"Scaled global step: {common_info.global_step} -> {global_step} "
                            f"(batch size changed from {common_info.global_batch_size} to {self.global_batch_size}). "
                            f"The step count is rescaled to keep the consumed-sample budget unchanged; "
                            f"training.steps (and lr_scheduler.total_steps) are NOT rescaled automatically."
                        )

                    skip_micros = self._consumed_samples // self._base_units
                    if skip_micros > 0:
                        self.train_dataset.set_init_step(skip_micros)
                    self.state.consumed_samples = self._consumed_samples
                    logger.info(
                        "Resume dataset (static batch): skip %d micro-batches "
                        "(consumed_samples=%d, global_step=%d).",
                        skip_micros, self._consumed_samples, global_step,
                    )

                self.state.global_step = global_step
                restore_checkpoint_rng_state(checkpoint_path)

                # Restore the NaN/Inf skip counters so the cumulative statistic stays
                # meaningful and the max_consecutive_skipped_steps guard keeps counting
                # across the resume. Checkpoints written before these fields existed
                # carry None; fall back to 0.
                self.state.skipped_steps = int(getattr(common_info, "skipped_steps", None) or 0)
                self.state.consecutive_skipped_steps = int(
                    getattr(common_info, "consecutive_skipped_steps", None) or 0
                )
                if self.state.skipped_steps or self.state.consecutive_skipped_steps:
                    logger.info(
                        "Resume NaN/Inf skip counters: total skipped=%d, consecutive skipped=%d.",
                        self.state.skipped_steps, self.state.consecutive_skipped_steps,
                    )

            for stage in models:
                stage_loaded_names = load_checkpoint(
                    checkpoint=checkpoint_path,
                    network=stage,
                    optimizer=optimizer if not checkpoint.no_load_optim else None,
                    global_step=global_step,
                    balanced_load=checkpoint.load_balanced,
                )
                if loaded_optimizer_names is not None:
                    loaded_optimizer_names.update(stage_loaded_names)

        # Preserve masters restored on any local PP/VPP stage. Refresh only
        # missing masters, or all masters for weights-only loading (None).
        if optimizer is not None:
            optimizer.reload_main_params_from_model(loaded_optimizer_names)

    def _inner_train_loop(self):
        """
        Internal training loop with gradient accumulation support.
        """
        # Create dataset iterator. On resume, set_init_step(skip) (called in
        # _load_checkpoint) makes this first iterator start at the resume position.
        # Epoch-wrap recreates (in _next_batch) reset the offset to 0 so each new
        # epoch starts at its first item, matching fresh training.
        self._dataset_iter = self._create_dataset_iterator(self.train_dataset)

        for m in self.model:
            if hasattr(m, "set_train"):
                m.set_train(True)

        # Training loop
        logger.info("Start training loop...")
        step = self.state.global_step

        with Profiler(self.config.profiler) as prof:
            while step < self.state.max_steps:
                # Epoch begin callback
                if step % self.state.epoch_step == 0 and step > 0:
                    self.callback_handler.on_epoch_begin(self.config, self.state)
                    self.state.update_epoch()

                # Dynamic batch (sample-driven): refresh num_accumulation_steps and
                # derived items from consumed_samples BEFORE running this step, so the
                # step consumes the right number of micro-batches. No-op when the
                # accumulation value is unchanged.
                if self.dynamic_batch_enabled:
                    self._update_dynamic_batch(self._consumed_samples)

                # Step begin callback
                self.callback_handler.on_step_begin(self.config, self.state)

                if self._uses_data_balance():
                    self._prepare_balance_step()

                # Gradient accumulation: accumulate over micro-batches
                loss = 0.0
                grad_norm = 0.0
                self.monitor.reset()
                self.monitor.record("moe_tpe_step_begin")

                if self.parallel_dims and self.parallel_dims.pp_enabled:
                    loss, grad_norm = self.training_pp_step()
                else:
                    loss, grad_norm = self.training_step(step=step)

                # Advance consumed_samples by this step's GBS (dynamic drives the
                # schedule with it; static uses it for logging). Persisted via
                # state.consumed_samples for dynamic-batch resume.
                self._consumed_samples += self.global_batch_size
                self.state.consumed_samples = self._consumed_samples
                if self._balance_source is not None:
                    committed = self._balance_source.commit_step()
                    if committed['consumed_samples'] != self._consumed_samples:
                        raise RuntimeError('Balance/trainer committed consumption budget diverged.')

                # Update state
                self.state.global_step += 1
                step = self.state.global_step

                # Step end callback (pass loss)
                self.callback_handler.on_step_end(
                    self.config, self.state, loss=loss, grad_norm=grad_norm, monitor=self.monitor,
                    metric_reduce_group=self.metric_reduce_group,
                    metric_reduce_group_size=self.metric_reduce_group_size,
                    pp_metric_reduce_group=self.pp_metric_reduce_group,
                    pp_metric_reduce_group_size=self.pp_metric_reduce_group_size,
                    has_last=self.has_last,
                )
                self.monitor.flush(step)

                # Epoch end callback (pass loss)
                if step % self.state.epoch_step == 0:
                    self.callback_handler.on_epoch_end(self.config, self.state)

                # Profiler step notification
                prof.step()

    def _uses_data_balance(self) -> bool:
        """Include receive-only ranks in balanced-step error synchronization."""
        config = getattr(self, 'config', None)
        return (getattr(getattr(config, 'train_dataset', None), 'balance_enabled', False)
                and getattr(getattr(config, 'parallelism', None), 'data_parallel', 1) > 1)

    def _prepare_balance_step(self) -> None:
        """Check the local step boundary and synchronize preparation failures."""
        error = None
        source = self._balance_source
        if source is not None:
            try:
                source.begin_step(self._consumed_samples, self.global_batch_size, self.num_accumulation_steps)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # All ranks must learn about any preparation failure before collectives.
                error = exc
        if self.enable_parallel and self.world_size > 1:
            status = Tensor(np.asarray([int(error is not None)], dtype=np.int32))
            all_reduce(status, op=ops.ReduceOp.MAX)
            if int(status.asnumpy()[0]) and error is None:
                error = RuntimeError('Another rank failed balance step preparation.')
        if error is not None:
            if source is not None:
                source.close()
            raise RuntimeError('Balance step preparation aborted before model collectives.') from error

    def _create_dataset_iterator(self, dataset):
        """
        Create an iterator for the dataset using MindSpore Dataset API.

        Args:
            dataset (Dataset): The dataset instance.

        Returns:
            DatasetIterator: The dataset iterator.

        Raises:
            ValueError: If dataset is None.
            TypeError: If dataset does not support create_dict_iterator.
        """
        if dataset is None:
            raise ValueError("dataset is None, cannot create dataset iterator.")

        if not hasattr(dataset, "create_dict_iterator"):
            raise TypeError(
                f"Dataset type {type(dataset)} does not support create_dict_iterator()"
            )
        return dataset.create_dict_iterator(
            output_numpy=False, num_epochs=self.train_num_epochs
        )

    def get_batch(self, dataset_iter) -> Dict[str, Any]:
        """
        Get a batch of data from the dataset.

        Args:
            dataset_iter (DatasetIterator): Dataset iterator.

        Returns:
            Dict[str, Any]: Dictionary containing batch data.
        """
        use_remove_redundant_dataset = getattr(
            self.config, "use_remove_redundant_dataset", False
        )

        if self.enable_data_broadcast:
            data = self._get_batch_data_broadcast(dataset_iter)
        elif use_remove_redundant_dataset:
            data = self._get_batch_remove_redundant(dataset_iter)
        else:
            data = self._get_batch_naive(dataset_iter)

        # Ensure dict output
        if data is not None and not isinstance(data, dict):
            if isinstance(data, (tuple, list)):
                data = {"input_ids": data[0]} if len(data) > 0 else {}
        if data is None:
            return {}
        model = self.model[0] if self.model else None
        model_cfg = getattr(model, "transformer_config", None)
        if model_cfg is None:
            model_cfg = getattr(model, "config", None)
        is_dryrun = getattr(model_cfg, "is_dryrun", False)
        return _keep_actual_seq_len_on_host(data, is_dryrun)

    def _get_batch_distributed(self, dataset_iter):
        """Fetch next batch in distributed dataset mode (simplified)."""
        return next(dataset_iter)

    def _get_batch_remove_redundant(self, dataset_iter):
        """Fetch next batch in remove-redundant mode (simplified)."""
        return next(dataset_iter)

    def _get_batch_naive(self, dataset_iter):
        """Fetch next batch in naive loading mode (simplified)."""
        return next(dataset_iter)

    def _get_batch_data_broadcast(self, dataset_iter):
        """Fetch a batch on the source rank and broadcast it within the data domain."""
        rank = get_rank()
        if rank == self.data_broadcast_src_rank:
            try:
                data = next(dataset_iter)
                packed_data = self._pack_broadcast_data(data)
            except StopIteration:
                obj = [{"end": True, "data": None}]
                broadcast_object_list(
                    obj,
                    src=self.data_broadcast_src_rank,
                    group=self.data_broadcast_group,
                )
                raise
            except Exception as exc:
                obj = [{"end": False, "error": f"{type(exc).__name__}: {exc}"}]
                broadcast_object_list(obj, src=self.data_broadcast_src_rank, group=self.data_broadcast_group)
                raise RuntimeError('Source dataset read or packing failed; terminate the distributed job.') from exc
            obj = [{"end": False, "data": packed_data}]
        else:
            obj = [None]

        broadcast_object_list(
            obj,
            src=self.data_broadcast_src_rank,
            group=self.data_broadcast_group,
        )
        payload = obj[0]
        if payload.get('error'):
            raise RuntimeError(f"Source dataset read or packing failed: {payload['error']}")
        if payload["end"]:
            raise StopIteration
        return self._unpack_broadcast_data(payload["data"])

    @classmethod
    def _pack_broadcast_data(cls, data):
        """Convert tensors in a nested batch object into pickle-friendly arrays."""
        if isinstance(data, Tensor):
            return {"__data_broadcast_type__": "tensor", "value": data.asnumpy()}
        if isinstance(data, np.ndarray):
            return {"__data_broadcast_type__": "ndarray", "value": data}
        if isinstance(data, dict):
            return {k: cls._pack_broadcast_data(v) for k, v in data.items()}
        if isinstance(data, tuple):
            return {
                "__data_broadcast_type__": "tuple",
                "value": [cls._pack_broadcast_data(v) for v in data],
            }
        if isinstance(data, list):
            return [cls._pack_broadcast_data(v) for v in data]
        return data

    @classmethod
    def _unpack_broadcast_data(cls, data):
        """Restore a nested broadcast batch object for model execution."""
        if isinstance(data, dict):
            data_type = data.get("__data_broadcast_type__")
            if data_type in ("tensor", "ndarray"):
                return Tensor(data["value"])
            if data_type == "tuple":
                return tuple(cls._unpack_broadcast_data(v) for v in data["value"])
            return {k: cls._unpack_broadcast_data(v) for k, v in data.items()}
        if isinstance(data, list):
            return [cls._unpack_broadcast_data(v) for v in data]
        return data

    def training_step(self, step=None):
        """Accumulate gradients over micro-batches.

        Each micro-batch is fetched individually via ``_next_batch`` at
        ``local_batch_size`` granularity. This path is shared by both static
        (fixed ``num_accumulation_steps``) and dynamic (varying
        ``num_accumulation_steps``) batch training.

        Args:
            step (int, optional): Current optimizer step for error reporting.

        Returns:
            Tuple[Tensor, Tensor]: Accumulated loss and global gradient norm.
        """
        loss = 0.0
        denominator = 0.0
        grad_norm = 0.0
        for micro_step in range(self.num_accumulation_steps):
            # Keep reduce-scatter enabled on every micro-batch so full, unsharded
            # gradients do not survive across accumulation steps. The HSDP
            # replicate all-reduce is linear, so defer only that second-level
            # reduction until the final micro-batch after the locally sharded
            # gradients have accumulated.
            is_last_micro_step = micro_step == self.num_accumulation_steps - 1
            self._set_requires_all_reduce(is_last_micro_step)
            micro_inputs = self._next_batch()

            try:
                micro_loss = self._forward_backward(self.model, micro_inputs)
            except Exception as e:
                raise RuntimeError(f"Error in training step {step}.") from e
            if self.calculate_per_token_loss and _is_per_token_pair(micro_loss):
                micro_loss, micro_denominator = micro_loss
                denominator += micro_denominator
                # Report the token-weighted micro-batch loss so the monitor keeps showing a
                # loss value rather than an unnormalised sum.
                micro_loss_report = micro_loss / micro_denominator
            else:
                micro_loss_report = micro_loss
            if isinstance(micro_loss, DTensor):
                micro_loss = micro_loss.to_local()
            loss += micro_loss

            self.monitor.record("local_loss", micro_loss_report,
                                context={"micro_step": micro_step, "model": self.model})

            # Only perform optimizer step after gradient accumulation
            if micro_step >= self.num_accumulation_steps - 1:
                per_token_step = self.calculate_per_token_loss and not isinstance(denominator, float)
                if per_token_step:
                    loss, denominator = self._finalize_per_token_grads(loss, denominator)
                # Compute grad norm and update optimizer
                grad_norm = self._optimizer_update(loss=loss)

                # Loss reduction for parallel training
                if per_token_step:
                    # Already globally reduced as sum(loss)/sum(tokens) -- a second
                    # all_reduce would average an already-global value.
                    loss = loss / denominator
                elif self.enable_parallel:
                    all_reduce(loss, op=ops.ReduceOp.SUM)
                    loss /= self.world_size
                if self.monitor.should_record("device_loss"):
                    self.monitor.record("device_loss", loss)
                if self.monitor.should_record("device_norm"):
                    self.monitor.record("device_norm")
        return loss, grad_norm

    def _set_requires_all_reduce(self, requires_all_reduce: bool) -> None:
        """Control HSDP replicate all-reduce for every local model partition."""
        for model in self.model:
            if isinstance(model, HSDPModule):
                model.set_requires_all_reduce(requires_all_reduce)

    def training_pp_step(self):
        """Perform a training step for pipeline parallelism.

        Micro-batches are collected at ``local_batch_size`` granularity and
        concatenated along dim 0 for the PP schedule to split equally by
        ``micro_batch_num``. This path is shared by both static and dynamic
        batch training.

        Returns:
            Tuple[Tensor, Tensor]: Tuple containing loss and global norm.
        """
        inputs = self._collect_micro_batches(self.num_accumulation_steps)
        loss = self.compute_pp_loss(inputs)

        if self.calculate_per_token_loss:
            # Every rank takes part in the reduction (non-last stages contribute 0), so the
            # gradient divisor is identical across the pipeline.
            numerator, denominator = loss if isinstance(loss, tuple) else (0.0, 0.0)
            numerator, denominator = self._finalize_per_token_grads(numerator, denominator)
            global_norm = self._optimizer_update(loss=numerator)
            return numerator / denominator, global_norm

        global_norm = self._optimizer_update(loss=loss)

        if self.has_last:
            if isinstance(loss, DTensor):
                loss = loss.to_local()
            all_reduce(loss, op=ops.ReduceOp.SUM, group=self.metric_reduce_group)
            loss /= self.metric_reduce_group_size

        return loss, global_norm


    def _next_batch(self) -> Dict[str, Any]:
        """Read a micro-batch and agree on IO failures before model collectives."""
        balanced = self._uses_data_balance()
        if not balanced or getattr(self, '_collecting_balance_step', False):
            return self._next_batch_unchecked()
        data, error = None, None
        try:
            data = self._next_batch_unchecked()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Any source read error must be synchronized across ranks.
            error = exc
        self._sync_balance_read_error(error)
        return data

    def _sync_balance_read_error(self, error) -> None:
        """Make a live source's Python read failure visible to every DP/PP domain."""
        if self.enable_parallel and self.world_size > 1:
            status = Tensor(np.asarray([int(error is not None)], dtype=np.int32))
            all_reduce(status, op=ops.ReduceOp.MAX)
            if int(status.asnumpy()[0]) and error is None:
                error = RuntimeError('Another training rank failed dataset IO.')
        if error is not None:
            raise RuntimeError('Balance dataset IO aborted before model collectives.') from error

    def _next_batch_unchecked(self) -> Dict[str, Any]:
        """Fetch the next micro-batch; on exhaustion (epoch wrap) recreate the
        iterator and retry."""
        try:
            return self.get_batch(self._dataset_iter)
        except StopIteration:
            if self._uses_data_balance():
                # MindSpore reports each epoch boundary with StopIteration even
                # when the same iterator still has future native epochs. Do not
                # create concurrent consumers of the shared iterable bridge.
                try:
                    return self.get_batch(self._dataset_iter)
                except StopIteration:
                    if hasattr(self._dataset_iter, 'stop'):
                        self._dataset_iter.stop()
            if self._resumed and self.dynamic_batch_enabled:
                if self._balance_source is None:
                    self.train_dataset.set_init_step(0)
            self._dataset_iter = self._create_dataset_iterator(self.train_dataset)
            return self.get_batch(self._dataset_iter)

    def _update_dynamic_batch(self, consumed_samples: int) -> None:
        """Refresh ``num_accumulation_steps`` and derived items per the scheduler for
        the current ``consumed_samples``. No-op when the value is unchanged; otherwise
        syncs state, PP microbatch size, aux-loss scale, and (for PP) the schedule."""
        new_accum = self.dynamic_scheduler.num_accum_at_consumed(consumed_samples)
        if new_accum == self.num_accumulation_steps:
            return
        new_gbs = self.dynamic_scheduler.gbs_at_consumed(consumed_samples)
        self.num_accumulation_steps = new_accum
        self.global_batch_size = new_gbs
        # Sync to state so callbacks (LossCallback etc.) read the current
        # per-step micro-batch count for aux / MTP / indexer loss division.
        self.state.num_accumulation_steps = new_accum
        self.state.global_batch_size = new_gbs
        self.config.parallelism.pipeline_parallel_microbatch_size = new_accum
        # Auxiliary loss (MoE/MTP/indexer) backward scaling includes
        # 1/num_accumulation_steps and must be refreshed synchronously.
        set_auxiliary_loss_backward_scale(
            parallelism=self.config.parallelism,
            enable_parallel=self.enable_parallel,
            gradient_accumulation_steps=new_accum,
            calculate_per_token_loss=self.calculate_per_token_loss,
        )
        if self.parallel_dims and self.parallel_dims.pp_enabled:
            self._update_pipeline_microbatch(new_accum)

    def _update_pipeline_microbatch(self, new_num_accum: int) -> None:
        """Update schedule micro_batch_num at runtime and rebuild the PP schedule.

        Mutates ``micro_batch_num``, rebuilds ``split_micro_batch`` and the exec
        order, and refreshes ``loss_scale`` on every stage (which embeds
        ``1/num_accumulation_steps``).

        For interleaved (VP) schedules the round list (``n_microbatch_per_round``)
        is rebuilt from the new ``micro_batch_num`` BEFORE ``build_exec_order()``:
        hyper_parallel's ``build_exec_order`` does not resize it, so without this
        ``forward_stage_index`` / ``backward_stage_index`` would ``IndexError`` on
        the stale round list once accum grows.

        Args:
            new_num_accum (int): New gradient accumulation steps (== PP micro_batch_num).
        """
        sched = self.schedule
        if sched is None:
            return
        sched.micro_batch_num = new_num_accum
        # Rebuild n_microbatch_per_round from the new micro_batch_num BEFORE
        # build_exec_order(), otherwise interleaved (VP) schedules IndexError on
        # the stale round list when accum grows.
        if hasattr(sched, '_init_round_layout'):
            sched._init_round_layout()
        # Rebuild split_micro_batch using the same platform micro_batch factory
        # that was used when the schedule was constructed.
        # Must fail-fast on error: if split_micro_batch stays at the old count
        # while micro_batch_num/exec_order have been updated, the mismatch between
        # split_microbatches and run_microbatches counts will cause silent data
        # corruption.
        try:
            sched.split_micro_batch = _MicroBatch(
                new_num_accum, sched._args_batch_dim, sched._kwargs_batch_dim)
        except Exception as e:
            raise RuntimeError(
                f"Rebuild split_micro_batch for micro_batch_num={new_num_accum} failed; "
                f"aborting to avoid split/schedule mismatch."
            ) from e
        sched.build_exec_order()
        # Must mirror the initial seed built in ``apply_pp``: with
        # ``calculate_per_token_loss`` the micro-batches' token-loss sums are accumulated
        # rather than averaged, and the single division happens in
        # ``_finalize_per_token_grads``, so the 1/accum factor must stay out of the seed.
        # Hard-coding True here would make a runtime accum change silently rescale every
        # gradient by 1/accum relative to the initial seed, with no visible effect on the
        # reported loss.
        new_loss_scale = float(get_loss_sense(
            parallelism=self.config.parallelism,
            enable_parallel=self.enable_parallel,
            gradient_accumulation_steps=new_num_accum,
            apply_gradient_accumulation=not self.calculate_per_token_loss,
        ).asnumpy().item())
        for stage in sched.stages:
            stage.loss_scale = new_loss_scale
        logger.info("Pipeline schedule rebuilt for micro_batch_num=%d.", new_num_accum)

    def _collect_micro_batches(self, num_micro_batches: int) -> Dict[str, Any]:
        """Agree on whole-step PP IO errors once, before entering the schedule."""
        balanced = self._uses_data_balance()
        if not balanced:
            return self._collect_micro_batches_unchecked(num_micro_batches)
        data, error = None, None
        self._collecting_balance_step = True
        try:
            data = self._collect_micro_batches_unchecked(num_micro_batches)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # PP ranks must agree on all read and collation failures.
            error = exc
        finally:
            self._collecting_balance_step = False
        self._sync_balance_read_error(error)
        return data

    def _collect_micro_batches_unchecked(self, num_micro_batches: int) -> Dict[str, Any]:
        """Fetch ``num_micro_batches`` micro-batches and concatenate along dim 0 into a single batch.

        After stacking, batch dim = ``num_micro_batches * local_batch_size`` == ``micro_batch_num * local_batch_size``,
        which the PP ``schedule.run`` then splits equally by ``micro_batch_num``.

        Args:
            num_micro_batches (int): Number of micro-batches (== current ``num_accumulation_steps``).

        Returns:
            Dict[str, Any]: Concatenated input dict.
        """
        batches = [self._next_batch() for _ in range(num_micro_batches)]
        if not batches:
            return {}
        stacked = {}
        for key in batches[0]:
            values = [b[key] for b in batches]
            first = values[0]
            # Use concat along dim 0 (not stack: stack adds a new dim, turning
            # (lbs, seq) into (n, lbs, seq), which breaks the schedule's
            # equal-split of dim 0 by micro_batch_num).
            if isinstance(first, Tensor):
                stacked[key] = ops.concat(values, 0)
            elif isinstance(first, np.ndarray):
                stacked[key] = np.concatenate(values, axis=0)
            else:
                stacked[key] = values
        return stacked

    def compute_loss(self, model, inputs: Dict[str, Any]):
        """
        Compute loss for the model.

        Args:
            model (PreTrainedModel): Model instance.
            inputs (Dict[str, Any]): Input data dictionary.

        Returns:
            Tensor: Computed loss value.
        """
        # Forward pass
        outputs = model[0](**inputs)

        # Compute loss
        if self.compute_loss_func is not None:
            # Get labels from inputs
            labels = inputs.get("labels", None)

            # Use user-defined loss function
            loss = self.compute_loss_func(outputs, labels)
        else:
            loss = self._extract_model_loss(outputs)

        # return value must be Tensor or DTensor
        return loss

    def _extract_model_loss(self, outputs):
        """Extract the loss from supported model output forms.

        We don't use ``.loss`` here since the model may return tuples instead of ModelOutput.
        """
        if isinstance(outputs, dict):
            return outputs["loss"]
        if isinstance(outputs, (Tensor, DTensor)):
            return outputs
        if self.calculate_per_token_loss:
            if len(outputs) < 2:
                raise ValueError(
                    "calculate_per_token_loss=True requires model output "
                    "(loss_sum, token_count)."
                )
            # Keep the pair: dividing here would normalise by this micro-batch's own token
            # count, which is what the switch is meant to avoid. _finalize_per_token_grads
            # performs the single global division at the end of the optimizer step.
            return outputs[0], outputs[1]
        return outputs[0]

    def compute_pp_loss(self, inputs: Dict[str, Any]):
        """
        Compute loss for the model.

        Args:
            model (PreTrainedModel): Model instance.
            inputs (Dict[str, Any]): Input data dictionary.

        Returns:
            Tensor: Computed loss value.
        """
        # Forward pass
        outputs = self.schedule.run(**inputs)

        # Compute loss
        loss = 0.0
        if self.compute_loss_func is not None:
            # Get labels from inputs
            labels = inputs.get("labels", None)

            # Use user-defined loss function
            loss = self.compute_loss_func(outputs, labels)
        else:
            # Extract loss from model output
            # We don't use .loss here since the model may return tuples instead of ModelOutput
            if isinstance(outputs, dict):
                loss = outputs["loss"]
            elif isinstance(outputs, list):
                # Assume first element is loss
                if len(outputs) == 0:
                    loss = None
                elif self.calculate_per_token_loss:
                    # Sum the micro-batches' unnormalised token-loss and token counts; the
                    # schedule already back-propagated each micro-batch.
                    denominator = 0.0
                    for micro_step, output in enumerate(outputs):
                        micro_loss, micro_denominator = _to_local(output[0]), _to_local(output[1])
                        loss += micro_loss
                        denominator += micro_denominator
                        self._record_pp_local_loss(micro_loss / micro_denominator, micro_step)
                    return loss, denominator
                else:
                    for micro_step, output in enumerate(outputs):
                        micro_loss = self._extract_model_loss(output)
                        if isinstance(micro_loss, DTensor):
                            micro_loss = micro_loss.to_local()
                        loss += micro_loss
                        self._record_pp_local_loss(micro_loss, micro_step)
                    loss /= len(outputs)

        # return value must be Tensor or DTensor
        return loss

    def _record_pp_local_loss(self, micro_loss, micro_step: int):
        """Record loss on stages with micro-batch outputs, matching non-PP context."""
        self.monitor.record(
            "local_loss", micro_loss,
            context={"micro_step": micro_step, "model": self.model},
        )

    def _forward_backward(self, model, inputs: Dict[str, Any]):
        """
        Compute loss and perform backward pass for a single micro-batch.
        Loss is scaled by 1/num_accumulation_steps for gradient accumulation.

        Args:
            model (PreTrainedModel): Model instance.
            inputs (Dict[str, Any]): Input data dictionary.

        Returns:
            Tensor: Unscaled loss value for reporting.
        """
        loss = self.compute_loss(model, inputs)
        sense = get_loss_sense(
            enable_parallel=self.enable_parallel,
            parallelism=self.config.parallelism,
            gradient_accumulation_steps=self.num_accumulation_steps,
            apply_gradient_accumulation=False,
        )

        if self.calculate_per_token_loss and isinstance(loss, (tuple, list)):
            # Back-propagate the raw token-loss sum: micro-batches accumulate (no
            # 1/num_accumulation_steps) and _finalize_per_token_grads divides the whole
            # gradient buffer once by the globally reduced token count.
            numerator, denominator = loss
            # Warm-up already back-propagated every indexer during the forward;
            # its frozen trunk leaves no graph on this reporting-only numerator.
            if not self._dsa_frozen_trunk_layerwise:
                numerator.backward(sense)
            return _to_local(numerator), _to_local(denominator)

        if self.num_accumulation_steps > 1:
            loss = loss / self.num_accumulation_steps

        if self._dsa_frozen_trunk_layerwise:
            # DSA warm-up with per-layer backward has already back-propagated every layer's
            # indexer loss during this forward, and the trunk is frozen, so nothing in the
            # model is still reachable from the language-model loss -- it legitimately has no
            # ``grad_fn`` and ``backward`` would raise "the output tensor you provided
            # doesn't requires grad and not have a grad_fn". Manufacturing a graph edge just
            # to give it a landing point is what keeps every layer's activations alive to the
            # end of the step (measured at 16k: 24 GiB -> 44 GiB peak).
            return loss

        loss.backward(sense)
        return loss

    def _should_skip_optimizer_step(self, global_norm, step_is_finite):
        """Decide whether this step's optimizer update must be skipped.

        Mirrors the static-graph overflow path: a step that is not finite leaves
        parameters, optimizer states and the optimizer's internal ``global_step`` (hence
        the learning rate) untouched. ``step_is_finite`` comes out of the same world
        reduction that produced ``global_norm`` and covers both the gradients and the
        step loss, so every rank observes the same verdict and takes the same decision.

        Args:
            global_norm (Tensor): Global gradient norm of the current step.
            step_is_finite (bool): Whether both the global gradient norm and the step
                loss are finite.

        Returns:
            bool: True when the optimizer update must be skipped.
        """
        if not self.use_skip_step_on_nan:
            return False

        if step_is_finite:
            self.state.consecutive_skipped_steps = 0
            return False

        norm_value = global_norm.item() if hasattr(global_norm, "item") else float(global_norm)
        self.state.consecutive_skipped_steps += 1
        self.state.skipped_steps += 1
        # ``state.global_step`` is only incremented after the step finishes, so report
        # ``+ 1`` to match the 1-based step number printed by the loss callback.
        logger.warning(
            "[SkipStepOnNaN] Step %d is not finite (global gradient norm is %s, the step "
            "loss may be NaN/Inf as well), skipping the optimizer update "
            "(consecutive skipped: %d, total skipped: %d).",
            self.state.global_step + 1, norm_value,
            self.state.consecutive_skipped_steps, self.state.skipped_steps,
        )
        if 0 < self.max_consecutive_skipped_steps <= self.state.consecutive_skipped_steps:
            raise RuntimeError(
                f"[SkipStepOnNaN] The step loss or global gradient norm has been NaN/Inf for "
                f"{self.state.consecutive_skipped_steps} consecutive steps, which reaches "
                f"training.max_consecutive_skipped_steps="
                f"{self.max_consecutive_skipped_steps}. Training is making no progress; "
                f"check the data, the learning rate and the model configuration."
            )
        return True

    def _finalize_per_token_grads(self, numerator, denominator):
        """Normalise the accumulated gradients by the globally reduced token count.

        The ``calculate_per_token_loss`` counterpart of Megatron's ``finalize_model_grads``.
        Micro-batches back-propagate raw token-loss sums scaled by the loss sense
        ``s = 1/(dp*tp*cp)``, and gradients are summed across ranks. Dividing the whole
        buffer by the *mean* per-rank token count ``D = sum_r(D_r) / (dp*tp*cp)`` therefore
        yields ``sum_r(N_r) / sum_r(D_r)`` -- the global per-token loss gradient, independent
        of how tokens were split into micro-batches or across data-parallel ranks. (Megatron
        divides by the raw sum instead, because its DDP sets the gradient scaling factor to
        1.0 under per-token loss; here the 1/(dp*tp*cp) sense stays, hence the mean.) TP
        replication cancels because it multiplies numerator and denominator alike.

        Ranks that hold no loss (non-last pipeline stages) contribute 0 to the reduction, so
        the same divisor lands on every rank of the pipeline -- Megatron instead broadcasts
        the count from the last pipeline rank and then all-reduces over DP.

        Args:
            numerator (Tensor): This rank's accumulated token-loss sum.
            denominator (Tensor): This rank's accumulated token count.

        Returns:
            Tuple[Tensor, Tensor]: The globally reduced numerator and denominator, for
            reporting ``numerator / denominator`` as the step loss.
        """
        numerator = _as_loss_scalar(numerator)
        denominator = _as_loss_scalar(denominator)
        if self.enable_parallel:
            reduced = ops.concat((numerator, denominator))
            all_reduce(reduced, op=ops.ReduceOp.SUM)
            numerator, denominator = reduced[0:1], reduced[1:2]
            # dp*tp*cp == world_size / pipeline_parallel: the ranks whose gradients are
            # summed together for one pipeline stage.
            divisor = float(denominator.item()) / (
                self.world_size // int(self.config.parallelism.pipeline_parallel))
        else:
            divisor = float(denominator.item())
        scale_grads_(self.optimizer.parameters, 1.0 / divisor)
        return numerator, denominator

    def _optimizer_update(self, loss=None):
        """
        Compute gradient norm, clip gradients, update optimizer and zero gradients.

        When ``training.use_skip_step_on_nan`` is enabled and the step is not finite —
        either the global gradient norm or ``loss`` is NaN/Inf — the optimizer update is
        skipped; gradients are zeroed either way so the next step starts clean.

        Args:
            loss (Tensor, optional): Loss accumulated for the current optimizer step. Its
                finite state rides along in the gradient-norm reduction.

        Returns:
            Tensor: Global gradient norm.
        """
        global_norm, grads, step_is_finite = _calculate_global_grad_norm(
            self.optimizer.parameters,
            enable_parallel=self.enable_parallel,
            max_norm=self.config.training.max_norm,
            step_loss=loss,
            return_finite=True,
        )

        if not self._should_skip_optimizer_step(global_norm, step_is_finite):
            with _no_grad():
                self.optimizer(grads)
        # zero grad
        for m in self.model:
            if hasattr(m, "zero_grad"):
                m.zero_grad()
            else:
                for param in m.trainable_params():
                    param.grad = None

        return global_norm

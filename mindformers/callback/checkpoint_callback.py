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
"""Checkpoint callback for saving model checkpoints during training."""
import json
import os

from mindspore import get_rng_state

from mindformers.callback.callback import TrainerCallback
from mindformers.tools.logger import logger
from mindformers.tools.utils import get_real_group_size, get_real_rank, restricted_file_opener
from mindformers.checkpoint import save_checkpoint
from mindformers.checkpoint.checkpoint import CommonInfo, AsyncSaveManager
from mindformers.checkpoint.utils import (
    get_base_checkpoint_fingerprint,
    get_checkpoint_iter_dir,
    gather_param_names_on_rank0,
)
from mindformers.checkpoint.sharded_tensor import get_all_sharded_tensor_on_rank0
from mindformers.pet import is_lora_checkpoint_param_name, is_lora_param_name


class CheckpointCallback(TrainerCallback):
    """
    Callback for saving model checkpoints during training.

    This callback saves model checkpoints at specified intervals and at the end of training.
    It can save both the model parameters and optimizer state.

    Args:
        save_path (str): Directory where checkpoints will be saved.
        save_interleaved_steps (int): Number of steps between checkpoint saves, counted from the
            step training starts at. On resume the interval restarts from the resumed step, so a
            run resumed at step 300 with an interval of 70 saves at 370, 440, ... Default: 1000.
        no_save_optim (bool): Whether to skip saving optimizer state. Default: False.
        save_max (int): Maximum number of checkpoints to keep. Default: 3.
        prefix (str): Prefix for checkpoint file names. Default: "checkpoint".
        async_save (bool): Whether to enable asynchronous saving. Default: False.
        remove_redundancy (bool): Whether to remove redundancy when saving. Default: False.
    """

    def __init__(
        self,
        save_path: str,
        save_max: int = 3,
        save_interleaved_steps: int = 1000,
        no_save_optim: bool = False,
        async_save: bool = False,
        prefix: str = "checkpoint",
        remove_redundancy: bool = False,
        save_global_layout_cache: bool = True,
        save_trainable_only: bool = False,
        base_load_path: str = "",
        lora_config=None,
    ):
        """
        Initialize the CheckpointCallback.
        """
        super().__init__()
        self._last_triggered_step = 0
        # Step training starts at; the save interval is counted from here so that a resumed
        # run keeps the configured spacing instead of snapping to the absolute step grid.
        self._start_step = 0
        self.save_path = save_path
        self.save_max = save_max
        self.save_interleaved_steps = save_interleaved_steps
        self.no_save_optim = no_save_optim
        self.prefix = prefix
        self.async_save = async_save
        self.remove_redundancy = remove_redundancy
        self.current_ckpt_step_list = []
        self.sharded_tensor_metas = None
        self.global_model_keys = None
        # Caller-owned cache of the balanced shard plans (keyed by file type), reused
        # across saves since the parallel layout is static during training.
        self.balanced_plan_cache = {}
        self.save_global_layout_cache = save_global_layout_cache
        self.save_trainable_only = save_trainable_only
        self.base_load_path = base_load_path
        self.lora_config = lora_config
        # Whether the global metadata has been fetched at least once. Non-zero ranks always
        # get None metadata, so a dedicated flag is required to keep the first collective
        # fetch consistent across all ranks.
        self._sharded_tensor_metas_initialized = False

        if not self.save_path:
            raise ValueError("save_path must be provided for CheckpointCallback.")
        if self.save_trainable_only and not self.base_load_path:
            raise ValueError("base_load_path is required for trainable-only checkpoints.")

        # Initialize the async save manager
        self.async_save_manager = None
        if self.async_save:
            self.async_save_manager = AsyncSaveManager(async_save=True)
            logger.info("AsyncSaveManager created")

    def on_train_begin(self, args, state, **kwargs):
        """
        Called at the beginning of training.

        Creates the save directory if it doesn't exist and records the step training starts at.

        Args:
            args: Training arguments.
            state: Trainer state.
            **kwargs: Additional keyword arguments.
        """
        if self.save_path and not os.path.exists(self.save_path):
            os.makedirs(self.save_path, exist_ok=True)
            logger.info(f"Created checkpoint directory: {self.save_path}")

        # ``global_step`` is already restored from the checkpoint when resuming, so this is the
        # resumed step (0 for a fresh run). Anchoring the interval here keeps the spacing the
        # user configured in both cases.
        self._start_step = int(getattr(state, "global_step", 0) or 0)
        logger.info(
            f"Checkpoints will be saved every {self.save_interleaved_steps} steps "
            f"starting from step {self._start_step}, "
            f"first save at step {self._start_step + self.save_interleaved_steps}."
        )

    def on_step_end(self, args, state, **kwargs):
        """
        Called at the end of each training step.

        Saves checkpoint if the current step matches the save interval.

        Args:
            args: Training arguments.
            state: Trainer state.
            **kwargs: Additional keyword arguments including:
                - model: The model to save.
                - optimizer: The optimizer to save (saved unless no_save_optim is True).
        """
        # Skip saving when the interval is not reached. The interval is counted from the step
        # training started at, so a run resumed at step 300 with an interval of 70 saves at
        # 370 / 440 / ... instead of snapping to the absolute 350 / 420 / ... grid.
        if (state.global_step - self._start_step) % self.save_interleaved_steps != 0:
            return

        self._save_checkpoint(args, state, **kwargs)

    def on_train_end(self, args, state, **kwargs):
        """
        Called at the end of training.

        Always saves a final checkpoint at the end of training.

        Args:
            args: Training arguments.
            state: Trainer state.
            **kwargs: Additional keyword arguments.
        """
        self._save_checkpoint(args, state, **kwargs)
        logger.info("Training completed. Final checkpoint saved.")

    def _save_checkpoint(self, args, state, **kwargs):
        """
        Save a checkpoint using mindformers.checkpoint.save_checkpoint.

        Args:
            args: Training arguments.
            state: Trainer state.
            **kwargs: Additional keyword arguments including model and optimizer.
        """
        # Skip saving when no target path is configured.
        if not self.save_path:
            return

        if self._last_triggered_step == state.global_step:
            return

        model = kwargs.get("model", None)
        optimizer = kwargs.get("optimizer", None)

        if model is None:
            logger.warning("No model provided to CheckpointCallback, skipping save.")
            return

        # CommonInfo provides metadata required by save_checkpoint.
        common_info = self._create_common_info(state)
        parallelism = getattr(args, "parallelism", None)
        if getattr(parallelism, "pipeline_parallel", 1) > 1:
            common_info.pipeline_parallel_moe_detection = parallelism.pipeline_parallel_moe_detection
        # Capture before checkpoint I/O so the saved state is exactly the one the next
        # training step would consume in an uninterrupted run.
        rng_state = get_rng_state()

        if not self._sharded_tensor_metas_initialized and get_real_group_size() > 1:
            # Fetch the combined network+optimizer global ShardedTensor metadata and the
            # global model parameter names exactly once and cache them; the parallel layout
            # is static during training, so all subsequent saves reuse these caches. The
            # metadata is collected onto rank 0 in a deduplicated form (non-zero ranks get
            # None). All ranks must participate in these collective calls consistently.
            # When the optimizer is not saved, the optimizer is left out of the gather,
            # which is equivalent to filtering the optimizer parameters out of the
            # combined metadata.
            model_networks = list(model) if isinstance(model, (list, tuple)) else [model]
            networks = list(model_networks)
            if not self.no_save_optim and optimizer is not None:
                networks.append(optimizer)
            self.sharded_tensor_metas = get_all_sharded_tensor_on_rank0(network=networks)

            local_model_keys = set()
            for net in model_networks:
                local_model_keys.update(net.parameters_dict().keys())
            self.global_model_keys = gather_param_names_on_rank0(local_model_keys)
            self._sharded_tensor_metas_initialized = True

        model_choice_func = None
        if self.save_trainable_only:
            model_choice_func = is_lora_checkpoint_param_name
            model_names = set()
            model_networks = list(model) if isinstance(model, (list, tuple)) else [model]
            for net in model_networks:
                model_names.update(net.parameters_dict().keys())
            if not any(is_lora_param_name(name) for name in model_names):
                raise ValueError("save_trainable_only=True but no LoRA parameters exist in the model.")

        try:
            # Prepare the async manager before any save operation.
            if self.async_save_manager is not None:
                self.async_save_manager.prepare_before_save()

            # Save model parameters and (optionally) optimizer state.
            save_checkpoint(
                iteration=common_info.global_step,
                network=model,
                optimizer=None if self.no_save_optim else optimizer,
                async_save_manager=self.async_save_manager,
                common_info=common_info,
                keep_max_num=self.save_max,
                user_prefix=self.prefix,
                save_checkpoint_path=self.save_path,
                remove_redundancy=self.remove_redundancy,
                sharded_tensor_metas=self.sharded_tensor_metas,
                current_ckpt_step_list=self.current_ckpt_step_list,
                balanced_plan_cache=self.balanced_plan_cache,
                global_model_keys=self.global_model_keys,
                model_choice_func=model_choice_func,
                rng_state=rng_state,
            )

            if self.save_trainable_only:
                self._write_adapter_manifest(common_info)

            self._last_triggered_step = state.global_step

            if not self.save_global_layout_cache and get_real_group_size() > 1:
                self.sharded_tensor_metas = None
                self.global_model_keys = None
                self.balanced_plan_cache = {}
                self._sharded_tensor_metas_initialized = False

            logger.info(
                f"Checkpoint saved at step {common_info.global_step} to {self.save_path} "
                f"(async={self.async_save}, remove_redundancy={self.remove_redundancy})"
            )

        except (RuntimeError, ValueError, FileNotFoundError) as e:
            logger.error(f"Error saving checkpoint: {e}")

    def _write_adapter_manifest(self, common_info):
        """Write the adapter resume contract at root and iteration directories."""
        if get_real_rank() != 0:
            return
        config = self.lora_config.to_dict() if hasattr(self.lora_config, "to_dict") else dict(self.lora_config or {})
        base_fingerprint = get_base_checkpoint_fingerprint(self.base_load_path)
        if base_fingerprint is None:
            logger.warning(
                "Unable to fingerprint base_load_path='%s'; the adapter manifest cannot "
                "verify the base checkpoint during resume.", self.base_load_path,
            )
        manifest = {
            "format": "mindformers_pynative_lora_adapter_v1",
            "base_load_path": os.path.abspath(self.base_load_path),
            "base_fingerprint": base_fingerprint,
            "lora_config": config,
            "global_step": common_info.global_step,
            "consumed_samples": common_info.consumed_samples,
        }
        iteration_dir = get_checkpoint_iter_dir(self.save_path, int(common_info.global_step))
        for directory in (self.save_path, iteration_dir):
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, "mindformers_adapter_config.json")
            with open(path, "w", encoding="utf-8", opener=restricted_file_opener) as stream:
                json.dump(manifest, stream, indent=2, ensure_ascii=False)

    def _create_common_info(self, state) -> CommonInfo:
        """
        Create CommonInfo from TrainerState.

        Args:
            state: Trainer state containing training information.

        Returns:
            CommonInfo: An instance of CommonInfo.
        """
        common_info = CommonInfo()

        if getattr(state, "epoch", None):
            common_info.epoch_num = int(state.epoch)
        else:
            common_info.epoch_num = 1

        if getattr(state, "max_steps", None):
            common_info.step_num = int(state.max_steps)

        if getattr(state, "loss_scale", None):
            common_info.loss_scale = state.loss_scale
        else:
            common_info.loss_scale = 1.0

        if getattr(state, "global_step", None):
            common_info.global_step = state.global_step

        if getattr(state, "global_batch_size", None):
            common_info.global_batch_size = state.global_batch_size

        # consumed_samples is persisted and used for resume data-skip.
        common_info.consumed_samples = int(getattr(state, "consumed_samples", 0) or 0)

        # NaN/Inf skip counters are persisted so that both the cumulative statistic and
        # the consecutive-skip guard survive a resume.
        common_info.skipped_steps = int(getattr(state, "skipped_steps", 0) or 0)
        common_info.consecutive_skipped_steps = int(
            getattr(state, "consecutive_skipped_steps", 0) or 0
        )

        logger.debug(
            f"Created CommonInfo: epoch={common_info.epoch_num}, "
            f"step={common_info.step_num}, global_step={common_info.global_step}"
        )

        return common_info

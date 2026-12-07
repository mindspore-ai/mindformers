#!/bin/bash
#
#  Copyright 2024 Huawei Technologies Co., Ltd
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#  ============================================================================
#

##
# Script Instruction
##

### Name:
### run_mindie.sh - Use to Start MindIE Service given a specific model
###
### Usage:
###   bash run_mindie.sh --model-name xxx --model-path /path/to/model
###
### Required:
###   --model-name             :Given a model name to identify MindIE Service.
###   --model-path             :Given a model path which contain necessary files such as yaml/conf.json/tokenizer/vocab etc.
### Options:
###   --help                   :Show this message.
###   --ip                     :The IP address bound to the MindIE Server business plane RESTful interface,default value: 127.0.0.1.
###   --port                   :The port bound to the MindIE Server business plane RESTful interface,default value: 1025.
###   --management-ip          :The IP address bound to the MindIE Server management plane RESTful interface,default value: 127.0.0.2.
###   --management-port        :The port bound to the MindIE Server management plane RESTful interface,default value: 1026.
###   --metrics-port           :The port bound to the performance indicator monitoring interface,default value: 1027.
###   --max-seq-len            :Maximum sequence length,default value: 2560.
###   --max-iter-times         :The global maximum output length of the model,default value: 512.
###   --max-input-token-len    :The maximum length of the token id,default value: 2048.
###   --max-prefill-tokens     :Each time prefill occurs, the total number of input tokens in the current batch,default value: 8192
###   --truncation             :Whether to perform parameter rationalization check interception,default value: false.
###   --template-type          :Reasoning type,default value: "Standard"
###   --max-preempt-count      :The upper limit of the maximum number of preemptible requests in each batch,default value: 0.
###   --support-select-batch   :Batch selection strategy,default value: false.
###   --npu-mem-size           :This can be used to apply for the upper limit of the KV Cache size in the NPU,default value: 8.
###   --max-prefill-batch-size :The maximum prefill batch size,default value: 50.
###   --world-size             :Enable several cards for inference.
###                             1. If it is not set, the parallel config in the YAML file is obtained by default. Set worldsize = dp*mp*pp.
###                             2. If set, modify the parallel config in the YAML file. set parallel config: dp:1 mp:worldSize pp:1
###   --ms-sched-host          :MS Scheduler IP address,default value: 127.0.0.1.
###   --ms-sched-port          :MS Scheduler port,default value: 8119.
###   For more details about config description, please check MindIE homepage: https://www.hiascend.com/document/detail/zh/mindie/10RC3/mindiellm/llmdev/mindie_llm0004.html
help() {
  awk -F'### ' '/^###/ { print $2 }' "$0"
}

if [[ $# == 0 ]] || [[ "$1" == "--help" ]]; then
  help
  exit 1
fi

##
# Get device info
##
total_count=$(npu-smi info -l | grep "Total Count" | awk -F ':' '{print $2}' | xargs)

if [[ -z "$total_count" ]]; then
    echo "Error: Unable to retrieve device info. Please check if npu-smi is available for current user (id 1001), or if you are specifying an occupied device."
    exit 1
fi

echo "$total_count device(s) detected!"

##
# Set toolkit envs
##
echo "Setting toolkit envs..."
if [[ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]];then
                 source /usr/local/Ascend/ascend-toolkit/set_env.sh
         else
                 echo "ascend-toolkit package is incomplete please check it."
                 exit 1
         fi
echo "Toolkit envs set succeeded!"

##
# Set MindIE envs
##
echo "Setting MindIE envs..."
if [[ -f "/usr/local/Ascend/mindie/set_env.sh" ]];then
                 source /usr/local/Ascend/mindie/set_env.sh
         else
                 echo "mindie package is incomplete please check it."
                 exit 1
         fi
echo "MindIE envs set succeeded!"

##
# Default MS envs
##
ENV_MS_SCHED_HOST="127.0.0.1"
ENV_MS_SCHED_PORT="8119"

# Set PYTHONPATH
MF_SCRIPTS_ROOT=$(realpath "$(dirname "$0")")
export PYTHONPATH=$MF_SCRIPTS_ROOT/../:$PYTHONPATH

##
# Receive args and modify config.json
##
export MIES_INSTALL_PATH=/usr/local/Ascend/mindie/latest/mindie-service
CONFIG_FILE=${MIES_INSTALL_PATH}/conf/config.json
echo "MindIE Service config path:$CONFIG_FILE"
#default config
BACKEND_TYPE="ms"
MAX_SEQ_LEN=2560
MAX_PREFILL_TOKENS=8192
MAX_ITER_TIMES=512
MAX_INPUT_TOKEN_LEN=2048
TRUNCATION=false
HTTPS_ENABLED=false
MULTI_NODES_INFER_ENABLED=false
NPU_MEM_SIZE=8
MAX_PREFILL_BATCH_SIZE=50
TEMPLATE_TYPE="Standard"
MAX_PREEMPT_COUNT=0
SUPPORT_SELECT_BATCH=false
IP_ADDRESS="127.0.0.1"
PORT=1025
MANAGEMENT_IP_ADDRESS="127.0.0.2"
MANAGEMENT_PORT=1026
METRICS_PORT=1027

#modify config
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model-path) MODEL_WEIGHT_PATH="$2"; shift ;;
        --model-name) MODEL_NAME="$2"; shift ;;
        --max-seq-len) MAX_SEQ_LEN="$2"; shift ;;
        --max-iter-times) MAX_ITER_TIMES="$2"; shift ;;
        --max-input-token-len) MAX_INPUT_TOKEN_LEN="$2"; shift ;;
        --max-prefill-tokens) MAX_PREFILL_TOKENS="$2"; shift ;;
        --truncation) TRUNCATION="$2"; shift ;;
        --world-size) WORLD_SIZE="$2"; shift ;;
        --template-type) TEMPLATE_TYPE="$2"; shift ;;
        --max-preempt-count) MAX_PREEMPT_COUNT="$2"; shift ;;
        --support-select-batch) SUPPORT_SELECT_BATCH="$2"; shift ;;
        --npu-mem-size) NPU_MEM_SIZE="$2"; shift ;;
        --max-prefill-batch-size) MAX_PREFILL_BATCH_SIZE="$2"; shift ;;
        --ip) IP_ADDRESS="$2"; shift ;;
        --port) PORT="$2"; shift ;;
        --management-ip) MANAGEMENT_IP_ADDRESS="$2"; shift ;;
        --management-port) MANAGEMENT_PORT="$2"; shift ;;
        --metrics-port) METRICS_PORT="$2"; shift ;;
        --ms-sched-host) ENV_MS_SCHED_HOST="$2"; shift ;;
        --ms-sched-port) ENV_MS_SCHED_PORT="$2"; shift ;;
        *)
            echo "Unknown parameter: $1"
            echo "Please check your inputs."
            exit 1
            ;;
    esac
    shift
done

##
# Set MS envs
##
echo "Setting MS envs..."
if [[ ! "$ENV_MS_SCHED_HOST" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
    echo "Error: MS_SCHED_HOST must be valid IP addresses. Current values: MS_SCHED_HOST=$ENV_MS_SCHED_HOST"
    exit 1
fi
if [[ ! "$ENV_MS_SCHED_PORT" =~ ^0*([0-9]{1,5})$ ]] ||
   (( 10#${BASH_REMATCH[1]} < 1025 || 10#${BASH_REMATCH[1]} > 65535 )); then
    echo "Error: MS_SCHED_PORT must be integers between 1025 and 65535. Current values: MS_SCHED_PORT=$ENV_MS_SCHED_PORT"
    exit 1
fi
export MS_SCHED_HOST=$ENV_MS_SCHED_HOST
export MS_SCHED_PORT=$((10#${BASH_REMATCH[1]}))
echo "MS envs set succeeded!"

if [ -z "$MODEL_WEIGHT_PATH" ] || [ -z "$MODEL_NAME" ]; then
    echo "Error: Both --model-path and --model-name are required."
    exit 1
fi
MODEL_NAME=${MODEL_NAME:-$(basename "$MODEL_WEIGHT_PATH")}
echo "MODEL_NAME is set to: $MODEL_NAME"

#determine npu nums
EXT=".yaml"
YAML_FILE=$(find "$MODEL_WEIGHT_PATH" -type f -name "*$EXT")
if [[ -z "$YAML_FILE" ]]; then
    echo "Not found model .yaml file in given model path:$MODEL_WEIGHT_PATH"
    exit 1
fi
if [[ $YAML_FILE == *\ * ]]; then
    echo "Find multiple .yaml files in given model path:$MODEL_WEIGHT_PATH. Please keep only one yaml file needed."
    exit 1
fi
echo "model yaml is:$YAML_FILE"
USE_PARALLEL=$(cat $YAML_FILE | grep -w 'use_parallel' | awk '{print $2}'| tr -d '[:space:]')
if [[ -z "$WORLD_SIZE" ]]; then
  echo "worldSize is not set, obtain the parallel config from the yaml file."
  if [ "$USE_PARALLEL" = "True" ]; then
    DATA_PARALLEL=$(cat $YAML_FILE | grep -w 'data_parallel' | awk '{print $2}'| awk '{print $1 + 0}')
    MODEL_PARALLEL=$(cat $YAML_FILE | grep -w 'model_parallel' | awk '{print $2}'| awk '{print $1 + 0}')
    PIPELINE_STAGE=$(cat $YAML_FILE | grep -w 'pipeline_stage' | awk '{print $2}'| awk '{print $1 + 0}')
    WORLD_SIZE=$((DATA_PARALLEL * MODEL_PARALLEL * PIPELINE_STAGE))
    echo "USE_PARALLEL is True, WORLD_SIZE is product of data_parallel, model_parallel, and pipeline_stage: $WORLD_SIZE"
  else
    WORLD_SIZE=1
    echo "USE_PARALLEL is False, WORLD_SIZE is: $WORLD_SIZE"
  fi
else
  if [[ ! "$WORLD_SIZE" =~ ^0*([0-9]{1,9})$ ]] ||
     (( 10#${BASH_REMATCH[1]} < 1 || 10#${BASH_REMATCH[1]} > total_count )); then
    echo "worldSize must be a positive integer between 1 and $total_count."
    exit 1
  fi
  WORLD_SIZE=$((10#${BASH_REMATCH[1]}))
  if [[ $WORLD_SIZE == 1 ]];  then
    sed -i "s/use_parallel: [a-zA-Z]*/use_parallel: False/" "$YAML_FILE"
  else
    sed -i "s/use_parallel: [a-zA-Z]*/use_parallel: True/" "$YAML_FILE"
  fi
  echo "worldSize is set to $WORLD_SIZE, modify parallel config in yaml file with:dp = 1/mp = $WORLD_SIZE/pp = 1."
  sed -i "s/data_parallel: [0-9]*/data_parallel: 1/" "$YAML_FILE"
  sed -i "s/model_parallel: [0-9]*/model_parallel: $WORLD_SIZE/" "$YAML_FILE"
  sed -i "s/pipeline_stage: [0-9]*/pipeline_stage: 1/" "$YAML_FILE"
fi

#validate config
if [[ "$BACKEND_TYPE" != "ms" ]]; then
    echo "Error: BACKEND must be 'ms'. Current value: $BACKEND_TYPE"
    exit 1
fi


if [[ ! "$IP_ADDRESS" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] ||
   [[ ! "$MANAGEMENT_IP_ADDRESS" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then
    echo "Error: IP_ADDRESS and MANAGEMENT_IP_ADDRESS must be valid IP addresses. Current values: IP_ADDRESS=$IP_ADDRESS, MANAGEMENT_IP_ADDRESS=$MANAGEMENT_IP_ADDRESS"
    exit 1
fi

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1025 || PORT > 65535 )) ||
   [[ ! "$MANAGEMENT_PORT" =~ ^[0-9]+$ ]] || (( MANAGEMENT_PORT < 1025 || MANAGEMENT_PORT > 65535 )); then
    echo "Error: PORT and MANAGEMENT_PORT must be integers between 1025 and 65535. Current values: PORT=$PORT, MANAGEMENT_PORT=$MANAGEMENT_PORT"
    exit 1
fi

if [ "$MAX_PREFILL_TOKENS" -lt "$MAX_SEQ_LEN" ]; then
    MAX_PREFILL_TOKENS=$MAX_SEQ_LEN
    echo "MAX_PREFILL_TOKENS was less than MAX_SEQ_LEN. Setting MAX_PREFILL_TOKENS to $MAX_SEQ_LEN"
fi

MODEL_CONFIG_FILE="${MODEL_WEIGHT_PATH}/config.json"
if [ ! -f "$MODEL_CONFIG_FILE" ]; then
    echo "Error: config.json file not found in $MODEL_WEIGHT_PATH."
    exit 1
fi
chmod 600 "$MODEL_CONFIG_FILE"
#update config file
chmod u+w ${MIES_INSTALL_PATH}/conf/
python3 -I - "$CONFIG_FILE" "$BACKEND_TYPE" "$MODEL_NAME" "$MODEL_WEIGHT_PATH" \
    "$MAX_SEQ_LEN" "$MAX_PREFILL_TOKENS" "$MAX_ITER_TIMES" "$MAX_INPUT_TOKEN_LEN" "$TRUNCATION" \
    "$WORLD_SIZE" "$HTTPS_ENABLED" "$TEMPLATE_TYPE" "$MAX_PREEMPT_COUNT" "$SUPPORT_SELECT_BATCH" \
    "$MULTI_NODES_INFER_ENABLED" "$MAX_PREFILL_BATCH_SIZE" "$IP_ADDRESS" "$PORT" \
    "$MANAGEMENT_IP_ADDRESS" "$MANAGEMENT_PORT" "$METRICS_PORT" "$NPU_MEM_SIZE" <<'PYTHON' || exit 1
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile


def parse_integer(value):
    if not re.fullmatch(r"[+-]?[0-9]+", value):
        raise ValueError(f"invalid integer: {value!r}")
    return int(value)


def parse_boolean(value):
    if value not in ("true", "false"):
        raise ValueError(f"expected 'true' or 'false', got {value!r}")
    return value == "true"


def update_fields(item, fields):
    if isinstance(item, dict):
        for key, value in item.items():
            if key in fields:
                item[key] = fields[key]
            else:
                update_fields(value, fields)
    elif isinstance(item, list):
        for value in item:
            update_fields(value, fields)


config_path = Path(sys.argv[1])
field_types = {
    "backendType": str, "modelName": str, "modelWeightPath": str, "maxSeqLen": parse_integer,
    "maxPrefillTokens": parse_integer, "maxIterTimes": parse_integer, "maxInputTokenLen": parse_integer,
    "truncation": parse_boolean, "worldSize": parse_integer, "httpsEnabled": parse_boolean,
    "templateType": str, "maxPreemptCount": parse_integer, "supportSelectBatch": parse_boolean,
    "multiNodesInferEnabled": parse_boolean, "maxPrefillBatchSize": parse_integer, "ipAddress": str,
    "port": parse_integer, "managementIpAddress": str, "managementPort": parse_integer,
    "metricsPort": parse_integer, "npuMemSize": parse_integer,
}
temporary_path = None
try:
    updates = {field: convert(value) for (field, convert), value in zip(field_types.items(), sys.argv[2:])}
    updates["npuDeviceIds"] = [list(range(updates["worldSize"]))]
    with config_path.open(encoding="utf-8") as source:
        config = json.load(source)
        original_stat = os.fstat(source.fileno())
    if not isinstance(config, dict):
        raise ValueError("MindIE configuration must be a JSON object")
    update_fields(config, updates)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=config_path.parent, delete=False) as target:
        temporary_path = target.name
        json.dump(config, target, ensure_ascii=False, indent=4, allow_nan=False)
        target.write("\n")
        new_stat = os.fstat(target.fileno())
        if (new_stat.st_uid, new_stat.st_gid) != (original_stat.st_uid, original_stat.st_gid):
            os.fchown(target.fileno(), original_stat.st_uid, original_stat.st_gid)
        os.fchmod(target.fileno(), stat.S_IMODE(original_stat.st_mode))
    os.replace(temporary_path, config_path)
    temporary_path = None
except (OSError, ValueError) as error:
    sys.exit(f"Failed to update MindIE configuration: {error}")
finally:
    if temporary_path is not None:
        os.unlink(temporary_path)
PYTHON

##
# Start service
##
echo "Current configurations are displayed as follows:"
cat $CONFIG_FILE
npu-smi info -m > ~/device_info
nohup ${MIES_INSTALL_PATH}/bin/mindieservice_daemon > output.log 2>&1 &
echo "MindIE server has been started. You can exec command to check log: tail -f output.log"
import torch
from torch.utils.data import DataLoader
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from peft import get_peft_model, LoraConfig, TaskType
from data_utils import *
from models import *
from sklearn.metrics import matthews_corrcoef
import numpy as np
import torch.nn as nn


def aggregate_models_normal(global_model, client_models):

    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        if "lora" in k:  # Only aggregate LoRA parameters
            global_dict[k] = torch.stack(
                [client_models[i][k].float() for i in range(len(client_models))], 0
            ).mean(0)

        if "classifier" in k:
            global_dict[k] = torch.stack(
                [client_models[i][k].float() for i in range(len(client_models))], 0
            ).mean(0)

    global_model.load_state_dict(global_dict)

    return global_model

def aggregate_models_normal_zx(global_model, client_model_state_dicts, client_sample_counts, args):
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    total_samples = sum(client_sample_counts)
    alpha=args.ema_alpha

    for k in global_dict.keys():
        if "lora" in k or "classifier" in k:
            aggregated_param = None
            for i in range(len(client_model_state_dicts)):
                client_dict = client_model_state_dicts[i]
                if k in client_dict:
                    weight = client_sample_counts[i] / total_samples
                    if aggregated_param is None:
                        aggregated_param = client_dict[k].float() * weight
                    else:
                        aggregated_param += client_dict[k].float() * weight

            if aggregated_param is not None:
                prev = ema_state[k].float().to(aggregated_param.device)  # 上一轮平滑值或初始化为当前模型参数
                smoothed = alpha * aggregated_param + (1 - alpha) * prev
                global_dict[k] = smoothed
    global_model.load_state_dict(global_dict)
    return global_model

def aggregate_delta_models_normal_zx(global_model, client_delta_state_dicts, client_sample_counts, args):
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    total_samples = sum(client_sample_counts)
    alpha = args.ema_alpha

    for k in global_dict.keys():
        if "lora" in k or "classifier" in k:
            aggregated_delta = None
            for i in range(len(client_delta_state_dicts)):
                client_delta = client_delta_state_dicts[i]
                if k in client_delta:
                    weight = client_sample_counts[i] / total_samples
                    if aggregated_delta is None:
                        aggregated_delta = client_delta[k].float() * weight
                    else:
                        aggregated_delta += client_delta[k].float() * weight

            if aggregated_delta is not None:
                # Add delta to global parameter
                prev_param = ema_state[k].float().to(aggregated_delta.device)
                updated_param = prev_param + aggregated_delta
                # Apply EMA smoothing
                smoothed = alpha * updated_param + (1 - alpha) * prev_param
                global_dict[k] = smoothed

    global_model.load_state_dict(global_dict)
    return global_model


def aggregate_models_ffa_zx(global_model, client_model_state_dicts, client_sample_counts, args):
    total_samples = sum(client_sample_counts)
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    alpha=args.ema_alpha

    for k in global_dict.keys():
        if "lora_B" in k or "classifier" in k:
            weighted_sum = None
            for i in range(len(client_model_state_dicts)):
                client_state = client_model_state_dicts[i]
                if k in client_state:
                    weight = client_sample_counts[i] / total_samples
                    if weighted_sum is None:
                        weighted_sum = client_state[k].float() * weight
                    else:
                        weighted_sum += client_state[k].float() * weight
            if weighted_sum is not None:
                prev = ema_state[k].float().to(weighted_sum.device)  # 上一轮平滑值或初始化为当前模型参数
                smoothed = alpha * weighted_sum + (1 - alpha) * prev
                global_dict[k] = smoothed

    global_model.load_state_dict(global_dict)
    return global_model

def aggregate_delta_models_ffa_zx(global_model, client_model_state_dicts, client_sample_counts, args):
    total_samples = sum(client_sample_counts)
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    alpha=args.ema_alpha

    for k in global_dict.keys():
        if "lora_B" in k or "classifier" in k:
            weighted_sum = None
            for i in range(len(client_model_state_dicts)):
                client_state = client_model_state_dicts[i]
                if k in client_state:
                    weight = client_sample_counts[i] / total_samples
                    if weighted_sum is None:
                        weighted_sum = client_state[k].float() * weight
                    else:
                        weighted_sum += client_state[k].float() * weight
            if weighted_sum is not None:
                # Add delta to global parameter
                prev_param = ema_state[k].float().to(weighted_sum.device)
                updated_param = prev_param + weighted_sum
                # Apply EMA smoothing
                smoothed = alpha * updated_param + (1 - alpha) * prev_param
                global_dict[k] = smoothed

    global_model.load_state_dict(global_dict)
    return global_model

def aggregate_models_our_zx(global_model, client_model_state_dicts, client_sample_counts, args):
    total_samples = sum(client_sample_counts)
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    alpha=args.ema_alpha

    for k in global_dict.keys():
        if "lora_A" in k or "classifier" in k:
            weighted_sum = None
            for i in range(len(client_model_state_dicts)):
                client_state = client_model_state_dicts[i]
                if k in client_state:
                    weight = client_sample_counts[i] / total_samples
                    if weighted_sum is None:
                        weighted_sum = client_state[k].float() * weight
                    else:
                        weighted_sum += client_state[k].float() * weight
            if weighted_sum is not None:
                prev = ema_state[k].float().to(weighted_sum.device)  # 上一轮平滑值或初始化为当前模型参数
                smoothed = alpha * weighted_sum + (1 - alpha) * prev
                global_dict[k] = smoothed

    global_model.load_state_dict(global_dict)
    return global_model

def aggregate_delta_models_our_zx(global_model, client_model_state_dicts, client_sample_counts, args):
    total_samples = sum(client_sample_counts)
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    alpha=args.ema_alpha

    for k in global_dict.keys():
        if "lora_A" in k or "classifier" in k:
            weighted_sum = None
            for i in range(len(client_model_state_dicts)):
                client_state = client_model_state_dicts[i]
                if k in client_state:
                    weight = client_sample_counts[i] / total_samples
                    if weighted_sum is None:
                        weighted_sum = client_state[k].float() * weight
                    else:
                        weighted_sum += client_state[k].float() * weight
            if weighted_sum is not None:
                # Add delta to global parameter
                prev_param = ema_state[k].float().to(weighted_sum.device)
                updated_param = prev_param + weighted_sum
                # Apply EMA smoothing
                smoothed = alpha * updated_param + (1 - alpha) * prev_param
                global_dict[k] = smoothed

    global_model.load_state_dict(global_dict)
    return global_model

def aggregate_delta_models_our_lora_b_zx(global_model, client_model_state_dicts, client_sample_counts, args):
    total_samples = sum(client_sample_counts)
    global_dict = global_model.state_dict()
    ema_state = copy.deepcopy(global_dict)
    alpha=args.ema_alpha

    for k in global_dict.keys():
        if "lora_B" in k or "classifier" in k:
            weighted_sum = None
            for i in range(len(client_model_state_dicts)):
                client_state = client_model_state_dicts[i]
                if k in client_state:
                    weight = client_sample_counts[i] / total_samples
                    if weighted_sum is None:
                        weighted_sum = client_state[k].float() * weight
                    else:
                        weighted_sum += client_state[k].float() * weight
            if weighted_sum is not None:
                # Add delta to global parameter
                prev_param = ema_state[k].float().to(weighted_sum.device)
                updated_param = prev_param + weighted_sum
                # Apply EMA smoothing
                smoothed = alpha * updated_param + (1 - alpha) * prev_param
                global_dict[k] = smoothed

    global_model.load_state_dict(global_dict)
    return global_model

def aggregate_models_ffa(global_model, client_models):

    global_dict = global_model.state_dict()
    for k in global_dict.keys():
        if "lora_B" in k:  # Only aggregate LoRA B parameters
            global_dict[k] = torch.stack(
                [client_models[i][k].float() for i in range(len(client_models))], 0
            ).mean(0)

        if "classifier" in k:
            global_dict[k] = torch.stack(
                [client_models[i][k].float() for i in range(len(client_models))], 0
            ).mean(0)

    global_model.load_state_dict(global_dict)

    return global_model


def aggregate_models_ours(global_model, client_models, args):

    global_model = (
        global_model.to("cuda") if torch.cuda.is_available() else global_model
    )
    global_dict = global_model.state_dict()

    for k in global_dict.keys():

        if "classifier" in k:
            global_dict[k] = torch.stack(
                [client_models[i][k].float() for i in range(len(client_models))], 0
            ).mean(0)

    for client_model in client_models:

        for k in global_dict.keys():

            if "classifier" in k:
                client_model[k] = global_dict[k]

    for name, module in global_model.named_modules():

        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):

            lora_A_keys = name + ".lora_A.default.weight"
            lora_B_keys = name + ".lora_B.default.weight"
            base_layer_keys = name + ".base_layer.weight"

            lora_A_weights = torch.stack(
                [client_model[lora_A_keys].detach() for client_model in client_models]
            )
            lora_B_weights = torch.stack(
                [client_model[lora_B_keys].detach() for client_model in client_models]
            )

            # M shape: (d, k)
            M = sum(
                lora_B_weights[i] @ lora_A_weights[i] for i in range(len(client_models))
            ) / len(client_models)

            lora_A_avg = lora_A_weights.mean(0)
            lora_B_avg = lora_B_weights.mean(0)

            scaling_factor = (
                args.lora_alpha / np.sqrt(args.lora_r)
                if args.rslora
                else args.lora_alpha / args.lora_r
            )

            residue = M - lora_B_avg @ lora_A_avg

            global_dict[name + ".lora_A.default.weight"] = lora_A_avg
            global_dict[name + ".lora_B.default.weight"] = lora_B_avg
            global_dict[name + ".base_layer.weight"] += torch.transpose(
                residue * scaling_factor, 1, 0
            )

    global_model.load_state_dict(global_dict)

    return global_model

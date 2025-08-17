import torch
import os
from datetime import datetime
import json
import random
import numpy as np

def tensor_to_list(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    elif isinstance(obj, dict):
        return {k: tensor_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [tensor_to_list(v) for v in obj]
    else:
        return obj

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def load_lora_from_dict(model, lora_param_dict):
    for name, param in model.named_parameters():
        if name in lora_param_dict and "lora_" in name:
            param.data.copy_(lora_param_dict[name])
    return model

def load_lora_b_from_dict(model, lora_param_dict):
    """
    Load only LoRA-B parameters from a dictionary into the model.

    Args:
        model: The model with LoRA modules.
        lora_param_dict: A dict {param_name: tensor} containing LoRA weights.

    Returns:
        model: The model with updated LoRA-B parameters only.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in lora_param_dict and "lora_B" in name:
                param.data.copy_(lora_param_dict[name])
    return model

def load_lora_b_classifier_from_dict(model, lora_param_dict):
    """
    Load only LoRA-B parameters from a dictionary into the model.

    Args:
        model: The model with LoRA modules.
        lora_param_dict: A dict {param_name: tensor} containing LoRA weights.

    Returns:
        model: The model with updated LoRA-B parameters only.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in lora_param_dict and ("lora_B" in name or "classifier.modules_to_save" in name):
                param.data.copy_(lora_param_dict[name])
    return model

def load_lora_a_from_dict(model, lora_param_dict):
    """
    Load only LoRA-B parameters from a dictionary into the model.

    Args:
        model: The model with LoRA modules.
        lora_param_dict: A dict {param_name: tensor} containing LoRA weights.

    Returns:
        model: The model with updated LoRA-B parameters only.
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in lora_param_dict and "lora_A" in name:
                param.data.copy_(lora_param_dict[name])
    return model

def calculate_l2_norm(lora_state_dict):
    total_norm_sq = 0.0
    for v in lora_state_dict.values():
        total_norm_sq += torch.sum(v.float() ** 2).item()
    return total_norm_sq ** 0.5

def save_dict_to_json(data_dict, args, base_path):
    # Create a timestamp for the filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"compare_dict_rounds_{timestamp}.json"
    file_path = os.path.join(base_path, filename)

    # Ensure the directory exists
    os.makedirs(base_path, exist_ok=True)

    # Combine data_dict and args
    combined_dict = {"args": vars(args), "data": data_dict}

    # Convert tensors to lists
    json_serializable_dict = tensor_to_list(combined_dict)

    # Write JSON data to the file
    with open(file_path, "w") as json_file:
        json.dump(json_serializable_dict, json_file, indent=2)

    print(f"Data and args saved to {file_path}")

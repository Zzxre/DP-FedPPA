import torch
from torch.utils.data import DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification, LlamaForCausalLM
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from peft import (
    get_peft_model,
    AdaLoraModel,
    AdaLoraConfig,
    TaskType,
    LoraConfig,
    prepare_model_for_kbit_training,
)
from data_utils import *
import argparse
from copy import deepcopy
import copy
import torch.nn as nn

def create_peft_model(num_labels, args):

    model = RobertaForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels
    )

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_rslora=args.rslora,
        target_modules=["query", "value"],
    )

    model = get_peft_model(model, peft_config)

    return model


def create_peft_FFA_model(num_labels, args):

    model = RobertaForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels
    )

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_rslora=args.rslora,
        target_modules=["query", "value"],
    )
    model = get_peft_model(model, peft_config)

    # Make LoRA A matrices non-trainable
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad = False

    return model

def clone_trainable_modules(model):
    """只复制有可训练参数 (requires_grad=True) 的所有模块，其他模块共享"""
    new_model = copy.copy(model)  # 浅拷贝模型结构

    for name, module in model.named_modules():
        if any(p.requires_grad for p in module.parameters(recurse=False)):
            new_module = copy.copy(module)
            for param_name, param in module.named_parameters(recurse=False):
                if param.requires_grad:
                    new_param = nn.Parameter(param.data.clone(), requires_grad=True)
                    setattr(new_module, param_name, new_param)
            # 替换到新的模型里
            layers = name.split('.')
            target = new_model
            for l in layers[:-1]:
                target = getattr(target, l)
            setattr(target, layers[-1], new_module)

    return new_model

def create_peft_gpt2_model_e2e(args):
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    # Define LoRA configuration for language modeling task
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,  # For language modeling
        inference_mode=False,
        r=args.lora_r,  # The dimension of the low-rank update matrices
        lora_alpha=args.lora_alpha,  # The scaling factor for LoRA layers
        lora_dropout=args.lora_dropout,  # Dropout to apply to LoRA layers
        target_modules=["c_attn", "c_proj"],  # Modules to apply LoRA
    )

    # Apply LoRA to the GPT-2 model
    model = get_peft_model(model, lora_config)
    return model


def create_peft_gpt2_model_e2e_ffa(args):
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    # Define LoRA configuration for language modeling task
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,  # For language modeling
        inference_mode=False,
        r=args.lora_r,  # The dimension of the low-rank update matrices
        lora_alpha=args.lora_alpha,  # The scaling factor for LoRA layers
        lora_dropout=args.lora_dropout,  # Dropout to apply to LoRA layers
        target_modules=["c_attn", "c_proj"],  # Modules to apply LoRA
    )

    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad = False

    # Apply LoRA to the GPT-2 model
    model = get_peft_model(model, lora_config)
    return model

def create_llama3_base_model(args):
    if args.load_in_4bit:
        # TODO maybe use HQQ quant_method for 2 or 3-bit quantization
        quantization_config = {
                "bnb_4bit_compute_dtype": args.dtype,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "load_in_4bit": True,
                "quant_method": "bitsandbytes",
        }
    else:
        quantization_config = None
    model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B",
                                             torch_dtype=args.dtype,
                                             quantization_config=quantization_config)

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    return model, tokenizer

def create_peft_llama_model_dolly_ffa_zx(args):
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B", 
        device_map="auto", 
        torch_dtype="auto",
        cache_dir="./checkpoint/llama3.2-1b"
    ).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B",
                                              cache_dir="./checkpoint/llama3.2-1b")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"]
    )
    # Make LoRA A matrices non-trainable
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad = False

    model = get_peft_model(model, peft_config)
    return model, tokenizer

def create_peft_llama_model_dolly_zx(args):
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B", 
        # device_map="auto", 
        torch_dtype="auto",
        cache_dir="./checkpoint/llama3.2-1b"
    ).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B",
                                              cache_dir="./checkpoint/llama3.2-1b")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"]
    )
    

    model = get_peft_model(model, peft_config)
    return model, tokenizer
    
    
    
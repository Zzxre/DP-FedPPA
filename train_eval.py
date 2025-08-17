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
import argparse
import warnings
from sklearn.metrics import matthews_corrcoef
import numpy as np
import wandb
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score
from scipy.stats import pearsonr, spearmanr
import numpy as np
from opacus import PrivacyEngine
from opacus.validators.module_validator import ModuleValidator
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.nist_score import corpus_nist
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
import torch
from datasets import load_dataset
from transformers import get_linear_schedule_with_warmup
from transformers import GPT2LMHeadModel
from peft import get_peft_model, LoraConfig, TaskType
from transformers import Trainer, TrainingArguments
from data_utils import *
import os
from copy import deepcopy
from trl import SFTConfig, SFTTrainer
from peft import get_peft_model_state_dict
import re
from bert_score import score
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
# import nltk
# nltk.download('punkt')


def train_client(model, dataloader, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(dataloader) * args.local_epochs
    num_warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps
    )

    scaler = GradScaler()
    model.train()
    for epoch in range(args.local_epochs):

        for step, data in enumerate(tqdm(dataloader)):
            data = {k: v.to(device) for k, v in data.items()}

            with autocast():
                outputs = model(**data)
                loss = outputs.loss

            wandb.log({"client_loss": loss.detach().cpu().numpy()})

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

    return model.state_dict()

def train_client_epoch(model, dataset, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(dataloader) * args.local_epochs
    num_warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps
    )

    scaler = GradScaler()
    model.train()
    for epoch in range(args.local_epochs):

        for step, data in enumerate(tqdm(dataloader)):
            data = {k: v.to(device) for k, v in data.items()}

            with autocast():
                outputs = model(**data)
                loss = outputs.loss

            wandb.log({"client_loss": loss.detach().cpu().numpy()})

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

    return model.state_dict()

def train_client_iteration(model, dataset, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    num_training_steps = args.local_iterations
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
    )

    scaler = GradScaler()
    model.train()

    step_count = 0
    dataloader_iter = iter(dataloader)

    while step_count < args.local_iterations:
        try:
            data = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dataloader)
            data = next(dataloader_iter)

        data = {k: v.to(device) for k, v in data.items()}

        with autocast():
            outputs = model(**data)
            loss = outputs.loss

        # wandb.log({"client_loss": loss.detach().cpu().item()})

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()

        step_count += 1

    return model.state_dict()

def train_client_b_a_iteration(model, dataset, args):
    # first training b, then training a
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # 分别设置两个优化器
    lora_a_params = [p for n, p in model.named_parameters() if "lora_A" in n]
    lora_b_params = [p for n, p in model.named_parameters() if "lora_B" in n]

    # optimizer for B phase
    optimizer_b = torch.optim.AdamW(lora_b_params, lr=args.lr)
    # optimizer_b = torch.optim.SGD(lora_b_params, lr=args.lr)
    scheduler_b = get_linear_schedule_with_warmup(
        optimizer_b,
        num_warmup_steps=int(args.local_b_iter * args.warmup_ratio),
        num_training_steps=args.local_b_iter,
    )

    # optimizer for A phase
    optimizer_a = torch.optim.AdamW(lora_a_params, lr=args.lr)
    # optimizer_a = torch.optim.SGD(lora_a_params, lr=args.lr)
    scheduler_a = get_linear_schedule_with_warmup(
        optimizer_a,
        num_warmup_steps=int(args.local_a_iter * args.warmup_ratio),
        num_training_steps=args.local_a_iter,
    )

    scaler = GradScaler()
    model.train()

    def train_phase(optimizer, scheduler, train_steps):
        dataloader_iter = iter(dataloader)
        step = 0
        while step < train_steps:
            try:
                data = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(dataloader)
                data = next(dataloader_iter)
            data = {k: v.to(device) for k, v in data.items()}
            with autocast():
                outputs = model(**data)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

    # Phase 1: train lora_B
    train_phase(optimizer_b, scheduler_b, args.local_b_iter)

    # Phase 2: train lora_A
    train_phase(optimizer_a, scheduler_a, args.local_a_iter)

    return model.state_dict()

def train_client_a_b_iteration(model, dataset, args):
    # first training b, then training a
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # 分别设置两个优化器
    lora_a_params = [p for n, p in model.named_parameters() if "lora_A" in n]
    lora_b_params = [p for n, p in model.named_parameters() if "lora_B" in n]

    # optimizer for B phase
    optimizer_b = torch.optim.AdamW(lora_b_params, lr=args.lr)
    # optimizer_b = torch.optim.SGD(lora_b_params, lr=args.lr)
    scheduler_b = get_linear_schedule_with_warmup(
        optimizer_b,
        num_warmup_steps=int(args.local_b_iter * args.warmup_ratio),
        num_training_steps=args.local_b_iter,
    )

    # optimizer for A phase
    optimizer_a = torch.optim.AdamW(lora_a_params, lr=args.lr)
    # optimizer_a = torch.optim.SGD(lora_a_params, lr=args.lr)
    scheduler_a = get_linear_schedule_with_warmup(
        optimizer_a,
        num_warmup_steps=int(args.local_a_iter * args.warmup_ratio),
        num_training_steps=args.local_a_iter,
    )

    scaler = GradScaler()
    model.train()

    def train_phase(optimizer, scheduler, train_steps):
        dataloader_iter = iter(dataloader)
        step = 0
        while step < train_steps:
            try:
                data = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(dataloader)
                data = next(dataloader_iter)
            data = {k: v.to(device) for k, v in data.items()}
            with autocast():
                outputs = model(**data)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1


    # Phase 1: train lora_A
    train_phase(optimizer_a, scheduler_a, args.local_a_iter)
    # Phase 2: train lora_B
    train_phase(optimizer_b, scheduler_b, args.local_b_iter)

    return model.state_dict()

def train_client_ba_b_iteration(model, dataset, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # 所有 LoRA 参数
    lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
    # 只包含 B 的参数
    lora_b_params = [p for n, p in model.named_parameters() if "lora_B" in n]

    # Phase 1: A+B
    optimizer_ab = torch.optim.AdamW(lora_params, lr=args.lr)
    scheduler_ab = get_linear_schedule_with_warmup(
        optimizer_ab,
        num_warmup_steps=int(args.lora_ab_steps * args.warmup_ratio),
        num_training_steps=args.lora_ab_steps,
    )

    # Phase 2: B only
    optimizer_b = torch.optim.AdamW(lora_b_params, lr=args.lr)
    scheduler_b = get_linear_schedule_with_warmup(
        optimizer_b,
        num_warmup_steps=int(args.lora_b_steps * args.warmup_ratio),
        num_training_steps=args.lora_b_steps,
    )

    scaler = GradScaler()
    model.train()

    def train_phase(optimizer, scheduler, train_steps):
        dataloader_iter = iter(dataloader)
        step = 0
        while step < train_steps:
            try:
                data = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(dataloader)
                data = next(dataloader_iter)
            data = {k: v.to(device) for k, v in data.items()}
            with autocast():
                outputs = model(**data)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

    # Phase 1: train lora_A + lora_B
    train_phase(optimizer_ab, scheduler_ab, args.lora_ab_steps)

    # Phase 2: train lora_B only
    train_phase(optimizer_b, scheduler_b, args.lora_b_steps)

    return model.state_dict()

def calculate_metrics(all_true_labels, all_predictions, task):
    if task == "cola":
        return accuracy_score(all_true_labels, all_predictions), matthews_corrcoef(
            all_true_labels, all_predictions
        )
    elif task in ["sst2", "qnli", "rte", "wnli"]:
        return accuracy_score(all_true_labels, all_predictions), None
    elif task == "mrpc":
        return f1_score(all_true_labels, all_predictions), accuracy_score(
            all_true_labels, all_predictions
        )
    elif task == "stsb":
        return (
            pearsonr(all_true_labels, all_predictions)[0],
            spearmanr(all_true_labels, all_predictions)[0],
        )
    elif task == "qqp":
        return accuracy_score(all_true_labels, all_predictions), f1_score(
            all_true_labels, all_predictions
        )
    elif task in ["mnli_matched", "mnli_mismatched"]:
        return accuracy_score(all_true_labels, all_predictions), None
    else:
        raise ValueError(f"Unknown task: {task}")


def evaluate_global_model(global_model, dataloader, args, max_metric1, max_metric2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_model.to(device)

    global_model.eval()
    eval_loss = 0
    all_predictions = []
    all_true_labels = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():

            outputs = global_model(**batch)

            eval_loss += outputs.loss.detach().cpu().numpy()

            if args.task == "stsb":
                predictions = outputs.logits.squeeze().cpu().numpy()
            else:
                predictions = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_predictions.extend(predictions)
            all_true_labels.extend(batch["labels"].cpu().numpy())

    eval_loss /= len(dataloader)

    # Calculate the metrics for the specific task
    metric1, metric2 = calculate_metrics(all_true_labels, all_predictions, args.task)

    if metric1 > max_metric1:
        max_metric1 = metric1

    if metric2 is not None and metric2 > max_metric2:
        max_metric2 = metric2

    print(f"{args.task} - Eval Loss: {eval_loss:.4f}, Metric 1: {metric1:.4f}")
    if metric2 is not None:
        print(f"{args.task} - Metric 2: {metric2:.4f}")
    print(f"{args.task} - Max Metric 1: {max_metric1:.4f}")
    if max_metric2 is not None:
        print(f"{args.task} - Max Metric 2: {max_metric2:.4f}")

    wandb.log(
        {
            f"eval_loss": eval_loss,
            f"metric1": metric1,
            f"metric2": metric2 if metric2 is not None else 0,
            f"max_metric1": max_metric1,
            f"max_metric2": max_metric2 if max_metric2 is not None else 0,
        }
    )

    return max_metric1, max_metric2


def get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps):
    return get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )


def train_client_e2e(model, train_dataset, val_dataset, tokenizer, args):
    num_epochs = args.local_epochs  # or whatever number of epochs you want
    per_device_train_batch_size = args.batch_size
    num_training_steps = len(train_dataset) * num_epochs // per_device_train_batch_size
    num_warmup_steps = int(0.1 * num_training_steps)  # 10% of total steps for warmup

    optimizer = torch.optim.AdamW(model.parameters())

    # Define training arguments
    training_args = TrainingArguments(
        # Directory to save the model
        output_dir="./models_trained/gpt4/dump/models/gpt2-e2e-lora_gpt4",
        overwrite_output_dir=True,
        logging_dir="./models_trained/gpt4/dump/logs/gpt2-e2e-lora_gpt4",  # Directory for logs
        per_device_train_batch_size=args.batch_size,  # Adjust based on your GPU capacity
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="epoch",  # Evaluate every epoch
        save_strategy="epoch",
        num_train_epochs=num_epochs,  # Number of training epochs
        learning_rate=args.lr,  # Learning rate for LoRA parameters
        weight_decay=0.01,
        label_smoothing_factor=0.1,
        report_to="wandb",
        run_name="fed-lora",
        logging_steps=100,  # Log every 100 steps
    )

    # Initialize the trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        optimizers=(
            optimizer,
            get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps),
        ),
    )

    # Train the model
    trainer.train()
    return model.state_dict()


def gen_and_save(model, dataloader, tokenizer, args):
    device = args.device
    model.to(device)
    model.eval()

    all_predictions = []

    all_inputs = []
    with torch.no_grad():
        for step, batch in enumerate(tqdm(dataloader)):

            inputs = {k: v.to(device) for k, v in batch.items()}

            # Generate predictions (starting from after the MR)
            generated = model.generate(
                input_ids=inputs["input_ids"],  # Input MR as prompt
                attention_mask=inputs["attention_mask"],
                max_length=inputs["input_ids"].shape[1]
                + 50,  # Allow space for generation after MR
                num_return_sequences=1,
                no_repeat_ngram_size=4,
                do_sample=True,
                num_beams=10,
                penalty_alpha=0.9,
                pad_token_id=tokenizer.eos_token_id,  # Ensure padding works correctly
            )
            # Decode the generated predictions, excluding the input MR tokens
            # We slice the generated tokens to remove the input MR part

            input_seq = tokenizer.batch_decode(
                inputs["input_ids"], skip_special_tokens=True
            )
            predictions = [
                tokenizer.decode(
                    generated[i][len(inputs["input_ids"][i]) :],
                    skip_special_tokens=True,
                )
                for i in range(generated.shape[0])
            ]
            # Collect predictions and references
            all_inputs.extend(input_seq)
            all_predictions.extend(predictions)
            # all_references.extend(references)

    return all_predictions, all_inputs


def process_lists(input_list, second_list, third_list):
    result1 = []
    result2 = []
    result3 = []
    current_group = []
    current_item = None
    second_list_index = 0

    for item in input_list:
        if item != current_item:
            if current_group:
                result1.append(current_group)
                result2.append(current_item)
                result3.append(third_list[second_list_index - 1])
            current_item = item
            current_group = [second_list[second_list_index]]
            second_list_index += 1
        else:
            if second_list_index < len(second_list):
                current_group.append(second_list[second_list_index])
                second_list_index += 1

    if current_group:
        result1.append(current_group)

    return result1, result2, result3


def evaluate_e2e_save_text(model, test_data, tokenizer, args):

    def preprocess_function2(examples):
        inputs = examples["meaning_representation"]
        targets = examples["human_reference"]

        # Combine the input-output pair into a single text
        model_inputs = [f"{input_} ->" for input_, target in zip(inputs, targets)]

        # Tokenize the combined inputs
        tokenized_inputs = tokenizer(
            model_inputs,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Labels are the same as input_ids but shift them for next-token prediction
        tokenized_inputs["labels"] = tokenized_inputs["input_ids"].clone()

        # Set the labels to -100 where attention mask is 0 (this will ignore padding in loss computation)
        tokenized_inputs["labels"][tokenized_inputs["attention_mask"] == 0] = -100

        return tokenized_inputs

    tokenized_test_dataset = test_data.map(preprocess_function2, batched=True)
    tokenized_test_dataset = tokenized_test_dataset.remove_columns(
        ["meaning_representation", "human_reference"]
    )
    tokenized_test_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )

    test_dataloader = create_dataloader(tokenized_test_dataset, args)
    all_predictions, all_inputs = gen_and_save(model, test_dataloader, tokenizer, args)
    all_references = test_data[0 : len(all_predictions)]["human_reference"]

    all_references_new, all_inputs_new, all_predictions_new = process_lists(
        all_inputs, all_references, all_predictions
    )

    path_pred = args.run_dir + "/predictions.txt"
    path_ref = args.run_dir + "/refs_exact.txt"

    if not os.path.exists(args.run_dir):
        os.makedirs(args.run_dir)

    with open(path_pred, "w") as file:
        for item in all_predictions_new:
            file.write(item.strip() + "\n")

    with open(path_ref, "w") as file:
        for str_list in all_references_new:
            for item in str_list:
                file.write(item.strip() + "\n")

            file.write("\n")

def train_client_b_a_dolly_iteration(round, model, train_dataset, args):
    
    model.train()    
    shuffled_dataset = train_dataset.shuffle(seed=args.seed + round)

    def formatting_func(example):
        return example["text"]  # ✅ or build from instruction/input/output
    # === Stage 1: Train LoRA-B ===
    # Freeze LoRA-A, unfreeze LoRA-B
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad = False
        elif "lora_B" in name:
            param.requires_grad = True
    training_args_b = SFTConfig(learning_rate=args.lr,
                              lr_scheduler_type=args.lr_scheduler_type,
                              per_device_train_batch_size=args.batch_size,
                              gradient_accumulation_steps=args.gradient_accumulation_steps,
                              max_steps=args.local_b_iter,
                              bf16=True,
                              optim=args.optim,
                              weight_decay=args.weight_decay,
                              warmup_ratio=args.warmup_ratio,
                              output_dir=args.run_dir,
                              seed=args.seed,
                              # logging_steps=1,
                              save_strategy='no',
                              logging_strategy='no',
                              max_seq_length=args.max_seq_length,
                              packing=True)
    trainer_b  = SFTTrainer(
        model=model,
        train_dataset=shuffled_dataset,
        formatting_func=formatting_func,
        args=training_args_b,        
    )
    trainer_b.train()
    #  === Stage 2: Train LoRA-A ===
    # Freeze LoRA-B, unfreeze LoRA-A
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad = True
        elif "lora_B" in name:
            param.requires_grad = False

    training_args_a = SFTConfig(
        **training_args_b.to_dict(),  # copy all fields
        max_steps=args.lora_a_iterations  # override this one
    )

    trainer_a = SFTTrainer(
        model=model,
        train_dataset=shuffled_dataset,
        formatting_func=formatting_func,
        args=training_args_a
    )
    trainer_a.train()
    model_state_dict = get_peft_model_state_dict(model)
    peft_state_dict = {
        k.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight"): v
        for k, v in model_state_dict.items()
    }
    # return model.state_dict()
    return peft_state_dict

def train_client_dolly_iteration(round, model, train_dataset, args):
    
    model.train()
    training_args = SFTConfig(learning_rate=args.lr,
                              lr_scheduler_type=args.lr_scheduler_type,
                              per_device_train_batch_size=args.batch_size,
                              gradient_accumulation_steps=args.gradient_accumulation_steps,
                              max_steps=args.local_iterations,
                              bf16=True,
                              optim=args.optim,
                              weight_decay=args.weight_decay,
                              warmup_ratio=args.warmup_ratio,
                              output_dir=args.run_dir,
                              seed=args.seed,
                              # logging_steps=1,
                              save_strategy='no',
                              logging_strategy='no',
                              max_seq_length=args.max_seq_length,
                              packing=True)
    
    shuffled_dataset = train_dataset.shuffle(seed=args.seed + round)

    def formatting_func(example):
        return example["text"]  # ✅ or build from instruction/input/output

    trainer = SFTTrainer(
        model=model,
        train_dataset=shuffled_dataset,
        formatting_func=formatting_func,
        args=training_args,        
    )
    
    trainer.train()
    model_state_dict = get_peft_model_state_dict(model)
    peft_state_dict = {
        k.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight"): v
        for k, v in model_state_dict.items()
    }
    # return model.state_dict()
    return peft_state_dict

def evaluate_instruction_tuning_global(gt, ref):
    # TODO: add evaluation method for instruction tuning task rouge-l score
    class Scorer:
        def __init__(self):
            self.scorers = [
                (Bleu(), "Bleu"),
                (Rouge(), "ROUGE_L"),
            ]

        def compute(self, gt, ref):
            total_scores = {}
            for scorer, method in self.scorers:
                print('computing %s score...' % (scorer.method()))
                score, scores = scorer.compute_score(gt, ref)
                print(score)
                total_scores[method] = score[-1] if type(score) is list else score
            return total_scores

    gt = {i: [gt[i]] for i in range(len(gt))}
    ref = {i: [ref[i]] for i in range(len(ref))}
    total_scorer = Scorer()
    return total_scorer.compute(gt, ref)

def evaluate_instruction_tuning_save_text(model, test_data, tokenizer, args):
    def generate(model, dataloader, tokenizer, args):
        device = args.device
        model.to(device)
        model.eval()
        def extract_response(text):
            # Match "### Response:" followed by any text until the end
            match = re.search(r"### Response:\s*(.*)", text, re.DOTALL)
            return match.group(1).strip() if match else text.strip()
        all_predictions = []
        with torch.no_grad():
            for step, batch in enumerate(tqdm(dataloader)):
                inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt", max_length=args.max_seq_length)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                generated = model.generate(**inputs, max_new_tokens=512, use_cache=True)
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                cleaned = [extract_response(pred) for pred in decoded]
                all_predictions.extend(cleaned)
                # predictions = tokenizer.batch_decode(generated)
                # predictions = [predictions[i].split("### Response: ")[-1] for i in range(len(predictions))]
                # # print("Generated result:", predictions[0])
                # # print("Response: ", dataloader['response'][step])
                # # print("-"*64)
                # all_predictions.extend(predictions)

        return all_predictions
    dataloader = DataLoader(test_data['text'], batch_size=45, shuffle=False)
    all_predictions = generate(model, dataloader, tokenizer, args)
    # all_predictions = generate(model, DataLoader(test_data['text'], batch_size=45, shuffle=False), tokenizer, args)

    all_references = test_data['response']
    total_scores = evaluate_instruction_tuning_global(all_predictions, all_references)
    # BERTScore
    P = all_predictions  # 模型生成
    R = all_references   # Ground truth
    _, _, F1 = score(P, R, lang="en", rescale_with_baseline=True)
    bert_f1 = F1.mean().item()
    total_scores["BERTScore_F1"] = bert_f1

    # METEOR
    # meteor_avg = sum(
    #     meteor_score([word_tokenize(ref)], word_tokenize(pred))
    #     for ref, pred in zip(R, P)
    # ) / len(R)
    meteor_avg = 0.0
    total_scores["METEOR"] = meteor_avg

    return total_scores
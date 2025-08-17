import torch
from torch.utils.data import DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm
import numpy as np
import pandas as pd
import os
from peft import get_peft_model, LoraConfig, TaskType
from datasets import concatenate_datasets
from collections import defaultdict
from datasets import load_from_disk
from sklearn.preprocessing import LabelEncoder
from collections import defaultdict
import random

def load_and_preprocess_data(task):

    if "mnli" in task:
        dataset = load_dataset("glue", "mnli")
    else:
        dataset = load_dataset("glue", task)

    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

    def tokenize_function(examples):

        # Handle different input formats
        if "premise" in examples and "hypothesis" in examples:
            # MNLI and similar tasks
            return tokenizer(
                examples["premise"],
                examples["hypothesis"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "question" in examples and "sentence" in examples:
            # QNLI and similar tasks
            return tokenizer(
                examples["question"],
                examples["sentence"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "sentence1" in examples and "sentence2" in examples:
            # MRPC, STS-B
            return tokenizer(
                examples["sentence1"],
                examples["sentence2"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "question1" in examples and "question2" in examples:
            # QQP
            return tokenizer(
                examples["question1"],
                examples["question2"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "sentence" in examples:
            # CoLA, SST-2
            return tokenizer(
                examples["sentence"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        else:
            raise ValueError(f"Unexpected format for task {task}")

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    if task == "cola":
        tokenized_datasets = tokenized_datasets.remove_columns(["sentence", "idx"])
    elif task == "sst2":
        tokenized_datasets = tokenized_datasets.remove_columns(["sentence", "idx"])
    elif task == "mrpc":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["sentence1", "sentence2", "idx"]
        )
    elif task == "qqp":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["question1", "question2", "idx"]
        )
    elif task == "stsb":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["sentence1", "sentence2", "idx"]
        )
    elif task == "qnli":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["question", "sentence", "idx"]
        )
    elif task == "rte":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["sentence1", "sentence2", "idx"]
        )
    elif task == "wnli":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["sentence1", "sentence2", "idx"]
        )
    elif task == "mnli_matched" or task == "mnli_mismatched" or task == "mnli":
        tokenized_datasets = tokenized_datasets.remove_columns(
            ["premise", "hypothesis", "idx"]
        )
    else:
        raise ValueError(f"Unexpected task {task}")

    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")

    if (
        task == "cola"
        or task == "sst2"
        or task == "mrpc"
        or task == "qqp"
        or task == "stsb"
        or task == "qnli"
        or task == "rte"
        or task == "wnli"
    ):
        train_dataset = tokenized_datasets["train"]
        val_dataset = tokenized_datasets["validation"]
        test_dataset = tokenized_datasets["test"]
    elif task == "mnli_matched":
        train_dataset = tokenized_datasets["train"]
        val_dataset = tokenized_datasets["validation_matched"]
        test_dataset = tokenized_datasets["test_matched"]
    elif task == "mnli_mismatched":
        train_dataset = tokenized_datasets["train"]
        val_dataset = tokenized_datasets["validation_mismatched"]
        test_dataset = tokenized_datasets["test_mismatched"]

    return train_dataset, val_dataset, test_dataset

    
def load_and_merge_glue(task: str, cache_dir: str):
    if task.lower() == "mnli":
        # 只加载 train 和 validation_matched
        dataset = load_dataset("glue", "mnli", cache_dir=cache_dir)
        parts = [
            dataset["train"].filter(lambda x: x["label"] != -1),
            dataset["validation_matched"].filter(lambda x: x["label"] != -1),
            # dataset["validation_mismatched"].filter(lambda x: x["label"] != -1),
        ]
    else:
        dataset = load_dataset("glue", task, cache_dir=cache_dir)
        parts = []
        for split in ['train', 'validation', 'test']:
            if split in dataset and 'label' in dataset[split].features:
                parts.append(dataset[split].filter(lambda x: x['label'] != -1))

    full_dataset = concatenate_datasets(parts)
    return full_dataset

def partition_clients(dataset, args):
    # label 字段兼容
    if "class" in dataset.column_names:
        labels = dataset["class"]
    elif "label" in dataset.column_names:
        labels = dataset["label"]
    else:
        raise ValueError("No 'class' or 'labels' column found in dataset.")

    if args.data_split == "iid":
        indices = np.random.permutation(len(dataset))
        return np.array_split(indices, args.num_clients)

    elif args.data_split == "dirichlet":
        net_dataidx_map, net_cls_counts = dirichlet_partition(
            labels, args.num_clients, args.dirichlet_alpha
        )
        return [np.array(net_dataidx_map[i]) for i in range(args.num_clients)]

    else:
        raise ValueError(f"Unsupported partitioning method: {args.data_split}")


def personal_load_and_preprocess_data(args):
    task = args.task
    if args.data_split == 'iid':
        save_path = f"./processed_data/glue/{task}/{args.num_clients}_clients_{args.data_split}"
    elif args.data_split == 'dirichlet':
        save_path = f"./processed_data/glue/{task}/{args.num_clients}_clients_{args.data_split}_alpha_{args.dirichlet_alpha}"
    else:
        raise ValueError(f"Unknown data_split type: {args.data_split}")
    if os.path.exists(save_path) and all(
        os.path.exists(os.path.join(save_path, f"client_{i}/{name}"))
        for i in range(args.num_clients) for name in ["train", "eval", "test"]
    ):
        train_data, val_data, test_data = [], [], []
        for i in range(args.num_clients):
            client_path = os.path.join(save_path, f"client_{i}")
            train_data.append(load_from_disk(os.path.join(client_path, "train")))
            val_data.append(load_from_disk(os.path.join(client_path, "eval")))
            test_data.append(load_from_disk(os.path.join(client_path, "test")))
        return train_data, val_data, test_data
    
    full_dataset = load_and_merge_glue(f'{task}', cache_dir="./data")
    client_indices = partition_clients(full_dataset, args)
        
    # tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-large")

    def tokenize_function(examples):

        # Handle different input formats
        if "premise" in examples and "hypothesis" in examples:
            # MNLI and similar tasks
            return tokenizer(
                examples["premise"],
                examples["hypothesis"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "question" in examples and "sentence" in examples:
            # QNLI and similar tasks
            return tokenizer(
                examples["question"],
                examples["sentence"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "sentence1" in examples and "sentence2" in examples:
            # MRPC, STS-B
            return tokenizer(
                examples["sentence1"],
                examples["sentence2"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "question1" in examples and "question2" in examples:
            # QQP
            return tokenizer(
                examples["question1"],
                examples["question2"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        elif "sentence" in examples:
            # CoLA, SST-2
            return tokenizer(
                examples["sentence"],
                truncation=True,
                padding="max_length",
                max_length=128,
            )
        else:
            raise ValueError(f"Unexpected format for task {task}")

    # tokenized_datasets = dataset.map(tokenize_function, batched=True)
    def remove_unused_columns(tokenized_datasets, task):
        if task == "cola":
            return tokenized_datasets.remove_columns(["sentence", "idx"])
        elif task == "sst2":
            return tokenized_datasets.remove_columns(["sentence", "idx"])
        elif task == "mrpc":
            return tokenized_datasets.remove_columns(
                ["sentence1", "sentence2", "idx"]
            )
        elif task == "qqp":
            return tokenized_datasets.remove_columns(
                ["question1", "question2", "idx"]
            )
        elif task == "stsb":
            return tokenized_datasets.remove_columns(
                ["sentence1", "sentence2", "idx"]
            )
        elif task == "qnli":
            return tokenized_datasets.remove_columns(
                ["question", "sentence", "idx"]
            )
        elif task == "rte":
            return tokenized_datasets.remove_columns(
                ["sentence1", "sentence2", "idx"]
            )
        elif task == "wnli":
            return tokenized_datasets.remove_columns(
                ["sentence1", "sentence2", "idx"]
            )
        elif task == "mnli_matched" or task == "mnli_mismatched" or task == "mnli":
            return tokenized_datasets.remove_columns(
                ["premise", "hypothesis", "idx"]
            )
        else:
            raise ValueError(f"Unexpected task {task}")
    ratios = [0.8, 0.05, 0.15]
    client_datasets = []
    

    for client_id, indices in enumerate(client_indices):
        client_data = full_dataset.select(indices)
        N = len(client_data)
        perm = np.random.permutation(N)
        split1 = int(ratios[0] * N)
        split2 = split1 + int(ratios[1] * N)

        train_set = client_data.select(perm[:split1].tolist())
        eval_set = client_data.select(perm[split1:split2].tolist())
        test_set = client_data.select(perm[split2:].tolist())

        tokenized = {}
        for name, subset in zip(["train", "eval", "test"], [train_set, eval_set, test_set]):
            tok = subset.map(tokenize_function, batched=True)
            tok = remove_unused_columns(tok, task)
            tok = tok.rename_column("label", "labels")
            tok.set_format("torch")
            tokenized[name] = tok
        client_path = os.path.join(save_path, f'client_{client_id}' )
        os.makedirs(client_path, exist_ok=True)
        for name in ["train", "eval", "test"]:
            if tokenized[name] is not None:
                tokenized[name].save_to_disk(os.path.join(client_path, name))

        client_datasets.append(tokenized)
    train_data = [c["train"] for c in client_datasets]
    val_data = [c["eval"] for c in client_datasets]
    test_data = [c["test"] for c in client_datasets]

    return train_data, val_data, test_data


def create_dataloader(dataset, args):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False)


def create_client_dataloaders_nlg(dataset, args):
    client_data = [[] for _ in range(args.num_clients)]
    for data in dataset:
        client_idx = np.random.randint(args.num_clients)
        client_data[client_idx].append(data)
    return client_data


def create_client_dataloaders(dataset, args):
    client_data = [[] for _ in range(args.num_clients)]
    for data in dataset:
        client_idx = np.random.randint(args.num_clients)
        client_data[client_idx].append(data)
    client_dataloaders = [
        DataLoader(cd, batch_size=args.batch_size, shuffle=True) for cd in client_data
    ]
    client_data_sizes = [len(cd) for cd in client_data]
    return client_dataloaders, client_data_sizes

def dirichlet_partition(labels, n_partitions, alpha):
    '''
    
    Sample dirichlet distributed user data.
    :param labels: tensor array of train labels
    :param n_partitions: number of partitions
    :param alpha: concentration parameter of dirichlet distribution
    :return: dict of index
    
    '''
    min_size = 0
    K = len(torch.unique(torch.tensor(labels)))
    N = len(labels)
    net_dataidx_map = {}
    while min_size < 10:
        idx_batch = [[] for _ in range(n_partitions)]
        for k in range(K):
            idx_k = np.where(np.asarray(labels) == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, 
                                                        n_partitions))
            proportions = np.array(
                [p*(len(idx_j) < N/n_partitions)
                for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions/proportions.sum()
            proportions = (np.cumsum(proportions)*len(idx_k))
            proportions = proportions.astype(int)[:-1]
            idx_batch = [idx_j+idx.tolist()
                for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
            min_size = min([len(idx_j) for idx_j in idx_batch])
    for j in range(n_partitions):
        np.random.shuffle(idx_batch[j])
        net_dataidx_map[j] = idx_batch[j]
    traindata_cls_counts = record_net_data_stats(labels, 
                                                net_dataidx_map)
    return net_dataidx_map, traindata_cls_counts

def record_net_data_stats(labels, net_dataidx_map):
    net_cls_counts = {}
    for net_i, dataidx in net_dataidx_map.items():
        unq, unq_cnt = np.unique(np.asarray(labels)[dataidx], 
                                return_counts=True)
        tmp = {unq[i]: unq_cnt[i] for i in range(len(unq))}
        net_cls_counts[net_i] = tmp

    return net_cls_counts
    
def create_dirichlet_dataloaders(dataset, args):
    labels = [example["labels"] for example in dataset]
    dataidx_map, net_cls_counts = dirichlet_partition(labels, args.num_clients, args.dirichlet_alpha)

    client_dataloaders = []
    client_data_sizes = []
    for client_id in range(args.num_clients):
        indices = dataidx_map[client_id]
        subset = [dataset[i] for i in indices]
        loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True)
        client_dataloaders.append(loader)
        client_data_sizes.append(len(indices))

    return client_dataloaders, client_data_sizes

def create_dataloaders_from_split(train_data_list, val_data_list, test_data_list, args):
    train_loaders = []
    val_loaders = []
    test_loaders = []
    train_sizes = []

    for train_ds, val_ds, test_ds in zip(train_data_list, val_data_list, test_data_list):
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        train_loaders.append(train_loader)
        val_loaders.append(val_loader)
        test_loaders.append(test_loader)
        train_sizes.append(len(train_ds))

    return train_loaders, val_loaders, test_loaders, train_sizes

def create_e2e_data():
    def preprocess_function(examples):
        inputs = examples["meaning_representation"]
        targets = examples["human_reference"]

        # Combine the input-output pair into a single text
        model_inputs = [
            f"{input_} -> {target} <|endoftext|>"
            for input_, target in zip(inputs, targets)
        ]
        only_inputs = [f"{input_} ->" for input_, target in zip(inputs, targets)]

        # Tokenize the combined inputs
        tokenized_inputs = tokenizer(
            model_inputs,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        tokenized_only_inputs = tokenizer(
            only_inputs,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Labels are the same as input_ids but shift them for next-token prediction
        tokenized_inputs["labels"] = tokenized_inputs["input_ids"].clone()

        # Set the labels to -100 where attention mask is 0 (this will ignore padding in loss computation)
        tokenized_inputs["labels"][tokenized_inputs["attention_mask"] == 0] = -100
        # set the labels to -100 where meaning representation input ids are present
        tokenized_inputs["labels"][tokenized_only_inputs["attention_mask"] == 1] = -100

        return tokenized_inputs

    dataset = load_dataset("tuetschek/e2e_nlg")
    from transformers import GPT2Tokenizer

    # Load the GPT-2 tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = (
        tokenizer.eos_token
    )  # GPT-2 doesn't have a pad token, so we set it to the eos token
    tokenized_datasets = dataset.map(preprocess_function, batched=True)
    return (
        tokenized_datasets["train"],
        tokenized_datasets["validation"],
        tokenized_datasets["test"],
        tokenizer,
    )
    
def partition_dolly_clients(dataset, args):
    # get category list
    category = dataset["category"]
    # 用 LabelEncoder 编码成数字标签
    le = LabelEncoder()
    numeric_labels = le.fit_transform(category)
    
    if args.data_split == "iid":
        indices = np.random.permutation(len(dataset))
        return np.array_split(indices, args.num_clients)

    elif args.data_split == "dirichlet":
        net_dataidx_map, net_cls_counts = dirichlet_partition(
            numeric_labels, args.num_clients, args.dirichlet_alpha
        )
        return [np.array(net_dataidx_map[i]) for i in range(args.num_clients)]
    elif args.data_split == "category":
        category_to_indices = defaultdict(list)
        for i, cat in enumerate(category):
            category_to_indices[cat].append(i)
        all_client_indices = []
        random.seed(args.seed)
        # sort by number of samples descending
        sorted_categories = sorted(category_to_indices.items(), key=lambda x: -len(x[1]))
        client_id = 0
        for cat, indices in sorted_categories:
            random.shuffle(indices)
            num_clients_in_cat = len(indices) // 300
            for i in range(num_clients_in_cat):
                start = i * 300
                end = start + 300
                client_indices = indices[start:end]
                all_client_indices.append(np.array(client_indices))
                client_id += 1
                if client_id >= args.num_clients:
                    break
            if client_id >= args.num_clients:
                break

        return all_client_indices

    else:
        raise ValueError(f"Unsupported partitioning method: {args.data_split}")




def personal_load_and_preprocess_dolly_data(args):
    task = args.task
    # get the path of the processed data
    if args.data_split == 'iid':
        save_path = f"./processed_data/{task}/{args.num_clients}_clients_{args.data_split}"
    elif args.data_split == 'dirichlet':
        save_path = f"./processed_data/{task}/{args.num_clients}_clients_{args.data_split}_alpha_{args.dirichlet_alpha}"
    elif args.data_split == 'category':
        save_path = f"./processed_data/{task}/{args.num_clients}_clients_{args.data_split}"
    else:
        raise ValueError(f"Unknown data_split type: {args.data_split}")
    # check the processed data is created or not
    if os.path.exists(save_path) and all(
        os.path.exists(os.path.join(save_path, f"client_{i}/{name}"))
        for i in range(args.num_clients) for name in ["train", "eval", "test"]
    ):
        train_data, val_data, test_data = [], [], []
        for i in range(args.num_clients):
            client_path = os.path.join(save_path, f"client_{i}")
            train_data.append(load_from_disk(os.path.join(client_path, "train")))
            val_data.append(load_from_disk(os.path.join(client_path, "eval")))
            test_data.append(load_from_disk(os.path.join(client_path, "test")))
        return train_data, val_data, test_data
    # load the full dolly dataset, which only has training data
    full_dataset = load_dataset("databricks/databricks-dolly-15k", cache_dir="./data")["train"]
    client_indices = partition_dolly_clients(full_dataset, args)
    
    data_prompt = """Below is an instruction that describes a task, paired with a context for that instruction. Write a response that appropriately completes the instruction.

    ### Instruction: 
    {}

    ### Context: 
    {}

    ### Response: 
    {}"""
    def train_formatting_prompt(examples):
        instructions = examples["instruction"]
        contexts = examples["context"]
        outputs = examples["response"]
        texts = []
        for inst, context, output in zip(instructions, contexts, outputs):
            text = data_prompt.format(inst, context, output)
            texts.append(text)
        return {"text": texts, }

    def test_formatting_prompt(examples):
        instructions = examples["instruction"]
        contexts = examples["context"]
        outputs = examples["response"]
        texts = []
        for inst, context, output in zip(instructions, contexts, outputs):
            text = data_prompt.format(inst, context, "")
            texts.append(text)
        return {"text": texts, }
    
    ratios = [0.8, 0.05, 0.15]
    client_datasets = []

    for client_id, indices in enumerate(client_indices):
        client_data = full_dataset.select(indices)
        N = len(client_data)
        perm = np.random.permutation(N)
        split1 = int(ratios[0] * N)
        split2 = split1 + int(ratios[1] * N)

        train_set = client_data.select(perm[:split1].tolist())
        eval_set = client_data.select(perm[split1:split2].tolist())
        test_set = client_data.select(perm[split2:].tolist())

        process_raw_data = {}
        
        for name, subset in zip(["train", "eval", "test"], [train_set, eval_set, test_set]):
            ##
            if name == 'train':
                process_dataset = subset.map(train_formatting_prompt, batched=True)
            elif name in ["eval", "test"]:
                process_dataset = subset.map(test_formatting_prompt, batched=True)
            process_raw_data[name] = process_dataset

        client_path = os.path.join(save_path, f'client_{client_id}' )
        os.makedirs(client_path, exist_ok=True)
        for name in ["train", "eval", "test"]:
            if process_raw_data[name] is not None:
                process_raw_data[name].save_to_disk(os.path.join(client_path, name))

        client_datasets.append(process_raw_data)
    train_data = [c["train"] for c in client_datasets]
    val_data = [c["eval"] for c in client_datasets]
    test_data = [c["test"] for c in client_datasets]

    return train_data, val_data, test_data
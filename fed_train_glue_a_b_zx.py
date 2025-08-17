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
import os
import logging
from datetime import datetime
import numpy as np
import wandb
from train_eval import *
from fed_agg import *
import json
from utils.utils_train import adjust_learning_rate
from utils.utils_lora import set_all_seeds, load_lora_b_from_dict
from utils.dp_mechanisms import eps_from_config, clip_and_add_noise
from itertools import chain
from peft.tuners.lora import Linear as PeftLoraLinear
import random

parser = argparse.ArgumentParser(description="Federated Learning with LoRA")

parser.add_argument(
    "--task", type=str, default="rte", help="GLUE task to fine-tune on"
)
parser.add_argument(
    "--algorithm", type=str, default="ffa", help="fedit, pfedlora, ffa"
)
parser.add_argument("--model", type=str, default="roberta-base", help="Model name")
parser.add_argument("--lora_r", type=int, default=8, help="LoRA R value")
parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha value")
parser.add_argument(
    "--lora_dropout", type=float, default=0.1, help="LoRA dropout value"
)
parser.add_argument("--rslora", action="store_true", help="Use RSLoRA")
parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
# parser.add_argument(
#     "--agg_type", type=str, default="ours", help="Type of aggregation"
# )
parser.add_argument("--num_clients", type=int, default=50, help="Number of clients")
parser.add_argument("--num_sampled_clients", type=int, default=5, help="Number of clients")
parser.add_argument("--local_iterations", type=int, default=30, help="local_iterations")
parser.add_argument("--local_b_iter", type=int, default=50, help="local_iterations")
parser.add_argument("--local_a_iter", type=int, default=5, help="local_iterations")
parser.add_argument("--rounds", type=int, default=50, help="Number of rounds")
parser.add_argument("--data_split", type=str, default='dirichlet', help="dirichlet iid")
parser.add_argument("--dirichlet_alpha", type=float, default=1.0, help="alpha for dirichlet")
parser.add_argument("--ema_alpha", type=float, default=1.0, help="alpha for EMA")
parser.add_argument(
    "--local_epochs", type=int, default=3, help="Number of local epochs"
)
parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio")
parser.add_argument(
    "--max_seq_length", type=int, default=512, help="Maximum sequence length"
)
parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
parser.add_argument("--seed", type=int, default=42, help="Random seed")
##dp
parser.add_argument("--epsilon", type=float, default=float('inf'), help="privacy budget")
parser.add_argument("--delta", type=float, default=1e-5, help="privacy probability")
parser.add_argument("--sigma", type=float, default=0.0001, help="noise multiplier")
parser.add_argument("--clip_threshold", type=float, default=0.2, help="clipping threshold")

args = parser.parse_args()

metrics_dir = (
    f"{args.data_split}_{args.dirichlet_alpha}_alp_"
    f"{args.num_clients}_N_{args.num_sampled_clients}_m_"
    f"{args.local_iterations}_ite_{args.rounds}_R_{args.lr}_lr_"
    f"{args.epsilon}_eps_{args.sigma}_sigma_"
    f"{args.clip_threshold}_C_{args.ema_alpha}_ema_"
    f"{args.lora_r}_r_{args.batch_size}_bs_"
    f"{args.local_a_iter}_iter_a_{args.local_b_iter}_iter_b_"
    f"{args.seed}_seed"
)

# wandb.init(project=f"{args.algorithm}", name = metrics_dir, config=args)
wandb.init(project=f"{args.task}_{args.model}_{args.num_clients}_{args.num_sampled_clients}", name = f'{args.algorithm}_'+metrics_dir, config=args)

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
output_dir = os.path.join(os.getcwd(), "client_states")
os.makedirs(output_dir, exist_ok=True)



def federated_learning(args):
    task=args.task
    
    train_data, _, _ = load_and_preprocess_data(task)
    num_labels = len(set(int(x) for x in train_data["labels"]))
    
    if args.task == "stsb":
        num_labels = 1
    ### personalized dataset split
    train_data_list, val_data_list, test_data_list = personal_load_and_preprocess_data(args)
    
    train_loaders, val_loaders, test_loaders, train_sizes = create_dataloaders_from_split(train_data_list, val_data_list, test_data_list, args)
    
    # val_dataloader = create_dataloader(val_data, args)

    max_metric_1 = 0
    max_metric_2 = 0

    if args.algorithm == "ffa":
        global_model = create_peft_FFA_model(num_labels, args)
    else:
        global_model = create_peft_model(num_labels, args)

    # create dict of global model
    for name, param in global_model.named_parameters():
        if "classifier" in name:
            param.requires_grad = False
            
    if args.algorithm == 'pfedlora':
        global_model_dict = {
            name: param.clone().detach()
            for name, param in global_model.named_parameters()
            if param.requires_grad
            }
        # client_models = []
        client_model_dicts = [copy.deepcopy(global_model_dict) for _ in range(args.num_clients)]
    # client_models = [clone_trainable_modules(global_model) for _ in range(args.num_clients)]
    metric1_list = [0.0]*args.num_clients
    metric2_list = [0.0]*args.num_clients
    metric1 = []
    metric2 = []
    ##dp config
    if args.epsilon == float('inf'): # no dp version
        print("Epsilon: inf")
    else:
        args.delta = 1/args.num_clients**1.1
        # eps = eps_from_config(args)
        # print(f"Satisfy ({eps}, {args.delta})-DP")
        
    # initial_lr = args.lr
    
    for round in range(args.rounds):
        print(f"Round {round + 1}/{args.rounds}")
        # ======== Client Sampling Start ========
        sampled_client_indices = random.sample(range(args.num_clients), args.num_sampled_clients)
        # ======== Client Sampling End =========
        client_model_state_lists = []
        client_sample_counts = []
        # decay lr by 50% 75% rounds
        # cur_lr = adjust_learning_rate(round, args.rounds, initial_lr)
        # args.lr = cur_lr
        for i in sampled_client_indices:
            print(f"*******Client {i}*******")          
            ### for traditional fl, local model = global model
            if args.algorithm == 'fedit':
                client_model = copy.deepcopy(global_model)
            elif args.algorithm == 'ffa':
                client_model = copy.deepcopy(global_model)
            elif args.algorithm == 'pfedlora':
                client_model = copy.deepcopy(global_model)
                ###initialized local lora b from dicts
                client_model_dict = client_model_dicts[i]
                client_model = load_lora_b_from_dict(client_model, client_model_dict)
            else:
                raise ValueError(f"Unexpected Algorithm {args.algorithm}")            
            
            # local evaluation first?

            test_dataloader = test_loaders[i]
            max_metric_1, max_metric_2 = evaluate_global_model(
                client_model, test_dataloader, args, metric1_list[i], metric2_list[i]
                )
            metric1_list[i] = max_metric_1
            metric2_list[i] = max_metric_2
            
            ## local training
            if args.algorithm == 'pfedlora':
                client_model_state_dict = train_client_a_b_iteration(
                    client_model, train_data_list[i], args
                )
            elif args.algorithm in ['fedit', 'ffa']:
                client_model_state_dict = train_client_iteration(
                    client_model, train_data_list[i], args
                )
            
            if args.algorithm == 'fedit':
                lora_state_dict = {
                    k: v for k, v in client_model_state_dict.items()
                    if "lora_A" in k or "lora_B" in k  # 
                }
            elif args.algorithm == 'ffa':
                ## only upload lora B
                lora_state_dict = {
                    k: v for k, v in client_model_state_dict.items()
                    if "lora_B" in k # 
                }
            elif args.algorithm == 'pfedlora':
                ## only upload lora A
                lora_state_dict = {
                    k: v for k, v in client_model_state_dict.items()
                    if "lora_A" in k # 
                }
                ## save lora B locally
                for k, v in client_model_state_dict.items():
                    if "lora_B" in k:
                        client_model_dicts[i][k] = v.clone().detach().cpu()
            else:
                raise ValueError(f"Unexpected Algorithm {args.algorithm}")
            ## calculate the delta_lora
            global_state_dict = global_model.state_dict()
            delta_lora_state_dict = {
                k: lora_state_dict[k].to(global_state_dict[k].device) - global_state_dict[k]
                for k in lora_state_dict
            }
            # ## local evaluation
            # test_dataloader = test_loaders[i]
            # max_metric_1, max_metric_2 = evaluate_global_model(
            #     client_model, test_dataloader, args, metric1_list[i], metric2_list[i]
            #     )
            # metric1_list[i] = max_metric_1
            # metric2_list[i] = max_metric_2
                                    
            ##clip and add noise
            if args.epsilon == float('inf'): # no dp version
                print("*******No clipping and adding noise*******")
                # clipped_noised_state_dict = lora_state_dict
                clipped_noised_state_dict = delta_lora_state_dict
            else:
                print("*******clipping and adding noise*******")
                # clipped_noised_state_dict = clip_and_add_noise(lora_state_dict, args)
                clipped_noised_state_dict = clip_and_add_noise(delta_lora_state_dict, args)
                
           
            ##append perturbed state dict
            client_model_state_lists.append(clipped_noised_state_dict)
            # client_sample_counts.append(train_sizes[i])
            client_sample_counts.append(1)
            
        ##global aggregation
        if args.algorithm == "fedit":
            # global_model = aggregate_models_normal_zx(global_model, client_model_state_lists, client_sample_counts, args)
            global_model = aggregate_delta_models_normal_zx(global_model, client_model_state_lists, client_sample_counts, args)
        elif args.algorithm == "ffa":
            # global_model = aggregate_models_ffa_zx(global_model, client_model_state_lists, client_sample_counts, args)
            global_model = aggregate_delta_models_ffa_zx(global_model, client_model_state_lists, client_sample_counts, args)
        elif args.algorithm == "pfedlora":
            # global_model = aggregate_models_our_zx(global_model, client_model_state_lists, client_sample_counts, args)
            global_model = aggregate_delta_models_our_zx(global_model, client_model_state_lists, client_sample_counts, args)
        else:
            raise ValueError(f"Unexpected Algorithm {args.algorithm}")
            
        ##average performance
        avg_metric1 = sum(metric1_list) / len(metric1_list)
        # avg_metric1 = sum(metric * count for metric, count in zip(metric1_list, train_sizes)) / sum(train_sizes)
        metric1.append(avg_metric1)
        avg_metric2 = sum(metric2_list) / len(metric2_list) if metric2_list else None
        metric2.append(avg_metric2)
        print(f"Average Metric 1 across clients: {avg_metric1:.4f}")
        if avg_metric2 is not None:
            print(f"Average Metric 2 across clients: {avg_metric2:.4f}")
        wandb.log({
            "Round": round + 1,
            "Avg_Metric1": avg_metric1,
            "Avg_Metric2": avg_metric2 if avg_metric2 is not None else 0.0,
        })
        
    path_prefix = f'save/{args.task}/{args.algorithm}_a_b/{args.model}/'
    os.makedirs(path_prefix, exist_ok=True)
    metric1_file = os.path.join(path_prefix, metrics_dir + "metric1.txt")
    metric2_file = os.path.join(path_prefix, metrics_dir + "metric2.txt")
    with open(metric1_file, "w") as f:
        for v in metric1:
            f.write(f"{v}\n")
    with open(metric2_file, "w") as f:
        for v in metric2:
            f.write(f"{v}\n")
        



# Main execution
if __name__ == "__main__":
    # task = args.task
    ####    alg             fedit   ffa     pfedlora
    set_all_seeds(args.seed)
    model = federated_learning(args)

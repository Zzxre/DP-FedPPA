# from unsloth import FastLanguageModel
import torch
from torch.utils.data import DataLoader
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
import torch
from torch.utils.data import DataLoader
from utils.utils_lora import set_all_seeds, load_lora_b_from_dict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_scheduler,
)
from datasets import load_dataset
from peft import get_peft_model, LoraConfig, TaskType
from utils import *  # your own utility functions (e.g., for tokenization, aggregation, evaluation)
import argparse
import wandb
import os
import numpy as np
import random
from train_eval import *
from fed_agg import *
from utils.dp_mechanisms import eps_from_config, clip_and_add_noise


parser = argparse.ArgumentParser(description="Federated Learning with LoRA on Dolly")
parser.add_argument(
    "--task", type=str, default="dolly", help="GLUE task to fine-tune on"
)
parser.add_argument(
    "--algorithm", type=str, default="fedit", help="fedit, pfedlora, ffa"
)
parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-1B", help="Model name")
parser.add_argument("--lora_r", type=int, default=8, help="LoRA R value")
parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha value")
parser.add_argument(
    "--lora_dropout", type=float, default=0.1, help="LoRA dropout value"
)
parser.add_argument("--gradient_accumulation_steps", type=int, default=2, help="gradient accumulations")
parser.add_argument("--lr_scheduler_type", type=str, default='linear', help="lr_scheduler_type")
parser.add_argument("--rslora", action="store_true", help="Use RSLoRA")
parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
parser.add_argument("--optim", type=str, default="adamw_torch", help="optimizer type")
parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight Decay")
parser.add_argument("--run_dir", type=str, default='fed_dolly_output', help="Directory to store logs")
parser.add_argument("--device", type=str, default="cuda:1", help="Device to train on")
# parser.add_argument(
#     "--agg_type", type=str, default="ours", help="Type of aggregation"
# )
parser.add_argument("--num_clients", type=int, default=10, help="Number of clients")
parser.add_argument("--num_sampled_clients", type=int, default=3, help="Number of clients")
parser.add_argument("--local_iterations", type=int, default=10, help="local_iterations")
parser.add_argument("--local_b_iter", type=int, default=50, help="local_iterations")
parser.add_argument("--local_a_iter", type=int, default=5, help="local_iterations")
parser.add_argument("--rounds", type=int, default=50, help="Number of rounds")
parser.add_argument("--data_split", type=str, default='category', help="dirichlet iid category")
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
parser.add_argument("--epsilon", type=float, default=2.0, help="privacy budget: float('inf')")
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
    f"{args.lora_r}_r_{args.batch_size}_bs_{args.seed}_seed"
)

# wandb.init(project=f"{args.algorithm}", name = metrics_dir, config=args)
wandb.init(project=f"{args.task}_{args.num_clients}_{args.num_sampled_clients}", 
           name = f'{args.algorithm}_'+metrics_dir, config=args)

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)


def federated_learning(args):
    task=args.task
    
    # Load train/val/test data for all clients
    train_data, val_data, test_data = personal_load_and_preprocess_dolly_data(args)
    
    # Load model and Llama tokenizer
    if args.algorithm == "ffa":
        global_model, tokenizer = create_peft_llama_model_dolly_ffa_zx(args)
    else:
        global_model, tokenizer = create_peft_llama_model_dolly_zx(args)
    
    ##
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if args.algorithm == 'pfedlora':
        global_model_dict = {
            name: param.clone().detach()
            for name, param in global_model.named_parameters()
            if param.requires_grad
            }
        # one dict size is around 1.6MB
        # global_model_dict = get_peft_model_state_dict(global_model)
        client_model_dicts = [copy.deepcopy(global_model_dict) for _ in range(args.num_clients)]
   
    ##dp config
    if args.epsilon == float('inf'): # no dp version
        print("Epsilon: inf")
    else:
        args.delta = 1/args.num_clients**1.1
        # eps = eps_from_config(args)
        # print(f"Satisfy ({eps}, {args.delta})-DP")
    ## metric list
    rouge =[]
    bleu=[]
    bertscore =[]
    meteor=[]
    rouge_list = [0.0]*args.num_clients
    bleu_list = [0.0]*args.num_clients
    bertscore_f1_list = [0.0]*args.num_clients
    meteor_list = [0.0]*args.num_clients
    
    for round in range(args.rounds):
        print(f"Round {round + 1}/{args.rounds}")
        # ======== Client Sampling Start ========
        random.seed(args.seed + round)
        sampled_client_indices = random.sample(range(args.num_clients), args.num_sampled_clients)
        # ======== Client Sampling End =========
        # sampled_client_indices = [0, 15, 45]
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
            
            # local evaluation first
            # client_model = FastLanguageModel.for_inference(client_model)
            client_model = client_model.to(device)
            test_dataset = test_data[i]
            total_scores = evaluate_instruction_tuning_save_text(client_model, test_dataset, tokenizer, args)
            if total_scores["ROUGE_L"] > rouge_list[i]:
                rouge_list[i] = total_scores["ROUGE_L"]
            if total_scores["Bleu"] > bleu_list[i]:
                bleu_list[i] = total_scores["Bleu"]
            if total_scores["BERTScore_F1"] > bertscore_f1_list[i]:
                bertscore_f1_list[i] = total_scores["BERTScore_F1"]
            if total_scores["METEOR"] > meteor_list[i]:
                meteor_list[i] = total_scores["METEOR"]

            # test_data_raw = test_data[i]
            # total_scores = evaluate_instruction_tuning_save_text(global_model, test_data[:200], tokenizer, args)
            # max_metric_1, max_metric_2 = evaluate_global_model(
            #     client_model, test_dataloader, args, metric1_list[i], metric2_list[i]
            #     )
            # 
            
            ## local training
            if args.algorithm == 'pfedlora':
                client_model_state_dict = train_client_b_a_dolly_iteration(
                    round, client_model, train_data[i], args)
            elif args.algorithm in ['fedit', 'ffa']:
                client_model_state_dict = train_client_dolly_iteration(
                    round, client_model, train_data[i], args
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
            # global_state_dict = get_peft_model_state_dict(global_model)
            global_state_dict = {
                k.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight"): v
                for k, v in get_peft_model_state_dict(global_model).items()
            }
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
        avg_rouge = sum(rouge_list) / len(rouge_list)
        avg_bleu = sum(bleu_list) / len(bleu_list)
        avg_bertscore = sum(bertscore_f1_list) / len(bertscore_f1_list)
        avg_meteor = sum(meteor_list) / len(meteor_list)
        # avg_metric1 = sum(metric * count for metric, count in zip(metric1_list, train_sizes)) / sum(train_sizes)
        rouge.append(avg_rouge)
        bleu.append(avg_bleu)
        bertscore.append(avg_bertscore)
        meteor.append(avg_meteor)
        print(f"Average Rouge-L across clients: {avg_rouge:.4f}")
        if avg_bleu is not None:
            print(f"Average BLEU across clients: {avg_bleu:.4f}")
        wandb.log({
            "Round": round + 1,
            "Avg_RougeL": avg_rouge,
            "Avg_BLEU": avg_bleu,
            "Avg_Bertscore": avg_bertscore,
            "Avg_meteor": avg_meteor,
        })
        
    path_prefix = f'save/{args.task}/{args.algorithm}/{args.model}/'
    os.makedirs(path_prefix, exist_ok=True)
    metric1_file = os.path.join(path_prefix, metrics_dir + "rougeL.txt")
    metric2_file = os.path.join(path_prefix, metrics_dir + "bleu.txt")
    metric3_file = os.path.join(path_prefix, metrics_dir + "bertscore.txt")
    metric4_file = os.path.join(path_prefix, metrics_dir + "meteor.txt")
    with open(metric1_file, "w") as f:
        for v in rouge:
            f.write(f"{v}\n")
    with open(metric2_file, "w") as f:
        for v in bleu:
            f.write(f"{v}\n")
    with open(metric3_file, "w") as f:
        for v in bertscore:
            f.write(f"{v}\n")
    with open(metric4_file, "w") as f:
        for v in meteor:
            f.write(f"{v}\n")
        



# Main execution
if __name__ == "__main__":
    # task = args.task
    ####    alg             fedit   ffa     pfedlora
    set_all_seeds(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model = federated_learning(args)

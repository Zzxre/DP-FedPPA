import os
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','ieee'])

import matplotlib.pyplot as plt
import numpy as np

# Data
# DATASETS = ['MNLI', 'COLA', 'SST-2', 'QNLI', 'QQP']
tasks = ['mnli_matched', 'cola', 'sst2', 'qnli', 'qqp']
clip_thresholds = [0.001, 0.01, 0.05, 0.1, 0.5]
# seeds = [42, 43, 44]
seeds = [42]
algorithm = 'pfedlora'
model = 'roberta-large'
data_split='dirichlet'
dirichlet_alpha=0.3
num_clients=50
num_sampled_clients=5
local_iterations=10
rounds=200
# lr=1e-3
lr=5e-4
epsilon=2.0
sigma=1.0
clip_threshold=0.5
ema_alpha=1.0
lora_r=4
batch_size=8
local_a_iter=10
local_b_iter=50

results = {task: [] for task in tasks}

for task in tasks:
    for clip_threshold in clip_thresholds:
        accuracies = []
        for seed in seeds:
            metrics_dir = (
                f"{data_split}_{dirichlet_alpha}_alp_"
                f"{num_clients}_N_{num_sampled_clients}_m_"
                f"{local_iterations}_ite_{rounds}_R_{lr}_lr_"
                f"{epsilon}_eps_{sigma}_sigma_"
                f"{clip_threshold}_C_{ema_alpha}_ema_"
                f"{lora_r}_r_{batch_size}_bs_"
                f"{local_a_iter}_iter_a_{local_b_iter}_iter_b_"
                f"{seed}_seed"
            )
            path_prefix = f'save/{task}/{algorithm}/{model}/'
            metric1_path = os.path.join(path_prefix, metrics_dir + "metric1.txt")

            if not os.path.exists(metric1_path):
                print(f"Missing: {metric1_path}")
                continue

            with open(metric1_path, "r") as f:
                acc = [float(line.strip()) for line in f if line.strip()]
                accuracies.append(acc)

        if accuracies:
            accuracies = np.array(accuracies)
            mean_acc = np.mean(accuracies, axis=0)
            # best_acc = mean_acc[[20]]
            best_acc = np.max(mean_acc)
            results[task].append(best_acc)
        else:
            results[task].append(np.nan)  # or 0

# === Plot ===
plt.figure(figsize=(6, 4))
colors = ['blue', 'red', 'green', 'orange', 'purple']
for i, task in enumerate(tasks):
    plt.plot(clip_thresholds, results[task], marker='o', label=task.upper(), color=colors[i])
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.xlabel("Clipping Threshold", fontsize=14)
plt.ylabel("Best Accuracy", fontsize=14)
plt.xlabel("Clipping Threshold")
plt.ylabel("Best Accuracy")
# plt.xticks(clip_thresholds, ['0.001', '0.01', '0.05', '0.1']) 
plt.xscale('log')
plt.xticks(clip_thresholds, ['0.001', '0.01', '0.05', '0.1', '0.5'])
# plt.title("Impact of Clipping on Different GLUE Tasks")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/clipping_ablation.pdf", bbox_inches="tight")



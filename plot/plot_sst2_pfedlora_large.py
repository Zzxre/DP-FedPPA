import os
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','ieee'])
# seeds = [42, 43, 44]
seeds = [42]
task='sst2'
algorithm='pfedlora'
model='roberta-large'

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
clip_threshold=0.01
ema_alpha=1.0
lora_r=4
batch_size=8
local_a_iter=10
local_b_iter=50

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

    # Load the accuracy values from file
    with open(metric1_path, "r") as f:
        acc = [float(line.strip()) for line in f if line.strip()]
        accuracies.append(acc)

# Convert to numpy array
accuracies = np.array(accuracies)  # shape: (num_seeds, num_rounds)
mean_acc = np.mean(accuracies, axis=0)
std_acc = np.std(accuracies, axis=0)
rounds = np.arange(1, len(mean_acc) + 1)
print(mean_acc[[20,50,90,140]])
print(std_acc[[20,50,90,140]])
# Plot
plt.figure(figsize=(5, 3))
plt.plot(rounds, mean_acc, label="Training Accuracy", color="blue")
plt.fill_between(rounds, mean_acc - std_acc, mean_acc + std_acc, alpha=0.2, color="blue")
plt.xlabel("Rounds")
plt.ylabel("Accuracy")
plt.title("Average Training Accuracy ± Std")
plt.grid(True)
plt.tight_layout()
fig_path = f"figures/{task}"
os.makedirs(fig_path, exist_ok=True) 
plt.savefig(f"{fig_path}/{algorithm}_{model}_avg_accuracy.pdf", bbox_inches="tight")
# plt.savefig("avg_accuracy.pdf", bbox_inches="tight")
plt.show()

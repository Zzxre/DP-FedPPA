import os
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','ieee'])

import matplotlib.pyplot as plt
import numpy as np

import os
import numpy as np
import matplotlib.pyplot as plt
import ast

# 设置方法列表和颜色
methods = ['fedit', 'ffa', 'pfedlora']
colors = {'fedit': 'blue', 'ffa': 'orange', 'pfedlora': 'green'}

# 参数
task = 'sst2'  # 你的任务名（改成你要的）
model = 'roberta-base'
data_split = 'dirichlet'
dirichlet_alpha = 0.3
num_clients = 50
num_sampled_clients = 5
local_iterations = 10
rounds = 200
lr = 0.001
epsilon = 'inf'
sigma = 1.0
clip_threshold = 1.0
ema_alpha = 1.0
lora_r = 4
batch_size = 8
local_a_iter = 10
local_b_iter = 50
seeds = [42, 43, 44]

# 结果容器
method_results = {}

for method in methods:
    all_runs = []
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
        
        file_path = os.path.join(
            "save", "norm", method, model, f"{metrics_dir}delta_ab_norm.txt"
        )

        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                lines = f.readlines()
                acc = []
                for i, line in enumerate(lines):
                    if not line.strip():
                        continue
                    try:
                        values = ast.literal_eval(line.strip())
                        acc.append(np.mean(values))
                    except Exception as e:
                        print(f"[Error in file: {file_path}] Line {i} error: {line.strip()}")
                        print(e)
                acc = np.array(acc)
                # acc = np.array([np.mean(ast.literal_eval(line.strip())) for line in lines])
            # acc = np.loadtxt(file_path)
            all_runs.append(acc)
        else:
            print("Missing:", file_path)

    if all_runs:
        all_runs = np.array(all_runs)
        avg_acc = np.mean(all_runs, axis=0)
        method_results[method] = avg_acc

label_map = {
    "fedit": "FedIT",
    "fedavg": "FedAvg",
    "ffa": "FFA-LoRA",
    "pfedlora": "FedPPA",
    "fedit++": "FedIT++",
    # 继续添加你有的算法缩写
}
# === Plot ===

plt.figure(figsize=(6, 4))
for method, avg_acc in method_results.items():
    label = label_map.get(method.lower(), method)
    plt.plot(avg_acc, label=label, color=colors[method])
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.xlabel("Communication Rounds", fontsize=12)
plt.ylabel("Average Update Norm", fontsize=12)
# plt.title("Average Value per Round for Different Methods", fontsize=13)
plt.legend(fontsize=10)
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/avg_value_curve.pdf", bbox_inches='tight')
plt.show()




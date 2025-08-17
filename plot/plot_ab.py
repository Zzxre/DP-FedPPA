import os
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','ieee'])

import matplotlib.pyplot as plt
import numpy as np

# Data
DATASETS = ['MNLI', 'COLA', 'SST-2', 'QNLI', 'QQP']
# DPFedIT = [0.56, 1.5]
# FFA = [0.28, 0.75]
FedPPA = [76.6, 86.8, 84.9, 90.2, 83.8]
FedPPA_AB = [77.2, 86.6, 82.7, 90.1, 82.5]

# Bar width and positions
x = np.arange(len(DATASETS))
width = 0.45

fig, ax = plt.subplots()

# 绘图带 hatch 和数值标注
bars1 = ax.bar(x - width, FedPPA, width,
               color='white', edgecolor='dodgerblue', hatch='///', linewidth=1.5, label='FedPPA')
bars2 = ax.bar(x, FedPPA_AB, width,
               color='white', edgecolor='darkorange', hatch='\\\\\\', linewidth=1.5, label='FedPPA_AB')
# bars3 = ax.bar(x + width, FedPPA, width,
#                color='white', edgecolor='green', hatch='xxx', linewidth=1.5, label='FedPPA')

# 添加数值标签
for bars in [bars1, bars2]:
    ax.bar_label(bars, fmt='%.1f', padding=3)

# 坐标轴设置
ax.set_ylabel('Accuracy')
ax.set_xticks(x)
ax.set_xticklabels(DATASETS)
ax.set_ylim(50, 100)
ax.legend()


# 网格线美化
ax.yaxis.grid(True, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)

# 布局和保存
# plt.tight_layout()
fig_path = "figures/abalation"
os.makedirs(fig_path, exist_ok=True)
plt.savefig(f"{fig_path}/a_b.pdf", bbox_inches="tight")
plt.show()

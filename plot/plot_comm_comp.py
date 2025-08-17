import os
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use(['science','ieee'])

import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['RoBERTa-base', 'RoBERTa-large']
DPFedIT = [0.56, 1.5]
FFA = [0.28, 0.75]
FedPPA = [0.28, 0.752]

# Bar width and positions
x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots()

# 绘图带 hatch 和数值标注
bars1 = ax.bar(x - width, DPFedIT, width,
               color='white', edgecolor='dodgerblue', hatch='///', linewidth=1.5, label='DP-FedIT')
bars2 = ax.bar(x, FFA, width,
               color='white', edgecolor='darkorange', hatch='\\\\\\', linewidth=1.5, label='FFA')
bars3 = ax.bar(x + width, FedPPA, width,
               color='white', edgecolor='green', hatch='xxx', linewidth=1.5, label='FedPPA')

# 添加数值标签
for bars in [bars1, bars2, bars3]:
    ax.bar_label(bars, fmt='%.2f', padding=3)

# 坐标轴设置
ax.set_ylabel('Communication Cost (MB)')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 1.75)
ax.legend()

# 网格线美化
ax.yaxis.grid(True, linestyle='--', linewidth=0.5)
ax.set_axisbelow(True)

# 布局和保存
plt.tight_layout()
fig_path = "figures/communication"
os.makedirs(fig_path, exist_ok=True)
plt.savefig(f"{fig_path}/comm_comp.pdf", bbox_inches="tight")
plt.show()

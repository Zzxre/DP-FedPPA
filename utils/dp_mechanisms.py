import argparse

import torch
from torch.utils.data import DataLoader



from scipy import optimize
from scipy.stats import norm
from math import sqrt
import numpy as np


# Dual between mu-GDP and (epsilon,delta)-DP
def delta_eps_mu(eps, mu):
    return norm.cdf(-eps / mu +
                    mu / 2) - np.exp(eps) * norm.cdf(-eps / mu - mu / 2)


# inverse Dual
def eps_from_mu(mu, delta):

    def f(x):
        return delta_eps_mu(x, mu) - delta

    return optimize.root_scalar(f, bracket=[0, 500], method='brentq').root


def gdp_mech(sample_rate, niter, sigma, delta):
    mu = sample_rate * sqrt(niter * (np.exp(1 / (sigma ** 2)) - 1))
    epsilon = eps_from_mu(mu, delta)
    return epsilon
    

def eps_from_config(args):

    prob = args.num_sampled_clients/args.num_clients
    niter = args.rounds

    epsilon = gdp_mech(
        sample_rate=prob,
        niter=niter,
        sigma=args.sigma,
        delta=args.delta,
    )

    return epsilon



def clip_and_add_noise(lora_state_dict, args):
    # 1. 先将所有参数拼接成一个向量来计算整体 L2 范数
    C = args.clip_threshold
    noise_multiplier = args.sigma
    all_params = torch.cat([v.flatten() for v in lora_state_dict.values()])
    l2_norm = torch.norm(all_params, p=2)

    # 2. 如果 L2 范数 > C，就进行缩放
    scale = min(1.0, C / (l2_norm + 1e-6))  # 加 epsilon 防止除 0

    # 3. 初始化新的 state_dict
    clipped_noised_state_dict = {}

    for k, v in lora_state_dict.items():
        # 4. 进行 clipping（缩放）
        clipped = v * scale

        # 5. 添加高斯噪声：N(0, σ²) where σ = noise_multiplier * C
        noise = torch.randn_like(clipped) * (noise_multiplier * C/sqrt(args.num_sampled_clients))
        # print(f"noise12345: {noise}")
        clipped_noised_state_dict[k] = clipped + noise

    return clipped_noised_state_dict

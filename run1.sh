#!/bin/bash

# Set device indices, e.g., "0,1" or just "0"
device_indices=1

CUDA_VISIBLE_DEVICES=${device_indices} python3 fed_train_glue_zx.py \
  --task=sst2 \
  --algorithm=fedit \
  --model=roberta-base \
  --num_clients=100 \
  --num_sampled_clients=10 \
  --lora_r=8 \
  --rounds=100 \
  --lr=1e-3 \
  --local_iterations=30
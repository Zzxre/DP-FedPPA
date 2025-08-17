#!/bin/bash

# Set device indices, e.g., "0,1" or just "0"
device_indices=2

CUDA_VISIBLE_DEVICES=${device_indices} python3 fed_train_glue_zx.py \
  --task=sst2 \
  --algorithm=pfedlora \
  --epsilon=2.0 \
  --model=roberta-base \
  --task=sst2 \
  --num_clients=100 \
  --num_sampled_clients=10 \
  --lora_r=4 \
  --rounds=100 \
  --lr=1e-3 \
  --local_iterations=30
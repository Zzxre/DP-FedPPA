#!/bin/bash
executable=/home/zx/anaconda3/envs/fed-sb/bin/python
cd /home/zx/Desktop/codezx/fedex-lora-main

task=('sst2')
# dataset=('sst2' 'qnli' 'qqp' 'mnli')
# algorithm=('fedit' 'ffa' 'pfedlora')
algorithm=('pfedlora')
model=("roberta-base")
num_clients=(50)
num_sampled_clients=(5)
lora_r=(4)
clip_threshold=(5.0)
sigma=(1.0)
ema_alpha=(1.0)
rounds=200
epsilon=2.0

data_split=('dirichlet')
dirichlet_alpha=0.3
# lr=(1e-4 5e-4 1e-3 2e-3 5e-3 1e-2) #
lr=(1e-3) #
batch_size=(8)
local_iterations=(10) # 
local_b_iter=50
local_a_iter=10


nGpus=4
cur_gpu=0
max_pids_per_gpu=1
pids_cur_gpu=0
max_total_jobs=$((nGpus * max_pids_per_gpu))

for seed in 42 43 44; do
for ((k=0; k<${#data_split[@]}; k++)); do 
for ((m=0; m<${#algorithm[@]}; m++)); do 
for ((j=0; j<${#model[@]}; j++)); do
for ((l=0; l<${#lr[@]}; l++)); do
for ((b=0; b<${#batch_size[@]}; b++)); do
for ((s=0; s<${#local_iterations[@]}; s++)); do
for ((c=0; c<${#clip_threshold[@]}; c++)); do
for ((n=0; n<${#sigma[@]}; n++)); do
for ((e=0; e<${#ema_alpha[@]}; e++)); do
for ((t=0; t<${#task[@]}; t++)); do

# 如果任务太多，等一等
if test $total_jobs -ge $max_total_jobs; then
    wait -n  # 等待任意一个子进程结束
    total_jobs=$((total_jobs - 1))
fi

# 当前GPU任务满了，切换GPU
if test $pids_cur_gpu -ge $max_pids_per_gpu; then
    cur_gpu=$(( (cur_gpu + 1) % nGpus ))
    pids_cur_gpu=0
fi

pids_cur_gpu=$((pids_cur_gpu + 1))
total_jobs=$((total_jobs + 1))
export CUDA_VISIBLE_DEVICES=$cur_gpu

args="--data_split ${data_split[$k]} \
--algorithm ${algorithm[$m]} \
--model ${model[$j]} \
--lr ${lr[$l]} \
--batch_size ${batch_size[$b]} \
--local_iterations ${local_iterations[$s]} \
--clip_threshold ${clip_threshold[$c]} \
--sigma ${sigma[$n]} \
--rounds ${rounds} \
--task ${task[$t]} \
--num_clients ${num_clients[0]} \
--num_sampled_clients ${num_sampled_clients[0]} \
--lora_r ${lora_r[0]} \
--seed ${seed} \
--dirichlet_alpha ${dirichlet_alpha} \
--ema_alpha ${ema_alpha[$e]} \
--local_a_iter ${local_a_iter} \
--local_b_iter ${local_b_iter} \
--epsilon ${epsilon}"

echo "${executable} fed_train_glue_a_b_zx.py ${args} & "
eval "${executable} fed_train_glue_a_b_zx.py ${args} & "

done
done
done
done
done
done
done
done
done
done
done

wait
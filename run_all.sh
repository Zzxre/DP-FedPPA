#!/bin/bash
executable=/home/zx/anaconda3/envs/fed-sb/bin/python
cd /home/zx/Desktop/codezx/fedex-lora-main

task=('sst2')
# dataset=('sst2' 'qnli' 'qqp' 'mnli')
algorithm=('fedit')
# algorithm=('pfedlora')
model=("roberta-base")
num_clients=(100)
num_sampled_clients=(5)
lora_r=(8)
clip_threshold=(0.00001 0.0001 0.001 0.01 0.1 1.0 2.0 10.0)
sigma=(0.5 1.0 2.0 5.0)
rounds=300
epsilon=2.0
dirichlet_alpha=1.0



data_split=('iid')
lr=(1e-3)
batch_size=(8)
local_iterations=(30)

nGpus=4
cur_gpu=0
max_pids_per_gpu=8
pids_cur_gpu=0
max_total_jobs=$((nGpus * max_pids_per_gpu))

for seed in 42; do
for ((k=0; k<${#data_split[@]}; k++)); do 
for ((m=0; m<${#algorithm[@]}; m++)); do 
for ((j=0; j<${#model[@]}; j++)); do
for ((l=0; l<${#lr[@]}; l++)); do
for ((b=0; b<${#batch_size[@]}; b++)); do
for ((s=0; s<${#local_iterations[@]}; s++)); do
for ((c=0; c<${#clip_threshold[@]}; c++)); do
for ((n=0; n<${#sigma[@]}; n++)); do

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
--task ${task[0]} \
--num_clients ${num_clients[0]} \
--num_sampled_clients ${num_sampled_clients[0]} \
--lora_r ${lora_r[0]} \
--seed ${seed} \
--dirichlet_alpha ${dirichlet_alpha} \
--epsilon ${epsilon}"

echo "${executable} fed_train_glue_zx.py ${args} & "
eval "${executable} fed_train_glue_zx.py ${args} & "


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
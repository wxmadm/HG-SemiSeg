#!/bin/bash
now=$(date +"%Y%m%d_%H%M%S")

# 保持你的核心参数不变，仅去掉分布式相关配置
dataset=''
method='
exp=''
split=''

config=configs/${dataset}.yaml
labeled_id_path=splits/$dataset/$split/labeled.txt
unlabeled_id_path=splits/$dataset/$split/unlabeled.txt
save_path=exp/$dataset/$method/$exp/$split

# 创建保存目录
mkdir -p $save_path

# 单卡训练核心命令（去掉分布式launch，直接运行python）
python $method.py \
    --config=$config \
    --labeled-id-path $labeled_id_path \
    --unlabeled-id-path $unlabeled_id_path \
    --save-path $save_path 2>&1 | tee $save_path/$now.log
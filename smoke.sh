#!/usr/bin/env bash
# 冒烟测试（约 15-25 分钟）：用 10% 数据、3 个 epoch 跑通 基线@640 和 最重的 P2@1280，检查显存/报错/输出文件
cd "$(dirname "$0")"; source ./config.sh
export RUNS=$WORK/runs/${DS_TAG}_smoke
mkdir -p $RUNS/logs
python train_one.py --view B --model yolo11s.pt     --imgsz 640  --epochs 3 --batch $BATCH_640  --fraction 0.1 --cache False --name SMOKE_B_base_640 2>&1 | tee $RUNS/logs/SMOKE_B.log
python train_one.py --view T --model cfg/yolo11s-p2.yaml --imgsz 1280 --epochs 3 --batch $BATCH_1280 --fraction 0.1 --cache False --name SMOKE_T_p2_1280 2>&1 | tee $RUNS/logs/SMOKE_T.log
python eval_image_level.py SMOKE_B_base_640 SMOKE_T_p2_1280
python collect_metrics.py
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo "检查：$RUNS/*/results.csv、results.png、confusion_matrix.png、metrics.json 都应存在；日志里搜 'CUDA out of memory'"

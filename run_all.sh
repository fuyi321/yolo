#!/usr/bin/env bash
# 正式实验队列（顺序执行，可中断后重跑：已完成的跳过，未完成的从 last.pt 续训）
# 后台运行： nohup bash run_all.sh > /root/autodl-tmp/run_all.log 2>&1 &
cd "$(dirname "$0")"; source ./config.sh
mkdir -p $RUNS/logs
run() { echo "===== $(date '+%F %T') START $*"; python train_one.py "$@" --epochs $EPOCHS --patience $PATIENCE --workers $WORKERS 2>&1 | tee -a $RUNS/logs/$(echo "$@" | sed 's/.*--name //;s/ .*//').log; echo "===== $(date '+%F %T') END"; }
# --- 必做：三视角基线（YOLOv11s，与原 best_*.pt 同规模） ---
run --view B --model yolo11s.pt          --imgsz 640  --batch $BATCH_640  --name B_base_640
run --view F --model yolo11s.pt          --imgsz 640  --batch $BATCH_640  --name F_base_640
# --- 必做：T 面小缺陷改进 + 2x2 消融（分辨率 640/1280 × 检测头 P3-P5/P2-P5） ---
run --view T --model yolo11s.pt          --imgsz 1280 --batch $BATCH_1280 --name T_base_1280
run --view T --model cfg/yolo11s-p2.yaml --imgsz 1280 --batch $BATCH_1280 --name T_p2_1280
run --view T --model yolo11s.pt          --imgsz 640  --batch $BATCH_640  --name T_base_640
run --view T --model cfg/yolo11s-p2.yaml --imgsz 640  --batch $BATCH_640  --name T_p2_640
# --- 可选（时间/经费允许再跑）：端面 P2 改进 ---
if [ "${RUN_OPTIONAL:-0}" = "1" ]; then
run --view B --model cfg/yolo11s-p2.yaml --imgsz 640  --batch $BATCH_640  --name B_p2_640
run --view F --model cfg/yolo11s-p2.yaml --imgsz 640  --batch $BATCH_640  --name F_p2_640
fi
python eval_image_level.py
[ -d $WORK/old_weights ] && python eval_old_weights.py
python collect_metrics.py
echo "ALL DONE $(date '+%F %T')  -> $RUNS/summary.csv   记得关机！"

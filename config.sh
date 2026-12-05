# ===== 数据与路径 =====
# 正式数据：已经按芯片划分好的六类 T + B/F 打包（不要再跑 prepare_data.py）
export WORK=/root/autodl-tmp/srtp                 # 脚本与输出所在目录（数据盘）
export ZIP_DIR=/root/autodl-tmp/upload            # 上传的压缩包所在目录
export ZIP_ALL=BFT_all_classes_r4_20261205.zip    # 官方 r4 全量包
export DS_TAG=v1_final                            # 正式实验标签
export RAW=/root/autodl-tmp/raw/$DS_TAG           # 解压目标
export DS=/root/autodl-tmp/datasets/$DS_TAG       # 训练用数据集 + yaml
export RUNS=$WORK/runs/$DS_TAG                    # 训练输出
# 训练超参（P2@1280 在 RTX 4090 D 24GB 上 batch=16 会 OOM，已改为 8；T 的两组 1280 实验必须同一 batch）
export EPOCHS=150
export PATIENCE=50
export BATCH_640=16
export BATCH_1280=8
export WORKERS=8

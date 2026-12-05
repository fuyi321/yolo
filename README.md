# AutoDL 训练脚本（芯有所属 · YOLOv11 光通信芯片缺陷检测）

目录约定（AutoDL 数据盘）：
```
/root/autodl-tmp/upload/      # 上传的 BFT_all_classes_r4_20261205.zip
/root/autodl-tmp/srtp/        # 本脚本目录（= $WORK），yolo11s.pt 也放这里
/root/autodl-tmp/srtp/old_weights/best_{B,F,T}.pt   # 可选：团队原有权重，用于参考评估
/root/autodl-tmp/raw/<DS_TAG>/.../{B,F,T}          # 解压结果
/root/autodl-tmp/datasets/<DS_TAG>/chip_{B,F,T}    # 指向上面已划分数据的链接 + chip_X.yaml
/root/autodl-tmp/srtp/runs/<DS_TAG>/<实验名>/
```
步骤：
1. `bash 00_env.sh`           安装 ultralytics==8.3.200（先清代理、用清华源），下载 yolo11s.pt
2. `bash 01_data.sh`          解压官方已划分包并写 yaml（**不要**跑 prepare_data.py）
3. `bash smoke.sh`            冒烟测试（10% 数据 × 3 epoch，约 15–25 分钟）
4. `nohup bash run_all.sh > /root/autodl-tmp/run_all_${DS_TAG}.log 2>&1 &`   正式实验队列
5. `python collect_metrics.py`（run_all 结束时自动执行）→ `runs/<DS_TAG>/summary.csv, per_class.csv, image_level.csv`

正式数据：`config.sh` 里 `ZIP_ALL=BFT_all_classes_r4_20261205.zip`，`DS_TAG=v1_final`。
T 类别为 A/Z/H/B/D/M，其中 M 不计为缺陷。图级企业指标看整体 NG/OK，稀有类 AP 只记录不作为优化目标。
所有命令前先 `cd /root/autodl-tmp/srtp`。py 脚本需要环境变量，单独运行时先 `source config.sh`。

P2@1280 在 RTX 4090 D 24GB 上 `BATCH_1280=16` 会 OOM，当前默认已改为 **8**。T 面两组 1280 实验必须使用同一 batch。仓库只放脚本和通用配置，不要提交数据、权重、密码或令牌。

### OOM fallback
- Run `bash smoke.sh --t-only` to retry T without rerunning B. Record peak VRAM separately.
- The 1280 pair begins at `BATCH_1280=8` by default. When either model hits CUDA OOM, both models are retried at the next lower batch; only a complete same-batch pair reaches the canonical paths. Failed attempts and logs stay under `_attempts`; inspect each manifest for the actual batch.
- An exhausted or failed run does not prevent independent queue jobs, but the queue exits nonzero and skips the official summary. Completed, verified runs can be reused on the next invocation. Incomplete attempts are retained and restarted in fresh directories instead of implicitly resuming a different batch.
- The code does not change dataset preparation or schedule GPU work. Wait for a passing T smoke run before the formal queue.

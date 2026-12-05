#!/usr/bin/env bash
# 环境安装。不要在 pip 前 source /etc/network_turbo：学术加速代理会让 pip 连不上清华源。
set -e
cd "$(dirname "$0")"; source ./config.sh
# 清掉可能残留的代理，只用清华源装包
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
python -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
# 与项目 main_3/ultralytics 及 best_*.pt 保存时的版本一致：8.3.200
python -m pip install "ultralytics==8.3.200" pandas -i https://pypi.tuna.tsinghua.edu.cn/simple
python - <<'PY'
import sys, torch, ultralytics
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda,
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("ultralytics", ultralytics.__version__)
PY
nvidia-smi
mkdir -p "$WORK"
# 预下载 yolo11s.pt。GitHub 走不通时再开学术加速单独试一次，失败则需手动上传到 $WORK/
if [ ! -f "$WORK/yolo11s.pt" ]; then
  if wget -q -O "$WORK/yolo11s.pt" https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt; then
    :
  else
    rm -f "$WORK/yolo11s.pt"
    if [ -f /etc/network_turbo ]; then
      # shellcheck disable=SC1091
      source /etc/network_turbo 2>/dev/null || true
      wget -q -O "$WORK/yolo11s.pt" https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt || rm -f "$WORK/yolo11s.pt"
      unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    fi
  fi
fi
if [ -f "$WORK/yolo11s.pt" ]; then
  ls -la "$WORK/yolo11s.pt"
else
  echo "!! yolo11s.pt 下载失败，请手动上传到 $WORK/yolo11s.pt"
fi

#!/usr/bin/env bash
# 解压官方已划分数据包，生成 chip_{B,F,T}.yaml。不要调用 prepare_data.py（那份脚本会按旧五类 T 重新划分）。
set -e
cd "$(dirname "$0")"; source ./config.sh
mkdir -p "$RAW" "$DS"

Z="$ZIP_DIR/$ZIP_ALL"
[ -f "$Z" ] || { echo "!! 找不到 $Z"; exit 1; }
echo "unzip $Z -> $RAW"
unzip -q -o "$Z" -d "$RAW"

# 兼容多一层目录：.../BFT_all_classes_r4_.../BFT_all_classes_r4_.../{B,F,T}
inner=""
if [ -d "$RAW/B" ] && [ -d "$RAW/T" ]; then
  inner="$RAW"
else
  inner=$(find "$RAW" -type d -name T -path '*/T' | while read -r d; do
    p=$(dirname "$d")
    [ -d "$p/B" ] && [ -d "$p/F" ] && { echo "$p"; break; }
  done)
fi
[ -n "$inner" ] && [ -d "$inner/T" ] || { echo "!! 解压后找不到 B/F/T 目录"; find "$RAW" -maxdepth 3 -type d; exit 1; }
echo "package root: $inner"

# T 六类（D 为原 W/K 合并）；B/F 与原来一致。yaml 优先用包内 data.yaml 的 names。
python - <<PY
import os, shutil, re
inner = os.environ.get("INNER") or r"$inner"
ds = os.environ["DS"]
os.makedirs(ds, exist_ok=True)
fallback = {
    "B": ["Hou+", "Hou-", "H+", "H-"],
    "F": ["Qian+", "Qian-", "Q+", "Q-"],
    "T": ["A", "Z", "H", "B", "D", "M"],
}
for v in "BFT":
    src = os.path.join(inner, v)
    dst = os.path.join(ds, f"chip_{v}")
    if not os.path.isdir(os.path.join(src, "images", "train")):
        raise SystemExit(f"!! {src}/images/train 不存在，这个包可能不是已划分版本")
    if os.path.islink(dst) or os.path.isdir(dst):
        if os.path.islink(dst):
            os.unlink(dst)
        else:
            shutil.rmtree(dst)
    # 同一块盘用符号链接，省空间、避免再拷一份
    os.symlink(os.path.abspath(src), dst)
    names = fallback[v]
    ypath = os.path.join(src, "data.yaml")
    if os.path.isfile(ypath):
        try:
            text = open(ypath, encoding="utf-8").read()
            parsed = []
            m = re.search(r"names:\s*\[([^\]]+)\]", text)
            if m:
                parsed = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
            else:
                items = re.findall(r"^\s*(\d+)\s*:\s*['\"]?([^'\"\n#]+)", text, re.M)
                if items:
                    parsed = [b.strip() for _, b in sorted((int(a), b) for a, b in items)]
            if parsed:
                names = parsed
        except Exception as e:
            print("warn: 读", ypath, e, "用内置 names")
    out = os.path.join(ds, f"chip_{v}.yaml")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for i, n in enumerate(names):
            fh.write(f"  {i}: '{n}'\n")
    # 简单核对数量
    def nfiles(p):
        return sum(len(files) for _, _, files in os.walk(p)) if os.path.isdir(p) else 0
    print(v, "yaml", out, "names", names,
          "train/val/test images",
          nfiles(os.path.join(dst, "images", "train")),
          nfiles(os.path.join(dst, "images", "val")),
          nfiles(os.path.join(dst, "images", "test")))
print("ready", ds)
PY

# 解压成功后删 zip，50GB 数据盘不够同时留 7GB 压缩包和展开后的数据
echo "remove $Z to free disk"
rm -f "$Z"
df -h /root/autodl-tmp
ls -la "$DS"
echo "01_data done  (did NOT re-split; DS_TAG=$DS_TAG)"

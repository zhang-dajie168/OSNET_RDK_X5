#!/usr/bin/env bash
set -e -v

cd $(dirname $0) || exit

# 原始图像目录
SRC_DIR="./reid_image"
# 处理后的校准数据目录
DST_DIR="./reid_image_correct"

python3 data_preprocess.py \
  --src_dir "${SRC_DIR}" \
  --dst_dir "${DST_DIR}" \
  --width 128 \
  --height 256

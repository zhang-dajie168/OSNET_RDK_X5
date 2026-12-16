#!/usr/bin/env bash
set -ex
cd $(dirname $0) || exit

hb_mapper checker --model-type onnx \
                  --model osnet_x1_0_128x256.onnx \
                  --march bayes-e

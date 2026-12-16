import torch
import torch.nn as nn
import os
from collections import OrderedDict
import argparse

# 导入 OSNet 各规格模型定义
from OSNet import (
    osnet_x0_25,
    osnet_x0_5,
    osnet_x0_75,
    osnet_x1_0,
    osnet_ibn_x1_0,
)

MODEL_MAP = {
    'x0_25': osnet_x0_25,
    'x0_5': osnet_x0_5,
    'x0_75': osnet_x0_75,
    'x1_0': osnet_x1_0,
    'ibn_x1_0': osnet_ibn_x1_0,
}


def load_pretrained_weights(model, weight_path):
    """
    加载预训练权重（支持 state_dict 或包含 state_dict 的 checkpoint）
    不匹配的层会被丢弃并打印
    """
    checkpoint = torch.load(weight_path, map_location='cpu')

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    model_dict = model.state_dict()
    new_state_dict = OrderedDict()
    matched_layers, discarded_layers = [], []

    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]  # 移除 module. 前缀

        if k in model_dict and model_dict[k].size() == v.size():
            new_state_dict[k] = v
            matched_layers.append(k)
        else:
            discarded_layers.append(k)

    model_dict.update(new_state_dict)
    model.load_state_dict(model_dict)

    if len(matched_layers) == 0:
        print(f'警告: 无法加载预训练权重 "{weight_path}"，可能 arch 与权重不匹配')
    else:
        print(f'成功从 "{weight_path}" 加载预训练权重，匹配 {len(matched_layers)} 层')
        if len(discarded_layers) > 0:
            print(f'** 以下层因不匹配的键或层大小而被丢弃（共 {len(discarded_layers)} 层）:')
            for k in discarded_layers:
                print(f'   - {k}')


def convert_osnet_to_onnx(model_path, output_path, arch='x1_0',
                          batch_size=1, input_size=(128, 256)):
    """
    将 OSNet 模型转换为 ONNX 格式

    参数:
        model_path: .pth 模型文件路径
        output_path: 输出 ONNX 文件路径
        arch: 模型规格，可选 x0_25 / x0_5 / x0_75 / x1_0 / ibn_x1_0
        batch_size: 固定 batch 大小
        input_size: 输入图像尺寸 (width, height)
    """
    if arch not in MODEL_MAP:
        raise ValueError(f"不支持的 arch: {arch}，可选: {list(MODEL_MAP.keys())}")

    print(f"使用模型规格: {arch}")
    print(f"输入尺寸: {batch_size} x 3 x {input_size[1]} x {input_size[0]} (NCHW)")

    # 创建模型实例（num_classes 不影响 eval 下的特征输出）
    model = MODEL_MAP[arch](num_classes=1, pretrained=False)

    # 加载权重
    load_pretrained_weights(model, model_path)

    # 评估模式
    model.eval()

    # 创建示例输入
    height, width = input_size[1], input_size[0]
    dummy_input = torch.randn(batch_size, 3, height, width)

    # 导出 ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=None,   # 固定 batch 和尺寸
        verbose=False
    )

    print(f"模型已成功导出到: {output_path}")

    # 验证 ONNX 模型
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX 模型验证成功!")
        # 打印输入输出形状，便于核对
        for inp in onnx_model.graph.input:
            dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            print(f"  ONNX 输入 '{inp.name}' 形状: {dims}")
        for out in onnx_model.graph.output:
            dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
            print(f"  ONNX 输出 '{out.name}' 形状: {dims}")
    except ImportError:
        print("ONNX 包未安装，跳过模型验证")
    except Exception as e:
        print(f"ONNX 模型验证失败: {e}")


def main():
    parser = argparse.ArgumentParser(description='将 OSNet 模型从 .pth 转换为 ONNX 格式')
    parser.add_argument('--arch', type=str, default='x1_0',
                        choices=list(MODEL_MAP.keys()),
                        help='OSNet 规格: x0_25 / x0_5 / x0_75 / x1_0 / ibn_x1_0')
    parser.add_argument('--model_path', type=str, required=True,
                        help='输入 .pth 模型文件路径')
    parser.add_argument('--output_path', type=str, default='osnet_128x256.onnx',
                        help='输出 ONNX 文件路径')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='固定 batch 大小')
    parser.add_argument('--width', type=int, default=128,
                        help='输入图像宽度')
    parser.add_argument('--height', type=int, default=256,
                        help='输入图像高度')

    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print(f"错误: 模型文件 '{args.model_path}' 不存在")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)

    convert_osnet_to_onnx(
        model_path=args.model_path,
        output_path=args.output_path,
        arch=args.arch,
        batch_size=args.batch_size,
        input_size=(args.width, args.height)
    )


if __name__ == "__main__":
    main()
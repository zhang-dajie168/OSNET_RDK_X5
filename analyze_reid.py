import cv2
import numpy as np
import os
import time
import glob
from osnet_rdk_x5_inference import OSNetRDKX5Inference

def analyze_reid_folder(folder_path, bin_model_path):
    print(f"开始分析文件夹: {folder_path}")
    
    # 1. 获取所有图片路径（支持 jpg, png）
    image_paths = sorted(glob.glob(os.path.join(folder_path, '*.jpg')) + 
                         glob.glob(os.path.join(folder_path, '*.png')))
    
    if len(image_paths) < 2:
        print("图片数量少于2张，无法进行两两匹配。")
        return

    print(f"共找到 {len(image_paths)} 张图片。")

    # 2. 初始化模型
    print("正在加载 OSNet 模型...")
    rdk_inference = OSNetRDKX5Inference(bin_model_path=bin_model_path, input_size=(64, 128))

    # 3. 提取所有图片的特征
    features_list = []
    valid_paths = []
    print("开始提取特征...")
    
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"警告: 无法读取图片 {path}，跳过。")
            continue
        
        try:
            # 注意：这里调用的是 test 脚本里的 extract_features
            # 它是直接将整个图片 resize 后送入模型，和你的测试逻辑一致
            feat = rdk_inference.extract_features(img)
            features_list.append(feat)
            valid_paths.append(os.path.basename(path))
        except Exception as e:
            print(f"提取特征失败 {path}: {e}")

    if len(features_list) < 2:
        print("有效特征数量少于2个，终止分析。")
        return

    features_array = np.array(features_list)
    n = len(features_array)

    # 4. 计算两两相似度矩阵
    print("正在计算相似度矩阵...")
    sim_matrix = rdk_inference.compute_similarity(features_array, features_array)

    # 5. 提取上三角矩阵（不包含对角线，即排除自己和自己比）
    upper_tri_indices = np.triu_indices(n, k=1)
    all_sims = sim_matrix[upper_tri_indices]

    # 6. 统计分析
    mean_sim = np.mean(all_sims)
    max_sim = np.max(all_sims)
    min_sim = np.min(all_sims)
    std_sim = np.std(all_sims)
    
    # 找出最相似和最不相似的对
    max_idx = np.argmax(all_sims)
    min_idx = np.argmin(all_sims)
    
    # 恢复二维索引
    row_max, col_max = upper_tri_indices[0][max_idx], upper_tri_indices[1][max_idx]
    row_min, col_min = upper_tri_indices[0][min_idx], upper_tri_indices[1][min_idx]

    # 7. 构建输出结果字符串
    output_lines = []
    output_lines.append(f"===== ReID 数据分析报告 =====")
    output_lines.append(f"数据文件夹: {folder_path}")
    output_lines.append(f"有效图片数量: {n}")
    output_lines.append(f"匹配对总数: {len(all_sims)}")
    output_lines.append(f"----------------------------------------")
    output_lines.append(f"平均相似度 (Mean):   {mean_sim:.4f}")
    output_lines.append(f"最高相似度 (Max):    {max_sim:.4f}  --> {valid_paths[row_max]} 和 {valid_paths[col_max]}")
    output_lines.append(f"最低相似度 (Min):    {min_sim:.4f}  --> {valid_paths[row_min]} 和 {valid_paths[col_min]}")
    output_lines.append(f"相似度标准差 (Std):  {std_sim:.4f}")
    output_lines.append(f"----------------------------------------")
    
    # 统计分布
    bins = [(0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    output_lines.append("【相似度分布统计】")
    for low, high in bins:
        count = np.sum((all_sims >= low) & (all_sims < high))
        percentage = (count / len(all_sims)) * 100
        output_lines.append(f"  {low:.1f} - {high:.1f}: {count:4d} 对 ({percentage:5.1f}%)")
        
    output_lines.append(f"----------------------------------------")

    # 打印每对的具体分数（如果图片很多，只打印部分或者写入文件）
    output_lines.append("【详细匹配列表】")
    for i in range(n):
        for j in range(i+1, n):
            sim = sim_matrix[i, j]
            # 这里简单格式化一下，如果是分析大样本，建议别打印到终端，直接看文件
            output_lines.append(f"  {valid_paths[i]:<25} vs {valid_paths[j]:<25} : {sim:.4f}")

    # 8. 输出到控制台和文件
    report_str = "\n".join(output_lines)
    
    # 终端打印（如果很长，终端可能刷屏，建议看文件）
    print("\n" + report_str[:1500] + "\n...(完整报告请查看 analysis_result.txt)" if len(report_str) > 1500 else "\n" + report_str)
    
    output_file = os.path.join(folder_path, "analysis_result.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_str)
        
    print(f"\n完整报告已保存至: {output_file}")
    
    # 9. 打印性能统计
    stats = rdk_inference.get_performance_stats()
    print(f"\n性能统计:")
    print(f"平均预处理时间: {stats['avg_preprocess_time']:.2f}ms")
    print(f"平均推理时间: {stats['avg_inference_time']:.2f}ms")
    print(f"总处理次数: {stats['total_process_count']}")

if __name__ == "__main__":
    # 替换为你实际的文件夹路径和 bin 模型路径
    FOLDER_PATH = "./id_0273"
    BIN_MODEL_PATH = "osnet_64x128_nv12.bin"
    
    analyze_reid_folder(FOLDER_PATH, BIN_MODEL_PATH)

import cv2
import numpy as np
import os
import glob
from osnet_rdk_x5_inference import OSNetRDKX5Inference
from itertools import combinations

def analyze_cross_reid(base_dir, bin_model_path, target_ids):
    print(f"开始分析根目录: {base_dir}")
    
    # 初始化模型
    print("正在加载 OSNet 模型...")
    rdk_inference = OSNetRDKX5Inference(bin_model_path=bin_model_path, input_size=(64, 128))

    # 存储每个ID的特征和文件名
    # 结构: { 'id_001': {'features': [...], 'names': [...]}, ... }
    data_store = {}

    # ================= 1. 提取所有特征 =================
    for tid in target_ids:
        folder_path = os.path.join(base_dir, tid)
        if not os.path.exists(folder_path):
            print(f"警告: 文件夹 {folder_path} 不存在，跳过。")
            continue

        # 获取图片路径
        image_paths = sorted(glob.glob(os.path.join(folder_path, '*.jpg')) + 
                             glob.glob(os.path.join(folder_path, '*.png')))
        
        if len(image_paths) == 0:
            print(f"警告: 文件夹 {folder_path} 中没有图片。")
            continue

        print(f"正在提取 {tid} 的特征 (共 {len(image_paths)} 张)...")
        features_list = []
        valid_paths = []

        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            try:
                feat = rdk_inference.extract_features(img)
                features_list.append(feat)
                valid_paths.append(os.path.basename(path))
            except Exception as e:
                print(f"提取特征失败 {path}: {e}")

        if len(features_list) > 0:
            data_store[tid] = {
                'features': np.array(features_list),
                'names': valid_paths
            }

    if not data_store:
        print("没有提取到任何有效特征，结束。")
        return

    # ================= 2. 开始交叉匹配分析 =================
    output_lines = []
    output_lines.append("=" * 60)
    output_lines.append("【多目标 ReID 交叉匹配分析报告】")
    output_lines.append("=" * 60)

    intra_sims_summary = {} # 记录每个ID的类内平均相似度
    inter_sims_all = []     # 记录所有类间匹配的分数
    inter_sims_summary = {} # 记录ID两两之间的平均相似度

    # 2.1 计算类内相似度 (Intra-class)
    output_lines.append("\n>>> 1. 类内相似度 (同一个人的特征稳定性)")
    for tid, data in data_store.items():
        feats = data['features']
        n = len(feats)
        if n < 2:
            output_lines.append(f"  [{tid}] 只有 {n} 张图，无法计算类内相似度。")
            continue
        
        sim_matrix = rdk_inference.compute_similarity(feats, feats)
        upper_tri = sim_matrix[np.triu_indices(n, k=1)]
        
        mean_sim = np.mean(upper_tri)
        min_sim = np.min(upper_tri)
        intra_sims_summary[tid] = mean_sim
        
        output_lines.append(f"  [{tid}] 图片数: {n:<3} | 平均相似度: {mean_sim:.4f} | 最低相似度: {min_sim:.4f}")

    # 2.2 计算类间相似度 (Inter-class)
    output_lines.append("\n>>> 2. 类间相似度 (不同人之间的区分度)")
    
    # 获取所有 ID 的两两组合
    id_combinations = list(combinations(data_store.keys(), 2))
    
    for id_a, id_b in id_combinations:
        feats_a = data_store[id_a]['features']
        feats_b = data_store[id_b]['features']
        
        # 计算 A 组和 B 组所有图片两两之间的相似度矩阵
        sim_matrix = rdk_inference.compute_similarity(feats_a, feats_b)
        
        # 展平矩阵得到所有交叉匹配的分数
        flat_sims = sim_matrix.flatten()
        inter_sims_all.extend(flat_sims)
        
        mean_sim = np.mean(flat_sims)
        max_sim = np.max(flat_sims)
        inter_sims_summary[f"{id_a}-{id_b}"] = mean_sim
        
        # 找出最像的一张图
        max_idx = np.argmax(flat_sims)
        row_idx = max_idx // len(feats_b)
        col_idx = max_idx % len(feats_b)
        name_a = data_store[id_a]['names'][row_idx]
        name_b = data_store[id_b]['names'][col_idx]
        
        output_lines.append(f"  [{id_a} vs {id_b}] 平均相似度: {mean_sim:.4f} | 最高相似度: {max_sim:.4f}")
        output_lines.append(f"      └─ 最像的一对: {name_a} <--> {name_b}")

    # ================= 3. 综合统计分析 =================
    if not inter_sims_all:
        output_lines.append("\n没有足够的交叉数据进行分析。")
    else:
        inter_sims_all = np.array(inter_sims_all)
        
        output_lines.append("\n>>> 3. 综合统计汇总")
        if intra_sims_summary:
            overall_intra_mean = np.mean(list(intra_sims_summary.values()))
            output_lines.append(f"  ★ 总体类内平均相似度 (真实匹配均值): {overall_intra_mean:.4f}")
        else:
            overall_intra_mean = 0
            
        overall_inter_mean = np.mean(inter_sims_all)
        overall_inter_max = np.max(inter_sims_all)
        output_lines.append(f"  ★ 总体类间平均相似度 (错误匹配均值): {overall_inter_mean:.4f}")
        output_lines.append(f"  ★ 总体类间最高相似度 (最易混淆上限): {overall_inter_max:.4f}")
        
        # 算一下区分度 Margin
        if overall_intra_mean > 0:
            margin = overall_intra_mean - overall_inter_mean
            output_lines.append(f"  ★ 特征区分度 Margin (类内 - 类间): {margin:.4f} (越大越好，建议 > 0.15)")

        # 类间相似度分布
        output_lines.append("\n  【类间相似度分布】(用于设定防误识别阈值)")
        bins = [(0.0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]
        for low, high in bins:
            count = np.sum((inter_sims_all >= low) & (inter_sims_all < high))
            percentage = (count / len(inter_sims_all)) * 100
            output_lines.append(f"    {low:.1f} - {high:.1f}: {percentage:5.1f}%")
            
        # 推荐阈值
        # 经验上，推荐阈值 = 类间最高分 + (类内平均分 - 类间最高分) * 0.3，或者直接定在 类间均值+2倍标准差
        # 这里给一个基于数据的建议：
        suggest_thresh = max(overall_inter_mean + np.std(inter_sims_all)*2, overall_inter_max + 0.02)
        output_lines.append(f"\n  💡 建议的 ReID 最小匹配阈值: 约 {suggest_thresh:.2f}")

    # ================= 4. 输出报告 =================
    report_str = "\n".join(output_lines)
    print("\n" + report_str)
    
    output_file = os.path.join(base_dir, "cross_analysis_report.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_str)
        
    print(f"\n完整报告已保存至: {output_file}")

if __name__ == "__main__":
    # 替换为你的实际路径
    BASE_DIR = "id_data"  # 如果 id_001 等文件夹在当前目录下
    BIN_MODEL_PATH = "osnet_64x128_nv12.bin"
    
    # 填入你所有的文件夹名称
    TARGET_IDS = [f"id_000{i}" for i in range(1, 8)] # 生成 id_001 到 id_007
    
    analyze_cross_reid(BASE_DIR, BIN_MODEL_PATH, TARGET_IDS)

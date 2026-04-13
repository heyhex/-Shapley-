import pandas as pd
import numpy as np
import os
import csv
from typing import Dict, List, Tuple, Optional

def analyze_shap_csv(csv_path: str, top_n: int = 200) -> Tuple[Dict, Dict]:
    """
    分析CSV格式的SHAP值文件
    CSV格式：sample_id, true_label, 0, 1, 2, ... (特征索引作为列名)
    """
    print(f"分析SHAP CSV文件: {os.path.basename(csv_path)}")
    
    try:
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        print(f"CSV文件形状: {df.shape}")
        print(f"前几列: {list(df.columns[:10])}")
    except Exception as e:
        print(f"读取CSV文件时出错: {e}")
        return {}, {}
    
    feature_columns = [col for col in df.columns if col not in ['sample_id', 'true_label']]
    feature_columns = [col for col in feature_columns if col.isdigit()]
    
    print(f"特征列数量: {len(feature_columns)}")
    print(f"样本数量: {len(df)}")
    
    shap_matrix = df[feature_columns].values.astype(float)
    sample_ids = df['sample_id'].values
    true_labels = df['true_label'].values
    
    print(f"SHAP矩阵形状: {shap_matrix.shape}")
    print(f"SHAP值范围: [{shap_matrix.min():.6f}, {shap_matrix.max():.6f}]")
    
    results = {}
    feature_importance_stats = {
        'most_important': {},  # 最重要的特征（按绝对值）
        'positive_impact': {}, # 正向影响最大的特征
        'negative_impact': {}  # 负向影响最大的特征
    }
    
    for idx, sample_id in enumerate(sample_ids):
        shap_values = shap_matrix[idx]
        true_label = true_labels[idx]
        
        # 计算特征重要性（绝对值）
        abs_shap = np.abs(shap_values)
        
        top_important_idx = np.argsort(abs_shap)[-top_n:][::-1]  # 降序
        
        positive_idx = np.argsort(shap_values)[-top_n//2:][::-1]
        negative_idx = np.argsort(shap_values)[:top_n//2]
        
        results[sample_id] = {
            'true_label': true_label,
            'shap_values': shap_values,
            'top_important_features': top_important_idx,
            'top_important_values': abs_shap[top_important_idx],
            'positive_impact_features': positive_idx,
            'positive_impact_values': shap_values[positive_idx],
            'negative_impact_features': negative_idx,
            'negative_impact_values': shap_values[negative_idx],
            'shap_sum': np.sum(shap_values),
            'shap_mean': np.mean(shap_values),
            'shap_std': np.std(shap_values)
        }
        
        for feature_idx in top_important_idx:
            if feature_idx not in feature_importance_stats['most_important']:
                feature_importance_stats['most_important'][feature_idx] = 0
            feature_importance_stats['most_important'][feature_idx] += 1
        
        for feature_idx in positive_idx:
            if feature_idx not in feature_importance_stats['positive_impact']:
                feature_importance_stats['positive_impact'][feature_idx] = 0
            feature_importance_stats['positive_impact'][feature_idx] += 1
            
        for feature_idx in negative_idx:
            if feature_idx not in feature_importance_stats['negative_impact']:
                feature_importance_stats['negative_impact'][feature_idx] = 0
            feature_importance_stats['negative_impact'][feature_idx] += 1
    
    file_prefix = os.path.splitext(os.path.basename(csv_path))[0]
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 保存样本详细分析
    save_sample_analysis(results, file_prefix, output_dir)
    
    # 2. 保存特征重要性统计
    save_feature_importance_stats(feature_importance_stats, file_prefix, output_dir)
    
    # 3. 保存汇总统计
    save_summary_stats(results, file_prefix, output_dir)
    
    return results, feature_importance_stats

def save_sample_analysis(results: Dict, file_prefix: str, output_dir: str) -> None:
    """保存每个样本的详细分析"""
    detail_rows = []
    
    for sample_id, data in results.items():
        detail_rows.append({
            'sample_id': sample_id,
            'true_label': data['true_label'],
            'shap_sum': data['shap_sum'],
            'shap_mean': data['shap_mean'],
            'shap_std': data['shap_std'],
            'top_10_important_features': ','.join(map(str, data['top_important_features'][:10])),
            'top_10_important_values': ','.join([f"{v:.6f}" for v in data['top_important_values'][:10]]),
            'top_5_positive_features': ','.join(map(str, data['positive_impact_features'][:5])),
            'top_5_positive_values': ','.join([f"{v:.6f}" for v in data['positive_impact_values'][:5]]),
            'top_5_negative_features': ','.join(map(str, data['negative_impact_features'][:5])),
            'top_5_negative_values': ','.join([f"{v:.6f}" for v in data['negative_impact_values'][:5]])
        })
    
    detail_df = pd.DataFrame(detail_rows)
    detail_path = os.path.join(output_dir, f"{file_prefix}_sample_analysis.csv")
    detail_df.to_csv(detail_path, index=False, encoding='utf-8-sig')
    print(f"样本详细分析已保存到: {detail_path}")

def save_feature_importance_stats(stats: Dict, file_prefix: str, output_dir: str) -> None:
    """保存特征重要性统计"""
    importance_rows = []
    
    for stat_type, feature_stats in stats.items():
        # 按频率排序，取前50个
        sorted_features = sorted(feature_stats.items(), key=lambda x: x[1], reverse=True)[:50]
        
        for feature_idx, frequency in sorted_features:
            importance_rows.append({
                'importance_type': stat_type,
                'feature_index': feature_idx,
                'frequency': frequency,
            })
    
    importance_df = pd.DataFrame(importance_rows)
    importance_path = os.path.join(output_dir, f"{file_prefix}_feature_importance.csv")
    importance_df.to_csv(importance_path, index=False, encoding='utf-8-sig')
    print(f"特征重要性统计已保存到: {importance_path}")

def save_summary_stats(results: Dict, file_prefix: str, output_dir: str) -> None:
    """保存汇总统计信息"""
    all_shap_sums = [data['shap_sum'] for data in results.values()]
    all_shap_means = [data['shap_mean'] for data in results.values()]
    all_shap_stds = [data['shap_std'] for data in results.values()]
    
    benign_samples = [data for data in results.values() if data['true_label'] == 'benign']
    malicious_samples = [data for data in results.values() if data['true_label'] == 'malicious']
    
    summary_data = {
        'metric': [
            'total_samples', 'benign_samples', 'malicious_samples',
            'overall_shap_sum_mean', 'overall_shap_sum_std',
            'overall_shap_mean_mean', 'overall_shap_mean_std',
            'benign_shap_sum_mean', 'benign_shap_sum_std',
            'malicious_shap_sum_mean', 'malicious_shap_sum_std'
        ],
        'value': [
            len(results),
            len(benign_samples),
            len(malicious_samples),
            np.mean(all_shap_sums),
            np.std(all_shap_sums),
            np.mean(all_shap_means),
            np.std(all_shap_means),
            np.mean([s['shap_sum'] for s in benign_samples]) if benign_samples else 0,
            np.std([s['shap_sum'] for s in benign_samples]) if benign_samples else 0,
            np.mean([s['shap_sum'] for s in malicious_samples]) if malicious_samples else 0,
            np.std([s['shap_sum'] for s in malicious_samples]) if malicious_samples else 0
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(output_dir, f"{file_prefix}_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print(f"汇总统计已保存到: {summary_path}")

def analyze_multiple_months(shap_dir: str, dataset_name: str) -> None:
    """分析多个月份的SHAP值CSV文件"""
    shap_files = []
    for filename in os.listdir(shap_dir):
        if filename.startswith(f"{dataset_name}_shap_") and filename.endswith('.csv'):
            shap_files.append(filename)
    
    shap_files.sort()
    print(f"找到 {len(shap_files)} 个SHAP值文件")
    
    all_results = {}
    
    for filename in shap_files:
        file_path = os.path.join(shap_dir, filename)
        print(f"\n处理文件: {filename}")
        
        try:
            results, feature_stats = analyze_shap_csv(file_path)
            
            month = filename.replace(f"{dataset_name}_shap_", "").replace(".csv", "")
            all_results[month] = {
                'results': results,
                'feature_stats': feature_stats
            }
            
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")
    
    print(f"\n总共成功处理了 {len(all_results)} 个月份的数据")
    return all_results

def main():
    """主函数"""
    csv_path = "misclassification_analysis/shap/cnn_gen_apigraph_drebin_shap_2013-01.csv"
    if os.path.exists(csv_path):
        results, feature_stats = analyze_shap_csv(csv_path)
        
        print(f"\n基本统计信息:")
        print(f"样本数量: {len(results)}")
        print(f"最重要特征的前10个: {sorted(feature_stats['most_important'].items(), key=lambda x: x[1], reverse=True)[:10]}")
    
    shap_dir = "misclassification_analysis/shap"
    dataset_name = "cnn_gen_apigraph_drebin"
    
    if os.path.exists(shap_dir):
        all_results = analyze_multiple_months(shap_dir, dataset_name)

if __name__ == "__main__":
    main()
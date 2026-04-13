import os
import numpy as np
import torch
import shap
import matplotlib.pyplot as plt
import random
from data import reshape_1d_to_2d
from models import Net
from typing import Optional
import logging

def create_shap_plots(model: torch.nn.Module, background: torch.Tensor, test_images: torch.Tensor, mode: str, name: str, logger: Optional[logging.Logger] = None) -> None:
    explainer = shap.DeepExplainer(model, background)
    shap_values = np.asarray(explainer.shap_values(test_images, check_additivity=False))

    if logger:
        logger.info(f"Original shap_values shape: {shap_values.shape}")
    
    test_images_cpu = test_images.to(torch.device('cpu'))
    os.makedirs(f'api_figs/{name}', exist_ok=True)

    plt.ioff()
    if mode in ['al_entropy', 'total_entropy', 'ep_entropy']:
        # 维度转换：[B, C, H, W] -> [B, H, W, C]
        shap_values = shap_values.squeeze(-1)
        shap_entropy_numpy = shap_values.transpose(0, 2, 3, 1)
        test_entropy_numpy = test_images_cpu.numpy().transpose(0, 2, 3, 1)
        shap.image_plot(shap_entropy_numpy, -test_entropy_numpy, show=False)
        fig = plt.gcf()
        
        plt.suptitle(f'SHAP Values Visualization - cnn_{mode} mode', fontsize=14)

        plt.figtext(0.5, 0.15, f'dataset: {name}', fontsize=9, ha='center')
        
        if logger:
            logger.info(f"Saving SHAP plot for {mode} mode at api_figs/cnn_{name}/cnn_{mode}.png")
        
        fig.savefig(f"api_figs/{name}/cnn_{mode}.png", bbox_inches='tight', dpi=400)
        plt.close(fig)
    
    elif mode in ['mean', 'point']:
        # shap_values是一个包含两个类别SHAP值的列表
        shap_values = np.asarray(explainer.shap_values(test_images))
        shap_numpy = [s.transpose(0, 2, 3, 1) for s in shap_values]
        test_numpy = test_images_cpu.numpy().transpose(0, 2, 3, 1)
        shap.image_plot(shap_numpy, -test_numpy, show=False)
        fig = plt.gcf()

        plt.suptitle(f'SHAP Values Visualization - cnn_{mode} mode', fontsize=14, y=0.95) 
        plt.figtext(0.23, 0.90, 'Image', fontsize=10, ha='center')
        plt.figtext(0.51, 0.90, 'Benign Shap Value', fontsize=10, ha='center')
        plt.figtext(0.78, 0.90, 'Mal SHap Value', fontsize=10, ha='center')
        
        plt.figtext(0.5, 0.15, 
                   f'dataset: {name}', 
                   fontsize=9, ha='center')
        
        fig.savefig(f"api_figs/{name}/cnn_{mode}.png", 
                   bbox_inches='tight', 
                   dpi=400)
        
        if logger:
            logger.info(f"Saving SHAP plot for {mode} mode at api_figs/cnn_{name}/{mode}.png")
        
        plt.close(fig)
    
    plt.ion()

def save_shap_values(name: str, x_selected: np.ndarray, y_selected: np.ndarray, device: torch.device, data_dir: str, logger: Optional[logging.Logger] = None) -> None:
    os.makedirs(f"shap_values", exist_ok=True)
    
    x_processed, h, w = reshape_1d_to_2d(x_selected)
    x_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(device)
    y_tensor = torch.LongTensor(y_selected)
    
    # 因为分布不均匀，所以从数据集中分层抽样
    benign_indices = [i for i, label in enumerate(y_tensor) if label == 0]
    malicious_indices = [i for i, label in enumerate(y_tensor) if label == 1]
    benign_sample = random.sample(benign_indices, min(50, len(benign_indices)))
    malicious_sample = random.sample(malicious_indices, min(50, len(malicious_indices)))
    background = x_tensor[benign_sample + malicious_sample]
    
    entropy_types = ['total_entropy', 'al_entropy', 'ep_entropy']
    all_shap_values = {}
    
    for entropy_type in entropy_types:
        print(f"计算 {entropy_type} 的SHAP值...")
        if logger:
            logger.info(f"计算 {entropy_type} 的SHAP值...")

        torch.cuda.empty_cache()
        model = Net(forward_passes=50, mode=entropy_type, input_size=(h, w)).to(device)
        model.load_state_dict(torch.load(f"models/{data_dir}_merged_dataset.pth"))
        model.eval()
        explainer = shap.DeepExplainer(model, background)
        
        batch_size = 10
        num_samples = len(x_tensor)
        all_values = []
        for i in range(0, num_samples, batch_size):
            end_idx = min(i + batch_size, num_samples)
            batch_values = explainer.shap_values(x_tensor[i:end_idx], check_additivity=False)
            all_values.append(batch_values)
            
        combined_values = np.concatenate(all_values, axis=0)
        all_shap_values[entropy_type] = combined_values
    
    # 保存三种熵的SHAP值和标签
    print("正在保存SHAP值数据...")
    if logger:
        logger.info("正在保存SHAP值数据...")
        
    combined_data = []
    for i in range(len(x_selected)):
        for entropy_type in entropy_types:
            combined_data.append({
                'sample_idx': i,
                'entropy_type': entropy_type,
                'shap_values': all_shap_values[entropy_type][i],
            })
    
    np.savez(f"shap_values/{name}_shap_values.npz", 
            combined_data=combined_data,
            original_data=x_selected,
            labels=y_selected)
    print(f"所有SHAP值和标签已保存到 shap_values/{name}_shap_values.npz")
    if logger:
        logger.info(f"所有SHAP值和标签已保存到 shap_values/{name}_shap_values.npz") 
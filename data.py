import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

def build_family_full(y_binary: np.ndarray,
                      y_mal_family: np.ndarray | None,
                      benign_label: str = 'benign',
                      unknown_label: str = 'unknown') -> np.ndarray:
    """
    将恶意样本的家族标签扩展到与所有样本等长的数组：
    - 正类位置填 y_mal_family
    - 负类位置填 benign_label
    - 若 y_mal_family 缺失或长度不匹配，则尽量对齐，否则填 unknown
    """
    fam_full = np.array([benign_label] * len(y_binary))
    if y_mal_family is None:
        return np.array([unknown_label] * len(y_binary))
    pos_idx = np.where(y_binary == 1)[0]
    if len(pos_idx) == len(y_mal_family):
        fam_full[pos_idx] = np.asarray(y_mal_family)
    else:
        fam_full = np.array([unknown_label] * len(y_binary))
        n = min(len(pos_idx), len(y_mal_family))
        if n > 0:
            fam_full[pos_idx[:n]] = np.asarray(y_mal_family)[:n]
    return fam_full

def load_range_dataset_w_benign(name: str, folder: str = 'data/gen_apigraph_drebin/') -> tuple:
    saved_data_file = os.path.join(folder, f'{name}_selected.npz')
    data = np.load(saved_data_file, allow_pickle=True)
    x_train = data['X_train']
    y_train = data['y_train']
    y_mal_family = data['y_mal_family'] if 'y_mal_family' in data.files else None
    return x_train, y_train, y_mal_family

def reshape_1d_to_2d(data_1d: np.ndarray, height: int = None, width: int = None) -> np.ndarray:
    """将一维特征向量转换为二维图像格式"""
    num_features = data_1d.shape[1]
    
    if height is None or width is None:
        sqrt_features = int(np.sqrt(num_features))
        side_length = sqrt_features if sqrt_features * sqrt_features >= num_features else sqrt_features + 1
        height = width = side_length
        print(f"将 {num_features} 个特征重塑为 {height}x{width} 的二维图像（使用平方数大小）")
    
    target_length = height * width
    data_padded = np.zeros((data_1d.shape[0], target_length))
    data_padded[:, :min(num_features, target_length)] = data_1d[:, :min(num_features, target_length)]
    
    return data_padded.reshape(-1, height, width, 1), height, width

def create_dataset(name: str, folder: str, batch_size: int = 128, test_size: float = 0.2, logger = None) -> tuple:
    x_train, y_train, *_ = load_range_dataset_w_benign(name, folder)
    y_train_binary = np.where(y_train != 0, 1, 0)

    if logger:
        logger.info("\n数据集统计信息:")
        logger.info(f"总样本数: {len(y_train_binary)}")
        logger.info(f"良性样本数: {np.sum(y_train_binary == 0)} ({np.mean(y_train_binary == 0)*100:.2f}%)")
        logger.info(f"恶意样本数: {np.sum(y_train_binary == 1)} ({np.mean(y_train_binary == 1)*100:.2f}%)")
    
    print("\n数据集统计信息:")
    print(f"总样本数: {len(y_train_binary)}")
    print(f"良性样本数: {np.sum(y_train_binary == 0)} ({np.mean(y_train_binary == 0)*100:.2f}%)")
    print(f"恶意样本数: {np.sum(y_train_binary == 1)} ({np.mean(y_train_binary == 1)*100:.2f}%)")

    x_train_raw, x_val_raw, y_train_raw, y_val_raw = train_test_split(
        x_train, y_train_binary, test_size=test_size, stratify=y_train_binary, random_state=42
    )
    
    if logger:
        logger.info("\n训练集样本分布:")
        logger.info(f"良性样本数: {np.sum(y_train_raw == 0)}")
        logger.info(f"恶意样本数: {np.sum(y_train_raw == 1)}")
    
    print(f"良性样本数: {np.sum(y_train_raw == 0)}")
    print(f"恶意样本数: {np.sum(y_train_raw == 1)}")

    x_train_2d, h, w = reshape_1d_to_2d(x_train_raw)
    x_val_2d, h, w = reshape_1d_to_2d(x_val_raw)

    x_train_tensor = torch.FloatTensor(x_train_2d.transpose(0, 3, 1, 2))
    y_train_tensor = torch.LongTensor(y_train_raw)
    x_val_tensor = torch.FloatTensor(x_val_2d.transpose(0, 3, 1, 2))
    y_val_tensor = torch.LongTensor(y_val_raw)

    train_indices = torch.arange(len(x_train_tensor))
    test_indices = torch.arange(len(x_val_tensor))
    
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor, train_indices)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(x_val_tensor, y_val_tensor, test_indices)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    path = f"models/{folder}_{name}.pth"

    pos_count = np.sum(y_train_raw == 1)
    neg_count = len(y_train_raw) - pos_count
    class_weights = torch.FloatTensor([1.0, neg_count / pos_count])
    
    if logger:
        logger.info("\n类别权重:")
        logger.info(f"良性样本权重: {class_weights[0]:.4f}")
        logger.info(f"恶意样本权重: {class_weights[1]:.4f}")
    
    print("\n类别权重:")
    print(f"良性样本权重: {class_weights[0]:.4f}")
    print(f"恶意样本权重: {class_weights[1]:.4f}")
    
    return train_loader, val_loader, path, class_weights, h, w

def load_ids_datasets(device: torch.device, batch_size: int = 128) -> list:
    """加载IDS数据集并进行预处理"""
    ids_folder = "data/IDS_2018/"
    datasets = ["IDS_new_Infilteration", "IDS_new_SSH", "IDS_new_Hulk"]
    result = []
    
    for name in datasets:
        data_path = os.path.join(ids_folder, f"{name}.npz")
        data = np.load(data_path)
        
        X_train, y_train = data['X_train'], data['y_train']
        X_test, y_test = data['X_test'], data['y_test']
        
        X_train_2d, _, _ = reshape_1d_to_2d(X_train)
        X_test_2d, _, _ = reshape_1d_to_2d(X_test)

        height, width = X_train_2d.shape[1], X_train_2d.shape[2]
        
        y_train_binary = np.where(y_train == 0, 0, 1)
        y_test_binary = np.where(y_test == 0, 0, 1)
        
        X_train_2d, _, _ = reshape_1d_to_2d(X_train, height, width)
        X_test_2d, _, _ = reshape_1d_to_2d(X_test, height, width)
        
        X_train_tensor = torch.FloatTensor(X_train_2d.transpose(0, 3, 1, 2))
        y_train_tensor = torch.LongTensor(y_train_binary)
        X_test_tensor = torch.FloatTensor(X_test_2d.transpose(0, 3, 1, 2))
        y_test_tensor = torch.LongTensor(y_test_binary)
        
        train_indices = torch.arange(len(X_train_tensor))
        test_indices = torch.arange(len(X_test_tensor))
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor, train_indices)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor, test_indices)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        pos_count = np.sum(y_train_binary == 1)
        neg_count = len(y_train_binary) - pos_count
        class_weights = torch.FloatTensor([1.0, neg_count / pos_count])
        
        result.append({
            "name": name,
            "train_loader": train_loader,
            "test_loader": test_loader,
            "class_weights": class_weights,
            "X_train": X_train,
            "y_train": y_train_binary,
            "X_test": X_test,
            "y_test": y_test_binary,
            "height": height,
            "width": width
        })
        
        print(f"成功加载 {name} 数据集")
        print(f"训练集: {len(y_train_binary)} 样本, 测试集: {len(y_test_binary)} 样本")
        print(f"良性/恶意比例 - 训练集: {neg_count}/{pos_count}")
        print(f"特征数: {X_train.shape[1]}, 转换为图像尺寸: {height}x{width}")

    return result

def create_mlp_dataset(name: str, folder: str, batch_size: int = 128, test_size: float = 0.2, logger = None) -> tuple:
    x_train, y_train, *_ = load_range_dataset_w_benign(name, folder)
    y_train_binary = np.where(y_train != 0, 1, 0)
    input_dim = x_train.shape[1]  # 获取输入特征维度

    if logger:
        logger.info("\nMLP数据集统计信息:")
        logger.info(f"总样本数: {len(y_train_binary)}")
        logger.info(f"特征维度: {input_dim}")
        logger.info(f"良性样本数: {np.sum(y_train_binary == 0)} ({np.mean(y_train_binary == 0)*100:.2f}%)")
        logger.info(f"恶意样本数: {np.sum(y_train_binary == 1)} ({np.mean(y_train_binary == 1)*100:.2f}%)")
    
    print("\nMLP数据集统计信息:")
    print(f"总样本数: {len(y_train_binary)}")
    print(f"特征维度: {input_dim}")
    print(f"良性样本数: {np.sum(y_train_binary == 0)} ({np.mean(y_train_binary == 0)*100:.2f}%)")
    print(f"恶意样本数: {np.sum(y_train_binary == 1)} ({np.mean(y_train_binary == 1)*100:.2f}%)")

    x_train_raw, x_val_raw, y_train_raw, y_val_raw = train_test_split(
        x_train, y_train_binary, test_size=test_size, stratify=y_train_binary, random_state=42
    )
    
    if logger:
        logger.info("\n训练集样本分布:")
        logger.info(f"良性样本数: {np.sum(y_train_raw == 0)}")
        logger.info(f"恶意样本数: {np.sum(y_train_raw == 1)}")
    
    print("\n训练集样本分布:")
    print(f"良性样本数: {np.sum(y_train_raw == 0)}")
    print(f"恶意样本数: {np.sum(y_train_raw == 1)}")

    # 直接使用原始一维特征
    x_train_tensor = torch.FloatTensor(x_train_raw)
    y_train_tensor = torch.LongTensor(y_train_raw)
    x_val_tensor = torch.FloatTensor(x_val_raw)
    y_val_tensor = torch.LongTensor(y_val_raw)

    train_indices = torch.arange(len(x_train_tensor))
    test_indices = torch.arange(len(x_val_tensor))
    
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor, train_indices)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(x_val_tensor, y_val_tensor, test_indices)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    path = f"models/mlp_{folder}_{name}.pth"

    pos_count = np.sum(y_train_raw == 1)
    neg_count = len(y_train_raw) - pos_count
    class_weights = torch.FloatTensor([1.0, neg_count / pos_count])
    
    if logger:
        logger.info("\n类别权重:")
        logger.info(f"良性样本权重: {class_weights[0]:.4f}")
        logger.info(f"恶意样本权重: {class_weights[1]:.4f}")
    
    print("\n类别权重:")
    print(f"良性样本权重: {class_weights[0]:.4f}")
    print(f"恶意样本权重: {class_weights[1]:.4f}")
    
    return train_loader, val_loader, path, class_weights, input_dim

def load_ids_mlp_datasets(device: torch.device, batch_size: int = 128) -> list:
    """加载IDS数据集用于MLP网络，直接使用原始特征"""
    ids_folder = "data/IDS_2018/"
    datasets = ["IDS_new_Infilteration", "IDS_new_SSH", "IDS_new_Hulk"]
    result = []
    
    for name in datasets:
        data_path = os.path.join(ids_folder, f"{name}.npz")
        data = np.load(data_path)
        
        X_train, y_train = data['X_train'], data['y_train']
        X_test, y_test = data['X_test'], data['y_test']
        input_dim = X_train.shape[1]
        
        y_train_binary = np.where(y_train == 0, 0, 1)
        y_test_binary = np.where(y_test == 0, 0, 1)
        
        # 直接使用原始一维特征
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train_binary)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test_binary)
        
        train_indices = torch.arange(len(X_train_tensor))
        test_indices = torch.arange(len(X_test_tensor))
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor, train_indices)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor, test_indices)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        pos_count = np.sum(y_train_binary == 1)
        neg_count = len(y_train_binary) - pos_count
        class_weights = torch.FloatTensor([1.0, neg_count / pos_count])
        
        result.append({
            "name": name,
            "train_loader": train_loader,
            "test_loader": test_loader,
            "class_weights": class_weights,
            "X_train": X_train,
            "y_train": y_train_binary,
            "X_test": X_test,
            "y_test": y_test_binary,
            "input_dim": input_dim
        })
        
        print(f"成功加载 {name} MLP数据集")
        print(f"训练集: {len(y_train_binary)} 样本, 测试集: {len(y_test_binary)} 样本")
        print(f"良性/恶意比例 - 训练集: {neg_count}/{pos_count}")
        print(f"输入特征维度: {input_dim}")
    
    return result
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional
from models import Net, MLPNet
from data import reshape_1d_to_2d
from shap import DeepExplainer
from losses import HiDistanceLoss, HiDistanceXentLoss

def _prepare_tensor_for_model(x_data: np.ndarray,
                              device: torch.device,
                              model_type: str,
                              h: Optional[int],
                              w: Optional[int],
                              input_dim: Optional[int]):
    """将 numpy 输入整理为模型张量与形状信息"""
    if model_type == 'cnn':
        if h is None or w is None:
            x_processed, h, w = reshape_1d_to_2d(x_data)
        else:
            x_processed, _, _ = reshape_1d_to_2d(x_data)
        x_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(device)
        return x_tensor, h, w, input_dim
    else:
        if input_dim is None:
            input_dim = x_data.shape[1]
        x_tensor = torch.FloatTensor(x_data).to(device)
        return x_tensor, h, w, input_dim

def select_samples_by_uncertainty_ratio(
    model_path: str,
    x_data: np.ndarray, 
    y_data: np.ndarray,
    device: torch.device,
    k: int = 500,
    model_type: str = 'cnn',
    h: Optional[int] = None,
    w: Optional[int] = None,
    forward_passes: int = 50,
    input_dim: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    基于认知不确定性(EP)与偶然不确定性(AL)比值选择样本
    
    Args:
        model_path: 模型路径
        x_data: 输入数据
        y_data: 标签数据
        device: 计算设备
        k: 选择的样本数量
        model_type: 模型类型 ('cnn' or 'mlp')
        h, w: CNN模型的高度和宽度
        forward_passes: 前向传播次数
        input_dim: MLP模型的输入维度
    
    Returns:
        indices: 选择的样本索引
        x_selected: 选择的输入数据
        y_selected: 选择的标签数据
        ratio_stats: 比值统计信息
    """
    
    # 数据预处理
    if model_type == 'cnn':
        if h is None or w is None:
            x_processed, h, w = reshape_1d_to_2d(x_data)
        else:
            x_processed, _, _ = reshape_1d_to_2d(x_data)
        x_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(device)
    else:
        if input_dim is None:
            input_dim = x_data.shape[1]
        x_tensor = torch.FloatTensor(x_data).to(device)
    
    # 创建三种模式的模型
    if model_type == 'cnn':
        model_total = Net(forward_passes=forward_passes, mode='total_entropy', input_size=(h, w)).to(device)
        model_al = Net(forward_passes=forward_passes, mode='al_entropy', input_size=(h, w)).to(device)
        model_ep = Net(forward_passes=forward_passes, mode='ep_entropy', input_size=(h, w)).to(device)
    else:
        model_total = MLPNet(forward_passes=forward_passes, mode='total_entropy', input_dim=input_dim).to(device)
        model_al = MLPNet(forward_passes=forward_passes, mode='al_entropy', input_dim=input_dim).to(device)
        model_ep = MLPNet(forward_passes=forward_passes, mode='ep_entropy', input_dim=input_dim).to(device)
    
    # 加载权重
    state_dict = torch.load(model_path, map_location=device)
    model_total.load_state_dict(state_dict)
    model_al.load_state_dict(state_dict)
    model_ep.load_state_dict(state_dict)
    
    # 设置为评估模式
    model_total.eval()
    model_al.eval()
    model_ep.eval()
    
    print(f"计算不确定性，数据形状: {x_tensor.shape}")
    
    # 计算三种不确定性
    with torch.no_grad():
        total_entropies = model_total(x_tensor)
        al_entropies = model_al(x_tensor)
        ep_entropies = model_ep(x_tensor)
    
    # 计算EP/AL比值，添加小的epsilon避免除零
    epsilon = 1e-8
    al_entropies_safe = torch.clamp(al_entropies, min=epsilon)
    ep_al_ratio = ep_entropies / al_entropies_safe
    
    # 处理可能的无效值
    ep_al_ratio = torch.nan_to_num(ep_al_ratio, nan=0.0, posinf=1000.0, neginf=0.0)
    
    # 按EP/AL比值排序选择样本
    k = min(k, ep_al_ratio.numel())
    max_ratio_values, indices = torch.topk(ep_al_ratio.flatten(), k)
    indices = indices.cpu().numpy()
    
    # 选择样本
    x_selected = x_data[indices]
    y_selected = y_data[indices]
    
    # 计算统计信息
    selected_total = total_entropies.flatten()[indices]
    selected_al = al_entropies.flatten()[indices]
    selected_ep = ep_entropies.flatten()[indices]
    selected_ratio = ep_al_ratio.flatten()[indices]
    
    ratio_stats = {
        'mean_total_entropy': selected_total.mean().item(),
        'mean_al_entropy': selected_al.mean().item(), 
        'mean_ep_entropy': selected_ep.mean().item(),
        'mean_ep_al_ratio': selected_ratio.mean().item(),
        'std_ep_al_ratio': selected_ratio.std().item(),
        'max_ep_al_ratio': selected_ratio.max().item(),
        'min_ep_al_ratio': selected_ratio.min().item()
    }
    
    print(f"不确定性比值选择完成:")
    print(f"  - 选择样本数: {len(indices)}")
    print(f"  - 平均EP/AL比值: {ratio_stats['mean_ep_al_ratio']:.6f}")
    print(f"  - EP/AL比值范围: [{ratio_stats['min_ep_al_ratio']:.6f}, {ratio_stats['max_ep_al_ratio']:.6f}]")
    print(f"  - 平均认知不确定性: {ratio_stats['mean_ep_entropy']:.6f}")
    print(f"  - 平均偶然不确定性: {ratio_stats['mean_al_entropy']:.6f}")
    
    return indices, x_selected, y_selected, ratio_stats

def select_samples_by_bald(
    model_path: str,
    x_data: np.ndarray,
    y_data: np.ndarray,
    device: torch.device,
    k: int = 500,
    model_type: str = 'cnn',
    h: Optional[int] = None,
    w: Optional[int] = None,
    forward_passes: int = 50,
    input_dim: Optional[int] = None,
    num_classes: int = 2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    使用BALD (Bayesian Active Learning by Disagreement) 策略选择样本
    
    BALD = H(y|x) - E[H(y|x,θ)]
    即：预测的熵 - 平均预测熵 = 互信息
    """
    
    # 数据预处理
    if model_type == 'cnn':
        if h is None or w is None:
            x_processed, h, w = reshape_1d_to_2d(x_data)
        else:
            x_processed, _, _ = reshape_1d_to_2d(x_data)
        x_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(device)
    else:
        if input_dim is None:
            input_dim = x_data.shape[1]
        x_tensor = torch.FloatTensor(x_data).to(device)
    
    # 创建模型用于BALD计算
    if model_type == 'cnn':
        model = Net(forward_passes=forward_passes, mode='point', input_size=(h, w)).to(device)
    else:
        model = MLPNet(forward_passes=forward_passes, mode='point', input_dim=input_dim).to(device)
    
    # 加载权重
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    
    print(f"使用BALD策略计算，前向传播次数: {forward_passes}")
    
    # 计算BALD分数
    bald_scores = calculate_bald_scores(model, x_tensor, forward_passes, num_classes)
    
    # 选择BALD分数最高的样本
    k = min(k, len(bald_scores))
    max_bald_indices = np.argsort(bald_scores)[-k:][::-1]  # 降序排列
    
    # 选择样本
    x_selected = x_data[max_bald_indices]
    y_selected = y_data[max_bald_indices]
    
    # 计算统计信息
    selected_scores = bald_scores[max_bald_indices]
    bald_stats = {
        'mean_bald_score': float(np.mean(selected_scores)),
        'std_bald_score': float(np.std(selected_scores)),
        'max_bald_score': float(np.max(selected_scores)),
        'min_bald_score': float(np.min(selected_scores))
    }
    
    print(f"BALD选择完成:")
    print(f"  - 选择样本数: {len(max_bald_indices)}")
    print(f"  - 平均BALD分数: {bald_stats['mean_bald_score']:.6f}")
    print(f"  - BALD分数范围: [{bald_stats['min_bald_score']:.6f}, {bald_stats['max_bald_score']:.6f}]")
    
    return max_bald_indices, x_selected, y_selected, bald_stats

def calculate_bald_scores(model, x_tensor, forward_passes, num_classes):
    """
    计算BALD分数
    BALD = H(E[p(y|x)]) - E[H(p(y|x))]
    """
    model.train()  # 启用dropout
    
    n_samples = x_tensor.size(0)
    predictions = np.zeros((n_samples, num_classes, forward_passes))
    
    # 多次前向传播收集预测结果
    print("执行多次前向传播...")
    with torch.no_grad():
        for i in range(forward_passes):
            if i % 10 == 0:
                print(f"前向传播进度: {i+1}/{forward_passes}")
            
            outputs = model(x_tensor)
            probs = torch.softmax(outputs, dim=1)
            predictions[:, :, i] = probs.cpu().numpy()
    
    print("计算BALD分数...")
    bald_scores = np.zeros(n_samples)
    
    for i in range(n_samples):
        sample_predictions = predictions[i]  # shape: (num_classes, forward_passes)
        
        # 计算平均预测概率
        mean_probs = np.mean(sample_predictions, axis=1)  # shape: (num_classes,)
        
        # H(E[p(y|x)]) - 平均预测的熵
        entropy_mean = -np.sum(mean_probs * np.log(mean_probs + 1e-8))
        
        # E[H(p(y|x))] - 每次预测熵的平均
        entropies = []
        for j in range(forward_passes):
            pred_j = sample_predictions[:, j]
            entropy_j = -np.sum(pred_j * np.log(pred_j + 1e-8))
            entropies.append(entropy_j)
        mean_entropy = np.mean(entropies)
        
        # BALD = 互信息
        bald_scores[i] = entropy_mean - mean_entropy
    
    return bald_scores

def select_samples_by_uncertainty_maxprob(
    model_path: str,
    x_data: np.ndarray,
    y_data: np.ndarray,
    device: torch.device,
    k: int = 500,
    model_type: str = 'cnn',
    h: Optional[int] = None,
    w: Optional[int] = None,
    input_dim: Optional[int] = None,
    forward_passes: int = 1,  # 单次前向即可
    num_classes: int = 2,
):
    """
    不确定性=1-max_softmax_prob（越大越不确定）
    """
    # 预处理与加载 point 模型
    if model_type == 'cnn':
        if h is None or w is None:
            x_processed, h, w = reshape_1d_to_2d(x_data)
        else:
            x_processed, _, _ = reshape_1d_to_2d(x_data)
        x_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(device)
        model = Net(forward_passes=forward_passes, mode='point', input_size=(h, w)).to(device)
    else:
        if input_dim is None:
            input_dim = x_data.shape[1]
        x_tensor = torch.FloatTensor(x_data).to(device)
        model = MLPNet(forward_passes=forward_passes, mode='point', input_dim=input_dim).to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1)
        max_prob, _ = probs.max(dim=1)
        uncertainty = (1.0 - max_prob).cpu().numpy()

    k = min(k, uncertainty.shape[0])
    sel_idx = np.argsort(uncertainty)[-k:][::-1]
    stats = {
        'mean_uncertainty': float(np.mean(uncertainty[sel_idx])),
        'std_uncertainty': float(np.std(uncertainty[sel_idx])),
        'max_uncertainty': float(np.max(uncertainty[sel_idx])),
        'min_uncertainty': float(np.min(uncertainty[sel_idx])),
    }
    return sel_idx, x_data[sel_idx], y_data[sel_idx], stats

def select_samples_by_ood_cade(
    model_path: str,
    x_ref: np.ndarray,                # 参考集（基础训练集）
    y_ref_family: np.ndarray,         # 参考集家族标签（多类）
    x_data: np.ndarray,               # 待筛选测试集
    y_data: np.ndarray,               # 测试标签（占位可用）
    device: torch.device,
    k: int = 200,
    model_type: str = 'mlp',
    h: Optional[int] = None,
    w: Optional[int] = None,
    input_dim: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """CADE OOD 选择器：质心+MAD 稳健归一化，取离群度最强 Top-K"""
    assert x_ref.shape[0] == y_ref_family.shape[0], "x_ref 与 y_ref_family 数量不一致"

    # 准备张量
    x_ref_tensor, h, w, input_dim = _prepare_tensor_for_model(x_ref, device, model_type, h, w, input_dim)
    x_tensor, _, _, _ = _prepare_tensor_for_model(x_data, device, model_type, h, w, input_dim)

    # 加载 embedding 模式模型
    if model_type == 'cnn':
        model = Net(forward_passes=1, mode='embedding', input_size=(h or 35, w or 35)).to(device)
    else:
        model = MLPNet(forward_passes=1, mode='embedding', input_dim=(input_dim or x_ref.shape[1])).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        z_ref = model(x_ref_tensor).detach().cpu().numpy()   # (N_ref, D)
        z_test = model(x_tensor).detach().cpu().numpy()      # (N, D)
    
    yrf = np.asarray(y_ref_family)
    yrf_str = np.array([str(v).lower() for v in yrf])
    fam_ids = np.unique(yrf_str)
    centroids, medians, mads = [], [], []
    eps = 1e-8
    for fid in fam_ids:
        idx = np.where(yrf_str == fid)[0]
        z_f = z_ref[idx]
        c = z_f.mean(axis=0)
        dists = np.linalg.norm(z_f - c, axis=1)
        med = np.median(dists)
        mad = 1.4826 * np.median(np.abs(dists - med))
        centroids.append(c)
        medians.append(med)
        mads.append(max(mad, eps))
    centroids = np.stack(centroids, axis=0)  # (F, D)
    medians = np.asarray(medians)            # (F,)
    mads = np.asarray(mads)                  # (F,)

    # 测试样本离群度：对每个家族计算 |dist - median|/MAD，取最小值
    dist_matrix = np.linalg.norm(z_test[:, None, :] - centroids[None, :, :], axis=2)  # (N, F)
    z_norm = np.abs(dist_matrix - medians[None, :]) / mads[None, :]
    ood_score = z_norm.min(axis=1)

    k = min(k, ood_score.shape[0])
    sel_idx = np.argsort(ood_score)[-k:][::-1]
    stats = {
        'mean_ood': float(np.mean(ood_score[sel_idx])),
        'std_ood': float(np.std(ood_score[sel_idx])),
        'max_ood': float(np.max(ood_score[sel_idx])),
        'min_ood': float(np.min(ood_score[sel_idx])),
    }
    return sel_idx, x_data[sel_idx], y_data[sel_idx], stats

def select_samples_by_coreset(
    model_path: str,
    x_ref: np.ndarray,                # 已标注/基础集（作为初始中心）
    x_data: np.ndarray,               # 待筛选测试集（候选池）
    y_data: np.ndarray,               # 占位
    device: torch.device,
    k: int = 200,
    model_type: str = 'mlp',
    h: Optional[int] = None,
    w: Optional[int] = None,
    input_dim: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Coreset k-center（farthest-first）：
    在嵌入空间中，迭代选择使“到已选集最小距离”最大的样本，提升多样性覆盖。
    """
    assert x_ref is not None and x_ref.size > 0, "coreset 需要提供 x_ref 作为初始中心"
    # 预处理为张量
    x_ref_tensor, h, w, input_dim = _prepare_tensor_for_model(x_ref, device, model_type, h, w, input_dim)
    x_tensor, _, _, _ = _prepare_tensor_for_model(x_data, device, model_type, h, w, input_dim)

    # 加载 embedding 模式模型
    if model_type == 'cnn':
        model = Net(forward_passes=1, mode='embedding', input_size=(h or 35, w or 35)).to(device)
    else:
        model = MLPNet(forward_passes=1, mode='embedding', input_dim=(input_dim or x_ref.shape[1])).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        z_ref = model(x_ref_tensor).detach().cpu().numpy()   # (N_ref, D)
        z_pool = model(x_tensor).detach().cpu().numpy()      # (N, D)

    # 计算每个池中样本到参考集的最小距离，作为初始化
    N = z_pool.shape[0]
    min_dist = np.full(N, np.inf, dtype=np.float32)
    for c in z_ref:  # 逐个中心更新
        d = np.linalg.norm(z_pool - c[None, :], axis=1)
        min_dist = np.minimum(min_dist, d)

    selected = []
    for _ in range(min(k, N)):
        # 选取当前最远的样本
        sel = int(np.argmax(min_dist))
        selected.append(sel)
        c_new = z_pool[sel]
        # 用新中心更新每个样本到已选集的最小距离
        d_new = np.linalg.norm(z_pool - c_new[None, :], axis=1)
        min_dist = np.minimum(min_dist, d_new)
        # 避免重复选择
        min_dist[sel] = -np.inf

    sel_idx = np.array(selected, dtype=int)
    x_selected = x_data[sel_idx]
    y_selected = y_data[sel_idx]
    stats = {
        'mean_core_min_dist': float(np.mean(min_dist[min_dist > -np.inf])) if np.any(min_dist > -np.inf) else 0.0,
        'selected_count': int(sel_idx.size),
    }
    return sel_idx, x_selected, y_selected, stats

def select_samples_by_local_pseudo_loss(
    model_path: str,
    x_train: np.ndarray,          # 用作邻居的“训练/基础集”（可以是 x_base）
    y_family: np.ndarray,         # 其多家族标签（字符串或整型）
    x_pool: np.ndarray,           # 待筛选的池（当前月份 x_m）
    device: torch.device,
    k: int = 200,
    model_type: str = 'mlp',
    h: Optional[int] = None,
    w: Optional[int] = None,
    input_dim: Optional[int] = None,
    bsize: int = 32               # 每个测试样本的 batch 大小（1 + bsize-1 邻居）
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Local Pseudo Loss 选择器
    """
    from sklearn.neighbors import NearestNeighbors

    # 构造 embedding 模型并提取 z_train和z_pool
    x_train_tensor, h, w, input_dim = _prepare_tensor_for_model(x_train, device, model_type, h, w, input_dim)
    x_pool_tensor, _, _, _ = _prepare_tensor_for_model(x_pool, device, model_type, h, w, input_dim)

    # embedding 模型
    if model_type == 'cnn':
        emb_model = Net(forward_passes=1, mode='embedding', input_size=(h or 35, w or 35)).to(device)
    else:
        emb_model = MLPNet(forward_passes=1, mode='embedding', input_dim=(input_dim or x_train.shape[1])).to(device)
    state_dict = torch.load(model_path, map_location=device)
    emb_model.load_state_dict(state_dict)
    emb_model.eval()

    # 提取并 L2 归一化 embedding
    with torch.no_grad():
        z_train_t = emb_model(x_train_tensor)          # (N_train, D)
        z_pool_t  = emb_model(x_pool_tensor)           # (N_pool, D)
        z_train_t = F.normalize(z_train_t, p=2, dim=1)
        z_pool_t  = F.normalize(z_pool_t, p=2, dim=1)
        z_train = z_train_t.detach().cpu().numpy()
        z_pool  = z_pool_t.detach().cpu().numpy()

    # 在 z_train 上建 KNN
    n_neighbors = min(bsize - 1, z_train.shape[0])
    if n_neighbors <= 0:
        raise ValueError(f"伪损失选择需要至少 2 个训练样本，当前 x_train={x_train.shape[0]}")
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(z_train)
    _, indices_knn = nbrs.kneighbors(z_pool)   # (N_pool, n_neighbors)

    # point 模型 + HiDistanceXentLoss
    if model_type == 'cnn':
        clf = Net(forward_passes=1, mode='point', input_size=(h or 35, w or 35)).to(device)
    else:
        clf = MLPNet(forward_passes=1, mode='point', input_dim=(input_dim or x_train.shape[1])).to(device)
    clf.load_state_dict(state_dict)
    clf.eval()

    # 先对池子样本做一次预测，得到伪标签（模型二分类预测结果）
    with torch.no_grad():
        logits_pool = clf(x_pool_tensor.to(device))          # (N_pool, 2)
        probs_pool = torch.softmax(logits_pool, dim=1)
        y_test_pred = torch.argmax(probs_pool, dim=1).cpu().numpy().astype(np.int64)  # (N_pool,)

    # y_family: 多家族标签 -> 基础集二值标签 (0/1)，用于邻居
    y_family_arr = np.asarray(y_family)
    assert y_family_arr.shape[0] == x_train.shape[0], "x_train 与 y_family 数量不一致"
    y_lower = np.array([str(v).lower() for v in y_family_arr])
    is_benign_like = (y_lower == 'benign')
    y_train_bin_np = np.where(is_benign_like, 0, 1).astype(np.int64)   # (N_train,)

    hidist_xent = HiDistanceXentLoss(reduce='none').to(device)
    losses = []

    # 对每个池样本构造批次
    with torch.no_grad():
        N_pool = z_pool.shape[0]
        for i in range(N_pool):
            # test 样本
            x_test_i = x_pool_tensor[i:i+1]              # (1, ...)
            neigh_idx = indices_knn[i]                   # (bsize-1,)

            x_neighbors = x_train_tensor[neigh_idx]      # (bsize-1, ...)
            x_batch = torch.cat([x_test_i, x_neighbors], dim=0).to(device)  # (B, ...)

            # 二值标签 batch: [test_pseudo_label, 邻居真实二值标签...]
            y_train_batch_bin = y_train_bin_np[neigh_idx]          # (bsize-1,)
            y_batch_np = np.hstack((y_test_pred[i], y_train_batch_bin))  # (B,)
            y_batch = torch.from_numpy(y_batch_np).long().to(device)     # (B,)

            # one-hot (B, 2)
            y_bin_batch = torch.zeros((y_batch.size(0), 2), device=device, dtype=torch.float32)
            y_bin_batch[torch.arange(y_batch.size(0), device=device), y_batch] = 1.0

            # 前向获得 logits & features
            feat_batch = emb_model(x_batch)           # (B, D)
            logits_batch = clf(x_batch)               # (B, C)

            # HiDistanceXentLoss 返回 (B,) 时，取第 0 个（当前池子样本）
            loss_vec, _, _ = hidist_xent(
                1.0,             # xent_lambda
                logits_batch,    # y_pred
                y_bin_batch,     # (B,2)
                feat_batch,      # features
                labels=y_batch,  # 0/1 二分类标签
                margin=1.0
            )
            losses.append(float(loss_vec[0].item()))

    losses = np.asarray(losses)
    k_eff = min(k, len(losses))
    sel_idx_local = np.argsort(losses)[-k_eff:][::-1]

    stats = {
        'mean_pseudo_loss': float(losses[sel_idx_local].mean()),
        'std_pseudo_loss': float(losses[sel_idx_local].std()),
        'max_pseudo_loss': float(losses[sel_idx_local].max()),
        'min_pseudo_loss': float(losses[sel_idx_local].min()),
    }

    # 返回池子样本的伪标签（模型预测的 0/1）
    y_pool_bin = y_test_pred
    return sel_idx_local, x_pool[sel_idx_local], y_pool_bin[sel_idx_local], stats

def select_samples_by_strategy(
    strategy: str,
    model_path: str,
    x_data: np.ndarray,
    y_data: np.ndarray,
    device: torch.device,
    k: int = 200,
    model_type: str = 'mlp',
    h: Optional[int] = None,
    w: Optional[int] = None,
    forward_passes: int = 50,
    input_dim: Optional[int] = None,
    num_classes: int = 2,
    x_ref: Optional[np.ndarray] = None,
    y_ref_family: Optional[np.ndarray] = None,
):
    """
    统一分发入口：根据策略返回选中索引、x_selected、y_selected及可选统计信息
    """
    strategy = strategy.lower()
    if strategy == 'entropy':
        # 统一改用主文件中的实现
        if model_type == 'cnn':
            if h is None or w is None:
                x_processed, h, w = reshape_1d_to_2d(x_data)
            else:
                x_processed, _, _ = reshape_1d_to_2d(x_data)
            x_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(device)
            model_entropy = Net(forward_passes=forward_passes, mode='total_entropy', input_size=(h, w)).to(device)
        else:
            if input_dim is None:
                input_dim = x_data.shape[1]
            x_tensor = torch.FloatTensor(x_data).to(device)
            model_entropy = MLPNet(forward_passes=forward_passes, mode='total_entropy', input_dim=input_dim).to(device)
        model_entropy.load_state_dict(torch.load(model_path, map_location=device))
        model_entropy.eval()
        with torch.no_grad():
            ent = model_entropy(x_tensor)
        k_real = min(k, ent.numel())
        topk = torch.topk(ent.flatten(), k_real)
        idx = topk.indices.cpu().numpy()
        return idx, x_data[idx], y_data[idx], {
            'mean_entropy': float(topk.values.mean().item()),
            'max_entropy': float(topk.values.max().item()),
            'min_entropy': float(topk.values.min().item())
        }

    if strategy == 'uncertainty':
        return select_samples_by_uncertainty_maxprob(
            model_path=model_path, x_data=x_data, y_data=y_data, device=device, k=k,
            model_type=model_type, h=h, w=w, input_dim=input_dim, forward_passes=1, num_classes=num_classes
        )

    if strategy == 'ep_al_ratio':
        return select_samples_by_uncertainty_ratio(
            model_path=model_path, x_data=x_data, y_data=y_data, device=device,
            k=k, model_type=model_type, h=h, w=w, forward_passes=forward_passes, input_dim=input_dim
        )

    if strategy == 'bald':
        return select_samples_by_bald(
            model_path=model_path, x_data=x_data, y_data=y_data, device=device,
            k=k, model_type=model_type, h=h, w=w, forward_passes=forward_passes,
            input_dim=input_dim, num_classes=num_classes
        )

    if strategy in ['cade', 'ood', 'ood_cade']:
        if x_ref is None or y_ref_family is None:
            raise ValueError("使用 CADE 需要传入 x_ref 与 y_ref_family（家族标签）")
        return select_samples_by_ood_cade(
            model_path=model_path,
            x_ref=x_ref,
            y_ref_family=y_ref_family,
            x_data=x_data,
            y_data=y_data,
            device=device,
            k=k,
            model_type=model_type,
            h=h, w=w, input_dim=input_dim
        )
    
    if strategy in ['coreset', 'kcenter', 'kcenter_greedy']:
        if x_ref is None:
            raise ValueError("使用 coreset 需要提供 x_ref（基础训练集或已标注集）")
        return select_samples_by_coreset(
            model_path=model_path,
            x_ref=x_ref,
            x_data=x_data,
            y_data=y_data,
            device=device,
            k=k,
            model_type=model_type,
            h=h, w=w, input_dim=input_dim
        )

    if strategy in ['pseudo_loss', 'local_pseudo_loss']:
        if x_ref is None or y_ref_family is None:
            raise ValueError("使用 pseudo_loss 需要提供 x_ref 和 y_ref_family 作为基础训练集与标签")
        return select_samples_by_local_pseudo_loss(
            model_path=model_path,
            x_train=x_ref,
            y_family=y_ref_family,
            x_pool=x_data,
            device=device,
            k=k,
            model_type=model_type,
            h=h,
            w=w,
            input_dim=input_dim,
            bsize=32,            # 可以后面做成参数
        )

    raise ValueError(f'未知选择策略: {strategy}')


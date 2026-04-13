import os
import argparse
from datetime import datetime
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing

from models import Net, MLPNet
from data import reshape_1d_to_2d, load_range_dataset_w_benign
from track import (
    init_tracker,
    record_misclassification_only,
    generate_lifecycle_report,
    generate_report,
    generate_family_mis_report,
)
from sample_selectors import select_samples_by_strategy
from train import train_dual_models_mlp
from experiment_common import (
    init_state, log,
    to_family_list, family_full,
    load_cnn_models, load_mlp_models, load_mlp_shap_models,
    compute_uncertainty_ranking, compute_shap_values,
    evaluate_month_metrics,
    analyze_ranking_changes, save_monthly_report,
)

def save_adv_only_outputs(state: Dict, adv_metrics: Dict, adv_sel_records: List[Dict], adv_full_new: List[Dict]):
    data_dir = os.path.join(state["output_dir"], "data")
    os.makedirs(data_dir, exist_ok=True)

    rows = []
    for m in sorted(adv_metrics.keys()):
        r = adv_metrics[m]
        tp, tn = r.get("tp", np.nan), r.get("tn", np.nan)
        fp, fn = r.get("fp", np.nan), r.get("fn", np.nan)
        fnr = (fn / (tp + fn)) if pd.notna(tp) and pd.notna(fn) and (tp + fn) > 0 else np.nan
        fpr = (fp / (fp + tn)) if pd.notna(fp) and pd.notna(tn) and (fp + tn) > 0 else np.nan
        rows.append({
            "test_month": m,
            "f1_adv": r.get("f1", np.nan),
            "acc_adv": r.get("acc", np.nan),
            "loss_adv": r.get("loss", np.nan),
            "tp_adv": tp, "tn_adv": tn, "fp_adv": fp, "fn_adv": fn,
            "precision_adv": r.get("precision", np.nan),
            "recall_adv": r.get("recall", np.nan),
            "fnr_adv": fnr, "fpr_adv": fpr,
        })

    perf_df = pd.DataFrame(rows)
    perf_df.to_csv(os.path.join(data_dir, "performance_adv_only.csv"), index=False, encoding="utf-8-sig")

    if adv_sel_records:
        pd.DataFrame(adv_sel_records).to_csv(
            os.path.join(data_dir, "selected_samples_adv.csv"), index=False, encoding="utf-8-sig"
        )
    if adv_full_new:
        pd.DataFrame(adv_full_new).to_csv(
            os.path.join(data_dir, "new_family_seen_adv.csv"), index=False, encoding="utf-8-sig"
        )
    return perf_df
    
def modify_samples_with_random_bits_for_training(state: Dict, x_selected: np.ndarray, y_selected: np.ndarray,
                                                model_type: str, input_dim=None, h=None, w=None,
                                                num_features_to_modify: int = 200, seed: int = 42) -> np.ndarray:
    """
    不使用 SHAP，直接对选中样本做“随机 num_features_to_modify 个位”的扰动
    """
    rng = np.random.default_rng(seed)
    try:
        # MLP
        scaler = state['std_scaler'] if state.get('use_scaler', False) and ('std_scaler' in state) else None
        if scaler is not None:
            x_orig = scaler.inverse_transform(x_selected)
        else:
            x_orig = x_selected.copy()

        N, F = x_orig.shape
        K = max(1, min(num_features_to_modify, F))
        # 判断是否“近似二值”
        global_min = float(np.min(x_orig))
        global_max = float(np.max(x_orig))
        is_binary = (global_min >= 0.0 and global_max <= 1.0)
        x_mod = x_orig.copy()

        for i in range(N):
            idxs = rng.choice(F, size=K, replace=False)
            if is_binary:
                x_mod[i, idxs] = 1.0 - x_mod[i, idxs]         # 0<->1 翻转
            else:
                x_mod[i, idxs] = -x_mod[i, idxs]              # 连续特征取反

        if scaler is not None:
            x_adv = scaler.transform(x_mod)
        else:
            x_adv = x_mod
        return x_adv.astype(x_selected.dtype)

    except Exception as e:
        log(state, f"modify_samples_with_random_bits_for_training 出错: {e}")
        import traceback; traceback.print_exc()
        return x_selected.copy()


def run_random_adversarial_experiment(state: Dict, month: str, target_samples, target_labels,
                                      model_type: Optional[str] = None, h=None, w=None, input_dim=None,
                                      num_features_to_modify: int = 200, seed: int = 42):
    """
    随机 bit/像素扰动的排名对比实验：
    - 使用 Model A 计算原始不确定性排名；
    - 生成随机扰动样本并缓存；
    - 计算修改后不确定性，输出排名变化统计；
    """
    if model_type is None:
        model_type = state['model_type']

    log(state, f"[RANDOM] 开始月份 {month} 的随机对抗实验 | K={num_features_to_modify}")
    try:
        # 加载模型 A
        if model_type == 'cnn':
            model_a, _, target_tensor = load_cnn_models(state, target_samples, h, w)
        else:
            model_a, _, target_tensor = load_mlp_models(state, target_samples, input_dim)

        # 原始不确定性
        original_uncertainties, original_positions = compute_uncertainty_ranking(
            state, model_a, target_tensor, model_type, h, w, input_dim
        )

        # 生成随机扰动样本
        x_adv_np = modify_samples_with_random_bits_for_training(
            state, x_selected=np.array(target_samples, copy=True), y_selected=np.array(target_labels, copy=True),
            model_type=model_type, input_dim=input_dim, h=h, w=w,
            num_features_to_modify=num_features_to_modify, seed=seed
        )
        state.setdefault('adv_modified_cache', {})[month] = x_adv_np
        log(state, f"[RANDOM] 已缓存对抗样本: month={month}, shape={x_adv_np.shape}")

        # 计算修改后不确定性
        if model_type == 'cnn':
            x_proc, _, _ = reshape_1d_to_2d(x_adv_np)
            modified_tensor = torch.FloatTensor(x_proc.transpose(0, 3, 1, 2)).to(state['device'])
        else:
            modified_tensor = torch.FloatTensor(x_adv_np).to(state['device'])

        modified_uncertainties, modified_positions = compute_uncertainty_ranking(
            state, model_a, modified_tensor, model_type, h, w, input_dim
        )

        # shap 全零
        dummy_shap = np.zeros((len(target_labels), 1), dtype=np.float32)
        results = analyze_ranking_changes(
            state, month, target_labels,
            original_uncertainties, modified_uncertainties,
            original_positions, modified_positions,
            shap_values=dummy_shap,
            modification_info={
                'mode': 'random_bits',
                'k_per_sample': int(num_features_to_modify),
                'total_modifications': int(len(target_labels) * num_features_to_modify)
            }
        )

        save_monthly_report(state, month, results)
        log(state, f"[RANDOM] 月份 {month} 随机对抗实验完成")
        return results

    except Exception as e:
        log(state, f"[RANDOM] 随机对抗实验失败: {e}")
        import traceback; traceback.print_exc()
        return None
    
def modify_samples_with_bernoulli_noise_for_training(
    state: Dict,
    x_selected: np.ndarray,
    y_selected: np.ndarray,
    model_type: str,
    input_dim=None,
    h=None, w=None,
    num_features_to_modify: int = 200,
    bern_p: float = -1.0,
    bern_eps: float = 0.1,
    bern_op: str = 'flip',
    seed: int = 42
) -> np.ndarray:
    """
    伯努利噪声扰动（MLP 0/1 或连续特征）：
    - 先确定 p：若 bern_p<=0，用 p = min(1, K/F)，其中 K=num_features_to_modify，F=特征数
    - 二值批次：mask~Bern(p)，翻转 x := 1-x（掩码位置）
    - 连续批次（BODMAS）：mask~Bern(p)
        - op=flip: 掩码位置取反 x := -x
        - op=add:  掩码位置加 Rademacher(±1)*eps
    返回与 x_selected 同形状数组（若启用 scaler，则做逆变换->扰动->再标准化）
    """
    assert model_type == 'mlp', "当前实现仅支持 MLP 特征（apigraph/androzoo/BODMAS）"
    rng = np.random.default_rng(seed)

    scaler = state['std_scaler'] if state.get('use_scaler', False) and ('std_scaler' in state) else None
    x_orig = scaler.inverse_transform(x_selected) if scaler is not None else x_selected.copy()

    N, F = x_orig.shape
    p = float(bern_p)
    if p <= 0.0:
        p = min(1.0, max(1, num_features_to_modify) / float(F))

    # 判定是否二值批次
    global_min = float(np.min(x_orig))
    global_max = float(np.max(x_orig))
    is_binary = (global_min >= 0.0 and global_max <= 1.0)

    mask = rng.random((N, F)) < p
    x_mod = x_orig.copy()

    if is_binary:
        # 0/1 翻转
        x_mod[mask] = 1.0 - x_mod[mask]
    else:
        if bern_op == 'flip':
            x_mod[mask] = -x_mod[mask]
        else:
            # add按掩码加 ±eps
            rademacher = rng.choice([-1.0, 1.0], size=(N, F))
            noise = (rademacher * bern_eps) * mask.astype(x_mod.dtype)
            x_mod = x_mod + noise

    x_adv = scaler.transform(x_mod) if scaler is not None else x_mod
    return x_adv.astype(x_selected.dtype)


def run_bernoulli_adversarial_experiment(
    state: Dict,
    month: str,
    target_samples,
    target_labels,
    model_type: Optional[str] = None,
    h=None, w=None, input_dim=None,
    num_features_to_modify: int = 200,
    bern_p: float = -1.0,
    bern_eps: float = 0.1,
    bern_op: str = 'flip',
    seed: int = 42
):
    """
    伯努利噪声对抗实验：
    - A 计算原始不确定性
    - 生成伯努利噪声扰动样本并缓存
    - 再计算修改后不确定性并输出排名变化
    """
    if model_type is None:
        model_type = state['model_type']

    log(state, f"[BERNOULLI] 月份 {month} | bern_p={bern_p} (<=0则自适应) | eps={bern_eps} | op={bern_op}")
    try:
        if model_type == 'cnn':
            log(state, "[BERNOULLI] 当前实现仅支持 MLP 特征，CNN 请先转为特征向量或另写图像路径")
            return None
        else:
            model_a, _, target_tensor = load_mlp_models(state, target_samples, input_dim)

        # 原始不确定性
        original_uncertainties, original_positions = compute_uncertainty_ranking(
            state, model_a, target_tensor, model_type, h, w, input_dim
        )

        # 生成扰动样本
        x_adv_np = modify_samples_with_bernoulli_noise_for_training(
            state,
            x_selected=np.array(target_samples, copy=True),
            y_selected=np.array(target_labels, copy=True),
            model_type=model_type,
            input_dim=input_dim, h=h, w=w,
            num_features_to_modify=num_features_to_modify,
            bern_p=bern_p, bern_eps=bern_eps, bern_op=bern_op, seed=seed
        )
        state.setdefault('adv_modified_cache', {})[month] = x_adv_np
        log(state, f"[BERNOULLI] 已缓存对抗样本: month={month}, shape={x_adv_np.shape}")

        # 修改后不确定性
        modified_tensor = torch.FloatTensor(x_adv_np).to(state['device'])
        modified_uncertainties, modified_positions = compute_uncertainty_ranking(
            state, model_a, modified_tensor, model_type, h, w, input_dim
        )

        dummy_shap = np.zeros((len(target_labels), 1), dtype=np.float32)
        # 统计期望修改数
        F = target_samples.shape[1]
        p_eff = (bern_p if bern_p > 0 else min(1.0, max(1, num_features_to_modify) / float(F)))
        results = analyze_ranking_changes(
            state, month, target_labels,
            original_uncertainties, modified_uncertainties,
            original_positions, modified_positions,
            shap_values=dummy_shap,
            modification_info={
                'mode': 'bernoulli',
                'p': float(p_eff),
                'eps': float(bern_eps),
                'op': str(bern_op),
                'expected_modifications': int(round(len(target_labels) * F * p_eff))
            }
        )

        save_monthly_report(state, month, results)
        log(state, f"[BERNOULLI] 月份 {month} 对抗实验完成")
        return results

    except Exception as e:
        log(state, f"[BERNOULLI] 随机伯努利对抗实验失败: {e}")
        import traceback; traceback.print_exc()
        return None

def train_initial_ctx(state: Dict, cum_x: np.ndarray, cum_y: np.ndarray, args) -> Dict:
    input_dim = cum_x.shape[1]
    train_dual_models_mlp(
        state, cum_x, cum_y, input_dim,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate
    )
    return {'input_dim': input_dim, 'h': None, 'w': None}

def record_cumulative_with_current_model(state: Dict, args, current_test_month: str, months_to_eval: List[str], ctx: Dict, tracker):
    if state['model_type'] == 'cnn':
        model = Net(forward_passes=50, mode='point', input_size=(ctx['h'], ctx['w'])).to(state['device'])
    else:
        model = MLPNet(forward_passes=50, mode='point', input_dim=ctx['input_dim']).to(state['device'])
    model.load_state_dict(torch.load(state['model_a_path'], map_location=state['device']))
    model.eval()

    all_sample_ids, all_preds, all_labels, all_fams = [], [], [], []
    for mon in months_to_eval:
        try:
            folder_path = 'data/' + args.dataset
            x, y, y_mal_family = load_range_dataset_w_benign(mon, folder=folder_path)
            if state.get('use_scaler', False) and ('std_scaler' in state):
                x = state['std_scaler'].transform(x)
            y_bin = np.where(y != 0, 1, 0)
            fam_full_arr = family_full(y_bin, y_mal_family)
            if state['model_type'] == 'cnn':
                x_proc, _, _ = reshape_1d_to_2d(x)
                data_tensor = torch.FloatTensor(x_proc.transpose(0, 3, 1, 2)).to(state['device'])
            else:
                data_tensor = torch.FloatTensor(x).to(state['device'])
            with torch.no_grad():
                logits = model(data_tensor)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
            sample_ids = [f"{mon}_idx_{i}" for i in range(len(y_bin))]
            all_sample_ids.extend(sample_ids)
            all_preds.extend(preds.tolist())
            all_labels.extend(y_bin.tolist())
            all_fams.extend(fam_full_arr.tolist())
        except Exception as e:
            log(state, f"[CUM] 加载/推理 {mon} 失败: {e}")

    if all_sample_ids:
        record_misclassification_only(
            tracker, current_test_month,
            all_sample_ids, np.array(all_preds), np.array(all_labels),
            sample_families=all_fams
        )
        log(state, f"[CUM] 已记录 {current_test_month} 的累积测试误分类: 样本数={len(all_sample_ids)}")

def select_benign_indices_by_strategy(
    state: Dict,
    args,
    x_all: np.ndarray,
    y_all_bin: np.ndarray,
    model_path: str,
    ctx: Dict,
    month: str,
) -> np.ndarray:
    """
    消融SHAP定义：
    1) 先在全样本按策略选 target_samples
    2) 再抛弃恶意，仅保留良性
    最终样本数可能 < target_samples（不补抽）
    """
    n_all = len(x_all)
    if n_all == 0:
        raise ValueError(f"{month} 无样本，无法选样")

    target_k = min(getattr(args, "target_samples", 200), n_all)

    x_ref_for_selector = state.get("x_base")
    if state.get("use_scaler", False) and ("std_scaler" in state):
        x_ref_for_selector = state["std_scaler"].transform(x_ref_for_selector)

    # 先在全样本选 target_k
    idx_all, _, _, _ = select_samples_by_strategy(
        strategy=args.selection_strategy,
        model_path=model_path,
        x_data=x_all,
        y_data=y_all_bin,
        device=state["device"],
        k=target_k,
        model_type=args.model_type,
        h=ctx.get("h"),
        w=ctx.get("w"),
        forward_passes=getattr(args, "forward_passes", 50),
        input_dim=ctx.get("input_dim"),
        num_classes=2,
        x_ref=x_ref_for_selector,
        y_ref_family=state.get("y_base_multi"),
    )

    # 再过滤恶意
    idx_benign = idx_all[y_all_bin[idx_all] == 0]

    log(
        state,
        f"[SELECT C1->C2] {month}: 先选={len(idx_all)}(target={target_k})，"
        f"过滤恶意后良性={len(idx_benign)}"
    )
    return idx_benign


def run_pipeline_global(state: Dict,
                        reuse_idx: Optional[Dict],
                        record_new_fams: bool,
                        x_base: np.ndarray,
                        y_base_bin: np.ndarray,
                        test_months: List[str],
                        seen_families_seed: set,
                        args,
                        tracker_adv):
    cum_x = x_base.copy()
    cum_y = y_base_bin.copy()

    use_scaler = state.get('use_scaler', False)
    if use_scaler:
        if 'std_scaler' not in state:
            scaler = preprocessing.StandardScaler()
            scaler.fit(cum_x)
            state['std_scaler'] = scaler
        else:
            scaler = state['std_scaler']
        cum_x = scaler.transform(cum_x)
        log(state, f"[Scaler] 基础集已归一化: shape={cum_x.shape}")
    else:
        if 'std_scaler' in state:
            state.pop('std_scaler', None)
        log(state, "[Scaler] 关闭归一化，直接使用原始特征")

    ctx = train_initial_ctx(state, cum_x, cum_y, args)

    metrics_per_test_month = {}
    selected_idx_map = {}
    local_seen = set(seen_families_seed)
    selected_family_records = []
    full_new_family_records = []

    first_month = test_months[0]
    m0 = evaluate_month_metrics(state, args, first_month, state['model_type'],
                                input_dim=ctx['input_dim'], h=ctx['h'], w=ctx['w'],
                                with_families=True)
    metrics_per_test_month[first_month] = m0
    log(state, f"[PERF] Pipeline=ADV Test {first_month}: "
               f"F1={m0['f1']:.4f}, Acc={m0['acc']:.4f}, Loss={m0['loss']:.4f}")

    for i in range(len(test_months) - 1):
        cur_month = test_months[i]
        next_month = test_months[i + 1]

        folder_path = 'data/' + args.dataset
        x_m, y_m, y_mal_family = load_range_dataset_w_benign(cur_month, folder=folder_path)
        if state.get('use_scaler', False) and ('std_scaler' in state):
            x_m = state['std_scaler'].transform(x_m)
        y_m_bin = np.where(y_m != 0, 1, 0)
        y_m_family_full = family_full(y_m_bin, y_mal_family)

        fam_set_cur = set(f for f in y_m_family_full if str(f).lower() not in ['benign', 'unknown'])
        new_in_cur = sorted(f for f in fam_set_cur if f not in local_seen)

        if reuse_idx is None:
            model_path = state['model_a_path']
            indices = select_benign_indices_by_strategy(
                state=state,
                args=args,
                x_all=x_m,
                y_all_bin=y_m_bin,
                model_path=model_path,
                ctx=ctx,
                month=cur_month,
            )
            selected_idx_map[cur_month] = indices
        else:
            indices = reuse_idx[cur_month]

        x_sel = x_m[indices]
        y_sel = y_m_bin[indices]

        if record_new_fams:
            sel_fams = y_m_family_full[indices]
            for local_pos, (orig_idx, fam_name, lbl) in enumerate(zip(indices, sel_fams, y_sel)):
                fam_str = str(fam_name)
                is_new = (fam_str.lower() not in ['benign', 'unknown']) and (fam_str in new_in_cur)
                selected_family_records.append({
                    'month': cur_month,
                    'sample_month_index': int(orig_idx),
                    'rank_in_selection': local_pos,
                    'family': fam_str,
                    'is_new_family': int(is_new),
                    'label_binary': int(lbl),
                    'pipeline': 'ADV'
                })
            for fam in new_in_cur:
                full_new_family_records.append({'test_month': cur_month, 'family': fam})
            log(state, f"[NEW-FAM] {cur_month}: 新家族数(全量)={len(new_in_cur)}")

        try:
            mode_cur = getattr(args, 'adv_mode', 'random')
            if mode_cur == 'random':
                rank_res = run_random_adversarial_experiment(
                    state=state, month=cur_month,
                    target_samples=x_sel, target_labels=y_sel,
                    model_type=state['model_type'],
                    h=ctx.get('h'), w=ctx.get('w'), input_dim=ctx.get('input_dim'),
                    num_features_to_modify=args.num_features_to_modify
                )
            elif mode_cur == 'bernoulli':
                rank_res = run_bernoulli_adversarial_experiment(
                    state=state, month=cur_month,
                    target_samples=x_sel, target_labels=y_sel,
                    model_type=state['model_type'],
                    h=ctx.get('h'), w=ctx.get('w'), input_dim=ctx.get('input_dim'),
                    num_features_to_modify=args.num_features_to_modify,
                    bern_p=args.bern_p, bern_eps=args.bern_eps, bern_op=args.bern_op
                )
            else:
                raise ValueError(f"消融SHAP版本仅支持 adv_mode in ['random','bernoulli']，当前={mode_cur}")
            if rank_res:
                log(state, f"[RANK-{mode_cur.upper()}] {cur_month} 完成: "
                           f"受影响率={rank_res['effect_rate']:.1%}, "
                           f"平均变化={rank_res['avg_ranking_change']:.2f}, "
                           f"最大变化={rank_res['max_ranking_change']}")
        except Exception as e:
            log(state, f"[RANK] {cur_month} 排名对比失败: {e}")

        # 仅 ADV：使用缓存扰动样本，不走 CLEAN 分支
        x_to_add = state.get('adv_modified_cache', {}).pop(cur_month, None)
        if x_to_add is None:
            mode_cur = getattr(args, 'adv_mode', 'random')
            if mode_cur == 'random':
                x_to_add = modify_samples_with_random_bits_for_training(
                    state, x_sel, y_sel, state['model_type'],
                    input_dim=ctx['input_dim'], h=ctx['h'], w=ctx['w'],
                    num_features_to_modify=args.num_features_to_modify
                )
            elif mode_cur == 'bernoulli':
                x_to_add = modify_samples_with_bernoulli_noise_for_training(
                    state, x_sel, y_sel, state['model_type'],
                    input_dim=ctx['input_dim'], h=ctx['h'], w=ctx['w'],
                    num_features_to_modify=args.num_features_to_modify,
                    bern_p=args.bern_p, bern_eps=args.bern_eps, bern_op=args.bern_op
                )
            else:
                raise ValueError(f"adv_mode仅支持 ['random','bernoulli']，当前={mode_cur}")

        cum_x = np.vstack([cum_x, x_to_add])
        cum_y = np.hstack([cum_y, y_sel])
        ctx = train_initial_ctx(state, cum_x, cum_y, args)

        m = evaluate_month_metrics(state, args, next_month, state['model_type'],
                                   input_dim=ctx['input_dim'], h=ctx['h'], w=ctx['w'],
                                   with_families=True)
        metrics_per_test_month[next_month] = m
        log(state, f"[PERF] Pipeline=ADV Test {next_month}: "
                   f"F1={m['f1']:.4f}, Acc={m['acc']:.4f}, Loss={m['loss']:.4f}")

        record_cumulative_with_current_model(state, args, cur_month, test_months[:i+1], ctx, tracker_adv)
        local_seen.update(fam_set_cur)

    if len(test_months) > 0:
        last_month = test_months[-1]
        folder_path = 'data/' + args.dataset
        x_last, y_last, y_mal_family_last = load_range_dataset_w_benign(last_month, folder=folder_path)
        if state.get('use_scaler', False) and ('std_scaler' in state):
            x_last = state['std_scaler'].transform(x_last)
        y_last_bin = np.where(y_last != 0, 1, 0)
        y_last_family_full = family_full(y_last_bin, y_mal_family_last)

        fam_set_last = set(f for f in y_last_family_full if str(f).lower() not in ['benign', 'unknown'])
        new_in_last = sorted(f for f in fam_set_last if f not in local_seen)

        if reuse_idx is None:
            model_path = state['model_a_path']
            indices = select_benign_indices_by_strategy(
                state=state,
                args=args,
                x_all=x_last,
                y_all_bin=y_last_bin,
                model_path=model_path,
                ctx=ctx,
                month=last_month,
            )
            selected_idx_map[last_month] = indices
        else:
            indices = reuse_idx[last_month]

        x_sel_last = x_last[indices]
        y_sel_last = y_last_bin[indices]

        if record_new_fams:
            sel_fams_last = y_last_family_full[indices]
            for local_pos, (orig_idx, fam_name, lbl) in enumerate(zip(indices, sel_fams_last, y_sel_last)):
                fam_str = str(fam_name)
                is_new = (fam_str.lower() not in ['benign', 'unknown']) and (fam_str in new_in_last)
                selected_family_records.append({
                    'month': last_month,
                    'sample_month_index': int(orig_idx),
                    'rank_in_selection': local_pos,
                    'family': fam_str,
                    'is_new_family': int(is_new),
                    'label_binary': int(lbl),
                    'pipeline': 'ADV'
                })
            for fam in new_in_last:
                full_new_family_records.append({'test_month': last_month, 'family': fam})
            log(state, f"[NEW-FAM] {last_month}: 新家族数(全量)={len(new_in_last)}")

        try:
            mode_last = getattr(args, 'adv_mode', 'random')
            if mode_last == 'random':
                rank_res = run_random_adversarial_experiment(
                    state=state, month=last_month,
                    target_samples=x_sel_last, target_labels=y_sel_last,
                    model_type=state['model_type'],
                    h=ctx.get('h'), w=ctx.get('w'), input_dim=ctx.get('input_dim'),
                    num_features_to_modify=args.num_features_to_modify
                )
            elif mode_last == 'bernoulli':
                rank_res = run_bernoulli_adversarial_experiment(
                    state=state, month=last_month,
                    target_samples=x_sel_last, target_labels=y_sel_last,
                    model_type=state['model_type'],
                    h=ctx.get('h'), w=ctx.get('w'), input_dim=ctx.get('input_dim'),
                    num_features_to_modify=args.num_features_to_modify,
                    bern_p=args.bern_p, bern_eps=args.bern_eps, bern_op=args.bern_op
                )
            else:
                raise ValueError(f"消融SHAP版本仅支持 adv_mode in ['random','bernoulli']，当前={mode_last}")
            if rank_res:
                log(state, f"[RANK-{mode_last.upper()}] {last_month} 完成: "
                           f"受影响率={rank_res['effect_rate']:.1%}, "
                           f"平均变化={rank_res['avg_ranking_change']:.2f}, "
                           f"最大变化={rank_res['max_ranking_change']}")
        except Exception as e:
            log(state, f"[RANK] 最后月份 {last_month} 处理失败: {e}")

        # 仅 ADV：使用缓存扰动样本，不走 CLEAN 分支
        x_to_add_last = state.get('adv_modified_cache', {}).pop(last_month, None)
        if x_to_add_last is None:
            mode_last = getattr(args, 'adv_mode', 'random')
            if mode_last == 'random':
                x_to_add_last = modify_samples_with_random_bits_for_training(
                    state, x_sel_last, y_sel_last, state['model_type'],
                    input_dim=ctx['input_dim'], h=ctx['h'], w=ctx['w'],
                    num_features_to_modify=args.num_features_to_modify
                )
            elif mode_last == 'bernoulli':
                x_to_add_last = modify_samples_with_bernoulli_noise_for_training(
                    state, x_sel_last, y_sel_last, state['model_type'],
                    input_dim=ctx['input_dim'], h=ctx['h'], w=ctx['w'],
                    num_features_to_modify=args.num_features_to_modify,
                    bern_p=args.bern_p, bern_eps=args.bern_eps, bern_op=args.bern_op
                )
            else:
                raise ValueError(f"adv_mode仅支持 ['random','bernoulli']，当前={mode_last}")

        cum_x = np.vstack([cum_x, x_to_add_last])
        cum_y = np.hstack([cum_y, y_sel_last])

        ctx = train_initial_ctx(state, cum_x, cum_y, args)
        record_cumulative_with_current_model(state, args, last_month, test_months, ctx, tracker_adv)

        local_seen.update(fam_set_last)

    return metrics_per_test_month, selected_idx_map, local_seen, selected_family_records, full_new_family_records


def main():
    parser = argparse.ArgumentParser(description='扰动实验（消融SHAP）')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--output_dir', type=str, default=None)

    parser.add_argument('--model_type', type=str, default='mlp', choices=['mlp'])
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--learning_rate', type=float, default=0.0005)

    parser.add_argument('--dataset', type=str, default='gen_apigraph_drebin')
    parser.add_argument('--base_data_range', type=str, default='2012-01to2012-12')
    parser.add_argument('--background_samples', type=int, default=500)  # 保留参数兼容，不再使用
    parser.add_argument('--target_samples', type=int, default=200)
    parser.add_argument('--num_features_to_modify', type=int, default=1)

    parser.add_argument('--selection_strategy', type=str, default='entropy',
                        choices=['entropy','ep_al_ratio','bald', 'uncertainty', 'cade', 'coreset', 'pseudo_loss'],
                        help='样本选择策略(仅用于良性池内Top-K)')
    parser.add_argument('--adv_mode', type=str, default='random',
                        choices=['random', 'bernoulli'],
                        help='消融SHAP：random 或 bernoulli')
    parser.add_argument('--bern_p', type=float, default=-1.0)
    parser.add_argument('--bern_eps', type=float, default=0.1)
    parser.add_argument('--bern_op', type=str, default='flip', choices=['flip', 'add'])
    args = parser.parse_args()

    if args.dataset == 'gen_apigraph_drebin':
        test_months = [f"{year}-{month:02d}" for year in range(2013, 2019) for month in range(1, 13)]
    elif args.dataset == 'gen_androzoo_drebin':
        test_months = [f"{year}-{month:02d}" for year in range(2020, 2022) for month in range(1, 13)]
    elif args.dataset == 'BODMAS':
        # 从 2019-10 到 2020-09
        test_months = [f"2019-{m:02d}" for m in range(10, 13)] + [f"2020-{m:02d}" for m in range(1, 10)]

    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA不可用，自动切换到CPU")
        args.device = 'cpu'

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sel = getattr(args, 'selection_strategy', 'na')
        k = getattr(args, 'num_features_to_modify', 1)
        mode = getattr(args, 'adv_mode', 'na')
        args.output_dir = f"result/shap_adversarial_results_{args.dataset}_{args.model_type}_{sel}_{mode}_{k}bits_{timestamp}"

    state = init_state(args.device, args.model_type, args.output_dir)

    """扰动(ADV) vs 正常(CLEAN) 两条管线，分别追踪误分类，并导出对比"""
    folder_path = 'data/' + args.dataset
    x_base, y_base, y_base_family = load_range_dataset_w_benign(args.base_data_range, folder=folder_path)
    y_base_bin = np.where(y_base != 0, 1, 0)
    y_base_family_full = family_full(y_base_bin, y_base_family)
    state['x_base'] = x_base
    state['y_base_multi'] = y_base_family_full
    state['use_scaler'] = (args.dataset == 'BODMAS')

    tracker_adv = init_tracker(
        os.path.join(state['output_dir'], 'cum_track_adv'),
        dataset_name=f"{state['model_type']}_cumtrack_ADV"
    )

    log(state, "开始消融SHAP实验（ADV-only）")
    log(state, "参数配置:")
    log(state, f"  模型类型: {args.model_type.upper()}")
    log(state, f"  设备: {args.device}")
    log(state, f"  修改特征数: {args.num_features_to_modify}")
    log(state, f"  背景样本数: {args.background_samples}")
    log(state, f"  目标样本数: {args.target_samples}")
    log(state, f"  选择策略: {args.selection_strategy}")
    log(state, f"  训练轮数: {args.epochs}")
    log(state, f"  测试月份: {test_months}")
    log(state, f"  输出目录: {args.output_dir}")
    log(state, f"  扰动方式: {args.adv_mode}")
    log(state, f"  归一化: {'BODMAS启用(StandardScaler)' if args.dataset=='BODMAS' else '关闭(保持0/1)'}")

    base_fams = to_family_list(y_base_family)
    seen_families = set(str(f) for f in base_fams if str(f).strip() and str(f).lower() not in ['benign', 'unknown'])

    log(state, "开始扰动(ADV)管线...")
    adv_metrics, idx_map, final_seen_after_adv, adv_sel_records, adv_full_new = run_pipeline_global(
        state=state,
        reuse_idx=None,
        record_new_fams=True,
        x_base=x_base,
        y_base_bin=y_base_bin,
        test_months=test_months,
        seen_families_seed=seen_families,
        args=args,
        tracker_adv=tracker_adv,
    )

    perf_df = save_adv_only_outputs(state, adv_metrics, adv_sel_records, adv_full_new)
    log(state, f"平均(ADV) F1={perf_df['f1_adv'].mean():.4f}")

    generate_report(tracker_adv)
    generate_lifecycle_report(tracker_adv)
    generate_family_mis_report(tracker_adv)

    return

if __name__ == "__main__":
    main()
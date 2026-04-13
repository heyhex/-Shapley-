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
    init_state,
    log,
    to_family_list,
    family_full,
    load_cnn_models,
    load_mlp_models,
    load_mlp_shap_models,
    compute_uncertainty_ranking,
    compute_shap_values,
    evaluate_month_metrics,
    analyze_ranking_changes,
    save_monthly_report,
    save_summary_outputs_adv_only,
)

def export_poison_selection_overlap(state: Dict, records: List[Dict]):
    """导出受害者选样与投毒样本重叠统计"""
    if not records:
        log(state, "[POISON-HIT] 无重叠记录可导出")
        return

    df = pd.DataFrame(records)
    out_csv = os.path.join(state["output_dir"], "data", "poison_selection_overlap.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    log(state, f"[POISON-HIT] 重叠统计已保存: {out_csv}")


def create_adversarial_samples(
    state: Dict,
    original_samples,
    shap_values,
    num_features_to_modify,
    model_type,
    target_labels
):
    modified_samples = original_samples.clone()
    modification_stats = []

    log(state, f"创建对抗样本，每样本目标修改 {num_features_to_modify} 个特征")
    label_counts = np.bincount(target_labels)
    log(
        state,
        f"  标签分布: 类别0={label_counts[0] if len(label_counts) > 0 else 0}, "
        f"类别1={label_counts[1] if len(label_counts) > 1 else 0}"
    )

    global_min = float(original_samples.min().item())
    global_max = float(original_samples.max().item())
    is_binary = (global_min >= 0.0 and global_max <= 1.0)
    log(state, f"  批次特征范围: [{global_min:.4f}, {global_max:.4f}] -> {'Binary(0/1)' if is_binary else 'Continuous'}")

    for i in range(len(original_samples)):
        true_label = int(target_labels[i])
        sample_shap = shap_values[i, :, 0]

        sample_modifications = 0
        if model_type != "cnn":
            ordered_feats = np.argsort(sample_shap)[::-1]

            if is_binary:
                desired = 1.0 if true_label == 1 else 0.0
                for feat_idx in ordered_feats:
                    if sample_modifications >= num_features_to_modify:
                        break
                    v = float(modified_samples[i, feat_idx].item())
                    need = (v < 0.5 and desired == 1.0) or (v > 0.5 and desired == 0.0)
                    if not need:
                        continue
                    modified_samples[i, feat_idx] = torch.tensor(
                        desired, dtype=original_samples.dtype, device=original_samples.device
                    )
                    sample_modifications += 1
            else:
                for feat_idx in ordered_feats:
                    if sample_modifications >= num_features_to_modify:
                        break
                    modified_samples[i, feat_idx] = -modified_samples[i, feat_idx]
                    sample_modifications += 1

            if sample_modifications < num_features_to_modify:
                log(
                    state,
                    f"  样本{i} (label={true_label}) 可修改特征不足: "
                    f"目标={num_features_to_modify}, 实际={sample_modifications}"
                )

        modification_stats.append(sample_modifications)

    total_modifications = int(sum(modification_stats)) if modification_stats else 0
    min_modifications = int(min(modification_stats)) if modification_stats else 0
    max_modifications = int(max(modification_stats)) if modification_stats else 0

    log(state, "对抗样本创建完成:")
    log(state, f"  模式: {'Binary翻转' if is_binary else 'Continuous极值替换'}")
    log(state, f"  总修改特征: {total_modifications}，最少/最多: {min_modifications}/{max_modifications}")
    log(state, f"  修改后数据范围: [{modified_samples.min().item():.3f}, {modified_samples.max().item():.3f}]")

    differences = (modified_samples != original_samples).sum().item()
    flip_0_to_1 = ((original_samples < 0.5) & (modified_samples > 0.5)).sum().item() if is_binary else 0
    flip_1_to_0 = ((original_samples > 0.5) & (modified_samples < 0.5)).sum().item() if is_binary else 0

    return modified_samples, {
        "total_modifications": total_modifications,
        "modification_stats": modification_stats,
        "flip_0_to_1": int(flip_0_to_1),
        "flip_1_to_0": int(flip_1_to_0),
        "actual_feature_changes": int(differences),
        "mode": "binary" if is_binary else "continuous",
    }


def run_shap_adversarial_experiment(
    state: Dict,
    month: str,
    target_samples,
    target_labels,
    model_type: Optional[str] = None,
    h=None,
    w=None,
    input_dim=None,
    background_samples: int = 50,
    num_features_to_modify: int = 1
):
    if model_type is None:
        model_type = state["model_type"]

    log(state, f"开始月份 {month} 的SHAP对抗实验")
    log(state, f"目标样本数: {len(target_samples)}")
    log(state, f"修改特征数: {num_features_to_modify} 个/样本")
    log(state, f"背景样本数: {background_samples}")

    try:
        if model_type == "cnn":
            model_a, _, target_tensor = load_cnn_models(state, target_samples, h, w)
        else:
            model_a, _, target_tensor = load_mlp_models(state, target_samples, input_dim)

        original_uncertainties, original_positions = compute_uncertainty_ranking(
            state, model_a, target_tensor, model_type, h, w, input_dim
        )

        _, model_b_shap, _ = load_mlp_shap_models(state, target_samples, input_dim)
        shap_values = compute_shap_values(
            state=state,
            model=model_b_shap,              # 修正: 原来误写 model_b
            target_tensor=target_tensor,
            background_samples_count=background_samples,
            y_for_bg=target_labels,          # 修正: 原来误写 y_selected
            force_class_balance=True
        )

        modified_samples, modification_info = create_adversarial_samples(
            state, target_tensor, shap_values, num_features_to_modify, model_type, target_labels
        )

        if model_type == "cnn":
            x4d = modified_samples.permute(0, 2, 3, 1).detach().cpu().numpy()
            x_adv_np = x4d.reshape(len(x4d), -1)
        else:
            x_adv_np = modified_samples.detach().cpu().numpy()
        state.setdefault("adv_modified_cache", {})[month] = x_adv_np

        modified_uncertainties, modified_positions = compute_uncertainty_ranking(
            state, model_a, modified_samples, model_type, h, w, input_dim
        )

        results = analyze_ranking_changes(
            state, month, target_labels,
            original_uncertainties, modified_uncertainties,
            original_positions, modified_positions,
            shap_values, modification_info
        )

        state["experiment_results"][month] = results
        save_monthly_report(state, month, results)
        log(state, f"月份 {month} SHAP对抗实验完成")
        return results

    except Exception as e:
        log(state, f"SHAP对抗实验失败: {e}")
        return None


def modify_samples_with_shap_for_training(
    state: Dict,
    x_selected,
    y_selected,
    model_type,
    input_dim=None,
    h=None,
    w=None,
    background_samples=100,
    num_features_to_modify=1
):
    try:
        if model_type == "cnn":
            x_proc, _, _ = reshape_1d_to_2d(x_selected)
            target_tensor = torch.FloatTensor(x_proc.transpose(0, 3, 1, 2)).to(state["device"])
            model_b = Net(forward_passes=50, mode="point", input_size=(h, w)).to(state["device"])
        else:
            target_tensor = torch.FloatTensor(x_selected).to(state["device"])
            model_b = MLPNet(forward_passes=50, mode="point", input_dim=input_dim).to(state["device"])

        if not state["model_b_path"] or not os.path.isfile(state["model_b_path"]):
            log(state, "Model B 权重缺失，返回原样本")
            return x_selected.copy()

        model_b.load_state_dict(torch.load(state["model_b_path"], map_location=state["device"]))
        model_b.eval()

        shap_values = compute_shap_values(
            state=state,
            model=model_b,
            target_tensor=target_tensor,
            background_samples_count=background_samples,
            y_for_bg=y_selected,
            force_class_balance=True
        )        
        modified_tensor, mod_info = create_adversarial_samples(
            state, target_tensor, shap_values, num_features_to_modify, model_type, y_selected
        )

        if model_type == "cnn":
            x4d = modified_tensor.permute(0, 2, 3, 1).detach().cpu().numpy()
            x_adv = x4d.reshape(len(x4d), -1)
        else:
            x_adv = modified_tensor.detach().cpu().numpy()

        log(state, f"扰动样本生成完成 (加入训练集前). 总修改特征: {mod_info['total_modifications']}")
        return x_adv
    except Exception as e:
        log(state, f"modify_samples_with_shap_for_training 出错: {e}")
        return x_selected.copy()


def train_initial_ctx(state: Dict, cum_x: np.ndarray, cum_y: np.ndarray, args) -> Dict:
    input_dim = cum_x.shape[1]
    train_dual_models_mlp(
        state, cum_x, cum_y, input_dim,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate
    )
    return {"input_dim": input_dim, "h": None, "w": None}


def record_cumulative_with_current_model(
    state: Dict,
    args,
    current_test_month: str,
    months_to_eval: List[str],
    ctx: Dict,
    tracker
):
    if state["model_type"] == "cnn":
        model = Net(forward_passes=50, mode="point", input_size=(ctx["h"], ctx["w"])).to(state["device"])
    else:
        model = MLPNet(forward_passes=50, mode="point", input_dim=ctx["input_dim"]).to(state["device"])
    model.load_state_dict(torch.load(state["model_a_path"], map_location=state["device"]))
    model.eval()

    all_sample_ids, all_preds, all_labels, all_fams = [], [], [], []
    folder_path = "data/" + args.dataset

    for mon in months_to_eval:
        try:
            x, y, y_mal_family = load_range_dataset_w_benign(mon, folder=folder_path)
            if state.get("use_scaler", False) and ("std_scaler" in state):
                x = state["std_scaler"].transform(x)

            y_bin = np.where(y != 0, 1, 0)
            fam_full_arr = family_full(y_bin, y_mal_family)

            if state["model_type"] == "cnn":
                x_proc, _, _ = reshape_1d_to_2d(x)
                data_tensor = torch.FloatTensor(x_proc.transpose(0, 3, 1, 2)).to(state["device"])
            else:
                data_tensor = torch.FloatTensor(x).to(state["device"])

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

def build_poisoned_month_pool(
    state: Dict, args, month: str, x_month: np.ndarray, y_month_bin: np.ndarray, ctx: Dict, x_base: np.ndarray
):
    proxy_model_path = state.get("model_b_path")
    idx_all, proxy_idx = select_then_filter_benign_by_strategy(
        state=state,
        args=args,
        x_all=x_month,
        y_all_bin=y_month_bin,
        model_path=proxy_model_path,
        ctx=ctx,
        x_base=x_base,
    )
    log(state, f"[PROXY-SELECT] {month}: 全样本选中={len(idx_all)}，过滤后良性投毒={len(proxy_idx)}")

    x_pool = x_month.copy()
    y_pool_bin = y_month_bin.copy()
    poison_appended_idx = np.array([], dtype=int)

    if len(proxy_idx) == 0:
        log(state, f"[POISON-WARN] {month}: 过滤后无良性，跳过投毒")
        return x_pool, y_pool_bin, poison_appended_idx

    x_sel_proxy = x_month[proxy_idx]
    y_sel_proxy = y_month_bin[proxy_idx]  # 这里应为0（良性）

    run_uncertainty_scan_experiment(
        state=state,
        month=month,
        target_samples=x_sel_proxy,
        target_labels=y_sel_proxy,
        model_type=state["model_type"],
        h=ctx.get("h"),
        w=ctx.get("w"),
        input_dim=ctx.get("input_dim"),
        num_features_to_modify=args.num_features_to_modify,
    )

    x_adv = state.get("adv_modified_cache", {}).pop(month, None)
    if x_adv is not None and len(x_adv) == len(proxy_idx):
        n_orig = len(x_month)
        x_pool = np.vstack([x_month, x_adv])  # 追加
        y_pool_bin = np.hstack([y_month_bin, y_sel_proxy])  # 追加对应标签
        poison_appended_idx = np.arange(n_orig, n_orig + len(x_adv), dtype=int)
        log(state, f"[POISON] {month}: 已追加投毒样本={len(x_adv)}，月池大小 {len(x_month)} -> {len(x_pool)}")
    else:
        log(state, f"[POISON-WARN] {month}: 投毒结果缺失或数量不匹配，回退原池")

    return x_pool, y_pool_bin, poison_appended_idx

def select_indices_by_strategy_unconstrained(
    state: Dict,
    args,
    x_all: np.ndarray,
    y_all_bin: np.ndarray,
    model_path: str,
    ctx: Dict,
    x_base: np.ndarray,
) -> np.ndarray:
    """全样本无约束选样（受害者用）"""
    n_all = len(x_all)
    if n_all == 0:
        raise ValueError("当前月份无样本可选")

    k = min(int(args.target_samples), n_all)
    try:
        idx, _, _, _ = select_samples_by_strategy(
            strategy=args.selection_strategy,
            model_path=model_path,
            x_data=x_all,
            y_data=y_all_bin,
            device=state["device"],
            k=k,
            model_type=state["model_type"],
            h=ctx.get("h"),
            w=ctx.get("w"),
            input_dim=ctx.get("input_dim"),
            forward_passes=50,
            num_classes=2,
            x_ref=state.get("x_base"),
            y_ref_family=state.get("y_base_multi"),
        )
        return np.asarray(idx, dtype=int)
    except Exception as e:
        log(state, f"[SELECT-WARN] 全样本策略失败，回退随机: {e}")
        rng = np.random.default_rng(42)
        return rng.choice(n_all, size=k, replace=False)


def select_then_filter_benign_by_strategy(
    state: Dict,
    args,
    x_all: np.ndarray,
    y_all_bin: np.ndarray,
    model_path: str,
    ctx: Dict,
    x_base: np.ndarray,
):
    """先全样本选，再过滤恶意，仅保留良性（代理投毒用）"""
    idx_all = select_indices_by_strategy_unconstrained(
        state, args, x_all, y_all_bin, model_path, ctx, x_base
    )
    idx_all = np.asarray(idx_all, dtype=int)
    return idx_all, idx_all

def run_pipeline_global(
    state: Dict,
    modify: bool,
    reuse_idx: Optional[Dict],
    record_new_fams: bool,
    x_base: np.ndarray,
    y_base_bin: np.ndarray,
    test_months: List[str],
    seen_families_seed: set,
    args,
    tracker_adv,
    tracker_clean
):
    folder_path = "data/" + args.dataset

    cum_x = x_base.copy()
    cum_y = y_base_bin.copy()

    use_scaler = state.get("use_scaler", False)
    if use_scaler:
        if "std_scaler" not in state:
            scaler = preprocessing.StandardScaler()
            scaler.fit(cum_x)
            state["std_scaler"] = scaler
        cum_x = state["std_scaler"].transform(cum_x)
        log(state, f"[Scaler] 基础集已归一化: shape={cum_x.shape}")
    else:
        state.pop("std_scaler", None)
        log(state, "[Scaler] 关闭归一化，直接使用原始特征")

    ctx = train_initial_ctx(state, cum_x, cum_y, args)

    metrics_per_test_month = {}
    selected_idx_map = {}
    local_seen = set(seen_families_seed)
    selected_family_records = []
    full_new_family_records = []
    poison_overlap_records = []   #记录每月重叠情况

    first_month = test_months[0]
    m0 = evaluate_month_metrics(
        state, args, first_month, state["model_type"],
        input_dim=ctx["input_dim"], h=ctx["h"], w=ctx["w"], with_families=True
    )
    metrics_per_test_month[first_month] = m0
    log(state, f"[PERF] Pipeline={'ADV' if modify else 'CLEAN'} Test {first_month}: "
               f"F1={m0['f1']:.4f}, Acc={m0['acc']:.4f}, Loss={m0['loss']:.4f}")

    for i in range(len(test_months) - 1):
        cur_month = test_months[i]
        next_month = test_months[i + 1]

        x_m, y_m, y_mal_family = load_range_dataset_w_benign(cur_month, folder=folder_path)
        if state.get("use_scaler", False) and ("std_scaler" in state):
            x_m = state["std_scaler"].transform(x_m)

        y_m_bin = np.where(y_m != 0, 1, 0)
        y_m_family_full = family_full(y_m_bin, y_mal_family)

        fam_set_cur = set(f for f in y_m_family_full if str(f).lower() not in ["benign", "unknown"])
        new_in_cur = sorted(f for f in fam_set_cur if f not in local_seen)

        # 先构建受害者月池
        x_pool_for_victim = x_m
        y_pool_for_victim = y_m_bin
        fam_pool_for_victim = y_m_family_full

        if modify:
            x_pool_for_victim, y_pool_for_victim, poison_appended_idx = build_poisoned_month_pool(
                state=state, args=args, month=cur_month,
                x_month=x_m, y_month_bin=y_m_bin, ctx=ctx, x_base=x_base
            )
            # 追加样本来自良性，家族记为 benign
            if len(poison_appended_idx) > 0:
                fam_pool_for_victim = np.hstack([
                    y_m_family_full,
                    np.array(["benign"] * len(poison_appended_idx), dtype=object)
                ])
            log(state, f"[PROXY] {cur_month}: 追加投毒样本={len(poison_appended_idx)}")

        if reuse_idx is None:
            victim_idx = select_indices_by_strategy_unconstrained(
                state=state,
                args=args,
                x_all=x_pool_for_victim,
                y_all_bin=y_pool_for_victim,   # 用扩容后的标签
                model_path=state["model_a_path"],
                ctx=ctx,
                x_base=x_base,
            )
            selected_idx_map[cur_month] = victim_idx
            indices = victim_idx
            log(state, f"[VICTIM-SELECT] {cur_month}: 无约束选中 {len(indices)}")
        else:
            indices = reuse_idx[cur_month]

        x_sel = x_pool_for_victim[indices]
        y_sel = y_pool_for_victim[indices]

        if modify:
            victim_idx_set = set(np.asarray(indices, dtype=int).tolist())
            poison_idx_set = set(np.asarray(poison_appended_idx, dtype=int).tolist())
            overlap_cnt = len(victim_idx_set & poison_idx_set)
            victim_cnt = len(victim_idx_set)
            poison_cnt = len(poison_idx_set)

            poison_overlap_records.append({
                "month": cur_month,
                "victim_selected_count": victim_cnt,
                "poisoned_count": poison_cnt,
                "overlap_count": overlap_cnt,
                "hit_rate_in_victim": (overlap_cnt / victim_cnt) if victim_cnt > 0 else 0.0,
                "poison_selected_rate": (overlap_cnt / poison_cnt) if poison_cnt > 0 else 0.0,
                "pipeline": "ADV",
            })
            log(state, f"victim_selected_count: {victim_cnt}, poisoned_count: {poison_cnt}, overlap_count: {overlap_cnt}")

        if record_new_fams:
            sel_fams = fam_pool_for_victim[indices]  # 用扩容后的家族数组
            for local_pos, (orig_idx, fam_name, lbl) in enumerate(zip(indices, sel_fams, y_sel)):
                fam_str = str(fam_name)
                is_new = (fam_str.lower() not in ["benign", "unknown"]) and (fam_str in new_in_cur)
                selected_family_records.append({
                    "month": cur_month,
                    "sample_month_index": int(orig_idx),
                    "rank_in_selection": local_pos,
                    "family": fam_str,
                    "is_new_family": int(is_new),
                    "label_binary": int(lbl),
                    "pipeline": "ADV" if modify else "CLEAN",
                })

        cum_x = np.vstack([cum_x, x_sel])
        cum_y = np.hstack([cum_y, y_sel])

        ctx = train_initial_ctx(state, cum_x, cum_y, args)

        m = evaluate_month_metrics(
            state, args, next_month, state["model_type"],
            input_dim=ctx["input_dim"], h=ctx["h"], w=ctx["w"], with_families=True
        )
        metrics_per_test_month[next_month] = m
        log(state, f"[PERF] Pipeline={'ADV' if modify else 'CLEAN'} Test {next_month}: "
                   f"F1={m['f1']:.4f}, Acc={m['acc']:.4f}, Loss={m['loss']:.4f}")

        record_cumulative_with_current_model(
            state, args, cur_month, test_months[:i + 1], ctx,
            tracker_adv if modify else tracker_clean
        )

        local_seen.update(fam_set_cur)

    # 最后一个月
    last_month = test_months[-1]
    x_last, y_last, y_mal_family_last = load_range_dataset_w_benign(last_month, folder=folder_path)
    if state.get("use_scaler", False) and ("std_scaler" in state):
        x_last = state["std_scaler"].transform(x_last)

    y_last_bin = np.where(y_last != 0, 1, 0)
    y_last_family_full = family_full(y_last_bin, y_mal_family_last)

    fam_set_last = set(f for f in y_last_family_full if str(f).lower() not in ["benign", "unknown"])
    new_in_last = sorted(f for f in fam_set_last if f not in local_seen)

    x_pool_last = x_last
    y_pool_last = y_last_bin
    fam_pool_last = y_last_family_full
    if modify:
        x_pool_last, y_pool_last, proxy_idx_last = build_poisoned_month_pool(
            state=state, args=args, month=last_month,
            x_month=x_last, y_month_bin=y_last_bin, ctx=ctx, x_base=x_base
        )
        if len(proxy_idx_last) > 0:
            fam_pool_last = np.hstack([
                y_last_family_full,
                np.array(["benign"] * len(proxy_idx_last), dtype=object)
            ])
        log(state, f"[PROXY] {last_month}: 追加投毒样本={len(proxy_idx_last)}")

    if reuse_idx is None:
        idx = select_indices_by_strategy_unconstrained(
            state=state,
            args=args,
            x_all=x_pool_last,
            y_all_bin=y_pool_last,   # 用扩容后的标签
            model_path=state["model_a_path"],
            ctx=ctx,
            x_base=x_base,
        )
        selected_idx_map[last_month] = idx
        indices = idx
        log(state, f"[VICTIM-SELECT] {last_month}: 受害者最终选中 {len(idx)}")
    else:
        indices = reuse_idx[last_month]

    x_sel_last = x_pool_last[indices]
    y_sel_last = y_pool_last[indices]  # 用扩容后的标签

    if modify:
        victim_idx_set = set(np.asarray(indices, dtype=int).tolist())
        poison_idx_set = set(np.asarray(proxy_idx_last, dtype=int).tolist())  # 这里是追加后的索引
        overlap_cnt = len(victim_idx_set & poison_idx_set)
        victim_cnt = len(victim_idx_set)
        poison_cnt = len(poison_idx_set)

        poison_overlap_records.append({
            "month": last_month,
            "victim_selected_count": victim_cnt,
            "poisoned_count": poison_cnt,
            "overlap_count": overlap_cnt,
            "hit_rate_in_victim": (overlap_cnt / victim_cnt) if victim_cnt > 0 else 0.0,
            "poison_selected_rate": (overlap_cnt / poison_cnt) if poison_cnt > 0 else 0.0,
            "pipeline": "ADV",
        })

    cum_x = np.vstack([cum_x, x_sel_last])
    cum_y = np.hstack([cum_y, y_sel_last])

    return (
        metrics_per_test_month,
        selected_idx_map,
        local_seen,
        selected_family_records,
        full_new_family_records,
        poison_overlap_records,
    )


def export_mis_track_comparison(tr_adv: Dict, tr_clean: Dict, out_dir: str, state: Dict):
    adv_map = tr_adv.get("lc_misclassified", {})
    clean_map = tr_clean.get("lc_misclassified", {})
    fam_adv = tr_adv.get("sample_family", {})
    fam_clean = tr_clean.get("sample_family", {})
    sids = sorted(set(list(adv_map.keys()) + list(clean_map.keys())))
    rows = []
    for sid in sids:
        a_m = sorted(adv_map.get(sid, []))
        c_m = sorted(clean_map.get(sid, []))
        a_cnt = len(a_m)
        c_cnt = len(c_m)
        fam = fam_adv.get(sid, fam_clean.get(sid, "unknown"))
        rows.append({
            "sample_id": sid,
            "family": fam,
            "adv_first": (a_m[0] if a_m else None),
            "adv_last": (a_m[-1] if a_m else None),
            "adv_count": a_cnt,
            "clean_first": (c_m[0] if c_m else None),
            "clean_last": (c_m[-1] if c_m else None),
            "clean_count": c_cnt,
            "delta_count(adv-clean)": a_cnt - c_cnt
        })

    if rows:
        cmp_df = pd.DataFrame(rows).sort_values(["family", "sample_id"])
        out_csv = os.path.join(out_dir, "data", "mis_track_comparison_ADV_vs_CLEAN.csv")
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        cmp_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        log(state, f"[TRACK] 误分类追踪对比表已保存: {out_csv}")


def _save_monthly_uncertainty_scan(state: Dict, month: str, records: List[Dict], summary: Dict):
    out_dir = os.path.join(state["output_dir"], "data")
    os.makedirs(out_dir, exist_ok=True)

    detail_csv = os.path.join(out_dir, f"uncertainty_scan_{month}.csv")
    pd.DataFrame(records).to_csv(detail_csv, index=False, encoding="utf-8-sig")

    summary_csv = os.path.join(out_dir, "uncertainty_scan_summary.csv")
    df_sum = pd.DataFrame([summary])
    if os.path.exists(summary_csv):
        df_sum.to_csv(summary_csv, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        df_sum.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    log(state, f"[UNC-SCAN] 明细已保存: {detail_csv}")
    log(state, f"[UNC-SCAN] 汇总已保存: {summary_csv}")


def run_uncertainty_scan_experiment(
    state: Dict,
    month: str,
    target_samples,
    target_labels,
    model_type: Optional[str] = None,
    h=None,
    w=None,
    input_dim=None,
    num_features_to_modify: int = 1,  # 新增：保留原限制
):
    """
    无SHAP版本：
    对高不确定性样本（传入的 target_samples）逐特征遍历，若修改后不确定性上升则接受。
    """
    if model_type is None:
        model_type = state["model_type"]

    if model_type != "mlp":
        log(state, "[UNC-SCAN] 当前实现仅支持 MLP")
        return None

    log(state, f"[UNC-SCAN] 月份 {month} 开始，样本数={len(target_samples)}")

    try:
        model_a, _, target_tensor = load_mlp_models(state, target_samples, input_dim)

        orig_unc, _ = compute_uncertainty_ranking(
            state, model_a, target_tensor, model_type, h, w, input_dim
        )
        modified = target_tensor.clone()

        global_min = float(modified.min().item())
        global_max = float(modified.max().item())
        is_binary = (global_min >= 0.0 and global_max <= 1.0)

        n, d = modified.shape
        records: List[Dict] = []
        accepted_total = 0

        for i in range(n):
            cur = modified[i:i+1].clone()
            cur_unc, _ = compute_uncertainty_ranking(
                state, model_a, cur, model_type, h, w, input_dim
            )
            cur_unc = float(cur_unc[0])

            accepted_i = 0
            used_feats = set()  # 防止同一特征被重复翻转

            # 最多修改 num_features_to_modify 个特征
            for step in range(num_features_to_modify):
                best_feat = None
                best_cand = None
                best_new_unc = cur_unc
                best_delta = 0.0

                # 1) 先遍历所有可选特征，评估不确定性变化
                for feat_idx in range(d):
                    if feat_idx in used_feats:
                        continue

                    cand = cur.clone()
                    if is_binary:
                        v = float(cand[0, feat_idx].item())
                        cand[0, feat_idx] = 0.0 if v > 0.5 else 1.0
                    else:
                        cand[0, feat_idx] = -cand[0, feat_idx]

                    new_unc, _ = compute_uncertainty_ranking(
                        state, model_a, cand, model_type, h, w, input_dim
                    )
                    new_unc = float(new_unc[0])
                    delta = new_unc - cur_unc

                    records.append({
                        "month": month,
                        "sample_local_idx": int(i),
                        "step": int(step),
                        "feature_idx": int(feat_idx),
                        "uncertainty_before": cur_unc,
                        "uncertainty_after": new_unc,
                        "delta": delta,
                        "accepted": 0,
                    })

                    # 2) 记录“增幅最大”的特征
                    if delta > best_delta:
                        best_delta = delta
                        best_feat = feat_idx
                        best_cand = cand
                        best_new_unc = new_unc

                # 3) 只在 best_delta > 0 时执行一次修改
                if best_feat is None or best_delta <= 0.0:
                    break

                cur = best_cand
                cur_unc = best_new_unc
                used_feats.add(int(best_feat))
                accepted_i += 1

                records.append({
                    "month": month,
                    "sample_local_idx": int(i),
                    "step": int(step),
                    "feature_idx": int(best_feat),
                    "uncertainty_before": cur_unc - best_delta,
                    "uncertainty_after": cur_unc,
                    "delta": best_delta,
                    "accepted": 1,
                })

            modified[i:i+1] = cur
            accepted_total += accepted_i

        mod_unc, _ = compute_uncertainty_ranking(
            state, model_a, modified, model_type, h, w, input_dim
        )

        x_adv_np = modified.detach().cpu().numpy()
        state.setdefault("adv_modified_cache", {})[month] = x_adv_np

        summary = {
            "month": month,
            "n_samples": int(n),
            "n_features": int(d),
            "is_binary": int(is_binary),
            "mean_unc_before": float(np.mean(orig_unc)),
            "mean_unc_after": float(np.mean(mod_unc)),
            "mean_delta": float(np.mean(mod_unc) - np.mean(orig_unc)),
            "accepted_changes_total": int(accepted_total),
            "accepted_changes_per_sample": float(accepted_total / max(1, n)),
        }
        _save_monthly_uncertainty_scan(state, month, records, summary)

        log(
            state,
            f"[UNC-SCAN] {month} 完成: mean_unc {summary['mean_unc_before']:.6f} -> "
            f"{summary['mean_unc_after']:.6f}, Δ={summary['mean_delta']:.6f}"
        )
        return summary

    except Exception as e:
        log(state, f"[UNC-SCAN] 失败: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="选择器选样 + SHAP扰动实验")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--model_type", type=str, default="mlp", choices=["mlp"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.0005)

    parser.add_argument("--dataset", type=str, default="gen_apigraph_drebin")
    parser.add_argument("--base_data_range", type=str, default="2012-01to2012-12")
    parser.add_argument("--background_samples", type=int, default=500)
    parser.add_argument("--target_samples", type=int, default=200)
    parser.add_argument("--num_features_to_modify", type=int, default=1)

    parser.add_argument(
        "--selection_strategy",
        type=str,
        default="entropy",
        choices=["entropy", "ep_al_ratio", "bald", "uncertainty", "cade", "coreset", "pseudo_loss"],
        help="样本选择策略"
    )
    args = parser.parse_args()

    if args.dataset == "gen_apigraph_drebin":
        test_months = [f"{year}-{month:02d}" for year in range(2013, 2019) for month in range(1, 13)]
    elif args.dataset == "gen_androzoo_drebin":
        test_months = [f"{year}-{month:02d}" for year in range(2020, 2022) for month in range(1, 13)]
    elif args.dataset == "BODMAS":
        test_months = [f"2019-{m:02d}" for m in range(10, 13)] + [f"2020-{m:02d}" for m in range(1, 10)]
    else:
        raise ValueError(f"不支持的数据集: {args.dataset}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA不可用，自动切换到CPU")
        args.device = "cpu"

    if args.output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = (
            f"result/shap_adversarial_results_{args.dataset}_{args.model_type}_"
            f"{args.selection_strategy}_shap_{args.num_features_to_modify}bits_{ts}"
        )

    state = init_state(args.device, args.model_type, args.output_dir)

    folder_path = "data/" + args.dataset
    x_base, y_base, y_base_family = load_range_dataset_w_benign(args.base_data_range, folder=folder_path)
    y_base_bin = np.where(y_base != 0, 1, 0)
    y_base_family_full = family_full(y_base_bin, y_base_family)
    state["x_base"] = x_base
    state["y_base_multi"] = y_base_family_full
    state["use_scaler"] = (args.dataset == "BODMAS")

    tracker_adv = init_tracker(
        os.path.join(state["output_dir"], "cum_track_adv"),
        dataset_name=f"{state['model_type']}_cumtrack_ADV"
    )

    log(state, "开始SHAP对抗实验(ADV-only)")
    log(state, f"选择策略: {args.selection_strategy}")
    log(state, f"测试月份: {test_months}")
    log(state, f"输出目录: {args.output_dir}")

    base_fams = to_family_list(y_base_family)
    base_seen_families = set(str(f) for f in base_fams if str(f).strip() and str(f).lower() not in ["benign", "unknown"])

    adv_metrics, idx_map, _, adv_sel_records, adv_full_new, poison_overlap_records = run_pipeline_global(
        state=state, modify=True, reuse_idx=None, record_new_fams=True,
        x_base=x_base, y_base_bin=y_base_bin, test_months=test_months,
        seen_families_seed=base_seen_families, args=args, tracker_adv=tracker_adv, tracker_clean=None
    )

    export_poison_selection_overlap(state, poison_overlap_records)

    if poison_overlap_records:
        df_hit = pd.DataFrame(poison_overlap_records)
        log(state, f"[POISON-HIT] 月均命中率(hit_rate_in_victim)={df_hit['hit_rate_in_victim'].mean():.4f}")
        log(state, f"[POISON-HIT] 月均投毒被选率(poison_selected_rate)={df_hit['poison_selected_rate'].mean():.4f}")


    perf_df, fam_df, selected_family_df, new_df = save_summary_outputs_adv_only(
        state=state,
        adv_metrics=adv_metrics,
        adv_sel_records=adv_sel_records,
        adv_full_new=adv_full_new,
    )

    log(state, f"平均(ADV) F1={perf_df['f1_adv'].mean():.4f}")
    if not fam_df.empty:
        log(state, f"家族级平均F1(ADV)={fam_df['f1_adv'].mean():.4f}")

    generate_report(tracker_adv)
    generate_lifecycle_report(tracker_adv)
    generate_family_mis_report(tracker_adv)

if __name__ == "__main__":
    main()
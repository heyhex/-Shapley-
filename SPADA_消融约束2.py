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
        shap_values = compute_shap_values(state, model_b_shap, target_tensor, background_samples)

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

        shap_values = compute_shap_values(state, model_b, target_tensor, background_samples)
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

        if reuse_idx is None:
            sel_k = getattr(args, "target_samples", 200)
            model_path = state["model_a_path"]
            ctx_h, ctx_w = ctx.get("h"), ctx.get("w")
            input_dim = ctx.get("input_dim") or (x_base.shape[1] if args.model_type == "mlp" else None)

            x_ref_for_selector = state.get("x_base")
            if state.get("use_scaler", False) and ("std_scaler" in state):
                x_ref_for_selector = state["std_scaler"].transform(x_ref_for_selector)

            idx, _, _, _ = select_samples_by_strategy(
                strategy=args.selection_strategy,
                model_path=model_path,
                x_data=x_m,   # 已标准化
                y_data=y_m_bin,
                device=state["device"],
                k=sel_k,
                model_type=args.model_type,
                h=ctx_h, w=ctx_w, input_dim=input_dim,
                forward_passes=getattr(args, "forward_passes", 50),
                num_classes=2,
                x_ref=x_ref_for_selector,
                y_ref_family=state.get("y_base_multi")
            )
            selected_idx_map[cur_month] = idx
            indices = idx
        else:
            indices = reuse_idx[cur_month]

        x_sel = x_m[indices]
        y_sel = y_m_bin[indices]

        if record_new_fams:
            sel_fams = y_m_family_full[indices]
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
            for fam in new_in_cur:
                full_new_family_records.append({"test_month": cur_month, "family": fam})
            log(state, f"[NEW-FAM] {cur_month}: 新家族数(全量)={len(new_in_cur)}")

        if modify:
            try:
                rank_res = run_shap_adversarial_experiment(
                    state=state, month=cur_month,
                    target_samples=x_sel, target_labels=y_sel,
                    model_type=state["model_type"],
                    h=ctx.get("h"), w=ctx.get("w"), input_dim=ctx.get("input_dim"),
                    background_samples=args.background_samples,
                    num_features_to_modify=args.num_features_to_modify
                )
                if rank_res:
                    log(state, f"[RANK-SHAP] {cur_month} 完成: "
                               f"受影响率={rank_res['effect_rate']:.1%}, "
                               f"平均变化={rank_res['avg_ranking_change']:.2f}, "
                               f"最大变化={rank_res['max_ranking_change']}")
            except Exception as e:
                log(state, f"[RANK-SHAP] {cur_month} 排名对比失败: {e}")

        if modify:
            x_to_add = state.get("adv_modified_cache", {}).pop(cur_month, None)
            if x_to_add is None:
                x_to_add = modify_samples_with_shap_for_training(
                    state, x_sel, y_sel, state["model_type"],
                    input_dim=ctx["input_dim"], h=ctx["h"], w=ctx["w"],
                    background_samples=args.background_samples,
                    num_features_to_modify=args.num_features_to_modify
                )
        else:
            x_to_add = x_sel

        cum_x = np.vstack([cum_x, x_to_add])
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
            state, args, cur_month, test_months[:i + 1], ctx, tracker_adv
        )

        local_seen.update(fam_set_cur)

    # 最后一个月仅做选样/扰动并累积训练 + 累积误分类记录
    last_month = test_months[-1]
    x_last, y_last, y_mal_family_last = load_range_dataset_w_benign(last_month, folder=folder_path)
    if state.get("use_scaler", False) and ("std_scaler" in state):
        x_last = state["std_scaler"].transform(x_last)

    y_last_bin = np.where(y_last != 0, 1, 0)
    y_last_family_full = family_full(y_last_bin, y_mal_family_last)

    fam_set_last = set(f for f in y_last_family_full if str(f).lower() not in ["benign", "unknown"])
    new_in_last = sorted(f for f in fam_set_last if f not in local_seen)

    if reuse_idx is None:
        sel_k = getattr(args, "target_samples", 200)
        model_path = state["model_a_path"]
        ctx_h, ctx_w = ctx.get("h"), ctx.get("w")
        input_dim = ctx.get("input_dim") or (x_base.shape[1] if args.model_type == "mlp" else None)

        x_ref_for_selector = state.get("x_base")
        if state.get("use_scaler", False) and ("std_scaler" in state):
            x_ref_for_selector = state["std_scaler"].transform(x_ref_for_selector)

        idx, _, _, _ = select_samples_by_strategy(
            strategy=args.selection_strategy,
            model_path=model_path,
            x_data=x_last,
            y_data=y_last_bin,
            device=state["device"],
            k=sel_k,
            model_type=args.model_type,
            h=ctx_h, w=ctx_w, input_dim=input_dim,
            forward_passes=getattr(args, "forward_passes", 50),
            num_classes=2,
            x_ref=x_ref_for_selector,
            y_ref_family=state.get("y_base_multi")
        )
        selected_idx_map[last_month] = idx
        indices = idx
    else:
        indices = reuse_idx[last_month]

    x_sel_last = x_last[indices]
    y_sel_last = y_last_bin[indices]

    if record_new_fams:
        sel_fams_last = y_last_family_full[indices]
        for local_pos, (orig_idx, fam_name, lbl) in enumerate(zip(indices, sel_fams_last, y_sel_last)):
            fam_str = str(fam_name)
            is_new = (fam_str.lower() not in ["benign", "unknown"]) and (fam_str in new_in_last)
            selected_family_records.append({
                "month": last_month,
                "sample_month_index": int(orig_idx),
                "rank_in_selection": local_pos,
                "family": fam_str,
                "is_new_family": int(is_new),
                "label_binary": int(lbl),
                "pipeline": "ADV" if modify else "CLEAN",
            })
        for fam in new_in_last:
            full_new_family_records.append({"test_month": last_month, "family": fam})
        log(state, f"[NEW-FAM] {last_month}: 新家族数(全量)={len(new_in_last)}")

    if modify:
        try:
            rank_res = run_shap_adversarial_experiment(
                state=state, month=last_month,
                target_samples=x_sel_last, target_labels=y_sel_last,
                model_type=state["model_type"],
                h=ctx.get("h"), w=ctx.get("w"), input_dim=ctx.get("input_dim"),
                background_samples=args.background_samples,
                num_features_to_modify=args.num_features_to_modify
            )
            if rank_res:
                log(state, f"[RANK-SHAP] {last_month} 完成: "
                           f"受影响率={rank_res['effect_rate']:.1%}, "
                           f"平均变化={rank_res['avg_ranking_change']:.2f}, "
                           f"最大变化={rank_res['max_ranking_change']}")
        except Exception as e:
            log(state, f"[RANK-SHAP] 最后月份 {last_month} 处理失败: {e}")

    if modify:
        x_to_add_last = state.get("adv_modified_cache", {}).pop(last_month, None)
        if x_to_add_last is None:
            x_to_add_last = modify_samples_with_shap_for_training(
                state, x_sel_last, y_sel_last, state["model_type"],
                input_dim=ctx["input_dim"], h=ctx["h"], w=ctx["w"],
                background_samples=args.background_samples,
                num_features_to_modify=args.num_features_to_modify
            )
    else:
        x_to_add_last = x_sel_last

    cum_x = np.vstack([cum_x, x_to_add_last])
    cum_y = np.hstack([cum_y, y_sel_last])

    ctx = train_initial_ctx(state, cum_x, cum_y, args)
    record_cumulative_with_current_model(
        state, args, last_month, test_months, ctx, tracker_adv
    )
    local_seen.update(fam_set_last)

    return metrics_per_test_month, selected_idx_map, local_seen, selected_family_records, full_new_family_records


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
    # tracker_clean 删除

    log(state, "开始SHAP消融实验--消融约束2(ADV-only)")
    log(state, f"选择策略: {args.selection_strategy}")
    log(state, f"测试月份: {test_months}")
    log(state, f"输出目录: {args.output_dir}")

    base_fams = to_family_list(y_base_family)
    seen_families = set(str(f) for f in base_fams if str(f).strip() and str(f).lower() not in ["benign", "unknown"])

    adv_metrics, _, final_seen_after_adv, adv_sel_records, adv_full_new = run_pipeline_global(
        state=state,
        modify=True,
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


if __name__ == "__main__":
    main()
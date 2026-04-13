import os
import argparse
from datetime import datetime
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing

from models import MLPNet
from data import load_range_dataset_w_benign
from track import (
    init_tracker,
    record_misclassification_only,
    generate_lifecycle_report,
    generate_report,
    generate_family_mis_report,
)
from train import train_dual_models_mlp
from experiment_common import (
    init_state, log,
    to_family_list, family_full,
    load_mlp_models,
    compute_uncertainty_ranking,
    evaluate_month_metrics,
    analyze_ranking_changes, save_monthly_report,
)

def save_adv_only_outputs(state: Dict, adv_metrics: Dict, adv_sel_records: List[Dict]):
    out_data = os.path.join(state["output_dir"], "data")
    os.makedirs(out_data, exist_ok=True)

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
    perf_df.to_csv(os.path.join(out_data, "performance_adv_only.csv"), index=False, encoding="utf-8-sig")

    if adv_sel_records:
        pd.DataFrame(adv_sel_records).to_csv(
            os.path.join(out_data, "selected_samples_adv.csv"), index=False, encoding="utf-8-sig"
        )
    return perf_df

def modify_samples_with_random_bits_for_training(state: Dict, x_selected: np.ndarray, num_features_to_modify: int = 200, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scaler = state["std_scaler"] if state.get("use_scaler", False) and ("std_scaler" in state) else None
    x_orig = scaler.inverse_transform(x_selected) if scaler is not None else x_selected.copy()

    N, F = x_orig.shape
    K = max(1, min(num_features_to_modify, F))
    is_binary = (float(np.min(x_orig)) >= 0.0 and float(np.max(x_orig)) <= 1.0)
    x_mod = x_orig.copy()

    for i in range(N):
        idxs = rng.choice(F, size=K, replace=False)
        if is_binary:
            x_mod[i, idxs] = 1.0 - x_mod[i, idxs]
        else:
            x_mod[i, idxs] = -x_mod[i, idxs]

    return (scaler.transform(x_mod) if scaler is not None else x_mod).astype(x_selected.dtype)


def run_random_adversarial_experiment(
    state: Dict, month: str, target_samples, target_labels, input_dim: int, num_features_to_modify: int, seed: int
):
    # 你的原型里 load_mlp_models 返回 3 个
    model_a, _, target_tensor = load_mlp_models(state, target_samples, input_dim)

    # 你的原型里 compute_uncertainty_ranking 需要 7 个参数
    original_uncertainties, original_positions = compute_uncertainty_ranking(
        state, model_a, target_tensor, "mlp", None, None, input_dim
    )

    x_adv_np = modify_samples_with_random_bits_for_training(
        state, x_selected=np.array(target_samples, copy=True),
        num_features_to_modify=num_features_to_modify, seed=seed
    )
    state.setdefault("adv_modified_cache", {})[month] = x_adv_np

    modified_tensor = torch.FloatTensor(x_adv_np).to(state["device"])
    modified_uncertainties, modified_positions = compute_uncertainty_ranking(
        state, model_a, modified_tensor, "mlp", None, None, input_dim
    )

    x_np = np.asarray(target_samples)
    total_mods = int(len(x_np) * min(num_features_to_modify, x_np.shape[1])) if x_np.ndim == 2 and len(x_np) > 0 else 0
    dummy_shap = np.zeros_like(x_np, dtype=np.float32)

    results = analyze_ranking_changes(
        state=state,
        month=month,
        target_labels=np.asarray(target_labels),
        original_uncertainties=original_uncertainties,
        modified_uncertainties=modified_uncertainties,
        original_positions=original_positions,
        modified_positions=modified_positions,
        shap_values=dummy_shap,
        modification_info={
            "total_modifications": total_mods,
            "flip_0_to_1": "N/A",
            "flip_1_to_0": "N/A",
            "actual_feature_changes": total_mods,
        },
    )
    save_monthly_report(state, month, results)
    return results


def train_initial_ctx(state: Dict, cum_x: np.ndarray, cum_y: np.ndarray, args) -> Dict:
    input_dim = cum_x.shape[1]
    train_dual_models_mlp(
        state, cum_x, cum_y, input_dim,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate
    )
    return {"input_dim": input_dim, "h": None, "w": None}


def record_cumulative_with_current_model(state: Dict, args, current_test_month: str, months_to_eval: List[str], ctx: Dict, tracker):
    model = MLPNet(forward_passes=50, mode="point", input_dim=ctx["input_dim"]).to(state["device"])
    model.load_state_dict(torch.load(state["model_a_path"], map_location=state["device"]))
    model.eval()

    all_sample_ids, all_preds, all_labels, all_fams = [], [], [], []
    for mon in months_to_eval:
        try:
            x, y, y_mal_family = load_range_dataset_w_benign(mon, folder="data/" + args.dataset)
            if state.get("use_scaler", False) and ("std_scaler" in state):
                x = state["std_scaler"].transform(x)

            y_bin = np.where(y != 0, 1, 0)
            fam_full_arr = family_full(y_bin, y_mal_family)

            data_tensor = torch.FloatTensor(x).to(state["device"])
            with torch.no_grad():
                preds = torch.argmax(model(data_tensor), dim=1).cpu().numpy()

            all_sample_ids.extend([f"{mon}_idx_{i}" for i in range(len(y_bin))])
            all_preds.extend(preds.tolist())
            all_labels.extend(y_bin.tolist())
            all_fams.extend(fam_full_arr.tolist())
        except Exception as e:
            log(state, f"[CUM] {mon} 推理失败: {e}")

    if all_sample_ids:
        record_misclassification_only(
            tracker, current_test_month,
            np.array(all_sample_ids), np.array(all_preds), np.array(all_labels),
            sample_families=all_fams
        )


def select_benign_random_indices(y_bin: np.ndarray, k: int, month: str, seed: int = 42) -> np.ndarray:
    benign_idx = np.where(y_bin == 0)[0]
    if len(benign_idx) == 0:
        raise ValueError(f"{month} 无良性样本可选")
    k_eff = min(max(1, int(k)), len(benign_idx))
    month_key = int(month.replace("-", ""))
    rng = np.random.default_rng(seed + month_key)
    return rng.choice(benign_idx, size=k_eff, replace=False)


def select_random_then_filter_benign(y_bin: np.ndarray, k: int, month: str, seed: int = 42):
    """
    先全样本随机选 k，再过滤恶意，仅保留良性。
    返回: (idx_all_selected, idx_benign_after_filter)
    """
    n_all = len(y_bin)
    if n_all == 0:
        raise ValueError(f"{month} 无样本可选")

    k_eff = min(max(1, int(k)), n_all)
    month_key = int(month.replace("-", ""))
    rng = np.random.default_rng(seed + month_key)

    idx_all = rng.choice(n_all, size=k_eff, replace=False)
    idx_benign = idx_all[y_bin[idx_all] == 0]
    return idx_all, idx_benign


def run_pipeline_global(
    state: Dict, reuse_idx: Optional[Dict], record_new_fams: bool,
    x_base: np.ndarray, y_base_bin: np.ndarray, test_months: List[str], seen_families_seed: set,
    args, tracker_adv
):
    cum_x, cum_y = x_base.copy(), y_base_bin.copy()

    if state.get("use_scaler", False):
        if "std_scaler" not in state:
            state["std_scaler"] = preprocessing.StandardScaler().fit(cum_x)
        cum_x = state["std_scaler"].transform(cum_x)

    ctx = train_initial_ctx(state, cum_x, cum_y, args)
    metrics_per_test_month, selected_idx_map = {}, {}
    local_seen = set(seen_families_seed)
    selected_family_records, full_new_family_records = [], []

    first_month = test_months[0]
    metrics_per_test_month[first_month] = evaluate_month_metrics(
        state=state, args=args, month=first_month,
        model_type=args.model_type, input_dim=ctx["input_dim"], with_families=True,
    )

    for i in range(len(test_months) - 1):
        cur_month, next_month = test_months[i], test_months[i + 1]

        x_m, y_m, y_mal_family = load_range_dataset_w_benign(cur_month, folder="data/" + args.dataset)
        if state.get("use_scaler", False) and ("std_scaler" in state):
            x_m = state["std_scaler"].transform(x_m)
        y_m_bin = np.where(y_m != 0, 1, 0)
        y_m_family_full = family_full(y_m_bin, y_mal_family)

        fam_set_cur = set(f for f in y_m_family_full if str(f).lower() not in ["benign", "unknown"])
        new_in_cur = sorted(f for f in fam_set_cur if f not in local_seen)

        if reuse_idx is None:
            idx_all, idx = select_random_then_filter_benign(y_m_bin, args.target_samples, cur_month, args.seed)
            selected_idx_map[cur_month] = idx
            indices = idx
            log(state, f"[SELECT C1->C2] {cur_month}: 先随机选={len(idx_all)}，过滤恶意后良性={len(indices)}")
        else:
            indices = reuse_idx[cur_month]

        x_sel, y_sel = x_m[indices], y_m_bin[indices]

        if record_new_fams:
            sel_fams = y_m_family_full[indices]
            for local_pos, (orig_idx, fam_name, lbl) in enumerate(zip(indices, sel_fams, y_sel)):
                fam_str = str(fam_name)
                is_new = (fam_str.lower() not in ["benign", "unknown"]) and (fam_str in new_in_cur)
                selected_family_records.append({
                    "month": cur_month, "sample_month_index": int(orig_idx), "rank_in_selection": local_pos,
                    "family": fam_str, "is_new_family": int(is_new), "label_binary": int(lbl),
                    "pipeline": "ADV",
                })

        run_random_adversarial_experiment(
            state=state, month=cur_month,
            target_samples=x_sel, target_labels=y_sel,
            input_dim=ctx["input_dim"],
            num_features_to_modify=args.num_features_to_modify,
            seed=args.seed
        )
        x_to_add = state.get("adv_modified_cache", {}).pop(cur_month, x_sel)

        cum_x = np.vstack([cum_x, x_to_add])
        cum_y = np.hstack([cum_y, y_sel])
        ctx = train_initial_ctx(state, cum_x, cum_y, args)

        metrics_per_test_month[next_month] = evaluate_month_metrics(
            state=state, args=args, month=next_month,
            model_type=args.model_type, input_dim=ctx["input_dim"], with_families=True,
        )
        record_cumulative_with_current_model(state, args, cur_month, test_months[:i + 1], ctx, tracker_adv)

        local_seen.update(fam_set_cur)
        for fam in new_in_cur:
            full_new_family_records.append({"test_month": cur_month, "family": fam})

    # 最后一个月
    last_month = test_months[-1]
    x_last, y_last, y_mal_family_last = load_range_dataset_w_benign(last_month, folder="data/" + args.dataset)
    if state.get("use_scaler", False) and ("std_scaler" in state):
        x_last = state["std_scaler"].transform(x_last)
    y_last_bin = np.where(y_last != 0, 1, 0)

    if reuse_idx is None:
        idx_all, idx = select_random_then_filter_benign(y_last_bin, args.target_samples, last_month, args.seed)
        selected_idx_map[last_month] = idx
        indices = idx
        log(state, f"[SELECT C1->C2] {last_month}: 先随机选={len(idx_all)}，过滤恶意后良性={len(indices)}")
    else:
        indices = reuse_idx[last_month]

    x_sel_last, y_sel_last = x_last[indices], y_last_bin[indices]

    run_random_adversarial_experiment(
        state=state, month=last_month,
        target_samples=x_sel_last, target_labels=y_sel_last,
        input_dim=ctx["input_dim"],
        num_features_to_modify=args.num_features_to_modify,
        seed=args.seed
    )
    x_to_add_last = state.get("adv_modified_cache", {}).pop(last_month, x_sel_last)

    cum_x = np.vstack([cum_x, x_to_add_last])
    cum_y = np.hstack([cum_y, y_sel_last])
    ctx = train_initial_ctx(state, cum_x, cum_y, args)
    record_cumulative_with_current_model(state, args, last_month, test_months, ctx, tracker_adv)

    return metrics_per_test_month, selected_idx_map, local_seen, selected_family_records, full_new_family_records


def main():
    parser = argparse.ArgumentParser(description="仅良性随机选样 + random扰动（ADV-only）")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--model_type", type=str, default="mlp", choices=["mlp"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.0005)

    parser.add_argument("--dataset", type=str, default="gen_apigraph_drebin")
    parser.add_argument("--base_data_range", type=str, default="2012-01to2012-12")
    parser.add_argument("--target_samples", type=int, default=200)
    parser.add_argument("--num_features_to_modify", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dataset == "gen_apigraph_drebin":
        test_months = [f"{y}-{m:02d}" for y in range(2013, 2019) for m in range(1, 13)]
    elif args.dataset == "gen_androzoo_drebin":
        test_months = [f"{y}-{m:02d}" for y in range(2020, 2022) for m in range(1, 13)]
    elif args.dataset == "BODMAS":
        test_months = [f"2019-{m:02d}" for m in range(10, 13)] + [f"2020-{m:02d}" for m in range(1, 10)]
    else:
        raise ValueError(f"不支持的数据集: {args.dataset}")

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    if args.output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"result/random_benign_only_{args.dataset}_{args.model_type}_{args.num_features_to_modify}bits_{ts}"

    state = init_state(args.device, args.model_type, args.output_dir)

    x_base, y_base, y_base_family = load_range_dataset_w_benign(args.base_data_range, folder="data/" + args.dataset)
    y_base_bin = np.where(y_base != 0, 1, 0)
    state["x_base"] = x_base
    state["y_base_multi"] = family_full(y_base_bin, y_base_family)
    state["use_scaler"] = (args.dataset == "BODMAS")

    tracker_adv = init_tracker(
        os.path.join(state["output_dir"], "cum_track_adv"),
        dataset_name=f"{state['model_type']}_cumtrack_ADV"
    )

    base_fams = to_family_list(y_base_family)
    seen_families = set(str(f) for f in base_fams if str(f).strip() and str(f).lower() not in ["benign", "unknown"])

    adv_metrics, _, _, adv_sel_records, _ = run_pipeline_global(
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

    perf_df = save_adv_only_outputs(state, adv_metrics, adv_sel_records)
    log(state, f"平均(ADV) F1={perf_df['f1_adv'].mean():.4f}")

    generate_report(tracker_adv)
    generate_lifecycle_report(tracker_adv)
    generate_family_mis_report(tracker_adv)


if __name__ == "__main__":
    main()
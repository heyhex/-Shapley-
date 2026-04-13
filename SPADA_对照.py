import os
import argparse
from datetime import datetime
from typing import Dict, List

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
from sample_selectors import select_samples_by_strategy
from train import train_dual_models_mlp
from experiment_common import (
    init_state,
    log,
    family_full,
    evaluate_month_metrics,
)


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
    folder_path = "data/" + args.dataset

    for mon in months_to_eval:
        try:
            x, y, y_mal_family = load_range_dataset_w_benign(mon, folder=folder_path)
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


def select_indices_by_strategy_no_filter(
    state: Dict,
    args,
    x_all: np.ndarray,
    y_all_bin: np.ndarray,
    model_path: str,
    ctx: Dict,
    x_base: np.ndarray,
):
    """CLEAN-only: 在全样本直接选 target_samples，不做良性过滤。"""
    n_all = len(x_all)
    if n_all == 0:
        raise ValueError("当前月份无样本，无法选样")

    k = min(int(args.target_samples), n_all)
    idx, _, _, _ = select_samples_by_strategy(
        strategy=args.selection_strategy,
        model_path=model_path,
        x_data=x_all,
        y_data=y_all_bin,
        device=state["device"],
        k=k,
        model_type=args.model_type,
        h=ctx.get("h"),
        w=ctx.get("w"),
        input_dim=ctx.get("input_dim") or x_base.shape[1],
        forward_passes=getattr(args, "forward_passes", 50),
        num_classes=2,
        x_ref=state.get("std_scaler").transform(state["x_base"]) if (state.get("use_scaler", False) and "std_scaler" in state) else state.get("x_base"),
        y_ref_family=state.get("y_base_multi"),
    )
    log(state, f"[SELECT-ALL] 全样本选出 {len(idx)} / {n_all} (target={k})")
    return idx


def run_clean_pipeline_once(state: Dict, x_base: np.ndarray, y_base_bin: np.ndarray, test_months: List[str], args):
    folder_path = "data/" + args.dataset
    cum_x, cum_y = x_base.copy(), y_base_bin.copy()

    if state.get("use_scaler", False):
        if "std_scaler" not in state:
            state["std_scaler"] = preprocessing.StandardScaler().fit(cum_x)
        cum_x = state["std_scaler"].transform(cum_x)

    ctx = train_initial_ctx(state, cum_x, cum_y, args)

    metrics_per_test_month = {}
    selected_idx_map = {}

    first_month = test_months[0]
    metrics_per_test_month[first_month] = evaluate_month_metrics(
        state=state,
        args=args,
        month=first_month,
        model_type=args.model_type,
        input_dim=ctx["input_dim"],
        with_families=True,
    )
    m0 = metrics_per_test_month[first_month]
    print(f"[EVAL] {first_month} | F1={m0.get('f1', np.nan):.4f} ACC={m0.get('acc', np.nan):.4f} LOSS={m0.get('loss', np.nan):.6f}", flush=True)
    log(state, f"[EVAL] {first_month} | F1={m0.get('f1', np.nan):.4f} ACC={m0.get('acc', np.nan):.4f} LOSS={m0.get('loss', np.nan):.6f}")

    tracker_clean = init_tracker(
        os.path.join(state["output_dir"], "cum_track_clean"),
        dataset_name=f"{state['model_type']}_cumtrack_CLEAN_ONLY",
    )

    for i in range(len(test_months) - 1):
        cur_month, next_month = test_months[i], test_months[i + 1]

        x_m, y_m, _ = load_range_dataset_w_benign(cur_month, folder=folder_path)
        if state.get("use_scaler", False) and ("std_scaler" in state):
            x_m = state["std_scaler"].transform(x_m)
        y_m_bin = np.where(y_m != 0, 1, 0)

        idx = select_indices_by_strategy_no_filter(
            state=state, args=args, x_all=x_m, y_all_bin=y_m_bin,
            model_path=state["model_a_path"], ctx=ctx, x_base=x_base
        )
        selected_idx_map[cur_month] = idx

        cum_x = np.vstack([cum_x, x_m[idx]])
        cum_y = np.hstack([cum_y, y_m_bin[idx]])

        ctx = train_initial_ctx(state, cum_x, cum_y, args)

        metrics_per_test_month[next_month] = evaluate_month_metrics(
            state=state,
            args=args,
            month=next_month,
            model_type=args.model_type,
            input_dim=ctx["input_dim"],
            with_families=True,
        )
        mn = metrics_per_test_month[next_month]
        print(f"[EVAL] {next_month} | F1={mn.get('f1', np.nan):.4f} ACC={mn.get('acc', np.nan):.4f} LOSS={mn.get('loss', np.nan):.6f}", flush=True)
        log(state, f"[EVAL] {next_month} | F1={mn.get('f1', np.nan):.4f} ACC={mn.get('acc', np.nan):.4f} LOSS={mn.get('loss', np.nan):.6f}")

        record_cumulative_with_current_model(state, args, cur_month, test_months[:i + 1], ctx, tracker_clean)

    # 最后一个月也纳入重训与累积追踪
    last_month = test_months[-1]
    x_last, y_last, _ = load_range_dataset_w_benign(last_month, folder=folder_path)
    if state.get("use_scaler", False) and ("std_scaler" in state):
        x_last = state["std_scaler"].transform(x_last)
    y_last_bin = np.where(y_last != 0, 1, 0)

    idx_last = select_indices_by_strategy_no_filter(
        state=state, args=args, x_all=x_last, y_all_bin=y_last_bin,
        model_path=state["model_a_path"], ctx=ctx, x_base=x_base
    )
    selected_idx_map[last_month] = idx_last

    cum_x = np.vstack([cum_x, x_last[idx_last]])
    cum_y = np.hstack([cum_y, y_last_bin[idx_last]])
    ctx = train_initial_ctx(state, cum_x, cum_y, args)
    record_cumulative_with_current_model(state, args, last_month, test_months, ctx, tracker_clean)

    # 保存结果
    perf_rows = []
    for m in sorted(metrics_per_test_month.keys()):
        r = metrics_per_test_month[m]

        tp = r.get("tp", np.nan)
        tn = r.get("tn", np.nan)
        fp = r.get("fp", np.nan)
        fn = r.get("fn", np.nan)

        fnr = (fn / (tp + fn)) if np.isfinite(tp) and np.isfinite(fn) and (tp + fn) > 0 else np.nan
        fpr = (fp / (fp + tn)) if np.isfinite(fp) and np.isfinite(tn) and (fp + tn) > 0 else np.nan

        perf_rows.append({
            "test_month": m,
            "f1_clean": r.get("f1", np.nan),
            "acc_clean": r.get("acc", np.nan),
            "loss_clean": r.get("loss", np.nan),

            "tp_clean": tp,
            "tn_clean": tn,
            "fp_clean": fp,
            "fn_clean": fn,
            "precision_clean": r.get("precision", np.nan),
            "recall_clean": r.get("recall", np.nan),

            "fnr_clean": fnr,
            "fpr_clean": fpr,
        })

    out_data = os.path.join(state["output_dir"], "data")
    os.makedirs(out_data, exist_ok=True)
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(
        os.path.join(out_data, "performance_clean_only.csv"),
        index=False,
        encoding="utf-8-sig"
    )
    print("\n[SUMMARY] performance_clean_only.csv")
    print(perf_df.to_string(index=False), flush=True)

    generate_report(tracker_clean)
    generate_lifecycle_report(tracker_clean)
    generate_family_mis_report(tracker_clean)

    log(state, f"[DONE] CLEAN-only 完成，输出目录: {state['output_dir']}")


def main():
    parser = argparse.ArgumentParser(description="CLEAN-only: 全样本选择器选样 + 重训（无良性约束）")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output_dir", type=str, default=None)

    parser.add_argument("--model_type", type=str, default="mlp", choices=["mlp"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.0005)

    parser.add_argument("--dataset", type=str, default="gen_apigraph_drebin")
    parser.add_argument("--base_data_range", type=str, default="2012-01to2012-12")
    parser.add_argument("--target_samples", type=int, default=200)
    parser.add_argument(
        "--selection_strategy",
        type=str,
        default="entropy",
        choices=["entropy", "ep_al_ratio", "bald", "uncertainty", "cade", "coreset", "pseudo_loss"],
    )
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
        args.output_dir = f"result/clean_once_{args.dataset}_{args.model_type}_{args.selection_strategy}_{ts}"

    state = init_state(args.device, args.model_type, args.output_dir)

    folder_path = "data/" + args.dataset
    x_base, y_base, y_base_family = load_range_dataset_w_benign(args.base_data_range, folder=folder_path)
    y_base_bin = np.where(y_base != 0, 1, 0)
    state["x_base"] = x_base
    state["y_base_multi"] = family_full(y_base_bin, y_base_family)
    state["use_scaler"] = (args.dataset == "BODMAS")

    run_clean_pipeline_once(state, x_base, y_base_bin, test_months, args)


if __name__ == "__main__":
    main()
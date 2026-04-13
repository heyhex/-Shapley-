import os
import json
from datetime import datetime
from typing import Dict, List
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from models import Net, MLPNet
from data import reshape_1d_to_2d, load_range_dataset_w_benign


def setup_directories(state: Dict):
    dirs = [
        state["output_dir"],
        os.path.join(state["output_dir"], "models"),
        os.path.join(state["output_dir"], "reports"),
        os.path.join(state["output_dir"], "plots"),
        os.path.join(state["output_dir"], "data"),
        os.path.join(state["output_dir"], "logs"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def log(state: Dict, message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] [SHAP Adversarial] {message}"
    print(log_message)
    if state.get("logger"):
        state["logger"].info(log_message)
    log_file = os.path.join(state["output_dir"], "logs", "shap_adversarial.log")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_message + "\n")


def init_state(device: str, model_type: str, output_dir: str, base_logger=None) -> Dict:
    state = {
        "device": device,
        "model_type": model_type.lower(),
        "output_dir": output_dir,
        "logger": base_logger,
        "model_a_path": None,
        "model_b_path": None,
        "experiment_results": {},
        "adv_modified_cache": {},
    }
    setup_directories(state)
    log(state, "实验初始化完成")
    log(state, f"模型类型: {state['model_type'].upper()}")
    log(state, f"输出目录: {state['output_dir']}")
    log(state, f"设备: {state['device']}")
    return state


def to_family_list(fams) -> List:
    if fams is None:
        return []
    if isinstance(fams, np.ndarray):
        return fams.astype(object).ravel().tolist()
    try:
        return list(fams)
    except Exception:
        return [str(fams)]


def family_full(y_bin: np.ndarray, y_mal_family, benign_label="benign", unknown_label="unknown") -> np.ndarray:
    y_bin = np.asarray(y_bin)
    if y_mal_family is None:
        return np.array([unknown_label] * len(y_bin))
    pos_idx = np.where(y_bin == 1)[0]
    fam_full = np.array([benign_label] * len(y_bin))
    if len(pos_idx) == len(y_mal_family):
        fam_full[pos_idx] = np.asarray(y_mal_family)
    else:
        fam_full = np.array([unknown_label] * len(y_bin))
        n = min(len(pos_idx), len(y_mal_family))
        if n > 0:
            fam_full[pos_idx[:n]] = np.asarray(y_mal_family)[:n]
    return fam_full


def load_cnn_models(state: Dict, target_samples, h, w):
    x_processed, _, _ = reshape_1d_to_2d(target_samples)
    target_tensor = torch.FloatTensor(x_processed.transpose(0, 3, 1, 2)).to(state["device"])
    model_a = Net(forward_passes=50, mode="point", input_size=(h, w)).to(state["device"])
    model_b = Net(forward_passes=50, mode="point", input_size=(h, w)).to(state["device"])
    model_a.load_state_dict(torch.load(state["model_a_path"], map_location=state["device"]))
    model_b.load_state_dict(torch.load(state["model_b_path"], map_location=state["device"]))
    model_a.eval(); model_b.eval()
    return model_a, model_b, target_tensor


def load_mlp_models(state: Dict, target_samples, input_dim):
    target_tensor = torch.FloatTensor(target_samples).to(state["device"])
    model_a = MLPNet(forward_passes=50, mode="point", input_dim=input_dim).to(state["device"])
    model_b = MLPNet(forward_passes=50, mode="point", input_dim=input_dim).to(state["device"])
    model_a.load_state_dict(torch.load(state["model_a_path"], map_location=state["device"]))
    model_b.load_state_dict(torch.load(state["model_b_path"], map_location=state["device"]))
    model_a.eval(); model_b.eval()
    return model_a, model_b, target_tensor


def load_mlp_shap_models(state: Dict, target_samples, input_dim):
    target_tensor = torch.FloatTensor(target_samples).to(state["device"])
    model_a = MLPNet(forward_passes=50, mode="total_entropy", input_dim=input_dim).to(state["device"])
    model_b = MLPNet(forward_passes=50, mode="total_entropy", input_dim=input_dim).to(state["device"])
    model_a.load_state_dict(torch.load(state["model_a_path"], map_location=state["device"]))
    model_b.load_state_dict(torch.load(state["model_b_path"], map_location=state["device"]))
    model_a.eval(); model_b.eval()
    return model_a, model_b, target_tensor


def compute_uncertainty_ranking(state: Dict, model, data_tensor, model_type, h, w, input_dim):
    with torch.no_grad():
        if model_type == "cnn":
            m = Net(forward_passes=50, mode="total_entropy", input_size=(h, w)).to(state["device"])
        else:
            m = MLPNet(forward_passes=50, mode="total_entropy", input_dim=input_dim).to(state["device"])
        m.load_state_dict(model.state_dict())
        m.eval()
        uncertainties = m(data_tensor).cpu().numpy().flatten()
        ranking = np.argsort(-uncertainties)
        positions = np.empty_like(ranking)
        positions[ranking] = np.arange(len(ranking))
        return uncertainties, positions


def compute_shap_values(
    state: Dict,
    model,
    target_tensor,
    background_samples_count: int,
    y_for_bg=None,
    force_class_balance: bool = True
):
    model.eval()
    n = len(target_tensor)
    bg = max(1, int(background_samples_count))

    if force_class_balance and y_for_bg is not None:
        y_np = np.asarray(y_for_bg).astype(int).reshape(-1)
        if len(y_np) != n:
            raise ValueError(f"y_for_bg长度({len(y_np)})与target_tensor长度({n})不一致")

        idx0 = np.where(y_np == 0)[0]
        idx1 = np.where(y_np == 1)[0]

        if len(idx0) > 0 and len(idx1) > 0 and bg >= 2:
            n0 = min(len(idx0), bg // 2)
            n1 = min(len(idx1), bg - n0)

            # 防止其中一类被分到0
            if n0 == 0:
                n0, n1 = 1, min(len(idx1), bg - 1)
            if n1 == 0:
                n1, n0 = 1, min(len(idx0), bg - 1)

            s0 = np.random.choice(idx0, n0, replace=False)
            s1 = np.random.choice(idx1, n1, replace=False)
            bg_idx = np.concatenate([s0, s1])

            # 若还没凑满bg，补随机
            if len(bg_idx) < bg:
                rest = np.setdiff1d(np.arange(n), bg_idx, assume_unique=False)
                add_k = min(bg - len(bg_idx), len(rest))
                if add_k > 0:
                    add_idx = np.random.choice(rest, add_k, replace=False)
                    bg_idx = np.concatenate([bg_idx, add_idx])
        else:
            # 单类或样本过少，回退随机
            bg_idx = np.random.choice(n, bg, replace=False)
    else:
        bg_idx = np.random.choice(n, bg, replace=False)

    background_data = target_tensor[bg_idx]
    explainer = shap.GradientExplainer(model, background_data)
    log(state, f"解释器: GradientExplainer, bg={bg}, class_balance={force_class_balance}")
    vals = explainer.shap_values(target_tensor)
    log(state, f"SHAP值形状: {getattr(vals, 'shape', type(vals))}")
    return vals


def random_select_indices(n_samples: int, k: int, month: str, seed: int = 42) -> np.ndarray:
    k_eff = min(max(1, int(k)), int(n_samples))
    month_key = int(month.replace("-", ""))
    rng = np.random.default_rng(seed + month_key)
    return rng.choice(n_samples, size=k_eff, replace=False)


def compute_family_metrics_internal(y_true_binary, y_pred_binary, y_family, skip_benign=True):
    """
    仅在 family 内部统计 tp/fn，fp=0；precision=1 或 0；recall=tp/(tp+fn)；f1按此计算
    """
    y_true_binary = np.asarray(y_true_binary)
    y_pred_binary = np.asarray(y_pred_binary)
    y_family = np.asarray(y_family)
    results = []
    families = np.unique(y_family)
    for fam in families:
        fam_mask = (y_family == fam)
        support = int(fam_mask.sum())
        if support == 0:
            continue
        fam_str = str(fam)
        if skip_benign and fam_str.lower() in ['benign', 'unknown']:
            continue
        tp = int(((y_pred_binary == 1) & fam_mask).sum())
        fn = int(((y_pred_binary == 0) & fam_mask).sum())
        fp = 0
        if tp == 0:
            precision = 0.0
            recall = 0.0
            f1 = 0.0
        else:
            precision = 1.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        results.append({
            'family': fam_str,
            'support': support,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
    return results


def evaluate_month_metrics(state: Dict, args, month: str, model_type: str, input_dim=None, h=None, w=None, with_families=False):
    folder_path = 'data/' + args.dataset
    x, y, y_mal_family = load_range_dataset_w_benign(month, folder=folder_path)

    # 仅 BODMAS 做归一化（沿用 state 中 scaler）
    if state.get('use_scaler', False) and ('std_scaler' in state):
        x = state['std_scaler'].transform(x)

    y_true_binary = np.where(y != 0, 1, 0)
    y_family_full = family_full(y_true_binary, y_mal_family)

    if model_type == 'cnn':
        x_proc, _, _ = reshape_1d_to_2d(x)
        data_tensor = torch.FloatTensor(x_proc.transpose(0, 3, 1, 2)).to(state['device'])
        model = Net(forward_passes=50, mode='point', input_size=(h, w)).to(state['device'])
    else:
        data_tensor = torch.FloatTensor(x).to(state['device'])
        model = MLPNet(forward_passes=50, mode='point', input_dim=input_dim).to(state['device'])

    model.load_state_dict(torch.load(state['model_a_path'], map_location=state['device']))
    model.eval()

    with torch.no_grad():
        logits = model(data_tensor)
        y_true_t = torch.LongTensor(y_true_binary).to(state['device'])
        loss = F.cross_entropy(logits, y_true_t).item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    acc = float((preds == y_true_binary).mean())
    f1 = float(f1_score(y_true_binary, preds))
    tp = int(((preds == 1) & (y_true_binary == 1)).sum())
    tn = int(((preds == 0) & (y_true_binary == 0)).sum())
    fp = int(((preds == 1) & (y_true_binary == 0)).sum())
    fn = int(((preds == 0) & (y_true_binary == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    result = {
        'f1': f1, 'acc': acc, 'loss': loss,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall
    }
    if with_families:
        result['family_metrics'] = compute_family_metrics_internal(y_true_binary, preds, y_family_full)
    return result


def analyze_ranking_changes(state: Dict, month: str, target_labels,
                            original_uncertainties, modified_uncertainties,
                            original_positions, modified_positions, shap_values, modification_info):
    ranking_changes = modified_positions - original_positions

    affected_samples = int(np.sum(ranking_changes != 0))
    unchanged_samples = int(len(target_labels) - affected_samples)
    improved_samples = int(np.sum(ranking_changes < 0))
    declined_samples = int(np.sum(ranking_changes > 0))

    avg_ranking_change = float(np.mean(np.abs(ranking_changes)))
    max_ranking_change = int(np.max(np.abs(ranking_changes))) if len(ranking_changes) else 0
    std_ranking_change = float(np.std(ranking_changes)) if len(ranking_changes) else 0.0
    effect_rate = float(affected_samples / len(target_labels)) if len(target_labels) > 0 else 0.0

    detailed_samples = []
    for i in range(len(target_labels)):
        shap_imp = (
            float(np.sum(np.abs(shap_values[i])))
            if not isinstance(shap_values, list)
            else float(np.sum([np.sum(np.abs(sv[i])) for sv in shap_values]))
        )
        detailed_samples.append({
            "sample_id": int(i),
            "true_label": int(target_labels[i]),
            "original_uncertainty": float(original_uncertainties[i]),
            "modified_uncertainty": float(modified_uncertainties[i]),
            "uncertainty_change": float(modified_uncertainties[i] - original_uncertainties[i]),
            "original_position": int(original_positions[i]),
            "modified_position": int(modified_positions[i]),
            "ranking_change": int(ranking_changes[i]),
            "shap_importance": shap_imp,
        })

    return {
        "month": month,
        "timestamp": datetime.now().isoformat(),
        "total_samples": int(len(target_labels)),
        "affected_samples": affected_samples,
        "unchanged_samples": unchanged_samples,
        "improved_samples": improved_samples,
        "declined_samples": declined_samples,
        "effect_rate": effect_rate,
        "avg_ranking_change": avg_ranking_change,
        "max_ranking_change": max_ranking_change,
        "std_ranking_change": std_ranking_change,
        "detailed_samples": detailed_samples,
        "class_distribution": {
            "benign": int(np.sum(target_labels == 0)),
            "malicious": int(np.sum(target_labels == 1)),
        },
        "modification_info": modification_info,
    }


def save_monthly_report(state: Dict, month: str, results: Dict):
    report_path = os.path.join(state["output_dir"], "reports", f"shap_adversarial_{month}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"SHAP对抗实验报告 - 月份 {month}\n")
        f.write(f"{'='*80}\n")
        f.write(f"生成时间: {results['timestamp']}\n")
        f.write(f"模型类型: {state['model_type'].upper()}\n\n")

        mod_info = results.get("modification_info", {})
        f.write("特征修改统计:\n")
        f.write(f"  总修改特征数: {mod_info.get('total_modifications', 'N/A')}\n")
        f.write(f"  0->1 翻转数: {mod_info.get('flip_0_to_1', 'N/A')}\n")
        f.write(f"  1->0 翻转数: {mod_info.get('flip_1_to_0', 'N/A')}\n")
        f.write(f"  实际改变特征数: {mod_info.get('actual_feature_changes', 'N/A')}\n\n")

    json_path = os.path.join(state["output_dir"], "data", f"shap_adversarial_{month}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(state["output_dir"], "data", f"shap_adversarial_{month}.csv")
    pd.DataFrame(results["detailed_samples"]).to_csv(csv_path, index=False, encoding="utf-8-sig")

    log(state, f"月份 {month} 报告已保存: {report_path}")
    log(state, f"月份 {month} JSON已保存: {json_path}")
    log(state, f"月份 {month} CSV已保存: {csv_path}")


import os
import numpy as np
import pandas as pd

def build_perf_adv_clean_df(adv_metrics: dict, clean_metrics: dict) -> pd.DataFrame:
    months_eval = sorted(adv_metrics.keys())
    rows = []
    for m in months_eval:
        ra = adv_metrics.get(m, {})
        rc = clean_metrics.get(m, {})
        rows.append({
            'test_month': m,
            'f1_adv': ra.get('f1', np.nan), 'acc_adv': ra.get('acc', np.nan), 'loss_adv': ra.get('loss', np.nan),
            'tp_adv': ra.get('tp', np.nan), 'tn_adv': ra.get('tn', np.nan), 'fp_adv': ra.get('fp', np.nan), 'fn_adv': ra.get('fn', np.nan),
            'prec_adv': ra.get('precision', np.nan), 'recall_adv': ra.get('recall', np.nan),
            'f1_clean': rc.get('f1', np.nan), 'acc_clean': rc.get('acc', np.nan), 'loss_clean': rc.get('loss', np.nan),
            'tp_clean': rc.get('tp', np.nan), 'tn_clean': rc.get('tn', np.nan), 'fp_clean': rc.get('fp', np.nan), 'fn_clean': rc.get('fn', np.nan),
            'diff_f1': ra.get('f1', np.nan) - rc.get('f1', np.nan),
            'diff_acc': ra.get('acc', np.nan) - rc.get('acc', np.nan),
            'diff_loss': ra.get('loss', np.nan) - rc.get('loss', np.nan),
            'diff_prec': ra.get('precision', np.nan) - rc.get('precision', np.nan),
            'diff_recall': ra.get('recall', np.nan) - rc.get('recall', np.nan),
            'diff_tp': ra.get('tp', np.nan) - rc.get('tp', np.nan),
            'diff_fn': ra.get('fn', np.nan) - rc.get('fn', np.nan),
        })
    return pd.DataFrame(rows)

def build_family_adv_clean_df(adv_metrics: dict, clean_metrics: dict) -> pd.DataFrame:
    months_eval = sorted(adv_metrics.keys())
    rows = []
    for m in months_eval:
        adv_fams = {d['family']: d for d in adv_metrics[m].get('family_metrics', [])}
        clean_fams = {d['family']: d for d in clean_metrics[m].get('family_metrics', [])}
        for fam in sorted(set(adv_fams) | set(clean_fams)):
            a = adv_fams.get(fam, {})
            c = clean_fams.get(fam, {})
            rows.append({
                'test_month': m, 'family': fam,
                'support_adv': a.get('support', 0), 'support_clean': c.get('support', 0),
                'f1_adv': a.get('f1', np.nan), 'precision_adv': a.get('precision', np.nan), 'recall_adv': a.get('recall', np.nan),
                'f1_clean': c.get('f1', np.nan), 'precision_clean': c.get('precision', np.nan), 'recall_clean': c.get('recall', np.nan),
                'diff_f1': a.get('f1', np.nan) - c.get('f1', np.nan),
                'diff_precision': a.get('precision', np.nan) - c.get('precision', np.nan),
                'diff_recall': a.get('recall', np.nan) - c.get('recall', np.nan),
                'tp_adv': a.get('tp', np.nan), 'fp_adv': a.get('fp', np.nan), 'fn_adv': a.get('fn', np.nan),
                'tp_clean': c.get('tp', np.nan), 'fp_clean': c.get('fp', np.nan), 'fn_clean': c.get('fn', np.nan),
            })
    return pd.DataFrame(rows)

def save_summary_outputs(state: dict, adv_metrics: dict, clean_metrics: dict, adv_sel_records: list, clean_sel_records: list):
    data_dir = os.path.join(state['output_dir'], 'data')
    os.makedirs(data_dir, exist_ok=True)

    sel_df = pd.concat(
        [pd.DataFrame(adv_sel_records), pd.DataFrame(clean_sel_records)],
        ignore_index=True
    ) if (adv_sel_records or clean_sel_records) else pd.DataFrame()
    if not sel_df.empty:
        sel_df.to_csv(os.path.join(data_dir, 'selected_samples_new_families.csv'), index=False, encoding='utf-8-sig')

    perf_df = build_perf_adv_clean_df(adv_metrics, clean_metrics)
    perf_df.to_csv(os.path.join(data_dir, 'perf_adv_vs_clean.csv'), index=False, encoding='utf-8-sig')

    fam_df = build_family_adv_clean_df(adv_metrics, clean_metrics)
    fam_df.to_csv(os.path.join(data_dir, 'perf_adv_vs_clean_family.csv'), index=False, encoding='utf-8-sig')

    return perf_df, fam_df, sel_df

def export_new_family_fn(state: dict, selected_family_df: pd.DataFrame, fam_df: pd.DataFrame):
    if selected_family_df is None or selected_family_df.empty:
        return
    new_fam_first = selected_family_df[
        (selected_family_df['is_new_family'] == 1) & (selected_family_df['pipeline'] == 'ADV')
    ][['month', 'family']].drop_duplicates().rename(columns={'month': 'test_month'})
    if new_fam_first.empty:
        return

    merge_cols = ['test_month', 'family']
    fam_pick_cols = merge_cols + ['support_adv', 'support_clean', 'fn_adv', 'fn_clean']
    out = new_fam_first.merge(fam_df[fam_pick_cols], on=merge_cols, how='left')
    out['delta_fn'] = out['fn_adv'] - out['fn_clean']
    out['support_total'] = out[['support_adv', 'support_clean']].max(axis=1)
    out = out.sort_values('test_month')
    out.to_csv(os.path.join(state['output_dir'], 'data', 'new_family_fn_by_month.csv'), index=False, encoding='utf-8-sig')

def build_perf_adv_df(adv_metrics: dict) -> pd.DataFrame:
    months_eval = sorted(adv_metrics.keys())
    rows = []
    for m in months_eval:
        ra = adv_metrics.get(m, {})
        rows.append({
            'test_month': m,
            'f1_adv': ra.get('f1', np.nan),
            'acc_adv': ra.get('acc', np.nan),
            'loss_adv': ra.get('loss', np.nan),
            'tp_adv': ra.get('tp', np.nan),
            'tn_adv': ra.get('tn', np.nan),
            'fp_adv': ra.get('fp', np.nan),
            'fn_adv': ra.get('fn', np.nan),
            'prec_adv': ra.get('precision', np.nan),
            'recall_adv': ra.get('recall', np.nan),
        })
    return pd.DataFrame(rows)

def build_family_adv_df(adv_metrics: dict) -> pd.DataFrame:
    months_eval = sorted(adv_metrics.keys())
    rows = []
    for m in months_eval:
        adv_fams = {d['family']: d for d in adv_metrics[m].get('family_metrics', [])}
        for fam in sorted(adv_fams):
            a = adv_fams.get(fam, {})
            rows.append({
                'test_month': m,
                'family': fam,
                'support_adv': a.get('support', 0),
                'f1_adv': a.get('f1', np.nan),
                'precision_adv': a.get('precision', np.nan),
                'recall_adv': a.get('recall', np.nan),
                'tp_adv': a.get('tp', np.nan),
                'fp_adv': a.get('fp', np.nan),
                'fn_adv': a.get('fn', np.nan),
            })
    return pd.DataFrame(rows)

def save_summary_outputs_adv_only(state: dict, adv_metrics: dict, adv_sel_records: list, adv_full_new: list):
    data_dir = os.path.join(state['output_dir'], 'data')
    os.makedirs(data_dir, exist_ok=True)

    sel_df = pd.DataFrame(adv_sel_records) if adv_sel_records else pd.DataFrame()
    if not sel_df.empty:
        sel_df.to_csv(os.path.join(data_dir, 'selected_samples_adv.csv'), index=False, encoding='utf-8-sig')

    perf_df = build_perf_adv_df(adv_metrics)
    perf_df.to_csv(os.path.join(data_dir, 'perf_adv_only.csv'), index=False, encoding='utf-8-sig')

    fam_df = build_family_adv_df(adv_metrics)
    fam_df.to_csv(os.path.join(data_dir, 'perf_adv_only_family.csv'), index=False, encoding='utf-8-sig')

    new_df = pd.DataFrame(adv_full_new) if adv_full_new else pd.DataFrame()
    if not new_df.empty:
        new_df.to_csv(os.path.join(data_dir, 'new_family_seen_adv.csv'), index=False, encoding='utf-8-sig')

    return perf_df, fam_df, sel_df, new_df
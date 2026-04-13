import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import re

# ================== 工具函数 ==================

def _simplify_dataset_name(dataset_name: str) -> str:
    parts = dataset_name.split('_')
    if len(parts) >= 3:
        model_type = parts[0]
        dataset = parts[1] if parts[1] != parts[0] else parts[2]
        strategy = None
        for part in parts:
            if part in ['entropy', 'shap']:
                strategy = part
                break
        if strategy:
            return f"{model_type}_{dataset}_{strategy}"
        else:
            return f"{model_type}_{dataset}"
    return dataset_name

def _parse_month(month_str: str) -> Tuple[int, int]:
    if "_after_" in month_str:
        month_part = month_str.split("_after_")[0]
        return _parse_month(month_part)
    special_map = {
        "2012-01to2012-12": (2012, 12),
        "2019-01to2019-12": (2019, 12)
    }
    if month_str in special_map:
        return special_map[month_str]
    if '-' in month_str:
        y, m = month_str.split('-')
        return int(y), int(m)
    return (0, 0)

def _clean_month_name(month: str) -> str:
    if "_after_" in month:
        month = month.split("_after_")[0]
    if month in ["2012-01to2012-12", "2019-01to2019-12"]:
        return month.split("to")[-1] if "to" in month else month
    if '-' in month and len(month.split('-')) == 2:
        y, m = map(int, month.split('-'))
        return f"{y:04d}-{m:02d}"

    return month

def _month_distance(m1: str, m2: str) -> int:
    y1, mm1 = _parse_month(m1)
    y2, mm2 = _parse_month(m2)
    return (y2 - y1) * 12 + (mm2 - mm1)

# ================== 初始化 / 状态 ==================

def init_tracker(output_dir: str = "misclassification_analysis",
                 dataset_name: str = "") -> Dict:
    ds_name = _simplify_dataset_name(dataset_name)
    report_dir = os.path.join(output_dir, "report")
    shap_dir = os.path.join(output_dir, "shap")
    plots_dir = os.path.join(output_dir, "plots")
    dirs = {
        "total_entropy": os.path.join(shap_dir, "total_entropy"),
        "al_entropy": os.path.join(shap_dir, "al_entropy"),
        "ep_entropy": os.path.join(shap_dir, "ep_entropy"),
    }
    for d in [output_dir, report_dir, shap_dir, plots_dir, *dirs.values()]:
        os.makedirs(d, exist_ok=True)

    state = {
        "output_dir": output_dir,
        "dataset_name": ds_name,
        "report_dir": report_dir,
        "shap_dir": shap_dir,
        "plots_dir": plots_dir,
        "shap_mode_dirs": dirs,

        # 核心映射
        "misclassified_samples": {},          # sample_id -> [months] (total_entropy 模式下误分类)
        "sample_true_labels": {},             # sample_id -> int(label)
        "sample_uncertainties_total": {},
        "sample_uncertainties_al": {},
        "sample_uncertainties_ep": {},
        "sample_uncertainties_all": {},       # 仅存 total_entropy

        # 生命周期独立记录
        "lc_misclassified": {},
        "sample_family": {},                  # sample_id -> family
        "family_month_counts": {}             # (month, family) -> misclassified count
    }
    print(f"[TRACK] 初始化 tracker dataset={ds_name} 输出目录={output_dir}")
    return state

# ================== 更新与导出 SHAP ==================

def update_tracker(state: Dict,
                   month: str,
                   sample_ids: List[str],
                   predictions: np.ndarray,
                   true_labels: np.ndarray,
                   uncertainties: np.ndarray,
                   shap_values: Optional[np.ndarray] = None,
                   uncertainty_mode: str = "total_entropy") -> None:
    clean_month = _clean_month_name(month)
    print(f"[TRACK] 更新模式={uncertainty_mode} 月份={clean_month} 样本数={len(sample_ids)}")

    for i, sid in enumerate(sample_ids):
        if sid not in state["sample_true_labels"]:
            state["sample_true_labels"][sid] = int(true_labels[i])

        if uncertainty_mode == "total_entropy":
            state["sample_uncertainties_total"].setdefault(sid, {})[clean_month] = float(uncertainties[i])
            state["sample_uncertainties_all"].setdefault(sid, {})[clean_month] = float(uncertainties[i])
        elif uncertainty_mode == "al_entropy":
            state["sample_uncertainties_al"].setdefault(sid, {})[clean_month] = float(uncertainties[i])
        elif uncertainty_mode == "ep_entropy":
            state["sample_uncertainties_ep"].setdefault(sid, {})[clean_month] = float(uncertainties[i])

    if uncertainty_mode == "total_entropy":
        mis_idx = np.where(predictions != true_labels)[0]
        for mi in mis_idx:
            sid = sample_ids[mi]
            state["misclassified_samples"].setdefault(sid, [])
            if clean_month not in state["misclassified_samples"][sid]:
                state["misclassified_samples"][sid].append(clean_month)
        print(f"[TRACK] 月 {clean_month} 误分类 {len(mis_idx)}")

    if shap_values is not None:
        export_month_shap_values(state, clean_month, sample_ids, shap_values, uncertainty_mode)

def export_month_shap_values(state: Dict,
                             month: str,
                             sample_ids: List[str],
                             shap_values: np.ndarray,
                             uncertainty_mode: str = "total_entropy") -> None:
    mode_dirs = state["shap_mode_dirs"]
    if uncertainty_mode not in mode_dirs:
        print(f"[SHAP] 未知模式 {uncertainty_mode} 跳过")
        return
    print(f"[SHAP] 导出 {uncertainty_mode} 月 {month}")

    feature_count = shap_values.shape[1]
    mode_unc_map = {
        "total_entropy": state["sample_uncertainties_total"],
        "al_entropy": state["sample_uncertainties_al"],
        "ep_entropy": state["sample_uncertainties_ep"]
    }
    unc_dict = mode_unc_map.get(uncertainty_mode, {})
    rows = []
    mal_cnt = 0
    for i, sid in enumerate(sample_ids):
        tl_raw = state["sample_true_labels"].get(sid, 0)
        tl = "malicious" if tl_raw >= 1 else "benign"
        if tl == "malicious":
            mal_cnt += 1
        unc_val = 0.0
        if sid in unc_dict and month in unc_dict[sid]:
            unc_val = unc_dict[sid][month]
        row = {
            "sample_id": sid,
            "true_label": tl,
            "uncertainty_mode": uncertainty_mode,
            "uncertainty_value": unc_val
        }
        for j in range(feature_count):
            row[f"feature_{j}"] = float(shap_values[i, j])
        rows.append(row)

    df = pd.DataFrame(rows)
    model_type = state["dataset_name"].split('_')[0] if '_' in state["dataset_name"] else "model"
    dataset_short = "drebin"
    file_name = f"{model_type}_{dataset_short}_{month}_{uncertainty_mode}.csv"
    out_path = os.path.join(mode_dirs[uncertainty_mode], file_name)
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"[SHAP] 保存 {out_path} (恶意 {mal_cnt} / 总 {len(sample_ids)})")
    _update_shap_index_file(state, month, uncertainty_mode, file_name)

def _update_shap_index_file(state: Dict, month: str, mode: str, file_name: str) -> None:
    index_path = os.path.join(state["shap_dir"], f"shap_index_{mode}.csv")
    rel_dir = mode
    rel_path = os.path.join(rel_dir, file_name)
    new_row = {
        "month": month,
        "uncertainty_mode": mode,
        "file_name": file_name,
        "relative_path": rel_path,
        "full_path": os.path.join(state["shap_dir"], rel_path)
    }
    if os.path.exists(index_path):
        df = pd.read_csv(index_path, encoding='utf-8-sig')
        if not ((df['month'] == month) & (df['uncertainty_mode'] == mode)).any():
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_csv(index_path, index=False, encoding='utf-8-sig')
            print(f"[SHAP] 索引更新 {index_path}")
    else:
        pd.DataFrame([new_row]).to_csv(index_path, index=False, encoding='utf-8-sig')
        print(f"[SHAP] 创建索引 {index_path}")

# ================== 报告生成 ==================

def generate_report(state: Dict) -> None:
    mis_map = state.get("misclassified_samples", {})
    if not mis_map:
        # 使用生命周期记录
        mis_map = state.get("lc_misclassified", {})
    if not mis_map:
        print("[REPORT] 无误分类记录")
        return
    rows_meta = []
    for sid, months in mis_map.items():
        uniq = []
        for m in months:
            cm = _clean_month_name(m)
            if cm not in uniq:
                uniq.append(cm)
        if not uniq:
            continue
        sorted_months = sorted(uniq, key=_parse_month)

        first_m, last_m = sorted_months[0], sorted_months[-1]
        label_raw = state["sample_true_labels"].get(sid, 0)
        tl = "malicious" if label_raw >= 1 else "benign"

        u_total = {}
        u_al = {}
        u_ep = {}
        for m in sorted_months:
            if sid in state["sample_uncertainties_total"] and m in state["sample_uncertainties_total"][sid]:
                u_total[m] = state["sample_uncertainties_total"][sid][m]
            if sid in state["sample_uncertainties_al"] and m in state["sample_uncertainties_al"][sid]:
                u_al[m] = state["sample_uncertainties_al"][sid][m]
            if sid in state["sample_uncertainties_ep"] and m in state["sample_uncertainties_ep"][sid]:
                u_ep[m] = state["sample_uncertainties_ep"][sid][m]

        rows_meta.append({
            "样本ID": sid,
            "真实标签": tl,
            "首次误分类月份": first_m,
            "最后误分类月份": last_m,
            "误分类总次数": len(sorted_months),
            "误分类月份列表": ", ".join(sorted_months),
            "Total_Entropy不确定性": ", ".join([f"{m}:{u:.4f}" for m,u in u_total.items()]),
            "AL_Entropy不确定性": ", ".join([f"{m}:{u:.4f}" for m,u in u_al.items()]),
            "EP_Entropy不确定性": ", ".join([f"{m}:{u:.4f}" for m,u in u_ep.items()])
        })

    if not rows_meta:
        print("[REPORT] 无有效数据行")
        return

    rows_meta.sort(key=lambda x: x["误分类总次数"], reverse=True)
    df = pd.DataFrame(rows_meta)
    report_path = os.path.join(state["report_dir"], f"misclassification_report_{state['dataset_name']}.csv")
    df.to_csv(report_path, index=False, encoding='utf-8-sig')
    print(f"[REPORT] 误分类报告: {report_path}")

# ================== 生命周期（仅误分类次数） ==================

def record_misclassification_only(state: Dict,
                                  month: str,
                                  sample_ids: List[str],
                                  predictions: np.ndarray,
                                  true_labels: np.ndarray,
                                  sample_families: Optional[List[str]] = None) -> None:
    clean_month = _clean_month_name(month)
    if len(sample_ids) != len(predictions) or len(predictions) != len(true_labels):
        print(f"[LC][WARN] 月 {clean_month} 长度不匹配")
        return
    if sample_families is not None and len(sample_families) != len(sample_ids):
        print(f"[LC][WARN] 月 {clean_month} family 长度不匹配，忽略 family")
        sample_families = None

    mis_idx = np.where(predictions != true_labels)[0]
    if len(mis_idx) == 0:
        print(f"[LC] 月 {clean_month} 无误分类")
        return

    for i in mis_idx:
        sid = sample_ids[i]
        if sid not in state["sample_true_labels"]:
            state["sample_true_labels"][sid] = int(true_labels[i])

        # 记录样本家族
        fam = None
        if sample_families is not None:
            fam = str(sample_families[i])
            if sid not in state["sample_family"]:
                state["sample_family"][sid] = fam

        # 生命周期
        state["lc_misclassified"].setdefault(sid, [])
        if clean_month not in state["lc_misclassified"][sid]:
            state["lc_misclassified"][sid].append(clean_month)

        # 同步写入 misclassified_samples（供 generate_report 使用）
        state["misclassified_samples"].setdefault(sid, [])
        if clean_month not in state["misclassified_samples"][sid]:
            state["misclassified_samples"][sid].append(clean_month)

        # 家族-月份 计数
        if fam is None:
            fam = state["sample_family"].get(sid, "unknown")
        key = (clean_month, fam)
        state["family_month_counts"][key] = state["family_month_counts"].get(key, 0) + 1

    print(f"[LC] 月 {clean_month}: 误分类 {len(mis_idx)} / {len(sample_ids)}")

def generate_lifecycle_report(state: Dict,
                              outfile_name: Optional[str] = None) -> Optional[str]:
    lc_map = state["lc_misclassified"]
    if not lc_map:
        print("[LC] 无生命周期记录")
        return None
    rows = []
    for sid, months in lc_map.items():
        norm = sorted({_clean_month_name(m) for m in months}, key=_parse_month)
        if not norm:
            continue
        first_m, last_m = norm[0], norm[-1]
        mis_count = len(norm)
        span = _month_distance(first_m, last_m) + 1
        label_raw = state["sample_true_labels"].get(sid, 0)
        fam = state["sample_family"].get(sid, "unknown")                  # 新增家族列
        rows.append({
            "sample_id": sid,
            "true_label": "malicious" if label_raw >= 1 else "benign",
            "family": fam,                                               # 新增
            "first_month": first_m,
            "last_month": last_m,
            "mis_count": mis_count,
            "months_list": ",".join(norm),
            "lifespan_months": span
        })
    if not rows:
        print("[LC] 无有效行")
        return None
    df = pd.DataFrame(rows).sort_values(["lifespan_months", "mis_count"], ascending=[False, False])
    if outfile_name is None:
        outfile_name = f"misclassification_lifecycle_{state['dataset_name']}.csv"
    out_path = os.path.join(state["report_dir"], outfile_name)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[LC] 生命周期报告: {out_path}")
    print(f"[LC] 样本数={len(df)}, 平均生命周期={df['lifespan_months'].mean():.2f}, "
          f"中位={df['lifespan_months'].median():.2f}")
    return out_path

# ================== 家族层级汇总 ==================

def generate_family_mis_report(state: Dict) -> None:
    """
    输出两份家族报告:
    1) family_month_counts.csv: 每月-家族 误分类样本数
    2) family_lifecycle.csv: 家族生命周期(聚合其下所有样本的误分类月份集合)
    """
    # 1) 每月-家族 计数
    fm = state.get("family_month_counts", {})
    if fm:
        rows = [{"month": m, "family": f, "misclassified_samples": c} for (m, f), c in fm.items()]
        df = pd.DataFrame(rows).sort_values(["month", "misclassified_samples"], ascending=[True, False])
        out1 = os.path.join(state["report_dir"], f"family_month_counts_{state['dataset_name']}.csv")
        df.to_csv(out1, index=False, encoding="utf-8-sig")
        print(f"[FAM] 家族-月份计数: {out1}")
    else:
        print("[FAM] 无家族-月份计数")

    # 2) 家族生命周期（按样本聚合）
    if not state.get("lc_misclassified"):
        print("[FAM] 无生命周期记录")
        return
    fam_months = {}     # family -> set(months)
    fam_samples = {}    # family -> set(sample_ids)
    for sid, months in state["lc_misclassified"].items():
        fam = state["sample_family"].get(sid, "unknown")
        fam_samples.setdefault(fam, set()).add(sid)
        for m in months:
            fam_months.setdefault(fam, set()).add(_clean_month_name(m))

    rows2 = []
    for fam, months_set in fam_months.items():
        if not months_set:
            continue
        months_sorted = sorted(months_set, key=_parse_month)
        first_m, last_m = months_sorted[0], months_sorted[-1]
        span = _month_distance(first_m, last_m) + 1
        rows2.append({
            "family": fam,
            "first_month": first_m,
            "last_month": last_m,
            "months_list": ",".join(months_sorted),
            "lifespan_months": span,
            "mis_samples_unique": len(fam_samples.get(fam, set()))
        })
    if rows2:
        df2 = pd.DataFrame(rows2).sort_values(
            ["lifespan_months", "mis_samples_unique"], ascending=[False, False]
        )
        out2 = os.path.join(state["report_dir"], f"family_lifecycle_{state['dataset_name']}.csv")
        df2.to_csv(out2, index=False, encoding="utf-8-sig")
        print(f"[FAM] 家族生命周期: {out2}")
    else:
        print("[FAM] 未汇总到家族生命周期")

def generate_comprehensive_shap_summary(state: Dict) -> Optional[str]:
    """
    扫描 shap/ 下三个模式目录(total_entropy/al_entropy/ep_entropy)，
    汇总每月文件的样本数量、恶意/良性计数、特征数，输出到 report/shap_summary_*.csv
    """
    base_dir = state["shap_dir"]
    modes = ["total_entropy", "al_entropy", "ep_entropy"]
    summary_rows = []

    def _extract_month_from_filename(fn: str) -> str:
        m = re.search(r"\d{4}-\d{2}", fn)
        return m.group(0) if m else ""

    for mode in modes:
        mode_dir = os.path.join(base_dir, mode)
        if not os.path.isdir(mode_dir):
            continue
        for fname in os.listdir(mode_dir):
            if not fname.endswith(".csv"):
                continue
            fpath = os.path.join(mode_dir, fname)
            try:
                df = pd.read_csv(fpath, encoding="utf-8-sig")
                month = _extract_month_from_filename(fname)
                n_samples = len(df)
                n_mal = int((df.get("true_label", pd.Series([])) == "malicious").sum()) if "true_label" in df.columns else None
                n_ben = int((df.get("true_label", pd.Series([])) == "benign").sum()) if "true_label" in df.columns else None
                n_feats = len([c for c in df.columns if str(c).startswith("feature_")])
                summary_rows.append({
                    "月份": month,
                    "不确定性模式": mode,
                    "样本数量": n_samples,
                    "恶意样本数": n_mal,
                    "良性样本数": n_ben,
                    "特征数量": n_feats,
                    "文件路径": fpath
                })
            except Exception as e:
                print(f"[SHAP] 读取失败 {fpath}: {e}")

    if not summary_rows:
        print("[SHAP] 未找到 SHAP 文件，跳过汇总")
        return None

    out_df = pd.DataFrame(summary_rows).sort_values(["月份", "不确定性模式"])
    out_path = os.path.join(state["report_dir"], f"shap_summary_{state['dataset_name']}.csv")
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[SHAP] 汇总保存: {out_path}")

    for mode in modes:
        md = out_df[out_df["不确定性模式"] == mode]
        if not md.empty:
            print(f"[SHAP] {mode}: 月份={md['月份'].nunique()} 总样本={md['样本数量'].sum()}")
    return out_path
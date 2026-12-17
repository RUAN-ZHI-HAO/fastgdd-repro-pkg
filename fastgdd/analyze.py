"""Aggregate formal JSONL logs, compute 95% paired t-CIs, and generate Chinese report.md."""

import argparse
from provenance import verify_logs
from collections import defaultdict
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy import stats

from experiment_config import DATASETS, FORMAL_SEEDS, HERE, SETTINGS

ARMS = (
    "caar_b",
    "stage1_paftr",
    "stage2_ridge_paftr",
    "stage3_gcn300_hard",
    "stage3_gcn300_soft",
)

ARM_LABELS = {
    "caar_b": "CAAR-B 基線 (600ep)",
    "stage1_paftr": "階段一 PA-FTR (600ep)",
    "stage2_ridge_paftr": "階段二 Ridge + PA-FTR (600ep)",
    "stage3_gcn300_hard": "階段三 Ridge + PA-FTR (300ep 硬標籤)",
    "stage3_gcn300_soft": "階段三 Ridge + PA-FTR (300ep 軟標籤)",
}


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        return mean, mean, mean
    half = float(stats.t.ppf(0.975, df=len(arr) - 1) * sd / sqrt(len(arr)))
    return mean, mean - half, mean + half


def fmt_ci(values: list[float], scale: float = 1.0, digits: int = 3, signed: bool = False) -> str:
    m, lo, hi = mean_ci([v * scale for v in values])
    fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def load_formal_logs(log_dir: Path):
    synth = {}
    down = defaultdict(list)
    for path in sorted(log_dir.glob("formal_*_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["dataset"], int(row["seed"]), row["arm"])
            if row["event"] == "synthesis":
                if key in synth:
                    raise ValueError(f"Duplicate synthesis {key}")
                synth[key] = row
            elif row["event"] == "downstream":
                if row["downstream_seed"] != key[1] * 100 + row["run"]:
                    raise ValueError(f"Unpaired seed {key}")
                down[key].append(row)
            else:
                raise ValueError(f"Unexpected event in {path}")
    expected = {(d, s, a) for d in DATASETS for s in FORMAL_SEEDS for a in ARMS}
    for key in sorted(expected):
        if key not in synth or sorted(r["run"] for r in down[key]) != list(range(5)):
            raise ValueError(f"Need one synthesis and runs 0–4 for {key}")
    if set(synth) != expected or set(down) != expected:
        raise ValueError("Unexpected dataset, arm or seed")
    return synth, down


def build_summary(log_dir: Path, acc_margin: float = 1.0) -> dict:
    synth, down = load_formal_logs(log_dir)
    per_seed = {}
    for ds in DATASETS:
        for seed in FORMAL_SEEDS:
            for arm in ARMS:
                key = (ds, seed, arm)
                if key not in synth or not down[key]:
                    continue
                s = synth[key]
                runs = down[key]
                fit_mean = float(np.mean([r["fit_s"] for r in runs]))
                per_seed[f"{ds}:{seed}:{arm}"] = dict(
                    dataset=ds,
                    seed=seed,
                    arm=arm,
                    acc=float(np.mean([r["acc"] for r in runs])),
                    macro_f1=float(np.mean([r["macro_f1"] for r in runs])),
                    tail_recall=float(np.mean([r["tail_recall"] for r in runs])),
                    prop_s=float(s["prop_s"]),
                    teacher_s=float(s["teacher_s"]),
                    cluster_s=float(s["cluster_s"]),
                    sparsify_s=float(s["sparsify_s"]),
                    coarsen_s=float(s["coarsen_s"]),
                    refine_s=float(s["refine_s"]),
                    distill_s=float(s["distill_s"]),
                    fit_s=fit_mean,
                    e2e_1_s=float(s["distill_s"]) + fit_mean,
                    e2e_5_s=float(s["distill_s"]) + 5.0 * fit_mean,
                )

    agg = defaultdict(dict)
    for ds in DATASETS:
        for arm in ARMS:
            rows = [per_seed[f"{ds}:{seed}:{arm}"] for seed in FORMAL_SEEDS if f"{ds}:{seed}:{arm}" in per_seed]
            if not rows:
                continue
            agg[ds][arm] = {
                m: mean_ci([r[m] for r in rows])
                for m in (
                    "acc", "macro_f1", "tail_recall",
                    "prop_s", "teacher_s", "cluster_s", "sparsify_s", "coarsen_s", "refine_s",
                    "distill_s", "fit_s", "e2e_1_s", "e2e_5_s",
                )
            }

    comparisons = [
        ("stage1_paftr", "caar_b"),
        ("stage2_ridge_paftr", "caar_b"),
        ("stage2_ridge_paftr", "stage1_paftr"),
        ("stage3_gcn300_hard", "caar_b"),
        ("stage3_gcn300_soft", "caar_b"),
        ("stage3_gcn300_soft", "stage2_ridge_paftr"),
    ]
    paired = {}
    for ds in DATASETS:
        paired[ds] = {}
        for exp, ctrl in comparisons:
            exp_rows = [per_seed.get(f"{ds}:{s}:{exp}") for s in FORMAL_SEEDS]
            ctrl_rows = [per_seed.get(f"{ds}:{s}:{ctrl}") for s in FORMAL_SEEDS]
            if any(r is None for r in exp_rows) or any(r is None for r in ctrl_rows):
                continue
            d_acc = [(e["acc"] - c["acc"]) * 100.0 for e, c in zip(exp_rows, ctrl_rows)]
            d_f1 = [(e["macro_f1"] - c["macro_f1"]) * 100.0 for e, c in zip(exp_rows, ctrl_rows)]
            d_tail = [(e["tail_recall"] - c["tail_recall"]) * 100.0 for e, c in zip(exp_rows, ctrl_rows)]
            s_distill = [c["distill_s"] - e["distill_s"] for e, c in zip(exp_rows, ctrl_rows)]
            s_fit = [c["fit_s"] - e["fit_s"] for e, c in zip(exp_rows, ctrl_rows)]
            s_e1 = [c["e2e_1_s"] - e["e2e_1_s"] for e, c in zip(exp_rows, ctrl_rows)]
            s_e5 = [c["e2e_5_s"] - e["e2e_5_s"] for e, c in zip(exp_rows, ctrl_rows)]
            c_dist_mean = float(np.mean([c["distill_s"] for c in ctrl_rows]))
            c_e1_mean = float(np.mean([c["e2e_1_s"] for c in ctrl_rows]))
            c_e5_mean = float(np.mean([c["e2e_5_s"] for c in ctrl_rows]))

            acc_ci = mean_ci(d_acc)
            dist_ci = mean_ci(s_distill)
            e5_ci = mean_ci(s_e5)
            passed = (acc_ci[0] >= -acc_margin) and (dist_ci[1] > 0.0 or e5_ci[1] > 0.0)
            paired[ds][f"{exp} vs {ctrl}"] = dict(
                acc_pp=acc_ci,
                macro_f1_pp=mean_ci(d_f1),
                tail_recall_pp=mean_ci(d_tail),
                distill_saved_s=dist_ci,
                distill_saved_pct=float(np.mean(s_distill) / c_dist_mean * 100.0) if c_dist_mean else 0.0,
                fit_saved_s=mean_ci(s_fit),
                e2e_1_saved_s=mean_ci(s_e1),
                e2e_1_saved_pct=float(np.mean(s_e1) / c_e1_mean * 100.0) if c_e1_mean else 0.0,
                e2e_5_saved_s=e5_ci,
                e2e_5_saved_pct=float(np.mean(s_e5) / c_e5_mean * 100.0) if c_e5_mean else 0.0,
                passed=bool(passed),
                raw=dict(
                    d_acc=d_acc, d_f1=d_f1, d_tail=d_tail,
                    s_distill=s_distill, s_fit=s_fit, s_e1=s_e1, s_e5=s_e5,
                ),
            )

    locked = {}
    if (HERE / "locked.json").exists():
        locked = json.loads((HERE / "locked.json").read_text(encoding="utf-8"))
    status = verify_logs(log_dir, locked)
    print("Log provenance:", status)
    return dict(acc_margin_pp=acc_margin, locked=locked, per_seed=per_seed, aggregate=agg, paired=paired)


def render_report(summary: dict) -> str:
    acc_margin = summary.get("acc_margin_pp", 1.0)
    lines = [
        "# FastClustGDD 五資料集加速消融報告",
        "",
        "本報告在相同資料切分、隨機種子（15–19，每種子 5 次配對下游訓練）與 CUDA 同步計時口徑下，評估三階段方法改進：",
        "- **階段一 (`stage1_paftr`)**：單一粗化視圖 + 後驗錨定快速精煉（PA-FTR）取代多視圖稀疏化與從頭訓練 CAAR。",
        "- **階段二 (`stage2_ridge_paftr`)**：Ridge-SVD 初始化、250 步微調及 GPU Sinkhorn-OT 分群。基線教師依資料集訓練 80–2000 輪。",
        "- **階段三 (`stage3_gcn300_*`)**：在階段二合成圖上比較 300 epoch 硬標籤與群級軟後驗蒸餾（對照 600 epoch）。",
        "",
    ]
    locked = summary.get("locked", {})
    if locked:
        lines += [
            "## 正式設定（依 locked.json）",
            "",
            f"- **PA-FTR**：`{json.dumps(locked.get('paftr', {}), ensure_ascii=False)}`",
            f"- **Ridge 教師**：`{json.dumps(locked.get('ridge', {}), ensure_ascii=False)}`",
            f"- **階段三下游**：`{json.dumps(locked.get('stage3', {}), ensure_ascii=False)}`",
            "",
        ]

    lines += [
        "尾類依訓練頻率穩定排序，取最低的 ⌊C/4⌋ 類，排除沒有測試樣本的類別。Cora、Citeseer 各類都有 20 筆訓練資料，這兩組僅代表類別 0。",
        "",
        "## 五資料集品質與耗時總表（95% t 信賴區間）",
        "",
        "| 資料集 | 節點 | 方法 | ACC % | Macro-F1 % | 尾類 Recall % | 蒸餾 s | 單次下游 s | 端到端 1 次 s | 端到端 5 次 s |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    per_seed = summary["per_seed"]
    for ds in DATASETS:
        nodes = SETTINGS[ds]["nodes"]
        for arm in ARMS:
            rows = [per_seed.get(f"{ds}:{s}:{arm}") for s in FORMAL_SEEDS]
            rows = [r for r in rows if r is not None]
            if not rows:
                continue
            lines.append(
                f"| {ds} | {nodes} | {ARM_LABELS[arm]} | "
                f"{fmt_ci([r['acc'] for r in rows], 100.0)} | "
                f"{fmt_ci([r['macro_f1'] for r in rows], 100.0)} | "
                f"{fmt_ci([r['tail_recall'] for r in rows], 100.0)} | "
                f"{fmt_ci([r['distill_s'] for r in rows])} | "
                f"{fmt_ci([r['fit_s'] for r in rows])} | "
                f"{fmt_ci([r['e2e_1_s'] for r in rows])} | "
                f"{fmt_ci([r['e2e_5_s'] for r in rows])} |"
            )

    lines += [
        "",
        "## 蒸餾子階段耗時拆解（平均值，秒）",
        "",
        "| 資料集 | 方法 | 傳播 s | 教師 s | 分群 s | 稀疏視圖 s | 粗化/多項式 s | 精煉 s | 蒸餾總計 s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ds in DATASETS:
        for arm in ("caar_b", "stage1_paftr", "stage2_ridge_paftr"):
            rows = [per_seed.get(f"{ds}:{s}:{arm}") for s in FORMAL_SEEDS]
            rows = [r for r in rows if r is not None]
            if not rows:
                continue
            mean_col = lambda k: f"{np.mean([r[k] for r in rows]):.3f}"
            lines.append(
                f"| {ds} | {arm} | {mean_col('prop_s')} | {mean_col('teacher_s')} | "
                f"{mean_col('cluster_s')} | {mean_col('sparsify_s')} | "
                f"{mean_col('coarsen_s')} | {mean_col('refine_s')} | {mean_col('distill_s')} |"
            )

    lines += [
        "",
        "## 配對差值與門檻判定（實驗組 − 對照組；省時 = 對照組 − 實驗組）",
        "",
        f"判定規則：ACC 平均差值 ≥ **−{acc_margin:.1f} pp**，且蒸餾或 5 次端到端省時下限 > **0 s**。",
        "",
        "| 資料集 | 比較組合 | ACC 差值 pp | Macro-F1 差值 pp | 尾類 Recall 差值 pp | 蒸餾省時 s (%) | 下游單次省時 s | 總計 5 次省時 s (%) | 判定 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for ds in DATASETS:
        for comp_name, p in summary["paired"].get(ds, {}).items():
            raw = p["raw"]
            verdict = "通過" if p["passed"] else "未通過"
            lines.append(
                f"| {ds} | {comp_name} | "
                f"{fmt_ci(raw['d_acc'], signed=True)} | "
                f"{fmt_ci(raw['d_f1'], signed=True)} | "
                f"{fmt_ci(raw['d_tail'], signed=True)} | "
                f"{fmt_ci(raw['s_distill'], signed=True)} ({p['distill_saved_pct']:.1f}%) | "
                f"{fmt_ci(raw['s_fit'], signed=True)} | "
                f"{fmt_ci(raw['s_e5'], signed=True)} ({p['e2e_5_saved_pct']:.1f}%) | "
                f"{verdict} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default=str(HERE / "logs"))
    parser.add_argument("--output", default=str(HERE / "report.md"))
    parser.add_argument("--json", default=str(HERE / "results.json"))
    parser.add_argument("--acc-margin", type=float, default=1.0)
    args = parser.parse_args()

    summary = build_summary(Path(args.logs), acc_margin=args.acc_margin)
    Path(args.json).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.output).write_text(render_report(summary), encoding="utf-8")
    print(f"Wrote {args.json} and {args.output}")


if __name__ == "__main__":
    main()

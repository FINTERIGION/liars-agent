#!/usr/bin/env python3
"""Generate the supplementary PPT figures for the v6 (adaptive_v6_20261203) run.

Pure offline: reads only archived artifacts under ``results/adaptive_v6_20261203``
(no Tinker / paid API calls) and writes PNGs. Every number plotted is read from
those JSON/JSONL files, nothing is hand-typed.

Usage:
    .venv/bin/python scripts/make_ppt_figures.py \
        --results-dir results/adaptive_v6_20261203 \
        --output-dir docs/ppt_figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

# Palette taken from the deck (teal / gold / red / greys).
TEAL, TEAL2, GOLD, RED = "#0E5A58", "#2A8C82", "#B89352", "#C24A35"
GREY, LGREY, INK, MUTED = "#ABB4BE", "#E3E6EA", "#151B23", "#5B6572"

FONT_CANDIDATES = [
    "/tmp/fonts/china-s.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def setup_font(font_path: str | None) -> None:
    for cand in ([font_path] if font_path else []) + FONT_CANDIDATES:
        if cand and Path(cand).exists():
            fm.fontManager.addfont(cand)
            name = fm.FontProperties(fname=cand).get_name()
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            break
    else:
        raise SystemExit("No CJK font found; pass --font /path/to/font.ttf")
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.edgecolor": GREY,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def moving_average(values: list[float], window: int) -> np.ndarray:
    """Trailing mean (window shrinks at the start so every step has a value)."""
    arr = np.asarray(values, dtype=float)
    return np.array([arr[max(0, i - window + 1): i + 1].mean() for i in range(len(arr))])


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# Figure A: SFT validation curve + RL online training curves
# --------------------------------------------------------------------------- #
def fig_training(results: Path, out: Path) -> None:
    sft_diag = json.loads((results / "models/sft/training_diagnostics.json").read_text("utf-8"))["records"]
    sft_loss = json.loads((results / "models/sft/loss_curve.json").read_text("utf-8"))
    rl = load_jsonl(results / "models/rl/rl_metrics.jsonl")

    # SFT points: step 0/50/100 on a 64-sample diagnostic subset, epochs on full val (n=1000).
    pts = [(f"Step {r['step']}", r["action_validation"]["action_set_nll"],
            r["action_validation"]["action_set_accuracy"], r["action_validation"]["num_samples"]) for r in sft_diag]
    pts += [(f"Epoch {r['epoch']}", r["action_validation"]["action_set_nll"],
             r["action_validation"]["action_set_accuracy"], r["action_validation"]["num_samples"]) for r in sft_loss]
    labels = [p[0] for p in pts]
    nll = np.array([p[1] for p in pts])
    acc = np.array([p[2] for p in pts]) * 100
    small = np.array([p[3] < 1000 for p in pts])
    x = np.arange(len(pts))

    fig, axes = plt.subplots(1, 3, figsize=(12.03, 3.95), dpi=200, gridspec_kw={"width_ratios": [1.05, 1.3, 1.0]})
    fig.patch.set_facecolor("white")

    # ---- Panel 1: SFT
    ax = axes[0]
    ax.plot(x, nll, color=TEAL, lw=2, zorder=2)
    ax.scatter(x[~small], nll[~small], s=46, color=TEAL, zorder=3)
    ax.scatter(x[small], nll[small], s=46, facecolor="white", edgecolor=TEAL, lw=1.8, zorder=3)
    ax.set_ylabel("验证集动作 NLL（越低越好）", color=TEAL)
    ax.set_ylim(0.8, 6.4)
    for xi, v in zip(x, nll):
        dx, dy = (0, -16) if xi == x[-1] else (13, 7)
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8.5, color=TEAL)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(GREY)
    ax2.plot(x, acc, color=GOLD, lw=2, ls="--", zorder=2)
    ax2.scatter(x[~small], acc[~small], s=40, color=GOLD, marker="s", zorder=3)
    ax2.scatter(x[small], acc[small], s=40, facecolor="white", edgecolor=GOLD, marker="s", lw=1.8, zorder=3)
    ax2.set_ylabel("合法候选 argmax 准确率 %", color=GOLD)
    ax2.set_ylim(20, 100)
    ax2.annotate(f"{acc[-1]:.1f}%", (x[-1], acc[-1]), textcoords="offset points", xytext=(0, -15), ha="center",
                 fontsize=8.5, color=GOLD)
    ax.axvline(2.5, color=GREY, lw=0.8, ls=":")
    ax.text(1.0, 6.15, "诊断子集 n=64", ha="center", fontsize=8, color=MUTED)
    ax.text(4.0, 6.15, "全量验证 n=1000", ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_title("监督微调：验证 NLL 逐轮下降", loc="left", fontsize=11.5, color=INK, fontweight="bold")

    # ---- Panel 2: RL rollout win rate
    ax = axes[1]
    steps = np.array([r["step"] for r in rl])
    win = np.array([r["win_rate"] for r in rl]) * 100
    ma = moving_average(list(win), 10)
    ax.bar(steps, win, color=LGREY, width=0.8, zorder=1, label="每步 16 局胜率")
    ax.plot(steps, ma, color=TEAL, lw=2.4, zorder=3, label="10 步滑动平均")
    ax.axhline(25, color=RED, lw=1.1, ls="--", zorder=2)
    ax.text(51, 26.5, "等座位基准 25%", color=RED, fontsize=8, ha="right")
    val = [(r["step"], r["validation"]) for r in rl if r.get("validation")]
    ax.scatter([s for s, _ in val], [v["win_rate"] * 100 for _, v in val], marker="D", s=52, color=GOLD,
               edgecolor="white", lw=0.8, zorder=4, label="周期验证（32 局）")
    for s, v in val:
        if s in (30, 50):
            ax.annotate(f"第 {s} 步\n{v['win_rate'] * 100:.1f}%", (s, v["win_rate"] * 100), textcoords="offset points",
                        xytext=(0, 13), ha="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 92)
    ax.set_xlabel("RL 训练步")
    ax.set_ylabel("在线对局胜率 %")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=1, bbox_to_anchor=(0.0, 1.0))
    ax.set_title("强化学习：50 步在线对局胜率", loc="left", fontsize=11.5, color=INK, fontweight="bold")

    # ---- Panel 3: inline belief AUC
    ax = axes[2]
    auc = np.array([r["inline_auc"] for r in rl])
    ax.scatter(steps, auc, s=14, color=LGREY, edgecolor=GREY, lw=0.5, zorder=2, label="每步")
    ax.plot(steps, moving_average(list(auc), 10), color=TEAL2, lw=2.4, zorder=3, label="10 步滑动平均")
    ax.axhline(0.5, color=RED, lw=1.1, ls="--")
    ax.text(51, 0.512, "随机 0.5", color=RED, fontsize=8, ha="right")
    ax.set_xlim(0, 52)
    ax.set_ylim(0.4, 0.9)
    ax.set_xlabel("RL 训练步")
    ax.set_ylabel("局内诈唬判断 ROC-AUC")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_title("局内诈唬判断 AUC（基本持平）", loc="left", fontsize=11.5, color=INK, fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "fig_a_training_curves.png", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure B: 5-model paired evaluation (180 games per pool)
# --------------------------------------------------------------------------- #
def fig_eval(results: Path, out: Path) -> None:
    summ = json.loads((results / "experiment_summary.json").read_text("utf-8"))
    res, tests = summ["results"], summ["paired_bootstrap_tests"]
    order = ["zero_shot", "rule_counter", "small_classifier", "lora_sft", "lora_rl"]
    names = {"zero_shot": "零样本\nQwen", "rule_counter": "规则\n反制", "small_classifier": "小分类器",
             "lora_sft": "SFT\n第 3 轮", "lora_rl": "RL\n第 30 步"}
    colors = {"seen": TEAL, "unseen": GOLD}

    fig, axes = plt.subplots(1, 2, figsize=(12.03, 3.95), dpi=200, gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    width = 0.38
    xs = np.arange(len(order))
    for j, pool in enumerate(["seen", "unseen"]):
        vals, lo, hi = [], [], []
        for m in order:
            r = res[pool][m]
            vals.append(r["overall_win_rate"] * 100)
            ci = r["win_rate_ci"]
            lo.append(ci["ci_95_low"] * 100)
            hi.append(ci["ci_95_high"] * 100)
        vals, lo, hi = map(np.array, (vals, lo, hi))
        pos = xs + (j - 0.5) * width
        ax.bar(pos, vals, width, color=colors[pool], label="已见对手池" if pool == "seen" else "未见对手池", zorder=2)
        ax.errorbar(pos, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
        for p, v, h in zip(pos, vals, hi):
            ax.text(p, h + 1.4, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(25, color=RED, lw=1.1, ls="--", zorder=1, label="4 座等座位基准 25%")
    ax.set_xticks(xs, [names[m] for m in order], fontsize=9)
    ax.set_ylim(0, 82)
    ax.set_ylabel("胜率 %（误差线为 95% Bootstrap 区间）")
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
    ax.set_title("5 个模型的配对评测（每池 180 局）", loc="left", fontsize=11.5, color=INK, fontweight="bold")

    ax = axes[1]
    comps = [
        ("RL 30 步 − SFT", "lora_rl_vs_lora_sft"),
        ("SFT − 零样本", "lora_sft_vs_zero_shot"),
    ]
    y0 = np.array([2.0, 1.0])
    for j, pool in enumerate(["seen", "unseen"]):
        for k, (lab, key) in enumerate(comps):
            t = tests[f"{pool}_{key}"]
            d, lo, hi = t["mean_diff"] * 100, t["ci_95_low"] * 100, t["ci_95_high"] * 100
            y = y0[k] + (0.17 if j == 0 else -0.17)
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=colors[pool], ecolor=colors[pool], elinewidth=2,
                        capsize=4, ms=7, label=("已见" if pool == "seen" else "未见") if k == 0 else None)
            ax.text(hi + 1.2, y, f"{d:+.1f}", va="center", fontsize=8.5, color=INK)
    # post-hoc comparisons with the small classifier (frozen_belief_extended.json)
    ext = json.loads((results / "validation/frozen_belief_extended.json").read_text("utf-8"))["post_hoc_winrate_paired"]
    post = [("SFT − 小分类器（事后）", "lora_sft", 0.0), ("RL 30 步 − 小分类器（事后）", "lora_rl", -1.0)]
    for lab, m, ypos in post:
        for j, pool in enumerate(["seen", "unseen"]):
            t = ext[f"{pool}_{m}_vs_small_classifier"]
            d, lo, hi = t["mean_diff"] * 100, t["ci_95_low"] * 100, t["ci_95_high"] * 100
            y = ypos + (0.17 if j == 0 else -0.17)
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=colors[pool], ecolor=colors[pool],
                        elinewidth=2, capsize=4, ms=7)
            ax.text(hi + 1.2, y, f"{d:+.1f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(list(y0) + [p[2] for p in post], [c[0] for c in comps] + [p[0] for p in post], fontsize=9)
    ax.set_ylim(-1.7, 2.7)
    ax.set_xlim(-22, 58)
    ax.set_xlabel("胜率差（百分点，配对 Bootstrap 95% 区间）")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("配对胜率差", loc="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "fig_b_five_model_eval.png", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure C: belief calibration against humans vs AI (UI games)
# --------------------------------------------------------------------------- #
def fig_human(results: Path, out: Path) -> None:
    s = json.loads((results / "human_eval/human_eval_summary.json").read_text("utf-8"))
    blk = s["lora_rl_inline_belief_on_human_games"]
    fig, axes = plt.subplots(1, 2, figsize=(12.03, 3.95), dpi=200, gridspec_kw={"width_ratios": [1.2, 1]})

    ax = axes[0]
    keys = [("c=1_rem=1+", "声称 1 张"), ("c=2_rem=1+", "声称 2 张"), ("c=3_rem=1+", "声称 3 张")]
    b = blk["vs_human_by_claim_bucket"]
    xs = np.arange(len(keys))
    w = 0.36
    act = [b[k]["empirical_bluff_rate"] * 100 for k, _ in keys]
    prd = [b[k]["mean_predicted_prob"] * 100 for k, _ in keys]
    ax.bar(xs - w / 2, act, w, color=RED, label="真人实际诈唬率", zorder=2)
    ax.bar(xs + w / 2, prd, w, color=TEAL, label="模型预测诈唬概率", zorder=2)
    for xi, a, p in zip(xs, act, prd):
        ax.text(xi - w / 2, a + 1.5, f"{a:.0f}%", ha="center", fontsize=9, color=INK)
        ax.text(xi + w / 2, p + 1.5, f"{p:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xs, [f"{lab}\n(n={b[k]['n']})" for k, lab in keys], fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("诈唬概率 %")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("真人局：按声称张数拆分（仍有手牌时）", loc="left", fontsize=11.5, color=INK, fontweight="bold")

    ax = axes[1]
    groups = [("vs_ai", "对 AI 对手"), ("vs_human", "对真人")]
    xs = np.arange(len(groups))
    act = [blk[g]["empirical_bluff_rate"] * 100 for g, _ in groups]
    prd = [blk[g]["mean_predicted_prob"] * 100 for g, _ in groups]
    ax.bar(xs - w / 2, act, w, color=RED, zorder=2, label="实际诈唬率")
    ax.bar(xs + w / 2, prd, w, color=TEAL, zorder=2, label="平均预测概率")
    for xi, a, p in zip(xs, act, prd):
        ax.text(xi - w / 2, a + 1.5, f"{a:.0f}%", ha="center", fontsize=9, color=INK)
        ax.text(xi + w / 2, p + 1.5, f"{p:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xs, [f"{lab}\n(n={blk[g]['n']}，AUC {blk[g]['roc_auc']:.2f})" for g, lab in groups], fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("同一模型面对不同对手", loc="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "fig_c_human_vs_ai_belief.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=Path("results/adaptive_v6_20261203"))
    ap.add_argument("--output-dir", type=Path, default=Path("docs/ppt_figures"))
    ap.add_argument("--font", default=None, help="Path to a CJK-capable font file")
    args = ap.parse_args()
    setup_font(args.font)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig_training(args.results_dir, args.output_dir)
    fig_eval(args.results_dir, args.output_dir)
    fig_human(args.results_dir, args.output_dir)
    print("wrote", *sorted(p.name for p in args.output_dir.glob("fig_*.png")))


if __name__ == "__main__":
    main()

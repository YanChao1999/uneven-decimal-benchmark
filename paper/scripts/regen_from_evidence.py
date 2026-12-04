#!/usr/bin/env python3
"""Regenerate paper figures strictly from paper/data/*.json evidence files."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper" / "data"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main() -> None:
    stats = json.loads((DATA / "paper_stats.json").read_text())
    focus = [
        "Qwen2.5-1.5B",
        "Qwen2.5-3B",
        "Qwen2.5-7B",
        "DS-chat",
        "DS-flash",
        "DS-v4-pro",
    ]
    colors = {
        "Qwen2.5-1.5B": "#9ecae1",
        "Qwen2.5-3B": "#6baed6",
        "Qwen2.5-7B": "#08519c",
        "DS-chat": "#fdae6b",
        "DS-flash": "#e6550d",
        "DS-v4-pro": "#31a354",
    }
    marg: dict = defaultdict(lambda: defaultdict(dict))
    for row in stats["marginals"]:
        marg[row["short"]][row["axis"]][row["level"]] = row
    F_map = {0: 4, 1: 6, 2: 8}
    C_map = {0: 0.0, 1: 0.25, 2: 0.5, 3: 1.0}

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), sharey=True)
    handles = []
    for ax, axname, title, mapper, xt in [
        (axes[0], "F", "Fractional length $F$", F_map, [4, 6, 8]),
        (axes[1], "C", r"Carry density $\rho$", C_map, [0, 0.25, 0.5, 1.0]),
        (axes[2], "N", "Chain length $N$", None, [2, 3, 4, 6, 8]),
    ]:
        for m in focus:
            levels = sorted(marg[m][axname])
            xs = [(mapper[lv] if mapper else lv) for lv in levels]
            ys = [marg[m][axname][lv]["acc"] for lv in levels]
            lo = [
                marg[m][axname][lv]["acc"] - marg[m][axname][lv]["ci95_lo"]
                for lv in levels
            ]
            hi = [
                marg[m][axname][lv]["ci95_hi"] - marg[m][axname][lv]["acc"]
                for lv in levels
            ]
            thick = 2.8 if m == "Qwen2.5-7B" else 1.4
            ms = 7 if m == "Qwen2.5-7B" else 4
            z = 5 if m == "Qwen2.5-7B" else 2
            marker = "D" if m == "Qwen2.5-7B" else "o"
            h = ax.errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                marker=marker,
                lw=thick,
                ms=ms,
                color=colors[m],
                label=m + (" (focus)" if m == "Qwen2.5-7B" else ""),
                capsize=2,
                zorder=z,
            )
            if ax is axes[0]:
                handles.append(h)
        ax.set_xlabel(title)
        ax.set_xticks(xt)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy")
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        ncol=6,
        fontsize=8,
        bbox_to_anchor=(0.5, 1.10),
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(FIG / "fig_marginals.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_marginals.png", dpi=180, bbox_inches="tight")
    plt.close()

    # thinking figure from paper_stats
    cmp = stats["thinking_density720"]
    hard = stats["thinking_hard30_flash"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    ax = axes[0]
    x = np.arange(len(cmp))
    w = 0.35
    on = [c["think_on"]["acc"] for c in cmp]
    off = [c["think_off"]["acc"] for c in cmp]
    onerr = np.array(
        [
            [c["think_on"]["acc"] - c["think_on"]["ci95_lo"] for c in cmp],
            [c["think_on"]["ci95_hi"] - c["think_on"]["acc"] for c in cmp],
        ]
    )
    offerr = np.array(
        [
            [c["think_off"]["acc"] - c["think_off"]["ci95_lo"] for c in cmp],
            [c["think_off"]["ci95_hi"] - c["think_off"]["acc"] for c in cmp],
        ]
    )
    b1 = ax.bar(x - w / 2, on, w, yerr=onerr, label="Thinking ON", color="#4C78A8", capsize=2)
    b2 = ax.bar(x + w / 2, off, w, yerr=offerr, label="Thinking OFF", color="#F58518", capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["flash", "reasoner", "v4-pro", "chat"], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Density grid (720)")
    ax.grid(True, axis="y", alpha=0.3)
    ax = axes[1]
    ax.bar(
        [0, 1],
        [hard["think_on"]["acc"], hard["think_off"]["acc"]],
        yerr=[
            [
                hard["think_on"]["acc"] - hard["think_on"]["ci95_lo"],
                hard["think_off"]["acc"] - hard["think_off"]["ci95_lo"],
            ],
            [
                hard["think_on"]["ci95_hi"] - hard["think_on"]["acc"],
                hard["think_off"]["ci95_hi"] - hard["think_off"]["acc"],
            ],
        ],
        color=["#4C78A8", "#F58518"],
        capsize=3,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Thinking ON", "Thinking OFF"], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_title(r"Hard30 flash ($F\leq 30$)")
    ax.set_ylabel("Accuracy")
    ax.grid(True, axis="y", alpha=0.3)
    fig.legend([b1, b2], ["Thinking ON", "Thinking OFF"], loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(FIG / "fig_thinking.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_thinking.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("regenerated fig_marginals + fig_thinking from", DATA / "paper_stats.json")


if __name__ == "__main__":
    main()

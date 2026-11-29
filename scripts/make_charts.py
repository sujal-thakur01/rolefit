"""Generate docs/results.png and docs/latency.png from the eval output files.

Usage:
    python scripts/make_charts.py

Reads:
    evals/results/metrics.json
    evals/results/latency.json

Writes:
    docs/results.png   -- grouped bar chart of nDCG@10 and MRR@10 for all six arms
    docs/latency.png   -- bar chart of p50 / p95 / p99 client and server latency
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless, no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).parent.parent
METRICS_FILE = ROOT / "evals" / "results" / "metrics.json"
LATENCY_FILE = ROOT / "evals" / "results" / "latency.json"
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

FONT_FAMILY = "sans-serif"
BACKGROUND = "#FFFFFF"
GRID_COLOR = "#E5E5E5"
LABEL_COLOR = "#333333"

plt.rcParams.update(
    {
        "font.family": FONT_FAMILY,
        "axes.facecolor": BACKGROUND,
        "figure.facecolor": BACKGROUND,
        "axes.edgecolor": "#CCCCCC",
        "axes.labelcolor": LABEL_COLOR,
        "xtick.color": LABEL_COLOR,
        "ytick.color": LABEL_COLOR,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "text.color": LABEL_COLOR,
    }
)


# ---------------------------------------------------------------------------
# Chart 1: nDCG@10 and MRR@10 for all six arms
# ---------------------------------------------------------------------------

def make_results_chart() -> None:
    with open(METRICS_FILE) as f:
        data = json.load(f)

    arms_raw = data["arms"]

    # Display-friendly arm names in pipeline order
    arm_order = ["tsrank", "bm25", "dense", "hybrid", "ce_rerank", "llm_rerank"]
    arm_labels = {
        "tsrank": "tsrank\n(Postgres FTS)",
        "bm25": "BM25\n(lexical)",
        "dense": "dense\n(pgvector)",
        "hybrid": "hybrid\n(BM25 + dense, RRF)",
        "ce_rerank": "hybrid +\nce_rerank",
        "llm_rerank": "hybrid +\nllm_rerank",
    }

    ndcg_vals = [arms_raw[a]["ndcg@10"] for a in arm_order]
    mrr_vals  = [arms_raw[a]["mrr@10"]  for a in arm_order]

    x = np.arange(len(arm_order))
    width = 0.35

    # Colour palette: two complementary, accessible colours
    COLOR_NDCG = "#2E6FD9"   # blue
    COLOR_MRR  = "#E0882A"   # amber

    fig, ax = plt.subplots(figsize=(10, 5.2))

    bars1 = ax.bar(x - width / 2, ndcg_vals, width, label="nDCG@10", color=COLOR_NDCG, zorder=3)
    bars2 = ax.bar(x + width / 2, mrr_vals,  width, label="MRR@10",  color=COLOR_MRR,  zorder=3)

    # Value labels on top of bars
    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=8, color=COLOR_NDCG, fontweight="bold",
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=8, color=COLOR_MRR, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([arm_labels[a] for a in arm_order], fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 1.13)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_title(
        "Retrieval quality — 15 queries, LLM judged",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.legend(fontsize=10, framealpha=0.9)

    fig.tight_layout()
    out = DOCS_DIR / "results.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Chart 2: p50 / p95 / p99 client and server latency
# ---------------------------------------------------------------------------

def make_latency_chart() -> None:
    with open(LATENCY_FILE) as f:
        data = json.load(f)

    client = data["client_ms"]
    server = data["server_ms"]

    percentiles = ["p50", "p95", "p99"]
    client_vals = [client[p] for p in percentiles]
    server_vals = [server[p] for p in percentiles]

    x = np.arange(len(percentiles))
    width = 0.35

    COLOR_CLIENT = "#2E6FD9"
    COLOR_SERVER = "#52B788"   # green

    fig, ax = plt.subplots(figsize=(7, 4.4))

    bars1 = ax.bar(x - width / 2, client_vals, width, label="Client latency (ms)", color=COLOR_CLIENT, zorder=3)
    bars2 = ax.bar(x + width / 2, server_vals, width, label="Server latency (ms)", color=COLOR_SERVER, zorder=3)

    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{bar.get_height():.0f}",
            ha="center", va="bottom", fontsize=9, color=COLOR_CLIENT, fontweight="bold",
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{bar.get_height():.0f}",
            ha="center", va="bottom", fontsize=9, color=COLOR_SERVER, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(percentiles, fontsize=11)
    ax.set_ylabel("Milliseconds", fontsize=10)
    max_val = max(client_vals + server_vals)
    ax.set_ylim(0, max_val * 1.22)
    ax.set_title(
        "/api/search rerank mode — 45 measured requests",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.legend(fontsize=10, framealpha=0.9)

    # Hardware note
    hw = data.get("hardware", {})
    note = f"Apple {hw.get('cpu', '')} · Docker · mode=rerank · top_k=10"
    ax.annotate(
        note,
        xy=(0.5, -0.15), xycoords="axes fraction",
        ha="center", fontsize=7.5, color="#888888",
    )

    fig.tight_layout()
    out = DOCS_DIR / "latency.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    make_results_chart()
    make_latency_chart()
    print("done")

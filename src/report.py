"""Painel CLI + gráficos: funil, cohort heatmap, correlações."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from .funnel import ResultadoFunil
from .cohort import ResultadoCohort
from .stats import ResultadoStats

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def imprimir(funil_r: ResultadoFunil, cohort_r: ResultadoCohort,
             stats_r: ResultadoStats, n_tracks: int, output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'═'*56}")
    print("  SPOTIFY — FUNIL DE POPULARIDADE & ANÁLISE DE COHORT")
    print(f"  Faixas: {n_tracks:,}")
    print(f"{'═'*56}")
    print(f"\n  {'Tier':<25} {'N':>7} {'% Total':>8} {'Conversão':>10}")
    for _, row in funil_r.funil.iterrows():
        conv = f"{row['conversion_rate']:.1f}%" if not np.isnan(row["conversion_rate"]) else "—"
        print(f"  {row['tier']:<25} {row['count']:>7,} {row['pct_total']:>7.1f}% {conv:>10}")
    print()
    print("  ── Testes de Hipótese ──────────────────────────────")
    exp = stats_r.explicit_test
    print(f"  H1 Explicit  : {exp['conclusao']}  (p={exp['p_value']:.4f})")
    print(f"     Explicit={exp['mean_explicit']:.1f}  vs  Não-explicit={exp['mean_non_explicit']:.1f}")
    gen = stats_r.genero_test
    print(f"  H2 Gêneros   : {gen['conclusao']}  (p={gen['p_value']:.4f})")
    print()
    print("  ── Top 3 Correlações com Popularidade (Spearman) ──")
    for feat, r in stats_r.correlacoes.head(3).items():
        print(f"  {feat:<22} r = {r:+.3f}")
    print(f"{'═'*56}\n")

    _funnel_chart(funil_r, output_dir)
    _cohort_heatmap(cohort_r, output_dir)
    _correlacao_bar(stats_r, output_dir)
    _top_genres_viral(funil_r, output_dir)


def _funnel_chart(funil_r: ResultadoFunil, out: Path):
    df = funil_r.funil
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(df)))
    bars = ax1.barh(df["tier"], df["count"], color=colors)
    ax1.set_xlabel("Número de faixas")
    ax1.set_title("Funil de Popularidade — Volume")
    ax1.grid(alpha=0.3, axis="x")
    for bar, n in zip(bars, df["count"]):
        ax1.text(bar.get_width() + 100, bar.get_y() + bar.get_height()/2,
                 f"{n:,}", va="center", fontsize=8)

    convs = df["conversion_rate"].dropna()
    ax2.bar(range(len(convs)), convs.values, color="steelblue")
    ax2.set_xticks(range(len(convs)))
    ax2.set_xticklabels(df["tier"].iloc[1:].tolist(), rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Taxa de conversão (%)")
    ax2.set_title("Conversão entre Tiers")
    ax2.axhline(100, color="gray", lw=1, ls="--")
    ax2.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(out / "funnel_popularidade.png", dpi=150, bbox_inches="tight")
    plt.close()


def _cohort_heatmap(cohort_r: ResultadoCohort, out: Path):
    mx = cohort_r.matriz_retencao
    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(mx.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(mx.columns)))
    ax.set_xticklabels(mx.columns, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(len(mx)))
    ax.set_yticklabels(mx.index, fontsize=9)
    plt.colorbar(im, ax=ax, label="% de faixas no tier")
    ax.set_title("Cohort — Distribuição de Popularidade por Gênero (%)")
    for i in range(len(mx)):
        for j in range(len(mx.columns)):
            ax.text(j, i, f"{mx.values[i, j]:.0f}",
                    ha="center", va="center", fontsize=7, color="black")
    plt.tight_layout()
    plt.savefig(out / "cohort_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


def _correlacao_bar(stats_r: ResultadoStats, out: Path):
    corrs = stats_r.correlacoes
    colors = ["steelblue" if v >= 0 else "crimson" for v in corrs.values]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(corrs.index[::-1], corrs.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Correlação de Spearman com Popularidade")
    ax.set_title("Correlação Audio Features × Popularidade")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(out / "correlacoes_audio.png", dpi=150, bbox_inches="tight")
    plt.close()


def _top_genres_viral(funil_r: ResultadoFunil, out: Path):
    top = funil_r.top_generos_viral
    fig, ax = plt.subplots(figsize=(9, 6))
    top[::-1].plot(kind="barh", ax=ax, color="gold", edgecolor="gray")
    ax.set_title("Top 10 Gêneros entre Faixas Virais (80–100)")
    ax.set_xlabel("Número de faixas")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(out / "top_genres_viral.png", dpi=150, bbox_inches="tight")
    plt.close()

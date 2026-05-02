"""
Relatório executivo A&R Manager — Hit Predictor + ROI por gênero.
"""

import io
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import carregar
from src.hit_predictor import treinar
from src.genre_roi import calcular as calcular_roi, top_generos

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _grafico_coefs(hp, out: Path):
    fig, ax = plt.subplots(figsize=(10, 6))
    cores = ["#27ae60" if c > 0 else "#c0392b" for c in hp.coeficientes.values]
    ax.barh(hp.coeficientes.index, hp.coeficientes.values, color=cores, alpha=0.85)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("Coeficiente padronizado (β)")
    ax.set_title(f"Hit Predictor — Drivers de viralização (ROC-AUC = {hp.roc_auc:.3f})")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _grafico_roi(df_roi: pd.DataFrame, out: Path):
    df_top = df_roi.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 7))
    cores = ["#27ae60" if r > 0 else "#c0392b" for r in df_top["roi_pct"]]
    ax.barh(df_top["genero"], df_top["roi_pct"], color=cores, alpha=0.85)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("ROI esperado (%)")
    ax.set_title("ROI por Gênero — Decisão A&R 2025")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    logger.info("Carregando catálogo Spotify...")
    df = carregar()

    logger.info("Treinando Hit Predictor...")
    hp = treinar(df, threshold_hit=60)

    logger.info("Calculando ROI por gênero...")
    df_roi = calcular_roi(df, threshold_hit=60)
    df_roi.to_csv(OUTPUT_DIR / "roi_por_genero.csv", index=False)

    df_top = top_generos(df_roi, top_k=10, roi_minimo=0.0)

    _grafico_coefs(hp, OUTPUT_DIR / "hit_predictor_coefs.png")
    _grafico_roi(df_roi, OUTPUT_DIR / "roi_genero.png")

    # Markdown
    lines = [
        "# A&R Strategy 2025 — Decisão Label Musical",
        "",
        "## Sumário Executivo",
        "",
        f"- **Catálogo benchmark:** {len(df):,} faixas",
        f"- **Threshold hit:** popularity ≥ {hp.threshold_hit}",
        f"- **Hit Predictor ROC-AUC:** {hp.roc_auc:.3f}",
        f"- **Gêneros com ROI > 0%:** {(df_roi['roi_pct'] > 0).sum()} de {len(df_roi)}",
        "",
        "---",
        "",
        "## 1. Hit Predictor — Drivers Sonoros",
        "",
        f"Logistic regression sobre audio features (popularity ≥ {hp.threshold_hit}).",
        "",
        "![Coefs](hit_predictor_coefs.png)",
        "",
        "**Top features que aumentam P(hit):**",
        "",
    ]
    top_pos = hp.coeficientes.sort_values(ascending=False).head(5)
    for feat, b in top_pos.items():
        odds = float(np.exp(b))
        lines.append(f"- **{feat}**: β = {b:+.3f} (odds × {odds:.2f} por σ)")

    lines += [
        "",
        "**Top features que reduzem P(hit):**",
        "",
    ]
    top_neg = hp.coeficientes.sort_values().head(5)
    for feat, b in top_neg.items():
        odds = float(np.exp(b))
        lines.append(f"- **{feat}**: β = {b:+.3f} (odds × {odds:.2f} por σ)")

    lines += [
        "",
        "## 2. ROI por Gênero",
        "",
        "![ROI Gênero](roi_genero.png)",
        "",
        "**Top 10 gêneros para alocação A&R 2025 (ROI > 0):**",
        "",
        "| Gênero | n | P(hit) | Custo Produção | Revenue Esperado | ROI |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in df_top.iterrows():
        lines.append(
            f"| {r['genero']} | {int(r['n'])} | {r['p_hit']*100:.1f}% | "
            f"${r['custo_producao']:,.0f} | ${r['revenue_esperado']:,.0f} | "
            f"{r['roi_pct']:.0f}% |"
        )

    lines += [
        "",
        "## 3. Perfil Sonoro do Hit",
        "",
        "Médias das audio features das faixas com popularity ≥ threshold:",
        "",
        "| Feature | Valor médio |",
        "|---|---|",
    ]
    for feat, val in hp.perfil_hit.items():
        lines.append(f"| {feat} | {val:.3f} |")

    lines += [
        "",
        "---",
        "",
        "## Metodologia",
        "",
        "- **Hit Predictor**: Logistic regression L2 com class_weight balanced.",
        "- **Standardização**: features z-score antes do fit (coefs são β padronizados).",
        "- **ROI**: (P(hit) × 5M streams × $0.004) − custo_produção_gênero.",
        "- **Custo produção**: heurística de mercado por gênero (variando $30k a $150k).",
    ]
    (OUTPUT_DIR / "relatorio_ar.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n{'═'*60}")
    print("  A&R STRATEGY 2025 — DECISÃO LABEL")
    print(f"{'═'*60}")
    print(f"  Catálogo                  {len(df):,} faixas")
    print(f"  Hit threshold             popularity ≥ {hp.threshold_hit}")
    print(f"  Hit Predictor ROC-AUC     {hp.roc_auc:.3f}")
    print(f"  Gêneros com ROI > 0       {(df_roi['roi_pct'] > 0).sum()} de {len(df_roi)}")
    print(f"  Top gênero ROI            {df_roi.iloc[0]['genero']} ({df_roi.iloc[0]['roi_pct']:.0f}%)")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()

"""
ROI por gênero musical para alocação de A&R.

Por que existe:
    Label tem orçamento Y para 10 produções em 2025. Qual gênero
    priorizar? ROI = P(hit) × receita_média_hit - custo_produção.

Heurística:
    P(hit) por gênero  : taxa observada de tracks ≥ tier "Popular"
    Custo produção     : valor médio de mercado por gênero (heurístico)
    Revenue por hit    : streams médio × $0.004 USD (royalty Spotify)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Custo médio de produção por gênero (USD; benchmark de mercado)
CUSTO_PRODUCAO_GENERO = {
    "pop":             80_000,
    "hip-hop":         100_000,
    "rock":            120_000,
    "edm":             40_000,
    "country":         60_000,
    "rap":             90_000,
    "indie":           30_000,
    "r-n-b":           70_000,
    "latin":           50_000,
    "k-pop":           150_000,
}
CUSTO_DEFAULT = 60_000

# Streams médios por hit (proxy para revenue)
STREAMS_MEDIO_POR_HIT = 100_000_000   # hits reais geram 100M+ streams
ROYALTY_PER_STREAM = 0.004            # USD


def calcular(
    df: pd.DataFrame,
    threshold_hit: int = 60,
    coluna_pop: str = "popularity",
    coluna_genre: str = "track_genre",
) -> pd.DataFrame:
    """Devolve tabela com P(hit), revenue esperado, ROI por gênero."""
    df = df.copy()
    df["is_hit"] = (df[coluna_pop] >= threshold_hit).astype(int)

    rows = []
    for genre, sub in df.groupby(coluna_genre):
        n = len(sub)
        if n < 50:
            continue
        p_hit = float(sub["is_hit"].mean())
        custo = CUSTO_PRODUCAO_GENERO.get(genre.lower(),
                CUSTO_PRODUCAO_GENERO.get(str(genre).lower().split("-")[0], CUSTO_DEFAULT))
        revenue_hit = STREAMS_MEDIO_POR_HIT * ROYALTY_PER_STREAM
        roi = (p_hit * revenue_hit - custo) / custo if custo > 0 else 0
        rows.append({
            "genero": genre,
            "n": n,
            "p_hit": p_hit,
            "custo_producao": custo,
            "revenue_esperado": p_hit * revenue_hit,
            "roi_pct": roi * 100,
        })

    return pd.DataFrame(rows).sort_values("roi_pct", ascending=False)


def top_generos(df_roi: pd.DataFrame, top_k: int = 10,
                roi_minimo: float = 0.0) -> pd.DataFrame:
    """Devolve top-K com ROI ≥ mínimo."""
    return df_roi[df_roi["roi_pct"] >= roi_minimo * 100].head(top_k)

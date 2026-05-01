"""
Análise de Funil de Popularidade.

Funil: Desconhecido → Emergente → Crescendo → Popular → Viral
Métricas: volume por tier, taxa de conversão entre tiers, drop-off.
"""

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ResultadoFunil:
    funil: pd.DataFrame           # tier | count | pct_total | conversion_rate
    top_generos_viral: pd.Series  # Top géneros no tier Viral
    explicit_por_tier: pd.DataFrame


def analisar_funil(df: pd.DataFrame) -> ResultadoFunil:
    from .ingest import POP_LABELS

    counts = df["popularity_tier"].value_counts().reindex(POP_LABELS).fillna(0).astype(int)
    total  = len(df)

    funil = pd.DataFrame({
        "tier":            POP_LABELS,
        "count":           counts.values,
        "pct_total":       counts.values / total * 100,
        "conversion_rate": [float("nan")] + [
            counts.values[i] / counts.values[i-1] * 100 if counts.values[i-1] > 0 else 0
            for i in range(1, len(POP_LABELS))
        ],
    })

    viral_mask = df["popularity_tier"] == POP_LABELS[-1]
    top_generos = df.loc[viral_mask, "track_genre"].value_counts().head(10)

    explicit_tier = (
        df.groupby("popularity_tier", observed=True)["explicit"]
        .mean()
        .reindex(POP_LABELS)
        .rename("explicit_rate")
        .reset_index()
    )

    logger.info("Funil — %d tiers | Viral: %.1f%% das faixas",
                len(POP_LABELS), funil.iloc[-1]["pct_total"])
    return ResultadoFunil(
        funil=funil,
        top_generos_viral=top_generos,
        explicit_por_tier=explicit_tier,
    )

"""
Análise de Cohort por Gênero.

Cohort = grupo de faixas de um mesmo gênero.
Retenção = % de faixas do cohort que atingem cada tier de popularidade.

Matriz: gêneros (linhas) × tiers (colunas) → % de retenção
"""

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

TOP_N_GENEROS = 15


@dataclass
class ResultadoCohort:
    matriz_retencao: pd.DataFrame   # gênero × tier — % atingindo cada tier
    top_generos: list[str]
    stats_por_genero: pd.DataFrame  # pop_mean, pop_std, count


def analisar_cohort(df: pd.DataFrame) -> ResultadoCohort:
    from .ingest import POP_LABELS

    top_generos = (
        df["track_genre"].value_counts().head(TOP_N_GENEROS).index.tolist()
    )
    df_top = df[df["track_genre"].isin(top_generos)].copy()

    retencao = {}
    for genero in top_generos:
        sub = df_top[df_top["track_genre"] == genero]
        n   = len(sub)
        row = {}
        for tier in POP_LABELS:
            n_tier = (sub["popularity_tier"] == tier).sum()
            row[tier] = n_tier / n * 100 if n > 0 else 0.0
        retencao[genero] = row

    matriz = pd.DataFrame(retencao).T[POP_LABELS]

    stats = (
        df_top.groupby("track_genre")["popularity"]
        .agg(pop_mean="mean", pop_std="std", count="count")
        .loc[top_generos]
        .sort_values("pop_mean", ascending=False)
    )

    logger.info("Cohort — %d gêneros analisados", len(top_generos))
    return ResultadoCohort(
        matriz_retencao=matriz,
        top_generos=top_generos,
        stats_por_genero=stats,
    )

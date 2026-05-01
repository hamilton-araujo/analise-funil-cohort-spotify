"""
Testes de Hipótese e correlações.

H1: Faixas explícitas têm popularidade maior que não-explícitas (Mann-Whitney U)
H2: Popularidade difere entre gêneros top-5 (Kruskal-Wallis)
H3: Correlação entre audio features e popularidade (Spearman)
"""

import logging
from dataclasses import dataclass, field

import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

ALPHA = 0.05


@dataclass
class ResultadoStats:
    explicit_test: dict    # statistic, p_value, conclusao
    genero_test: dict      # statistic, p_value, conclusao
    correlacoes: pd.Series # Spearman corr de audio features com popularity


def analisar_hipoteses(df: pd.DataFrame) -> ResultadoStats:
    explicit  = _teste_explicit(df)
    genero    = _teste_genero(df)
    corrs     = _correlacoes(df)

    logger.info("Explicit H1 p=%.4f | Gênero H2 p=%.4f",
                explicit["p_value"], genero["p_value"])
    return ResultadoStats(
        explicit_test=explicit,
        genero_test=genero,
        correlacoes=corrs,
    )


def _teste_explicit(df: pd.DataFrame) -> dict:
    g_exp = df.loc[df["explicit"] == 1, "popularity"]
    g_nex = df.loc[df["explicit"] == 0, "popularity"]
    stat, p = stats.mannwhitneyu(g_exp, g_nex, alternative="two-sided")
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "mean_explicit": float(g_exp.mean()),
        "mean_non_explicit": float(g_nex.mean()),
        "conclusao": "Rejeita H0" if p < ALPHA else "Não rejeita H0",
    }


def _teste_genero(df: pd.DataFrame) -> dict:
    top5 = df["track_genre"].value_counts().head(5).index.tolist()
    grupos = [df.loc[df["track_genre"] == g, "popularity"].values for g in top5]
    stat, p = stats.kruskal(*grupos)
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "generos": top5,
        "conclusao": "Rejeita H0 — popularidade difere entre gêneros" if p < ALPHA
                     else "Não rejeita H0",
    }


def _correlacoes(df: pd.DataFrame) -> pd.Series:
    from .ingest import AUDIO_FEATURES
    corrs = {}
    for feat in AUDIO_FEATURES:
        r, _ = stats.spearmanr(df[feat], df["popularity"])
        corrs[feat] = float(r)
    return pd.Series(corrs).sort_values(key=abs, ascending=False)

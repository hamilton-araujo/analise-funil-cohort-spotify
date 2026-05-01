"""Testes unitários do pipeline Spotify."""

import numpy as np
import pandas as pd
import pytest

from src.ingest import _limpar, POP_LABELS
from src.funnel import analisar_funil
from src.cohort import analisar_cohort
from src.stats import analisar_hipoteses


def _df_sintetico(n=500, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "track_id":          [f"id{i}" for i in range(n)],
        "artists":           ["Artist"] * n,
        "album_name":        ["Album"] * n,
        "track_name":        ["Track"] * n,
        "popularity":        rng.integers(0, 101, n),
        "duration_ms":       rng.integers(60000, 300000, n),
        "explicit":          rng.integers(0, 2, n),
        "danceability":      rng.uniform(0, 1, n),
        "energy":            rng.uniform(0, 1, n),
        "key":               rng.integers(0, 12, n),
        "loudness":          rng.uniform(-20, 0, n),
        "mode":              rng.integers(0, 2, n),
        "speechiness":       rng.uniform(0, 1, n),
        "acousticness":      rng.uniform(0, 1, n),
        "instrumentalness":  rng.uniform(0, 1, n),
        "liveness":          rng.uniform(0, 1, n),
        "valence":           rng.uniform(0, 1, n),
        "tempo":             rng.uniform(60, 200, n),
        "time_signature":    rng.integers(3, 6, n),
        "track_genre":       rng.choice(["pop", "rock", "jazz", "hip-hop", "classical",
                                          "latin", "edm", "r&b", "metal", "folk"], n),
    })


class TestIngest:
    def test_tier_criado(self):
        df = _limpar(_df_sintetico())
        assert "popularity_tier" in df.columns

    def test_sem_duplicados(self):
        df0 = _df_sintetico()
        df0.loc[1, "track_id"] = df0.loc[0, "track_id"]
        df_clean = _limpar(df0)
        assert df_clean["track_id"].nunique() == len(df_clean)

    def test_duration_min(self):
        df = _limpar(_df_sintetico())
        assert "duration_min" in df.columns
        assert (df["duration_min"] > 0).all()


class TestFunil:
    def setup_method(self):
        self.df = _limpar(_df_sintetico())

    def test_funil_tiers(self):
        resultado = analisar_funil(self.df)
        assert len(resultado.funil) == len(POP_LABELS)

    def test_pct_soma_100(self):
        resultado = analisar_funil(self.df)
        assert abs(resultado.funil["pct_total"].sum() - 100) < 1.0


class TestCohort:
    def test_matriz_shape(self):
        df = _limpar(_df_sintetico())
        resultado = analisar_cohort(df)
        assert resultado.matriz_retencao.shape[1] == len(POP_LABELS)

    def test_rows_somam_100(self):
        df = _limpar(_df_sintetico())
        resultado = analisar_cohort(df)
        row_sums = resultado.matriz_retencao.sum(axis=1)
        assert (abs(row_sums - 100) < 1.0).all()


class TestStats:
    def test_correlacoes_range(self):
        df = _limpar(_df_sintetico())
        resultado = analisar_hipoteses(df)
        assert (resultado.correlacoes.abs() <= 1.0).all()

    def test_pvalues_validos(self):
        df = _limpar(_df_sintetico())
        resultado = analisar_hipoteses(df)
        assert 0 <= resultado.explicit_test["p_value"] <= 1
        assert 0 <= resultado.genero_test["p_value"] <= 1

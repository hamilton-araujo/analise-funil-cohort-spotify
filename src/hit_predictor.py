"""
Hit Predictor — Logistic Regression sobre audio features.

Por que existe:
    O catálogo Spotify diz QUE faixas viralizaram (popularity ≥ 60).
    A&R quer saber POR QUE — qual o perfil sonoro de hit?
    Logistic regression sobre audio features (danceability, energy,
    valence, etc.) revela coeficientes interpretáveis: aumentar
    danceability em 0.1 multiplica odds de hit por exp(β·0.1).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]


@dataclass
class HitPredictorResultado:
    coeficientes:    pd.Series   # com βs padronizados
    odds_ratios:     pd.Series   # exp(β)
    roc_auc:         float
    threshold_hit:   int
    perfil_hit:      pd.Series   # média das audio features dos hits


def treinar(
    df: pd.DataFrame,
    threshold_hit: int = 60,
    coluna_pop: str = "popularity",
) -> HitPredictorResultado:
    """Treina logistic regression e devolve coefs + ROC-AUC."""
    cols = [c for c in AUDIO_FEATURES if c in df.columns]
    sub = df[cols + [coluna_pop]].dropna()

    y = (sub[coluna_pop] >= threshold_hit).astype(int)
    if y.sum() < 30 or (1 - y).sum() < 30:
        # Threshold inviável, ajusta
        threshold_hit = int(sub[coluna_pop].quantile(0.85))
        y = (sub[coluna_pop] >= threshold_hit).astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(sub[cols])

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X, y)

    proba = clf.predict_proba(X)[:, 1]
    auc = float(roc_auc_score(y, proba))

    coefs = pd.Series(clf.coef_[0], index=cols).sort_values()
    odds = np.exp(coefs).rename("odds_ratio")

    perfil = sub.loc[y == 1, cols].mean()

    return HitPredictorResultado(
        coeficientes=coefs,
        odds_ratios=odds,
        roc_auc=auc,
        threshold_hit=threshold_hit,
        perfil_hit=perfil,
    )

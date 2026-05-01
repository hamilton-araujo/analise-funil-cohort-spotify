"""Carga e limpeza do Spotify Tracks Dataset."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "spotify_tracks.csv"

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]

POP_BINS   = [0, 20, 40, 60, 80, 100]
POP_LABELS = ["Desconhecido (0–20)", "Emergente (20–40)",
              "Crescendo (40–60)", "Popular (60–80)", "Viral (80–100)"]


def carregar() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em {CSV_PATH}.\n"
            "Baixe via: kaggle datasets download -d maharshipandya/-spotify-tracks-dataset"
        )
    df = pd.read_csv(CSV_PATH)
    df = _limpar(df)
    logger.info("Dataset carregado: %d faixas | %d gêneros", len(df), df["track_genre"].nunique())
    return df


def _limpar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df = df.dropna(subset=["popularity"] + AUDIO_FEATURES)
    df = df.drop_duplicates(subset=["track_id"])
    df["duration_min"] = df["duration_ms"] / 60_000
    df["popularity_tier"] = pd.cut(
        df["popularity"], bins=POP_BINS, labels=POP_LABELS, include_lowest=True,
    )
    logger.info("Após limpeza: %d faixas | popularidade média: %.1f",
                len(df), df["popularity"].mean())
    return df.reset_index(drop=True)


def resumo(df: pd.DataFrame) -> None:
    print(f"\n{'─'*54}")
    print(f"  Spotify Tracks — {len(df):,} faixas")
    print(f"{'─'*54}")
    print(f"  Gêneros         : {df['track_genre'].nunique()}")
    print(f"  Popularidade    : média {df['popularity'].mean():.1f}  (0–100)")
    print(f"  Explicit        : {df['explicit'].mean():.1%}")
    print(f"  Duração média   : {df['duration_min'].mean():.1f} min")
    print(f"{'─'*54}\n")

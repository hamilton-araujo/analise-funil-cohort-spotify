"""CLI — Análise de Funil e Cohort Spotify."""

import argparse
import io
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def _parse():
    p = argparse.ArgumentParser(description="Spotify Funnel & Cohort Analytics")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main():
    args = _parse()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    from .ingest import carregar, resumo
    from .funnel import analisar_funil
    from .cohort import analisar_cohort
    from .stats import analisar_hipoteses as testar
    from .report import imprimir

    df = carregar()
    resumo(df)

    funil_r  = analisar_funil(df)
    cohort_r = analisar_cohort(df)
    stats_r  = testar(df)

    imprimir(funil_r, cohort_r, stats_r, len(df), args.output_dir)


if __name__ == "__main__":
    main()

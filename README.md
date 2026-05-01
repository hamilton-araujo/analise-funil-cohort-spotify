# Análise de Funil e Cohort — Spotify Tracks

Pipeline de Analytics para análise do funil de popularidade musical e cohort de gêneros no Spotify, com testes de hipótese estatísticos.

## Dataset

**Spotify Tracks Dataset** — Kaggle (`maharshipandya/-spotify-tracks-dataset`)  
114.000 faixas | 113 gêneros | audio features completas

## Stack

| Camada | Tecnologia |
|---|---|
| Funil | Tiers de popularidade (0–100) |
| Cohort | Retenção por gênero musical |
| Hipóteses | Mann-Whitney U · Kruskal-Wallis · Spearman |
| Visualização | matplotlib |

## Pipeline

```
Carga → Funil (tiers) → Cohort (por gênero) → Hipóteses → Relatório
```

## Resultados

```
════════════════════════════════════════════════════════
  SPOTIFY — FUNIL DE POPULARIDADE & ANÁLISE DE COHORT
  Faixas: 89,741
════════════════════════════════════════════════════════
  Tier                     N    % Total  Conversão
  Desconhecido (0–20)  25,092    28.0%         —
  Emergente (20–40)    30,033    33.5%     119.7%
  Crescendo (40–60)    25,781    28.7%      85.8%
  Popular (60–80)       8,335     9.3%      32.3%
  Viral (80–100)          500     0.6%       6.0%

  H1 Explicit: Rejeita H0 (p<0.001) — Explicit=36.9 vs 32.9
  H2 Gêneros: Popularidade difere entre gêneros (p<0.001)
  Top correlação: instrumentalness r=-0.124
════════════════════════════════════════════════════════
```

**Insight**: Apenas 6% das faixas que chegam ao tier "Popular" alcançam o nível "Viral". Faixas explícitas são ~12% mais populares em média.

## Estrutura

```
├── src/
│   ├── ingest.py   # Carga e criação de tiers
│   ├── funnel.py   # Análise de funil de popularidade
│   ├── cohort.py   # Cohort por gênero musical
│   ├── stats.py    # Testes de hipótese + correlações
│   ├── report.py   # Painel CLI + gráficos
│   └── main.py     # CLI argparse
├── data/
├── output/
├── tests/
└── requirements.txt
```

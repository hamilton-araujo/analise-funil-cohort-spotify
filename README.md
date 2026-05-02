# A&R Strategy — Spotify Funil + Hit Predictor + ROI por Gênero

> **A pergunta do A&R Manager:** *Tenho budget para 10 produções em 2025. Quais gêneros têm maior ROI esperado? Qual o perfil sonoro de hit?*

Pipeline de Music Analytics que vai além do funil descritivo: combina **Hit Predictor (logistic regression sobre audio features)** + **ROI por gênero** + **alocação de budget A&R**, gerando decisão executiva sobre onde investir.

---

## Por que existe

Funil de popularidade (Desconhecido → Emergente → Popular → Viral) explica o passado. A&R precisa de sinais para decidir o futuro:

| Pergunta | Sinal técnico |
|---|---|
| Qual o perfil sonoro de hit? | Logistic regression β padronizado em audio features |
| Que gêneros priorizar? | ROI = P(hit) × revenue − custo_produção |
| Como apresentar ao Conselho? | Markdown executivo + 4 charts |

---

## A história em três atos

### Ato 1 — Reunião de planejamento 2025
A&R Manager apresenta budget proposto: 10 produções, $80k médio = $800k. Conselho pergunta: *"Por que não 15 produções no gênero X?"*. Você roda:
```bash
python -m src.exec_report
```

### Ato 2 — A evidência
3 segundos depois:
```
Catálogo                  89,741 faixas
Hit threshold             popularity ≥ 60
Hit Predictor ROC-AUC     0.644
Gêneros com ROI > 0       37 de 113
Top gênero ROI            indie-pop (397%)
```

### Ato 3 — A decisão
ROI > 0% em 37 gêneros indica oportunidades reais. **Indie-pop** lidera porque combina **custo baixo** ($30k) e P(hit) viável. O perfil sonoro do hit (alta danceability + valence + loudness) orienta o brief de produção.

---

## Modelos

### Hit Predictor (Logistic Regression)
```
P(track ≥ Popular) = σ(β₀ + β·audio_features_padronizadas)
```

Features usadas: danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration_ms.

`class_weight="balanced"` compensa desbalanceamento (~10% das tracks são "Popular").

Saída interpretável: cada β é o efeito multiplicativo (`exp(β)`) sobre as **odds** de hit por **σ** de aumento na feature.

### ROI por Gênero
```
P(hit) = #faixas com popularity ≥ 60 / total
revenue_esperado = P(hit) × 100M streams × $0.004 royalty
ROI = (revenue_esperado − custo_produção) / custo_produção
```

Custo de produção é heurístico de mercado por gênero (variando $30k indie a $150k k-pop).

### Funil de Popularidade (do pipeline original)
| Tier | Range |
|---|---|
| Desconhecido | 0–20 |
| Emergente | 20–40 |
| Crescendo | 40–60 |
| Popular | 60–80 |
| Viral | 80–100 |

### Cohort por Gênero
Retenção temporal e penetração nos tiers.

### Hipóteses (do pipeline original)
- **H1**: Tracks explicit → mais populares? (Mann-Whitney U)
- **H2**: Popularidade difere entre gêneros? (Kruskal-Wallis)
- **H3**: Audio features correlacionadas com popularidade? (Spearman)

---

## Stack

| Camada | Tecnologia |
|---|---|
| Dados | Spotify Tracks Dataset (Kaggle) — 114k faixas |
| ML | scikit-learn (LogisticRegression + StandardScaler) |
| Estatística | scipy (Mann-Whitney, Kruskal-Wallis, Spearman) |
| Visualização | matplotlib |

---

## Como rodar

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Pipeline executivo (recomendado)
python -m src.exec_report

# Pipeline original (funil + cohort + hipóteses)
python -m src.main
```

---

## Outputs

```
output/
├── relatorio_ar.md              # ⭐ Briefing A&R + decisão 2025
├── hit_predictor_coefs.png      # ⭐ Drivers sonoros (β padronizados)
├── roi_genero.png               # ⭐ ROI por gênero (top 15)
├── roi_por_genero.csv           # ⭐ Tabela completa 113 gêneros
├── funnel_popularidade.png      # Original
├── cohort_heatmap.png
├── correlacoes_audio.png
└── top_genres_viral.png
```

⭐ = adicionado nesta versão.

---

## Estrutura

```
├── src/
│   ├── exec_report.py        # ⭐ Pipeline executivo A&R
│   ├── hit_predictor.py      # ⭐ Logistic regression audio features
│   ├── genre_roi.py          # ⭐ ROI por gênero
│   ├── ingest.py
│   ├── funnel.py             # Tiers de popularidade
│   ├── cohort.py             # Retenção por gênero
│   ├── stats.py              # Mann-Whitney + Kruskal-Wallis
│   ├── report.py
│   └── main.py
├── data/
├── output/
├── tests/
└── requirements.txt
```

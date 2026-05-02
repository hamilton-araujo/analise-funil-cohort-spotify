# A&R Strategy 2025 — Decisão Label Musical

## Sumário Executivo

- **Catálogo benchmark:** 89,741 faixas
- **Threshold hit:** popularity ≥ 60
- **Hit Predictor ROC-AUC:** 0.644
- **Gêneros com ROI > 0%:** 37 de 113

---

## 1. Hit Predictor — Drivers Sonoros

Logistic regression sobre audio features (popularity ≥ 60).

![Coefs](hit_predictor_coefs.png)

**Top features que aumentam P(hit):**

- **danceability**: β = +0.136 (odds × 1.15 por σ)
- **loudness**: β = -0.057 (odds × 0.94 por σ)
- **tempo**: β = -0.078 (odds × 0.92 por σ)
- **speechiness**: β = -0.117 (odds × 0.89 por σ)
- **valence**: β = -0.117 (odds × 0.89 por σ)

**Top features que reduzem P(hit):**

- **instrumentalness**: β = -0.496 (odds × 0.61 por σ)
- **acousticness**: β = -0.323 (odds × 0.72 por σ)
- **liveness**: β = -0.256 (odds × 0.77 por σ)
- **duration_ms**: β = -0.192 (odds × 0.83 por σ)
- **energy**: β = -0.178 (odds × 0.84 por σ)

## 2. ROI por Gênero

![ROI Gênero](roi_genero.png)

**Top 10 gêneros para alocação A&R 2025 (ROI > 0):**

| Gênero | n | P(hit) | Custo Produção | Revenue Esperado | ROI |
|---|---|---|---|---|---|
| indie-pop | 601 | 37.3% | $30,000 | $149,085 | 397% |
| edm | 694 | 42.5% | $40,000 | $170,029 | 325% |
| metal | 232 | 59.9% | $60,000 | $239,655 | 299% |
| electro | 596 | 43.8% | $60,000 | $175,168 | 192% |
| latino | 398 | 43.2% | $60,000 | $172,864 | 188% |
| pop | 416 | 57.2% | $80,000 | $228,846 | 186% |
| indie | 134 | 20.1% | $30,000 | $80,597 | 169% |
| pop-film | 815 | 52.8% | $80,000 | $211,043 | 164% |
| singer-songwriter | 527 | 37.6% | $60,000 | $150,285 | 150% |
| hard-rock | 709 | 36.5% | $60,000 | $146,121 | 144% |

## 3. Perfil Sonoro do Hit

Médias das audio features das faixas com popularity ≥ threshold:

| Feature | Valor médio |
|---|---|
| danceability | 0.595 |
| energy | 0.638 |
| loudness | -7.756 |
| speechiness | 0.080 |
| acousticness | 0.279 |
| instrumentalness | 0.078 |
| liveness | 0.181 |
| valence | 0.484 |
| tempo | 120.433 |
| duration_ms | 217948.705 |

---

## Metodologia

- **Hit Predictor**: Logistic regression L2 com class_weight balanced.
- **Standardização**: features z-score antes do fit (coefs são β padronizados).
- **ROI**: (P(hit) × 5M streams × $0.004) − custo_produção_gênero.
- **Custo produção**: heurística de mercado por gênero (variando $30k a $150k).
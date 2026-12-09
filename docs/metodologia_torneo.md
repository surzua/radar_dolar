# Ficha metodológica — Torneo v1 (Etapa 2: Benchmarks)

Este documento fija el protocolo de evaluación retrospectiva del torneo de pronósticos USD/CLP antes de incorporar modelos de machine learning o variables externas (Etapas 3–5).

## 1. Definición del objetivo y horizontes

- **Serie objetivo:** Dólar observado diario del Banco Central de Chile (`F073.TCO.PRE.Z.D`).
- **Horizontes:** $h \in \{1, 5, 20\}$ **observaciones hábiles** de la serie objetivo (no días calendario).
- **Variable objetivo:** retorno logarítmico

$$r_{t, h} = \log\left(\frac{P_{t+h}}{P_t}\right)$$

- **Traducción a niveles CLP:** para cada cuantil predicho $\hat{q}_\tau$ en retorno,

$$\hat{P}_{t+h}^{(\tau)} = P_t \cdot \exp(\hat{q}_\tau)$$

con cuantiles estándar $\tau \in \{0{,}10,\ 0{,}50,\ 0{,}90\}$ (intervalo nominal del 80%).

## 2. Modelos de referencia (benchmarks)

Configuración congelada en [configs/tournament_v1.toml](../configs/tournament_v1.toml) con ventana móvil fija $W = 252$ observaciones hábiles (~1 año bursátil) y calentamiento mínimo de 252 retornos maduros:

1. **`naive_zero_return` (Nivel sin cambio + bandas empíricas centradas en 0):**
   - Pronóstico puntual: $\hat{r}_{t,h}^{(0{,}50)} = 0$ ($\hat{P}_{t+h}^{(0{,}50)} = P_t$).
   - Bandas: cuantiles empíricos 0,10 y 0,90 de los últimos $W$ retornos madurados, desplazados por su mediana empírica para conservar la dispersión histórica sin introducir deriva.
2. **`rolling_median_empirical` (Mediana móvil + cuantiles empíricos):**
   - Pronóstico puntual y bandas: cuantiles empíricos 0,10 / 0,50 / 0,90 de los últimos $W$ retornos ya madurados al corte $t$.

En ambos modelos se aplica ordenamiento monótono ($q_{10} \le q_{50} \le q_{90}$) para impedir cuantiles cruzados.

## 3. Protocolo temporal anti-filtración y embargo

- **Disponibilidad estricta en cada corte $t$:** solo se entregan al modelo retornos históricos $r_{s, h}$ que **ya maduraron en o antes de $t$** ($s + h \le t$, es decir, $s \le t - h$). Ningún precio posterior a $P_t$ influye en el pronóstico emitido en $t$.
- **Partición cronológica congelada (`development_end_date = 2024-12-31`):**
  - **Desarrollo (`development`):** cortes con `cutoff_date <= 2024-12-31` **y** `target_date <= 2024-12-31`. Aquí se comparan ideas y se ajustan decisiones.
  - **Embargo (`embargo`):** exactamente $h$ cortes cuya fecha de emisión está en $\le 2024\text{-}12\text{-}31$ pero cuyo objetivo $t + h$ cae en $2025+$. Estos cortes se registran por transparencia pero **se excluyen** de las métricas de desarrollo y periodo final para evitar etiquetas solapadas.
  - **Periodo final (`holdout`):** cortes con `cutoff_date > 2024-12-31` evaluados únicamente cuando madura su horizonte. **Prohibido hacer tuning sobre este periodo.**

## 4. Métricas reportadas

Se reportan siempre por horizonte, partición y subperiodo (año calendario), junto a la cantidad de observaciones `n_obs`:

- **Error puntual:** MAE en CLP, error absoluto mediano en CLP, MAE en retorno (%) y error mediano en retorno (%).
- **Calibración cuantílica:** *pinball loss* por cuantil ($0{,}10$, $0{,}50$, $0{,}90$) y promedio.
- **Utilidad de intervalos:** cobertura empírica del intervalo $[q_{10}, q_{90}]$ (objetivo nominal 80%) acompañada obligatoriamente del ancho promedio en CLP y porcentaje relativo.

> **Advertencia sobre ventanas solapadas:** para $h = 5$ y $h = 20$, dos pronósticos emitidos en días hábiles consecutivos comparten $h - 1$ días de movimiento del dólar. Por lo tanto, los errores consecutivos están autocorrelacionados y **no deben tratarse como muestras independientes** en pruebas estadísticas ingenuas.

## 5. Reproducción por CLI

```bash
uv run python scripts/run_tournament.py --config configs/tournament_v1.toml
```

Los artefactos resultantes (`predictions.parquet`, `metrics_overall.parquet`, `metrics_by_year.parquet` y `manifest.json`) se escriben atómicamente en `artifacts/tournament_v1/`.

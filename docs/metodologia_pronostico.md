# Ficha metodológica — Pronósticos probabilísticos y alertas (Etapa 3)

Este documento describe el protocolo, los modelos, la calibración y los límites de interpretación de la **Etapa 3** (*Modelos probabilísticos y alertas*) de Radar de shocks USD/CLP.

## 1. Objetivo y protocolo temporal

Se conserva exactamente el mismo protocolo anti-filtración y embargo fijado en el [Torneo v1](metodologia_torneo.md), con configuración congelada en [configs/forecast_v1.toml](../configs/forecast_v1.toml):

- **Serie objetivo:** Dólar observado diario del Banco Central de Chile (`F073.TCO.PRE.Z.D`).
- **Horizontes:** $h \in \{1, 5, 20\}$ observaciones hábiles de la serie.
- **Variable objetivo:** retorno logarítmico $r_{t, h} = \log(P_{t+h} / P_t)$, traducido a niveles mediante $\hat{P}_{t+h}^{(\tau)} = P_t \cdot \exp(\hat{q}_\tau)$.
- **Disponibilidad estricta en cada corte $t$:**
  - Las variables de entrada $X_t$ usan exclusivamente precios $P_{0..t}$ y calendario conocido en $t$ (corte 18:00 `America/Santiago`).
  - Los modelos se entrenan únicamente con pares $(X_s, r_{s, h})$ ya madurados ($s + h \le t$).
- **Reentrenamiento walk-forward:** cada `refit_step_obs = 21` observaciones hábiles (~1 mes hábil), con reentrenamiento forzado al cruzar el borde `development` / `holdout` y en el último corte vigente.
- **Partición cronológica congelada (`development_end_date = 2024-12-31`):**
  - `development`: cortes con `target_date <= 2024-12-31`.
  - `embargo`: $h$ cortes cuya ventana cruza `2024-12-31`, excluidos de las métricas de desarrollo y holdout.
  - `holdout`: cortes con `cutoff_date > 2024-12-31`, sin ajuste de hiperparámetros ni de umbrales de alerta.

## 2. Variables causales y política de vintages

Todas las variables activas se declaran en `src/radar_dolar/features/probabilistic.py` (`ACTIVE_FEATURE_SPECS`):

- **Retornos rezagados y magnitud:** `ret_1d`, `ret_2d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d`, `abs_ret_1d`, `abs_ret_5d`.
- **Volatilidad realizada y condicional:** `vol_5d`, `vol_10d`, `vol_20d`, `vol_60d`, `vol_ratio_5_20` y `ewma_vol_lambda94` ($\lambda = 0{,}94$).
- **Rangos móviles y posición:** `range_20d`, `range_60d`, `pos_in_range_20d`, `dist_ma_20d`, `dist_ma_60d`.
- **Calendario determinista:** `day_of_week`, `day_of_month`, `month_sin`, `month_cos`, `is_month_end_window`, `days_since_prev_obs`.

**Límite de vintages y variables exógenas:**
- Las series exógenas de mercado (cobre, índice amplio del dólar, monedas pares LatAm y tasas) permanecen registradas como candidatas pendientes hasta verificar fuente oficial, licencia, zona horaria y hora efectiva de publicación.
- Las series macroeconómicas mensuales revisables (IMACEC, IPC) se **excluyen de conclusiones estrictas** mientras no se cuente con *vintages* históricos fechados.

## 3. Modelos comparados

### A. Pronóstico cuantílico (0,10 / 0,50 / 0,90)

1. **`naive_zero_return` (Benchmark primario):** nivel sin cambio ($q_{50} = 0$) + bandas empíricas móviles centradas en 0 (ventana de 252 obs.).
2. **`rolling_median_empirical` (Benchmark secundario):** cuantiles empíricos 0,10 / 0,50 / 0,90 de los últimos 252 retornos maduros.
3. **`garch_t_volatility` (Referencia estadística de volatilidad):** GARCH(1,1) por QMLE gaussiana con grados de libertad Student-$t$ estimados sobre residuos estandarizados (y degradación determinista a EWMA si no converge bajo estacionariedad $\alpha + \beta < 0{,}995$). Proyecta la varianza acumulada $\hat{\sigma}^2_{t,h}$ analíticamente.
4. **`lgbm_quantile` (LightGBM cuantílico):** tres regresores `LGBMRegressor(objective="quantile")` regularizados (`max_depth=3`, `num_leaves=8`, `min_child_samples=30`, `reg_lambda=5.0`, semilla `42`).

**Detección y corrección de cuantiles cruzados:** antes de emitir cualquier pronóstico, se detecta si $\hat{q}_{10} > \hat{q}_{50}$ o $\hat{q}_{50} > \hat{q}_{90}$, se contabiliza el evento en el manifiesto y se aplica **reordenamiento monótono** (*quantile rearrangement*, Chernozhukov, Fernández-Val y Galichon, 2010), que asegura $\hat{q}_{10} \le \hat{q}_{50} \le \hat{q}_{90}$ sin deteriorar la pérdida pinball.

### B. Probabilidad de superar un umbral arbitrario

Tres cuantiles (`0,10 / 0,50 / 0,90`) **no definen una distribución completa** ni justifican interpolaciones arbitrarias de cola. Por ello, la calculadora de probabilidad `P(USD/CLP > umbral)` utiliza la **distribución predictiva explícita Student-$t$** del modelo `garch_t_volatility`, acompañada en todo momento de sus métricas de calibración fuera de muestra (PIT promedio y desviación estándar, cobertura empírica 50%/80% y Brier score).

### C. Clasificadores de alerta de movimiento fuerte

Evento objetivo configurado ex ante: $|r_{t, 5}| > 2{,}0\%$ (equivalente aproximado a un movimiento de $\pm 2\%$ en 5 observaciones hábiles).

1. **`empirical_shock_rate`:** frecuencia histórica móvil de shocks en las últimas 252 obs. maduras (benchmark).
2. **`logistic_shock_calibrated`:** regresión logística regularizada sobre variables causales estandarizadas.
3. **`lgbm_shock_calibrated`:** `LGBMClassifier` regularizado con **calibración Platt temporal interna** (primer 75% de la ventana madura para el clasificador base, embargo interno de $h = 5$ obs., y tramo final maduro para ajustar la regresión logística calibradora).
4. **`garch_t_volatility` (probabilidad analítica):** $P(|r_{t,5}| > 0{,}02)$ evaluada directamente desde la distribución Student-$t$ condicional.

El umbral de decisión para **Precisión, Recobrado y F1** se elige exclusivamente en `development` (maximizando F1 en una grilla discreta) y se evalúa sin cambios sobre `holdout`.

## 4. Transparencia frente a benchmarks e importancia de variables

- **Criterio de referencia:** si un modelo ML no supera al benchmark `naive_zero_return` en `mean_pinball_loss` o en cobertura/ancho calibrado, los resultados completos se muestran igual y el producto conserva el benchmark (o la referencia estadística calibrada) como línea base.
- **Importancias descriptivas:** las importancias por ganancia de LightGBM mostradas en la app son puramente descriptivas y **no representan relaciones causales**.
- **Alcance:** los resultados son educativos y de investigación; no constituyen recomendaciones de inversión ni señales de trading.

## 5. Reproducción por CLI

```bash
uv run python scripts/run_forecasts.py --config configs/forecast_v1.toml --force
```

Los artefactos resultantes (`predictions.parquet`, `metrics_overall.parquet`, `metrics_by_year.parquet`, `latest_forecasts.parquet`, `shock_predictions.parquet`, `shock_metrics.parquet`, `shock_calibration.parquet`, `distribution_calibration.parquet`, `feature_importance.parquet`, `benchmark_comparison.parquet` y `manifest.json`) se escriben atómicamente en `artifacts/forecast_v1/`.

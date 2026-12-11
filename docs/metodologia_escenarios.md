# Metodología — Laboratorio de escenarios condicionales (Etapa 6)

Este documento detalla las fuentes verificadas, el diseño econométrico condicional, el control de soporte estadístico conjunto en 2D, la separación estricta respecto de pronósticos operativos y los límites de interpretación de la **Etapa 6** (*Laboratorio de escenarios condicionales USD/CLP*).

## 1. Fuentes oficiales verificadas (100% API BCCh)

Todas las series provienen directamente de la API estadística REST del Banco Central de Chile (`SieteRestWS.ashx`), con validación de esquema, positividad, fechas únicas y alineación estrictamente causal (`pd.merge_asof(..., direction="backward")`):

- **Variable objetivo:** Dólar observado diario del BCCh (`F073.TCO.PRE.Z.D`, `CLP/USD`).
- **Cobre:** Precio del cobre refinado BML (`F019.PPB.PRE.100.D`, `USD/libra`, diario, BCCh BDE / Cochilco).
- **Índice Dólar Global G6 sin CLP (`USDG_BCCH_G6`):** media geométrica ponderada con pesos fijos de canasta mayor (`EUR 57,6%`, `JPY 13,6%`, `GBP 11,9%`, `CAD 9,1%`, `SEK 4,2%`, `CHF 3,6%`; base `100,0` en el primer día hábil común), construida exclusivamente sobre las 6 paridades oficiales diarias `F072.{EUR,JPY,GBP,CAD,SEK,CHF}.USD.N.O.D` expresadas en moneda extranjera por 1 USD.
  - **Cero endogeneidad mecánica:** a diferencia del `TCM` o `TCM-5` del BCCh (que incluyen `CLP/USD` en su numerador), `USDG_BCCH_G6` asigna **0% de peso al peso chileno**.
  - **Sin rezago semanal ni licencias restrictivas:** evita el rezago semanal de la publicación H.10 de FRED y no redistribuye cotizaciones propietarias de índices comerciales.
  - **Nota sobre asincronía intradía ($h = 1$ obs.):** en el BCCh las tres series se indexan por la fecha hábil bancaria de vigencia $d$ (publicadas la tarde de $d-1$). Debido a que el cierre oficial de Londres (BML, ~12:30 Londres) ocurre antes de buena parte de la sesión cambiaria chilena y neoyorquina, a $h = 1$ observación parte del co-movimiento aparece desfasado, mientras que en horizontes multi-día ($h = 5$ y $h = 20$ obs.) la relación contemporánea es fuerte y estable.

## 2. Formulación condicional y separación de regímenes

En cada corte $t$ (`18:00 America/Santiago`), sea $X_t$ el estado causal conocido exclusivamente con datos $\le t$ (25 variables endógenas de Etapa 3 + 12 variables rezagadas de cobre y dólar global), y sea $U_{t,h} = (r^{\text{Cu}}_{t,h}, r^{\text{USDG}}_{t,h})$ la trayectoria hipotética futura en $[t, t+h]$:

$$r^{\text{Cu}}_{t,h} = \log\!\left(\frac{\text{Cu}_{t+h}}{\text{Cu}_t}\right), \qquad r^{\text{USDG}}_{t,h} = \log\!\left(\frac{\text{USDG}_{t+h}}{\text{USDG}_t}\right)$$

Para mantener separación transparente entre supuestos y pronósticos, el backtest walk-forward (`configs/scenarios_v1.toml`, partición congelada `development <= 2024-12-31`, embargo de $h$ observaciones y `holdout 2025+` sin tuning) evalúa cuatro brazos clasificados en dos regímenes:

1. **Pronóstico operativo ex ante (solo datos conocidos en $t$):**
   - `unconditional_rw`: Nivel sin cambio + bandas empíricas móviles (252 obs.).
   - `exogenous_lagged_lgbm`: LightGBM cuantílico con variables endógenas + rezagos de cobre y dólar global conocidos en $t$.
2. **Evaluación condicional retrospectiva (escenario futuro observado ex post en $[t, t+h]$):**
   - `conditional_linear_qr`: Regresión cuantílica lineal L1 (`QuantileRegressor`, solver `highs`) con interacciones con volatilidad `ewma_vol_lambda94` (referencia condicional transparente, serializada en JSON puro).
   - `conditional_lgbm_qr`: LightGBM cuantílico condicional regularizado (serializado mediante `booster.model_to_string()`, sin `pickle`).

> **Advertencia metodológica:** la evaluación condicional retrospectiva usa los movimientos efectivos ex post de cobre y dólar global en $[t, t+h]$ para verificar calibración y ancho de las bandas condicionales. **No** representa un pronóstico operativo disponible en tiempo real.

La selección del modelo condicional recomendado por horizonte se realiza exclusivamente en `development` (criterio: elegir `conditional_lgbm_qr` solo si mejora significativamente en pinball loss con IC 95% por *circular moving block bootstrap* frente a `conditional_linear_qr`; en caso contrario se conserva el modelo lineal por parsimonia e interpretabilidad). Todos los cuantiles se someten a detección y reordenamiento monótono (*quantile rearrangement*, Chernozhukov et al., 2010).

## 3. Control de soporte estadístico conjunto en 2D (Anti-Extrapolación)

Cobre y dólar global exhiben correlación histórica negativa ($\approx -0{,}31$ a $-0{,}34$ en 2015–2024). Por ello, validar intervalos marginales 1D por separado no basta: una combinación como «cobre +10% y dólar global +5%» puede estar dentro de cada rango 1D y carecer de precedentes históricos en 2D.

`ScenarioSupportEvaluator` (`src/radar_dolar/scenarios/support.py`) evalúa tres criterios conjuntos sobre los episodios maduros del horizonte $h$:

1. **Vecinos históricos comparables ($N_{\text{comparable}}$):** conteo de episodios dentro del radio estandarizado $\rho_0 = 0{,}75$ desviaciones estándar por eje.
2. **Distancia conjunta de Mahalanobis ($D_M$):** calculada con la matriz de covarianza histórica conjunta $\Sigma_h$.
3. **Envolvente convexa 2D (`ConvexHull`):** distingue interpolación estricta de extrapolación geométrica.

**Política de semáforo y bloqueo:**
- **Soporte alto:** $N_{\text{comparable}} \ge 25$, dentro del contorno 95% de $D_M$ y dentro del `ConvexHull`.
- **Soporte limitado (cola histórica):** $5 \le N_{\text{comparable}} < 25$ o zona 95%–99,5% de $D_M$ (advertencia explícita).
- **Fuera de soporte (extrapolación bloqueada):** $N_{\text{comparable}} < 5$ o fuera del `ConvexHull` con $D_M > q_{99,5\%}$. El sistema bloquea la emisión numérica del modelo y ofrece ajustar en 1 clic al escenario con soporte más cercano.

## 4. Reproducibilidad y límites

- Cada escenario genera una `ScenarioCard` con hash determinista SHA-256 (`scenario_hash`), parámetros URL (`?h=...&cu=...&usdg=...&model=...`), ficha Markdown y exportaciones JSON/CSV con versión de datos, fecha de corte, horizonte y respaldo empírico.
- **No causalidad:** la distribución condicional refleja asociaciones estadísticas históricas condicionales al régimen vigente, **no** el efecto causal de intervenciones cambiarias ni choques estructurales inéditos.

## 5. Reproducción por CLI

```bash
uv run python scripts/run_scenarios.py --config configs/scenarios_v1.toml --force
```

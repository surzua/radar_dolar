# Changelog

Todos los cambios relevantes de **Radar de shocks USD/CLP** se documentan en este archivo.
El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y el versionado semántico por etapa del roadmap (`0.<etapa>.<patch>`).

## [0.7.1] — 2026-12-15 · Refresco diario liviano, cron externo y resiliencia operativa

### Agregado y mejorado
- **Modo de refresco diario liviano (`--mode daily-light`) y backtest semanal (`--mode full`):** lunes a jueves solo actualiza el corte vigente (`latest_forecasts.parquet`, `shock_predictions.parquet`), el *forecast ledger* SHA-256 y la salud operativa sin reescribir Parquets históricos pesados en Git; los viernes ejecuta la corrida completa de torneo, pronósticos y escenarios (`src/radar_dolar/ops/pipeline.py`, `scripts/run_ops_pipeline.py`).
- **Extracción LLM incremental con caché (`scripts/extract_events.py`, `src/radar_dolar/news/extractors.py`, `src/radar_dolar/news/prospective_ledger.py`):** reutiliza extracciones previas y solo procesa eventos nuevos (`--incremental`, `--max-new-events`, `--request-delay`), protegiendo la cuota gratuita de Gemini.
- **Disparo externo y respaldo nocturno (`.github/workflows/scheduled_refresh.yml`, `configs/ops_v1.toml`):** trigger principal vía `cron-job.org` → `workflow_dispatch` a las `19:00 America/Santiago` con respaldo automático a las `02:17 UTC` (mar–sáb) y guardia de omisión si la jornada ya está actualizada en Santiago.
- **Alertas nativas por Telegram y CI con `libgomp1`:** notificación directa ante fallos (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`) junto a GitHub Issues `ops-alert`, instalación explícita de `libgomp1` en `.github/workflows/ci.yml`, ampliación a 103 pruebas automatizadas y sincronización documental.

## [0.7.0] — 2026-12-10 · Etapa 7: Comunidad y operación

### Agregado
- **Registro prospectivo inmutable de pronósticos (`src/radar_dolar/ops/forecast_ledger.py`):** congelamiento *append-only* sellado con SHA-256 en `artifacts/ops/forecast_ledger.jsonl` y evaluación automática al madurar el horizonte (`artifacts/ops/forecast_ledger_eval.parquet`) frente al benchmark base.
- **Política de frescura y degradación controlada (`src/radar_dolar/ops/health.py`, `configs/ops_v1.toml`):** medición de antigüedad en días hábiles por componente y compuerta automática en `app/pages/3_Pronostico.py` que desactiva pronósticos operativos vigentes cuando superan 5 días hábiles sin actualización válida.
- **Pipeline operativo unificado y automatización (`src/radar_dolar/ops/pipeline.py`, `scripts/run_ops_pipeline.py`, `.github/workflows/scheduled_refresh.yml`):** actualización programada de lunes a viernes post-corte Santiago con bitácora `artifacts/ops/run_history.jsonl`, preservación del último artefacto válido ante errores y alerta automática vía GitHub Issue `ops-alert` (y webhook opcional).
- **Tablero público «Estado y Comunidad» (`app/pages/7_Estado_y_Comunidad.py`):** semáforo operativo de frescura, explorador auditable del *forecast ledger* con descarga CSV/JSONL, historial de versiones/metodología, convocatoria abierta y seguimiento transparente de impacto y aprendizajes.
- **Gobernanza y comunidad:** [docs/operacion_y_gobernanza.md](docs/operacion_y_gobernanza.md), [docs/convocatoria_comunidad.md](docs/convocatoria_comunidad.md), plantillas estructuradas en `.github/ISSUE_TEMPLATE/` y 3 notebooks reproducibles offline en `notebooks/`.

## [0.6.0] — 2026-12-10 · Etapa 6: Laboratorio de escenarios condicionales

### Agregado
- Ingesta oficial desde BCCh de cobre refinado BML (`F019.PPB.PRE.100.D`) y construcción del índice abierto Dólar Global G6 sin CLP (`USDG_BCCH_G6` desde paridades `F072`).
- Modelos cuantílicos condicionales (`conditional_linear_qr`, `conditional_lgbm_qr`) comparados contra referencia exógena rezagada e incondicional con embargo y *block bootstrap*.
- Control de soporte conjunto 2D (`ConvexHull` + distancia de Mahalanobis + conteo de vecinos) con bloqueo explícito anti-extrapolación.
- Página interactiva `app/pages/6_Escenarios.py` con persistencia de estado, puente USD → CLP, ficha compartible con `scenario_hash` SHA-256 y [docs/metodologia_escenarios.md](docs/metodologia_escenarios.md).

## [0.5.0] — 2026-12-09 · Etapa 5: LLM como extractor y experimento Ablation

### Agregado
- Esquema estricto Pydantic para extracción estructurada de eventos, extractores intercambiables (manual/baseline local, Ollama/OpenAI-compatible y Gemini API con compuerta de licencias y presupuesto).
- Auditoría humana estratificada (Cohen's κ y análisis de confianza verbal) y experimento *ablation* (`Baseline` vs. `Financieras` vs. `Financieras + Texto`) con incertidumbre por *block bootstrap*.
- Registro prospectivo congelado de extracciones con SHA-256 (`artifacts/prospective_ledger/frozen_extractions.jsonl`), página `app/pages/5_Noticias_LLM.py` y [docs/metodologia_llm.md](docs/metodologia_llm.md).

## [0.4.0] — 2026-12-08 · Etapa 4: Cronología de eventos

### Agregado
- Corpus curado verificable de eventos institucionales (BCCh, Fed, Hacienda, cobre y economía chilena) y conector de feeds RSS oficiales de la Fed con reglas de corte conservador (`available_at`).
- Estudio descriptivo de ventanas de reacción (`-5, -1, +1, +5, +20` obs.) con detección de eventos concurrentes, página `app/pages/4_Eventos.py` y [docs/metodologia_eventos.md](docs/metodologia_eventos.md).

## [0.3.0] — 2026-12-08 · Etapa 3: Modelos probabilísticos y alertas

### Agregado
- Modelo `GARCH(1,1)-t` con distribución predictiva explícita para probabilidad de superar umbrales CLP/USD, `LightGBM cuantílico` con reordenamiento monótono anti-cruces y clasificador calibrado de shocks (`|retorno 5 obs.| > 2,0%`).
- Evaluación transparente frente a benchmarks (reportando abiertamente cuando ML no supera al benchmark), página `app/pages/3_Pronostico.py` y [docs/metodologia_pronostico.md](docs/metodologia_pronostico.md).

## [0.2.0] — 2026-12-08 · Etapa 2: Torneo retrospectivo de benchmarks

### Agregado
- Backtest cronológico walk-forward con embargo de `h` observaciones y separación estricta desarrollo/holdout para `naive_zero_return` y `rolling_median_empirical`.
- Métricas puntuales y cuantílicas (`MAE`, `pinball loss`, cobertura 80% y ancho), página `app/pages/2_Torneo.py` y [docs/metodologia_torneo.md](docs/metodologia_torneo.md).

## [0.1.0] — 2026-12-08 · Etapas 0 y 1: Simulador base y Radar histórico

### Agregado
- Simulador determinista USD → CLP (`app/Home.py`) conectado a la API oficial del BCCh (`F073.TCO.PRE.Z.D`) con respaldo a snapshot y modo manual.
- Pipeline diario idempotente con snapshots crudos inmutables, validación/cuarentena, página `app/pages/1_Historia.py`, descarga CSV y [docs/pipeline_datos.md](docs/pipeline_datos.md).

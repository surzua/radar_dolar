# Radar de shocks USD/CLP

Plataforma pública, gratuita y reproducible para explorar qué variables acompañan los movimientos del tipo de cambio USD/CLP en Chile, simular escenarios de conversión y evaluar pronósticos probabilísticos con rigor metodológico.

- **App pública:** https://radar-dolar.streamlit.app/
- **Estado actual:** Etapas 0–7 implementadas (*Simulador*, *Radar histórico*, *Torneo de benchmarks*, *Pronóstico probabilístico y alertas*, *Cronología de eventos*, *¿Aportan las noticias? — Extractor LLM y Ablation*, *Laboratorio de escenarios condicionales* y *Estado operativo, registro prospectivo y comunidad*).
- **Hoja de ruta completa:** [docs/roadmap_radar_dolar.md](docs/roadmap_radar_dolar.md)
- **Historial de versiones:** [CHANGELOG.md](CHANGELOG.md)
- **Documentación del pipeline de datos:** [docs/pipeline_datos.md](docs/pipeline_datos.md)
- **Ficha metodológica del torneo:** [docs/metodologia_torneo.md](docs/metodologia_torneo.md)
- **Ficha metodológica de pronósticos y alertas:** [docs/metodologia_pronostico.md](docs/metodologia_pronostico.md)
- **Metodología de cronología de eventos:** [docs/metodologia_eventos.md](docs/metodologia_eventos.md)
- **Metodología LLM y experimento Ablation:** [docs/metodologia_llm.md](docs/metodologia_llm.md)
- **Metodología del laboratorio de escenarios:** [docs/metodologia_escenarios.md](docs/metodologia_escenarios.md)
- **Operación y gobernanza:** [docs/operacion_y_gobernanza.md](docs/operacion_y_gobernanza.md)
- **Convocatoria abierta e impacto:** [docs/convocatoria_comunidad.md](docs/convocatoria_comunidad.md)
- **Notebooks reproducibles (offline):** [notebooks/README.md](notebooks/README.md)

## Pregunta central

**¿Qué sabemos hoy sobre los posibles movimientos del dólar, y cuánto mejora esa información frente a una referencia simple?**

## Qué incluye hoy la aplicación

1. **Simulador de escenarios (Etapa 0 — `app/Home.py`):** conversión determinista USD → CLP bajo escenarios editables (`$1.000`, `$1.025`, `$1.050` por defecto), última tasa oficial del BCCh con respaldo a snapshot y modo manual.
2. **Radar histórico (Etapa 1 — `app/pages/1_Historia.py`):** gráfico interactivo del dólar observado (`F073.TCO.PRE.Z.D`), selector de ventanas (`1M` a `Todo` y rango libre), variaciones diarias, episodios de mayor movimiento, consulta por fecha exacta, conteo de días hábiles sin dato y descarga CSV con metadatos.
3. **Torneo de benchmarks (Etapa 2 — `app/pages/2_Torneo.py`):** backtest cronológico sin filtración temporal (`h = 1, 5, 20` observaciones hábiles), embargo de `h` observaciones entre desarrollo y holdout, métricas puntuales y por cuantiles (`pinball loss`, cobertura 80% y ancho), análisis por año y descarga CSV reproducible.
4. **Pronóstico probabilístico y alertas (Etapa 3 — `app/pages/3_Pronostico.py`):** abanico multi-horizonte (`h = 1, 5, 20` obs.), modelo `GARCH(1,1)-t` con distribución explícita para probabilidad de superar un umbral CLP/USD, `LightGBM cuantílico (0,10 / 0,50 / 0,90)` con control de cruces cuantílicos, clasificador calibrado de shocks (`|retorno a 5 obs.| > 2,0%`) con Brier/BSS/curva de calibración y comparación transparente contra benchmarks.
5. **Cronología de eventos (Etapa 4 — `app/pages/4_Eventos.py`):** línea de tiempo navegable USD/CLP + eventos institucionales verificados (BCCh, Fed, Hacienda, cobre y economía chilena) con enlaces directos a fuentes oficiales, distinción visual entre hora exacta y corte conservador, reacciones descriptivas en ventanas fijas (`-5, -1, +1, +5, +20` obs.), alerta de eventos concurrentes y descarga CSV/JSONL con licencia.
6. **¿Aportan las noticias? (Etapa 5 — `app/pages/5_Noticias_LLM.py`):** fichas estructuradas validadas con Pydantic, extractores intercambiables (manual/baseline local, Ollama/OpenAI-compatible y Gemini API con compuerta de licencias y presupuesto), auditoría humana estratificada (Cohen's κ y chequeo de confianza verbal), experimento *ablation* (`Baseline` vs. `Financieras` vs. `Financieras + Texto`) con incertidumbre por *block bootstrap* y registro prospectivo congelado con SHA-256.
7. **Laboratorio de escenarios condicionales (Etapa 6 — `app/pages/6_Escenarios.py`):** controles interactivos sobre variaciones hipotéticas de cobre refinado BML (`F019.PPB.PRE.100.D`) y Dólar Global G6 sin CLP (`USDG_BCCH_G6`, paridades oficiales BCCh `F072`), control de soporte estadístico conjunto 2D (`ConvexHull` + Mahalanobis + conteo de vecinos) con bloqueo explícito anti-extrapolación, comparación visual contra la distribución incondicional, puente opcional de conversión USD → CLP, evaluación retrospectiva separada del pronóstico operativo y ficha compartible con `scenario_hash` SHA-256 y URL reproducible.
8. **Estado operativo y comunidad (Etapa 7 — `app/pages/7_Estado_y_Comunidad.py`):** tablero público de frescura de datos por componente, compuerta automática de degradación que desactiva pronósticos operativos vigentes si superan 5 días hábiles sin actualización válida, registro prospectivo inmutable de pronósticos sellado con SHA-256 (`artifacts/ops/forecast_ledger.jsonl`), bitácora de corridas programadas en GitHub Actions, convocatoria abierta (*«¿Mejoran las noticias la predicción del USD/CLP frente a datos de mercado?»*), plantillas de Issues y notebooks reproducibles offline.

## Principios del proyecto

- **Transparencia operativa:** datos, hora de actualización, zona horaria (`America/Santiago`) y supuestos visibles junto a cada resultado.
- **Escenarios ≠ pronósticos:** un escenario es un ejercicio condicional ilustrativo; un pronóstico es una estimación que se evalúa fuera de muestra.
- **Sin afirmaciones causales:** correlaciones, importancias de variables o escenarios no se presentan como causalidad.
- **Honestidad metodológica:** los modelos se comparan contra referencias simples (*benchmarks*); si no los superan, también se reporta.
- **Uso educativo y de investigación:** este proyecto no entrega señales de inversión, asesoría financiera ni cotizaciones ejecutables de compra/venta.

## Variable inicial

- **Dólar observado diario del Banco Central de Chile (BCCh):** serie `F073.TCO.PRE.Z.D`.
- Los datos se obtienen vía API estadística del BCCh ([portal API BDE](https://www.bcentral.cl/web/banco-central/api-bde)) usando credenciales configuradas en `.env` o `.streamlit/secrets.toml` (nunca versionadas en Git).
- Si la API falla o no hay credenciales, la app conserva el último snapshot/Parquet validado marcado explícitamente como **desactualizado** y mantiene operativo el **modo manual**.

## Requisitos e instalación local

El proyecto usa Python 3.11+ y [`uv`](https://docs.astral.sh/uv/) para la gestión reproducible de dependencias.

```bash
# 1. Instalar dependencias y crear el entorno virtual (.venv)
uv sync

# 2. (Opcional) Configurar credenciales BCCh locales sin subirlas a Git
cp .env.example .env
# o para Streamlit local:
cp .streamlit/secrets.toml.example .streamlit/secrets.toml

# 3. Ejecutar ingesta histórica, eventos, torneo, pronósticos, ablation, escenarios u ops (opcional)
uv run python scripts/ingest_bcch.py
uv run python scripts/ingest_events.py
uv run python scripts/run_tournament.py
uv run python scripts/run_forecasts.py
uv run python scripts/extract_events.py --incremental --freeze-prospective
uv run python scripts/run_ablation.py
uv run python scripts/run_scenarios.py
uv run python scripts/run_ops_pipeline.py --mode daily-light --skip-ingestion --skip-models

# 4. Ejecutar la app Streamlit (Etapas 0–7)
uv run streamlit run app/Home.py
```

### Verificaciones de calidad y pruebas

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=radar_dolar --cov-report=term-missing
```

### Hooks locales (opcional, recomendado)

```bash
uv run pre-commit install
```

## Despliegue en Streamlit Community Cloud

- **URL pública:** https://radar-dolar.streamlit.app/
- **Archivo de entrada:** `app/Home.py` en la rama `main`.
- **Dependencias de sistema:** [packages.txt](packages.txt) declara `libgomp1` para `lightgbm` en Linux.
- **Artefactos precalculados:** `artifacts/tournament_v1/`, `artifacts/forecast_v1/`, `artifacts/ablation_v1/`, `artifacts/scenarios_v1/`, `artifacts/prospective_ledger/` y `artifacts/ops/` se sirven directamente sin reentrenar modelos ni gastar cuota LLM en cada visita.
- **Actualización programada:** `.github/workflows/scheduled_refresh.yml` se dispara vía `cron-job.org` (`workflow_dispatch`) a las `19:00 America/Santiago` (lunes–jueves en modo `--mode daily-light` con corte vigente, ledgers SHA-256 y extracción LLM incremental de eventos nuevos; viernes en modo `--mode full` con backtest completo semanal), con respaldo nocturno automático a las `02:17 UTC` (mar–sáb) y alertas ante fallos vía GitHub Issue `ops-alert`, **Telegram** (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`) y webhook opcional.
- **Secretos:** configurar `BCCH_TOKEN` (o `BCCH_USER` y `BCCH_PASSWORD`) —y opcionalmente `GEMINI_API_KEY` / `LLM_API_KEY` para extracción incremental diaria y recálculos de Etapa 5, además de `TELEGRAM_BOT_TOKEN` y `TELEGRAM_CHAT_ID` para alertas— en **App settings → Secrets** o secretos del repositorio siguiendo [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example).

## Estructura actual

La estructura crece por etapas según el roadmap:

```text
radar_dolar/
├── .github/                  # CI, actualización programada (Etapa 7), plantillas de Issues y PR
├── .streamlit/               # configuración no sensible y plantilla de secretos
├── app/
│   ├── Home.py               # Etapa 0: contexto, estado BCCh y simulador USD/CLP
│   ├── pages/
│   │   ├── 1_Historia.py     # Etapa 1: radar histórico, episodios y descarga CSV
│   │   ├── 2_Torneo.py       # Etapa 2: torneo retrospectivo de benchmarks
│   │   ├── 3_Pronostico.py   # Etapa 3+7: pronósticos probabilísticos, alertas y compuerta de frescura
│   │   ├── 4_Eventos.py      # Etapa 4: cronología navegable de eventos y reacciones descriptivas
│   │   ├── 5_Noticias_LLM.py # Etapa 5: extractor LLM estructurado y experimento Ablation
│   │   ├── 6_Escenarios.py   # Etapa 6: laboratorio condicional (cobre, dólar global y soporte 2D)
│   │   └── 7_Estado_y_Comunidad.py # Etapa 7: salud operativa, forecast ledger, gobernanza y convocatoria
│   └── components/           # credenciales, gráficos Plotly y paneles de estado/frescura
├── artifacts/                # artefactos compactos versionados (torneo, pronósticos, ablation, escenarios, ops)
├── configs/                  # configuraciones congeladas (tournament_v1, forecast_v1, ablation_v1, scenarios_v1, ops_v1)
├── data/                     # eventos curados versionados, documentación, snapshots crudos y Parquet locales
├── docs/                     # roadmap, pipeline, fichas metodológicas (Etapas 2–6), gobernanza y convocatoria
├── notebooks/                # 3 notebooks reproducibles offline (Etapas 1–7)
├── scripts/
│   ├── ingest_bcch.py        # CLI idempotente de ingesta diaria BCCh
│   ├── ingest_events.py      # CLI idempotente de ingesta y validación de eventos (Etapa 4)
│   ├── extract_events.py     # CLI incremental de extracción LLM y ledger prospectivo (Etapa 5)
│   ├── run_tournament.py     # CLI reproducible del torneo de benchmarks
│   ├── run_forecasts.py      # CLI reproducible de Etapa 3 (ML cuantílico, GARCH-t y alertas)
│   ├── run_ablation.py       # CLI reproducible de Etapa 5 (extracción LLM y ablation)
│   ├── run_scenarios.py      # CLI reproducible de Etapa 6 (exógenas BCCh y modelos condicionales)
│   └── run_ops_pipeline.py   # CLI operativo unificado de Etapa 7 (daily-light / full, ledger SHA-256 y salud)
├── src/radar_dolar/
│   ├── config.py             # parámetros base (serie BCCh, zona horaria, corte)
│   ├── ingestion/            # cliente API BCCh, exógenas y snapshots inmutables
│   ├── validation/           # contratos de esquema, fechas únicas, cuarentena y lagunas
│   ├── features/             # métricas históricas, variables causales y catálogo de disponibilidad
│   ├── forecasts/            # benchmarks, GARCH(1,1)-t, LightGBM cuantílico y clasificadores de shocks
│   ├── evaluation/           # backtest con embargo, métricas cuantílicas y calibración probabilística
│   ├── news/                 # esquema Pydantic, disponibilidad horaria, feeds RSS, LLM y ledger prospectivo
│   ├── ops/                  # política de frescura, forecast ledger SHA-256, run_history y orquestador (Etapa 7)
│   ├── pipelines/            # orquestación idempotente de ingesta, eventos, torneo, pronósticos y escenarios
│   └── scenarios/            # simulación USD/CLP, soporte 2D y modelos condicionales
├── tests/                    # pruebas unitarias, operativas y smoke tests de Streamlit
├── CHANGELOG.md              # historial estructurado de releases (v0.1.0 → v0.7.1)
├── CONTRIBUTING.md           # guía de contribución y principios anti-leakage
├── .env.example              # variables de entorno esperadas (sin secretos)
├── pyproject.toml            # dependencias, Ruff y Pytest
└── README.md
```

## Licencias (código y datos por separado)

- **Código fuente:** licenciado bajo [MIT License](LICENSE).
- **Datos externos:** sujetos a los términos y licencias de cada fuente original (ver [data/README.md](data/README.md)). No se redistribuyen datos restringidos ni credenciales en este repositorio.

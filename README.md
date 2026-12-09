# Radar de shocks USD/CLP

Plataforma pública, gratuita y reproducible para explorar qué variables acompañan los movimientos del tipo de cambio USD/CLP en Chile, simular escenarios de conversión y evaluar pronósticos probabilísticos con rigor metodológico.

- **App pública:** https://radar-dolar.streamlit.app/
- **Estado actual:** Etapas 0–3 implementadas (*Simulador*, *Radar histórico*, *Torneo de benchmarks* y *Pronóstico probabilístico y alertas* con GARCH-t, LightGBM cuantílico y clasificador de shocks calibrado).
- **Hoja de ruta completa:** [docs/roadmap_radar_dolar.md](docs/roadmap_radar_dolar.md)
- **Documentación del pipeline de datos:** [docs/pipeline_datos.md](docs/pipeline_datos.md)
- **Ficha metodológica del torneo:** [docs/metodologia_torneo.md](docs/metodologia_torneo.md)
- **Ficha metodológica de pronósticos y alertas:** [docs/metodologia_pronostico.md](docs/metodologia_pronostico.md)

## Pregunta central

**¿Qué sabemos hoy sobre los posibles movimientos del dólar, y cuánto mejora esa información frente a una referencia simple?**

## Qué incluye hoy la aplicación

1. **Simulador de escenarios (Etapa 0 — `app/Home.py`):** conversión determinista USD → CLP bajo escenarios editables (`$1.000`, `$1.025`, `$1.050` por defecto), última tasa oficial del BCCh con respaldo a snapshot y modo manual.
2. **Radar histórico (Etapa 1 — `app/pages/1_Historia.py`):** gráfico interactivo del dólar observado (`F073.TCO.PRE.Z.D`), selector de ventanas (`1M` a `Todo` y rango libre), variaciones diarias, episodios de mayor movimiento, consulta por fecha exacta, conteo de días hábiles sin dato y descarga CSV con metadatos.
3. **Torneo de benchmarks (Etapa 2 — `app/pages/2_Torneo.py`):** backtest cronológico sin filtración temporal (`h = 1, 5, 20` observaciones hábiles), embargo de `h` observaciones entre desarrollo y holdout, métricas puntuales y por cuantiles (`pinball loss`, cobertura 80% y ancho), análisis por año y descarga CSV reproducible.
4. **Pronóstico probabilístico y alertas (Etapa 3 — `app/pages/3_Pronostico.py`):** abanico multi-horizonte (`h = 1, 5, 20` obs.), modelo `GARCH(1,1)-t` con distribución explícita para probabilidad de superar un umbral CLP/USD, `LightGBM cuantílico (0,10 / 0,50 / 0,90)` con control de cruces cuantílicos, clasificador calibrado de shocks (`|retorno a 5 obs.| > 2,0%`) con Brier/BSS/curva de calibración y comparación transparente contra benchmarks.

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

# 3. Ejecutar ingesta histórica, torneo de benchmarks y pipeline probabilístico (opcional)
uv run python scripts/ingest_bcch.py
uv run python scripts/run_tournament.py
uv run python scripts/run_forecasts.py

# 4. Ejecutar la app Streamlit (Simulador + Historia + Torneo + Pronóstico)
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
- **Secretos:** configurar `BCCH_TOKEN` (o `BCCH_USER` y `BCCH_PASSWORD`) en **App settings → Secrets** siguiendo [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example).

## Estructura actual

La estructura crece por etapas según el roadmap:

```text
radar_dolar/
├── .github/                  # CI (lint, formato, tests) y plantilla de PR
├── .streamlit/               # configuración no sensible y plantilla de secretos
├── app/
│   ├── Home.py               # Etapa 0: contexto, estado BCCh y simulador USD/CLP
│   ├── pages/
│   │   ├── 1_Historia.py     # Etapa 1: radar histórico, episodios y descarga CSV
│   │   ├── 2_Torneo.py       # Etapa 2: torneo retrospectivo de benchmarks
│   │   └── 3_Pronostico.py   # Etapa 3: pronósticos probabilísticos, umbrales y alertas
│   └── components/           # credenciales, gráficos Plotly y panel de estado
├── artifacts/                # artefactos locales versionados (torneo y pronósticos; ignorados por Git)
├── configs/                  # configuraciones congeladas (tournament_v1.toml, forecast_v1.toml)
├── data/                     # documentación de datos, snapshots crudos y Parquet locales (ignorados por Git)
├── docs/                     # roadmap, pipeline de datos y fichas metodológicas (Etapas 2 y 3)
├── scripts/
│   ├── ingest_bcch.py        # CLI idempotente de ingesta diaria
│   ├── run_tournament.py     # CLI reproducible del torneo de benchmarks
│   └── run_forecasts.py      # CLI reproducible de Etapa 3 (ML cuantílico, GARCH-t y alertas)
├── src/radar_dolar/
│   ├── config.py             # parámetros base (serie BCCh, zona horaria, corte)
│   ├── ingestion/            # cliente API BCCh y snapshots inmutables
│   ├── validation/           # contratos de esquema, fechas únicas, cuarentena y lagunas
│   ├── features/             # métricas históricas, variables causales y catálogo de disponibilidad
│   ├── forecasts/            # benchmarks, GARCH(1,1)-t, LightGBM cuantílico y clasificadores de shocks
│   ├── evaluation/           # backtest con embargo, métricas cuantílicas y calibración probabilística
│   ├── pipelines/            # orquestación idempotente de ingesta, torneo y pronósticos ML
│   └── scenarios/            # lógica determinista de simulación USD/CLP
├── tests/                    # pruebas unitarias y smoke tests de Streamlit
├── .env.example              # variables de entorno esperadas (sin secretos)
├── pyproject.toml            # dependencias, Ruff y Pytest
└── README.md
```

## Licencias (código y datos por separado)

- **Código fuente:** licenciado bajo [MIT License](LICENSE).
- **Datos externos:** sujetos a los términos y licencias de cada fuente original (ver [data/README.md](data/README.md)). No se redistribuyen datos restringidos ni credenciales en este repositorio.

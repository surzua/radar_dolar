# Notebooks reproducibles — Radar de shocks USD/CLP

Estos notebooks documentan y reproducen las entregas principales del proyecto directamente sobre los artefactos compactos versionados en `artifacts/` y `data/events/`, **sin requerir credenciales del BCCh ni llaves API de LLM**.

## Índice

| Notebook | Etapas cubiertas | Qué reproduce |
|---|---|---|
| [`01_reproducir_torneo_y_pronosticos.ipynb`](01_reproducir_torneo_y_pronosticos.ipynb) | Etapas 1–3 | Inspección de serie, verificación de embargo cronológico, métricas del torneo de benchmarks, pronósticos cuantílicos (`GARCH(1,1)-t`, `LightGBM`), probabilidad de umbral y calibración de shocks. |
| [`02_ablation_noticias_llm.ipynb`](02_ablation_noticias_llm.ipynb) | Etapas 4–5 | Corpus curado de eventos con licencias, concordancia de auditoría humana (Cohen's κ), comparación *ablation* (`Baseline` vs. `Financieras` vs. `Financieras + Texto`) con *block bootstrap* y auditoría del ledger prospectivo de extracciones. |
| [`03_escenarios_condicionales_y_auditoria.ipynb`](03_escenarios_condicionales_y_auditoria.ipynb) | Etapas 6–7 | Soporte estadístico 2D (cobre BML + Dólar Global G6), simulación condicional con bloqueo anti-extrapolación y `scenario_hash`, verificación SHA-256 del *forecast ledger* y chequeo de frescura operativa. |

## Cómo ejecutarlos localmente

Puedes ejecutarlos con Jupyter Lab / VS Code usando el entorno `uv` del repositorio:

```bash
uv sync
uv run --with jupyterlab jupyter lab notebooks/
```

Si además cuentas con credenciales propias del BCCh en `.env` y deseas recalcular los artefactos desde cero antes de ejecutar los notebooks:

```bash
uv run python scripts/run_ops_pipeline.py --mode full --force
```

> **Principio de arquitectura:** los notebooks documentan investigación y reproducibilidad; toda lógica reutilizable vive y se testea dentro de `src/radar_dolar/`.

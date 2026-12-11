# Guía de contribución

Gracias por tu interés en contribuir a **Radar de shocks USD/CLP**.

## Convocatoria abierta y formas de participar

Puedes participar incluso sin escribir código complejo:
- **Convocatoria abierta:** [docs/convocatoria_comunidad.md](docs/convocatoria_comunidad.md) (*«¿Mejoran las noticias la predicción del USD/CLP frente a datos de mercado?»*).
- **Reproducir experimentos localmente:** revisa los notebooks offline en [notebooks/README.md](notebooks/README.md).
- **Abrir un Issue estructurado:** usa las plantillas en `.github/ISSUE_TEMPLATE/` para bugs, correcciones de datos, propuestas de features/modelos o envíos de la convocatoria.

## Principios técnicos y metodológicos

Antes de abrir un Pull Request, considera los principios del [roadmap](docs/roadmap_radar_dolar.md) y de [operación y gobernanza](docs/operacion_y_gobernanza.md):

1. **Cero secretos en Git:** nunca subas credenciales (`.env`, `.streamlit/secrets.toml`, llaves o tokens).
2. **Cero filtración temporal (*data leakage*):** al trabajar en series de tiempo o modelos, respeta la fecha efectiva de disponibilidad (`available_at`), la hora de corte (`18:00 America/Santiago`) y los embargos entre entrenamiento y validación. Nunca ajustes hiperparámetros sobre el *holdout*.
3. **Datos bajo licencia clara:** documenta fuente, frecuencia, zona horaria y condiciones de uso en `data/README.md` antes de incorporar nuevas series o fuentes de noticias.
4. **Lógica en `src/`, presentación en `app/`:** mantén los cálculos, validaciones, modelos y lógica operativa testeables dentro de `src/radar_dolar/`.
5. **Sin sobrescritura silenciosa de historiales:** nunca edites líneas previas de los ledgers prospectivos (`forecast_ledger.jsonl`, `frozen_extractions.jsonl`) ni corrijas datos sin registrarlo en `artifacts/ops/data_corrections.jsonl`.
6. **Honestidad ante resultados negativos:** si un modelo o variable no supera al benchmark, reporta el resultado con la misma claridad.

## Flujo de desarrollo

1. Crea una rama descriptiva desde `main` (por ejemplo, `feat/nueva-fuente-eventos` o `fix/bcch-timeout`).
2. Usa mensajes de commit claros siguiendo [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).
3. Ejecuta los checks locales antes de subir cambios:

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=radar_dolar --cov-report=term-missing
```

4. Abre un Pull Request completando la plantilla y explicando qué problema resuelve y cómo verificarlo.

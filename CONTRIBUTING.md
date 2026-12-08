# Guía de contribución

Gracias por tu interés en contribuir a **Radar de shocks USD/CLP**.

## Principios técnicos y metodológicos

Antes de abrir un Pull Request, considera los principios del [roadmap](docs/roadmap_radar_dolar.md):

1. **Cero secretos en Git:** nunca subas credenciales (`.env`, `.streamlit/secrets.toml`, llaves o tokens).
2. **Cero filtración temporal (*data leakage*):** al trabajar en series de tiempo o modelos, respeta la fecha efectiva de disponibilidad (`available_at`), la hora de corte en `America/Santiago` y los embargos entre entrenamiento y validación.
3. **Datos bajo licencia clara:** documenta fuente, frecuencia, zona horaria y condiciones de uso en `data/README.md` antes de incorporar nuevas series.
4. **Lógica en `src/`, presentación en `app/`:** mantén los cálculos, validaciones e ingestas testeables dentro de `src/radar_dolar/`.

## Flujo de desarrollo

1. Crea una rama descriptiva desde `main` (por ejemplo, `feat/etapa0-simulador` o `fix/bcch-timeout`).
2. Usa mensajes de commit claros siguiendo [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).
3. Ejecuta los checks locales antes de subir cambios:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

4. Abre un Pull Request completando la plantilla y explicando qué problema resuelve y cómo verificarlo.

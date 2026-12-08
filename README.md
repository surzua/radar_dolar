# Radar de shocks USD/CLP

Plataforma pública, gratuita y reproducible para explorar qué variables acompañan los movimientos del tipo de cambio USD/CLP en Chile, simular escenarios de conversión y evaluar pronósticos probabilísticos con rigor metodológico.

> **Estado actual:** Etapa 0 implementada (simulador condicional USD/CLP + cliente BCCh con respaldo por snapshot + tests y CI). Despliegue público pendiente de publicación en GitHub y Streamlit Community Cloud.  
> **Hoja de ruta completa:** [docs/roadmap_radar_dolar.md](docs/roadmap_radar_dolar.md)

## Pregunta central

**¿Qué sabemos hoy sobre los posibles movimientos del dólar, y cuánto mejora esa información frente a una referencia simple?**

## Principios del proyecto

- **Transparencia operativa:** datos, hora de actualización, zona horaria (`America/Santiago`) y supuestos visibles junto a cada resultado.
- **Escenarios ≠ pronósticos:** un escenario es un ejercicio condicional ilustrativo; un pronóstico es una estimación que se evalúa fuera de muestra.
- **Sin afirmaciones causales:** correlaciones, importancias de variables o escenarios no se presentan como causalidad.
- **Honestidad metodológica:** los modelos se comparan contra referencias simples (*benchmarks*); si no los superan, también se reporta.
- **Uso educativo y de investigación:** este proyecto no entrega señales de inversión, asesoría financiera ni cotizaciones ejecutables de compra/venta.

## Variable inicial

- **Dólar observado diario del Banco Central de Chile (BCCh):** serie `F073.TCO.PRE.Z.D`.
- Los datos se obtienen vía API estadística del BCCh usando credenciales configuradas en `.env` o `.streamlit/secrets.toml` (nunca versionadas en Git).
- Si la API falla o no hay credenciales, la app conserva el último snapshot local validado marcado explícitamente como **desactualizado** y mantiene operativo el **modo manual**.

## Requisitos e instalación local

El proyecto usa Python 3.11+ y [`uv`](https://docs.astral.sh/uv/) para la gestión reproducible de dependencias.

```bash
# 1. Instalar dependencias y crear el entorno virtual (.venv)
uv sync

# 2. (Opcional) Configurar credenciales BCCh locales sin subirlas a Git
cp .env.example .env
# o para Streamlit local:
cp .streamlit/secrets.toml.example .streamlit/secrets.toml

# 3. Ejecutar la app de Etapa 0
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

1. Publicar este repositorio en GitHub.
2. En Streamlit Community Cloud, crear la app apuntando a `app/Home.py` en la rama `main`.
3. En **App settings → Secrets**, agregar `BCCH_TOKEN` (o `BCCH_USER` y `BCCH_PASSWORD`) siguiendo `.streamlit/secrets.toml.example`.
4. Verificar acceso anónimo, visualización de fecha/fuente y comportamiento de modo manual.

## Estructura actual

La estructura crece por etapas según el roadmap para evitar carpetas vacías innecesarias:

```text
radar_dolar/
├── .github/                  # CI (lint, formato, tests) y plantilla de PR
├── .streamlit/               # configuración no sensible y plantilla de secretos
├── app/
│   ├── Home.py               # Etapa 0: contexto, estado BCCh y simulador USD/CLP
│   └── components/           # gráficos Plotly y panel de estado/fuente
├── data/                     # documentación de datos y snapshots locales (ignorados por Git)
├── docs/                     # roadmap y documentación metodológica
├── src/radar_dolar/
│   ├── config.py             # parámetros base (serie BCCh, zona horaria, corte)
│   ├── ingestion/            # cliente API BCCh y persistencia de snapshots
│   └── scenarios/            # lógica determinista de simulación USD/CLP
├── tests/                    # pruebas unitarias y smoke tests de Streamlit
├── .env.example              # variables de entorno esperadas (sin secretos)
├── pyproject.toml            # dependencias, Ruff y Pytest
└── README.md
```

## Licencias (código y datos por separado)

- **Código fuente:** licenciado bajo [MIT License](LICENSE).
- **Datos externos:** sujetos a los términos y licencias de cada fuente original (ver [data/README.md](data/README.md)). No se redistribuyen datos restringidos ni credenciales en este repositorio.

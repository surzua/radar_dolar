# Radar de shocks USD/CLP

Plataforma pública, gratuita y reproducible para explorar qué variables acompañan los movimientos del tipo de cambio USD/CLP en Chile, simular escenarios de conversión y evaluar pronósticos probabilísticos con rigor metodológico.

> **Estado actual:** Etapa 0 en preparación (repositorio base configurado; aplicación y pipelines en construcción).  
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
- Los datos se obtienen vía API estadística del BCCh (requiere credenciales propias configuradas en variables de entorno o secretos; nunca versionadas en Git).

## Requisitos e instalación local

El proyecto usa Python 3.11+ y [`uv`](https://docs.astral.sh/uv/) para la gestión reproducible de dependencias.

```bash
# 1. Instalar dependencias y crear el entorno virtual (.venv)
uv sync

# 2. Configurar variables de entorno locales (sin subir .env a Git)
cp .env.example .env

# 3. Ejecutar verificaciones de calidad y pruebas
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

### Hooks locales (opcional, recomendado)

```bash
uv run pre-commit install
```

## Estructura actual

La estructura crece por etapas según el roadmap para evitar carpetas vacías innecesarias:

```text
radar_dolar/
├── .github/                  # CI (lint, formato, tests) y plantilla de PR
├── .streamlit/               # configuración no sensible de Streamlit
├── app/                      # aplicación Streamlit (Etapa 0+)
├── data/                     # documentación de datos y snapshots locales (ignorados por Git)
├── docs/                     # roadmap y documentación metodológica
├── src/radar_dolar/          # lógica reutilizable del proyecto
├── tests/                    # pruebas automatizadas
├── .env.example              # variables de entorno esperadas (sin secretos)
├── pyproject.toml            # dependencias, Ruff y Pytest
└── README.md
```

## Licencias (código y datos por separado)

- **Código fuente:** licenciado bajo [MIT License](LICENSE).
- **Datos externos:** sujetos a los términos y licencias de cada fuente original (ver [data/README.md](data/README.md)). No se redistribuyen datos restringidos ni credenciales en este repositorio.

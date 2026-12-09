# Metodología de eventos y reacciones descriptivas — Etapa 4

Este documento fija las reglas de procedencia, licencias, disponibilidad temporal y análisis descriptivo de la **Etapa 4** (*Cronología de eventos*) de Radar de shocks USD/CLP.

## 1. Arquitectura del corpus (metadatos y enlaces verificables)

El corpus configurado en [configs/events_sources.toml](../configs/events_sources.toml) combina dos capas auditables:

1. **Dataset curado versionado ([data/events/curated_events.jsonl](../data/events/curated_events.jsonl)):**
   - Hitos históricos verificados (2019–2026) de Banco Central de Chile (BCCh), Reserva Federal (FOMC), Ministerio de Hacienda, cobre (Cochilco) y economía chilena.
   - Contiene exclusivamente metadatos, URL oficial, fecha/hora original, zona horaria, precisión horaria, licencia y un resumen breve permitido.
2. **Feeds institucionales oficiales RSS/Atom (`src/radar_dolar/news/feeds.py`):**
   - `fed_monetary_rss`: comunicados oficiales de política monetaria de la Reserva Federal (`https://www.federalreserve.gov/feeds/press_monetary.xml`).
   - `fed_speeches_rss`: discursos y testimonios oficiales de la Reserva Federal (`https://www.federalreserve.gov/feeds/speeches_and_testimony.xml`).
   - Cada captura guarda un snapshot XML crudo inmutable en `data/raw/events/` y se valida ítem por ítem con `Pydantic` (`EventRecord`).

**Política de derechos y licencias:** no se almacenan ni publican textos completos protegidos. Solo se publican metadatos, enlaces directos a la fuente original y extractos breves cuando los términos de la institución lo permiten.

## 2. Reglas de horario y disponibilidad conservadora

Para evitar filtración temporal en el análisis y preparar la **Etapa 5** (experimento LLM):

- **Hora de corte diaria:** `18:00 America/Santiago` (con conversión automática de horario de verano/invierno mediante `zoneinfo`).
- **Eventos con hora y zona horaria confirmadas (`timestamp_precision = "exact"`):**
  - Se convierte la hora original a `America/Santiago`.
  - Si ocurrió estrictamente antes de las `18:00` de ese día, `available_cutoff_date` es ese mismo día calendario; si ocurrió a las `18:00` o después (por ejemplo comunicados RPM del BCCh a las `18:00` o anuncios nocturnos de intervención cambiaria), `available_cutoff_date` pasa al día calendario siguiente.
- **Eventos solo con fecha sin hora verificada (`timestamp_precision = "date_only_conservative"`):**
  - Se aplica la regla conservadora del roadmap: se asume que pudo publicarse después del corte, por lo que `available_cutoff_date = published_date + 1 día` y queda disponible solo después del siguiente corte.
  - En la interfaz se distinguen visualmente mediante **rombos huecos** frente a **círculos sólidos** para eventos con hora exacta.
- **Cruce con calendario hábil del BCCh:** `available_cutoff_date` se asigna a la primera observación hábil publicada de `F073.TCO.PRE.Z.D` con `observation_date >= available_cutoff_date` (`t0`).

## 3. Ventanas descriptivas y advertencia no causal

Para cada evento mapeado a `t0`, se calculan variaciones porcentuales y en CLP sobre ventanas fijas definidas ex ante en **observaciones hábiles** (no días calendario):

- **Previas:** `[-5, 0]` y `[-1, 0]` observaciones hábiles.
- **Posteriores:** `[0, +1]`, `[0, +5]` y `[0, +20]` observaciones hábiles, junto a su razón respecto a la volatilidad realizada trailing de 20 observaciones (`z-score` descriptivo).
- **Rezago del dólar observado (`F073.TCO.PRE.Z.D`):** al corresponder al promedio ponderado del mercado cambiario formal del **día hábil bancario anterior**, un anuncio ocurrido durante la jornada de `t0` suele reflejarse primero en `t0 + 1`.
- **Eventos concurrentes:** se contabiliza automáticamente cuántos otros eventos del corpus caen dentro de `±2` observaciones hábiles de `t0`.

> **Advertencia:** las reacciones antes y después de un evento son estrictamente **descriptivas**. Otros anuncios locales o globales pueden ocurrir simultáneamente; ningún gráfico ni tabla de esta página demuestra causalidad.

## 4. Reproducción por CLI

```bash
uv run python scripts/ingest_events.py --config configs/events_sources.toml
```

Para construir el catálogo sin conexión a internet (solo desde el archivo curado):

```bash
uv run python scripts/ingest_events.py --curated-only
```

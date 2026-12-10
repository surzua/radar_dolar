# Metodología — LLM como extractor y experimento Ablation (Etapa 5)

Este documento describe el esquema de extracción, la política de licencias y coste, la auditoría humana estratificada, el protocolo *ablation* con incertidumbre por bloques y el registro prospectivo congelado de la **Etapa 5** (*¿Aportan las noticias?*).

## 1. Esquema de extracción estructurada

Toda ficha validada en `src/radar_dolar/news/extraction.py` (`EventExtractionRecord`) cumple el contrato `Pydantic` del roadmap:

- `event_id`, `source_url`, `published_at`, `available_at` (heredados de Etapa 4 con corte conservador `18:00 America/Santiago`).
- `topic` (vocabulario controlado de 7 temas), `entities`, `direction_hypothesis` (`upward_usd` / `downward_usd` / `ambiguous`), `horizon` (`intraday_1d` / `short_5d` / `medium_20d` / `unclear`), `evidence_span` (<= 240 caracteres), `confidence` (`[0, 1]`).
- Versionado y revisión: `model_version`, `prompt_version` (congelado en [configs/prompts/extraction_v1.md](../configs/prompts/extraction_v1.md) + hash SHA-256), `review_status` y telemetría de tokens/coste/latencia.

> **Nota conceptual:** `direction_hypothesis` es exclusivamente una **hipótesis ex ante del extractor**, no una medición de efecto causal ni una señal de trading.

## 2. Extractores, licencias y presupuesto

El módulo `src/radar_dolar/news/extractors.py` implementa backends intercambiables:

1. **Alternativa manual y línea base local (`local_rule_baseline_v1` + `extractions_manual.jsonl`):** costo \$0, sin enviar datos a terceros, siempre operativa para mantener funcional la aplicación y el flujo de investigación.
2. **LLM local compatible con OpenAI (`OpenAICompatibleLLMExtractor` — p. ej. Ollama en `localhost`):** permite ejecutar modelos pequeños locales sin transferir textos fuera del equipo.
3. **API externa (`GeminiAPIExtractor` o endpoint externo OpenAI-compatible):** sujeta estrictamente a:
   - Compuerta de licencias `allowed_third_party_sources` en [configs/ablation_v1.toml](../configs/ablation_v1.toml) (por defecto solo fuentes de dominio público como comunicados oficiales de la Reserva Federal). Cualquier fuente no autorizada queda bloqueada y registrada en `extraction_errors.jsonl`.
   - Límite de lote (`max_llm_batch_size`) y tope estricto de presupuesto (`max_llm_cost_usd`).

## 3. Auditoría de calidad y confianza verbal

- Se mantiene una muestra manual estratificada por fuente y categoría en [data/events/audit_sample_v1.jsonl](../data/events/audit_sample_v1.jsonl).
- `src/radar_dolar/news/audit.py` calcula concordancia exacta y **Cohen's $\kappa$** en `topic` y `direction_hypothesis`, exactitud de fechas y conteo de casos ambiguos.
- Nunca se asume que la confianza verbal (`confidence`) esté calibrada: se compara explícitamente contra la concordancia humana observada por tramos (`Baja`, `Media`, `Alta`).

## 4. Experimento Ablation y advertencia de conocimiento posterior

El motor `src/radar_dolar/evaluation/ablation.py` evalúa en los **mismos cortes cronológicos y embargo** que Etapas 2 y 3 (`development <= 2024-12-31`, embargo de $h$ obs., `holdout 2025+`, cero tuning sobre holdout):

1. **`baseline`:** `Nivel sin cambio (RW)` y `GARCH(1,1)-t` (y `Tasa histórica móvil` para alertas).
2. **`financial_only`:** `LightGBM` con las 25 variables causales de Etapa 3.
3. **`financial_plus_text`:** mismo `LightGBM` con hiperparámetros congelados + 11 variables textuales estrictamente causales (`available_cutoff_date <= observation_date[t]`).

**Incertidumbre con ventanas solapadas:** las diferencias $\Delta \text{Pinball}$ y $\Delta \text{Brier}$ se acompañan de intervalos de confianza al 95% mediante *circular moving block bootstrap* con tamaño de bloque $\ge h$, evitando asumir independencia entre días contiguos.

> **Advertencia sobre conocimiento posterior:** los modelos de lenguaje preentrenados pueden contener memoria del periodo histórico evaluado; por ello, una prueba retrospectiva **no demuestra** señal predictiva disponible en tiempo real. Para la primera prueba verdaderamente libre de contaminación, el sistema mantiene un **registro prospectivo congelado** (`artifacts/prospective_ledger/frozen_extractions.jsonl`, append-only con timestamp y hash SHA-256) que sella las extracciones antes de que madure el dólar futuro.

## 5. Reproducción por CLI

```bash
# Extracción y auditoría (baseline local sin coste, o --backend gemini / openai_compatible)
uv run python scripts/extract_events.py --backend local_rule --freeze-prospective

# Experimento Ablation completo y generación de artefactos precalculados
uv run python scripts/run_ablation.py --config configs/ablation_v1.toml --backend local_rule --force
```

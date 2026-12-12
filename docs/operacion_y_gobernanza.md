# Operación, gobernanza y política de datos — Etapa 7

Este documento formaliza las reglas operativas, de frescura, corrección de datos, mantenimiento y resiliencia de **Radar de shocks USD/CLP**, en cumplimiento de las Secciones 11, 12, 14 y 15 de [docs/roadmap_radar_dolar.md](roadmap_radar_dolar.md).

## 1. Responsable del mantenimiento y canales

- **Responsable principal:** Sebastián Urzúa (`@surzua`).
- **Repositorio oficial:** https://github.com/surzua/radar_dolar
- **App pública:** https://radar-dolar.streamlit.app/
- **Tablero operativo público:** página `Estado y Comunidad` (`app/pages/7_Estado_y_Comunidad.py`).
- **Canal de alertas internas:** GitHub Issues automáticos con etiqueta `ops-alert` (generados por `.github/workflows/scheduled_refresh.yml` en caso de fallo), notificación opcional por Telegram (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`) y webhook genérico opcional (`OPS_ALERT_WEBHOOK_URL`).

## 2. Cadencia sostenible y límites declarados

No se promete una frecuencia ni un SLA que no pueda sostenerse en infraestructura gratuita:

| Proceso | Cadencia declarada | Mecanismo | Consumo de cuota externa |
|---|---|---|---|
| Refresco diario liviano (`--mode daily-light`): ingesta BCCh única + eventos RSS + extracción LLM incremental de noticias nuevas + pronóstico vigente + *forecast ledger* | Lunes a jueves `19:00 America/Santiago` (con respaldo nocturno `02:17 UTC`) | `cron-job.org` → `workflow_dispatch` en `.github/workflows/scheduled_refresh.yml` | API BCCh gratuita + RSS públicos + 0–2 requests/día Gemini (cuota gratuita; caché incremental y pausa de 4 s) |
| Refresco semanal completo (`--mode full`): backtests históricos de torneo, pronósticos y laboratorio de escenarios | Viernes `19:00 America/Santiago` o manual (`full_backtest=true`) | `cron-job.org` → `workflow_dispatch` en `.github/workflows/scheduled_refresh.yml` | API BCCh gratuita (evita inflar el historial Git con Parquets binarios diarios) |
| Experimento Ablation LLM completo (Etapa 5) | Bajo demanda / revisión mensual (`--include-ablation`) | Ejecución manual local o `workflow_dispatch` | Reutiliza fichas ya extraídas en caché; solo consulta API para eventos nuevos |
| Revisión integral de calibración y licencias | Mensual (primer viernes hábil del mes) | Revisión del mantenedor con checklist | N/A |

## 3. Política de frescura y degradación controlada

Los umbrales congelados viven en [configs/ops_v1.toml](../configs/ops_v1.toml) y se evalúan en **días hábiles de calendario (lunes–viernes)** respecto a la fecha actual en `America/Santiago`:

| Estado | Antigüedad del corte | Comportamiento en la aplicación |
|---|---|---|
| `healthy` (`Vigente`) | `≤ 2` días hábiles | Todos los bloques operativos activos. |
| `warning` (`Aviso de frescura`) | `3–5` días hábiles (o respaldo local) | Pronósticos operativos activos con banner explícito de advertencia y última fecha válida. |
| `stale` (`Desactualizado`) | `> 5` días hábiles | **Degradación automática:** en `3_Pronostico.py` se desactivan el abanico de pronósticos vigentes, la calculadora operativa de probabilidad de umbral y las tarjetas de alerta del día. Se preservan la última fecha válida, el backtest histórico y la metodología. |
| `missing` (`Sin artefacto`) | Sin fecha de corte válida | Bloques operativos desactivados con aviso transparente. |

**Regla de preservación ante fallos:** si falla la API del BCCh, un feed RSS o una validación durante la ejecución programada (`scripts/run_ops_pipeline.py`), **nunca se sobrescriben los últimos artefactos válidos**. El error queda registrado en `artifacts/ops/run_history.jsonl` y se dispara la alerta `ops-alert`.

## 4. Registro prospectivo inmutable de pronósticos (Forecast Ledger)

- Archivo versionado: `artifacts/ops/forecast_ledger.jsonl` (formato estrictamente *append-only*).
- Cada emisión de `artifacts/forecast_v1/latest_forecasts.parquet` se sella con un hash criptográfico `SHA-256` (`record_sha256`) sobre su contenido canónico (corte, versión de datos, modelo, horizonte y cuantiles `q10/q50/q90`).
- **Prohibición de reescritura retroactiva:** los pronósticos ya congelados jamás se recalculan ni se eliminan. Al madurar `h` observaciones hábiles del BCCh, `evaluate_forecast_ledger` calcula el desenlace real y persiste el resultado en `artifacts/ops/forecast_ledger_eval.parquet`.
- Cualquier persona puede verificar los hashes descargando el JSONL o ejecutando `notebooks/03_escenarios_condicionales_y_auditoria.ipynb`.

## 5. Política de corrección de datos

1. **Nunca corregir datos en silencio:** si el BCCh publica una rectificación, se detecta un valor anómalo en cuarentena (`usd_clp_observed_quarantine.parquet`) o se encuentra un error de fecha/enlace en `data/events/curated_events.jsonl`, se documenta públicamente.
2. **Procedimiento obligatorio:**
   - Abrir o vincular un Issue usando la plantilla `data_correction.yml`.
   - Registrar una nueva línea en `artifacts/ops/data_corrections.jsonl` (esquema `DataCorrectionRecord`: fecha UTC, fuente, fechas afectadas, motivo, acción tomada, impacto en artefactos y responsable).
   - Preservar el snapshot crudo original en `data/raw/` (si existe localmente) y generar una nueva versión de datos (`data_version`) en vez de editar la versión previa.
   - Si una corrección afecta el historial prospectivo ya congelado en `forecast_ledger.jsonl`, **no editar las líneas antiguas del ledger**; documentar la nota en `data_corrections.jsonl` para preservar la cadena de auditoría.

## 6. Checklist de publicación (releases y actualizaciones)

Antes de etiquetar una nueva versión o fusionar cambios mayores a `main`:

- [ ] `uv run ruff check .` y `uv run ruff format --check .` pasan sin errores.
- [ ] `uv run pytest --cov=radar_dolar --cov-report=term-missing` pasa 100% en verde.
- [ ] Cero credenciales, tokens ni archivos `.env` / `.streamlit/secrets.toml` incluidos en Git.
- [ ] Toda nueva variable o fuente externa está documentada en `data/README.md` con fuente, frecuencia, zona horaria, licencia y disponibilidad (`available_at`).
- [ ] Ningún experimento ajustó hiperparámetros ni umbrales sobre el periodo final (*holdout*).
- [ ] Los resultados negativos o inconcluyentes se reportan con la misma visibilidad que los positivos.
- [ ] `CHANGELOG.md` y `pyproject.toml` reflejan la nueva versión.
- [ ] Después de publicar en Streamlit Community Cloud, comprobar acceso anónimo en https://radar-dolar.streamlit.app/, frescura en `Estado y Comunidad` y presencia de fuentes/fechas visibles.

## 7. Calendario de revisión mensual

El **primer viernes hábil de cada mes**, el responsable ejecuta y revisa:

1. **Calibración prospectiva:** revisar `forecast_ledger_eval.parquet` y `prospective_ledger/frozen_extractions.jsonl` para detectar descalibración o cambios de régimen.
2. **Salud de fuentes y licencias:** verificar vigencia de API BCCh, feeds RSS de la Fed y estado de enlaces del corpus curado.
3. **Ablation LLM (opcional):** decidir si se acumularon suficientes eventos nuevos para una corrida controlada bajo presupuesto (`--include-ablation`).
4. **Comunidad e issues:** responder issues abiertos, actualizar `artifacts/ops/community_impact.json` (solo métricas agregadas y consentidas) y priorizar el backlog público.
5. **Seguridad y dependencias:** verificar validez de secretos en GitHub Actions / Streamlit Cloud y actualizaciones críticas de dependencias.

## 8. Estrategia de resiliencia (alternativa estática)

De acuerdo con la Sección 12 del roadmap:
- Si la API del BCCh no responde → la app cae al último snapshot/artefacto validado marcado como desactualizado y el simulador de `Home.py` permanece 100% utilizable en **modo manual**.
- Si Streamlit Community Cloud supera límites de recursos gratuitos → todos los datos clave ya viven como artefactos compactos precalculados (`artifacts/*/manifest.json`, `artifacts/ops/health_status.json`, Parquets y JSONL), lo que permite publicar una alternativa estática en **GitHub Pages** con reporte precalculado y simulador JavaScript puro (registrada en el backlog público de [docs/convocatoria_comunidad.md](convocatoria_comunidad.md)).

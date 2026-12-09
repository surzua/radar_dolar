# Pipeline de datos — Etapa 1 (Radar histórico USD/CLP)

Este documento describe el flujo reproducible e idempotente de ingestión, validación y publicación de la serie del dólar observado del Banco Central de Chile (BCCh).

## 1. Fuente y serie

- **Institución:** Banco Central de Chile (BCCh) — Base de Datos Estadísticos (BDE).
- **Portal de activación y documentación:** https://www.bcentral.cl/web/banco-central/api-bde
- **Endpoint REST:** `https://si3.bcentral.cl/SieteRestWS/SieteRestWS.ashx` (`function=GetSeries`).
- **Serie:** `F073.TCO.PRE.Z.D` (Tipo de cambio del dólar observado diario, `CLP/USD`).
- **Frecuencia:** Diaria en días hábiles bancarios de Chile (fines de semana y feriados bancarios no publican valor válido).

## 2. Flujo de datos (Sección 14 del roadmap)

1. **Ingesta cruda (`src/radar_dolar/ingestion/bcch.py`):**
   - Consulta el rango histórico (`start_date` por defecto `2015-01-01` hasta la fecha actual en `America/Santiago`).
   - Guarda la respuesta original como snapshot JSON inmutable en `data/raw/bcch/history_F073_TCO_PRE_Z_D_<UTC_STAMP>.json`, sin sobrescribir capturas anteriores.
2. **Validación y cuarentena (`src/radar_dolar/validation/series.py`):**
   - Filtra observaciones con `statusCode == "OK"` (los días `ND`/feriados se contabilizan aparte y no contaminan el cálculo).
   - Verifica fecha válida, valores estrictamente positivos y finitos (`> 0`), unicidad por `observation_date` y orden cronológico ascendente.
   - Separa registros problemáticos en cuarentena (`data/processed/usd_clp_observed_quarantine.parquet`) cuando aparecen.
   - Calcula lagunas de días hábiles de calendario (lunes a viernes sin observación) y señala saltos diarios extremos (`|cambio %| > 10%`) como advertencia auditable sin eliminar shocks reales.
3. **Normalización y fusión idempotente (`src/radar_dolar/pipelines/ingest_bcch.py`):**
   - Esquema normalizado:
     - `series_id`: código de la serie (`F073.TCO.PRE.Z.D`)
     - `observation_date`: fecha de la observación (`YYYY-MM-DD`)
     - `value`: valor numérico positivo en `CLP/USD`
     - `unit`: `"CLP/USD"`
     - `source`: `"Banco Central de Chile (BCCh) — Dólar observado"`
     - `available_at`: timestamp UTC correspondiente a la fecha de observación en la hora de corte (`18:00 America/Santiago`)
     - `retrieved_at`: timestamp UTC de la consulta
     - `version`: identificador de versión de la ejecución (`vYYYYMMDDTHHMMSSZ`)
   - Si ya existe `data/processed/usd_clp_observed.parquet`, fusiona preservando unicidad por `observation_date` (re-ejecutar el pipeline el mismo día es idempotente).
   - Reemplaza los archivos procesados (`usd_clp_observed.parquet` y `usd_clp_observed_metadata.json`) de forma atómica únicamente si pasa validación.
4. **Resiliencia en la app (`app/pages/1_Historia.py`):**
   - En ejecución normal consulta la API (con caché de 1 hora) y actualiza la copia local si el sistema de archivos lo permite.
   - Si la API falla o faltan credenciales, cae al último Parquet procesado validado marcándolo explícitamente como **desactualizado**.

## 3. Ejecución manual por CLI

```bash
uv run python scripts/ingest_bcch.py --start-date 2015-01-01
```

## 4. Series candidatas futuras (pendientes de verificación)

Según el roadmap de Etapa 1, **cobre** y una **referencia amplia del dólar global** solo se incorporarán después de confirmar para cada una: fuente oficial, frecuencia, licencia de redistribución, zona horaria y hora efectiva de publicación.

## 5. Límite metodológico sobre datos históricos

Descargar hoy el historial completo del BCCh no prueba por sí solo qué revisiones o disponibilidad existieron en cada fecha pasada; por ello, a partir del lanzamiento se conservan snapshots crudos inmutables y metadatos de captura prospectivos.

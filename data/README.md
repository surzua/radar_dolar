# Datos: procedencia, licencias y política de retención

Este directorio almacena snapshots crudos inmutables (`data/raw/`) y series normalizadas en Parquet (`data/processed/`) durante el desarrollo local. Por defecto, los archivos de datos están ignorados en `.gitignore` para evitar subir datasets pesados, credenciales o material con restricciones de redistribución.

## Reglas generales

- **Separación de licencias:** la licencia MIT de este repositorio cubre únicamente el código fuente, no los datos de terceros.
- **Snapshots inmutables (`data/raw/bcch/`):** las extracciones crudas nunca se sobrescriben silenciosamente; registran fecha/hora de consulta en `America/Santiago` y UTC, identificador de serie y respuesta original.
- **Serie normalizada (`data/processed/usd_clp_observed.parquet`):** sigue el esquema auditable `series_id, observation_date, value, unit, source, available_at, retrieved_at, version`, acompañado de `usd_clp_observed_metadata.json` y, si corresponde, `usd_clp_observed_quarantine.parquet`.
- **Disponibilidad real:** toda serie que entre a análisis o modelos debe declarar fuente, frecuencia, rezago de publicación y zona horaria.

## Fuentes incorporadas y candidatas

| Fuente | Serie / Recurso | Frecuencia | Acceso y licencia | Estado |
|---|---|---|---|---|
| Banco Central de Chile (BCCh) | `F073.TCO.PRE.Z.D` (Dólar observado) | Diaria (días hábiles bancarios) | API estadística BDE ([portal API BDE](https://www.bcentral.cl/web/banco-central/api-bde)); sujeta a términos del BCCh | Activa (Etapas 0–6) |
| Banco Central de Chile (BCCh) | `F019.PPB.PRE.100.D` (Precio del cobre refinado BML, USD/lb) | Diaria (días hábiles bancarios) | API estadística BDE (Cochilco / BML vía BCCh); sujeta a términos del BCCh | Activa (Etapa 6) |
| Banco Central de Chile (BCCh) | `USDG_BCCH_G6` desde paridades `F072.{EUR,JPY,GBP,CAD,SEK,CHF}.USD.N.O.D` | Diaria (días hábiles bancarios) | Índice geométrico abierto (0% peso CLP) calculado sobre paridades oficiales BDE | Activa (Etapa 6) |
| Corpus curado de eventos | `data/events/curated_events.jsonl` | Por evento (2019–2026) | Solo metadatos, enlaces oficiales y licencias institucionales (sin texto completo protegido); versionado en Git | Activa (Etapas 4–6) |
| Federal Reserve Board | RSS oficial (`press_monetary.xml`, `speeches_and_testimony.xml`) | Por comunicado | Dominio público del Gobierno de EE. UU. (metadatos, enlaces y extractos breves) | Activa (Etapas 4–5) |

Para más detalle técnico sobre validaciones e idempotencia, ver [docs/pipeline_datos.md](../docs/pipeline_datos.md).

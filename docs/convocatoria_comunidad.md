# Convocatoria abierta, backlog público e impacto — Etapa 7

## 1. Pregunta central de la convocatoria

> **«¿Mejoran las noticias la predicción del USD/CLP frente a datos de mercado?»**

**Radar de shocks USD/CLP** invita a la comunidad de data science de Chile, estudiantes, economistas y periodistas de datos a poner a prueba esta pregunta de forma abierta, verificable y reproducible — incluyendo la publicación explícita de **resultados negativos o nulos**.

## 2. Reglas de reproducibilidad para participar

Toda propuesta de nueva variable, fuente de noticias, prompt de extracción o modelo predictivo debe cumplir 6 reglas verificables:

1. **Misma variable objetivo y horizontes:** dólar observado diario BCCh (`F073.TCO.PRE.Z.D`), retorno logarítmico `log(P[t+h] / P[t])` a horizontes `h = 1, 5, 20` observaciones hábiles.
2. **Disponibilidad real al corte (`available_at`):** solo puede usarse información efectivamente pública antes de las `18:00 America/Santiago` del día de corte `t`. Si una fuente solo entrega fecha sin hora exacta, debe asignarse al corte conservador del día hábil siguiente.
3. **Separación cronológica y embargo estricto:** respetar el periodo de desarrollo (`<= 2024-12-31`), el embargo de `h` observaciones y mantener intacto el periodo final (*holdout* `2025+`) sin ajuste de hiperparámetros ni umbrales.
4. **Comparación contra las referencias oficiales:** reportar obligatoriamente MAE CLP, pérdida pinball (`q10, q50, q90`), cobertura 80% y ancho de banda frente a `naive_zero_return` (Nivel sin cambio) y al modelo financiero de referencia (`Financieras`), con intervalos de confianza por *block bootstrap*.
5. **Licencia y procedencia declaradas:** no incorporar textos protegidos completos, scraping no autorizado ni datos revisables sin *vintages* históricos declarados.
6. **Honestidad ante resultados negativos:** un experimento bien diseñado que concluye que una variable o LLM *no* agrega señal fuera de muestra es una contribución valiosa y se publica en la bitácora de aprendizajes.

### Cómo participar paso a paso

1. Clona el repositorio y prepara el entorno reproducible:
   ```bash
   git clone https://github.com/surzua/radar_dolar.git
   cd radar_dolar
   uv sync
   uv run pytest
   ```
2. Explora los notebooks reproducibles en `notebooks/` (funcionan offline usando los artefactos versionados, sin necesitar credenciales BCCh ni API keys).
3. Abre un Issue usando la plantilla **Convocatoria abierta (`community_challenge.yml`)** o **Propuesta de feature/modelo (`feature_or_model_proposal.yml`)**.
4. Si implementas código, envía un Pull Request con lógica testeable en `src/radar_dolar/`, tests en `tests/` y verificaciones limpias (`uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest`).

## 3. Backlog público inicial

Lista abierta de ideas y prioridades (abierta a discusión en GitHub Issues):

| Prioridad | Área | Iniciativa | Criterio de entrada |
|---|---|---|---|
| Alta | Evaluación prospectiva | Acumular y analizar los primeros 30–60 días hábiles del `forecast_ledger.jsonl` y `frozen_extractions.jsonl` | Datos madurados prospectivos sin conocimiento posterior |
| Alta | Corpus de noticias | Ampliar fuentes institucionales abiertas con fecha/hora exacta (ej. comunicados BCCh con timestamp verificable, Hacienda, Cochilco) | Confirmar licencia, disponibilidad histórica y timezone |
| Media | Modelos | Comparar calibración de intervalos con *Conformal Prediction* temporal (adaptive conformal inference) frente a GARCH-t y LightGBM | Evaluación en desarrollo/holdout con embargo |
| Media | Escenarios | Explorar tasas de interés locales/externas (TPM / Treasury 2Y–10Y) con disponibilidad real y sin revisiones | Documentación en `data/README.md` y control de soporte |
| Media | Resiliencia | Exportador estático HTML + JS para publicación de respaldo en GitHub Pages | Simulador y últimas métricas utilizables sin servidor Streamlit |
| Baja | Experiencia | Traducción de glosario técnico para público no especialista y pruebas de usabilidad | Retroalimentación cualitativa con consentimiento |

## 4. Marco ético de medición de impacto

Este proyecto **no confunde visitas con impacto real** y evita cualquier telemetría invasiva:

- **Privacidad primero:** no se instalan trackers de terceros ni se recopilan datos personales (PII) sin consentimiento explícito.
- **Consentimiento previo:** antes de recopilar sesiones, descargas o retroalimentación de entrevistas, se define explícitamente el propósito y se solicita autorización.
- **Objetivos orientativos del Ciclo 1** (trazados públicamente en `artifacts/ops/community_impact.json` y visibles en la página `Estado y Comunidad`):
  - **5 entrevistas cualitativas** a usuarios (público general, estudiantes, periodistas o data scientists) para verificar comprensión del simulador y las limitaciones metodológicas.
  - **10 personas probando el simulador** y compartiendo preguntas o escenarios reales de uso.
  - **3 contribuciones técnicas externas** (issues reproducibles, mejoras de documentación/notebooks, nuevas fuentes verificables o experimentos en la convocatoria).
- **Publicación de aprendizajes:** cada ciclo documenta lo que funcionó y lo que no funcionó, incluyendo resultados negativos de modelos y pruebas de usabilidad.

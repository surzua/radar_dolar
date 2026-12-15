# Radar de shocks USD/CLP: roadmap de producto y desarrollo

**Versión:** 1.0 · 1 de diciembre de 2026  
**Estado:** Etapas 0–7 implementadas (`v0.7.1`, ver [README.md](../README.md) y [CHANGELOG.md](../CHANGELOG.md)); documento preservado como referencia original de diseño y alcance.  
**Audiencia:** comunidad de data science de Chile, estudiantes, periodistas y personas interesadas en el dólar.

## 1. Visión y pregunta central

Construir una plataforma pública, gratuita y reproducible para explorar qué variables acompañan los movimientos del USD/CLP, evaluar pronósticos probabilísticos y estudiar si las noticias agregan información predictiva. La pregunta que une el producto es: **¿qué sabemos hoy sobre los posibles movimientos del dólar, y cuánto mejora esa información frente a una referencia simple?**

El producto crece como una sola aplicación. Cada etapa termina en una versión pública útil, con una interacción visible y una metodología que se puede revisar. Ninguna etapa requiere esperar a que el LLM o el modelo final estén listos.

### Principios

- Los datos, la hora de actualización y los supuestos se ven junto a cada resultado.
- Un escenario es condicional; un pronóstico es una estimación y se evalúa después de observar el resultado.
- No se presentan correlaciones, SHAP o escenarios como efectos causales.
- Las cifras de demostración se identifican como tales; no se inventan resultados de modelos.
- El producto es educativo y de investigación, sin señales de inversión personalizadas.
- Los modelos y resultados se comparan contra referencias simples; si no las superan, ese resultado también se publica.

### Usuarios y acciones

| Usuario | Pregunta | Acción inicial | Resultado |
|---|---|---|---|
| Público general | ¿Qué cambia para mí si sube el dólar? | Ingresa un monto en USD | Tabla y gráfico de su valor en CLP por escenario |
| Data scientist | ¿Hay señal predictiva? | Selecciona horizonte y modelo | Métricas, pronósticos históricos y benchmark |
| Investigador o periodista | ¿Qué eventos acompañaron movimientos grandes? | Selecciona fecha o evento | Línea de tiempo con fuentes y reacción observada |

## 2. Decisiones de alcance

**Variable inicial:** dólar observado diario del Banco Central de Chile (BCCh), serie `F073.TCO.PRE.Z.D`. La noticia detonante usa cotización de cierre BEC: son referencias distintas, por lo que no se deben comparar como si fueran el mismo precio ni atribuir una cifra BEC a la serie observada. Mostrar definición y fecha de cada referencia. El valor publicado no es una cotización de compra o venta personalizada.

**Horizontes:** 1, 5 y 20 días hábiles de observación, medidos como número de observaciones de la serie objetivo, no como días calendario. Definir una hora de corte en Santiago y usar solo información disponible antes de ella. El objetivo es el retorno logarítmico `log(P[t+h]/P[t])`; traducir cuantiles de retorno a niveles multiplicando `P[t] * exp(q)`.

**Límites iniciales:** no hay recomendaciones de trading, transacciones, captura de cuentas ni datos personales. Una simulación de deuda es conversión de un monto fijo en USD; intereses, amortización, impuestos y comisiones solo entran si se agregan explícitamente.

## 3. Mapa de entregas

Estimaciones para una persona con experiencia trabajando a tiempo parcial; no son compromisos. Los rangos incluyen trabajo de producto, ingeniería y publicación.

| Etapa | Tiempo indicativo | Feature agregada | Entregable público | Decisión para seguir |
|---|---:|---|---|---|
| 0 | 2–4 días | Base del producto y despliegue | App con datos y simulador de escenarios | Datos y actualización visibles |
| 1 | 1–2 semanas | Contexto y exploración histórica | Radar histórico interactivo | Serie confiable y personas comprenden la interacción |
| 2 | 1–2 semanas | Pronósticos de referencia | Torneo retrospectivo transparente | Validación temporal reproducible |
| 3 | 2–4 semanas | ML y predicción probabilística | Pronósticos por horizonte y comparación | Modelos calibrados y resultados reportados |
| 4 | 2–4 semanas | Eventos y noticias estructurados | Línea de tiempo con enlaces | Corpus verificable y reglas de disponibilidad |
| 5 | 2–4 semanas | Experimento de LLM | Comparación con y sin texto | Conclusión fuera de muestra, incluso si es negativa |
| 6 | 2–3 semanas | Exploración condicional de escenarios | Laboratorio interactivo | Escenarios plausibles, etiquetados y medibles |
| 7 | Continua | Operación y participación | Tablero público de seguimiento y contribuciones | Actualizaciones confiables y responsables claros |

Las etapas se acumulan. 4 puede construirse después de 2 mientras se prepara 3, pero 5 necesita tanto modelos evaluables como un corpus fechado. Si faltan datos de texto históricos fiables, publicar 4 con una muestra curada y posponer afirmaciones predictivas de 5.

## 4. Etapa 0 — App pública con utilidad inmediata

**Pregunta:** ¿cuánto valdría una obligación o ahorro en dólares bajo distintos tipos de cambio?

**Interacción:** ingresar monto USD, elegir escenarios editables y ver tabla y gráfico. Valores iniciales ilustrativos: $1.000, $1.025 y $1.050 CLP/USD. Fórmula `CLP = monto_USD × tasa`; diferencia frente a referencia `monto_USD × (escenario − referencia)`. Ejemplo: USD 1.000 equivalen a $1.000.000, $1.025.000 y $1.050.000, respectivamente, sin costos ni intereses. Los escenarios no son una predicción.

**Construcción:**

1. Crear repositorio público, licencia, instrucciones de ejecución y una app Streamlit con una página principal.
2. Conectar API del BCCh con credenciales en secretos; obtener último valor disponible y fecha. Si falla, conservar último snapshot validado, marcarlo como desactualizado y mantener simulación manual operativa.
3. Añadir fecha y zona horaria, nombre de la fuente, metodología y explicación de que el observado no es precio de una casa de cambio.
4. Desplegar en Streamlit Community Cloud y publicar enlace en README. Crear página de presentación con propósito, captura y enlace a la app.

**Entregable:** URL pública gratuita, repositorio y simulador funcional; enlace compartible a la app. **Criterios de aceptación:** un visitante sin cuenta puede abrir, modificar monto y tasa, comprender unidades y reproducir el cálculo; un fallo de API se comunica sin presentar datos viejos como actuales. **Medición:** visitantes y uso de simulación solo si se implementa una medición respetuosa de privacidad; si no, retroalimentación cualitativa de 5 personas.

## 5. Etapa 1 — Radar histórico

**Feature:** gráfico interactivo del dólar observado con selección de periodos, cambios porcentuales y episodios de mayor movimiento. Añadir tabla de últimos valores y descarga CSV de datos permitidos.

**Tareas:** crear ingestión diaria idempotente; validar fecha única, valores positivos, datos faltantes y fechas hábiles; guardar extracción original y serie normalizada; registrar fuente, fecha de consulta y estado. Incorporar cobre y una referencia amplia del dólar solo tras confirmar fuente, frecuencia, licencia y hora de disponibilidad. Señalar diferencias de horario y días sin datos.

**Entregable:** misma URL con pestaña «Historia» y documentación del pipeline. **Criterios:** se puede escoger ventana y revisar el valor exacto de un día; métricas se calculan sobre observaciones disponibles y se identifican lagunas. **Aprendizaje:** ¿qué preguntas hacen las personas al comparar periodos? Recoger ejemplos sin registrar información sensible.

## 6. Etapa 2 — Primer torneo: benchmarks

**Feature:** pronósticos históricos y medición transparente antes de agregar modelos complejos.

**Modelos:** nivel sin cambio (`P[t+h] = P[t]`, retorno 0); como referencia adicional, mediana móvil de retornos históricos si se define antes de evaluar. Para bandas, usar cuantiles empíricos de retornos pasados por horizonte, entrenados exclusivamente con la ventana previa.

**Evaluación:** entrenamiento progresivo o ventana móvil, pronóstico emitido al corte y evaluación solo al madurar el horizonte. Separar periodo de desarrollo y periodo final cronológico; ajustar decisiones solo en desarrollo. Evitar mezclar etiquetas solapadas entre entrenamiento y validación mediante un embargo de al menos el horizonte correspondiente. Guardar predicciones emitidas, fecha de corte, versión de datos y modelo, fecha objetivo y resultado observado.

**Métricas:** MAE en CLP y retorno, error mediano, pinball loss por cuantil, cobertura y ancho de intervalos; mostrar cantidad de observaciones. Reportar por horizonte y subperiodo. La cobertura aislada no premia intervalos útiles: debe ir con ancho y puntuación. No asumir independencia al comparar ventanas solapadas.

**Entregable:** pestaña «Torneo» con benchmark, tabla de métricas, curvas históricas y ficha metodológica. **Aceptación:** se reproduce el backtest desde una versión registrada; cada punto representa información disponible en su corte; el periodo final permanece sin uso para ajustes.

## 7. Etapa 3 — Modelos probabilísticos y alertas

**Feature:** distribución estimada a 1, 5 y 20 observaciones y probabilidad de superar un umbral elegido, siempre que el método probabilístico lo soporte y esté calibrado.

**Features candidatas:** retornos rezagados, volatilidad realizada, rangos móviles y calendario; luego variación del cobre, dólar global, monedas comparables y tasas. Especificar para cada una fuente, frecuencia, retraso y fecha efectiva de publicación. Usar la última observación realmente conocida al corte; para datos macro mensuales emplear calendario de publicación y, cuando sea posible, versiones históricas. Si no hay vintages, declarar esa limitación y excluir variables revisables de las conclusiones estrictas.

**Modelos:** LightGBM por cuantiles 0,10/0,50/0,90; referencia estadística sencilla para volatilidad, por ejemplo GARCH si la serie y los supuestos lo permiten. Para eventos como `|retorno a 5 días| > umbral`, entrenar clasificador separado y evaluar Brier, curva de calibración y precisión/recobrado a un umbral elegido en desarrollo. Cuantiles cruzados se detectan y corrigen con método documentado. Tres cuantiles no definen por sí solos una distribución completa ni una probabilidad arbitraria: para esa función usar una distribución explícita o un clasificador por umbral.

**Entregable:** pestaña «Pronóstico» con fecha de emisión, horizontes, bandas, intervalos observados y comparación de desempeño. **Aceptación:** cobertura y ancho reportados, calibración por subperiodos y contra benchmarks; si ML no mejora, se muestran los resultados y el producto conserva el benchmark como referencia. Interpretaciones de importancia son descriptivas, no causales.

## 8. Etapa 4 — Cronología de eventos

**Feature:** seleccionar una fecha y revisar noticias y comunicados relacionados con cobre, Fed, BCCh o economía chilena, con enlaces y movimientos antes y después.

**Corpus:** comenzar con comunicados institucionales y fuentes con acceso y permisos claros. Mantener una tabla curada de eventos con título, URL, fuente, fecha/hora original, zona horaria, fecha/hora de captura y categoría. Confirmar condiciones de reutilización, límites de API y acceso al archivo histórico de cada fuente antes de incorporarla. Si solo se dispone de la fecha sin hora, incluir el evento después del siguiente corte conservador. Evitar publicar textos completos protegidos; mostrar metadatos, enlace y extractos únicamente cuando estén permitidos.

**Método:** mostrar rendimientos en ventanas definidas con anterioridad y distinguir horario de publicación y disponibilidad de mercado. Un gráfico alrededor del evento es descriptivo: otros eventos pueden haber ocurrido simultáneamente.

**Entregable:** línea de tiempo navegable y pequeño dataset de metadatos con procedencia y licencia. **Aceptación:** se puede ir del marcador a la fuente; se distinguen horarios inciertos y no se sugieren efectos causales.

## 9. Etapa 5 — LLM como extractor y experimento

**Feature:** fichas de eventos estructuradas y comparación pública de modelos con y sin variables textuales.

**Esquema de extracción:** `event_id`, `source_url`, `published_at`, `available_at`, `topic`, `entities`, `direction_hypothesis` (presión al alza/baja/ambigua), `horizon`, `evidence_span`, `confidence`, `model_version`, `prompt_version`, `review_status`. La dirección es una hipótesis del extractor, no una medición de efecto. Validar JSON y valores permitidos; eliminar duplicados y registrar errores.

**Implementación:** evaluar un modelo local pequeño para clasificación o un proveedor externo sujeto a costo y permisos; reservar capacidad gratuita o ejecutar lotes pequeños, nunca depender de un servicio gratuito no verificado. Mantener alternativa manual para que la línea de tiempo siga funcionando si no hay presupuesto. No enviar a terceros contenido sin autorización de uso. Guardar resultados derivados solo donde la licencia lo permita.

**Calidad:** muestra manual estratificada por fuente y categoría; medir concordancia de tema, dirección y extracción de fechas; revisar casos ambiguos. Evitar asumir que la confianza verbal del modelo está calibrada. Fijar prompt/modelo antes de evaluar; los modelos de lenguaje pueden contener conocimiento posterior al periodo histórico, por lo que una prueba retrospectiva no demuestra disponibilidad real de la señal. Primera prueba prospectiva: publicar características extraídas en el día y congelarlas antes del resultado.

**Experimento:** comparar en los mismos cortes y periodo final: baseline, financieras y financieras + texto. Evaluar por horizonte, coste, disponibilidad, tasa de extracción y métricas anteriores. Mostrar incertidumbre y cantidad de eventos; ningún tuning sobre el periodo final.

**Entregable:** panel «¿Aportan las noticias?» con resultados, ejemplos enlazados, metodología y registro de versiones. **Aceptación:** ablation reproducible; conclusión explícita tanto si el texto mejora como si no; los resultados históricos tienen advertencia sobre conocimiento posterior.

## 10. Etapa 6 — Laboratorio de escenarios

**Feature:** elegir variaciones hipotéticas de cobre y dólar global para explorar una distribución condicional a horizonte definido. Mostrar rango de datos históricos comparables, observaciones que respaldan el escenario y fecha del modelo.

**Diseño:** definir si las variables de escenario se conocen al corte o son valores futuros supuestos. Para valores futuros, entrenar explícitamente un modelo condicional y evaluar usando valores futuros observados como escenario retrospectivo; no presentar ese ejercicio como pronóstico operativo. Evitar extrapolar más allá del soporte de datos: avisar y bloquear o marcar escenarios sin observaciones suficientes. La relación estimada es condicional y no representa intervención causal.

**Entregable:** controles interactivos, gráfico de escenarios y ficha compartible con supuestos, horizonte y versión. **Aceptación:** reproducibilidad del escenario, advertencia cuando hay poco soporte y distinción visible entre supuestos y pronóstico.

## 11. Etapa 7 — Comunidad y operación

**Feature:** registro de pronósticos emitidos y resultados posteriores; historial de versiones; issues y contribuciones públicas. Crear una convocatoria con una pregunta concreta: «¿mejoran las noticias la predicción frente a datos de mercado?» y reglas para reproducir resultados.

**Operación:** pipeline programado con registro de éxito, edad de datos, errores y resultados; alertas internas si hay responsable y canal configurados. Si falla la actualización, mostrar última fecha válida y desactivar pronósticos que requieran información reciente. Crear política de corrección de datos, checklist de publicación, calendario de revisión mensual, y responsable del mantenimiento. No prometer una frecuencia que no se pueda sostener.

**Medidas de impacto propuestas:** número de sesiones que completan interacción, descargas, contribuciones y comentarios útiles; definir medición y consentimiento antes de recopilar. Objetivos iniciales orientativos: 5 entrevistas, 10 personas probando el simulador y 3 contribuciones técnicas en primer ciclo; no confundir visitas con impacto real. Publicar aprendizajes, también resultados negativos.

**Entregable:** página de estado y metodología, backlog público y al menos una nota técnica o notebook reproducible por entrega relevante. **Aceptación:** una persona externa puede ejecutar el flujo, abrir un issue y verificar la antigüedad de los datos.

## 12. Stack técnico propuesto

| Capa | Elección inicial | Función y criterio |
|---|---|---|
| Lenguaje | Python 3.11+ | Pipeline y modelos en un mismo ecosistema |
| App | Streamlit + Plotly | Interacción rápida y gráficos accesibles |
| Datos | pandas, PyArrow/Parquet, DuckDB | Procesamiento local y consultas analíticas sin servidor permanente |
| Validación | Pandera o validaciones explícitas | Esquema, fechas, duplicados y valores imposibles |
| Modelos | scikit-learn, LightGBM; `arch` opcional | Benchmarks, cuantiles, clasificación y volatilidad |
| Experimentos | archivos Parquet/JSON versionados; MLflow opcional | Registro ligero de predicciones, configuración y métricas |
| Noticias | RSS/API o repositorios institucionales permitidos; Pydantic | Ingestión y extracción estructurada verificable |
| Automatización | GitHub Actions | Actualización diaria, validación y construcción de artefactos |
| Hosting | GitHub público + Streamlit Community Cloud | Código, documentación y app pública gratuita |
| Configuración | TOML/YAML, variables de entorno y secretos del hosting | Parámetros visibles sin exponer credenciales |

Streamlit Community Cloud declara despliegue gratuito, sujeto a límites de recursos; GitHub Actions es gratuito para runners estándar en repositorios públicos, sujeto a condiciones. Validar capacidad y políticas vigentes antes del despliegue. El acceso a la API BCCh requiere cuenta y activación. No almacenar credenciales en repositorio. Guardar solo datos pequeños y permitidos en Git; para datos mayores evaluar almacenamiento externo y presupuesto antes de depender de él. Evitar entrenar modelos pesados por cada visita: generar artefactos fuera de la app y servir resultados precalculados.

**Alternativa de resiliencia:** publicación estática en GitHub Pages con datos precalculados y simulador JavaScript si la app interactiva supera recursos gratuitos. Sin actualización automática disponible, mostrar fecha de último snapshot. No presupone que exista un backend gratuito siempre activo.

## 13. Estructura de carpetas propuesta

```text
radar-dolar-cl/
├── README.md                    # propósito, demo, instalación y fuentes
├── LICENSE                      # licencia del código elegida por responsables
├── pyproject.toml               # dependencias y herramientas
├── .env.example                 # nombres de variables, sin secretos
├── .gitignore
├── app/
│   ├── Home.py                  # contexto y simulador
│   ├── pages/                   # historia, torneo, noticias, escenarios
│   └── components/              # gráficos, estado y fuentes
├── src/radar_dolar/
│   ├── config.py
│   ├── ingestion/               # clientes BCCh y otras fuentes permitidas
│   ├── validation/              # contratos y calidad de datos
│   ├── features/                # variables temporales y disponibilidad
│   ├── forecasts/               # benchmarks, modelos y predicciones
│   ├── evaluation/              # cortes temporales y métricas
│   ├── news/                    # metadatos, deduplicación y extracción
│   ├── scenarios/               # simulaciones y soporte estadístico
│   └── pipelines/               # ingestión, entrenamiento, publicación
├── configs/                     # fuentes, horizontes y experimentos
├── data/
│   ├── raw/                     # snapshots originales permitidos
│   ├── interim/                 # transformaciones reproducibles
│   ├── processed/               # series y features versionadas
│   └── README.md                # origen, licencia, retención y descarga
├── artifacts/                   # modelos pequeños, métricas y pronósticos
├── notebooks/                   # exploración y notas reproducibles
├── docs/                        # metodología, datos, decisiones y releases
├── scripts/                     # entradas CLI para pipelines
├── tests/                       # contratos, fechas, métricas y smoke tests
└── .github/workflows/           # checks y actualización programada
```

Los directorios aparecen según se necesiten; no hace falta crear toda la estructura en etapa 0. Datos restringidos, credenciales y artefactos grandes quedan fuera de Git. Los notebooks documentan investigación; la lógica reutilizable vive en `src/`.

## 14. Flujo de datos y reproducibilidad

1. **Ingesta:** consultar fuente, registrar hora Santiago y UTC, identificador de serie, respuesta y estado; no sobrescribir silenciosamente snapshots anteriores.
2. **Control:** validar esquema, unidades, fechas, duplicados, faltantes y cambios anómalos; cuarentena de registros problemáticos.
3. **Normalización:** tabla con `series_id`, `observation_date`, `value`, `unit`, `source`, `available_at`, `retrieved_at`, `version`. Definir calendario por serie.
4. **Features:** unir por disponibilidad real, no por la fecha económica a la que se refiere el dato. Registrar reglas de rezago y revisiones.
5. **Entrenamiento y evaluación:** especificar corte, datos, configuración y semilla; guardar predicción emitida y versión, sin recalcular retroactivamente el historial público.
6. **Publicación:** generar Parquet/JSON compactos y reemplazar artefactos solo si pasan validación; mantener último resultado válido y aviso de antigüedad.

Los datos históricos originalmente descargados hoy no prueban automáticamente qué se sabía en una fecha pasada. Documentar ese límite y comenzar a registrar snapshots prospectivos desde el lanzamiento.

## 15. Calidad y riesgos principales

| Riesgo | Consecuencia | Tratamiento |
|---|---|---|
| Filtración temporal o revisión de datos | Resultados falsamente buenos | Cortes por disponibilidad, vintages cuando existan, embargo y auditoría de joins |
| Cambio de régimen y shocks | Pérdida de calibración | Métricas por periodo, seguimiento prospectivo y comparación con baseline |
| Pocos eventos de intervención | Modelo inestable | Estudio descriptivo, no prometer probabilidades confiables |
| Derechos y cobertura de noticias | Corpus incompleto o uso no autorizado | Empezar por fuentes permitidas, conservar metadatos y enlaces |
| LLM con conocimiento posterior | Sesgo retrospectivo | Experimento prospectivo congelado y advertencia explícita |
| Hosting o API sin disponibilidad | App desactualizada | Snapshot validado, fecha visible y alternativa estática |
| Interpretación financiera errónea | Decisiones sobre cifras hipotéticas | Etiquetas claras de escenarios, límites y ausencia de cotización ejecutable |

**Comprobaciones por entrega:** cálculos de conversión con casos conocidos; prueba de fechas y unidades; validación de disponibilidad y división temporal en modelos; comprobación de presentación y fuentes en la app desplegada. No desplegar predicciones si falta la fecha de corte, fuente o referencia de evaluación.

## 16. Plan de publicación y narrativa

- **Lanzamiento 0:** publicación del simulador y una pregunta concreta para recibir feedback: «¿Qué monto y escenario te gustaría comparar?».
- **Historia:** compartir un gráfico reproducible sobre episodios y enlace a metodología.
- **Torneo:** compartir métricas y un caso en que el benchmark gana o pierde; dejar resultados descargables.
- **Noticias:** publicar un análisis de ejemplos con fuentes y errores de extracción.
- **Experimento LLM:** difundir resultado comparativo, coste aproximado y limitaciones, incluso si no hay mejora.
- **Comunidad:** invitar a proponer features y reproducir cortes; mantener lista pública de ideas y decisiones.

El canal concreto (LinkedIn, comunidad de Python o repositorio) se decide al lanzar. Los enlaces a redes, repositorio y app se completan cuando existan; este documento no implica que ya estén publicados.

## 17. Primer backlog accionable

1. Crear repositorio público y elegir licencia de código; verificar derechos de datos por separado.
2. Crear cuenta BCCh y activar API; seleccionar hora de corte y política de datos faltantes.
3. Construir simulador USD/CLP y mostrar fuente, último dato y fecha; incluir modo manual.
4. Publicar app gratuita, comprobar acceso anónimo y enlazar documentación.
5. Invitar a cinco personas a probar; registrar qué entendieron y qué esperaban.
6. Automatizar ingesta y controles; incorporar historia y exportación cuando permisos lo permitan.
7. Implementar benchmark, cortes cronológicos, registro de pronósticos y tablero de evaluación.
8. Incorporar LightGBM cuantílico y evaluar comparativamente.
9. Curar corpus de eventos y confirmar licencias y tiempos de publicación.
10. Ejecutar experimento textual y lanzar evaluación prospectiva.

## 18. Referencias iniciales

- [Noticia detonante, La Tercera, 25 noviembre 2026](https://www.latercera.com/pulso/noticia/dolar-alcanza-su-segundo-mayor-nivel-historico-y-bc-y-hacienda-se-pronuncian-por-eventual-intervencion-cambiaria/).
- [API estadística del BCCh](https://si3.bcentral.cl/estadisticas/Principal1/Web_Services/index_API_sec1_es.htm) y [documentación de la serie](https://si3.bcentral.cl/estadisticas/Principal1/Web_Services/documentacion.html).
- [BCCh: efectividad de intervenciones cambiarias, documento de trabajo 983](https://www.bcentral.cl/contenido/-/details/documento-de-trabajo-n-983).
- [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud) y [límites de recursos](https://docs.streamlit.io/knowledge-base/deploy/resource-limits).
- [Uso y facturación de GitHub Actions](https://docs.github.com/en/actions/concepts/billing-and-usage).

Las condiciones de fuentes, licencias y plataformas deben revisarse de nuevo al implementar. El roadmap propone el diseño; no afirma que se haya validado un modelo, conseguido acceso a todas las fuentes o publicado la app.

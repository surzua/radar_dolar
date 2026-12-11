## Resumen

<!-- Describe qué cambia este PR, a qué etapa/issue corresponde y cómo verificarlo. -->

## Verificaciones

- [ ] `uv run ruff check .` pasa sin errores
- [ ] `uv run ruff format --check .` pasa sin cambios pendientes
- [ ] `uv run pytest` pasa con todos los tests en verde
- [ ] No se incluyen secretos, credenciales ni archivos de datos restringidos/pesados
- [ ] Si aplica: unidades, fechas, zona horaria (`America/Santiago`) y fuentes quedan explícitas
- [ ] Si aplica a modelos/datos: se respetó disponibilidad real al corte (`available_at`) y embargo (sin *data leakage*)
- [ ] Si aplica a correcciones de datos: se documentó en `artifacts/ops/data_corrections.jsonl` sin alterar ledgers congelados

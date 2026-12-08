# Datos: procedencia, licencias y política de retención

Este directorio almacena snapshots locales y datasets derivados durante el desarrollo. Por defecto, los archivos de datos están ignorados en `.gitignore` para evitar subir datasets pesados, credenciales o material con restricciones de redistribución.

## Reglas generales

- **Separación de licencias:** la licencia MIT de este repositorio cubre únicamente el código fuente, no los datos de terceros.
- **Snapshots inmutables:** las extracciones crudas (`data/raw/`) no se sobrescriben silenciosamente; deben registrar fecha/hora de consulta en `America/Santiago` y UTC, identificador de serie y estado de respuesta.
- **Disponibilidad real:** toda serie que entre a análisis o modelos debe declarar fuente, frecuencia, rezago de publicación y zona horaria.

## Fuentes planificadas

| Fuente | Serie / Recurso | Frecuencia | Acceso y licencia | Estado |
|---|---|---|---|---|
| Banco Central de Chile (BCCh) | `F073.TCO.PRE.Z.D` (Dólar observado) | Diaria (días hábiles) | API estadística BCCh (requiere cuenta y activación); revisar términos vigentes antes de redistribuir | Pendiente (Etapa 0) |

> A medida que se incorporen nuevas fuentes (cobre, dólar global, comunicados), se documentarán aquí con sus permisos y reglas de disponibilidad antes de usarlas en la app o en modelos.

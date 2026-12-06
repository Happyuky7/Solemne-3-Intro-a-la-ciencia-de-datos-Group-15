# Solemne III · Grupo 15 · Bank Marketing (UCI)

Dashboard interactivo para que el **jefe de campañas de telemarketing** de un banco decida **a qué clientes llamar**
en una campaña de depósitos a plazo. El modelo es una **regresión logística** (penalización L1, C = 0,1, clases
balanceadas, umbral 0,509) entrenada con CRISP-DM sobre una muestra estratificada del 80 % del conjunto
*Bank Marketing* (semilla = 15).

- **Aplicación publicada:** https://bank-marketing-grupo15.streamlit.app/
- **Datos:** Moro, S., Rita, P. & Cortez, P. (2012). *Bank Marketing* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5K306

## Contenido

| Ruta | Descripción |
|---|---|
| `app.py` | Dashboard Streamlit + Plotly |
| `src/features.py` | Variables, ingeniería de características y validación de entradas, compartidas por el cuaderno y la app |
| `Solemne3_Grupo15_BankMarketing.ipynb` | Cuaderno ejecutado: comprensión, preparación, modelado y evaluación. Genera `artifacts/` |
| `artifacts/` | Modelo entrenado (`modelo_final.joblib`), umbral y métricas (`metadata.json`), puntajes de prueba, importancias y muestra de trabajo |
| `bank/bank-full.csv` | Datos originales de UCI |
## Ejecutar el dashboard localmente

Requisitos: Python 3.12.

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar
streamlit run app.py
```

Se abre en http://localhost:8501. La app solo lee `artifacts/` y `src/`, por lo que no necesita volver a entrenar.

## Re-ejecutar el cuaderno

```bash
pip install -r requirements-notebook.txt
jupyter nbconvert --to notebook --execute --inplace Solemne3_Grupo15_BankMarketing.ipynb
```

El cuaderno corre de principio a fin (≈ 1–2 min) con semilla 15 y regenera `artifacts/`.

## Uso del dashboard

1. **Resultados del modelo:** métricas en el conjunto de prueba, matriz de confusión y curva de ganancia. El control
   de umbral y los supuestos de costo por llamada y margen por depósito actualizan los indicadores.
2. **Explorar segmentos:** tasa de suscripción por la variable elegida, filtrando por rango de edad y tipo de contacto.
3. **Evaluar clientes nuevos:** formulario para un cliente o carga de un CSV (con plantilla descargable). Si falta un
   campo o hay valores fuera de rango, la app indica qué corregir y sigue funcionando.
4. **Contexto y límites:** fuente, criterio de éxito, validación temporal y limitaciones.

"""Dashboard Solemne 3 – Grupo 15 – Bank Marketing (UCI).

Prioriza a qué clientes llamar en una campaña de telemarketing de depósitos a plazo.
Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import (CAT_COLS, CATEGORIES, INPUT_COLS, LABELS_ES, NUM_COLS,
                          NUM_RANGES, clean_records, validate_records)

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"

st.set_page_config(page_title="Priorización de llamadas – Bank Marketing",
                   page_icon="📞", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ART / "modelo_final.joblib")


@st.cache_data
def load_data():
    meta = json.loads((ART / "metadata.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(ART / "test_scores.csv")
    sample = pd.read_csv(ART / "muestra_trabajo.csv")
    imp = pd.read_csv(ART / "importancia_permutacion.csv")
    return meta, scores, sample, imp


try:
    model = load_model()
    meta, scores, sample, imp = load_data()
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudieron cargar los artefactos del modelo ({e}). "
             "Ejecute primero el cuaderno para generar la carpeta 'artifacts/'.")
    st.stop()

THR = float(meta["umbral"])
BASE_RATE = float(meta["tasa_base_yes"])


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1,
                llamadas=tp + fp, pct_llamadas=(tp + fp) / len(y))


# ---------------------------------------------------------------- encabezado
st.title("📞 ¿A quién llamar? Priorización de clientes para depósitos a plazo")
st.markdown(
    "**Usuario:** jefe/a de campañas de telemarketing de un banco minorista.  \n"
    "**Decisión:** qué clientes incluir (y en qué orden) en la lista de llamadas de la "
    "próxima campaña de depósitos a plazo.  \n"
    f"**Modelo:** {meta['modelo_elegido']} entrenado sobre la muestra estratificada del 80 % "
    f"(semilla {meta['semilla']}), evaluado en un conjunto de prueba reservado de "
    f"{meta['n_test']:,} clientes. Fuente: *Bank Marketing*, UCI Machine Learning Repository "
    "(Moro, Cortez & Rita; banco portugués, mayo 2008 – noviembre 2010)."
)

tab1, tab2, tab3, tab4 = st.tabs(["1 · Resultados del modelo", "2 · Explorar segmentos",
                                  "3 · Evaluar clientes nuevos", "4 · Contexto y límites"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.subheader("Desempeño en el conjunto de prueba (datos no usados para entrenar ni ajustar)")
    st.caption("Mueva el umbral para ver el compromiso entre llamar a más clientes (más "
               "suscriptores captados) y la eficiencia de cada llamada. El umbral elegido en el "
               f"cuaderno ({THR:.3f}) se fijó con validación cruzada sobre entrenamiento.")
    c1, c2 = st.columns([1, 2])
    with c1:
        thr = st.slider("Umbral de probabilidad para llamar", 0.05, 0.95, THR, 0.01,
                        help="Se llama al cliente si P(suscribe) ≥ umbral.")
        costo = st.number_input("Costo por llamada (€)", 0.0, 100.0, 5.0, 0.5)
        ingreso = st.number_input("Margen por depósito captado (€)", 0.0, 5000.0, 60.0, 5.0)
    y = scores["y_true"].to_numpy(); p = scores["proba"].to_numpy()
    m = metrics_at(y, p, thr)
    with c2:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Recall 'sí' (suscriptores captados)", f"{m['recall']:.1%}",
                  help="% de los clientes que sí suscribieron que quedan en la lista.")
        k2.metric("Precisión 'sí'", f"{m['precision']:.1%}",
                  delta=f"{m['precision'] / BASE_RATE:.1f}× la tasa base",
                  help=f"Tasa de éxito por llamada. Sin modelo: {BASE_RATE:.1%}.")
        k3.metric("Clientes a llamar", f"{m['llamadas']:,}", f"{m['pct_llamadas']:.0%} de la cartera",
                  delta_color="off")
        k4.metric("ROC-AUC (no depende del umbral)", f"{meta['metricas_test']['roc_auc']:.3f}")
        benef = m["tp"] * ingreso - m["llamadas"] * costo
        benef_todos = int(y.sum()) * ingreso - len(y) * costo
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
        res = [(t, metrics_at(y, p, t)) for t in grid]
        t_opt, m_opt = max(res, key=lambda r: r[1]["tp"] * ingreso - r[1]["llamadas"] * costo)
        b_opt = m_opt["tp"] * ingreso - m_opt["llamadas"] * costo
        st.info(f"Con estos supuestos, llamar solo a la lista del modelo deja un resultado de "
                f"**{benef:,.0f} €** sobre los {len(y):,} clientes de prueba, frente a "
                f"**{benef_todos:,.0f} €** llamando a todos.  \n"
                f"Umbral que maximiza el resultado con estos supuestos: **{t_opt:.2f}** "
                f"(llamar al {m_opt['pct_llamadas']:.0%}, captar el {m_opt['recall']:.0%} de los "
                f"suscriptores, **{b_opt:,.0f} €**). Supuestos económicos ilustrativos, no provienen de los datos.")

    g1, g2 = st.columns(2)
    with g1:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Predice: no suscribe", "Predice: suscribe"],
                        y=["Real: no suscribe", "Real: suscribe"],
                        labels=dict(color="N° clientes"))
        fig.update_layout(title=f"Matriz de confusión (umbral {thr:.2f}) – N° de clientes",
                          height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    with g2:
        order = np.argsort(-p)
        cum = np.cumsum(y[order]) / y.sum()
        frac = np.arange(1, len(y) + 1) / len(y)
        step = max(1, len(y) // 400)
        fig = go.Figure()
        fig.add_scatter(x=frac[::step] * 100, y=cum[::step] * 100, name="Modelo",
                        line=dict(color="#1f77b4", width=3))
        fig.add_scatter(x=[0, 100], y=[0, 100], name="Llamar al azar",
                        line=dict(color="gray", dash="dash"))
        fig.add_vline(x=m["pct_llamadas"] * 100, line_color="#d62728",
                      annotation_text="umbral actual")
        fig.update_layout(title="Curva de ganancia acumulada",
                          xaxis_title="% de clientes llamados (ordenados por probabilidad)",
                          yaxis_title="% de suscriptores captados", height=380,
                          legend=dict(x=0.6, y=0.1))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Comparación de modelos en prueba** (línea base vs. alternativas; misma partición)")
    tabla = pd.DataFrame(meta["tabla_comparativa"])
    st.dataframe(tabla.style.format({c: "{:.3f}" for c in tabla.columns if c not in ("Modelo",)}),
                 hide_index=True, width="stretch")

    fig = px.bar(imp.head(12).iloc[::-1], x="importancia", y="variable", orientation="h",
                 error_x="desv", labels={"importancia": "Caída media de ROC-AUC al permutar",
                                         "variable": ""},
                 title="¿Qué variables usa el modelo? (importancia por permutación en prueba)")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Lectura: cuanto más cae el ROC-AUC al desordenar una variable, más depende el "
               "modelo de ella. Importancia ≠ causalidad.")

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.subheader("Tasa de suscripción por segmento (muestra de trabajo, 80 %)")
    f1, f2, f3 = st.columns(3)
    with f1:
        var = st.selectbox("Variable para segmentar", ["poutcome", "month", "job", "contact",
                                                        "education", "marital", "housing", "loan",
                                                        "edad (tramos)"],
                           format_func=lambda v: LABELS_ES.get(v, v))
    with f2:
        edad = st.slider("Rango de edad", 18, 95, (18, 95))
    with f3:
        contacto = st.multiselect("Tipo de contacto", CATEGORIES["contact"],
                                  default=CATEGORIES["contact"])
    d = sample[(sample.age.between(*edad)) & (sample.contact.isin(contacto))].copy()
    if d.empty:
        st.warning("No hay clientes con esos filtros. Amplíe el rango de edad o los tipos de contacto.")
    else:
        d["yes"] = (d.y == "yes").astype(int)
        if var == "edad (tramos)":
            d[var] = pd.cut(d.age, [17, 25, 35, 45, 60, 100],
                            labels=["18-25", "26-35", "36-45", "46-60", "61+"]).astype(str)
        g = d.groupby(var).agg(clientes=("yes", "size"), tasa=("yes", "mean")).reset_index()
        if var == "month":
            g[var] = pd.Categorical(g[var], CATEGORIES["month"], ordered=True)
            g = g.sort_values(var)
        else:
            g = g.sort_values("tasa", ascending=False)
        k1, k2, k3 = st.columns(3)
        k1.metric("Clientes en el filtro", f"{len(d):,}")
        k2.metric("Tasa de suscripción", f"{d.yes.mean():.1%}")
        k3.metric("Tasa global de la muestra", f"{BASE_RATE:.1%}")
        fig = px.bar(g, x=var, y="tasa", text=g["tasa"].map("{:.1%}".format),
                     hover_data={"clientes": True},
                     labels={var: LABELS_ES.get(var, var), "tasa": "Tasa de suscripción (%)"},
                     title=f"Tasa de suscripción por {LABELS_ES.get(var, var).lower()}")
        fig.add_hline(y=BASE_RATE, line_dash="dash", annotation_text="tasa global")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        fig2 = px.bar(g, x=var, y="clientes", labels={var: LABELS_ES.get(var, var),
                                                      "clientes": "N° de clientes"},
                      title="Tamaño de cada segmento (N° de clientes)")
        st.plotly_chart(fig2, width="stretch")
        st.caption("Segmentos con pocos clientes tienen tasas inestables: revise el tamaño antes "
                   "de concluir.")

    st.markdown("### Hallazgo principal")
    st.success(meta["hallazgo"])

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.subheader("Evaluar un cliente nuevo")
    st.caption("Ingrese los datos disponibles **antes** de llamar. La duración de la llamada no se "
               "pide porque no se conoce de antemano.")
    with st.form("form_cliente"):
        cols = st.columns(3)
        vals = {}
        defaults = dict(age=40, balance=1000, day=15, campaign=1, pdays=-1, previous=0)
        for i, c in enumerate(NUM_COLS):
            lo, hi = NUM_RANGES[c]
            vals[c] = cols[i % 3].number_input(LABELS_ES[c], value=None, step=1,
                                               placeholder=f"ej.: {defaults[c]}  (rango {lo} a {hi})")
        for i, c in enumerate(CAT_COLS):
            vals[c] = cols[i % 3].selectbox(LABELS_ES[c], CATEGORIES[c], index=None,
                                            placeholder="Seleccione…")
        enviado = st.form_submit_button("Calcular puntaje")
    if enviado:
        faltan = [LABELS_ES[c] for c, v in vals.items() if v is None]
        if faltan:
            st.error("Registro incompleto. Complete: " + "; ".join(faltan) + ".")
        else:
            rec = pd.DataFrame([vals])
            errs = validate_records(rec)
            if errs:
                st.error("Datos no válidos:\n\n- " + "\n- ".join(errs))
            else:
                prob = float(model.predict_proba(clean_records(rec))[0, 1])
                llamar = prob >= THR
                pct = float((scores["proba"] < prob).mean())
                c1, c2 = st.columns([1, 2])
                c1.metric("Puntaje de prioridad (0-100)", f"{prob * 100:.0f}",
                          f"mayor que el {pct:.0%} de los clientes de prueba", delta_color="off")
                if llamar:
                    c2.success(f"**Clase predicha: SUSCRIBE → incluir en la lista de llamadas** "
                               f"(puntaje ≥ umbral {THR * 100:.0f}).")
                else:
                    c2.warning(f"**Clase predicha: NO SUSCRIBE → baja prioridad** "
                               f"(puntaje < umbral {THR * 100:.0f}).")
                st.caption("El puntaje proviene de un modelo entrenado con clases balanceadas: sirve para "
                           "ordenar clientes y no es una probabilidad calibrada (no significa que "
                           f"{prob:.0%} de clientes como este suscriban).")

    st.divider()
    st.subheader("Evaluar varios clientes (CSV)")
    plantilla = sample[INPUT_COLS].head(5).to_csv(index=False).encode("utf-8")
    st.download_button("Descargar plantilla CSV", plantilla, "plantilla_clientes.csv", "text/csv")
    up = st.file_uploader("Cargar CSV con las columnas de la plantilla (separador , o ;)", type="csv")
    if up is not None:
        try:
            raw = up.getvalue().decode("utf-8-sig")
            sep = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
            new = pd.read_csv(io.StringIO(raw), sep=sep)
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo leer el archivo como CSV ({e}). Revise el formato.")
            new = None
        if new is not None:
            errs = validate_records(new)
            if errs:
                st.error("El archivo tiene problemas; corríjalos y vuelva a cargarlo:\n\n- "
                         + "\n- ".join(errs))
            else:
                X = clean_records(new)
                out = X.copy()
                out["puntaje_prioridad"] = (model.predict_proba(X)[:, 1] * 100).round(1)
                out["clase_predicha"] = np.where(out.puntaje_prioridad >= THR * 100, "suscribe", "no suscribe")
                out = out.sort_values("puntaje_prioridad", ascending=False)
                st.success(f"{len(out)} clientes evaluados; {int((out.clase_predicha == 'suscribe').sum())} "
                           "quedan en la lista de llamadas (ordenados por prioridad).")
                st.dataframe(out, width="stretch", hide_index=True)
                st.download_button("Descargar resultados", out.to_csv(index=False).encode("utf-8"),
                                   "clientes_priorizados.csv", "text/csv")

# ---------------------------------------------------------------- TAB 4
with tab4:
    st.subheader("Contexto, fuente y limitaciones")
    st.markdown(f"""
- **Fuente:** Moro, S., Rita, P. & Cortez, P. (2012). *Bank Marketing* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5K306 — 45 211 llamadas de un banco portugués (may-2008 a nov-2010);
  datos reales (no sintéticos).
- **Muestra de trabajo:** 80 % estratificado por la variable objetivo, semilla {meta['semilla']}
  ({meta['n_muestra']:,} registros); 70 % entrenamiento / 30 % prueba estratificado.
- **Criterio de éxito (fijado antes de modelar):** recall de la clase "sí" ≥ 0,60 con precisión ≥ 0,25
  en prueba, y ROC-AUC ≥ 0,75.
- **Resultado:** recall {meta['metricas_test']['recall']:.2f}, precisión {meta['metricas_test']['precision']:.2f},
  ROC-AUC {meta['metricas_test']['roc_auc']:.2f} → {meta['cumple']}.
- **Validación temporal** (entrenar con el período antiguo, evaluar con el reciente): ROC-AUC
  {meta['validacion_temporal']['ROC-AUC']:.2f}, recall {meta['validacion_temporal']['Recall (sí)']:.2f}. El desempeño en una
  campaña futura será menor que el de la partición aleatoria.

**Limitaciones**
1. Datos de 2008-2010 (crisis financiera) con deriva temporal: la tasa de suscripción pasa de 6 % a 26 % entre períodos.
   **Condición de uso:** revalidar y recalibrar el umbral con datos recientes (por ejemplo, un piloto) antes de aplicarlo.
2. Un solo banco y país: no necesariamente representa a otros clientes o mercados.
3. El mes del contacto pesa mucho y refleja en parte el contexto de cada período, no solo estacionalidad.
4. ~82 % de los clientes no tiene historial previo (`poutcome = unknown`), lo que limita la señal.
5. Se excluyeron `duration` y `campaign` (fuga de información): el desempeño es menor que el de estudios que las usan, pero es realista.
6. El recall en prueba (0,61) está cerca del umbral de 0,60 (IC 95 % bootstrap 0,585–0,637).
7. Los puntajes sirven para ordenar (no son probabilidades calibradas); los supuestos de costo/ingreso del panel 1 son ilustrativos.
8. No hay identificador de cliente: un mismo cliente podría aparecer en entrenamiento y prueba.
""")

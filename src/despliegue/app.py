"""
Despliegue, paso 2: servicio web del PMT con Streamlit.

Uso (desde la raíz del repositorio, después de entrenar_modelo.py):
    pip install streamlit
    streamlit run src/despliegue/app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELOS = Path("modelos")
st.set_page_config(page_title="PMT ENAHO – focalización", layout="wide")

EDUC = {1: "Sin nivel", 2: "Inicial", 3: "Primaria incompleta", 4: "Primaria completa", 5: "Secundaria incompleta",
        6: "Secundaria completa", 7: "Sup. no univ. incompleta", 8: "Sup. no univ. completa",
        9: "Sup. univ. incompleta", 10: "Sup. univ. completa", 11: "Maestría o doctorado", 12: "Básica especial"}
PAREDES = {"1": "Ladrillo o bloque de cemento", "2": "Piedra o sillar con cal o cemento", "3": "Adobe", "4": "Tapia",
           "5": "Quincha (caña con barro)", "6": "Piedra con barro", "7": "Madera", "8": "Triplay, calamina o estera", "9": "Otro"}
PISOS = {"1": "Parquet o madera pulida", "2": "Láminas asfálticas o vinílicos", "3": "Losetas o terrazos",
         "4": "Madera (entablados)", "5": "Cemento", "6": "Tierra", "7": "Otro"}
TECHOS = {"1": "Concreto armado", "2": "Madera", "3": "Tejas", "4": "Calamina o fibra de cemento",
          "5": "Caña o estera con barro", "6": "Triplay o estera", "7": "Paja u hojas de palmera", "8": "Otro"}


@st.cache_resource
def cargar():
    modelo = joblib.load(MODELOS / "modelo_pmt_2024.joblib")
    ficha = json.loads((MODELOS / "ficha_modelo.json").read_text(encoding="utf-8"))
    ref = pd.read_csv(MODELOS / "puntajes_referencia.csv")
    return modelo, ficha, ref


def corte_para(cobertura, ref):
    """Punto de corte que marca la proporción `cobertura` (ponderada) de hogares de referencia."""
    p, w = ref["puntaje"].values, ref["peso"].values
    orden = np.argsort(-p)
    acum = np.cumsum(w[orden]) / w.sum()
    return float(p[orden][min(np.searchsorted(acum, cobertura), len(p) - 1)])


modelo, ficha, ref = cargar()


def a_matriz(df):
    X = df.reindex(columns=ficha["variables_numericas"] + ficha["variables_categoricas"]).copy()
    for c in ficha["variables_categoricas"]:
        X[c] = X[c].astype(str).astype("category")
    return X


def puntuar(df):
    return modelo.predict_proba(a_matriz(df))[:, 1]


# ------------------------------------------------------------------ barra lateral: ficha y política
st.sidebar.header("Modelo en servicio")
st.sidebar.caption(ficha["nombre"])
st.sidebar.write(f"**Datos:** {ficha['datos']}")
st.sidebar.write(f"**Entrenado:** {ficha['fecha_entrenamiento']}")
mp = ficha["metricas_prueba"]
c1, c2 = st.sidebar.columns(2)
c1.metric("AUC prueba", mp["AUC"])
c2.metric("Exclusión", f"{mp['error_exclusion_%']} %")
st.sidebar.divider()
st.sidebar.header("Política del programa")
cobertura = st.sidebar.slider("Cobertura (% de hogares que atiende)", 5, 60,
                              int(round(100 * ficha["tasa_pobreza_hogares_entrenamiento"])), step=1) / 100
corte = corte_para(cobertura, ref)
st.sidebar.write(f"Punto de corte vigente: **{corte:.3f}**")
st.sidebar.caption("Por defecto, la cobertura es la tasa de pobreza de hogares de la ENAHO 2024.")

st.title("Focalización de hogares pobres con un PMT (ENAHO 2024)")
tab1, tab2, tab3 = st.tabs(["Evaluar un hogar", "Evaluar un padrón (CSV)", "Mantenimiento del modelo"])

# ------------------------------------------------------------------ 1. un hogar
with tab1:
    t = ficha["valores_tipicos"]
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Hogar")
        mieperho = st.number_input("Miembros del hogar", 1, 20, int(t["MIEPERHO"]))
        habit = st.number_input("Habitaciones", 1, 15, int(t["P104"]))
        menores14 = st.number_input("Menores de 14 años", 0, 12, 0)
        mayores65 = st.number_input("Mayores de 65 años", 0, 6, 0)
        region = st.selectbox("Región natural", ["Sierra", "Costa", "Selva", "Lima Metropolitana"])
        rural = st.checkbox("Área rural")
    with col2:
        st.subheader("Vivienda")
        paredes = st.selectbox("Paredes", list(PAREDES), format_func=PAREDES.get, index=0)
        pisos = st.selectbox("Pisos", list(PISOS), format_func=PISOS.get, index=4)
        techos = st.selectbox("Techo", list(TECHOS), format_func=TECHOS.get, index=0)
        agua = st.checkbox("Agua de red pública", True)
        desague = st.checkbox("Desagüe de red pública", True)
        luz = st.checkbox("Electricidad", True)
        cocina = st.radio("Combustible para cocinar", ["Gas o electricidad", "Leña o bosta", "Otro"])
    with col3:
        st.subheader("Educación y bienes")
        jefe_educ = st.selectbox("Educación del jefe", list(EDUC), format_func=EDUC.get, index=5)
        educ_max = st.selectbox("Máxima educación en el hogar", list(EDUC), format_func=EDUC.get, index=5)
        jefe_mujer = st.checkbox("Jefa de hogar mujer")
        celular = st.checkbox("Celular", True)
        internet = st.checkbox("Internet fijo")
        cable = st.checkbox("TV por cable")

    edad_trab = max(mieperho - menores14 - mayores65, 1)
    hogar = dict(t) | {
        "MIEPERHO": mieperho, "P104": habit, "PERSONAS_POR_HABITACION": mieperho / habit,
        "N_MENORES_14": menores14, "N_MENORES_6": min(menores14, int(t["N_MENORES_6"])), "N_MAYORES_65": mayores65,
        "RATIO_DEPENDENCIA": (menores14 + mayores65) / edad_trab, "JEFE_EDUC": jefe_educ, "EDUC_MAX_HOGAR": max(educ_max, jefe_educ),
        "AREA_RURAL": int(rural), "AGUA_RED_PUBLICA": int(agua), "DESAGUE_RED_PUBLICA": int(desague), "ELECTRICIDAD": int(luz),
        "COCINA_GAS_O_ELEC": int(cocina == "Gas o electricidad"), "COCINA_LENIA_BOSTA": int(cocina == "Leña o bosta"),
        "CELULAR": int(celular), "INTERNET": int(internet), "TV_CABLE": int(cable), "JEFE_MUJER": int(jefe_mujer),
        "JEFE_ANALFABETO": int(jefe_educ <= 2), "P102": paredes, "P103": pisos, "P103A": techos, "REGION_NATURAL": region}
    p = puntuar(pd.DataFrame([hogar]))[0]
    st.divider()
    a, b = st.columns([1, 2])
    a.metric("Puntaje de pobreza", f"{p:.3f}")
    if p >= corte:
        b.success(f"ELEGIBLE: el puntaje supera el corte de {corte:.3f} (cobertura {cobertura:.0%}).")
    else:
        b.info(f"NO ELEGIBLE con la cobertura actual: el corte es {corte:.3f}.")
    st.caption("El puntaje ordena hogares; no es una probabilidad calibrada (el modelo usa pesos de clase balanceados).")

# ------------------------------------------------------------------ 2. padrón
with tab2:
    st.write("Sube un CSV con las variables del modelo (por ejemplo `datos/ejemplo_padron.csv`).")
    archivo = st.file_uploader("Padrón de hogares", type="csv")
    if archivo is None and Path("datos/ejemplo_padron.csv").exists() and st.button("Usar el padrón de ejemplo (300 hogares)"):
        archivo = "datos/ejemplo_padron.csv"
    if archivo is not None:
        pad = pd.read_csv(archivo, dtype={c: str for c in ficha["variables_categoricas"]})
        faltan = [c for c in ficha["variables_numericas"] + ficha["variables_categoricas"] if c not in pad]
        if faltan:
            st.error(f"Faltan columnas: {', '.join(faltan)}")
        else:
            pad["PUNTAJE"] = puntuar(pad)
            pad["ELEGIBLE"] = pad["PUNTAJE"] >= corte
            pad = pad.sort_values("PUNTAJE", ascending=False)
            x, y, z = st.columns(3)
            x.metric("Hogares", len(pad))
            y.metric("Elegibles", int(pad["ELEGIBLE"].sum()))
            z.metric("% elegibles", f"{pad['ELEGIBLE'].mean():.1%}")
            st.bar_chart(pad.groupby("REGION_NATURAL")["ELEGIBLE"].mean().mul(100).rename("% elegibles"))
            cols = [c for c in ["ID_HOGAR", "UBIGEO", "REGION_NATURAL", "MIEPERHO", "PUNTAJE", "ELEGIBLE"] if c in pad]
            st.dataframe(pad[cols], width="stretch", hide_index=True)
            st.download_button("Descargar resultados", pad.to_csv(index=False).encode("utf-8"), "padron_puntuado.csv")

# ------------------------------------------------------------------ 3. mantenimiento
with tab3:
    st.subheader("Recalibrar el punto de corte con una nueva ENAHO")
    st.write("Un corte que no se actualiza envejece: en la serie 2004–2025 la exclusión sube 14,5 puntos "
             "a los cinco años y 30 a los diez. Con la tasa de pobreza de hogares del año más reciente se "
             "recalcula el corte sin reentrenar el modelo.")
    nueva = st.number_input("Tasa de pobreza de hogares del último año (%)", 5.0, 60.0,
                            100 * ficha["tasa_pobreza_hogares_entrenamiento"], step=0.1)
    st.write(f"Corte recalibrado: **{corte_para(nueva / 100, ref):.3f}** (actual: {corte:.3f})")
    st.subheader("Cuándo reentrenar")
    st.markdown("- Cada pocos años, o si el AUC con la última ENAHO cae más de 0,03.\n"
                "- Siempre que cambie una pregunta del cuestionario (como internet en 2023): armonizar antes.\n"
                "- Revisar la exclusión por subgrupo (urbano/rural, región, jefa mujer) en cada actualización.")
    st.json(ficha)

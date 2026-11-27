import re
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# 1. Configuración de página (vista panorámica para exposición)
st.set_page_config(
    page_title="Dictámenes Cognitivos de Riesgo Hipotecario",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Estilos CSS personalizados (Fondo claro + tipografía verde-negro de alto contraste)
st.markdown("""
    <style>
    .stApp {
        background-color: #F4F9F6;
        color: #062319;
    }
    h1, h2, h3, p, span, label {
        color: #062319 !important;
    }
    /* Subtítulo / Caption */
    div[data-testid="stCaptionContainer"] p {
        color: #14533D !important;
        font-size: 0.95rem !important;
    }
    /* Tarjetas KPI */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1.5px solid #10B981;
        box-shadow: 0 2px 6px rgba(6, 35, 25, 0.06);
        padding: 14px 18px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #0F4C38 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #062319 !important;
        font-weight: 800 !important;
        font-size: 1.85rem !important;
    }
    /* Selector desplegable */
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #062319 !important;
        border-color: #0F4C38 !important;
    }
    hr {
        border-color: #CBE3D6 !important;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Carga y procesamiento de datos con caché
@st.cache_data
def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    df = pd.read_csv(ruta_csv)
    df["nivel_riesgo"] = df["dictamen_cognitivo"].str.extract(r"Riesgo\s+([A-ZÁÉÍÓÚ]+)")
    df["organismo"] = (
        df["dictamen_cognitivo"]
        .str.extract(r"Organismo:\s*([^|]+)")[0]
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    mapa_org = {
        "Instituto de Vivienda de la Ciudad de México (INVI)": "INVI",
        "Comisión Nacional Bancaria y de Valores (CNBV)": "CNBV",
        "Instituto del Fondo Nacional de la Vivienda para los Trabajadores (INFONAVIT)": "INFONAVIT",
        "Fondo de la Vivienda del Instituto de Seguridad y Servicios Sociales de los Trabajadores del Estado (FOVISSSTE)": "FOVISSSTE",
        "Banco Nacional del Ejército, Fuerza Aérea y Armada, S.N.C. (Banjercito)": "Banjercito",
        "Comisión Nacional de Vivienda (CONAVI)": "CONAVI",
    }
    df["org_corto"] = df["organismo"].map(mapa_org).fillna(df["organismo"])
    df["dictamen_final"] = df["dictamen_cognitivo"].str.extract(r"Dictamen:\s*(.+)$")[0].str.strip()
    return df

@st.cache_data
def extraer_shap(df: pd.DataFrame) -> pd.DataFrame:
    shap_raw = df["dictamen_cognitivo"].str.extract(r"Factores SHAP determinantes:\s*(.+?)\.\s*Dictamen:")[0]
    registros = []
    for fila in shap_raw.dropna():
        for item in fila.split(";"):
            m = re.match(r"(.+?)\s*\(\+([\d.]+)\s*log-odds\)", item.strip())
            if m:
                registros.append((m.group(1).strip(), float(m.group(2))))
    return (
        pd.DataFrame(registros, columns=["factor", "log_odds"])
        .groupby("factor")
        .agg(casos=("log_odds", "count"), impacto_medio=("log_odds", "mean"))
        .query("casos >= 5")
        .sort_values("impacto_medio", ascending=True)
    )

# Ajusta la ruta si el CSV está dentro de otra subcarpeta
df = cargar_datos(r"C:\Users\fruti\OneDrive\Documentos\uni\OCTAVO SEMESTRE\PROBLEMA PROTOTÍPICO 8°\Torneo_Algoritmos_Hipotecario\dictamenes_cognitivos_alto_riesgo.csv")

# 3. Encabezado y filtro rápido opcional
col_titulo, col_filtro = st.columns([3, 1])
with col_titulo:
    st.markdown("## Impacto del Torneo HPC en Dictámenes Cognitivos de Riesgo")
    st.caption("Modelo ganador entrenado en paralelo (Speedup 2.74x) + Explicabilidad SHAP & NLP")

with col_filtro:
    opciones_org = ["Todos los organismos"] + sorted(df["org_corto"].unique().tolist())
    seleccion_org = st.selectbox("Filtrar vista por organismo:", opciones_org)

df_vista = df if seleccion_org == "Todos los organismos" else df[df["org_corto"] == seleccion_org]
df_shap = extraer_shap(df_vista)

# 4. Fila de 4 Tarjetas KPI
total_casos = len(df_vista)
criticos = int((df_vista["nivel_riesgo"] == "CRÍTICO").sum())
prob_media = df_vista["probabilidad_riesgo"].mean() * 100
conversion_uma = int(df_vista["dictamen_final"].str.contains("conversión de UMA", na=False).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Acreditados Filtrados", f"{total_casos}", "Cartera en peligro")
k2.metric("Riesgo Crítico", f"{criticos}", f"{(criticos/total_casos*100):.1f}% del subconjunto")
k3.metric("Probabilidad Media Impago", f"{prob_media:.1f}%", "Pico máx: 95.5%")
k4.metric("Conversión UMA → Pesos", f"{conversion_uma}", f"{(conversion_uma/total_casos*100):.1f}% elegibles")

st.markdown("---")

# 5. Gráficas principales lado a lado (Fondo blanco y letras verde-negro)
VERDE_NEGRO = "#062319"
VERDE_MEDIO = "#0F4C38"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": VERDE_MEDIO,
    "text.color": VERDE_NEGRO,
    "axes.labelcolor": VERDE_NEGRO,
    "xtick.color": VERDE_NEGRO,
    "ytick.color": VERDE_NEGRO,
})

g1, g2 = st.columns(2)

with g1:
    fig1, ax1 = plt.subplots(figsize=(7.2, 4.6))
    etiquetas_shap = [f"{idx}\n({int(row.casos)} casos)" for idx, row in df_shap.iterrows()]
    bars = ax1.barh(etiquetas_shap, df_shap["impacto_medio"], color="#059669", height=0.58)
    ax1.set_title("1. ¿Por qué entran en riesgo? (Impacto SHAP)", fontsize=12, fontweight="bold", pad=10, color=VERDE_NEGRO)
    ax1.set_xlabel("Empuje promedio hacia el impago (+log-odds)", fontweight="bold")
    ax1.set_xlim(0, 3.1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar in bars:
        w = bar.get_width()
        ax1.text(w + 0.06, bar.get_y() + bar.get_height()/2, f"+{w:.2f}",
                 va="center", fontweight="bold", color=VERDE_NEGRO, fontsize=10)

    plt.tight_layout()
    st.pyplot(fig1)

with g2:
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    tabla_org = pd.crosstab(df["org_corto"], df["nivel_riesgo"]).reindex(columns=["ALTO", "CRÍTICO"], fill_value=0)
    tabla_org["Total"] = tabla_org.sum(axis=1)
    tabla_org = tabla_org.sort_values("Total", ascending=True)

    ax2.barh(tabla_org.index, tabla_org["ALTO"], color="#F59E0B", label="Riesgo Alto (161)", height=0.58)
    ax2.barh(tabla_org.index, tabla_org["CRÍTICO"], left=tabla_org["ALTO"], color="#DC2626", label="Riesgo Crítico (53)", height=0.58)
    ax2.set_title("2. ¿Dónde actuar primero? (Dictámenes por Organismo)", fontsize=12, fontweight="bold", pad=10, color=VERDE_NEGRO)
    ax2.set_xlabel("Número de acreditados dictaminados", fontweight="bold")
    ax2.set_xlim(0, 102)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    legend = ax2.legend(frameon=False, loc="lower right")
    for text in legend.get_texts():
        text.set_color(VERDE_NEGRO)

    for i, (alto, crit, tot) in enumerate(zip(tabla_org["ALTO"], tabla_org["CRÍTICO"], tabla_org["Total"])):
        ax2.text(tot + 1.5, i, f"{tot} ({crit} crít.)",
                 va="center", fontweight="bold", color=VERDE_NEGRO, fontsize=10)

    plt.tight_layout()
    st.pyplot(fig2)
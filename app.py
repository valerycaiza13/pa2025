python
# app.py
# Streamlit app: Análisis de PerfScoreID (Compañía, Áreas, Individual)
# Autor: ChatGPT (para Valeria)
# Requisitos: streamlit, pandas, matplotlib, seaborn
# Ejecuta: streamlit run app.py

import io
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="People Analytics | PerfScoreID", layout="wide")

# -------------------------
# Utilidades
# -------------------------
@st.cache_data
def load_example_data() -> pd.DataFrame:
    """Crea un dataset de ejemplo similar al HRDataset v14 si el usuario no sube archivo."""
    rng = np.random.default_rng(42)
    departments = ["Sales", "IT", "HR", "Operations", "Finance", "Marketing"]
    positions = ["Analyst", "Senior Analyst", "Manager", "Director", "Coordinator"]
    managers = ["Smith", "Garcia", "Lee", "Khan", "Santos", "Taylor"]

    n = 300
    df = pd.DataFrame({
        "Employee_Name": [f"Employee {i+1}" for i in range(n)],
        "EmpID": np.arange(1001, 1001+n),
        "Department": rng.choice(departments, size=n),
        "Position": rng.choice(positions, size=n, p=[0.25,0.25,0.25,0.05,0.20]),
        "ManagerName": rng.choice(managers, size=n),
        # PerfScoreID biased by dept slightly
        "PerfScoreID": np.clip(
            rng.normal(loc=3.0, scale=0.8, size=n) + 
            pd.Series(np.where(np.isin(_, ["Sales","IT"]), 0.1, 0.0) for _ in []),  # dummy to keep shape
            1, 4
        ).round().astype(int),
        "Salary": rng.integers(24000, 75000, size=n),
        "DaysLateLast30": rng.integers(0, 6, size=n),
        "Engagement": np.clip(rng.normal(3.2, 0.7, size=n), 1, 5).round(1),
        "EmpSatisfaction": np.clip(rng.normal(3.3, 0.8, size=n), 1, 5).round(1),
    })
    # Fix PerfScoreID generation (above trick left artifacts), redo cleaner:
    df["PerfScoreID"] = np.clip(
        np.round(
            rng.normal(3.0, 0.8, size=n) +
            np.where(df["Department"].isin(["Sales","IT"]), 0.1, 0.0)
        ), 1, 4
    ).astype(int)
    return df

def ensure_required_columns(df: pd.DataFrame) -> list[str]:
    required = ["PerfScoreID", "Department"]
    missing = [c for c in required if c not in df.columns]
    return missing

def add_performance_group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["DesempenoGrupo"] = df["PerfScoreID"].apply(lambda x: "Bajo (1-2)" if x in [1,2] else "Alto (3-4)")
    return df

def barplot_counts(data: pd.DataFrame, x: str, y: str, hue: str, title: str, rotate_xticks: int = 0):
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = ["#d62828", "#2a9d8f"]  # rojo para bajo, verde para alto
    sns.barplot(data=data, x=x, y=y, hue=hue, palette=palette, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if rotate_xticks:
        plt.setp(ax.get_xticklabels(), rotation=rotate_xticks, ha="right")
    ax.legend(title=hue)
    fig.tight_layout()
    st.pyplot(fig)

def histogram_perf(df: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x="PerfScoreID", palette="viridis", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("PerfScoreID")
    ax.set_ylabel("Número de empleados")
    fig.tight_layout()
    st.pyplot(fig)

def kpi_cards(avg_score: float, high_share: float, n_employees: int):
    c1, c2, c3 = st.columns(3)
    c1.metric("Media PerfScoreID", f"{avg_score:.2f}")
    c2.metric("% Alto (3–4)", f"{high_share*100:.1f}%")
    c3.metric("Nº Empleados", f"{n_employees:,}")

def download_button_df(df: pd.DataFrame, label: str, fname: str):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label, data=csv, file_name=fname, mime="text/csv")

# -------------------------
# Sidebar
# -------------------------
st.sidebar.title("Datos")
uploaded = st.sidebar.file_uploader("Sube tu archivo (CSV/Excel)", type=["csv", "xlsx", "xls"])

if uploaded is None:
    st.sidebar.info("No subiste datos. Usando dataset de ejemplo.")
    df = load_example_data()
else:
    try:
        if uploaded.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
    except Exception as e:
        st.sidebar.error(f"Error al leer archivo: {e}")
        st.stop()

missing = ensure_required_columns(df)
if missing:
    st.error(f"Faltan columnas obligatorias: {missing}. Asegúrate de incluir al menos 'PerfScoreID' y 'Department'.")
    st.stop()

# Agregar grupo de desempeño
df = add_performance_group(df)

# Filtros globales
st.sidebar.divider()
st.sidebar.subheader("Filtros (opcionales)")
dept_options = ["(Todos)"] + sorted(df["Department"].dropna().astype(str).unique().tolist())
dept_sel = st.sidebar.selectbox("Departamento", dept_options)

name_filter = st.sidebar.text_input("Buscar por nombre (contiene)", value="").strip()
if "Employee_Name" in df.columns and name_filter:
    mask = df["Employee_Name"].astype(str).str.contains(name_filter, case=False, na=False)
    df = df.loc[mask]

if dept_sel != "(Todos)":
    df = df.loc[df["Department"].astype(str) == dept_sel]

# -------------------------
# Contenido principal (3 "hojas")
# -------------------------
st.title("Análisis de Desempeño — PerfScoreID")
st.caption("Vista multinivel: Compañía ➜ Áreas ➜ Individual")

tab_compania, tab_area, tab_individual = st.tabs(["🏢 Compañía", "🏬 Áreas", "🧑 Individual"])

# ====== Compañía ======
with tab_compania:
    st.subheader("Resumen a nivel compañía")
    avg_score = df["PerfScoreID"].mean()
    high_share = (df["PerfScoreID"] >= 3).mean()
    n_employees = len(df)

    kpi_cards(avg_score, high_share, n_employees)

    st.markdown("**Distribución de PerfScoreID (Compañía)**")
    histogram_perf(df, "Distribución general de PerfScoreID")

    st.markdown("**Comparativo Alto/Bajo por Departamento**")
    conteo = (
        df.groupby(["Department", "DesempenoGrupo"])
          .size()
          .reset_index(name="Cantidad")
          .sort_values(["Department", "DesempenoGrupo"])
    )
    barplot_counts(conteo, x="Department", y="Cantidad", hue="DesempenoGrupo",
                   title="Comparativo de desempeño por departamento", rotate_xticks=30)

    with st.expander("Ver tabla / Descargar"):
        st.dataframe(conteo, use_container_width=True)
        download_button_df(conteo, "⬇️ Descargar conteo por depto", "conteo_departamento.csv")

# ====== Áreas ======
with tab_area:
    st.subheader("Resultados por área / departamento")
    depts = sorted(df["Department"].dropna().astype(str).unique().tolist())
    dept = st.selectbox("Elige un departamento", depts, index=0 if depts else None)

    dfd = df.loc[df["Department"].astype(str) == dept].copy()
    if dfd.empty:
        st.warning("No hay datos para el departamento seleccionado.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Media PerfScoreID (Depto)", f"{dfd['PerfScoreID'].mean():.2f}")
        c2.metric("% Alto (3–4)", f"{(dfd['PerfScoreID'] >= 3).mean()*100:.1f}%")
        c3.metric("Nº Empleados (Depto)", f"{len(dfd):,}")

        st.markdown("**Alto vs. Bajo dentro del departamento**")
        conteo_d = (
            dfd.groupby(["Department", "DesempenoGrupo"])
               .size()
               .reset_index(name="Cantidad")
        )
        barplot_counts(conteo_d, x="DesempenoGrupo", y="Cantidad", hue="DesempenoGrupo",
                       title=f"Composición de desempeño — {dept}")

        # Tabla detallada por posición/manager
        st.markdown("**Detalle por Posición y Manager**")
        cols_present = [c for c in ["Position", "ManagerName"] if c in dfd.columns]
        if cols_present:
            detalle = (
                dfd.groupby(cols_present + ["DesempenoGrupo"])
                   .size()
                   .reset_index(name="Cantidad")
                   .sort_values(cols_present + ["DesempenoGrupo"])
            )
            st.dataframe(detalle, use_container_width=True)
            download_button_df(detalle, "⬇️ Descargar detalle", f"detalle_{dept}.csv")
        else:
            st.info("No se encontraron columnas 'Position' o 'ManagerName' para el detalle.")

# ====== Individual ======
with tab_individual:
    st.subheader("Exploración individual")
    # Filtros adicionales
    colf1, colf2, colf3 = st.columns(3)
    if "Position" in df.columns:
        pos_vals = ["(Todas)"] + sorted(df["Position"].dropna().astype(str).unique().tolist())
        pos_sel = colf1.selectbox("Posición", pos_vals)
    else:
        pos_sel = "(Todas)"

    if "ManagerName" in df.columns:
        man_vals = ["(Todos)"] + sorted(df["ManagerName"].dropna().astype(str).unique().tolist())
        man_sel = colf2.selectbox("Manager", man_vals)
    else:
        man_sel = "(Todos)"

    perf_sel = colf3.multiselect("Filtrar PerfScoreID", sorted(df["PerfScoreID"].dropna().unique().tolist()))

    dfi = df.copy()
    if pos_sel != "(Todas)" and "Position" in dfi.columns:
        dfi = dfi.loc[dfi["Position"].astype(str) == pos_sel]
    if man_sel != "(Todos)" and "ManagerName" in dfi.columns:
        dfi = dfi.loc[dfi["ManagerName"].astype(str) == man_sel]
    if len(perf_sel) > 0:
        dfi = dfi.loc[dfi["PerfScoreID"].isin(perf_sel)]

    # Tabla principal
    show_cols = [c for c in ["Employee_Name","EmpID","Department","Position","ManagerName","PerfScoreID","DesempenoGrupo","Salary","DaysLateLast30","Engagement","EmpSatisfaction"] if c in dfi.columns]
    if not show_cols:
        show_cols = dfi.columns.tolist()
    st.dataframe(dfi[show_cols].sort_values(by=["PerfScoreID","Employee_Name"] if "Employee_Name" in dfi.columns else ["PerfScoreID"]), use_container_width=True)

    download_button_df(dfi[show_cols], "⬇️ Descargar selección", "seleccion_individual.csv")

    # Mini-barras por empleado (opcional)
    st.markdown("**Conteo por grupo de desempeño (selección actual)**")
    conteo_i = (
        dfi.groupby(["DesempenoGrupo"])
           .size()
           .reset_index(name="Cantidad")
           .sort_values("DesempenoGrupo")
    )
    if not conteo_i.empty:
        barplot_counts(conteo_i, x="DesempenoGrupo", y="Cantidad", hue="DesempenoGrupo",
                       title="Alto vs. Bajo — selección actual")
    else:
        st.info("No hay datos para graficar en la selección actual.")

"""Dashboard de Streamlit para explorar datos agrícolas simulados de Colombia."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


N_MUESTRAS = 1000
ANIOS = (2020, 2025)
# Los cultivos y parámetros de cada departamento se usan como supuestos didácticos.
DEPARTAMENTOS = {
    "Antioquia": (22, 2200, ("Café", "Plátano", "Aguacate", "Maíz")),
    "Boyacá": (14, 950, ("Papa", "Maíz", "Fríjol")),
    "Caldas": (19, 2200, ("Café", "Plátano", "Aguacate")),
    "Cauca": (20, 1850, ("Café", "Papa", "Maíz", "Caña de azúcar")),
    "Cundinamarca": (16, 1100, ("Papa", "Maíz", "Fríjol", "Plátano")),
    "Huila": (23, 1450, ("Café", "Arroz", "Maíz", "Fríjol")),
    "Meta": (26, 2100, ("Arroz", "Maíz", "Yuca", "Plátano")),
    "Santander": (22, 1650, ("Café", "Cacao", "Yuca", "Caña de azúcar")),
    "Tolima": (24, 1500, ("Arroz", "Café", "Maíz", "Fríjol")),
    "Valle del Cauca": (24, 1400, ("Caña de azúcar", "Maíz", "Plátano", "Aguacate")),
}
RENDIMIENTOS_BASE = {
    "Aguacate": 10.0,
    "Arroz": 5.8,
    "Cacao": 0.8,
    "Café": 1.2,
    "Caña de azúcar": 75.0,
    "Fríjol": 1.5,
    "Maíz": 4.3,
    "Papa": 22.0,
    "Plátano": 12.0,
    "Yuca": 14.0,
}
ETIQUETAS = {
    "id": "ID",
    "departamento": "Departamento",
    "cultivo": "Cultivo",
    "anio": "Año",
    "area_ha": "Área (ha)",
    "rendimiento_t_ha": "Rendimiento (t/ha)",
    "produccion_t": "Producción (t)",
    "temperatura_c": "Temperatura media (°C)",
    "precipitacion_mm": "Precipitación anual (mm)",
    "sistema_riego": "Sistema de riego",
}
VARIABLES = (
    "area_ha", "rendimiento_t_ha", "produccion_t", "temperatura_c", "precipitacion_mm"
)
VERDE = "#19765E"
AZUL = "#24609A"


@st.cache_data(show_spinner=False)
def generar_datos(semilla: int) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    departamentos = rng.choice(list(DEPARTAMENTOS), size=N_MUESTRAS)
    anios = rng.integers(ANIOS[0], ANIOS[1] + 1, size=N_MUESTRAS)
    areas = rng.lognormal(mean=2.5, sigma=0.85, size=N_MUESTRAS).clip(0.5, 150).round(2)
    registros = []

    for identificador, (departamento, anio, area) in enumerate(
        zip(departamentos, anios, areas), start=1
    ):
        temperatura_base, lluvia_base, cultivos = DEPARTAMENTOS[departamento]
        cultivo = rng.choice(cultivos)
        temperatura = round(float(rng.normal(temperatura_base, 1.5)), 1)
        lluvia = round(float(np.clip(rng.normal(lluvia_base, 240), 300, 3500)), 1)
        riego = rng.choice(
            ["Secano", "Aspersión", "Goteo", "Gravedad"], p=[0.53, 0.18, 0.16, 0.13]
        )
        factor_riego = 1.0 if riego == "Secano" else 1.08
        variacion = rng.lognormal(mean=0, sigma=0.18)
        rendimiento = round(RENDIMIENTOS_BASE[cultivo] * factor_riego * variacion, 2)
        produccion = round(float(area) * rendimiento, 2)
        registros.append(
            (identificador, departamento, cultivo, int(anio), float(area),
             rendimiento, produccion, temperatura, lluvia, riego)
        )

    return pd.DataFrame(registros, columns=list(ETIQUETAS))


def formato_colombiano(valor: float, decimales: int = 0) -> str:
    return f"{valor:,.{decimales}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def mostrar_resumen(datos: pd.DataFrame, total: int) -> None:
    area = datos["area_ha"].sum()
    produccion = datos["produccion_t"].sum()
    tarjetas = st.columns(4)
    tarjetas[0].metric("Registros visibles", f"{formato_colombiano(len(datos))} de {formato_colombiano(total)}")
    tarjetas[1].metric("Área total (ha)", formato_colombiano(area, 1))
    tarjetas[2].metric("Producción total (t)", formato_colombiano(produccion, 1))
    tarjetas[3].metric("Rendimiento global (t/ha)", formato_colombiano(produccion / area, 2))
    st.caption("El rendimiento global se calcula dividiendo la producción total por el área total de la selección.")


def mostrar_produccion(datos: pd.DataFrame) -> None:
    izquierda, derecha = st.columns(2)
    with izquierda:
        st.subheader("Producción por cultivo o departamento")
        grupo = st.radio(
            "Agrupar por", ["cultivo", "departamento"], format_func=ETIQUETAS.get, horizontal=True
        )
        totales = datos.groupby(grupo, as_index=False)["produccion_t"].sum()
        barras = alt.Chart(totales).mark_bar(color=VERDE, cornerRadiusEnd=3).encode(
            y=alt.Y(f"{grupo}:N", title=None, sort="-x"),
            x=alt.X("produccion_t:Q", title="Producción total (t)"),
            tooltip=[alt.Tooltip(f"{grupo}:N", title=ETIQUETAS[grupo]),
                     alt.Tooltip("produccion_t:Q", title="Producción (t)", format=",.1f")],
        ).properties(height=330)
        st.altair_chart(barras, use_container_width=True)
    with derecha:
        st.subheader("Producción anual")
        por_anio = datos.groupby("anio", as_index=False)["produccion_t"].sum()
        linea = alt.Chart(por_anio).mark_line(color=AZUL, point=True).encode(
            x=alt.X("anio:O", title="Año", sort="ascending"),
            y=alt.Y("produccion_t:Q", title="Producción total (t)"),
            tooltip=[alt.Tooltip("anio:O", title="Año"),
                     alt.Tooltip("produccion_t:Q", title="Producción (t)", format=",.1f")],
        ).properties(height=330)
        st.altair_chart(linea, use_container_width=True)
        st.caption("La serie suma la producción de las observaciones simuladas de cada año.")


def mostrar_distribuciones(datos: pd.DataFrame) -> None:
    izquierda, derecha = st.columns(2)
    with izquierda:
        st.subheader("Distribución de una variable")
        variable = st.selectbox("Variable", VARIABLES, format_func=ETIQUETAS.get)
        histograma = alt.Chart(datos).mark_bar(color=VERDE).encode(
            x=alt.X(f"{variable}:Q", bin=alt.Bin(maxbins=25), title=ETIQUETAS[variable]),
            y=alt.Y("count():Q", title="Registros"),
            tooltip=[alt.Tooltip(f"{variable}:Q", bin=True, title=ETIQUETAS[variable]),
                     alt.Tooltip("count():Q", title="Registros")],
        ).properties(height=315)
        st.altair_chart(histograma, use_container_width=True)
    with derecha:
        st.subheader("Área y producción")
        dispersion = alt.Chart(datos).mark_circle(size=56, opacity=0.62).encode(
            x=alt.X("area_ha:Q", title=ETIQUETAS["area_ha"]),
            y=alt.Y("produccion_t:Q", title=ETIQUETAS["produccion_t"]),
            color=alt.Color("cultivo:N", title="Cultivo",
                            legend=alt.Legend(orient="bottom", columns=3)),
            tooltip=[
                alt.Tooltip(f"{campo}:{tipo}", title=ETIQUETAS[campo])
                for campo, tipo in [
                    ("cultivo", "N"), ("departamento", "N"), ("anio", "O"),
                    ("area_ha", "Q"), ("produccion_t", "Q")
                ]
            ],
        ).properties(height=285)
        st.altair_chart(dispersion, use_container_width=True)


def mostrar_estadisticas(datos: pd.DataFrame) -> None:
    st.subheader("Estadísticos descriptivos")
    numericas = datos[list(VARIABLES)].rename(columns=ETIQUETAS)
    resumen = numericas.describe().T.rename(columns={
        "count": "Registros", "mean": "Media", "std": "Desv. estándar", "min": "Mínimo",
        "25%": "Percentil 25", "50%": "Mediana", "75%": "Percentil 75", "max": "Máximo",
    })
    resumen["Registros"] = resumen["Registros"].astype(int)
    st.dataframe(resumen.round(2), width="stretch")

    st.subheader("Correlaciones de Pearson")
    correlaciones = (
        numericas.corr().rename_axis(index="variable_y", columns="variable_x")
        .stack(future_stack=True).dropna().rename("correlacion").reset_index()
    )
    if correlaciones.empty:
        st.info("La correlación requiere al menos dos registros y variables con variación.")
        return

    orden = list(numericas.columns)
    base = alt.Chart(correlaciones).encode(
        x=alt.X("variable_x:N", title=None, sort=orden, axis=alt.Axis(labelAngle=-23, labelLimit=220)),
        y=alt.Y("variable_y:N", title=None, sort=orden, axis=alt.Axis(labelLimit=220)),
        tooltip=[alt.Tooltip("variable_x:N", title="Variable X"),
                 alt.Tooltip("variable_y:N", title="Variable Y"),
                 alt.Tooltip("correlacion:Q", title="Correlación", format=".2f")],
    )
    celdas = base.mark_rect().encode(
        color=alt.Color("correlacion:Q", title="Pearson",
                        scale=alt.Scale(domain=[-1, 1], scheme="blueorange", reverse=True)),
    )
    valores = base.mark_text().encode(
        text=alt.Text("correlacion:Q", format=".2f"),
        color=alt.condition("abs(datum.correlacion) > 0.65", alt.value("white"), alt.value("#182431")),
    )
    st.altair_chart((celdas + valores).properties(height=300), use_container_width=True)
    st.caption("La producción se calcula multiplicando el área por el rendimiento. Esta fórmula influye en las correlaciones observadas.")


def mostrar_datos(datos: pd.DataFrame) -> None:
    st.subheader("Registros filtrados")
    nulos = datos.isna().sum().sum()
    duplicados = datos.duplicated().sum()
    st.caption(f"{formato_colombiano(len(datos))} filas · {datos.shape[1]} columnas · {nulos} valores faltantes · {duplicados} filas duplicadas")
    st.dataframe(datos.rename(columns=ETIQUETAS), hide_index=True, width="stretch")
    st.download_button(
        "Descargar selección en CSV", datos.to_csv(index=False).encode("utf-8-sig"),
        file_name="cultivos_colombia_filtrados.csv", mime="text/csv", on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="Cultivos de Colombia", page_icon="🌱", layout="wide")
    st.title("Cultivos de Colombia")
    st.caption("Análisis exploratorio · 1.000 registros sintéticos · 10 variables")
    st.info("Datos generados al azar para practicar análisis exploratorio. Las cifras y relaciones son simuladas.")

    with st.sidebar:
        st.header("Filtros")
        semilla = st.number_input("Semilla aleatoria", min_value=0, max_value=4294967295, value=42, step=1)
        st.caption("Cambia la semilla para generar otra muestra. La misma semilla reproduce los datos.")
        base = generar_datos(int(semilla))
        departamentos = st.multiselect("Departamento", sorted(base["departamento"].unique()))
        cultivos = st.multiselect("Cultivo", sorted(base["cultivo"].unique()))
        anio_inicio, anio_fin = st.slider("Rango de años", ANIOS[0], ANIOS[1], ANIOS)
        st.caption("Deja Departamento y Cultivo vacíos para incluir todas las categorías.")
        st.download_button(
            "Descargar base completa en CSV", base.to_csv(index=False).encode("utf-8-sig"),
            file_name="cultivos_colombia_1000.csv", mime="text/csv", on_click="ignore",
        )

    filtro = base["anio"].between(anio_inicio, anio_fin)
    if departamentos:
        filtro &= base["departamento"].isin(departamentos)
    if cultivos:
        filtro &= base["cultivo"].isin(cultivos)
    datos = base.loc[filtro]
    if datos.empty:
        st.warning("La selección no contiene registros. Amplía los filtros de departamento, cultivo o año.")
        return

    mostrar_resumen(datos, len(base))
    produccion, distribuciones, estadisticas, tabla = st.tabs(
        ["Producción", "Distribuciones", "Estadística", "Datos"]
    )
    with produccion:
        mostrar_produccion(datos)
    with distribuciones:
        mostrar_distribuciones(datos)
    with estadisticas:
        mostrar_estadisticas(datos)
    with tabla:
        mostrar_datos(datos)


if __name__ == "__main__":
    main()

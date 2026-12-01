"""Aplicación de Streamlit para preparar y explorar el esquema de experto.csv."""

from __future__ import annotations

import csv
import io
import math
import unicodedata

import pandas as pd
import plotly.express as px
import streamlit as st


ID = "id_estudiante"
COMENTARIO = "comentario_retro"
CATEGORIAS = {
    "facultad": ("Salud", "Ingeniería", "Matemáticas", "Humanidades"),
    "horario_estudio": ("Mañana", "Tarde", "Noche"),
    "participacion_clase": ("Nula", "Baja", "Media", "Alta"),
    "uso_tutorias": ("No", "Sí"),
}
NOTAS = ("nota_corte1", "nota_corte2", "nota_final")
NUMERICAS = (
    "asistencia_pct",
    "horas_biblioteca_virtual",
    "clics_material_extra",
    *NOTAS,
)
COLUMNAS = (
    ID, "facultad", "horario_estudio", "participacion_clase",
    *NUMERICAS[:3], "uso_tutorias", *NOTAS, COMENTARIO,
)
ETIQUETAS = dict(zip(COLUMNAS, (
    "ID del estudiante", "Facultad", "Horario de estudio", "Participación en clase",
    "Asistencia (%)", "Horas en biblioteca virtual", "Clics en material extra",
    "Uso de tutorías", "Nota del corte 1", "Nota del corte 2", "Nota final",
    "Comentario de retroalimentación",
)))
DIGITOS = dict(zip(
    "cero uno dos tres cuatro cinco seis siete ocho nueve".split(), range(10)
))
SIN_CAMBIOS = "Sin cambios"
MARCAR = "Solo detectar"
RECORTAR = "Ajustar al límite"
VACIAR = "Convertir en vacío"
QUITAR = "Eliminar filas"
ALCANCE = {
    "asistencia_pct": (0.0, 100.0),
    "horas_biblioteca_virtual": (0.0, None),
    "clics_material_extra": (0.0, None),
    **{nota: (0.0, 5.0) for nota in NOTAS},
}
COLORES = ["#147D72", "#5B57A2", "#BD621B", "#396692", "#AD3F62"]


def leer_csv(contenido: bytes) -> pd.DataFrame:
    if not contenido:
        raise ValueError("El archivo está vacío.")
    try:
        texto = contenido.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            texto = contenido.decode("cp1252")
        except UnicodeDecodeError as error:
            raise ValueError("Guarda el CSV en UTF-8 y vuelve a cargarlo.") from error

    primera_linea = next((linea for linea in texto.splitlines() if linea.strip()), "")
    separador = max((",", ";", "\t"), key=primera_linea.count)
    lector = csv.reader(io.StringIO(texto, newline=""), delimiter=separador, strict=True)
    try:
        cabecera = [campo.strip() for campo in next((fila for fila in lector if fila), [])]
        faltan = [columna for columna in COLUMNAS if columna not in cabecera]
        sobran = [columna or "(sin nombre)" for columna in cabecera if columna not in COLUMNAS]
        if faltan or sobran or len(cabecera) != len(set(cabecera)):
            detalles = []
            if faltan:
                detalles.append("Faltan " + ", ".join(faltan))
            if sobran:
                detalles.append("Columnas adicionales " + ", ".join(sobran))
            if len(cabecera) != len(set(cabecera)):
                detalles.append("Hay nombres de columnas repetidos")
            raise ValueError(". ".join(detalles) + ".")
        filas = []
        for fila in lector:
            if not fila:
                continue
            if len(fila) != len(cabecera):
                raise ValueError(
                    f"El registro que termina en la línea {lector.line_num} tiene "
                    f"{len(fila)} campos. Se esperaban {len(cabecera)}."
                )
            filas.append(fila)
    except csv.Error as error:
        raise ValueError(f"Revisa las comillas del CSV cerca de la línea {lector.line_num}.") from error
    if not filas:
        raise ValueError("El CSV contiene la cabecera y necesita al menos un registro.")
    return pd.DataFrame(filas, columns=cabecera, dtype="string").loc[:, list(COLUMNAS)]


def sin_acentos(texto: str) -> str:
    return "".join(
        letra for letra in unicodedata.normalize("NFKD", texto.casefold())
        if not unicodedata.combining(letra)
    )


def numero_en_palabras(texto: str) -> str:
    palabras = sin_acentos(texto).split()
    if len(palabras) == 1 and palabras[0] in DIGITOS:
        return str(DIGITOS[palabras[0]])
    if (
        len(palabras) >= 3
        and palabras[0] in DIGITOS
        and palabras[1] in {"punto", "coma"}
        and all(palabra in DIGITOS for palabra in palabras[2:])
    ):
        decimal = "".join(str(DIGITOS[palabra]) for palabra in palabras[2:])
        return f"{DIGITOS[palabras[0]]}.{decimal}"
    return texto


def preparar(original: pd.DataFrame, limpiar: bool, convertir_palabras: bool):
    datos = original.copy()
    vacios_originales = {}
    invalidos = {}
    notas_reconocidas = {}
    for columna in datos:
        serie = datos[columna]
        recortada = serie.str.strip()
        vacios = recortada.eq("") | recortada.str.casefold().isin(
            {"na", "n/a", "nan", "null", "none", "s/d", "sin dato"}
            if columna != COMENTARIO else set()
        )
        vacios_originales[columna] = int(vacios.sum())
        serie = (recortada if limpiar else serie).mask(vacios)
        if columna in NUMERICAS:
            tokens = serie.str.strip().str.replace(",", ".", regex=False)
            if convertir_palabras and columna in NOTAS:
                convertidos = tokens.map(numero_en_palabras, na_action="ignore")
                notas_reconocidas[columna] = int(tokens.fillna("").ne(convertidos.fillna("")).sum())
                tokens = convertidos
            if columna == "asistencia_pct":
                tokens = tokens.str.replace(r"\s*%$", "", regex=True)
            numero = pd.to_numeric(tokens, errors="coerce").astype("float64")
            numero = numero.where(numero.map(math.isfinite))
            invalidos[columna] = int((serie.notna() & numero.isna()).sum())
            serie = numero
        elif limpiar and columna in CATEGORIAS:
            equivalencias = {sin_acentos(valor): valor for valor in CATEGORIAS[columna]}
            serie = serie.map(
                lambda valor: equivalencias.get(sin_acentos(valor), valor),
                na_action="ignore",
            ).astype("string")
        datos[columna] = serie
    calidad = pd.DataFrame({
        "Vacíos en el CSV": pd.Series(vacios_originales),
        "Valores numéricos no interpretados": pd.Series(invalidos),
        "Notas en palabras recuperadas": pd.Series(notas_reconocidas),
    }).fillna(0).astype(int)
    return datos, calidad


def aplicar_limites(datos, limites, accion):
    filas_marcadas = pd.Series(False, index=datos.index)
    auditoria = []
    for columna, (inferior, superior) in limites.items():
        serie = datos[columna]
        fuera = pd.Series(False, index=datos.index)
        if inferior is not None:
            fuera |= serie.lt(inferior)
        if superior is not None:
            fuera |= serie.gt(superior)
        auditoria.append({
            "Columna": columna,
            "Límite inferior": inferior,
            "Límite superior": superior,
            "Valores detectados": int(fuera.sum()),
        })
        filas_marcadas |= fuera
        if accion == RECORTAR:
            datos[columna] = serie.clip(lower=inferior, upper=superior)
        elif accion == VACIAR:
            datos[columna] = serie.mask(fuera)
    eliminadas = int(filas_marcadas.sum()) if accion == QUITAR else 0
    if accion == QUITAR:
        datos = datos.loc[~filas_marcadas].copy()
    return datos, auditoria, eliminadas


def limites_estadisticos(datos, columnas, metodo, multiplicador, percentiles, manuales):
    limites = {}
    omitidas = []
    for columna in columnas:
        serie = datos[columna].dropna()
        if metodo == "Límites manuales":
            limites[columna] = manuales[columna]
        elif len(serie) < 4 or serie.nunique() < 2:
            omitidas.append(columna)
        elif metodo == "Percentiles":
            limites[columna] = tuple(serie.quantile([p / 100 for p in percentiles]))
        else:
            q1, q3 = serie.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                limites[columna] = (q1 - multiplicador * iqr, q3 + multiplicador * iqr)
            else:
                omitidas.append(columna)
    return limites, omitidas


def imputar(datos, configuracion):
    rellenos = {}
    sin_base = []
    for columna, (metodo, fijo) in configuracion.items():
        serie = datos[columna]
        faltantes = int(serie.isna().sum())
        if not faltantes:
            continue
        if metodo == "Valor fijo":
            valor = fijo
        elif serie.count() == 0:
            sin_base.append(columna)
            continue
        elif metodo == "Mediana":
            valor = serie.median()
        elif metodo == "Media":
            valor = serie.mean()
        else:
            valor = serie.mode().iloc[0]
        datos[columna] = serie.fillna(valor)
        rellenos[columna] = faltantes
    return rellenos, sin_base


def columnas_ui(label, opciones, default=None, **kwargs):
    return st.multiselect(label, opciones, default=default, format_func=ETIQUETAS.get, **kwargs)


def limites_ui(columnas, datos, predefinidos=False):
    limites = {}
    for columna in columnas:
        serie = datos[columna].dropna()
        bajo = float(serie.min()) if len(serie) else 0.0
        alto = float(serie.max()) if len(serie) else 1.0
        if predefinidos:
            bajo, alto = ALCANCE[columna]
        izq, der = st.columns(2)
        prefijo = f"lim_{predefinidos}_{columna}"
        inferior = izq.number_input(
            f"Mínimo · {ETIQUETAS[columna]}", value=bajo, step=0.1, key=prefijo + "_min"
        )
        superior = der.number_input(
            f"Máximo · {ETIQUETAS[columna]}", value=alto, step=0.1, key=prefijo + "_max"
        )
        if inferior is not None and superior is not None and inferior > superior:
            st.error(f"El mínimo de {ETIQUETAS[columna]} debe ser menor o igual al máximo.")
            st.stop()
        limites[columna] = (inferior, superior)
    return limites


def controles(datos):
    with st.expander("1 · Limpieza y columnas", expanded=True):
        a, b = st.columns(2)
        duplicados = a.selectbox(
            "Duplicados", (SIN_CAMBIOS, "Eliminar filas idénticas", "Conservar el primer registro por ID")
        )
        st.caption("La opción por ID conserva el primer registro en el orden del CSV y mantiene los registros cuyo ID está vacío.")
        elegidas = b.multiselect(
            "Columnas para el análisis y la descarga", COLUMNAS, default=COLUMNAS,
            format_func=ETIQUETAS.get, key="columnas_salida",
        )
        renombrar = columnas_ui("Columnas que quieres renombrar", elegidas, key="renombrar")
        nombres = {columna: columna for columna in elegidas}
        for columna in renombrar:
            nombres[columna] = st.text_input(
                f"Nombre de salida · {ETIQUETAS[columna]}", value=columna, key=f"nombre_{columna}"
            ).strip()
        if not elegidas:
            st.error("Selecciona al menos una columna para continuar.")
            st.stop()
        if "" in nombres.values() or len(set(nombres.values())) != len(nombres):
            st.error("Usa nombres de salida únicos y con al menos un carácter.")
            st.stop()

    numericas = [c for c in NUMERICAS if c in elegidas]
    categorias = [c for c in CATEGORIAS if c in elegidas]
    acciones = (MARCAR, RECORTAR, VACIAR, QUITAR)
    with st.expander("2 · Rangos válidos y valores atípicos"):
        st.caption(
            "Los rangos válidos aplican reglas del dato. Los límites estadísticos se estiman "
            "después de aplicar esas reglas, con los valores disponibles y antes de imputar."
        )
        st.markdown("**Rangos válidos**")
        cols_rango = columnas_ui("Columnas con rango válido", numericas, key="ranges")
        accion_rango = st.selectbox("Acción fuera del rango válido", acciones, key="accion_rango")
        rangos = limites_ui(cols_rango, datos, predefinidos=True)
        st.markdown("**Atípicos estadísticos o límites manuales**")
        metodo = st.selectbox("Método de detección", (SIN_CAMBIOS, "IQR", "Percentiles", "Límites manuales"))
        cols_atipicos, manuales = [], {}
        multiplicador, percentiles = 1.5, (1, 99)
        accion_atipicos = MARCAR
        if metodo != SIN_CAMBIOS:
            cols_atipicos = columnas_ui("Columnas para detectar atípicos", numericas, key="outliers")
            accion_atipicos = st.selectbox("Acción con los valores atípicos", acciones)
            if metodo == "IQR":
                multiplicador = st.number_input("Multiplicador del rango intercuartílico", min_value=0.1, value=1.5, step=0.1)
            elif metodo == "Percentiles":
                percentiles = st.slider("Percentiles inferior y superior", 0, 100, (1, 99))
                if percentiles[0] >= percentiles[1]:
                    st.error("El percentil inferior debe ser menor que el superior.")
                    st.stop()
            else:
                manuales = limites_ui(cols_atipicos, datos)

    imputaciones = {}
    with st.expander("3 · Imputación de faltantes"):
        st.caption("Selecciona únicamente las variables que quieras completar. Las notas, los identificadores y los comentarios se conservan sin imputación automática.")
        columnas = columnas_ui("Columnas para imputar", numericas + categorias)
        for columna in columnas:
            a, b = st.columns(2)
            opciones = ("Mediana", "Media", "Moda", "Valor fijo") if columna in NUMERICAS else ("Moda", "Valor fijo")
            metodo_imp = a.selectbox(f"Método · {ETIQUETAS[columna]}", opciones, key=f"imputar_{columna}")
            fijo = None
            if metodo_imp == "Valor fijo":
                if columna in NUMERICAS:
                    fijo = b.number_input(f"Valor fijo · {ETIQUETAS[columna]}", value=0.0, step=0.1, key=f"fijo_{columna}")
                    if not math.isfinite(fijo):
                        st.error("Ingresa un valor numérico finito.")
                        st.stop()
                else:
                    fijo = b.text_input(f"Valor fijo · {ETIQUETAS[columna]}", key=f"fijo_{columna}").strip()
                    if not fijo:
                        st.warning(f"Escribe un valor fijo para completar {ETIQUETAS[columna]}.")
                        continue
            imputaciones[columna] = (metodo_imp, fijo)

    resultado = datos.copy()
    if duplicados == "Eliminar filas idénticas":
        resultado = resultado.drop_duplicates().copy()
    elif duplicados == "Conservar el primer registro por ID":
        id_repetido = resultado[ID].notna() & resultado[ID].duplicated()
        resultado = resultado.loc[~id_repetido].copy()
    duplicadas_eliminadas = len(datos) - len(resultado)
    resultado, audit_rango, filas_rango = aplicar_limites(resultado, rangos, accion_rango)
    limites, omitidas = limites_estadisticos(
        resultado, cols_atipicos, metodo, multiplicador, percentiles, manuales
    )
    resultado, audit_atipicos, filas_atipicos = aplicar_limites(
        resultado, limites, accion_atipicos
    )
    rellenos, sin_base = imputar(resultado, imputaciones)
    for columna in set(imputaciones) & set(rangos):
        inferior, superior = rangos[columna]
        valores = resultado[columna]
        fuera = (inferior is not None and valores.lt(inferior).any()) or (
            superior is not None and valores.gt(superior).any()
        )
        if rellenos.get(columna, 0) and fuera:
            st.warning(f"Revisa el rango válido de {ETIQUETAS[columna]} en el resultado. La imputación se aplica después de los límites.")
    return (
        resultado.loc[:, elegidas], nombres, rellenos,
        (audit_rango, audit_atipicos, duplicadas_eliminadas, filas_rango, filas_atipicos, omitidas, sin_base),
    )


def mostrar_calidad(original, datos, salida, calidad, nombres, rellenos, auditoria):
    audit_rango, audit_atipicos, eliminadas, filas_rango, filas_atipicos, omitidas, sin_base = auditoria
    a, b, c, d = st.columns(4)
    a.metric("Filas del CSV", len(original))
    b.metric("Filas preparadas", len(salida), delta=len(salida) - len(original))
    c.metric("Vacíos en la salida", int(salida.isna().sum().sum()))
    d.metric("Celdas imputadas", sum(rellenos.values()))

    tabla = calidad.copy()
    tabla["Vacíos tras interpretar el CSV"] = datos.isna().sum()
    tabla["Imputados"] = pd.Series(rellenos, dtype="int64").reindex(tabla.index, fill_value=0)
    tabla["Vacíos finales"] = salida.isna().sum().reindex(tabla.index).astype("Int64")
    tabla["Incluida en la salida"] = tabla.index.isin(nombres)
    tabla.index.name = "Columna de entrada"
    st.subheader("Calidad por columna")
    st.dataframe(tabla)

    ids_repetidos = int((datos[ID].notna() & datos[ID].duplicated()).sum())
    st.caption(
        f"Filas idénticas tras interpretar el CSV: {int(datos.duplicated().sum())}. "
        f"Registros adicionales con ID repetido: {ids_repetidos}. "
        f"Filas eliminadas: {eliminadas} por duplicados, {filas_rango} por rango válido "
        f"y {filas_atipicos} por atípicos."
    )
    for titulo, registros in (("Rangos válidos", audit_rango), ("Límites para atípicos", audit_atipicos)):
        if registros:
            st.markdown(f"**{titulo}**")
            st.dataframe(pd.DataFrame(registros), hide_index=True)
    if omitidas:
        st.info("No se pudo estimar un límite estadístico para " + ", ".join(map(ETIQUETAS.get, omitidas)) + " por falta de datos o de variabilidad.")
    if sin_base:
        st.info("No hay valores de referencia para imputar " + ", ".join(map(ETIQUETAS.get, sin_base)) + ".")

    with st.expander("Ver datos y descargar el CSV preparado", expanded=True):
        vista = st.radio("Vista de la tabla", ("Preparado", "Original del CSV"), horizontal=True)
        st.dataframe(salida.rename(columns=nombres) if vista == "Preparado" else original, hide_index=True)
        st.download_button(
            "Descargar CSV preparado",
            data=salida.rename(columns=nombres).to_csv(index=False).encode("utf-8-sig"),
            file_name="experto_preparado.csv",
            mime="text/csv",
        )


def graficar(figura, clave):
    figura.update_layout(
        margin={"l": 24, "r": 22, "t": 36, "b": 25},
        legend_title_text="",
        hoverlabel={"namelength": -1},
    )
    st.plotly_chart(figura, key=clave, config={"displaylogo": False, "scrollZoom": False})


def explorar(antes, despues, etiquetas):
    numericas = [c for c in NUMERICAS if c in despues]
    categorias = [c for c in CATEGORIAS if c in despues]
    origen = st.radio("Datos a explorar", ("Preparados", "Antes de los ajustes"), horizontal=True)
    mostrar = despues if origen == "Preparados" else antes
    if origen == "Antes de los ajustes":
        st.caption("Los valores numéricos ya están interpretados. Esta vista precede a la deduplicación, los límites y la imputación.")
    if categorias:
        with st.expander("Filtros del análisis exploratorio"):
            columnas = columnas_ui("Filtrar por", categorias, key="filtros_eda")
            for columna in columnas:
                opciones = sorted(mostrar[columna].dropna().unique().tolist())
                valores = st.multiselect(f"Valores · {etiquetas[columna]}", opciones, key=f"filtro_{columna}")
                if valores:
                    mostrar = mostrar.loc[mostrar[columna].isin(valores)]
        st.caption(f"{len(mostrar)} registros en la vista exploratoria. Los filtros se aplican únicamente a esta vista.")
    if mostrar.empty:
        st.info("No hay registros en esta vista. Revisa los filtros o los ajustes aplicados.")
        return

    if numericas:
        st.subheader("Resumen numérico")
        resumen = mostrar[numericas].describe().T
        resumen = resumen.rename(
            columns={"count": "Datos válidos", "mean": "Media", "std": "Desv. estándar",
                     "min": "Mínimo", "50%": "Mediana", "max": "Máximo"},
            index=etiquetas,
        )
        st.dataframe(resumen.round(3))

    opciones = []
    if numericas:
        opciones.extend(("Histograma", "Diagramas de caja"))
    if len(numericas) > 1:
        opciones.extend(("Dispersión", "Mapa de correlaciones"))
    if categorias:
        opciones.append("Frecuencia por categoría")
    if not opciones:
        st.info("Incluye una columna numérica o categórica para habilitar los gráficos.")
        return

    izquierda, derecha = st.columns([1, 2])
    grafico = izquierda.selectbox("Visualización", opciones)
    if grafico == "Mapa de correlaciones":
        metodo = derecha.selectbox("Medida de correlación", ("Pearson", "Spearman"))
        corr = mostrar[numericas].corr(method=metodo.lower(), min_periods=3)
        corr = corr.rename(index=etiquetas, columns=etiquetas)
        figura = px.imshow(
            corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f",
            labels={"color": "Correlación"}, aspect="auto",
        )
        graficar(figura, "correlaciones")
        st.caption("Cada par requiere al menos tres valores compartidos y variación en ambas columnas.")
        return
    if grafico == "Frecuencia por categoría":
        columna = derecha.selectbox("Categoría", categorias, format_func=etiquetas.get)
        unidad = izquierda.selectbox("Mostrar como", ("Conteo", "Porcentaje"))
        frecuencia = mostrar[columna].value_counts(dropna=False)
        if unidad == "Porcentaje":
            frecuencia = frecuencia / len(mostrar) * 100
        tabla = pd.DataFrame({
            "Categoría": [str(v) if pd.notna(v) else "(Vacío)" for v in frecuencia.index],
            unidad: frecuencia.to_numpy(),
        })
        figura = px.bar(tabla, x="Categoría", y=unidad, color_discrete_sequence=COLORES, labels={"Categoría": etiquetas[columna]})
        graficar(figura, "frecuencia")
        return

    columna = derecha.selectbox(
        "Variable numérica" if grafico != "Dispersión" else "Eje X",
        numericas, format_func=etiquetas.get,
    )
    agrupacion = st.selectbox(
        "Agrupar por color", [None, *categorias],
        format_func=lambda c: etiquetas[c] if c else "Sin agrupación",
    )
    datos = mostrar.copy()
    if agrupacion:
        datos[agrupacion] = datos[agrupacion].fillna("(Vacío)")
    comunes = {"labels": etiquetas, "color_discrete_sequence": COLORES}
    if grafico == "Histograma":
        intervalos = st.slider("Número aproximado de intervalos", 5, 60, 20)
        figura = px.histogram(datos.dropna(subset=[columna]), x=columna, color=agrupacion, nbins=intervalos, barmode="overlay", opacity=0.72, **comunes)
    elif grafico == "Diagramas de caja":
        puntos = st.selectbox("Puntos visibles", ("Atípicos del gráfico", "Todos", "Ninguno"))
        figura = px.box(
            datos.dropna(subset=[columna]), x=agrupacion, y=columna, color=agrupacion,
            points={"Atípicos del gráfico": "outliers", "Todos": "all", "Ninguno": False}[puntos],
            **comunes,
        )
        st.caption("La caja usa la regla de 1,5 veces el rango intercuartílico de esta vista.")
    else:
        y = st.selectbox("Eje Y", [c for c in numericas if c != columna], format_func=etiquetas.get)
        figura = px.scatter(datos.dropna(subset=[columna, y]), x=columna, y=y, color=agrupacion, opacity=0.7, **comunes)
    graficar(figura, "eda_" + grafico)


def mostrar_tendencias(antes, despues, etiquetas):
    notas = [c for c in NOTAS if c in despues]
    if len(notas) < 2:
        st.info("Incluye al menos dos columnas de notas para comparar resultados por evaluación.")
        return
    st.caption("El eje muestra el orden de las evaluaciones. La nota final es un resultado acumulado de referencia.")
    vista = st.selectbox("Serie de datos", ("Preparados", "Antes de los ajustes", "Comparar ambos"))
    periodos = st.multiselect(
        "Evaluaciones", notas, default=notas, format_func=etiquetas.get, key="evaluaciones"
    )
    periodos = [c for c in notas if c in periodos]
    agregacion = st.selectbox("Indicador", ("Promedio", "Mediana"))
    categorias = [c for c in CATEGORIAS if c in despues]
    agrupar = st.selectbox(
        "Desglosar por", [None, *categorias],
        format_func=lambda c: etiquetas[c] if c else "Todos los registros",
    )
    comparables = st.checkbox("Usar solo registros con nota en todas las evaluaciones seleccionadas", value=True)
    if len(periodos) < 2:
        st.info("Selecciona al menos dos evaluaciones.")
        return
    fuentes = {
        "Antes de los ajustes": antes,
        "Preparados": despues,
    }
    fuentes = fuentes.items() if vista == "Comparar ambos" else [(vista, fuentes[vista])]
    filas = []
    for nombre, tabla in fuentes:
        if comparables:
            tabla = tabla.dropna(subset=periodos)
        grupos = tabla.groupby(agrupar, dropna=False, sort=True) if agrupar else [("Todos", tabla)]
        for grupo, datos in grupos:
            for periodo in periodos:
                valores = datos[periodo].dropna()
                if valores.empty:
                    continue
                filas.append({
                    "Evaluación": etiquetas[periodo],
                    agregacion: valores.mean() if agregacion == "Promedio" else valores.median(),
                    "Registros": len(valores),
                    "Grupo": str(grupo) if pd.notna(grupo) else "(Vacío)",
                    "Datos": nombre,
                })
    if not filas:
        st.info("No hay notas suficientes para los criterios elegidos.")
        return
    resumen = pd.DataFrame(filas)
    orden = [etiquetas[c] for c in periodos]
    resumen["Evaluación"] = pd.Categorical(resumen["Evaluación"], categories=orden, ordered=True)
    resumen = resumen.sort_values(["Datos", "Grupo", "Evaluación"])
    figura = px.line(
        resumen, x="Evaluación", y=agregacion, color="Grupo" if agrupar else "Datos",
        line_dash="Datos" if agrupar and vista == "Comparar ambos" else None,
        markers=True, hover_data=["Registros"], color_discrete_sequence=COLORES,
        category_orders={"Evaluación": orden},
    )
    graficar(figura, "tendencias")
    st.dataframe(resumen, hide_index=True)
    if vista == "Comparar ambos":
        st.caption("La opción de registros completos se calcula para cada versión. Consulta el conteo de registros para interpretar las diferencias.")


def main():
    st.set_page_config(page_title="Explorador académico", page_icon="📊", layout="wide")
    st.title("Explorador de datos académicos")
    st.write("Prepara un archivo con el esquema de `experto.csv` y revisa cómo cambian sus indicadores.")
    archivo = st.file_uploader(
        "Selecciona o arrastra un CSV", type=["csv"],
        help="Admite coma, punto y coma o tabulación como separador, y archivos en UTF-8 o Windows-1252.",
    )
    if archivo is None:
        with st.expander("Ver columnas requeridas"):
            st.dataframe(pd.DataFrame({"Columna": COLUMNAS, "Descripción": list(ETIQUETAS.values())}), hide_index=True)
        return
    try:
        original = leer_csv(archivo.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    st.caption(f"{archivo.name} · {len(original)} registros · {len(original.columns)} columnas")
    with st.sidebar:
        st.header("Preparación inicial")
        limpiar = st.checkbox("Limpiar espacios y unificar categorías conocidas", value=True)
        convertir = st.checkbox("Interpretar notas escritas en palabras", value=True)
        st.caption("Las celdas numéricas que no se pueden interpretar quedan vacías y se reportan en Calidad.")
    datos, calidad = preparar(original, limpiar, convertir)
    with st.container(border=True):
        st.subheader("Configurar el preprocesamiento")
        salida, nombres, rellenos, auditoria = controles(datos)

    etiquetas = {
        columna: nombre if nombre != columna else ETIQUETAS[columna]
        for columna, nombre in nombres.items()
    }
    if len(set(etiquetas.values())) != len(etiquetas):
        etiquetas = nombres
    antes = datos.loc[:, salida.columns]
    calidad_tab, eda_tab, tendencias_tab = st.tabs(["Calidad y descarga", "Análisis exploratorio", "Tendencias por corte"])
    with calidad_tab:
        mostrar_calidad(original, datos, salida, calidad, nombres, rellenos, auditoria)
    with eda_tab:
        explorar(antes, salida, etiquetas)
    with tendencias_tab:
        mostrar_tendencias(antes, salida, etiquetas)


if __name__ == "__main__":
    main()

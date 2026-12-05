"""Banco de pruebas de LM Studio · Mac Studio TECSINFO.

Consola central para medir el rendimiento real del motor de inferencia:
cuántas peticiones concurrentes aguanta, cuánta RAM consume y a qué velocidad
procesa el prompt y genera tokens. Habla **directamente** con la API de
LM Studio, sin proxies ni capas intermedias.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from modules import (
    amdgpu, assistant, charts, config as config_mod, coretemp, lmstudio, power,
    prompts, runner, storage,
)
from modules import bench_state
from modules.bench_state import (
    DONE, ERROR, REREAD, RUNNING, STATE, WARMUP, summarize,
)
from modules.sysmon import target_is_local

st.set_page_config(
    page_title="Banco de pruebas · LM Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

storage.init_db()

# Tope del deslizador de concurrencia. Con 4 modelos son 512 peticiones a la
# vez: cada una es un hilo con su propia conexión, así que a partir de cierto
# punto lo que se mide es tanto el cliente como el motor.
MAX_CONCURRENCIA = 128
AVISO_CONCURRENCIA = 100   # a partir de aquí se advierte del coste en el cliente


# ---------------------------------------------------------------------------
# Utilidades compartidas
# ---------------------------------------------------------------------------

@st.cache_data(ttl=45, show_spinner=False)
def cargar_modelos(base_url: str, api_key: str) -> list[dict]:
    """Catálogo de LM Studio, cacheado para no golpear la API en cada rerun."""
    return [m.__dict__ | {"is_chat": m.is_chat, "loaded": m.loaded}
            for m in lmstudio.list_models(base_url, api_key)]


def cfg() -> dict:
    return config_mod.load()


def etiqueta_modelo(info: dict) -> str:
    marca = "🟢" if info.get("loaded") else "⚪"
    ctx = f" · {info['max_context'] // 1024}k ctx" if info.get("max_context") else ""
    return f"{marca} {info['id']}{ctx}"


def kpi_fila(items: list[tuple[str, str, str | None]]) -> None:
    """Fila de indicadores. Cada uno: (etiqueta, valor, ayuda)."""
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        col.metric(label, value, help=help_text)


# --- Barra de consumo de la cabecera --------------------------------------

_CSS_CHIPS = """
<style>
.tecs-grid  {display:flex; gap:8px; justify-content:flex-end;
             flex-wrap:wrap; margin:-8px 0 2px 0;
             font-family:system-ui,-apple-system,"Segoe UI",sans-serif;}
.tecs-col   {display:flex; flex-direction:column; gap:3px; min-width:104px;}
.tecs-cab   {font-size:10px; letter-spacing:.06em; text-transform:uppercase;
             color:#898781; text-align:right; padding-right:10px;}
.tecs-chip  {display:flex; align-items:baseline; justify-content:flex-end;
             gap:4px; background:#171b26;
             border:1px solid rgba(255,255,255,.10); border-radius:999px;
             padding:2px 10px; font-size:12px; color:#c3c2b7;
             line-height:1.5; white-space:nowrap;}
.tecs-chip b {color:#fff; font-size:13px; font-variant-numeric:tabular-nums;}
.tecs-chip small {color:#898781; font-size:10px;}
.tecs-chip.off {color:#898781; justify-content:center;}
</style>
"""


def _chip(icono: str, valor: str | None, unidad: str) -> str:
    """Un indicador. Sin valor disponible, se dibuja un guion en vez de un cero:
    no medir y medir cero no son lo mismo.

    El icono dice **qué** se mide y la cabecera de la columna dice **dónde**,
    así que se repite por filas a propósito.
    """
    if valor is None:
        return f'<span class="tecs-chip">{icono} <b>—</b></span>'
    return (f'<span class="tecs-chip">{icono} <b>{valor}</b>'
            f'<small>{unidad}</small></span>')


def _columna(titulo: str, filas: list[tuple[str, str | None, str]]) -> str:
    chips = "".join(_chip(i, v, u) for i, v, u in filas)
    return f'<div class="tecs-col"><div class="tecs-cab">{titulo}</div>{chips}</div>'


@st.fragment(run_every=4.0)
def barra_consumo(c: dict) -> None:
    """Consumo y temperatura en vivo, discretos, arriba a la derecha.

    Se alimenta de la misma sonda que usan las pruebas (`power.LIVE`), así que
    no abre un segundo proceso en la Mac: solo lee la última muestra.
    """
    # `power_enabled` solo manda donde hay sensores que apagar. Fuera de macOS
    # la tira sigue sirviendo para memoria y CPU, que sí se miden.
    if c.get("objetivo") == "mac" and not c.get("power_enabled", True):
        return
    if not config_mod.meta_objetivo(c.get("objetivo"))["implementado"]:
        return
    power.LIVE.ensure(c)
    muestra = power.LIVE.fresca(antiguedad_max=20.0)
    modo, nota = power.LIVE.estado()

    if muestra is None:
        texto = {
            "no_disponible": f"⚡ sin medición · {nota[:70]}",
            "detenido": "⚡ iniciando sonda de consumo…",
        }.get(modo, "⚡ esperando primera lectura…")
        cuerpo = f'<span class="tecs-chip off">{texto}</span>'
    else:
        def num(v, fmt="{:,.0f}"):
            return fmt.format(v) if v is not None else None

        ram = (
            f"{muestra.ram_used_gb:,.0f}" if muestra.ram_used_gb is not None else None
        )
        unidad_ram = (
            f"GB de {muestra.ram_total_gb:,.0f}" if muestra.ram_total_gb else "GB"
        )
        if power.es_modo_local(modo):
            # Mismas tres columnas que en la Mac —GPU, CPU y sistema— porque
            # ahora hay tarjeta dedicada que medir. Lo que cambia es que aquí
            # la VRAM es una memoria aparte de la del sistema, así que ocupa
            # su propio indicador en lugar de sumarse a la RAM.
            vram = (
                f"{muestra.vram_used_gb:,.1f}"
                if muestra.vram_used_gb is not None else None
            )
            unidad_vram = (
                f"GB de {muestra.vram_total_gb:,.0f}"
                if muestra.vram_total_gb else "GB VRAM"
            )
            cuerpo = (
                _columna("GPU", [
                    ("⚡", num(muestra.gpu_w), "W"),
                    ("📊", num(muestra.gpu_usage_pct), "% uso"),
                    ("🎞️", vram, unidad_vram),
                ])
                + _columna("CPU", [
                    ("⚡", num(muestra.cpu_w, "{:,.1f}"), "W paquete"),
                    ("📊", num(muestra.cpu_usage_pct), "% uso"),
                    ("🌡️", num(muestra.cpu_temp_c), "°C media"),
                ])
                + _columna("Sistema", [
                    ("🔌", num(muestra.total_w), "W total"),
                    ("🧠", ram, unidad_ram),
                    ("🌡️", num(muestra.gpu_temp_c), "°C GPU"),
                ])
            )
            st.markdown(
                _CSS_CHIPS + f'<div class="tecs-grid">{cuerpo}</div>',
                unsafe_allow_html=True,
            )
            return
        # Tres columnas: GPU, CPU y sistema. Dentro de cada una, de arriba
        # abajo: consumo, uso y temperatura (en la del sistema, ventilador).
        cuerpo = (
            _columna("GPU", [
                ("⚡", num(muestra.gpu_w), "W"),
                ("📊", num(muestra.gpu_usage_pct), "% uso"),
                ("🌡️", num(muestra.gpu_temp_c), "°C"),
            ])
            + _columna("CPU", [
                ("⚡", num(muestra.cpu_w, "{:,.1f}"), "W"),
                ("📊", num(muestra.cpu_usage_pct), "% uso"),
                ("🌡️", num(muestra.cpu_temp_c), "°C"),
            ])
            + _columna("Sistema", [
                ("🔌", num(muestra.total_w), "W total"),
                ("🧠", ram, unidad_ram),
                ("🌀", num(muestra.fan_rpm), "rpm"),
            ])
        )

    st.markdown(
        _CSS_CHIPS + f'<div class="tecs-grid">{cuerpo}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------

def selector_objetivo(c: dict) -> dict:
    """Combo de destino: dónde se ejecuta la prueba.

    Cambiar de destino cambia el perfil entero —URL del motor, clave y modelo
    del asistente—, porque son máquinas distintas con catálogos distintos. Se
    bloquea durante una prueba: cambiar de máquina a mitad de una medición
    dejaría una corrida partida entre dos equipos.
    """
    claves = list(config_mod.OBJETIVOS)
    actual = c.get("objetivo", config_mod.OBJETIVO_POR_DEFECTO)
    elegido = st.selectbox(
        "Dónde se ejecuta la prueba",
        claves,
        index=claves.index(actual) if actual in claves else 0,
        format_func=lambda k: config_mod.OBJETIVOS[k]["etiqueta"],
        disabled=STATE.is_busy,
        help="Cada destino guarda su propia URL, su clave y su modelo de "
             "asistente. Cambiar aquí no toca la configuración de los otros.",
    )
    if elegido != actual:
        config_mod.save({"objetivo": elegido})
        # El catálogo de modelos es de la máquina anterior: si no se limpia,
        # el desplegable ofrecería modelos que en la nueva no existen.
        cargar_modelos.clear()
        st.rerun()   # no se vuelve de aquí; el perfil nuevo se lee al recargar
    return c


def barra_lateral() -> dict:
    c = cfg()
    with st.sidebar:
        st.title("📈 Banco de pruebas")
        st.caption("Rendimiento real del motor de inferencia")

        c = selector_objetivo(c)
        st.divider()

        st.markdown(f"**Motor**  \n`{c['base_url']}`")
        local = target_is_local(c["base_url"])
        modo_sonda, _ = power.LIVE.estado()
        meta = config_mod.meta_objetivo(c.get("objetivo"))

        if not meta["implementado"]:
            st.error(f"**{meta['etiqueta']}** todavía no está implementado.")
        elif c.get("objetivo") != "mac":
            if modo_sonda == "coretemp+adl":
                st.success(
                    "Midiendo en local con **psutil + Core Temp + ADL**: "
                    "memoria, CPU y GPU completas — vatios, uso, VRAM y "
                    "temperatura."
                )
            elif modo_sonda == "adl":
                st.warning(
                    "Midiendo GPU con **ADL** (vatios, uso, VRAM) pero **Core "
                    "Temp no está abierto**: faltarán los vatios y la "
                    "temperatura de la CPU."
                )
            elif modo_sonda == "coretemp":
                st.warning(
                    "Midiendo CPU con **Core Temp**, pero **sin telemetría de "
                    "GPU**: no se encontró GPU AMD por ADL."
                )
            elif modo_sonda == "psutil":
                st.warning(
                    "Midiendo en local con **psutil**: memoria, CPU y procesos "
                    "de LM Studio. Sin Core Temp ni GPU, esta corrida no "
                    "tendrá vatios ni temperatura."
                )
            else:
                st.info("Levantando la sonda local…")
        elif modo_sonda == "macmon":
            st.success("Midiendo con **macmon**: memoria, CPU, consumo y "
                       "temperatura salen de una sola lectura.")
        elif modo_sonda == "powermetrics":
            st.info("Midiendo con **powermetrics** (sin temperatura).")
        elif local:
            st.info("LM Studio corre en esta misma máquina · respaldo con psutil.")
        else:
            modo = "respaldo SSH activo" if c.get("remote_monitor_enabled") else "sin monitor"
            st.info(f"LM Studio es remoto · {modo}")

        if st.button("🔄 Refrescar modelos", width="stretch"):
            cargar_modelos.clear()
            st.rerun()

        try:
            modelos = cargar_modelos(c["base_url"], c["api_key"])
            chat = [m for m in modelos if m["is_chat"]]
            cargados = [m for m in chat if m["loaded"]]
            st.metric("Modelos aptos", len(chat), f"{len(cargados)} en memoria")
        except Exception as exc:
            st.error(f"Sin conexión con LM Studio: {exc}")

        st.divider()
        snap = STATE.snapshot()
        if STATE.is_busy:
            st.warning(f"Prueba en curso · {snap['completed']}/{snap['total']}")
        elif snap["status"] == DONE:
            st.success(f"Última corrida guardada: #{snap['saved_run_id']}")
        st.caption(
            "Los tiempos se miden en el cliente: TTFT bajo concurrencia "
            "incluye el tiempo de cola del motor."
        )
    return c


# ---------------------------------------------------------------------------
# Pestaña 1 · Prueba de carga
# ---------------------------------------------------------------------------

def formulario_prueba(c: dict) -> None:
    meta = config_mod.meta_objetivo(c.get("objetivo"))
    if not meta["implementado"]:
        st.warning(
            f"**{meta['etiqueta']}** todavía no está implementado, así que "
            f"desde aquí no se puede lanzar nada. {meta['resumen']}\n\n"
            f"Elige otro destino en el selector de la barra lateral."
        )
        return

    try:
        modelos = [m for m in cargar_modelos(c["base_url"], c["api_key"]) if m["is_chat"]]
    except Exception as exc:
        st.error(f"No se pudo leer el catálogo de modelos: {exc}")
        st.stop()

    if not modelos:
        st.warning("LM Studio no publica ningún modelo de chat.")
        st.stop()

    por_id = {m["id"]: m for m in modelos}
    ids_cargados = [m["id"] for m in modelos if m["loaded"]]

    st.subheader("1 · Qué modelos probar")
    seleccion = st.multiselect(
        "Modelos concurrentes (máximo 4)",
        options=list(por_id),
        default=ids_cargados[:1],
        format_func=lambda mid: etiqueta_modelo(por_id[mid]),
        help="🟢 ya está cargado en memoria · ⚪ LM Studio lo cargará al vuelo",
    )
    if len(seleccion) > 4:
        st.error("Máximo 4 modelos a la vez. Quita " f"{len(seleccion) - 4}.")
        seleccion = seleccion[:4]

    no_cargados = [m for m in seleccion if not por_id[m]["loaded"]]
    if no_cargados:
        st.info(
            "Estos modelos aún no están en memoria y LM Studio los cargará al "
            f"vuelo: {', '.join(charts.short(m, 40) for m in no_cargados)}. "
            "Con el warm-up activado ese tiempo no contamina la medición, pero "
            "sí ocupa RAM: varios modelos grandes a la vez pueden llenar la "
            "memoria unificada."
        )

    st.subheader("2 · Cuánta carga")
    en_windows = c.get("objetivo") == "windows"
    escalon = 0.0
    escalonada = False
    niveles: list[int] = []
    # La separación entre peticiones es cosa de Windows; la prueba escalonada
    # vale para los dos destinos. En la Mac cada nivel lanza todo a la vez.
    if en_windows:
        col_e, col_r = st.columns([1, 2])
        escalon = col_e.slider(
            "Separación entre peticiones (s)",
            runner.ESCALON_MIN_S, runner.ESCALON_MAX_S,
            min(max(float(c.get("default_stagger_s", 1.0)), runner.ESCALON_MIN_S),
                runner.ESCALON_MAX_S),
            step=0.5,
            help="Solo en Windows. Cada petición sale este tiempo después de la "
                 "anterior, en las dos fases. Con la Radeon, varias peticiones "
                 "llegando en el mismo instante colgaban LM Studio. Siguen "
                 "solapándose en el motor: no se espera a que termine la "
                 "anterior.",
        )
    else:
        col_r = st.container()

    escalonada = col_r.checkbox(
        "Prueba escalonada · repetir la medición subiendo la carga",
        value=bool(c.get("default_ramp", False)),
        help="Mide un nivel tras otro con las peticiones por modelo "
             "marcadas, guarda cada nivel como corrida propia y dibuja cómo "
             "evoluciona cada métrica según la carga.",
    )
    if escalonada:
        guardados = set(c.get("default_ramp_levels") or runner.NIVELES_ESCALONADA)
        cols = col_r.columns(len(runner.NIVELES_ESCALONADA))
        niveles = [
            n for n, col in zip(runner.NIVELES_ESCALONADA, cols)
            if col.checkbox(str(n), value=n in guardados, key=f"nivel_{n}")
        ]
        if not niveles:
            col_r.warning("Marca al menos un nivel.")

    col1, col2, col3 = st.columns(3)
    concurrencia = col1.slider(
        "Peticiones concurrentes por modelo", 1, MAX_CONCURRENCIA,
        min(int(c.get("default_concurrency", 3)), MAX_CONCURRENCIA),
        disabled=bool(niveles),
        help="Simula usuarios o agentes simultáneos golpeando el mismo modelo. "
             "Cada petición es un hilo con su propia conexión al motor. En la "
             "prueba escalonada no se usa: mandan los niveles marcados.",
    )
    max_tokens = col2.number_input(
        "Tokens a generar por petición", 32, 4096,
        int(c.get("default_max_tokens", 300)), step=32,
    )
    temperatura = col3.slider(
        "Temperatura", 0.0, 1.5, float(c.get("temperature", 0.7)), 0.05,
        help="Mantenla fija entre corridas: cambiarla altera cuánto texto genera "
             "cada modelo y las comparaciones dejan de ser justas.",
    )

    total = len(seleccion) * (max(niveles) if niveles else concurrencia)
    if niveles:
        peticiones = len(seleccion) * sum(niveles)
        cabecera = (
            f"Prueba escalonada: **{len(niveles)} niveles** "
            f"({', '.join(map(str, niveles))} por modelo) · **{peticiones} "
            f"peticiones** de hasta {max_tokens} tokens en la fase 1"
        )
        respiro = f"un respiro de {runner.PAUSA_ENTRE_NIVELES_S:g} s entre niveles"
        parallel = (
            "LM Studio solo atiende a la vez tantas como marque su ajuste "
            "*Parallel*; el resto espera en cola y eso sube el TTFT."
        )
        if escalon:
            lanzamiento = sum(max(len(seleccion) * n - 1, 0) for n in niveles) * escalon
            st.caption(
                f"{cabecera} · solo escalonar los lanzamientos ya lleva "
                f"~{lanzamiento / 60:,.0f} min, más la generación y {respiro}."
            )
            st.info(
                f"**Con {escalon:g} s de separación los niveles altos no llegan a "
                f"tener todas sus peticiones en vuelo a la vez.** Si una petición "
                f"tarda 30 s, las primeras terminan antes de que salga la número "
                f"{int(30 / escalon) + 1}. Por eso cada nivel guarda el **pico real "
                f"en vuelo** y la gráfica «Concurrencia alcanzada» lo compara con el "
                f"pedido. Recuerda también que {parallel}"
            )
        else:
            st.caption(
                f"{cabecera} · en cada nivel salen **todas a la vez**, con {respiro}."
            )
            st.info(
                f"Cada nivel guarda el **pico real en vuelo** y la gráfica "
                f"«Concurrencia alcanzada» lo compara con el pedido. Recuerda que "
                f"{parallel}"
            )
    elif escalon:
        st.caption(
            f"Se lanzarán **{total} peticiones escalonadas cada {escalon:g} s** "
            f"({len(seleccion)} modelo(s) × {concurrencia}) de hasta "
            f"{max_tokens} tokens cada una."
        )
    else:
        st.caption(
            f"Se lanzarán **{total} peticiones simultáneas** "
            f"({len(seleccion)} modelo(s) × {concurrencia}) de hasta "
            f"{max_tokens} tokens cada una."
        )
    if total >= AVISO_CONCURRENCIA:
        st.warning(
            f"**{total} peticiones a la vez son {total} hilos y {total} "
            f"conexiones abiertas desde esta máquina.** A partir de aquí una "
            f"parte del tiempo que midas puede ser del cliente y no del motor: "
            f"si los tokens/s agregados dejan de subir, comprueba que no sea "
            f"esta máquina la que se quedó corta antes que la Mac. "
            f"Para medir el techo del motor con menos ruido, corre la prueba "
            f"en la propia Mac."
        )

    st.subheader("3 · Qué se le pide al modelo")
    nombres = list(config_mod.PROMPT_PRESETS)
    preset = st.selectbox(
        "Perfil de prompt", nombres,
        index=nombres.index(c.get("default_prompt_name", nombres[1]))
        if c.get("default_prompt_name") in nombres else 1,
    )
    prompt = st.text_area(
        "Texto del prompt", value=config_mod.PROMPT_PRESETS[preset],
        height=140, key=f"prompt_{preset}",
    )

    variacion = st.radio(
        "¿Todas las sesiones mandan lo mismo?",
        ["identico", "aleatorio"],
        format_func=lambda v: (
            "Prompt idéntico para todos" if v == "identico"
            else "Cada sesión manda una variante distinta"
        ),
        index=1 if c.get("default_variation") == "aleatorio" else 0,
        horizontal=True,
        help="Mandar el mismo texto a todas las sesiones deja que LM Studio "
             "reutilice el prefijo ya procesado y devuelva un prompt processing "
             "artificialmente rápido. Variar el principio de cada prompt invalida "
             "ese caché y mide el caso real: agentes preguntando cosas distintas.",
    )
    if variacion == "aleatorio":
        with st.expander("Ver dos ejemplos de las variantes que se enviarán"):
            for texto in prompts.previsualizar(prompt, 2):
                st.code(texto[:420] + ("…" if len(texto) > 420 else ""),
                        language="text")
            st.caption(
                "Las piezas que cambian tienen longitudes parecidas, para que el "
                "número de tokens no varíe mucho entre sesiones y las velocidades "
                "sigan siendo comparables."
            )

    st.subheader("4 · Segunda fase: medir el procesamiento de entrada")
    releer = st.toggle(
        "Fase 2 · devolverle al modelo sus propias respuestas",
        value=bool(c.get("default_reread", False)),
        help="Al terminar de generar, cada respuesta se reenvía al mismo modelo "
             "pidiéndole un resumen de una línea. El prompt pasa a ser enorme y "
             "la salida mínima, así que el tiempo se va casi entero en digerir "
             "la entrada: eso es lo que aísla el prompt processing. Se recuerda "
             "por destino: en Windows arranca apagada.",
    )
    reread_max_tokens = 32
    if not releer:
        st.caption(
            "Fase 2 apagada: la prueba termina al acabar la generación y no se "
            "relee ninguna respuesta. El prompt processing quedará sin medir."
            + (
                " Es lo recomendado en Windows, donde LM Studio se cuelga al "
                "procesar dos prompts largos a la vez."
                if en_windows else ""
            )
        )
    if releer:
        reread_max_tokens = st.number_input(
            "Tokens máximos de la respuesta de relectura", 8, 256, 32, step=8,
            help="Cuanto más bajo, más limpia sale la medición de entrada. "
                 "Súbelo solo si el modelo corta antes de responder nada.",
        )
        st.caption(
            f"Se lanzarán hasta **{total} peticiones más** en una segunda tanda, "
            "con la misma concurrencia. La prueba durará bastante más."
        )
        if escalon:
            st.caption(
                f"Las relecturas también salen separadas {escalon:g} s, igual "
                f"que la fase 1."
            )
        if max_tokens < 300:
            st.warning(
                f"Con {max_tokens} tokens por respuesta, la fase 2 tendrá poco "
                "que leer y la medida de entrada saldrá ruidosa. Sube «Tokens a "
                "generar por petición» a 400 o más para que el prompt de la "
                "relectura sea de verdad grande."
            )

    st.subheader("5 · Lanzar")
    col_a, col_b = st.columns([3, 1])
    etiqueta = col_a.text_input(
        "Etiqueta de la corrida",
        value=(
            f"Escalonada {len(seleccion)}m · {preset.split(' · ')[0]}"
            if niveles else
            f"{len(seleccion)}m×{concurrencia} · {preset.split(' · ')[0]}"
        ),
        help="Te servirá para reconocerla en el histórico.",
    )
    warmup = col_b.checkbox(
        "Warm-up previo", value=bool(c.get("warmup", True)),
        help="Manda una petición de 1 token a cada modelo antes de medir, para "
             "descontar la carga de pesos desde disco.",
    )

    if st.button("🚀 Lanzar prueba", type="primary", width="stretch",
                 disabled=not seleccion or (escalonada and not niveles)):
        params = {
            "concurrency": concurrencia,
            "max_tokens": int(max_tokens),
            "temperature": float(temperatura),
            "prompt": prompt,
            "prompt_name": preset,
            "warmup": warmup,
            "prompt_variation": variacion,
            "reread": releer,
            "reread_max_tokens": int(reread_max_tokens),
            # La separación solo la aplica el runner con destino Windows; los
            # niveles de la prueba escalonada valen en los dos destinos.
            "stagger_s": float(escalon),
            "ramp_levels": niveles,
        }
        config_mod.save({
            "default_concurrency": concurrencia,
            "default_max_tokens": int(max_tokens),
            "default_prompt_name": preset,
            "temperature": float(temperatura),
            "warmup": warmup,
            "default_variation": variacion,
            "default_reread": releer,
            "default_ramp": bool(niveles),
            "default_ramp_levels": niveles or list(runner.NIVELES_ESCALONADA),
            **({"default_stagger_s": float(escalon)} if en_windows else {}),
        })
        try:
            runner.start_run(c, seleccion, params, etiqueta)
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.rerun()


def graficas_escalonada(puntos: list[dict], clave: str) -> None:
    """Tablero 2×2 con la evolución de una prueba escalonada según la carga."""
    sup_izq, sup_der = st.columns(2)
    with sup_izq:
        st.plotly_chart(charts.ramp_generation(puntos), width="stretch",
                        key=f"{clave}_gen")
    with sup_der:
        st.plotly_chart(charts.ramp_latency(puntos), width="stretch",
                        key=f"{clave}_ttft")
    inf_izq, inf_der = st.columns(2)
    with inf_izq:
        st.plotly_chart(charts.ramp_prefill(puntos), width="stretch",
                        key=f"{clave}_pp")
    with inf_der:
        st.plotly_chart(charts.ramp_concurrency(puntos), width="stretch",
                        key=f"{clave}_conc")

    df = pd.DataFrame(sorted(puntos, key=lambda p: p["concurrency"] or 0))
    columnas = {
        "concurrency": "Por modelo", "pico_activas": "Pico en vuelo",
        "ok_requests": "OK", "failed_requests": "Fallidas",
        "agg_tps": "tok/s agregado", "tps_per_user": "tok/s por usuario",
        "mean_ttft": "TTFT medio (s)", "p95_ttft": "TTFT p95 (s)",
        "prefill_tps": "Prefill agregado", "mean_prefill_tps": "Prefill por petición",
        "mj_per_token": "mJ/token", "status": "Estado", "id": "Corrida",
    }
    vista = df[[k for k in columnas if k in df.columns]].rename(columns=columnas)
    st.dataframe(
        vista.style.format({
            "tok/s agregado": "{:.1f}", "tok/s por usuario": "{:.1f}",
            "TTFT medio (s)": "{:.2f}", "TTFT p95 (s)": "{:.2f}",
            "Prefill agregado": "{:.0f}", "Prefill por petición": "{:.0f}",
            "mJ/token": "{:.0f}",
        }, na_rep="—"),
        width="stretch", hide_index=True,
    )


@st.fragment(run_every=1.0)
def vista_en_vivo() -> None:
    """Panel que se refresca solo mientras la prueba corre (requisitos 3 y 4)."""
    snap = STATE.snapshot()
    estado = snap["status"]

    serie_viva = snap.get("serie")
    if serie_viva:
        niveles = serie_viva["niveles"]
        hechos = len(serie_viva["puntos"])
        actual = serie_viva.get("nivel_actual")
        st.markdown(
            f"**Prueba escalonada** · nivel {min(hechos + 1, len(niveles))} de "
            f"{len(niveles)}"
            + (f" · **{actual} peticiones por modelo**" if actual else "")
        )
        st.progress(hechos / len(niveles), text=f"{hechos} / {len(niveles)} niveles medidos")
        if serie_viva["puntos"]:
            with st.expander("Evolución de los niveles ya medidos", expanded=hechos >= 2):
                graficas_escalonada(serie_viva["puntos"], f"vivo_{hechos}")

    if estado == WARMUP:
        st.info("🔥 Calentando modelos… se descuenta de la medición.")
    elif estado == RUNNING:
        st.success(
            f"▶️ Fase 1 · generación — {snap['active']} peticiones en vuelo"
        )
    elif estado == REREAD:
        st.info(
            f"📖 Fase 2 · relectura — el modelo está digiriendo sus propias "
            f"respuestas ({snap['active']} en vuelo). Aquí se mide el "
            f"procesamiento de entrada, no la generación."
        )

    hechas, total = snap["completed"], max(snap["total"], 1)
    st.progress(min(hechas / total, 1.0), text=f"{hechas} / {total} peticiones")

    serie = snap["tps_series"]
    ultimo = serie[-1] if serie else None
    monitor = STATE.monitor
    muestra = monitor.latest() if monitor else None
    tokens_totales = sum(snap["tokens"].values())

    kpi_fila([
        ("Tokens/s ahora (máquina)",
         f"{ultimo.total:,.0f}" if ultimo else "—",
         "Suma instantánea de todos los modelos."),
        ("Tokens generados", f"{tokens_totales:,}", None),
        ("RAM usada",
         f"{muestra.ram_used_gb:.1f} / {muestra.ram_total_gb:.0f} GB" if muestra else "n/d",
         monitor.note if monitor else None),
        ("Transcurrido", f"{STATE.elapsed():.0f} s", None),
    ])

    # Tablero 2×2. La RAM no tiene gráfica propia: se ve arriba como indicador
    # y en los chips de la cabecera, que ya la muestran en vivo.
    if serie:
        tiempos = [p.t for p in serie]
        salida = {m: [p.per_model.get(m, 0.0) for p in serie] for m in snap["models"]}
        entrada, _tot = bench_state.serie_entrada(
            snap.get("input_events", []), tiempos, snap["models"]
        )
        corte = snap.get("phase_switch_t")
        muestras = monitor.snapshot() if monitor else []

        sup_izq, sup_der = st.columns(2)
        with sup_izq:
            st.plotly_chart(
                charts.input_tps_lines(tiempos, entrada, height=300,
                                       phase_switch_t=corte),
                width="stretch", key=f"live_in_{len(serie)}",
            )
        with sup_der:
            st.plotly_chart(
                charts.tps_lines(tiempos, salida, height=300,
                                 title="Tokens generados por segundo · salida",
                                 phase_switch_t=corte),
                width="stretch", key=f"live_out_{len(serie)}",
            )

        inf_izq, inf_der = st.columns(2)
        tiempos_m = [s.t for s in muestras]
        with inf_izq:
            st.plotly_chart(
                charts.power_line(
                    tiempos_m, [s.power_total_w for s in muestras],
                    height=300, phase_switch_t=corte,
                ),
                width="stretch", key=f"live_w_{len(muestras)}",
            )
        with inf_der:
            # El chip que hace el trabajo no es el mismo en todas las máquinas:
            # en la Mac es la GPU, y en un PC sin tarjeta dedicada es la CPU.
            # Se elige por los datos que hay, no por el destino configurado.
            if any(s.gpu_temp_c is not None for s in muestras):
                serie_temp = [s.gpu_temp_c for s in muestras]
                componente = "GPU"
            else:
                serie_temp = [s.cpu_temp_c for s in muestras]
                componente = "CPU"
            st.plotly_chart(
                charts.gpu_temp_line(
                    tiempos_m, serie_temp, height=300, phase_switch_t=corte,
                    componente=componente,
                ),
                width="stretch", key=f"live_t_{len(muestras)}",
            )

    if monitor and monitor.mode == "no_disponible":
        st.caption(f"⚠️ RAM no monitorizada — {monitor.note}")

    with st.expander("Bitácora", expanded=False):
        for ts, msg in reversed(snap["log"][-40:]):
            st.text(f"{datetime.fromtimestamp(ts):%H:%M:%S}  {msg}")

    if st.button("⏹️ Cancelar prueba", key="cancelar"):
        runner.cancel_run()

    if not STATE.is_busy:
        st.rerun(scope="app")


def pestana_prueba(c: dict) -> None:
    st.header("Prueba de carga")
    if STATE.is_busy:
        vista_en_vivo()
        return

    snap = STATE.snapshot()
    serie = snap.get("serie")
    if snap["status"] in (DONE, ERROR, "cancelled") and serie:
        puntos = serie["puntos"]
        if snap["status"] == ERROR:
            st.error(f"La prueba escalonada terminó con error: {snap['error']}")
        elif snap["status"] == "cancelled":
            st.warning("La prueba escalonada se canceló.")
        else:
            st.success(f"Prueba escalonada **{snap['label']}** terminada.")
        st.caption(
            f"{len(puntos)} de {len(serie['niveles'])} niveles medidos, cada uno "
            f"guardado como corrida propia "
            f"({', '.join('#' + str(p['id']) for p in puntos) or 'ninguna'}). "
            f"La serie completa se puede volver a ver en **🗂️ Histórico**."
        )
        if puntos:
            graficas_escalonada(puntos, f"fin_{serie['uid']}")
        if st.button("Nueva prueba", type="primary"):
            STATE.reset()
            st.rerun()
        st.divider()
    elif snap["status"] in (DONE, ERROR, "cancelled") and snap["results"]:
        # El resumen lo calcula el runner: es el único que sabe cuánto duró
        # cada fase por separado. Aquí solo se pinta.
        resumen = snap["resumen"] or summarize(snap, STATE.elapsed())
        if snap["status"] == ERROR:
            st.error(f"La prueba terminó con error: {snap['error']}")
        else:
            st.success(
                f"Prueba **{snap['label']}** terminada · guardada como "
                f"corrida **#{snap['saved_run_id']}**"
            )
        kpi_fila([
            ("Tokens/s agregados", f"{resumen['agg_tps']:,.1f}",
             "Caudal de la máquina: tokens generados ÷ duración de la fase."),
            ("Suma tokens/s por sesión", f"{resumen['sum_session_tps']:,.1f}",
             "Lo que percibieron los usuarios simulados, sumado."),
            (f"Tokens/s por usuario ({resumen['users']})",
             f"{resumen['tps_per_user']:,.1f}",
             "La suma anterior repartida entre las sesiones lanzadas. Es lo que "
             "experimenta una persona cuando hay N usuarios a la vez, e incluye "
             "en el promedio las peticiones que fallaron."),
            ("Tokens generados", f"{resumen['total_completion_tokens']:,}", None),
        ])

        if resumen.get("reread_enabled"):
            st.markdown("**Fase 2 · procesamiento de entrada**")
            kpi_fila([
                ("Prompt processing", f"{resumen['prefill_tps']:,.0f} tok/s",
                 "Tokens de entrada digeridos ÷ duración de la fase 2."),
                ("Generación (fase 1)", f"{resumen['agg_tps']:,.0f} tok/s",
                 "El mismo caudal de arriba, para comparar de un vistazo."),
                ("Tokens de entrada leídos",
                 f"{resumen['reread_prompt_tokens']:,}",
                 f"Frente a {resumen['total_prompt_tokens']:,} de la fase 1."),
                ("Espera media fase 2",
                 f"{resumen['reread_mean_ttft']:,.2f} s",
                 "TTFT con el prompt ya grande: casi todo es tiempo de "
                 "procesar la entrada."),
            ])
            if resumen["prefill_tps"] and resumen["agg_tps"]:
                ratio = resumen["prefill_tps"] / resumen["agg_tps"]
                st.caption(
                    f"La máquina digiere entrada **{ratio:,.1f}× más rápido** de "
                    f"lo que genera salida. Es lo esperado: leer se paraleliza, "
                    f"escribir va token a token."
                )
        else:
            kpi_fila([
                ("Tokens de prompt (fase 1)",
                 f"{resumen['total_prompt_tokens']:,}",
                 "Con prompts cortos esta cifra da poco margen para estimar la "
                 "velocidad de entrada. Activa la fase 2 para medirla de verdad."),
                ("TTFT medio", f"{resumen['mean_ttft']:,.2f} s", None),
                ("Peticiones", f"{resumen['ok']}/{resumen['requests']}",
                 f"{resumen['errores']} fallidas"),
                ("Duración", f"{resumen['gen_wall_seconds']:,.1f} s", None),
            ])

        if resumen.get("reasoning_tokens"):
            st.markdown("**Razonamiento**")
            kpi_fila([
                ("Tokens de razonamiento", f"{resumen['reasoning_tokens']:,}",
                 "Parte de los tokens generados que el modelo gastó pensando "
                 "antes de responder. Ya están incluidos en el caudal: no se "
                 "descuentan de ninguna velocidad."),
                ("Del total generado",
                 f"{resumen['reasoning_share'] * 100:,.0f} %",
                 f"El resto, {resumen['answer_tokens']:,} tokens, llegó a la "
                 f"respuesta visible."),
                ("Caudal dedicado a pensar",
                 f"{resumen['reasoning_tps']:,.0f} tok/s",
                 "Cuánto del caudal agregado se fue en razonamiento."),
                ("Tokens de respuesta", f"{resumen['answer_tokens']:,}", None),
            ])
            if resumen["reasoning_share"] > 0.9:
                st.warning(
                    "Prácticamente todo lo generado fue razonamiento: el modelo "
                    "se quedó sin presupuesto antes de escribir la respuesta. "
                    "La medición de velocidad sigue siendo válida, pero si "
                    "quieres respuestas de verdad sube «Tokens a generar»."
                )
            if resumen.get("reasoning_estimated"):
                st.caption(
                    "⚠️ LM Studio no informó `reasoning_tokens` en alguna "
                    "petición; ahí la cifra se estimó contando fragmentos."
                )

        guardada = storage.get_run(snap["saved_run_id"]) if snap["saved_run_id"] else None
        fila = guardada["run"] if guardada else {}
        if fila.get("power_avg_w"):
            st.markdown("**Consumo eléctrico**")
            # El chip que se calienta no es el mismo en todas las máquinas, y
            # un «0 °C de GPU» donde no hay GPU sería una cifra inventada.
            if fila.get("gpu_temp_peak_c"):
                kpi_temp = (
                    "Temperatura GPU", f"{fila['gpu_temp_peak_c']:,.0f} °C",
                    f"Pico. Media: {fila.get('gpu_temp_avg_c') or 0:,.0f} °C · "
                    f"CPU pico: {fila.get('cpu_temp_peak_c') or 0:,.0f} °C · "
                    f"ventiladores: {fila.get('fan_peak_rpm') or 0:,.0f} rpm",
                )
            elif fila.get("cpu_temp_peak_c"):
                kpi_temp = (
                    "Temperatura CPU", f"{fila['cpu_temp_peak_c']:,.0f} °C",
                    f"Pico de la media entre núcleos. Media de la corrida: "
                    f"{fila.get('cpu_temp_avg_c') or 0:,.0f} °C. Esta máquina "
                    f"no tiene GPU dedicada que medir.",
                )
            else:
                kpi_temp = ("Temperatura", "—",
                            "No se midió temperatura en esta corrida.")

            potencia_ayuda = f"Pico: {fila.get('power_peak_w') or 0:,.0f} W"
            if fila.get("power_gpu_avg_w"):
                potencia_ayuda += (
                    f" · GPU media: {fila['power_gpu_avg_w']:,.0f} W"
                )
            elif "coretemp" in (fila.get("power_source") or ""):
                potencia_ayuda += " · solo paquete de CPU, sin GPU"

            kpi_fila([
                ("Potencia media", f"{fila['power_avg_w']:,.0f} W",
                 potencia_ayuda),
                ("Energía consumida", f"{(fila.get('energy_j') or 0) / 3600:,.2f} Wh",
                 f"{fila.get('energy_j') or 0:,.0f} julios integrados a lo largo "
                 f"de la prueba."),
                ("Energía por token",
                 f"{fila.get('mj_per_token') or 0:,.0f} mJ",
                 "Milijulios por token generado. Es la métrica de eficiencia: "
                 "dos modelos igual de rápidos pueden gastar muy distinto."),
                kpi_temp,
            ])
            if len(snap["models"]) > 1:
                st.caption(
                    "⚠️ Con varios modelos a la vez, la energía por token es del "
                    "conjunto, no de cada modelo: el consumo no se puede repartir "
                    "entre procesos. Para comparar eficiencia entre modelos, "
                    "lánzalos de uno en uno."
                )

        st.caption("Abre **📊 Dashboard** para las curvas y el detalle por petición.")
        if st.button("Nueva prueba", type="primary"):
            STATE.reset()
            st.rerun()
        st.divider()

    formulario_prueba(c)


# ---------------------------------------------------------------------------
# Pestaña 2 · Dashboard
# ---------------------------------------------------------------------------

def pestana_dashboard() -> None:
    st.header("Dashboard")
    corridas = storage.list_runs()
    if not corridas:
        st.info("Todavía no hay corridas guardadas. Lanza una prueba primero.")
        return

    opciones = {
        f"#{r['id']} · {r['started_at']} · {r['label'] or 'sin etiqueta'}": r["id"]
        for r in corridas
    }
    elegida = st.selectbox("Corrida", list(opciones))
    data = storage.get_run(opciones[elegida])
    if data is None:
        st.error("No se encontró la corrida.")
        return

    run = data["run"]
    try:
        modelos = json.loads(run.get("models_json") or "[]")
    except json.JSONDecodeError:
        modelos = []

    usuarios = run.get("users") or run["total_requests"] or 1
    tps_usuario = run.get("tps_per_user")
    if tps_usuario is None:  # corridas guardadas antes de la v2
        tps_usuario = (run["sum_session_tps"] or 0) / usuarios

    kpi_fila([
        ("Tokens/s agregados", f"{run['agg_tps'] or 0:,.1f}",
         "Caudal real: tokens generados ÷ duración de la fase de generación."),
        ("Suma tokens/s por sesión", f"{run['sum_session_tps'] or 0:,.1f}",
         "Suma de la velocidad que percibió cada petición."),
        (f"Tokens/s por usuario ({usuarios})", f"{tps_usuario:,.1f}",
         "La suma repartida entre las sesiones lanzadas: lo que experimenta "
         "una persona con esa concurrencia."),
        ("TTFT medio", f"{run['mean_ttft'] or 0:,.2f} s",
         f"p95: {run['p95_ttft'] or 0:.2f} s · incluye cola bajo concurrencia"),
    ])
    kpi_fila([
        ("Tokens de prompt", f"{run['prompt_tokens'] or 0:,}",
         "Entrada de la fase de generación."),
        ("Tokens generados", f"{run['completion_tokens'] or 0:,}", None),
        ("Peticiones", f"{run['ok_requests']}/{run['total_requests']}",
         f"{run['failed_requests']} fallidas"),
        ("Pico de RAM",
         f"{run['ram_peak_gb'] or 0:,.1f} / {run['ram_total_gb'] or 0:,.0f} GB"
         if run["ram_total_gb"] else "n/d",
         f"En reposo al empezar: {run['ram_baseline_gb'] or 0:.1f} GB"),
    ])

    # Una corrida cancelada se guarda igual, con lo que llevaba hecho. Sin
    # avisar, sus gráficas vacías parecen un fallo de la máquina en vez de una
    # prueba que se interrumpió a mano.
    canceladas = sum(
        1 for r in data["requests"] if (r.get("error") or "") == "cancelada"
    )
    if canceladas or run.get("status") == "cancelled":
        # No se detalla cuántas dicen literalmente «cancelada»: al cortar, unas
        # se abortan limpiamente y otras mueren con la conexión rota, y el
        # reparto entre ambas no dice nada útil. Lo que importa es cuántas se
        # quedaron sin terminar.
        fallidas = run.get("failed_requests") or 0
        totales = run.get("total_requests") or 0
        # El total de la corrida solo suma las peticiones correctas, así que en
        # una prueba cancelada sale cero. Los tokens que el motor sí produjo
        # antes del corte hay que contarlos de la tabla de peticiones.
        producidos = sum(
            (r.get("completion_tokens") or 0) for r in data["requests"]
        )
        st.warning(
            f"⏹️ **Esta prueba se canceló antes de terminar.** "
            f"{fallidas} de {totales} peticiones se quedaron a medias y "
            f"cuentan como fallidas, aunque el motor sí llegara a generar "
            f"{producidos:,} tokens antes del corte. Las velocidades y "
            f"las gráficas por petición se calculan solo con las que "
            f"terminaron"
            + (", y aquí no terminó ninguna." if not run.get("ok_requests")
               else f", que fueron {run['ok_requests']}.")
            + " La telemetría —consumo, temperatura y memoria— del tiempo que "
              "estuvo corriendo sí es válida."
        )

    variacion = run.get("prompt_variation") or "identico"
    st.caption(
        f"Prompts: **{'una variante distinta por sesión' if variacion == 'aleatorio' else 'idénticos para todas las sesiones'}**"
        + (" · incluye fase de relectura" if run.get("reread_enabled") else "")
    )

    if run.get("reasoning_tokens"):
        st.divider()
        st.subheader("Razonamiento")
        kpi_fila([
            ("Tokens de razonamiento", f"{run['reasoning_tokens']:,}",
             "Ya incluidos en los tokens generados: es un desglose, no una "
             "corrección de las velocidades."),
            ("Del total generado",
             f"{(run.get('reasoning_share') or 0) * 100:,.0f} %", None),
            ("Tokens de respuesta", f"{run.get('answer_tokens') or 0:,}", None),
            ("Caudal dedicado a pensar",
             f"{run.get('reasoning_tps') or 0:,.0f} tok/s", None),
        ])
        st.plotly_chart(
            charts.reasoning_breakdown(data["models"]), width="stretch",
            key="dash_reasoning_breakdown",
        )
        st.caption(
            "Un modelo que dedica el 90 % a razonar no es necesariamente peor: "
            "está usando el presupuesto de otra forma. Pero si lo que necesitas "
            "es respuesta, ese caudal no te llega."
        )
        if run.get("reread_reasoning_tokens"):
            st.caption(
                f"En la fase de relectura razonó además "
                f"{run['reread_reasoning_tokens']:,} tokens."
            )

    if run.get("reread_enabled"):
        st.divider()
        st.subheader("Entrada frente a salida")
        kpi_fila([
            ("Prompt processing", f"{run.get('prefill_tps') or 0:,.0f} tok/s",
             "Tokens de entrada digeridos ÷ duración de la fase 2."),
            ("Generación", f"{run['agg_tps'] or 0:,.0f} tok/s", None),
            ("Tokens de entrada leídos",
             f"{run.get('reread_prompt_tokens') or 0:,}", None),
            ("Espera media fase 2",
             f"{run.get('reread_mean_ttft') or 0:,.2f} s", None),
        ])
        st.plotly_chart(
            charts.throughput_comparison(data["models"]), width="stretch",
            key="dash_throughput_comparison",
        )

    st.divider()
    tiempos, por_modelo = charts.series_from_samples(data["samples"], modelos)
    _t, entrada = charts.series_from_samples(
        data["samples"], modelos, campo="input_tps_json"
    )
    corte = charts.phase_switch_from_samples(data["samples"])
    colt1, colt2 = st.columns(2)
    with colt1:
        st.plotly_chart(
            charts.input_tps_lines(tiempos, entrada, phase_switch_t=corte),
            width="stretch",
            key="dash_input_tps_lines",
        )
    with colt2:
        st.plotly_chart(
            charts.tps_lines(
                tiempos, por_modelo,
                title="Tokens generados por segundo · salida",
                phase_switch_t=corte,
            ),
            width="stretch",
            key="dash_tps_lines",
        )

    if run.get("power_avg_w"):
        st.divider()
        st.subheader("Consumo y temperatura")
        kpi_fila([
            ("Potencia media", f"{run['power_avg_w']:,.0f} W",
             f"Pico {run.get('power_peak_w') or 0:,.0f} W · "
             f"medido con {run.get('power_source') or 'n/d'}"),
            ("Energía", f"{(run.get('energy_j') or 0) / 3600:,.2f} Wh",
             f"{run.get('energy_j') or 0:,.0f} J"),
            ("Energía por token", f"{run.get('mj_per_token') or 0:,.0f} mJ", None),
            ("Pico GPU / CPU",
             f"{run['gpu_temp_peak_c']:,.0f} / "
             f"{run.get('cpu_temp_peak_c') or 0:,.0f} °C"
             if run.get("gpu_temp_peak_c")
             else (f"CPU {run['cpu_temp_peak_c']:,.0f} °C"
                   if run.get("cpu_temp_peak_c") else "—"),
             f"Ventiladores: {run['fan_peak_rpm']:,.0f} rpm"
             if run.get("fan_peak_rpm")
             else "Sin GPU dedicada ni ventiladores que medir en esta máquina."),
        ])
        fuente = run.get("power_source") or ""
        if "coretemp" in fuente or "adl" in fuente:
            piezas = []
            if "coretemp" in fuente:
                piezas.append("el **paquete de CPU** (Core Temp)")
            if "adl" in fuente:
                piezas.append("la **GPU** (ADL)")
            st.caption(
                f"Suma de {' y '.join(piezas)}. No es el consumo del equipo "
                f"entero ni el de la pared, y tampoco es la misma magnitud que "
                f"el CPU+GPU+ANE que informa macmon en la Mac: estos mJ/token "
                f"solo se comparan con corridas de esta misma máquina medidas "
                f"con las mismas fuentes."
                + ("" if "adl" in fuente else
                   " **Esta corrida no incluye la GPU**, así que si la "
                   "inferencia se ejecutó en la tarjeta falta la mayor parte "
                   "del consumo.")
            )
        colp1, colp2 = st.columns(2)
        with colp1:
            st.plotly_chart(
                charts.power_area(
                    tiempos,
                    [s.get("power_cpu_w") for s in data["samples"]],
                    [s.get("power_gpu_w") for s in data["samples"]],
                    phase_switch_t=charts.phase_switch_from_samples(data["samples"]),
                ),
                width="stretch",
                key="dash_power_area",
            )
        with colp2:
            st.plotly_chart(
                charts.temperature_lines(
                    tiempos,
                    [s.get("cpu_temp_c") for s in data["samples"]],
                    [s.get("gpu_temp_c") for s in data["samples"]],
                ),
                width="stretch",
                key="dash_temperature_lines",
            )

    # Bloque de GPU dedicada. Solo aparece donde la hay: en la Mac la memoria
    # es unificada y no existe una VRAM separada que enseñar.
    vram = [s.get("vram_used_gb") for s in data["samples"]]
    uso_gpu = [s.get("gpu_usage_pct") for s in data["samples"]]
    if any(v is not None for v in vram) or any(v is not None for v in uso_gpu):
        st.divider()
        st.subheader("GPU")
        vram_total = run.get("vram_total_gb") or 0
        vram_pico = run.get("vram_peak_gb") or 0
        kpi_fila([
            ("VRAM en el pico",
             f"{vram_pico:,.1f} / {vram_total:,.1f} GB" if vram_total else "n/d",
             "Memoria dedicada de la tarjeta. Si el modelo no cabe, el driver "
             "desborda a memoria del sistema y la velocidad se hunde sin que "
             "nada dé error."),
            ("VRAM libre en el pico",
             f"{max(vram_total - vram_pico, 0):,.1f} GB" if vram_total else "n/d",
             "Lo que quedaba para cargar otro modelo o alargar el contexto."),
            ("Uso medio de GPU",
             f"{run.get('gpu_usage_avg_pct') or 0:,.0f} %",
             f"Pico: {run.get('gpu_usage_peak_pct') or 0:,.0f} %. Un uso bajo "
             f"con caudal pobre delata que la inferencia no está en la "
             f"tarjeta, o que la GPU espera a la memoria."),
            ("Potencia media de GPU",
             f"{run.get('power_gpu_avg_w') or 0:,.0f} W"
             if run.get("power_gpu_avg_w") else "—",
             "Parte del consumo total que se fue en la tarjeta."),
        ])
        colg1, colg2 = st.columns(2)
        with colg1:
            st.plotly_chart(
                charts.vram_area(tiempos, vram, vram_total),
                width="stretch", key="dash_vram_area",
            )
        with colg2:
            st.plotly_chart(
                charts.gpu_usage_line(tiempos, uso_gpu, phase_switch_t=corte),
                width="stretch", key="dash_gpu_usage_line",
            )

    col1, col2 = st.columns(2)
    with col1:
        ram = [s["ram_used_gb"] for s in data["samples"]]
        if any(v is not None for v in ram):
            st.plotly_chart(
                charts.ram_area(
                    tiempos, [v or 0 for v in ram], run["ram_total_gb"] or 0,
                    [s.get("engine_rss_gb") for s in data["samples"]],
                ),
                width="stretch",
                key="dash_ram_area",
            )
        else:
            st.info(
                f"Esta corrida no tiene datos de memoria "
                f"(monitor: {run['monitor_mode']})."
            )
    with col2:
        # En modo remoto no hay porcentaje de CPU (sale demasiado caro a 1 Hz);
        # la gráfica cae al load average, que sí viene en cada muestra.
        st.plotly_chart(
            charts.load_line(
                tiempos,
                [s.get("cpu_percent") for s in data["samples"]],
                [s.get("load1") for s in data["samples"]],
            ),
            width="stretch",
            key="dash_load_line",
        )

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            charts.models_summary_bars(
                data["models"], "agg_tps",
                "Caudal por modelo", "tokens / s",
            ),
            width="stretch",
            key="dash_models_summary_bars_agg_tps",
        )
    with col4:
        st.plotly_chart(
            charts.models_summary_bars(
                data["models"], "mean_ttft",
                "Latencia media hasta el primer token", "segundos",
            ),
            width="stretch",
            key="dash_models_summary_bars_mean_ttft",
        )

    col5, col6 = st.columns(2)
    with col5:
        st.plotly_chart(
            charts.requests_bars(
                data["requests"], "gen_tps",
                "Velocidad de cada sesión de usuario", "tokens / s",
            ),
            width="stretch",
            key="dash_requests_bars_gen_tps",
        )
    with col6:
        st.plotly_chart(
            charts.requests_bars(
                data["requests"], "ttft",
                "Espera hasta el primer token, petición a petición", "segundos",
            ),
            width="stretch",
            key="dash_requests_bars_ttft",
        )

    if run.get("reread_enabled"):
        st.plotly_chart(
            charts.requests_bars(
                data["requests"], "prompt_tps",
                "Velocidad de entrada por petición · fase de relectura",
                "tokens / s", phase="relectura",
            ),
            width="stretch",
            key="dash_requests_bars_prompt_tps",
        )

    with st.expander("Tabla por modelo"):
        st.dataframe(pd.DataFrame(data["models"]), width="stretch", hide_index=True)
    with st.expander("Tabla por petición"):
        st.dataframe(pd.DataFrame(data["requests"]), width="stretch", hide_index=True)

    st.download_button(
        "⬇️ Exportar peticiones a CSV",
        storage.export_run_csv(run["id"]),
        file_name=f"corrida_{run['id']}_peticiones.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Pestaña 3 · Histórico
# ---------------------------------------------------------------------------

COLUMNAS_HISTORICO = {
    "id": "#",
    "started_at": "Fecha",
    "maquina": "Máquina",
    "label": "Etiqueta",
    "n_models": "Modelos",
    "concurrency": "Concurr.",
    "total_requests": "Peticiones",
    "completion_tokens": "Tokens gen.",
    "agg_tps": "tok/s agregado",
    "sum_session_tps": "tok/s sumado",
    "tps_per_user": "tok/s por usuario",
    "prefill_tps": "tok/s entrada",
    "reasoning_tokens": "Tokens razonam.",
    "reasoning_share": "% razonam.",
    "power_avg_w": "W medios",
    "mj_per_token": "mJ/token",
    "gpu_temp_peak_c": "Pico GPU (°C)",
    "prompt_variation": "Prompts",
    "mean_ttft": "TTFT medio (s)",
    "ram_peak_gb": "Pico RAM (GB)",
    "failed_requests": "Fallidas",
}


def pestana_historico() -> None:
    st.header("Histórico y comparación")
    corridas = storage.list_runs()
    if not corridas:
        st.info("Aún no hay corridas guardadas.")
        return

    # Comparar dos máquinas en la misma gráfica no dice nada: la curva de
    # escalado de la Mac y la de este PC son fenómenos distintos. El filtro va
    # antes que todo lo demás para que ninguna gráfica las mezcle sin querer.
    de_quien = [
        r.get("maquina") or r.get("objetivo") or "sin registrar" for r in corridas
    ]
    maquinas = sorted(set(de_quien))
    if len(maquinas) > 1:
        elegida_maq = st.selectbox(
            "Máquina", ["Todas"] + maquinas,
            help="Las corridas anteriores a este filtro no guardaron la "
                 "máquina; salen como «sin registrar» y todas son de la Mac.",
        )
        if elegida_maq != "Todas":
            corridas = [r for r, m in zip(corridas, de_quien) if m == elegida_maq]
        else:
            st.caption(
                "⚠️ Estás viendo corridas de **varias máquinas** a la vez. "
                "La curva de escalado y las comparaciones solo tienen sentido "
                "dentro de una misma máquina."
            )

    df = pd.DataFrame(corridas)
    vista = df[[c for c in COLUMNAS_HISTORICO if c in df.columns]].rename(
        columns=COLUMNAS_HISTORICO
    )
    st.dataframe(
        vista.style.format({
            "tok/s agregado": "{:.1f}", "tok/s sumado": "{:.1f}",
            "tok/s por usuario": "{:.1f}", "tok/s entrada": "{:.0f}",
            "% razonam.": "{:.0%}", "W medios": "{:.0f}",
            "mJ/token": "{:.0f}", "Pico GPU (°C)": "{:.0f}",
            "TTFT medio (s)": "{:.2f}", "Pico RAM (GB)": "{:.1f}",
        }, na_rep="—"),
        width="stretch", hide_index=True, height=320,
    )

    series: dict[str, list[dict]] = {}
    for r in corridas:
        if r.get("serie_uid"):
            series.setdefault(r["serie_uid"], []).append(r)
    if series:
        st.subheader("Pruebas escalonadas")
        # `list_runs` viene de la más nueva a la más antigua, así que el orden
        # de inserción del diccionario ya deja primero la serie más reciente.
        nombres = {
            f"{(filas[-1].get('label') or '').rsplit(' · N=', 1)[0]} · "
            f"{min(f['started_at'] or '' for f in filas)[:16].replace('T', ' ')} · "
            f"{len(filas)} niveles": uid
            for uid, filas in series.items()
        }
        elegida_serie = st.selectbox("Serie", list(nombres))
        graficas_escalonada(series[nombres[elegida_serie]],
                            f"hist_{nombres[elegida_serie]}")

    st.subheader("Comparar corridas")
    etiquetas = {f"#{r['id']} · {r['label'] or r['started_at']}": r["id"] for r in corridas}
    elegidas = st.multiselect(
        "Corridas a comparar", list(etiquetas),
        default=list(etiquetas)[: min(6, len(etiquetas))],
    )
    ids = {etiquetas[e] for e in elegidas}
    subset = [r for r in corridas if r["id"] in ids]

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            charts.runs_comparison(
                subset, "agg_tps", "Caudal agregado por corrida", "tokens / s"
            ),
            width="stretch",
            key="hist_runs_comparison_agg_tps",
        )
    with col2:
        st.plotly_chart(
            charts.runs_comparison(
                subset, "mean_ttft", "Latencia media por corrida", "segundos"
            ),
            width="stretch",
            key="hist_runs_comparison_mean_ttft",
        )

    col6, col7 = st.columns(2)
    with col6:
        st.plotly_chart(
            charts.runs_comparison(
                subset, "tps_per_user",
                "Lo que experimenta cada usuario", "tokens / s"
            ),
            width="stretch",
            key="hist_runs_comparison_tps_per_user",
        )
    with col7:
        st.plotly_chart(
            charts.runs_comparison(
                subset, "prefill_tps",
                "Prompt processing (solo corridas con fase 2)", "tokens / s"
            ),
            width="stretch",
            key="hist_runs_comparison_prefill_tps",
        )

    st.plotly_chart(charts.efficiency_comparison(subset), width="stretch", key="hist_efficiency_comparison")
    # `macmon` mide CPU+GPU+ANE del SoC; `coretemp` mide el paquete de CPU.
    # Poner las dos en la misma barra sin decirlo sería comparar magnitudes
    # distintas y hacerlas pasar por la misma.
    fuentes = {
        r.get("power_source") for r in subset
        if (r.get("mj_per_token") or 0) > 0 and r.get("power_source")
    }
    if len(fuentes) > 1:
        st.warning(
            f"⚠️ Estas corridas midieron el consumo con fuentes distintas "
            f"({', '.join(sorted(fuentes))}). **No son la misma magnitud**: "
            f"`macmon` mide CPU+GPU+ANE del SoC de la Mac y `coretemp` mide el "
            f"paquete de CPU en Windows. La barra las pone juntas, pero "
            f"comparar sus mJ/token entre sí no significa nada."
        )

    st.plotly_chart(charts.scaling_curve(subset), width="stretch", key="hist_scaling_curve")
    st.caption(
        "Al subir la concurrencia el **caudal agregado** sube hasta saturar, "
        "mientras que los **tokens/s por usuario** bajan siempre. Las dos cosas "
        "ocurren a la vez y no se contradicen: la máquina rinde más en total, "
        "pero cada persona espera más."
    )

    st.subheader("Mantenimiento")
    col3, col4, col5 = st.columns([2, 2, 1])
    objetivo = col3.selectbox("Corrida", list(etiquetas), key="mant_run")
    nota = col4.text_input(
        "Nota",
        value=next(
            (r.get("notes") or "" for r in corridas if r["id"] == etiquetas[objetivo]), ""
        ),
    )
    if col4.button("Guardar nota"):
        storage.update_notes(etiquetas[objetivo], nota)
        st.success("Nota guardada.")
        st.rerun()

    with col5.popover("🗑️ Borrar"):
        st.write(f"¿Borrar la corrida **{objetivo}**? No se puede deshacer.")
        if st.button("Sí, borrarla", type="primary"):
            storage.delete_run(etiquetas[objetivo])
            st.rerun()

    st.download_button(
        "⬇️ Exportar histórico completo a CSV",
        storage.export_runs_csv(),
        file_name="historico_benchmark.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Pestaña 4 · Asistente
# ---------------------------------------------------------------------------

def pestana_asistente(c: dict) -> None:
    st.header("Asistente de análisis")
    if not c.get("assistant_model"):
        st.warning(
            "No hay modelo asignado. Elígelo en **⚙️ Configuración** para poder "
            "conversar sobre los resultados."
        )
    else:
        st.caption(f"Modelo del asistente: `{c['assistant_model']}`")

    corridas = storage.list_runs()
    col1, col2 = st.columns([3, 1])
    fuentes = ["Última corrida", "Una corrida concreta", "Todo el histórico"]
    fuente = col1.radio("Qué datos analizar", fuentes, horizontal=True)

    contexto = "No hay corridas guardadas todavía."
    if corridas:
        if fuente == "Todo el histórico":
            contexto = assistant.runs_table_context(corridas)
        else:
            if fuente == "Última corrida":
                run_id = corridas[0]["id"]
            else:
                etiquetas = {
                    f"#{r['id']} · {r['label'] or r['started_at']}": r["id"]
                    for r in corridas
                }
                run_id = etiquetas[col1.selectbox("Corrida", list(etiquetas))]
            data = storage.get_run(run_id)
            if data:
                contexto = assistant.run_context(data)

    if col2.button("🧹 Limpiar chat", width="stretch"):
        st.session_state["chat"] = []
        st.rerun()

    with st.expander("Ver exactamente qué datos recibe el modelo"):
        st.markdown(contexto)

    st.session_state.setdefault("chat", [])

    sugerencias = [
        "¿En qué punto se satura la máquina?",
        "¿Qué modelo rinde mejor por GB de RAM?",
        "¿La latencia es aceptable para 5 agentes simultáneos?",
    ]
    cols = st.columns(len(sugerencias))
    pregunta_rapida = None
    for col, texto in zip(cols, sugerencias):
        if col.button(texto, width="stretch"):
            pregunta_rapida = texto

    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    entrada = st.chat_input("Pregunta sobre los resultados…") or pregunta_rapida
    if entrada:
        st.session_state["chat"].append({"role": "user", "content": entrada})
        with st.chat_message("user"):
            st.markdown(entrada)
        with st.chat_message("assistant"):
            try:
                respuesta = st.write_stream(
                    assistant.ask(c, st.session_state["chat"], contexto)
                )
            except Exception as exc:
                respuesta = f"❌ Error al consultar el modelo: {exc}"
                st.error(respuesta)
        st.session_state["chat"].append({"role": "assistant", "content": respuesta})


# ---------------------------------------------------------------------------
# Pestaña 5 · Configuración
# ---------------------------------------------------------------------------

def panel_sensores_mac(c: dict, base_url: str) -> tuple[bool, bool, str, str, str]:
    """Sensores y respaldo de memoria del destino macOS.

    Es el panel de siempre, movido tal cual a su propia función para que el
    destino local tenga el suyo sin que ninguno estorbe al otro. Devuelve lo
    que el botón de guardar necesita persistir.
    """
    st.divider()
    st.subheader("Consumo eléctrico y temperatura")
    modo_p, nota_p = power.LIVE.estado()
    medir_potencia = st.checkbox(
        "Medir vatios y temperatura durante las pruebas",
        value=bool(c.get("power_enabled", True)),
        help="Usa `macmon` en la Mac, que no necesita sudo y sí da grados. "
             "Si no estuviera instalado, cae a `powermetrics`, que da potencia "
             "pero no temperatura.",
    )
    muestra_p = power.LIVE.fresca(antiguedad_max=30.0)
    if modo_p == "macmon" and muestra_p:
        st.success(
            f"Midiendo con **macmon** · {nota_p}  \n"
            f"Ahora: {muestra_p.total_w or 0:,.0f} W "
            f"(GPU {muestra_p.gpu_w or 0:,.0f} W) · "
            f"GPU {muestra_p.gpu_temp_c or 0:,.0f} °C · "
            f"CPU {muestra_p.cpu_temp_c or 0:,.0f} °C"
        )
    elif modo_p == "powermetrics":
        st.info(f"Usando powermetrics (sin temperatura) · {nota_p}")
    elif modo_p == "no_disponible":
        st.warning(f"Sin medición de consumo · {nota_p}")
    else:
        st.caption(f"Sonda: {modo_p}. {nota_p}")
    st.caption(
        "`macmon` vive en `~/bin/macmon` de la Mac. Es un binario de usuario: "
        "no se instaló en el sistema ni se tocó Homebrew, y se desinstala "
        "borrando ese archivo."
    )

    st.divider()
    st.subheader("Respaldo del monitor de memoria")
    st.caption(
        "Con macmon activo esto no se usa: memoria, CPU, consumo y temperatura "
        "vienen de esa única lectura. Este apartado solo entra en juego si "
        "macmon deja de responder."
    )
    local = target_is_local(base_url)
    if local:
        st.success(
            "LM Studio corre en esta máquina: el respaldo sería `psutil`, "
            "sin necesidad de SSH."
        )
        remoto = c.get("remote_monitor_enabled", False)
        host = c.get("remote_host", "")
        usuario = c.get("remote_user", "")
        env_var = c.get("remote_pass_env", "MAC_TECSINFO_PASS")
    else:
        st.info(
            "LM Studio está en otra máquina. Si macmon fallara, el respaldo "
            "abriría una sesión SSH que ejecuta `vm_stat` en cada muestra."
        )
        remoto = st.checkbox(
            "Permitir el respaldo por SSH con `vm_stat`",
            value=bool(c.get("remote_monitor_enabled")),
        )
        col7, col8, col9 = st.columns(3)
        host = col7.text_input("Host", value=c.get("remote_host", ""))
        usuario = col8.text_input("Usuario", value=c.get("remote_user", ""))
        env_var = col9.text_input(
            "Variable con la contraseña", value=c.get("remote_pass_env", ""),
            help="La contraseña se lee del entorno; nunca se guarda en disco.",
        )
        import os

        if env_var and os.environ.get(env_var):
            st.caption(f"✅ `{env_var}` está definida en el entorno de esta app.")
        elif env_var:
            st.caption(
                f"⚠️ `{env_var}` no está definida. En PowerShell: "
                f"`setx {env_var} \"<contraseña>\"` y reinicia Streamlit."
            )

    return bool(medir_potencia), bool(remoto), host, usuario, env_var


def panel_sensores_local(c: dict) -> tuple[bool, bool, str, str, str]:
    """Qué se puede medir cuando la prueba corre en esta misma máquina.

    No hay nada que configurar: ni credenciales ni permisos. El panel existe
    para decir con claridad qué se mide, de dónde sale y qué sigue sin medirse.
    """
    st.divider()
    st.subheader("Sensores de esta máquina")
    modo_p, nota_p = power.LIVE.estado()
    muestra_p = power.LIVE.fresca(antiguedad_max=30.0)
    hay_coretemp, nota_ct = coretemp.diagnostico()
    hay_gpu, nota_gpu = amdgpu.diagnostico()

    if muestra_p and power.es_modo_local(modo_p) and modo_p != "psutil":
        piezas = [
            f"**{muestra_p.total_w or 0:,.0f} W en total**",
            f"CPU {muestra_p.cpu_w or 0:,.1f} W a "
            f"{muestra_p.cpu_temp_c or 0:,.0f} °C",
        ]
        if muestra_p.gpu_w is not None:
            piezas.append(
                f"GPU {muestra_p.gpu_w:,.0f} W al "
                f"{muestra_p.gpu_usage_pct or 0:,.0f} % y "
                f"{muestra_p.gpu_temp_c or 0:,.0f} °C"
            )
        if muestra_p.vram_used_gb is not None:
            piezas.append(
                f"VRAM {muestra_p.vram_used_gb:,.1f} / "
                f"{muestra_p.vram_total_gb or 0:,.1f} GB"
            )
        piezas.append(
            f"RAM {muestra_p.ram_used_gb or 0:,.1f} / "
            f"{muestra_p.ram_total_gb or 0:,.0f} GB"
        )
        (st.success if modo_p == "coretemp+adl" else st.warning)(
            f"Sonda `{modo_p}`  \nAhora: " + " · ".join(piezas)
        )
    elif modo_p == "psutil" and muestra_p:
        st.warning(
            f"Midiendo solo con **psutil**: CPU "
            f"{muestra_p.cpu_usage_pct or 0:,.0f} % · "
            f"RAM {muestra_p.ram_used_gb or 0:,.1f} / "
            f"{muestra_p.ram_total_gb or 0:,.0f} GB.  \n{nota_ct}"
        )
    elif modo_p == "no_disponible":
        st.warning(f"Sin sonda local · {nota_p}")
    else:
        st.caption(f"Sonda: {modo_p}. {nota_p}")

    st.markdown(
        "**Con `psutil`:** memoria usada e instalada, uso de CPU, "
        "`load average` y el RSS de los procesos de LM Studio.\n\n"
        "**Con `Core Temp`:** vatios del paquete de CPU, temperatura por "
        "núcleo y Tj.Max. Core Temp ya carga el controlador que hace falta "
        "para leer los MSR del procesador; esta consola solo lee el bloque de "
        "memoria compartida que él publica, sin privilegios y sin instalar "
        "nada. Cuesta 27 µs por lectura.\n\n"
        "**Con `ADL`:** vatios, porcentaje de uso, VRAM ocupada y temperatura "
        "de la GPU AMD, leídos de `atiadlxx.dll` — la librería del propio "
        "driver. **No hace falta tener ninguna aplicación abierta.** Cuesta "
        "0.8 ms por lectura."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if hay_coretemp:
            st.caption(f"✅ CPU · {nota_ct}")
        else:
            st.error(f"⚠️ CPU · {nota_ct}")
    with col_b:
        if hay_gpu:
            st.caption(f"✅ GPU · {nota_gpu}")
        else:
            st.error(f"⚠️ GPU · {nota_gpu}")

    if not (hay_coretemp and hay_gpu):
        st.warning(
            "Con una de las dos fuentes ausente, `total_w` solo suma lo que sí "
            "se midió, así que la energía por token saldrá baja. Las corridas "
            "guardan qué fuentes había (`power_source`), pero conviene medir "
            "siempre con las mismas para poder compararlas entre sí."
        )

    st.info(
        "**No compares el mJ/token de esta máquina con el de la Mac.** Aquí "
        "`total_w` es CPU (paquete, por Core Temp) + GPU (tarjeta, por ADL); "
        "macmon mide CPU+GPU+ANE del SoC entero. Se parecen más desde que hay "
        "GPU, pero ninguna de las dos es el consumo de la pared y siguen sin "
        "ser la misma magnitud."
    )

    # Nada que configurar: se devuelven los valores actuales para que guardar
    # desde este destino no toque el perfil de la Mac.
    return (
        bool(c.get("power_enabled", True)),
        bool(c.get("remote_monitor_enabled", False)),
        c.get("remote_host", ""),
        c.get("remote_user", ""),
        c.get("remote_pass_env", "MAC_TECSINFO_PASS"),
    )


def pestana_config(c: dict) -> None:
    st.header("Configuración")
    meta = config_mod.meta_objetivo(c.get("objetivo"))
    st.info(
        f"Editando el perfil de **{meta['etiqueta']}**.  \n"
        f"{meta['resumen']}\n\n"
        f"La URL, la clave y el modelo del asistente pertenecen a este "
        f"destino; el resto de ajustes es común a todos, para que dos máquinas "
        f"se puedan medir con los mismos parámetros."
    )

    st.subheader("Conexión a LM Studio")
    col1, col2 = st.columns([3, 1])
    base_url = col1.text_input("URL base (API tipo OpenAI)", value=c["base_url"])
    api_key = col2.text_input("API key", value=c["api_key"], type="password")
    col3, col4 = st.columns(2)
    timeout = col3.number_input(
        "Tiempo máximo por petición (s)", 30, 3600, int(c["request_timeout"]), step=30
    )
    intervalo = col4.number_input(
        "Intervalo de muestreo (s)", 0.25, 5.0, float(c["sample_interval"]), step=0.25,
        help="Cada cuánto se leen RAM y tokens/s. Bajarlo da curvas más finas y "
             "algo más de coste por muestra.",
    )

    if st.button("🔌 Probar conexión"):
        ok, mensaje = lmstudio.ping(base_url, api_key)
        (st.success if ok else st.error)(mensaje)

    st.divider()
    st.subheader("Asistente de análisis")
    try:
        modelos = [m for m in cargar_modelos(c["base_url"], c["api_key"]) if m["is_chat"]]
        ids = [m["id"] for m in modelos]
    except Exception:
        ids = []
    if c.get("assistant_model") and c["assistant_model"] not in ids:
        ids.insert(0, c["assistant_model"])

    if ids:
        indice = ids.index(c["assistant_model"]) if c.get("assistant_model") in ids else 0
        asistente_modelo = st.selectbox(
            "Modelo que responde en la pestaña 🤖 Asistente", ids, index=indice,
            help="Un modelo mediano basta: el trabajo es leer tablas y razonar, "
                 "no generar mucho texto.",
        )
    else:
        asistente_modelo = st.text_input(
            "Modelo del asistente", value=c.get("assistant_model", "")
        )
        st.caption("No se pudo leer el catálogo; escribe el identificador a mano.")

    col5, col6 = st.columns(2)
    temp_asistente = col5.slider(
        "Temperatura del asistente", 0.0, 1.0,
        float(c["assistant_temperature"]), 0.05,
    )
    tokens_asistente = col6.number_input(
        "Tokens máximos de respuesta", 256, 8192,
        int(c["assistant_max_tokens"]), step=128,
    )

    if c.get("objetivo") == "mac":
        medir_potencia, remoto, host, usuario, env_var = panel_sensores_mac(
            c, base_url
        )
    else:
        medir_potencia, remoto, host, usuario, env_var = panel_sensores_local(c)

    st.divider()
    if st.button("💾 Guardar configuración", type="primary"):
        config_mod.save({
            "base_url": base_url.rstrip("/"),
            "api_key": api_key,
            "request_timeout": int(timeout),
            "sample_interval": float(intervalo),
            "assistant_model": asistente_modelo,
            "assistant_temperature": float(temp_asistente),
            "assistant_max_tokens": int(tokens_asistente),
            "remote_monitor_enabled": bool(remoto),
            "remote_host": host,
            "remote_user": usuario,
            "remote_pass_env": env_var,
            "power_enabled": bool(medir_potencia),
        })
        if not medir_potencia:
            power.LIVE.stop()
        cargar_modelos.clear()
        st.success("Configuración guardada.")
        st.rerun()

    with st.expander("Dónde se guardan las cosas"):
        st.code(
            f"Configuración : {config_mod.CONFIG_PATH}\n"
            f"Base de datos : {storage.db_path()}",
            language="text",
        )


# ---------------------------------------------------------------------------
# Ensamblado
# ---------------------------------------------------------------------------

def main() -> None:
    c = cfg()
    # Se arranca antes de pintar nada: la barra lateral y la cabecera consultan
    # su estado, y si no estuviera viva mostrarían «detenido» en cada recarga.
    # `ensure` decide sola qué sonda toca según el destino, y si el destino
    # cambió reinicia contra la máquina nueva.
    power.LIVE.ensure(c)
    c = barra_lateral()
    barra_consumo(c)
    tabs = st.tabs([
        "🚀 Prueba de carga",
        "📊 Dashboard",
        "🗂️ Histórico",
        "🤖 Asistente",
        "⚙️ Configuración",
    ])
    with tabs[0]:
        pestana_prueba(c)
    with tabs[1]:
        pestana_dashboard()
    with tabs[2]:
        pestana_historico()
    with tabs[3]:
        pestana_asistente(c)
    with tabs[4]:
        pestana_config(c)


main()

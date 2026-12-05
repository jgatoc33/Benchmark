"""Gráficas del dashboard (requisito 7).

La paleta es la de 4 ranuras categóricas validada contra el fondo oscuro de
Streamlit (`#0e1117`): pasa banda de luminosidad, suelo de croma, separación
para daltonismo (peor par adyacente ΔE 8.4 protan) y contraste ≥ 3:1. El color
se asigna **por modelo**, en orden fijo, de modo que filtrar una serie nunca
repinta a las supervivientes.

Regla que se respeta en todo el archivo: **un solo eje por gráfica**. Tokens/s
y gigabytes nunca comparten panel; van en gráficas apiladas que comparten el
eje de tiempo.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

import plotly.graph_objects as go

# --- Paleta -----------------------------------------------------------------
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500"]  # slots 1-4 (modo oscuro)
SEQ_BLUE = "#3987e5"
SEQ_BLUE_SOFT = "rgba(57, 135, 229, 0.22)"
STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

SURFACE = "#0e1117"
INK = "#ffffff"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
GRID = "#2c2c2a"
AXIS = "#383835"

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def color_for(models: Iterable[str]) -> dict[str, str]:
    """Mapa estable modelo → color. El orden lo fija la propia corrida."""
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(models)}


def short(model: str, width: int = 24) -> str:
    """Nombre corto para etiquetas directas (`publisher/modelo` → `modelo`)."""
    name = model.split("/")[-1]
    return name if len(name) <= width else name[: width - 1] + "…"


def _base_layout(fig: go.Figure, title: str, y_title: str, x_title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK, family=FONT), x=0, xanchor="left"),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK_SECONDARY, size=12),
        margin=dict(l=8, r=90, t=48, b=8),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#171b26", bordercolor=AXIS, font=dict(color=INK)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(color=INK_SECONDARY, size=11), bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=True,
    )
    fig.update_xaxes(
        title=dict(text=x_title, font=dict(color=INK_MUTED, size=11)),
        gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
        tickfont=dict(color=INK_MUTED, size=11),
    )
    fig.update_yaxes(
        title=dict(text=y_title, font=dict(color=INK_MUTED, size=11)),
        gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS,
        tickfont=dict(color=INK_MUTED, size=11),
        rangemode="tozero",
    )
    return fig


def _direct_label(fig: go.Figure, x: float, y: float, text: str, color: str) -> None:
    """Etiqueta directa al final de la línea: obligatoria con 4 series."""
    fig.add_annotation(
        x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=8,
        font=dict(color=color, size=11, family=FONT), bgcolor="rgba(0,0,0,0)",
    )


def _empty(message: str, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, showarrow=False,
        font=dict(color=INK_MUTED, size=13, family=FONT),
    )
    fig.update_layout(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


# ---------------------------------------------------------------------------
# Curvas temporales
# ---------------------------------------------------------------------------

def tps_lines(
    times: list[float],
    per_model: dict[str, list[float]],
    height: int = 340,
    title: str = "Tokens por segundo · por modelo",
    phase_switch_t: float | None = None,
) -> go.Figure:
    """Velocidad de generación de cada modelo a lo largo de la prueba.

    Si hubo segunda fase, `phase_switch_t` marca dónde empieza: a partir de ahí
    la curva ya no mide generación, sino el goteo de respuestas cortas mientras
    el motor digiere prompts enormes. Sin la marca, esa caída se leería como una
    caída de rendimiento.
    """
    if not times or not per_model:
        return _empty("Sin datos de velocidad todavía.", height)

    colors = color_for(per_model.keys())
    fig = go.Figure()
    for model, values in per_model.items():
        fig.add_trace(
            go.Scatter(
                x=times, y=values, mode="lines", name=short(model),
                line=dict(color=colors[model], width=2, shape="spline", smoothing=0.4),
                hovertemplate="%{y:.1f} tok/s<extra>" + short(model) + "</extra>",
            )
        )
        if values:
            _direct_label(fig, times[-1], values[-1], short(model, 18), colors[model])

    if phase_switch_t:
        fig.add_vline(
            x=phase_switch_t,
            line=dict(color=INK_MUTED, width=1, dash="dash"),
            annotation_text="fase 2 · relectura",
            annotation_font=dict(color=INK_MUTED, size=10),
            annotation_position="top right",
        )

    _base_layout(fig, title, "tokens / s", "segundos desde el inicio")
    fig.update_layout(height=height, showlegend=len(per_model) > 1)
    return fig


def throughput_comparison(
    rows: list[dict[str, Any]], height: int = 320
) -> go.Figure:
    """Prompt processing frente a generación, por modelo.

    Las dos magnitudes son tokens por segundo, así que comparten un único eje y
    se pueden poner lado a lado sin trampa. Casi siempre el procesamiento de
    entrada sale mucho más rápido que la generación: leer es paralelizable,
    escribir va token a token.
    """
    conmedida = [r for r in rows if (r.get("prefill_tps") or 0) > 0]
    if not conmedida:
        return _empty(
            "Esta corrida no incluyó la fase de relectura, así que no hay "
            "medida de prompt processing.",
            height,
        )

    modelos = [r["model"] for r in conmedida]
    etiquetas = [short(m, 28) for m in modelos]
    fig = go.Figure()
    for i, (campo, nombre) in enumerate(
        [("prefill_tps", "Prompt processing"), ("agg_tps", "Generación")]
    ):
        fig.add_trace(
            go.Bar(
                y=etiquetas,
                x=[r.get(campo) or 0 for r in conmedida],
                name=nombre,
                orientation="h",
                marker=dict(color=SERIES[i], line=dict(color=SURFACE, width=2)),
                text=[f"{(r.get(campo) or 0):,.0f}" for r in conmedida],
                textposition="outside",
                textfont=dict(color=INK_SECONDARY, size=11),
                hovertemplate="%{x:,.0f} tok/s<extra>" + nombre + " · %{y}</extra>",
            )
        )

    _base_layout(
        fig, "Caudal de entrada frente a caudal de salida", "", "tokens / s"
    )
    fig.update_layout(
        height=height, barmode="group", bargap=0.3, bargroupgap=0.08,
        margin=dict(l=8, r=70, t=48, b=8),
    )
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def ram_area(
    times: list[float],
    used_gb: list[float],
    total_gb: float,
    engine_gb: list[float] | None = None,
    height: int = 280,
) -> go.Figure:
    """RAM del sistema durante la prueba. Una sola magnitud, un solo eje."""
    if not times or not used_gb:
        return _empty("Sin muestras de memoria.", height)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=times, y=used_gb, mode="lines", name="RAM usada",
            line=dict(color=SEQ_BLUE, width=2),
            fill="tozeroy", fillcolor=SEQ_BLUE_SOFT,
            hovertemplate="%{y:.1f} GB usados<extra></extra>",
        )
    )
    if engine_gb and any(v for v in engine_gb if v):
        fig.add_trace(
            go.Scatter(
                x=times, y=engine_gb, mode="lines",
                name="Procesos de LM Studio (indicativo)",
                line=dict(color="#86b6ef", width=2, dash="dot"),
                hovertemplate="%{y:.1f} GB en LM Studio<extra></extra>",
            )
        )
    if total_gb:
        fig.add_hline(
            y=total_gb, line=dict(color=STATUS["critical"], width=1, dash="dash"),
            annotation_text=f"{total_gb:.0f} GB instalados",
            annotation_font=dict(color=INK_MUTED, size=10),
            annotation_position="top left",
        )

    _base_layout(fig, "Memoria del sistema", "GB", "segundos desde el inicio")
    fig.update_layout(height=height, showlegend=len(fig.data) > 1)
    return fig


def vram_area(
    times: list[float],
    used_gb: list[float | None],
    total_gb: float,
    height: int = 280,
) -> go.Figure:
    """VRAM dedicada de la GPU durante la prueba.

    Va en su propio panel y no junto a la RAM del sistema aunque las dos sean
    gigabytes: son dos memorias distintas con dos capacidades distintas, y
    apilarlas o compartir eje sugeriría un total que no existe. En Apple
    Silicon esta gráfica no aparece: allí la memoria es unificada y ya está
    contada en la del sistema.

    La línea de capacidad importa más aquí que en la RAM: cuando un modelo no
    cabe en VRAM, el driver lo desborda a memoria del sistema y la velocidad se
    hunde sin que nada falle.
    """
    if not times or not any(v is not None for v in used_gb):
        return _empty("Sin datos de VRAM en esta corrida.", height)

    fig = go.Figure(
        go.Scatter(
            x=times, y=used_gb, mode="lines", name="VRAM usada",
            line=dict(color=SERIES[2], width=2), connectgaps=True,
            fill="tozeroy", fillcolor="rgba(25, 158, 112, 0.22)",
            hovertemplate="%{y:.2f} GB de VRAM<extra></extra>",
        )
    )
    if total_gb:
        fig.add_hline(
            y=total_gb, line=dict(color=STATUS["critical"], width=1, dash="dash"),
            annotation_text=f"{total_gb:.0f} GB en la tarjeta",
            annotation_font=dict(color=INK_MUTED, size=10),
            annotation_position="top left",
        )

    _base_layout(fig, "Memoria de la GPU (VRAM)", "GB", "segundos desde el inicio")
    fig.update_layout(height=height, showlegend=False)
    return fig


def gpu_usage_line(
    times: list[float],
    usage_pct: list[float | None],
    height: int = 280,
    phase_switch_t: float | None = None,
) -> go.Figure:
    """Porcentaje de uso de la GPU.

    Es la gráfica que dice si la inferencia está de verdad en la tarjeta. Un
    uso que se queda bajo mientras el caudal es pobre delata que el modelo se
    está ejecutando en la CPU, o que la GPU espera a la memoria.
    """
    if not times or not any(v is not None for v in usage_pct):
        return _empty("Sin datos de uso de GPU.", height)

    fig = go.Figure(
        go.Scatter(
            x=times, y=usage_pct, mode="lines", name="GPU",
            line=dict(color=SERIES[1], width=2), connectgaps=True,
            fill="tozeroy", fillcolor="rgba(217, 89, 38, 0.20)",
            hovertemplate="%{y:.0f} %<extra>uso de GPU</extra>",
        )
    )
    if phase_switch_t:
        fig.add_vline(
            x=phase_switch_t, line=dict(color=INK_MUTED, width=1, dash="dash"),
            annotation_text="fase 2", annotation_position="top right",
            annotation_font=dict(color=INK_MUTED, size=10),
        )
    _base_layout(fig, "Uso de la GPU", "%", "segundos desde el inicio")
    fig.update_layout(height=height, showlegend=False)
    fig.update_yaxes(range=[0, 100])
    return fig


def load_line(
    times: list[float],
    cpu: list[float | None],
    load1: list[float | None] | None = None,
    height: int = 240,
) -> go.Figure:
    """Carga de CPU. En modo remoto solo hay load average, no porcentaje."""
    tiene_cpu = any(v is not None for v in cpu)
    if tiene_cpu:
        fig = go.Figure(
            go.Scatter(
                x=times, y=cpu, mode="lines", name="CPU",
                line=dict(color=SEQ_BLUE, width=2), fill="tozeroy",
                fillcolor=SEQ_BLUE_SOFT,
                hovertemplate="%{y:.0f} %<extra></extra>",
            )
        )
        _base_layout(fig, "Uso de CPU", "%", "segundos desde el inicio")
    elif load1 and any(v is not None for v in load1):
        fig = go.Figure(
            go.Scatter(
                x=times, y=load1, mode="lines", name="load average",
                line=dict(color=SEQ_BLUE, width=2), fill="tozeroy",
                fillcolor=SEQ_BLUE_SOFT,
                hovertemplate="%{y:.2f}<extra></extra>",
            )
        )
        _base_layout(fig, "Carga del sistema (load average 1 min)", "carga",
                     "segundos desde el inicio")
    else:
        return _empty("Sin datos de CPU.", height)

    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Distribuciones por petición
# ---------------------------------------------------------------------------

def requests_bars(
    requests: list[dict[str, Any]],
    field: str,
    title: str,
    unit: str,
    height: int = 340,
    phase: str | None = "generacion",
) -> go.Figure:
    """Una barra por petición, agrupada por modelo. Compara magnitudes.

    Por defecto solo mira la fase de generación: mezclar las dos fases en el
    mismo panel compararía peras con manzanas, porque en la relectura la salida
    es deliberadamente diminuta.
    """
    ok = [r for r in requests if r.get("ok")]
    if phase is not None:
        # Las corridas anteriores a la v2 no tienen columna `phase`; se asume
        # que son todas de generación, que es lo único que existía entonces.
        ok = [r for r in ok if (r.get("phase") or "generacion") == phase]
    if not ok:
        return _empty("Ninguna petición terminó correctamente.", height)

    models = sorted({r["model"] for r in ok})
    colors = color_for(models)
    fig = go.Figure()
    for model in models:
        rs = sorted(
            (r for r in ok if r["model"] == model), key=lambda r: r.get("idx", r.get("index", 0))
        )
        fig.add_trace(
            go.Bar(
                x=[f"#{r.get('idx', r.get('index', 0)) + 1}" for r in rs],
                y=[r[field] for r in rs],
                name=short(model),
                marker=dict(
                    color=colors[model],
                    # Anillo del color del fondo: separa barras contiguas.
                    line=dict(color=SURFACE, width=2),
                ),
                hovertemplate="%{y:.2f} " + unit + "<extra>" + short(model) + "</extra>",
            )
        )

    _base_layout(fig, title, unit, "petición concurrente")
    fig.update_layout(height=height, barmode="group", bargap=0.25, bargroupgap=0.08)
    return fig


def models_summary_bars(
    rows: list[dict[str, Any]], field: str, title: str, unit: str, height: int = 300
) -> go.Figure:
    """Barras horizontales: un valor agregado por modelo."""
    if not rows:
        return _empty("Sin modelos en esta corrida.", height)
    models = [r["model"] for r in rows]
    colors = color_for(models)
    fig = go.Figure(
        go.Bar(
            y=[short(m, 30) for m in models],
            x=[r.get(field) or 0 for r in rows],
            orientation="h",
            marker=dict(color=[colors[m] for m in models],
                        line=dict(color=SURFACE, width=2)),
            text=[f"{(r.get(field) or 0):.1f}" for r in rows],
            textposition="outside",
            textfont=dict(color=INK_SECONDARY, size=11),
            hovertemplate="%{x:.2f} " + unit + "<extra>%{y}</extra>",
        )
    )
    _base_layout(fig, title, "", unit)
    fig.update_layout(height=height, showlegend=False, margin=dict(l=8, r=60, t=48, b=8))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


# ---------------------------------------------------------------------------
# Comparación entre corridas (histórico)
# ---------------------------------------------------------------------------

def runs_comparison(
    runs: list[dict[str, Any]], field: str, title: str, unit: str, height: int = 340
) -> go.Figure:
    """Compara un indicador entre varias corridas guardadas.

    Emphasis, no categórico: todas las barras comparten un hue y el color solo
    entra para marcar la mejor. Aquí el sujeto es el valor, no la identidad de
    cada corrida.
    """
    if not runs:
        return _empty("Selecciona corridas para comparar.", height)

    ordered = sorted(runs, key=lambda r: r["id"])
    values = [r.get(field) or 0 for r in ordered]
    best = max(values) if values else 0
    colors = [STATUS["good"] if v == best and best > 0 else SEQ_BLUE for v in values]
    labels = [
        f"#{r['id']} · {r['n_models']}m×{r['concurrency']}" for r in ordered
    ]

    fig = go.Figure(
        go.Bar(
            x=labels, y=values,
            marker=dict(color=colors, line=dict(color=SURFACE, width=2)),
            text=[f"{v:.1f}" for v in values],
            textposition="outside",
            textfont=dict(color=INK_SECONDARY, size=11),
            customdata=[r.get("label") or "" for r in ordered],
            hovertemplate="%{y:.2f} " + unit + "<br>%{customdata}<extra>%{x}</extra>",
        )
    )
    _base_layout(fig, title, unit, "corrida · modelos × concurrencia")
    fig.update_layout(height=height, showlegend=False, bargap=0.35)
    return fig


def scaling_curve(runs: list[dict[str, Any]], height: int = 340) -> go.Figure:
    """Caudal agregado frente a peticiones concurrentes totales.

    Es la gráfica que responde «¿cuántas peticiones aguanta la máquina?»: donde
    la curva se aplana, añadir concurrencia ya no da más tokens por segundo.
    """
    if not runs:
        return _empty("Guarda al menos dos corridas para ver el escalado.", height)

    por_modelos: dict[int, list[dict[str, Any]]] = {}
    for r in runs:
        por_modelos.setdefault(int(r["n_models"] or 1), []).append(r)

    grupos = sorted(por_modelos)[:4]
    colors = color_for([str(g) for g in grupos])
    fig = go.Figure()
    for g in grupos:
        pts = sorted(por_modelos[g], key=lambda r: (r["concurrency"] or 0))
        x = [(r["concurrency"] or 0) * (r["n_models"] or 1) for r in pts]
        y = [r.get("agg_tps") or 0 for r in pts]
        nombre = f"{g} modelo{'s' if g > 1 else ''}"
        fig.add_trace(
            go.Scatter(
                x=x, y=y, mode="lines+markers", name=nombre,
                line=dict(color=colors[str(g)], width=2),
                marker=dict(size=9, color=colors[str(g)],
                            line=dict(color=SURFACE, width=2)),
                hovertemplate="%{x} peticiones → %{y:.1f} tok/s<extra>"
                              + nombre + "</extra>",
            )
        )
        if x:
            _direct_label(fig, x[-1], y[-1], nombre, colors[str(g)])

    _base_layout(
        fig, "Escalado: caudal agregado según peticiones concurrentes",
        "tokens / s agregados", "peticiones concurrentes totales",
    )
    fig.update_layout(height=height, hovermode="closest")
    return fig


# ---------------------------------------------------------------------------
# Prueba escalonada · evolución según la carga
# ---------------------------------------------------------------------------

def _curva_carga(
    puntos: list[dict[str, Any]],
    series: list[tuple[str, str, str]],
    title: str,
    y_title: str,
    unidad: str,
    height: int,
    referencia: tuple[str, str] | None = None,
) -> go.Figure:
    """Una métrica (o dos de la misma magnitud) frente al nivel de carga.

    `puntos` son filas de `runs` de una misma serie; el eje X es `concurrency`
    en escala log₂, porque los niveles se duplican y en escala lineal los
    cuatro primeros quedarían apelotonados contra el origen. `series` es una
    lista de (campo, nombre, formato). `referencia` añade una línea discontinua
    neutra (campo, nombre) que no compite en color con las series.
    """
    pts = sorted(
        (p for p in puntos if p.get("concurrency")),
        key=lambda p: p["concurrency"],
    )
    visibles = [s for s in series if any(p.get(s[0]) for p in pts)]
    if not pts or not visibles:
        return _empty("Sin datos para esta métrica.", height)

    x = [int(p["concurrency"]) for p in pts]
    fig = go.Figure()
    if referencia:
        campo, nombre = referencia
        fig.add_trace(go.Scatter(
            x=x, y=[p.get(campo) for p in pts], mode="lines", name=nombre,
            line=dict(color=INK_MUTED, width=1.5, dash="dash"),
            hovertemplate="%{y:,.0f} " + unidad + "<extra>" + nombre + "</extra>",
        ))

    for i, (campo, nombre, formato) in enumerate(visibles):
        color = SERIES[i]
        y = [p.get(campo) for p in pts]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=nombre,
            line=dict(color=color, width=2),
            marker=dict(size=9, color=color, line=dict(color=SURFACE, width=2)),
            hovertemplate="%{y:" + formato + "} " + unidad + "<extra>" + nombre + "</extra>",
        ))
        con_dato = [j for j, v in enumerate(y) if v is not None]
        if con_dato:
            _direct_label(fig, x[con_dato[-1]], y[con_dato[-1]], nombre, color)

    _base_layout(fig, title, y_title, "peticiones por modelo")
    fig.update_xaxes(type="log", tickvals=x, ticktext=[str(v) for v in x])
    fig.update_layout(height=height, hovermode="x unified")
    return fig


def ramp_generation(puntos: list[dict[str, Any]], height: int = 320) -> go.Figure:
    """Caudal de la máquina frente a lo que percibe cada usuario."""
    return _curva_carga(
        puntos,
        [("agg_tps", "agregado", ",.1f"), ("tps_per_user", "por usuario", ",.1f")],
        "Generación según la carga", "tokens / s", "tok/s", height,
    )


def ramp_latency(puntos: list[dict[str, Any]], height: int = 320) -> go.Figure:
    """Espera hasta el primer token; incluye la cola del motor."""
    return _curva_carga(
        puntos,
        [("mean_ttft", "media", ",.2f"), ("p95_ttft", "p95", ",.2f")],
        "Espera hasta el primer token", "segundos", "s", height,
    )


def ramp_prefill(puntos: list[dict[str, Any]], height: int = 320) -> go.Figure:
    """Prompt processing de la fase 2, agregado y por petición."""
    return _curva_carga(
        puntos,
        [("prefill_tps", "agregado", ",.0f"),
         ("mean_prefill_tps", "por petición", ",.0f")],
        "Prompt processing según la carga", "tokens / s", "tok/s", height,
    )


def ramp_concurrency(puntos: list[dict[str, Any]], height: int = 320) -> go.Figure:
    """Cuántas peticiones llegaron a estar en vuelo frente a las pedidas.

    Con peticiones escalonadas las primeras pueden terminar antes de que salgan
    las últimas: si la curva real se aplana por debajo de la pedida, los
    niveles altos no midieron la concurrencia que dicen.
    """
    filas = [
        {**p, "_pedidas": (p.get("concurrency") or 0) * (p.get("n_models") or 1)}
        for p in puntos
    ]
    return _curva_carga(
        filas,
        [("pico_activas", "pico real en vuelo", ",.0f")],
        "Concurrencia alcanzada", "peticiones", "peticiones", height,
        referencia=("_pedidas", "pedidas"),
    )


# ---------------------------------------------------------------------------
# Ayudas para reconstruir series desde la base de datos
# ---------------------------------------------------------------------------

def input_tps_lines(
    times: list[float],
    per_model: dict[str, list[float]],
    height: int = 300,
    phase_switch_t: float | None = None,
) -> go.Figure:
    """Tokens de entrada digeridos por segundo.

    LM Studio solo informa `prompt_tokens` cuando la petición termina, así que
    cada bloque de entrada se reparte hacia atrás sobre su ventana real de
    proceso —del lanzamiento al primer token— en vez de aparecer como un pico
    en el instante en que llegó el dato.
    """
    if not times or not per_model or not any(any(v) for v in per_model.values()):
        return _empty("Aún sin tokens de entrada medidos.", height)

    colors = color_for(per_model.keys())
    fig = go.Figure()
    for model, values in per_model.items():
        fig.add_trace(
            go.Scatter(
                x=times, y=values, mode="lines", name=short(model),
                line=dict(color=colors[model], width=2, shape="spline", smoothing=0.4),
                hovertemplate="%{y:,.0f} tok/s<extra>" + short(model) + "</extra>",
            )
        )
        if values:
            _direct_label(fig, times[-1], values[-1], short(model, 18), colors[model])

    if phase_switch_t:
        fig.add_vline(
            x=phase_switch_t, line=dict(color=INK_MUTED, width=1, dash="dash"),
            annotation_text="fase 2", annotation_position="top right",
            annotation_font=dict(color=INK_MUTED, size=10),
        )

    _base_layout(
        fig, "Tokens leídos por segundo · entrada",
        "tokens / s", "segundos desde el inicio",
    )
    fig.update_layout(height=height, showlegend=len(per_model) > 1)
    return fig


def power_line(
    times: list[float],
    total_w: list[float | None],
    height: int = 300,
    phase_switch_t: float | None = None,
) -> go.Figure:
    """Consumo global del paquete. Una sola magnitud, sin desglose."""
    if not times or not any(v is not None for v in total_w):
        return _empty("Sin datos de consumo.", height)

    fig = go.Figure(
        go.Scatter(
            x=times, y=total_w, mode="lines", name="Consumo",
            line=dict(color=SEQ_BLUE, width=2), connectgaps=True,
            fill="tozeroy", fillcolor=SEQ_BLUE_SOFT,
            hovertemplate="%{y:,.1f} W<extra></extra>",
        )
    )
    if phase_switch_t:
        fig.add_vline(
            x=phase_switch_t, line=dict(color=INK_MUTED, width=1, dash="dash"),
            annotation_text="fase 2", annotation_position="top right",
            annotation_font=dict(color=INK_MUTED, size=10),
        )
    _base_layout(
        fig, "Consumo global de energía", "vatios", "segundos desde el inicio"
    )
    fig.update_layout(height=height, showlegend=False)
    return fig


def gpu_temp_line(
    times: list[float],
    gpu_c: list[float | None],
    height: int = 300,
    phase_switch_t: float | None = None,
    componente: str = "GPU",
) -> go.Figure:
    """Temperatura del componente que se está castigando. El eje no arranca en
    cero: aquí importa la variación de unos pocos grados, y forzar el cero la
    aplastaría.

    `componente` existe porque el chip que hace el trabajo no es el mismo en
    todas las máquinas: en la Mac es la GPU y en un PC sin tarjeta dedicada es
    la CPU. La gráfica es la misma; cambia de qué habla.
    """
    if not times or not any(v is not None for v in gpu_c):
        return _empty(f"Sin datos de temperatura de {componente}.", height)

    fig = go.Figure(
        go.Scatter(
            x=times, y=gpu_c, mode="lines", name=componente,
            line=dict(color=SERIES[1], width=2), connectgaps=True,
            hovertemplate="%{y:.1f} °C<extra>" + componente + "</extra>",
        )
    )
    if phase_switch_t:
        fig.add_vline(
            x=phase_switch_t, line=dict(color=INK_MUTED, width=1, dash="dash"),
            annotation_text="fase 2", annotation_position="top right",
            annotation_font=dict(color=INK_MUTED, size=10),
        )
    _base_layout(
        fig, f"Temperatura de la {componente}", "°C", "segundos desde el inicio"
    )
    fig.update_layout(height=height, showlegend=False)
    fig.update_yaxes(rangemode="normal")
    return fig


def power_area(
    times: list[float],
    cpu_w: list[float | None],
    gpu_w: list[float | None],
    height: int = 280,
    phase_switch_t: float | None = None,
) -> go.Figure:
    """Consumo eléctrico durante la prueba, partido en CPU y GPU.

    Apilada: las dos piezas suman el consumo del paquete, así que la altura
    total es la magnitud que importa y el reparto explica de dónde sale. En
    inferencia sobre Apple Silicon la GPU domina de largo.

    Donde solo hay una de las dos series —en Windows, Core Temp da el paquete
    de CPU y no hay GPU que medir— se dibuja esa sola en vez de declarar que no
    hay datos. El color de cada componente no cambia por ello, para que dos
    corridas de máquinas distintas sigan leyéndose igual.
    """
    series = [(gpu_w, "GPU"), (cpu_w, "CPU")]
    if not times or not any(
        any(v is not None for v in serie) for serie, _ in series
    ):
        return _empty("Sin datos de consumo en esta corrida.", height)

    fig = go.Figure()
    for i, (serie, nombre) in enumerate(series):
        if not any(v is not None for v in serie):
            continue
        fig.add_trace(
            go.Scatter(
                x=times, y=[v or 0 for v in serie], mode="lines", name=nombre,
                stackgroup="w", line=dict(color=SERIES[i], width=2),
                hovertemplate="%{y:.1f} W<extra>" + nombre + "</extra>",
            )
        )
    if phase_switch_t:
        fig.add_vline(
            x=phase_switch_t, line=dict(color=INK_MUTED, width=1, dash="dash"),
            annotation_text="fase 2", annotation_position="top right",
            annotation_font=dict(color=INK_MUTED, size=10),
        )

    _base_layout(fig, "Consumo eléctrico", "vatios", "segundos desde el inicio")
    fig.update_layout(height=height)
    return fig


def temperature_lines(
    times: list[float],
    cpu_c: list[float | None],
    gpu_c: list[float | None],
    height: int = 260,
) -> go.Figure:
    """Temperatura de CPU y GPU. Eje propio: los grados no comparten panel con
    los vatios ni con los tokens."""
    if not times or not any(v is not None for v in list(cpu_c) + list(gpu_c)):
        return _empty("Sin datos de temperatura en esta corrida.", height)

    fig = go.Figure()
    for i, (serie, nombre) in enumerate([(gpu_c, "GPU"), (cpu_c, "CPU")]):
        if not any(v is not None for v in serie):
            continue
        fig.add_trace(
            go.Scatter(
                x=times, y=serie, mode="lines", name=nombre,
                line=dict(color=SERIES[i], width=2), connectgaps=True,
                hovertemplate="%{y:.1f} °C<extra>" + nombre + "</extra>",
            )
        )
        ultimos = [v for v in serie if v is not None]
        if ultimos:
            _direct_label(fig, times[-1], ultimos[-1], nombre, SERIES[i])

    _base_layout(fig, "Temperatura", "°C", "segundos desde el inicio")
    fig.update_layout(height=height)
    fig.update_yaxes(rangemode="normal")
    return fig


def efficiency_comparison(
    runs: list[dict[str, Any]], height: int = 320
) -> go.Figure:
    """Energía por token entre corridas. Menos es mejor, y se dice."""
    conmedida = [r for r in runs if (r.get("mj_per_token") or 0) > 0]
    if not conmedida:
        return _empty(
            "Ninguna de estas corridas midió consumo eléctrico.", height
        )

    ordenadas = sorted(conmedida, key=lambda r: r["id"])
    valores = [r["mj_per_token"] for r in ordenadas]
    mejor = min(valores)
    colores = [STATUS["good"] if v == mejor else SEQ_BLUE for v in valores]
    fig = go.Figure(
        go.Bar(
            x=[f"#{r['id']} · {r['n_models']}m×{r['concurrency']}" for r in ordenadas],
            y=valores,
            marker=dict(color=colores, line=dict(color=SURFACE, width=2)),
            text=[f"{v:.0f}" for v in valores],
            textposition="outside",
            textfont=dict(color=INK_SECONDARY, size=11),
            hovertemplate="%{y:.1f} mJ por token<extra>%{x}</extra>",
        )
    )
    _base_layout(
        fig, "Energía por token generado · menos es mejor",
        "milijulios / token", "corrida",
    )
    fig.update_layout(height=height, showlegend=False, bargap=0.35)
    return fig


def reasoning_breakdown(
    rows: list[dict[str, Any]], height: int = 300
) -> go.Figure:
    """En qué se repartieron los tokens generados de cada modelo.

    Parte-de-un-todo: cada barra es el total generado, partido en lo que se fue
    en pensar y lo que llegó a la respuesta. Apilada y horizontal porque los
    nombres de los modelos son largos. El porcentaje va escrito, no solo en
    color: es el dato que se quiere leer.
    """
    utiles = [r for r in rows if (r.get("completion_tokens") or 0) > 0]
    if not utiles:
        return _empty("Sin tokens generados en esta corrida.", height)

    if not any((r.get("reasoning_tokens") or 0) > 0 for r in utiles):
        return _empty(
            "Ninguno de estos modelos emitió tokens de razonamiento.", height
        )

    etiquetas = [short(r["model"], 28) for r in utiles]
    fig = go.Figure()
    for i, (campo, nombre) in enumerate(
        [("reasoning_tokens", "Razonamiento"), ("answer_tokens", "Respuesta")]
    ):
        valores = [r.get(campo) or 0 for r in utiles]
        # Solo se rotula el segmento de razonamiento, y con su porcentaje:
        # poner un número en cada segmento llenaría la barra de ruido.
        textos = [
            f"{v:,} ({(r.get('reasoning_share') or 0) * 100:.0f} %)"
            if campo == "reasoning_tokens" and v else ""
            for v, r in zip(valores, utiles)
        ]
        fig.add_trace(
            go.Bar(
                y=etiquetas, x=valores, name=nombre, orientation="h",
                marker=dict(color=SERIES[i], line=dict(color=SURFACE, width=2)),
                text=textos, textposition="inside",
                insidetextfont=dict(color="#ffffff", size=11),
                hovertemplate="%{x:,} tokens<extra>" + nombre + " · %{y}</extra>",
            )
        )

    _base_layout(
        fig, "En qué se gastaron los tokens generados", "", "tokens"
    )
    fig.update_layout(
        height=height, barmode="stack", bargap=0.35,
        margin=dict(l=8, r=24, t=48, b=8),
    )
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def phase_switch_from_samples(samples: list[dict[str, Any]]) -> float | None:
    """Segundo en el que la corrida pasó a la fase de relectura, si la hubo."""
    for s in samples:
        if (s.get("phase") or "") == "relectura":
            return s.get("t")
    return None


def series_from_samples(
    samples: list[dict[str, Any]], models: list[str], campo: str = "tps_json"
) -> tuple[list[float], dict[str, list[float]]]:
    """Reconstruye una curva por modelo desde la tabla `samples`.

    `campo` elige la serie: `tps_json` para la salida generada,
    `input_tps_json` para la entrada digerida.
    """
    times = [s["t"] for s in samples]
    per_model: dict[str, list[float]] = {m: [] for m in models}
    for s in samples:
        try:
            data = json.loads(s.get(campo) or "{}")
        except json.JSONDecodeError:
            data = {}
        for m in models:
            per_model[m].append(float(data.get(m, 0.0)))
    return times, per_model

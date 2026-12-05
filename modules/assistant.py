"""Asistente de análisis de resultados (requisitos 8 y 9).

Usa un modelo del propio LM Studio —el que se elija en ⚙️ Configuración— y le
entrega un resumen compacto de las corridas seleccionadas. No se le manda la
tabla de peticiones cruda: con decenas de corridas eso desbordaría el contexto
y empeoraría el análisis. Se le manda lo que un ingeniero miraría.
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from . import lmstudio

SYSTEM_PROMPT = """\
Eres un ingeniero de rendimiento especializado en inferencia de LLM sobre \
Apple Silicon (Mac Studio, LM Studio con modelos MLX y GGUF). Analizas los \
resultados de un banco de pruebas de carga.

Responde en español, con criterio técnico y sin adornos. Reglas:

- Interpreta las cifras, no las repitas. Si el usuario ve la tabla, no se la \
recites.
- Distingue siempre estas velocidades y no las mezcles:
  · tokens/s por usuario (lo que experimenta una persona con N sesiones a la vez),
  · tokens/s agregados (el caudal total de la máquina),
  · prompt processing (velocidad de digerir la entrada, medida en la fase de \
relectura cuando la hubo),
  · TTFT (latencia hasta el primer token, que bajo concurrencia incluye cola).
- El caudal agregado sube con la concurrencia hasta saturar; los tokens/s por \
usuario bajan siempre. Las dos cosas pasan a la vez y no se contradicen: dilo \
así cuando el usuario se sorprenda.
- Si la corrida usó prompts idénticos en todas las sesiones, advierte que el \
prompt processing puede salir optimista por reutilización de caché de prefijo, \
y que la corrida con prompts variados es la comparable con el uso real.
- Los tokens de razonamiento **ya están contados dentro de los tokens \
generados**: son un desglose, no una corrección. Nunca los restes de las \
velocidades. Sirven para comparar cuánto presupuesto invierte cada modelo en \
pensar antes de responder. Un porcentaje alto no es malo por sí mismo, pero si \
roza el 100 % significa que el modelo se quedó sin tokens antes de escribir la \
respuesta, y conviene decirlo.
- Cuando el caudal agregado deja de subir al añadir concurrencia, la máquina \
está saturada: dilo con el número concreto donde ocurre.
- Vigila la memoria: en Apple Silicon la RAM es unificada, así que acercarse al \
total instalado provoca swap y desplome de velocidad. Si el pico se acerca al \
tope, avísalo.
- Las corridas pueden venir de **máquinas distintas** (una Mac Studio con \
Apple Silicon, un PC Windows). Nunca compares cifras entre máquinas sin decir \
que son máquinas distintas, y no atribuyas a la concurrencia una diferencia \
que en realidad es de hardware.
- En Windows no hay medición de consumo ni de temperatura: esas casillas salen \
vacías porque no se pudieron medir, no porque valgan cero. No concluyas nada \
sobre eficiencia eléctrica a partir de una corrida sin vatios.
- Si los datos no bastan para concluir algo, di qué prueba adicional haría falta \
en vez de especular.
- Sé breve: párrafos cortos o viñetas. Nada de introducciones ceremoniosas.
"""


def _fmt(value: Any, digits: int = 1, suffix: str = "") -> str:
    if value is None:
        return "n/d"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def run_context(data: dict[str, Any]) -> str:
    """Resumen en texto de una corrida completa."""
    run = data["run"]
    try:
        modelos = json.loads(run.get("models_json") or "[]")
    except json.JSONDecodeError:
        modelos = []

    lineas = [
        f"### Corrida #{run['id']} — {run.get('label') or 'sin etiqueta'}",
        f"- Fecha: {run.get('started_at')} · duración {_fmt(run.get('wall_seconds'), 1, ' s')}",
        f"- Máquina medida: {run.get('maquina') or 'sin registrar'} "
        f"(destino `{run.get('objetivo') or 'mac'}`)",
        f"- Configuración: {run.get('n_models')} modelo(s) × "
        f"{run.get('concurrency')} peticiones concurrentes = "
        f"{run.get('total_requests')} peticiones "
        f"({run.get('ok_requests')} ok, {run.get('failed_requests')} fallidas)",
        f"- Prompt: «{run.get('prompt_name')}» ({run.get('prompt_chars')} caracteres), "
        f"max_tokens={run.get('max_tokens')}, temperature={run.get('temperature')}",
        f"- Variación de prompts: "
        f"{'una variante distinta por sesión' if run.get('prompt_variation') == 'aleatorio' else 'idénticos en todas las sesiones'}",
        f"- Modelos: {', '.join(modelos) if modelos else 'n/d'}",
        "",
        "**Totales**",
        f"- Tokens de prompt procesados: {run.get('prompt_tokens')}",
        f"- Tokens generados: {run.get('completion_tokens')}",
        f"- Caudal agregado de la máquina: {_fmt(run.get('agg_tps'), 1, ' tok/s')}",
        f"- Suma de tokens/s por sesión: {_fmt(run.get('sum_session_tps'), 1, ' tok/s')}",
        f"- Tokens/s por usuario ({run.get('users') or run.get('total_requests')} "
        f"sesiones): {_fmt(run.get('tps_per_user'), 1, ' tok/s')}",
        f"- Media por sesión: {_fmt(run.get('mean_gen_tps'), 1, ' tok/s')}",
        f"- De los tokens generados, {run.get('reasoning_tokens') or 0} fueron "
        f"razonamiento ({(run.get('reasoning_share') or 0) * 100:.0f} %) y "
        f"{run.get('answer_tokens') or 0} llegaron a la respuesta",
        f"- TTFT medio: {_fmt(run.get('mean_ttft'), 2, ' s')} · p95 "
        f"{_fmt(run.get('p95_ttft'), 2, ' s')}",
        "",
        "**Memoria** "
        f"(modo de monitorización: {run.get('monitor_mode')})",
        f"- Instalada: {_fmt(run.get('ram_total_gb'), 1, ' GB')} · "
        f"en reposo al empezar {_fmt(run.get('ram_baseline_gb'), 1, ' GB')} · "
        f"pico durante la prueba {_fmt(run.get('ram_peak_gb'), 1, ' GB')}",
        f"- Pico de CPU: {_fmt(run.get('cpu_peak'), 0, ' %')}",
    ]

    if run.get("reread_enabled"):
        lineas += [
            "",
            "**Fase 2 · relectura (mide procesamiento de entrada)**",
            f"- Se devolvieron {run.get('reread_ok')}/{run.get('reread_requests')} "
            f"respuestas al mismo modelo, en {_fmt(run.get('reread_wall_seconds'), 1, ' s')}",
            f"- Tokens de entrada digeridos: {run.get('reread_prompt_tokens')}",
            f"- **Prompt processing agregado: "
            f"{_fmt(run.get('prefill_tps'), 1, ' tok/s')}**",
            f"- Media por sesión: {_fmt(run.get('mean_prefill_tps'), 1, ' tok/s')}",
            f"- TTFT medio con prompt grande: "
            f"{_fmt(run.get('reread_mean_ttft'), 2, ' s')}",
        ]
    else:
        lineas += [
            "",
            "_Esta corrida no incluyó la fase de relectura, así que no hay una "
            "medida fiable de prompt processing._",
        ]

    if data.get("models"):
        lineas += ["", "**Por modelo**"]
        for m in data["models"]:
            razona = m.get("reasoning_tokens") or 0
            lineas.append(
                f"- `{m['model']}`: {m['ok']}/{m['requests']} ok · "
                f"{m['completion_tokens']} tokens "
                f"({razona} de razonamiento, "
                f"{(m.get('reasoning_share') or 0) * 100:.0f} %) · "
                f"agregado {_fmt(m['agg_tps'], 1, ' tok/s')} · "
                f"media por sesión {_fmt(m['mean_gen_tps'], 1, ' tok/s')} · "
                f"TTFT {_fmt(m['mean_ttft'], 2, ' s')} · "
                f"warm-up {_fmt(m['warmup_seconds'], 1, ' s')}"
            )

    errores = [r for r in data.get("requests", []) if not r.get("ok")]
    if errores:
        lineas += ["", "**Errores**"]
        vistos: set[str] = set()
        for r in errores[:8]:
            msg = (r.get("error") or "")[:160]
            if msg not in vistos:
                vistos.add(msg)
                lineas.append(f"- `{r['model']}` #{r['idx'] + 1}: {msg}")

    if data.get("samples"):
        muestras = data["samples"]
        picos = [s.get("tps_total") for s in muestras if s.get("tps_total") is not None]
        if picos:
            lineas += [
                "",
                f"**Curva**: {len(muestras)} muestras · tokens/s agregados "
                f"máximo instantáneo {_fmt(max(picos), 1)}",
            ]

    return "\n".join(lineas)


def runs_table_context(runs: list[dict[str, Any]], limit: int = 25) -> str:
    """Tabla compacta del histórico, para preguntas de comparación."""
    if not runs:
        return "No hay corridas guardadas todavía."
    lineas = [
        "### Histórico de corridas",
        "| # | modelos | concurr. | tot.pet. | tok gen | agregado tok/s | "
        "suma sesiones tok/s | TTFT medio | pico RAM |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs[:limit]:
        lineas.append(
            f"| {r['id']} | {r['n_models']} | {r['concurrency']} | "
            f"{r['total_requests']} | {r['completion_tokens']} | "
            f"{_fmt(r['agg_tps'])} | {_fmt(r['sum_session_tps'])} | "
            f"{_fmt(r['mean_ttft'], 2)} s | {_fmt(r['ram_peak_gb'])} GB |"
        )
    return "\n".join(lineas)


def ask(
    cfg: dict[str, Any],
    history: list[dict[str, str]],
    context: str,
) -> Iterator[str]:
    """Envía la conversación al modelo elegido y devuelve el texto en streaming."""
    model = cfg.get("assistant_model")
    if not model:
        yield (
            "No hay modelo asignado al asistente. Elige uno en la pestaña "
            "**⚙️ Configuración** y vuelve a preguntar."
        )
        return

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "system",
            "content": "Datos de las pruebas que el usuario está mirando:\n\n" + context,
        },
    ] + history

    yield from lmstudio.chat(
        cfg["base_url"],
        cfg["api_key"],
        model,
        messages,
        temperature=float(cfg.get("assistant_temperature", 0.3)),
        max_tokens=int(cfg.get("assistant_max_tokens", 1500)),
        timeout=float(cfg.get("request_timeout", 600)),
    )

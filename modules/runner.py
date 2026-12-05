"""Orquestador de la prueba de carga.

Todo ocurre en hilos de fondo para que la interfaz de Streamlit siga viva:

    hilo controlador
      ├─ warm-up secuencial de cada modelo (descuenta la carga de pesos)
      └─ por cada nivel de carga (uno solo en una prueba normal)
           ├─ monitor de RAM/CPU                  (sysmon.SystemMonitor)
           ├─ muestreador de tokens/s             (curva en vivo)
           ├─ vigilante de cuelgues               (solo Windows)
           ├─ FASE 1 · generación   — prompt corto, salida larga
           ├─ FASE 2 · relectura    — prompt largo, salida mínima  (opcional)
           └─ guardado como corrida propia

En la Mac las peticiones de todos los modelos se lanzan **a la vez**: es la
única forma de saber qué pasa cuando varios agentes golpean LM Studio al mismo
tiempo. En Windows salen **escalonadas** (1–10 s entre una y otra): con la
Radeon, varias peticiones llegando en el mismo instante colgaban el motor.
Escalonadas siguen solapándose, pero no caen en el mismo lote de entrada.

Las dos fases están separadas porque miden cosas distintas. La primera gasta el
tiempo generando y mide *generation throughput*. La segunda le devuelve al
modelo lo que acaba de escribir y le pide una línea: casi todo el tiempo se va
en digerir la entrada, así que mide *prompt processing throughput*.

**Prueba escalonada.** Repite la medición con 1, 2, 4… peticiones por modelo,
guarda cada nivel como una corrida con el mismo `serie_uid` y así la interfaz
puede dibujar cómo evoluciona cada métrica según la carga.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import lmstudio, prompts, storage
from .bench_state import (
    CANCELLED,
    DONE,
    ERROR,
    FASE_GEN,
    FASE_RELECTURA,
    REREAD,
    RUNNING,
    STATE,
    TpsPoint,
    summarize,
)
from .lmstudio import RequestResult
from .sysmon import SystemMonitor

# Niveles que ofrece la prueba escalonada.
NIVELES_ESCALONADA = (1, 2, 4, 8, 16, 32, 64, 128)

# Separación entre peticiones en Windows. Por debajo de 1 s el motor se colgaba.
ESCALON_MIN_S = 1.0
ESCALON_MAX_S = 10.0

# Respiro entre dos niveles de la serie: deja que la GPU vacíe colas y baje de
# temperatura antes de medir el siguiente, para que un nivel no herede la cola
# del anterior.
PAUSA_ENTRE_NIVELES_S = 5.0


def escalon_efectivo(cfg: dict[str, Any], params: dict[str, Any]) -> float:
    """Segundos entre peticiones. Cero en la Mac, 1–10 en Windows."""
    if cfg.get("objetivo") != "windows":
        return 0.0
    valor = float(params.get("stagger_s", ESCALON_MIN_S))
    return min(max(valor, ESCALON_MIN_S), ESCALON_MAX_S)


def _sampler(interval: float, parar: threading.Event) -> None:
    """Convierte los contadores acumulados en velocidad instantánea."""
    prev = dict(STATE.token_counters)
    prev_t = time.perf_counter()
    while not parar.wait(interval):
        now = time.perf_counter()
        dt = max(now - prev_t, 1e-6)
        with STATE.lock:
            current = dict(STATE.token_counters)
            active = STATE.active_requests
            t0 = STATE.measure_t0
            fase = STATE.current_phase
        per_model = {m: (current.get(m, 0) - prev.get(m, 0)) / dt for m in current}
        STATE.add_point(
            TpsPoint(
                t=(time.time() - t0) if t0 else 0.0,
                per_model=per_model,
                total=sum(per_model.values()),
                active=active,
                phase=fase,
            )
        )
        prev, prev_t = current, now


def _one_request(
    cfg: dict[str, Any],
    model: str,
    index: int,
    prompt: str,
    phase: str,
    max_tokens: int,
    temperature: float,
) -> None:
    STATE.inc_active(1)
    try:
        try:
            result = lmstudio.stream_completion(
                cfg["base_url"],
                cfg["api_key"],
                model,
                prompt,
                index=index,
                phase=phase,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=float(cfg.get("request_timeout", 600)),
                on_token=STATE.add_tokens,
                should_stop=STATE.cancel.is_set,
            )
        except Exception as exc:
            # El pool se traga las excepciones de sus hilos: sin esto la
            # petición no quedaba registrada y el contador «n / total» se
            # quedaba corto para siempre.
            result = RequestResult(
                model=model, index=index, phase=phase, started_at=time.time(),
                error=f"{type(exc).__name__}: {exc}",
            )
        STATE.add_result(result)
        if not result.ok:
            STATE.note(f"⚠️ {model} · {phase} #{index + 1}: {result.error}")
    finally:
        STATE.inc_active(-1)


def _lanzar_tanda(
    tareas: list[tuple[str, int, str]], cfg, phase, max_tokens, temp,
    escalon: float = 0.0,
) -> float:
    """Lanza las peticiones y devuelve los segundos que tardó la tanda.

    Con `escalon = 0` salen todas a la vez. Con un valor positivo se deja esa
    separación entre una y la siguiente, pero **sin esperar a que terminen**:
    siguen solapándose en el motor, solo que no llegan en el mismo instante.
    """
    if not tareas:
        return 0.0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(tareas)) as pool:
        for i, (model, index, prompt) in enumerate(tareas):
            if i and escalon > 0 and STATE.cancel.wait(escalon):
                break
            pool.submit(_one_request, cfg, model, index, prompt, phase, max_tokens, temp)
    return time.perf_counter() - t0


# --------------------------------------------------------------------------
# Vigilante de cuelgues (solo destino Windows)
# --------------------------------------------------------------------------

def _vigilante(limite: float, parar: threading.Event) -> None:
    """Aborta la prueba si el motor deja de emitir con peticiones en vuelo.

    Con la Radeon en Windows se vio a LM Studio aceptar dos relecturas, meter
    una en un slot y no volver a escribir nada durante cinco minutos, hasta que
    su propio proceso interno se rendía con `fetch failed`. Sin vigilante la
    prueba parecía «en curso» todo ese tiempo. En la Mac no se ha visto y no
    se activa.
    """
    while not parar.wait(2.0):
        with STATE.lock:
            activas = STATE.active_requests
        if activas <= 0:
            continue
        quieto = time.time() - lmstudio.ultima_actividad()
        if quieto < limite:
            continue
        motivo = f"motor sin respuesta durante {quieto:.0f} s"
        STATE.note(
            f"❌ LM Studio lleva {quieto:.0f} s sin emitir nada con {activas} "
            f"petición(es) en vuelo: el motor parece colgado. Se aborta la "
            f"prueba. Expulsa y vuelve a cargar el modelo antes de repetirla."
        )
        with STATE.lock:
            STATE.error = motivo
        STATE.cancel.set()
        lmstudio.abortar_flujos(motivo)
        return


# --------------------------------------------------------------------------
# Un nivel de carga
# --------------------------------------------------------------------------

def _medir_nivel(
    cfg: dict[str, Any],
    models: list[str],
    params: dict[str, Any],
    concurrency: int,
    run_uid: str,
    label: str,
    serie_uid: str | None = None,
) -> tuple[dict[str, Any], int, str]:
    """Mide un nivel completo y lo guarda. Devuelve (resumen, run_id, estado)."""
    intervalo = float(cfg.get("sample_interval", 1.0))
    en_windows = cfg.get("objetivo") == "windows"
    escalon = escalon_efectivo(cfg, params)

    # --- Monitores ----------------------------------------------------------
    monitor = SystemMonitor(cfg["base_url"], cfg, interval=intervalo)
    with STATE.lock:
        STATE.monitor = monitor
        STATE.measure_t0 = time.time()
        STATE.status = RUNNING
        STATE.current_phase = FASE_GEN
    monitor.start()
    if monitor.mode == "no_disponible":
        STATE.note(f"ℹ️ RAM no monitorizada — {monitor.note}")

    parar = threading.Event()
    threading.Thread(target=_sampler, args=(intervalo, parar), daemon=True).start()
    if en_windows:
        limite = float(cfg.get("stall_timeout_s", 120))
        threading.Thread(
            target=_vigilante, args=(limite, parar), daemon=True
        ).start()

    try:
        # --- FASE 1 · generación --------------------------------------------
        base_prompt = params["prompt"]
        variar = params.get("prompt_variation") == "aleatorio"
        semilla = run_uid or "benchmark"
        temperatura = float(params["temperature"])

        tareas: list[tuple[str, int, str]] = []
        for i in range(concurrency):
            # Se intercalan los modelos (m1#0, m2#0, m1#1…) para que, con
            # peticiones escalonadas, ninguno acapare el principio de la tanda.
            for model in models:
                # La semilla incluye el modelo para que dos modelos no reciban
                # exactamente el mismo texto y se anulen entre sí el caché.
                texto = (
                    prompts.variar(base_prompt, i, f"{semilla}:{model}")
                    if variar else base_prompt
                )
                tareas.append((model, i, texto))

        STATE.note(
            f"Fase 1 · generación: {len(tareas)} peticiones "
            f"({len(models)} modelos × {concurrency})"
            + (f" escalonadas cada {escalon:g} s" if escalon else " simultáneas")
            + (" · prompts variados" if variar else " · prompt idéntico")
        )
        gen_wall = _lanzar_tanda(
            tareas, cfg, FASE_GEN, int(params["max_tokens"]), temperatura,
            escalon=escalon,
        )
        pico_gen = STATE.snapshot()["pico_activas"]

        # --- FASE 2 · relectura (opcional) ----------------------------------
        reread_wall = 0.0
        if params.get("reread") and not STATE.cancel.is_set():
            # `texto_util` cae al razonamiento cuando el modelo gastó todo su
            # presupuesto pensando y nunca llegó a escribir la respuesta: para
            # medir el procesamiento de entrada sirve igual, es texto real que
            # el modelo produjo.
            respuestas = [
                r for r in STATE.snapshot()["results"]
                if r.phase == FASE_GEN and r.ok and r.texto_util
            ]
            if not respuestas:
                STATE.note(
                    "⏭️ Fase 2 omitida: la fase 1 no dejó texto que releer. "
                    "Sube «Tokens a generar por petición» y vuelve a probar."
                )
            else:
                with STATE.lock:
                    STATE.status = REREAD
                    STATE.total_requests = len(tareas) + len(respuestas)
                STATE.set_phase(FASE_RELECTURA)

                tareas_rel = [
                    (r.model, r.index, prompts.prompt_relectura(r.texto_util))
                    for r in respuestas
                ]
                caracteres = sum(len(t[2]) for t in tareas_rel)
                STATE.note(
                    f"Fase 2 · relectura: devolviendo {len(tareas_rel)} respuestas "
                    f"({caracteres:,} caracteres) al mismo modelo para medir "
                    f"el procesamiento de entrada"
                    + (f" · escalonadas cada {escalon:g} s" if escalon else "")
                )
                reread_wall = _lanzar_tanda(
                    tareas_rel, cfg, FASE_RELECTURA,
                    int(params.get("reread_max_tokens", 32)), 0.0,
                    escalon=escalon,
                )
    finally:
        parar.set()
        with STATE.lock:
            STATE.finished_at = time.time()
        monitor.stop()

    # --- Guardado -------------------------------------------------------------
    snapshot = STATE.snapshot()
    # El estado definitivo se conoce ya aquí, pero no se puede fijar en `STATE`
    # todavía: mientras se guarda, la interfaz vería la prueba como terminada
    # sin tener aún el número de corrida y enseñaría un «#None». Así que se
    # inyecta en la copia que va a la base de datos. El vigilante deja
    # `STATE.error`: un cuelgue del motor no es una cancelación del usuario y
    # no debe guardarse como tal.
    estado = ERROR if STATE.error else CANCELLED if STATE.cancel.is_set() else DONE
    snapshot["status"] = estado
    snapshot["run_uid"] = run_uid
    snapshot["label"] = label
    snapshot["serie_uid"] = serie_uid
    snapshot["escalon_s"] = escalon
    snapshot["pico_activas"] = pico_gen

    notas = []
    if escalon:
        notas.append(
            f"Peticiones escalonadas cada {escalon:g} s: el caudal agregado y el "
            f"prefill agregado incluyen esas esperas. Pico real en vuelo en la "
            f"fase 1: {pico_gen} de {len(models) * concurrency}."
        )
    if STATE.error:
        notas.append(f"Abortada por el vigilante: {STATE.error}.")
    snapshot["notes"] = " ".join(notas)

    resumen = summarize(snapshot, gen_wall, reread_wall)
    run_id = storage.save_run(snapshot, resumen, monitor, cfg)
    with STATE.lock:
        STATE.saved_run_id = run_id
        STATE.resumen = resumen

    remate = (
        f" · prompt processing {resumen['prefill_tps']:.0f} tok/s"
        if resumen["reread_enabled"] else ""
    )
    STATE.note(
        f"{label} terminada · {resumen['total_completion_tokens']} tokens "
        f"generados en {gen_wall:.1f} s · {resumen['agg_tps']:.1f} tok/s "
        f"agregados · {resumen['tps_per_user']:.1f} tok/s por usuario"
        f"{remate} · pico en vuelo {pico_gen} · guardada como #{run_id}"
    )
    return resumen, run_id, estado


# --------------------------------------------------------------------------
# Controlador
# --------------------------------------------------------------------------

def _warmup(cfg: dict[str, Any], models: list[str], params: dict[str, Any]) -> None:
    if not params.get("warmup", True):
        STATE.note("Warm-up desactivado: la primera petición incluirá la carga.")
        return
    STATE.note("Calentando modelos (carga de pesos, no se mide)…")
    for model in models:
        if STATE.cancel.is_set():
            raise InterruptedError
        ok, secs, err = lmstudio.warmup(
            cfg["base_url"], cfg["api_key"], model,
            timeout=float(cfg.get("request_timeout", 600)),
        )
        with STATE.lock:
            STATE.warmup_seconds[model] = secs
        if ok:
            STATE.note(f"✅ {model} listo en {secs:.1f} s")
        else:
            STATE.note(f"❌ {model} no respondió al warm-up: {err}")


def _controller(cfg: dict[str, Any], models: list[str], params: dict[str, Any]) -> None:
    try:
        _warmup(cfg, models, params)
        if STATE.cancel.is_set():
            raise InterruptedError

        if cfg.get("objetivo") == "windows":
            STATE.note(
                f"Vigilante de cuelgues activo: se aborta si el motor pasa "
                f"{float(cfg.get('stall_timeout_s', 120)):.0f} s sin emitir "
                f"nada con peticiones en vuelo."
            )

        niveles = sorted({int(n) for n in params.get("ramp_levels") or []})
        if not niveles:
            _, _, estado = _medir_nivel(
                cfg, models, params, int(params["concurrency"]),
                STATE.run_uid, STATE.label,
            )
            STATE.set_status(estado)
            return

        # --- Prueba escalonada ----------------------------------------------
        serie_uid = STATE.run_uid
        with STATE.lock:
            STATE.serie = {
                "uid": serie_uid, "niveles": niveles, "puntos": [],
                "nivel_actual": None,
            }
        STATE.note(
            f"Prueba escalonada: {len(niveles)} niveles "
            f"({', '.join(str(n) for n in niveles)} peticiones por modelo)."
        )
        estado = DONE
        for i, nivel in enumerate(niveles):
            if STATE.cancel.is_set():
                break
            STATE.nuevo_nivel(nivel)
            if i:
                STATE.note(
                    f"Respiro de {PAUSA_ENTRE_NIVELES_S:g} s antes del nivel {nivel}…"
                )
                if STATE.cancel.wait(PAUSA_ENTRE_NIVELES_S):
                    break
            STATE.note(f"— Nivel {i + 1}/{len(niveles)} · {nivel} por modelo —")
            _, run_id, estado = _medir_nivel(
                cfg, models, params, nivel,
                run_uid=f"{serie_uid}-n{nivel}",
                label=f"{STATE.label} · N={nivel}",
                serie_uid=serie_uid,
            )
            guardada = storage.get_run(run_id)
            with STATE.lock:
                if guardada and STATE.serie is not None:
                    STATE.serie["puntos"].append(guardada["run"])
            if estado != DONE:
                break

        if STATE.error:
            estado = ERROR
        elif STATE.cancel.is_set():
            estado = CANCELLED
        STATE.note(
            f"Prueba escalonada terminada · "
            f"{len(STATE.snapshot()['serie']['puntos'])}/{len(niveles)} niveles medidos."
        )
        STATE.set_status(estado)

    except InterruptedError:
        STATE.note("Prueba cancelada por el usuario.")
        _teardown()
        STATE.set_status(CANCELLED)
    except Exception as exc:  # cualquier fallo debe dejar la UI utilizable
        STATE.note(f"❌ Error en la prueba: {type(exc).__name__}: {exc}")
        _teardown()
        STATE.set_status(ERROR, str(exc))


def _teardown() -> None:
    with STATE.lock:
        monitor = STATE.monitor
        STATE.finished_at = time.time()
    if monitor is not None:
        monitor.stop()


def start_run(
    cfg: dict[str, Any], models: list[str], params: dict[str, Any], label: str
) -> str:
    """Arranca una prueba. Devuelve el identificador de la corrida."""
    if STATE.is_busy:
        raise RuntimeError("Ya hay una prueba en curso.")
    if not models:
        raise ValueError("Selecciona al menos un modelo.")
    run_uid = STATE.begin(label, models, params)
    threading.Thread(
        target=_controller, args=(cfg, models, params), daemon=True
    ).start()
    return run_uid


def cancel_run() -> None:
    STATE.cancel.set()
    # Cortar los sockets: si el motor está colgado no llega ningún evento más y
    # la bandera de cancelación no se leería hasta agotar `request_timeout`.
    abiertos = lmstudio.abortar_flujos("cancelada")
    STATE.note(
        f"Cancelación solicitada; cortados {abiertos} flujo(s) abierto(s)."
    )

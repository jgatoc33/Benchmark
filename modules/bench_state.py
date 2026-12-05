"""Estado vivo de la prueba en curso.

**Por qué es un módulo y no `st.session_state`:** Streamlit vuelve a ejecutar el
script entero en cada interacción, así que cualquier hilo, contador o bandera
declarado en la app se reinicializaría con cada clic. Un módulo importado, en
cambio, se ejecuta una sola vez por proceso: aquí vive el estado que tiene que
sobrevivir a los reruns, protegido por un lock porque lo escriben los hilos de
carga y lo lee el hilo de la interfaz.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .lmstudio import RequestResult
from .sysmon import SystemMonitor

IDLE = "idle"
WARMUP = "warmup"
RUNNING = "running"
REREAD = "reread"
DONE = "done"
CANCELLED = "cancelled"
ERROR = "error"

# Las dos fases de una prueba completa.
FASE_GEN = "generacion"      # prompt corto, salida larga  -> generation throughput
FASE_RELECTURA = "relectura"  # prompt largo, salida mínima -> prompt processing


@dataclass
class TpsPoint:
    """Un instante de la curva de velocidad (requisito 4)."""

    t: float                       # segundos desde el inicio de la medición
    per_model: dict[str, float]    # tokens/s instantáneos de cada modelo
    total: float                   # tokens/s agregados de la máquina
    active: int                    # peticiones en vuelo
    phase: str = FASE_GEN          # a qué fase pertenece este punto


class BenchState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.reset()

    # -- ciclo de vida ------------------------------------------------------

    def reset(self) -> None:
        # `lock` es un RLock y `begin()` ya lo tiene tomado: reentrar es seguro.
        with self.lock:
            self.status: str = IDLE
            self.run_uid: str = ""
            self.label: str = ""
            self.error: str = ""
            self.params: dict[str, Any] = {}
            self.models: list[str] = []
            self.started_at: float = 0.0
            self.measure_t0: float = 0.0   # tras el warm-up
            self.finished_at: float = 0.0
            self.current_phase: str = FASE_GEN
            self.phase_switch_t: float | None = None  # segundo en que cambió la fase
            self.warmup_seconds: dict[str, float] = {}
            self.token_counters: dict[str, int] = {}
            self.tps_series: list[TpsPoint] = []
            # Entrada digerida: (t_inicio, t_fin, modelo, tokens). LM Studio
            # solo informa `prompt_tokens` al terminar la petición, así que el
            # evento se registra tarde pero se **reparte sobre la ventana en la
            # que realmente ocurrió** el procesamiento del prompt: desde que se
            # lanzó hasta el primer token. Acumularlo todo en el instante final
            # dibujaría picos en el momento equivocado.
            self.input_events: list[tuple[float, float, str, int]] = []
            self.results: list[RequestResult] = []
            self.log: list[tuple[float, str]] = []
            self.active_requests: int = 0
            # Máximo de peticiones en vuelo a la vez. Con peticiones escalonadas
            # no coincide con la concurrencia pedida: si cada una tarda menos
            # que N × separación, las primeras terminan antes de que salgan las
            # últimas. Es la concurrencia que de verdad soportó el motor.
            self.pico_activas: int = 0
            self.total_requests: int = 0
            # Prueba escalonada: {"uid", "niveles", "puntos", "nivel_actual"}.
            # `puntos` son las filas de `runs` ya guardadas de cada nivel, en el
            # mismo formato que lee el histórico. None en una prueba normal.
            self.serie: dict[str, Any] | None = None
            self.monitor: SystemMonitor | None = None
            self.saved_run_id: int | None = None
            # Resumen calculado por el runner al terminar. La interfaz lo lee
            # tal cual en vez de recalcularlo: solo el runner conoce la
            # duración exacta de cada fase.
            self.resumen: dict[str, Any] | None = None
            self.cancel = threading.Event()

    def begin(self, label: str, models: list[str], params: dict[str, Any]) -> str:
        with self.lock:
            self.reset()
            self.run_uid = uuid.uuid4().hex[:12]
            self.label = label
            self.models = list(models)
            self.params = dict(params)
            self.token_counters = {m: 0 for m in models}
            self.started_at = time.time()
            self.status = WARMUP
            self.total_requests = len(models) * int(params.get("concurrency", 1))
            return self.run_uid

    def nuevo_nivel(self, concurrency: int) -> None:
        """Deja el estado listo para medir el siguiente nivel de una serie.

        Borra solo lo que pertenece a un nivel —resultados, curvas, contadores—
        y conserva lo que es de la serie entera: bitácora, warm-up, bandera de
        cancelación y los puntos ya medidos.
        """
        with self.lock:
            self.status = RUNNING
            self.params["concurrency"] = int(concurrency)
            self.measure_t0 = 0.0
            self.finished_at = 0.0
            self.current_phase = FASE_GEN
            self.phase_switch_t = None
            self.token_counters = {m: 0 for m in self.models}
            self.tps_series = []
            self.input_events = []
            self.results = []
            self.pico_activas = 0
            self.total_requests = len(self.models) * int(concurrency)
            self.monitor = None
            self.saved_run_id = None
            self.resumen = None
            if self.serie is not None:
                self.serie["nivel_actual"] = int(concurrency)

    # -- escritura desde los hilos de carga ---------------------------------

    def add_tokens(self, model: str, n: int) -> None:
        with self.lock:
            self.token_counters[model] = self.token_counters.get(model, 0) + n

    def add_result(self, result: RequestResult) -> None:
        with self.lock:
            self.results.append(result)
            if result.prompt_tokens and self.measure_t0:
                inicio = max(result.started_at - self.measure_t0, 0.0)
                fin = inicio + max(result.ttft, 1e-3)
                self.input_events.append(
                    (inicio, fin, result.model, result.prompt_tokens)
                )

    def add_point(self, point: TpsPoint) -> None:
        with self.lock:
            self.tps_series.append(point)

    def note(self, message: str) -> None:
        with self.lock:
            self.log.append((time.time(), message))

    def set_status(self, status: str, error: str = "") -> None:
        with self.lock:
            self.status = status
            if error:
                self.error = error

    def inc_active(self, delta: int) -> None:
        with self.lock:
            self.active_requests += delta
            self.pico_activas = max(self.pico_activas, self.active_requests)

    def set_phase(self, phase: str) -> None:
        """Marca el cambio de fase y deja constancia del instante en la curva."""
        with self.lock:
            self.current_phase = phase
            if phase == FASE_RELECTURA and self.measure_t0:
                self.phase_switch_t = time.time() - self.measure_t0

    # -- lectura desde la interfaz -----------------------------------------

    @property
    def is_busy(self) -> bool:
        return self.status in (WARMUP, RUNNING, REREAD)

    def snapshot(self) -> dict[str, Any]:
        """Copia coherente del estado para pintar la interfaz."""
        with self.lock:
            return {
                "status": self.status,
                "run_uid": self.run_uid,
                "label": self.label,
                "error": self.error,
                "params": dict(self.params),
                "models": list(self.models),
                "started_at": self.started_at,
                "measure_t0": self.measure_t0,
                "finished_at": self.finished_at,
                "current_phase": self.current_phase,
                "phase_switch_t": self.phase_switch_t,
                "warmup_seconds": dict(self.warmup_seconds),
                "tokens": dict(self.token_counters),
                "tps_series": list(self.tps_series),
                "input_events": list(self.input_events),
                "results": list(self.results),
                "log": list(self.log),
                "active": self.active_requests,
                "completed": len(self.results),
                "total": self.total_requests,
                "saved_run_id": self.saved_run_id,
                "resumen": dict(self.resumen) if self.resumen else None,
                "pico_activas": self.pico_activas,
                "serie": (
                    {**self.serie, "puntos": list(self.serie["puntos"])}
                    if self.serie else None
                ),
            }

    def elapsed(self) -> float:
        with self.lock:
            if not self.measure_t0:
                return 0.0
            end = self.finished_at or time.time()
            return max(0.0, end - self.measure_t0)


STATE = BenchState()


def serie_entrada(
    eventos: list[tuple[float, float, str, int]],
    tiempos: list[float],
    modelos: list[str],
) -> tuple[dict[str, list[float]], list[float]]:
    """Reparte los tokens de entrada sobre la rejilla temporal de la curva.

    Cada evento aporta a un intervalo la fracción de tokens proporcional al
    solapamiento entre su ventana de proceso y ese intervalo. Devuelve
    (tokens/s por modelo, tokens/s totales).
    """
    if not tiempos:
        return {m: [] for m in modelos}, []

    por_modelo = {m: [0.0] * len(tiempos) for m in modelos}
    for i, t in enumerate(tiempos):
        # Ancho del intervalo que representa esta muestra.
        t_ini = tiempos[i - 1] if i > 0 else max(t - 1.0, 0.0)
        ancho = max(t - t_ini, 1e-6)
        for ev_ini, ev_fin, modelo, tokens in eventos:
            if modelo not in por_modelo:
                continue
            solape = min(t, ev_fin) - max(t_ini, ev_ini)
            if solape <= 0:
                continue
            duracion = max(ev_fin - ev_ini, 1e-6)
            por_modelo[modelo][i] += tokens * (solape / duracion) / ancho

    total = [sum(por_modelo[m][i] for m in por_modelo) for i in range(len(tiempos))]
    return por_modelo, total


# --------------------------------------------------------------------------
# Agregados finales (requisito 5)
# --------------------------------------------------------------------------

def summarize(
    snapshot: dict[str, Any],
    gen_wall: float,
    reread_wall: float = 0.0,
) -> dict[str, Any]:
    """Resume una corrida terminada, separando las dos fases.

    Tres medidas de velocidad que **no** son la misma cosa:

    * `agg_tps` — tokens generados ÷ duración real de la fase. Es el caudal
      honesto de la máquina: si una petición terminó pronto y dejó la GPU
      ociosa, este número lo refleja.
    * `sum_session_tps` — suma de los tokens/s que percibió cada sesión. Es lo
      que dirían todos los usuarios sumados, y sale igual o mayor que el
      anterior.
    * `tps_per_user` — esa suma repartida entre las sesiones lanzadas. Es lo que
      *experimenta una persona* cuando hay N usuarios a la vez, y es el número
      que se desploma al subir la concurrencia aunque el caudal total suba.

    El divisor de `tps_per_user` son las sesiones **lanzadas**, no las que
    terminaron bien: una petición fallida sí la sufrió un usuario, y esconderla
    del promedio maquillaría el resultado.

    De la fase de relectura sale el `prefill_tps`: allí el prompt es enorme y la
    salida mínima, así que el tiempo se va casi entero en procesar la entrada.

    Los tokens de razonamiento se contabilizan aparte pero **no se descuentan de
    nada**: son tokens que el motor generó de verdad, así que siguen contando en
    `agg_tps`, en `sum_session_tps` y en todo lo demás. El desglose sirve para
    saber en qué se gastó el caudal, no para corregirlo.
    """
    results: list[RequestResult] = snapshot["results"]
    gen = [r for r in results if r.phase == FASE_GEN]
    rel = [r for r in results if r.phase == FASE_RELECTURA]

    ok = [r for r in gen if r.ok]
    fallidas = [r for r in gen if not r.ok]
    rel_ok = [r for r in rel if r.ok]

    prompt_tokens = sum(r.prompt_tokens for r in ok)
    completion_tokens = sum(r.completion_tokens for r in ok)
    wall = max(gen_wall, 1e-9)
    wall_rel = max(reread_wall, 1e-9) if rel else 0.0

    # Sesiones simultáneas de la fase de generación: los "usuarios" de la prueba.
    usuarios = len(gen) or int(snapshot.get("total") or 0) or 1
    suma_sesiones = sum(r.gen_tps for r in ok)

    rel_prompt_tokens = sum(r.prompt_tokens for r in rel_ok)
    rel_completion_tokens = sum(r.completion_tokens for r in rel_ok)

    reasoning_tokens = sum(r.reasoning_tokens for r in ok)
    rel_reasoning_tokens = sum(r.reasoning_tokens for r in rel_ok)
    # Si alguna petición tuvo que estimar el reparto, la cifra global lo hereda.
    reasoning_estimado = any(
        r.reasoning_estimated for r in ok + rel_ok if r.reasoning_tokens
    )

    por_modelo: dict[str, dict[str, Any]] = {}
    for model in snapshot["models"]:
        rs = [r for r in ok if r.model == model]
        rf = [r for r in fallidas if r.model == model]
        rr = [r for r in rel_ok if r.model == model]
        comp = sum(r.completion_tokens for r in rs)
        razona = sum(r.reasoning_tokens for r in rs)
        sesiones_modelo = len([r for r in gen if r.model == model]) or 1
        por_modelo[model] = {
            "model": model,
            "requests": len(rs) + len(rf),
            "ok": len(rs),
            "errores": len(rf),
            "prompt_tokens": sum(r.prompt_tokens for r in rs),
            "completion_tokens": comp,
            "agg_tps": comp / wall,
            "sum_session_tps": sum(r.gen_tps for r in rs),
            "tps_per_user": sum(r.gen_tps for r in rs) / sesiones_modelo,
            "mean_gen_tps": (sum(r.gen_tps for r in rs) / len(rs)) if rs else 0.0,
            "mean_ttft": (sum(r.ttft for r in rs) / len(rs)) if rs else 0.0,
            "mean_prompt_tps": (sum(r.prompt_tps for r in rs) / len(rs)) if rs else 0.0,
            "warmup_seconds": snapshot["warmup_seconds"].get(model, 0.0),
            # --- desglose de razonamiento ---
            "reasoning_tokens": razona,
            "answer_tokens": max(comp - razona, 0),
            "reasoning_share": (razona / comp) if comp else 0.0,
            "reasoning_tps": razona / wall,
            "mean_reasoning_tokens": (razona / len(rs)) if rs else 0.0,
            "reread_reasoning_tokens": sum(r.reasoning_tokens for r in rr),
            # --- fase de relectura ---
            "reread_ok": len(rr),
            "reread_prompt_tokens": sum(r.prompt_tokens for r in rr),
            "prefill_tps": (sum(r.prompt_tokens for r in rr) / wall_rel) if rr else 0.0,
            "mean_prefill_tps": (
                sum(r.prompt_tps for r in rr) / len(rr)
            ) if rr else 0.0,
        }

    return {
        # --- fase 1 · generación ---
        "wall_seconds": gen_wall,
        "gen_wall_seconds": gen_wall,
        "users": usuarios,
        "requests": len(gen),
        "ok": len(ok),
        "errores": len(fallidas),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "agg_tps": completion_tokens / wall,
        "sum_session_tps": suma_sesiones,
        "tps_per_user": suma_sesiones / usuarios,
        "mean_gen_tps": (suma_sesiones / len(ok)) if ok else 0.0,
        "mean_ttft": (sum(r.ttft for r in ok) / len(ok)) if ok else 0.0,
        "p95_ttft": _percentile([r.ttft for r in ok], 95),
        "mean_prompt_tps": (sum(r.prompt_tps for r in ok) / len(ok)) if ok else 0.0,
        # --- desglose de razonamiento (informativo, no altera lo anterior) ---
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": max(completion_tokens - reasoning_tokens, 0),
        "reasoning_share": (
            reasoning_tokens / completion_tokens
        ) if completion_tokens else 0.0,
        "reasoning_tps": reasoning_tokens / wall,
        "reasoning_estimated": reasoning_estimado,
        "reread_reasoning_tokens": rel_reasoning_tokens,
        # --- fase 2 · relectura ---
        "reread_enabled": bool(rel),
        "reread_wall_seconds": reread_wall,
        "reread_requests": len(rel),
        "reread_ok": len(rel_ok),
        "reread_errores": len(rel) - len(rel_ok),
        "reread_prompt_tokens": rel_prompt_tokens,
        "reread_completion_tokens": rel_completion_tokens,
        "prefill_tps": (rel_prompt_tokens / wall_rel) if rel_ok else 0.0,
        "mean_prefill_tps": (
            sum(r.prompt_tps for r in rel_ok) / len(rel_ok)
        ) if rel_ok else 0.0,
        "reread_mean_ttft": (
            sum(r.ttft for r in rel_ok) / len(rel_ok)
        ) if rel_ok else 0.0,
        "por_modelo": por_modelo,
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100.0
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)

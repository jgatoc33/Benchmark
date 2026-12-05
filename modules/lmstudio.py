"""Cliente directo a LM Studio.

Habla con la API tipo OpenAI de LM Studio (`/v1`) sin ninguna capa intermedia:
ni proxy del Firewall, ni Ollama, ni OpenWeb UI. También consulta la API REST
propia de LM Studio (`/api/v0/models`) para saber el tipo y el estado de cada
modelo, y así no ofrecer modelos de *embeddings* en una prueba de generación.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import requests

# Estos sufijos delatan modelos que no generan texto conversacional.
_NON_CHAT_HINTS = ("embed", "embedding", "reranker", "rerank", "whisper")


# --------------------------------------------------------------------------
# Flujos abiertos
# --------------------------------------------------------------------------
#
# Un flujo SSE bloqueado en `recv` no se entera de nada hasta que llega el
# siguiente evento. Si el motor se cuelga —visto en Windows con la Radeon: la
# petición entra al slot y no vuelve a emitir nada— ese evento no llega nunca, y
# comprobar `should_stop()` entre eventos no sirve. Por eso cada flujo se
# registra aquí: cancelar o el vigilante de cuelgues pueden cortar el socket
# desde otro hilo, y el hilo bloqueado despierta con un error que se traduce en
# el motivo registrado.

@dataclass(eq=False)
class _Flujo:
    resp: requests.Response
    motivo: str = ""   # por qué se cortó desde fuera; vacío si no se cortó


_FLUJOS: set[_Flujo] = set()
_FLUJOS_LOCK = threading.Lock()
_ultima_actividad = 0.0


def _marcar_actividad() -> None:
    global _ultima_actividad
    _ultima_actividad = time.time()


def ultima_actividad() -> float:
    """Instante (epoch) del último byte recibido o petición abierta."""
    return _ultima_actividad


def _registrar(resp: requests.Response) -> _Flujo:
    flujo = _Flujo(resp)
    with _FLUJOS_LOCK:
        _FLUJOS.add(flujo)
    _marcar_actividad()
    return flujo


def _soltar(flujo: _Flujo) -> None:
    with _FLUJOS_LOCK:
        _FLUJOS.discard(flujo)


def _cortar_socket(resp: requests.Response) -> None:
    """Cierra de verdad el socket bajo un flujo, desde otro hilo.

    Probado en Windows con un servidor que se cuelga: `shutdown` no despierta
    un `recv` bloqueado, y `resp.close()` se queda esperando el candado del
    `BufferedReader` que tiene tomado el propio hilo bloqueado. Lo que sí
    funciona es soltar las dos referencias al socket —el objeto y su
    `SocketIO`—, que dispara el cierre real; el hilo despierta con un error al
    instante. `shutdown` se mantiene delante porque en macOS/Linux es lo que
    despierta.
    """
    raw = resp.raw
    lector = getattr(getattr(raw, "_fp", None), "fp", None)
    socket_io = getattr(lector, "raw", None)
    sock = getattr(socket_io, "_sock", None) or getattr(
        getattr(raw, "_connection", None), "sock", None
    )
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    for cerrable in (sock, socket_io):
        try:
            if cerrable is not None:
                cerrable.close()
        except Exception:
            pass


def abortar_flujos(motivo: str) -> int:
    """Corta todos los flujos abiertos. Devuelve cuántos había."""
    with _FLUJOS_LOCK:
        flujos = list(_FLUJOS)
    for flujo in flujos:
        flujo.motivo = motivo
        # Sin `resp.close()` aquí: bloquearía este hilo. El `with` de
        # `stream_completion` cierra la respuesta al salir.
        _cortar_socket(flujo.resp)
    return len(flujos)


def _root(base_url: str) -> str:
    """De `http://host:12345/v1` obtiene `http://host:12345`."""
    url = (base_url or "").rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url


def _headers(api_key: str) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key or 'lm-studio'}",
    }


@dataclass
class ModelInfo:
    id: str
    kind: str = "llm"          # llm | vlm | embeddings | desconocido
    state: str = "desconocido"  # loaded | not-loaded | desconocido
    arch: str = ""
    max_context: int | None = None
    quant: str = ""

    @property
    def is_chat(self) -> bool:
        if self.kind in ("embeddings", "reranker"):
            return False
        low = self.id.lower()
        return not any(h in low for h in _NON_CHAT_HINTS)

    @property
    def loaded(self) -> bool:
        return self.state == "loaded"


def list_models(base_url: str, api_key: str, timeout: float = 15.0) -> list[ModelInfo]:
    """Lista los modelos publicados por LM Studio.

    Usa `/api/v0/models` (trae tipo, estado, arquitectura y contexto). Si esa
    ruta no existe en la versión instalada, cae a `/v1/models`, que solo trae
    los identificadores.
    """
    root = _root(base_url)
    try:
        resp = requests.get(
            f"{root}/api/v0/models", headers=_headers(api_key), timeout=timeout
        )
        resp.raise_for_status()
        rows = resp.json().get("data", [])
        out = []
        for row in rows:
            out.append(
                ModelInfo(
                    id=row.get("id", ""),
                    kind=row.get("type", "desconocido"),
                    state=row.get("state", "desconocido"),
                    arch=row.get("arch", "") or "",
                    max_context=row.get("max_context_length"),
                    quant=row.get("quantization", "") or "",
                )
            )
        if out:
            return out
    except (requests.RequestException, ValueError, KeyError):
        pass

    resp = requests.get(
        f"{root}/v1/models", headers=_headers(api_key), timeout=timeout
    )
    resp.raise_for_status()
    return [ModelInfo(id=row.get("id", "")) for row in resp.json().get("data", [])]


def ping(base_url: str, api_key: str, timeout: float = 8.0) -> tuple[bool, str]:
    """Comprueba la conexión. Devuelve (ok, mensaje legible)."""
    try:
        models = list_models(base_url, api_key, timeout=timeout)
    except requests.RequestException as exc:
        return False, f"Sin respuesta: {exc}"
    except ValueError as exc:
        return False, f"Respuesta no válida: {exc}"
    chat = [m for m in models if m.is_chat]
    cargados = [m for m in chat if m.loaded]
    return True, (
        f"{len(models)} modelos publicados · {len(chat)} aptos para chat · "
        f"{len(cargados)} ya cargados en memoria"
    )


@dataclass
class RequestResult:
    """Métricas de una sola petición de generación."""

    model: str
    index: int
    # "generacion" = prompt corto, salida larga  -> mide generation throughput
    # "relectura"  = prompt largo, salida mínima -> mide prompt processing
    phase: str = "generacion"
    ok: bool = False
    error: str = ""
    started_at: float = 0.0
    ttft: float = 0.0            # tiempo hasta el primer token (s)
    gen_seconds: float = 0.0     # del primer al último token (s)
    total_seconds: float = 0.0   # extremo a extremo (s)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Parte de `completion_tokens` que el modelo gastó pensando antes de
    # responder. LM Studio lo informa en
    # `usage.completion_tokens_details.reasoning_tokens`. NO se resta de
    # ninguna métrica de velocidad: son tokens generados de verdad y el motor
    # trabajó para producirlos. Es un desglose, no una corrección.
    reasoning_tokens: int = 0
    reasoning_estimated: bool = False
    finish_reason: str = ""
    tokens_estimated: bool = False  # True si LM Studio no devolvió `usage`
    text: str = ""
    # Los modelos de razonamiento escriben aquí antes que en `text`, y con un
    # `max_tokens` ajustado pueden no llegar nunca a `text`. Se guarda aparte
    # porque para la fase de relectura sirve igual: es texto real que el modelo
    # produjo y que hay que volver a digerir.
    reasoning_text: str = ""

    @property
    def texto_util(self) -> str:
        """Lo que se le puede devolver al modelo en la segunda fase."""
        return self.text.strip() or self.reasoning_text.strip()

    @property
    def gen_tps(self) -> float:
        """Tokens por segundo de generación de esta sesión de usuario."""
        return self.completion_tokens / self.gen_seconds if self.gen_seconds > 0 else 0.0

    @property
    def answer_tokens(self) -> int:
        """Tokens que fueron a la respuesta visible, no al razonamiento."""
        return max(self.completion_tokens - self.reasoning_tokens, 0)

    @property
    def reasoning_share(self) -> float:
        """Fracción de lo generado que se fue en pensar (0.0 – 1.0)."""
        if self.completion_tokens <= 0:
            return 0.0
        return min(self.reasoning_tokens / self.completion_tokens, 1.0)

    @property
    def prompt_tps(self) -> float:
        """Velocidad aproximada de prompt processing.

        Se deriva del TTFT. Bajo concurrencia el TTFT incluye tiempo de cola,
        así que este número baja aunque el motor procese igual de rápido: hay
        que leerlo como *latencia percibida*, no como capacidad bruta.
        """
        return self.prompt_tokens / self.ttft if self.ttft > 0 else 0.0

    def as_row(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "index": self.index,
            "phase": self.phase,
            "ok": self.ok,
            "error": self.error,
            "started_at": self.started_at,
            "ttft": self.ttft,
            "gen_seconds": self.gen_seconds,
            "total_seconds": self.total_seconds,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "answer_tokens": self.answer_tokens,
            "reasoning_share": self.reasoning_share,
            "gen_tps": self.gen_tps,
            "prompt_tps": self.prompt_tps,
            "finish_reason": self.finish_reason,
            "tokens_estimated": self.tokens_estimated,
        }


def _iter_sse(resp: requests.Response) -> Iterable[dict[str, Any]]:
    """Convierte el flujo SSE de LM Studio en diccionarios."""
    # LM Studio responde `text/event-stream` sin `charset`, y ante eso
    # `requests` asume ISO-8859-1: «canción» llegaba como «canciÃ³n», y ese
    # texto corrupto era el que se reenviaba en la fase de relectura.
    resp.encoding = "utf-8"
    for raw in resp.iter_lines(decode_unicode=True):
        _marcar_actividad()
        if not raw:
            continue
        if raw.startswith("data:"):
            payload = raw[5:].strip()
            if payload == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                continue


def stream_completion(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    index: int = 0,
    phase: str = "generacion",
    max_tokens: int = 300,
    temperature: float = 0.7,
    timeout: float = 600.0,
    on_token: Callable[[str, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> RequestResult:
    """Ejecuta una generación en streaming y mide su rendimiento.

    `on_token(model, n)` se llama en cada fragmento recibido para que el
    monitor en vivo pueda contar tokens sin esperar al final de la petición.
    `should_stop()` permite abortar una prueba a medias.
    """
    result = RequestResult(
        model=model, index=index, phase=phase, started_at=time.time()
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t0 = time.perf_counter()
    t_first: float | None = None
    t_last = t0
    chunks = 0
    trozos_razonamiento = 0
    pieces: list[str] = []
    razonamiento: list[str] = []

    flujo: _Flujo | None = None
    # Lanzar una petición también cuenta como actividad: si LM Studio tarda en
    # devolver las cabeceras, el vigilante no debe medir desde la anterior.
    _marcar_actividad()
    try:
        with requests.post(
            f"{_root(base_url)}/v1/chat/completions",
            headers=_headers(api_key),
            json=body,
            stream=True,
            timeout=(10.0, timeout),
        ) as resp:
            if resp.status_code >= 400:
                result.error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                result.total_seconds = time.perf_counter() - t0
                return result

            flujo = _registrar(resp)
            try:
                for event in _iter_sse(resp):
                    if flujo.motivo or (should_stop is not None and should_stop()):
                        result.error = flujo.motivo or "cancelada"
                        break

                    usage = event.get("usage")
                    if usage:
                        result.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        result.completion_tokens = int(usage.get("completion_tokens") or 0)
                        detalle = usage.get("completion_tokens_details") or {}
                        if detalle.get("reasoning_tokens") is not None:
                            result.reasoning_tokens = int(detalle["reasoning_tokens"])
                            result.reasoning_estimated = False

                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        # Los modelos con razonamiento (gpt-oss, qwen3) emiten
                        # `reasoning_content`; cuenta como token generado.
                        piece = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        if piece or reasoning:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            t_last = now
                            chunks += 1
                            if piece:
                                pieces.append(piece)
                            if reasoning:
                                razonamiento.append(reasoning)
                                trozos_razonamiento += 1
                            if on_token is not None:
                                on_token(model, 1)
                        if choice.get("finish_reason"):
                            result.finish_reason = choice["finish_reason"]
            finally:
                _soltar(flujo)

        # Un corte desde fuera puede acabar el flujo sin excepción: el iterador
        # simplemente termina. Sin esto pasaría por una respuesta vacía.
        if flujo.motivo and not result.error:
            result.error = flujo.motivo

        end = time.perf_counter()
        result.total_seconds = end - t0
        if t_first is not None:
            result.ttft = t_first - t0
            # Del primer token al último: excluye el arranque, que es lo que
            # queremos para medir velocidad de generación pura.
            result.gen_seconds = max(t_last - t_first, 1e-9)
        else:
            result.ttft = result.total_seconds
            result.gen_seconds = 0.0

        if result.completion_tokens == 0 and chunks:
            result.completion_tokens = chunks
            result.tokens_estimated = True

        # Respaldo: si LM Studio no informó `reasoning_tokens` pero sí emitió
        # `reasoning_content`, se cuentan los fragmentos. Es una aproximación
        # (un fragmento ≈ un token) y queda marcada como tal.
        if result.reasoning_tokens == 0 and trozos_razonamiento:
            result.reasoning_tokens = min(
                trozos_razonamiento, result.completion_tokens or trozos_razonamiento
            )
            result.reasoning_estimated = True

        result.text = "".join(pieces)
        result.reasoning_text = "".join(razonamiento)
        result.ok = not result.error and result.completion_tokens > 0
        if not result.ok and not result.error:
            result.error = "el modelo no generó tokens"
    except Exception as exc:
        # No solo `RequestException`: un evento con forma inesperada o un
        # socket cortado a mano pueden lanzar otra cosa, y una excepción que
        # escape de aquí se pierde dentro del pool de hilos del runner.
        result.total_seconds = time.perf_counter() - t0
        motivo = flujo.motivo if flujo is not None else ""
        result.error = motivo or f"{type(exc).__name__}: {exc}"

    return result


def warmup(
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 600.0,
) -> tuple[bool, float, str]:
    """Fuerza la carga del modelo con una petición mínima.

    Devuelve (ok, segundos, error). Ese tiempo es, en la práctica, el coste de
    cargar los pesos desde disco: si no se descuenta, contamina la primera
    medición de la prueba.

    El éxito se juzga por que el servidor respondiera sin error de transporte,
    no por que generara tokens: con un tope tan bajo hay modelos que cortan por
    longitud antes de emitir contenido, y aun así el modelo ya quedó cargado,
    que es lo único que busca el warm-up.
    """
    t0 = time.perf_counter()
    res = stream_completion(
        base_url,
        api_key,
        model,
        "Responde únicamente: ok",
        max_tokens=8,
        temperature=0.0,
        timeout=timeout,
    )
    transporte_ok = not res.error or res.error == "el modelo no generó tokens"
    return transporte_ok, time.perf_counter() - t0, res.error


def chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.3,
    max_tokens: int = 1500,
    timeout: float = 300.0,
):
    """Generador de texto para el asistente de análisis (requisito 8).

    Solo emite `content`. Los modelos de razonamiento (gemma-4, gpt-oss, qwen3)
    escriben antes en `reasoning_content`, y si el tope de tokens se agota ahí
    la respuesta llega vacía: en ese caso se devuelve un aviso explicando qué
    pasó, en vez de dejar el chat en blanco sin motivo aparente.
    """
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    contenido = 0
    razonamiento = 0
    with requests.post(
        f"{_root(base_url)}/v1/chat/completions",
        headers=_headers(api_key),
        json=body,
        stream=True,
        timeout=(10.0, timeout),
    ) as resp:
        if resp.status_code >= 400:
            yield f"\n\n**Error del modelo** — HTTP {resp.status_code}: {resp.text[:300]}"
            return
        for event in _iter_sse(resp):
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    contenido += 1
                    yield piece
                elif delta.get("reasoning_content"):
                    razonamiento += 1

    if contenido == 0:
        if razonamiento:
            yield (
                f"⚠️ `{model}` es un modelo de razonamiento y agotó sus "
                f"{max_tokens} tokens pensando, sin llegar a escribir la "
                "respuesta.\n\nSube **Tokens máximos de respuesta** en "
                "⚙️ Configuración, o elige un modelo sin cadena de razonamiento."
            )
        else:
            yield f"⚠️ `{model}` no devolvió texto alguno."

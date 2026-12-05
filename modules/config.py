"""Configuración persistente del banco de pruebas.

Se guarda en `config.json` junto a la app. No contiene secretos: la contraseña
SSH de la Mac se lee siempre de la variable de entorno `MAC_TECSINFO_PASS`.

**Perfiles por destino.** La misma consola mide la Mac remota o esta propia
máquina Windows, y cada destino necesita su URL, su clave y su modelo de
asistente: los catálogos de modelos no coinciden entre máquinas. Esos valores
viven en `perfiles[<objetivo>]` y `load()` los superpone sobre el nivel
superior, así que el resto del código sigue leyendo `cfg["base_url"]` sin
enterarse de que hay perfiles.

La compatibilidad hacia atrás es deliberada: un `config.json` anterior no tiene
ni `objetivo` ni `perfiles`, se resuelve a `mac` con perfil vacío y los valores
de nivel superior quedan exactamente como estaban. La instalación de la Mac no
cambia de comportamiento por actualizar este archivo.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"
DATA_DIR = BASE_DIR / "data"

_LOCK = threading.RLock()

# Prompts de carga. Cada uno busca un perfil distinto de trabajo:
#   corto  -> mide sobre todo latencia de arranque (TTFT)
#   medio  -> equilibrio típico de un asistente
#   largo  -> castiga el prompt processing (contexto grande)
PROMPT_PRESETS: dict[str, str] = {
    "Corto · latencia": (
        "Responde en un solo párrafo: ¿qué es un SIEM y para qué sirve "
        "en un centro de operaciones de seguridad?"
    ),
    "Medio · asistente": (
        "Eres un analista de ciberseguridad. Explica paso a paso cómo "
        "investigarías una alerta de inicio de sesión sospechoso desde una IP "
        "extranjera en una cuenta de administrador de dominio. Incluye qué "
        "evidencia recolectarías, en qué orden, qué preguntas te harías y "
        "cómo decidirías si es un falso positivo. Sé concreto y ordenado."
    ),
    "Largo · prompt processing": (
        "A continuación tienes un extracto de política interna. Léelo completo "
        "y luego resume sus obligaciones en una lista numerada.\n\n"
        + (
            "La organización debe mantener un inventario actualizado de activos "
            "de información, clasificarlos según su criticidad y asignar un "
            "responsable nominal a cada uno. Los accesos se otorgan bajo el "
            "principio de mínimo privilegio y se revisan trimestralmente. Todo "
            "acceso privilegiado exige segundo factor de autenticación y queda "
            "registrado en la bitácora central de auditoría, que se conserva por "
            "un mínimo de doce meses en almacenamiento inmutable. Los incidentes "
            "se clasifican en cuatro niveles de severidad y el nivel crítico "
            "obliga a notificar a la alta dirección dentro de la primera hora. "
        )
        * 12
    ),
}

# --------------------------------------------------------------------------
# Destinos de prueba
# --------------------------------------------------------------------------

# `sonda` dice de dónde salen memoria, CPU, consumo y temperatura:
#   macmon  -> proceso de larga vida en la Mac; da vatios y grados
#   psutil  -> lectura local en proceso; Windows no expone consumo ni grados
#   ninguna -> hueco reservado, todavía sin implementar
OBJETIVOS: dict[str, dict[str, Any]] = {
    "mac": {
        "etiqueta": "🍎 macOS · Mac Studio (remoto)",
        "sonda": "macmon",
        "implementado": True,
        "resumen": (
            "LM Studio en la Mac Studio. Consumo y temperatura reales con "
            "macmon, y la memoria sale de esa misma lectura."
        ),
    },
    "windows": {
        "etiqueta": "🪟 Windows · esta máquina (local)",
        "sonda": "psutil",
        "implementado": True,
        "resumen": (
            "LM Studio en este mismo equipo. Memoria y CPU con psutil, sin SSH "
            "de por medio. Windows no expone sensores de consumo ni de "
            "temperatura sin instalar un controlador, así que esas métricas "
            "quedan sin medir en lugar de rellenarse con estimaciones."
        ),
    },
    "linux": {
        "etiqueta": "🐧 Linux · próximamente",
        "sonda": "ninguna",
        "implementado": False,
        "resumen": (
            "Hueco reservado. Queda por decidir de dónde salen consumo y "
            "temperatura: RAPL en `/sys/class/powercap` para el paquete, "
            "`nvidia-smi` si hay GPU dedicada."
        ),
    },
}

OBJETIVO_POR_DEFECTO = "mac"

# Claves que cambian de una máquina a otra. El resto de la configuración
# —parámetros de la prueba, intervalo de muestreo— es global a propósito: para
# comparar dos máquinas hay que medirlas con los mismos parámetros.
# La excepción es `default_reread`: en Windows la Radeon no aguanta dos prompts
# largos procesándose a la vez, así que allí la fase 2 arranca apagada sin
# tocar lo que tenga guardado la Mac.
CLAVES_PERFIL: tuple[str, ...] = (
    "default_reread",
    "base_url",
    "api_key",
    "assistant_model",
    "remote_monitor_enabled",
    "remote_host",
    "remote_user",
    "remote_pass_env",
)

# Valores de arranque de cada perfil. El de `mac` va vacío a propósito: sus
# valores son los de nivel superior, que es donde ya estaban.
PERFILES_DEFECTO: dict[str, dict[str, Any]] = {
    "mac": {},
    "windows": {
        "base_url": "http://127.0.0.1:12345/v1",
        "api_key": "lm-studio",
        "assistant_model": "",
        "remote_monitor_enabled": False,
        "default_reread": False,
    },
    "linux": {
        "base_url": "http://127.0.0.1:12345/v1",
        "api_key": "lm-studio",
        "assistant_model": "",
        "remote_monitor_enabled": False,
    },
}


DEFAULTS: dict[str, Any] = {
    # --- Destino de la prueba ---
    "objetivo": OBJETIVO_POR_DEFECTO,
    "perfiles": {},
    # --- Conexión al motor de inferencia ---
    "base_url": "http://192.168.10.7:12345/v1",
    "api_key": "lm-studio",
    "request_timeout": 600,
    # --- Parámetros por defecto de la prueba ---
    "default_concurrency": 3,
    "default_max_tokens": 300,
    "default_prompt_name": "Medio · asistente",
    "warmup": True,
    "default_reread": False,         # fase 2 · relectura; se guarda por destino
    "temperature": 0.7,
    "sample_interval": 1.0,
    # --- Solo destino Windows (Radeon): ver `runner._vigilante` ---
    "default_stagger_s": 1.0,        # segundos entre peticiones (1–10), ambas fases
    "stall_timeout_s": 120,          # sin eventos con peticiones en vuelo = colgado
    "default_ramp": False,           # prueba escalonada 1→128
    "default_ramp_levels": [1, 2, 4, 8, 16, 32, 64, 128],
    # --- Consumo eléctrico y temperatura (macmon en la Mac) ---
    "power_enabled": True,
    "power_strip_refresh": 4.0,   # cada cuánto se repinta la barra de cabecera
    # --- Asistente de análisis (requisitos 8 y 9) ---
    "assistant_model": "",
    "assistant_temperature": 0.3,
    # Holgado a propósito: los modelos de razonamiento gastan buena parte del
    # presupuesto pensando antes de escribir una sola palabra de respuesta.
    "assistant_max_tokens": 3000,
    # --- Monitor de RAM remoto (cuando la app no corre en la Mac) ---
    "remote_monitor_enabled": False,
    "remote_host": "192.168.10.7",
    "remote_user": "desarrollo",
    "remote_pass_env": "MAC_TECSINFO_PASS",
}


def _read() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _normalizar_objetivo(valor: Any) -> str:
    """Un objetivo desconocido en el archivo no debe dejar la app inservible."""
    texto = str(valor or "").strip().lower()
    return texto if texto in OBJETIVOS else OBJETIVO_POR_DEFECTO


def _perfil_de(cfg: dict[str, Any], objetivo: str) -> dict[str, Any]:
    """Perfil efectivo: los valores de arranque, pisados por lo guardado."""
    guardados = (cfg.get("perfiles") or {}).get(objetivo) or {}
    perfil = dict(PERFILES_DEFECTO.get(objetivo, {}))
    perfil.update({k: v for k, v in guardados.items() if k in CLAVES_PERFIL})
    return perfil


def load() -> dict[str, Any]:
    """Devuelve la configuración completa, rellenando lo que falte.

    Las claves del perfil activo se superponen al nivel superior, así que
    `cfg["base_url"]` ya apunta a la máquina elegida en el selector y ningún
    otro módulo necesita saber que existen perfiles.
    """
    with _LOCK:
        cfg = dict(DEFAULTS)
        cfg.update(_read())
        objetivo = _normalizar_objetivo(cfg.get("objetivo"))
        cfg["objetivo"] = objetivo
        cfg["sonda"] = OBJETIVOS[objetivo]["sonda"]
        cfg.update(_perfil_de(cfg, objetivo))
        # La variable de entorno manda sobre todo: es la vía para apuntar a
        # otro motor sin tocar el archivo.
        env_url = os.environ.get("LMSTUDIO_BASE_URL")
        if env_url:
            cfg["base_url"] = env_url.rstrip("/")
        return cfg


def save(updates: dict[str, Any]) -> dict[str, Any]:
    """Mezcla `updates` sobre lo guardado y persiste. Devuelve la config final.

    Las claves de `CLAVES_PERFIL` se desvían al perfil activo: guardar la URL
    de Windows no puede pisar la de la Mac.
    """
    with _LOCK:
        current = dict(DEFAULTS)
        current.update(_read())
        objetivo = _normalizar_objetivo(
            updates.get("objetivo", current.get("objetivo"))
        )
        current["objetivo"] = objetivo

        del_perfil = {k: v for k, v in updates.items() if k in CLAVES_PERFIL}
        globales = {
            k: v for k, v in updates.items()
            if k not in CLAVES_PERFIL and k != "objetivo"
        }
        current.update(globales)
        if del_perfil:
            perfiles = dict(current.get("perfiles") or {})
            perfil = dict(perfiles.get(objetivo) or {})
            perfil.update(del_perfil)
            perfiles[objetivo] = perfil
            current["perfiles"] = perfiles
            # El nivel superior se mantiene en sintonía con el perfil de la Mac
            # para que este `config.json` siga siendo legible por la versión
            # anterior de la app, que solo mira ahí.
            if objetivo == OBJETIVO_POR_DEFECTO:
                current.update(del_perfil)

        current.pop("sonda", None)   # se deriva del objetivo, no se guarda
        CONFIG_PATH.write_text(
            json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return current


def objetivo_actual() -> str:
    return _normalizar_objetivo(_read().get("objetivo"))


def meta_objetivo(objetivo: str | None = None) -> dict[str, Any]:
    """Metadatos del destino: etiqueta, sonda y si está implementado."""
    return OBJETIVOS[_normalizar_objetivo(objetivo or objetivo_actual())]


def remote_password() -> str | None:
    """Contraseña SSH desde el entorno. Nunca se guarda en config.json."""
    cfg = load()
    return os.environ.get(cfg.get("remote_pass_env") or "MAC_TECSINFO_PASS") or None


def descripcion_maquina(cfg: dict[str, Any]) -> str:
    """Etiqueta corta de la máquina medida, para guardarla con cada corrida.

    Sin esto, comparar en el histórico una corrida de la Mac con una de Windows
    no significaría nada: son dos máquinas distintas en la misma tabla.
    """
    import platform
    import socket
    from urllib.parse import urlparse

    objetivo = _normalizar_objetivo(cfg.get("objetivo"))
    url = cfg.get("base_url") or ""
    host = urlparse(url if "//" in url else f"http://{url}").hostname or ""

    if objetivo == "mac":
        return f"Mac · {host}" if host else "Mac"
    try:
        equipo = socket.gethostname()
    except OSError:
        equipo = "local"
    # En Windows `platform.processor()` devuelve la cadena larga del modelo;
    # con el nombre del equipo delante identifica la máquina de sobra.
    procesador = platform.processor() or platform.machine() or ""
    return f"{equipo} · {procesador}".strip(" ·") or equipo


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR

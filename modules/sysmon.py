"""Monitor de memoria, CPU, consumo y temperatura del servidor de inferencia.

**Fuente única: `macmon`.** El mismo flujo que ya alimenta la barra de consumo
(`power.LIVE`) trae también memoria, swap y uso de CPU, así que se usa para
todo. Eso evita abrir una conexión SSH por segundo solo para `vm_stat`: hay un
proceso en la Mac y una lectura por muestra, no dos.

Los backends antiguos quedan como **respaldo**, y solo se activan si macmon no
entrega datos:

* **local** — `psutil`, cuando la app corre en la misma máquina que LM Studio.
  Aporta además el RSS de los procesos de LM Studio, que macmon no da.
* **remoto** — SSH con `paramiko` ejecutando `vm_stat` y `sysctl`.

Si no hay ninguno, el monitor arranca en modo `no_disponible` y lo dice en
pantalla en vez de inventar cifras.

**Cuando el destino no es macOS** (selector de la barra lateral) no hay macmon
que esperar y se va directo a `psutil`. Ahí eso no es un respaldo pobre sino la
mejor fuente que existe: da memoria, CPU, `load average` y el RSS de los
procesos de LM Studio. Lo que no da es consumo ni temperatura, que quedan sin
medir.
"""

from __future__ import annotations

import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

try:
    import psutil
except ImportError:  # pragma: no cover - psutil está en requirements
    psutil = None  # type: ignore[assignment]

GB = 1024 ** 3

# Procesos que sostienen la inferencia en LM Studio. Es un indicador, no una
# medida exacta: sumar el RSS de varios procesos cuenta dos veces la memoria
# que comparten. La cifra fiable de consumo es siempre `ram_used_gb`.
_ENGINE_HINTS = ("lm studio", "lmstudio", "llama-server", "llama_server", "lms ")


def _host_of(base_url: str) -> str:
    parsed = urlparse(base_url if "//" in base_url else f"http://{base_url}")
    return parsed.hostname or ""


def _local_addresses() -> set[str]:
    addrs = {"127.0.0.1", "localhost", "::1", socket.gethostname().lower()}
    if psutil is not None:
        for nic in psutil.net_if_addrs().values():
            for entry in nic:
                if entry.address:
                    addrs.add(entry.address.split("%")[0])
    return addrs


def target_is_local(base_url: str) -> bool:
    """¿LM Studio corre en esta misma máquina?"""
    host = _host_of(base_url).lower()
    if not host:
        return False
    return host in {a.lower() for a in _local_addresses()}


@dataclass
class Sample:
    t: float = 0.0                  # segundos desde el inicio de la prueba
    ts: float = 0.0                 # epoch
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0
    swap_used_gb: float = 0.0
    cpu_percent: float | None = None
    load1: float | None = None
    engine_rss_gb: float | None = None
    # Consumo y temperatura, tomados de la sonda de `power.LIVE`. Van aquí para
    # que cada punto de la curva lleve su vatiaje y su temperatura del mismo
    # instante, sin una segunda serie temporal que luego habría que alinear.
    power_cpu_w: float | None = None
    power_gpu_w: float | None = None
    power_ane_w: float | None = None
    power_total_w: float | None = None
    power_sys_w: float | None = None
    cpu_temp_c: float | None = None
    gpu_temp_c: float | None = None
    fan_rpm: float | None = None
    gpu_usage_pct: float | None = None
    # VRAM dedicada de la GPU. En la Mac se quedan en None: allí la memoria es
    # unificada y ya está contada en `ram_used_gb`.
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None

    def as_row(self) -> dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------
# Backend local (psutil)
# --------------------------------------------------------------------------

def _rss_por_ps(pids: list[int]) -> int:
    """RSS en bytes según `ps`, para procesos que psutil no puede leer.

    En macOS psutil no entrega la memoria de procesos de otro usuario (LM Studio
    corre en una cuenta y el banco en otra); `ps` sí. En Windows no hay `ps` y
    devuelve 0.
    """
    try:
        salida = subprocess.run(
            ["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(int(x) for x in salida.split() if x.isdigit()) * 1024


def _read_local() -> Sample:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    engine = 0.0
    found = False
    sin_permiso: list[int] = []
    for proc in psutil.process_iter(["name", "exe", "memory_info"]):
        try:
            # Hay que mirar la ruta completa, no solo el nombre: los procesos
            # de inferencia de LM Studio se llaman `Python`, `node` o similar,
            # y lo único que los delata es vivir dentro de `LM Studio.app`.
            aguja = " ".join(
                filter(None, [proc.info.get("name"), proc.info.get("exe")])
            ).lower()
            if any(h.strip() in aguja for h in _ENGINE_HINTS):
                mem = proc.info.get("memory_info")
                if mem:
                    engine += mem.rss
                    found = True
                else:
                    sin_permiso.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if sin_permiso:
        otros = _rss_por_ps(sin_permiso)
        if otros:
            engine += otros
            found = True
    try:
        load1 = psutil.getloadavg()[0]
    except (AttributeError, OSError):
        load1 = None
    return Sample(
        ram_used_gb=(vm.total - vm.available) / GB,
        ram_total_gb=vm.total / GB,
        ram_percent=100.0 * (vm.total - vm.available) / vm.total,
        swap_used_gb=sw.used / GB,
        cpu_percent=psutil.cpu_percent(interval=None),
        load1=load1,
        engine_rss_gb=engine / GB if found else None,
    )


# --------------------------------------------------------------------------
# Backend remoto (SSH a macOS)
# --------------------------------------------------------------------------

_REMOTE_CMD = (
    "sysctl -n hw.memsize; echo '---'; "
    "vm_stat; echo '---'; "
    "sysctl -n vm.loadavg; echo '---'; "
    "sysctl -n vm.swapusage; echo '---'; "
    "ps -Axo rss=,comm= | grep -i -e 'LM Studio' -e 'llama-server' | grep -v grep"
)


def _parse_vm_stat(text: str) -> tuple[dict[str, int], int]:
    page_size = 4096
    head = re.search(r"page size of (\d+) bytes", text)
    if head:
        page_size = int(head.group(1))
    pages: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r'"?([^":]+)"?:\s+(\d+)\.', line.strip())
        if m:
            pages[m.group(1).strip().lower()] = int(m.group(2))
    return pages, page_size


class _RemoteReader:
    """Lector SSH reutilizable. Abre una sola conexión y la mantiene."""

    def __init__(self, host: str, user: str, password: str) -> None:
        import paramiko  # importación diferida: solo se usa en modo remoto

        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self._client.connect(
            hostname=host,
            username=user,
            password=password,
            look_for_keys=False,
            allow_agent=False,
            timeout=15,
        )

    def read(self) -> Sample:
        _in, out, _err = self._client.exec_command(_REMOTE_CMD, timeout=20)
        raw = out.read().decode("utf-8", "replace")
        blocks = raw.split("---")
        total = int(blocks[0].strip() or 0)
        pages, page_size = _parse_vm_stat(blocks[1] if len(blocks) > 1 else "")

        # "Memoria usada" al estilo del Monitor de Actividad de macOS.
        used_pages = (
            pages.get("pages active", 0)
            + pages.get("pages wired down", 0)
            + pages.get("pages occupied by compressor", 0)
        )
        used = used_pages * page_size

        load1 = None
        if len(blocks) > 2:
            nums = re.findall(r"[\d.]+", blocks[2])
            if nums:
                load1 = float(nums[0])

        swap_used = 0.0
        if len(blocks) > 3:
            m = re.search(r"used\s*=\s*([\d.]+)([MGK])", blocks[3])
            if m:
                mult = {"K": 1 / 1024 / 1024, "M": 1 / 1024, "G": 1.0}[m.group(2)]
                swap_used = float(m.group(1)) * mult

        engine = None
        if len(blocks) > 4 and blocks[4].strip():
            kb = sum(
                int(m) for m in re.findall(r"^\s*(\d+)\s", blocks[4], re.MULTILINE)
            )
            engine = kb * 1024 / GB

        return Sample(
            ram_used_gb=used / GB,
            ram_total_gb=total / GB,
            ram_percent=100.0 * used / total if total else 0.0,
            swap_used_gb=swap_used,
            cpu_percent=None,   # requeriría `top -l`, demasiado caro a 1 Hz
            load1=load1,
            engine_rss_gb=engine,
        )

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Monitor
# --------------------------------------------------------------------------

def _adjuntar_potencia(sample: Sample, p: Any) -> None:
    """Copia consumo y temperatura de una lectura de la sonda a la muestra."""
    sample.power_cpu_w = p.cpu_w
    sample.power_gpu_w = p.gpu_w
    sample.power_ane_w = p.ane_w
    sample.power_total_w = p.total_w
    sample.power_sys_w = p.sys_w
    sample.cpu_temp_c = p.cpu_temp_c
    sample.gpu_temp_c = p.gpu_temp_c
    sample.fan_rpm = p.fan_rpm
    # `getattr` porque las sondas antiguas no traen estos campos: macmon no da
    # VRAM (memoria unificada) y no debe inventarse un cero.
    sample.gpu_usage_pct = getattr(p, "gpu_usage_pct", None)
    sample.vram_used_gb = getattr(p, "vram_used_gb", None)
    sample.vram_total_gb = getattr(p, "vram_total_gb", None)


class SystemMonitor:
    """Muestrea el sistema en un hilo aparte mientras dura la prueba."""

    def __init__(self, base_url: str, cfg: dict[str, Any], interval: float = 1.0):
        self.interval = max(0.25, float(interval))
        self.samples: list[Sample] = []
        self.mode = "no_disponible"
        self.note = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reader: _RemoteReader | None = None
        self._t0 = 0.0

        self._cfg = dict(cfg)
        self._base_url = base_url
        self._respaldo_listo = False

        from . import power

        objetivo = cfg.get("objetivo", "mac")
        self._usa_macmon = objetivo == "mac" and bool(cfg.get("power_enabled", True))

        if self._usa_macmon:
            # macmon es la fuente por defecto en la Mac. No se abre nada aquí:
            # la sonda ya está corriendo o se levanta sola, y el respaldo solo
            # se construye si de verdad hace falta.
            power.LIVE.ensure(cfg)
            self.mode = "macmon"
            self.note = "macmon: memoria, CPU, consumo y temperatura en una lectura."
        elif objetivo == "mac":
            self.note = "Medición de consumo desactivada; usando el respaldo."
            self._preparar_respaldo()
        else:
            # Fuera de macOS no hay macmon que esperar, así que se va directo
            # a psutil. Aquí eso no es un respaldo pobre sino la mejor fuente
            # disponible: aporta además el RSS de los procesos de LM Studio y
            # el load average, que macmon ni siquiera expone.
            power.LIVE.ensure(cfg)   # sonda ligera para la barra de cabecera
            self._preparar_respaldo()

    def _preparar_respaldo(self) -> None:
        """Levanta el lector antiguo (psutil o vm_stat) solo si se necesita."""
        if self._respaldo_listo:
            return
        self._respaldo_listo = True
        cfg = self._cfg

        if target_is_local(self._base_url) and psutil is not None:
            self.mode = "local"
            self.note = "psutil sobre el propio servidor de inferencia."
            return

        if cfg.get("remote_monitor_enabled"):
            from . import config as config_mod

            password = config_mod.remote_password()
            if not password:
                self.mode = "no_disponible"
                self.note = (
                    f"Sin macmon y la variable `{cfg.get('remote_pass_env')}` "
                    f"está vacía."
                )
                return
            try:
                self._reader = _RemoteReader(
                    str(cfg.get("remote_host")),
                    str(cfg.get("remote_user")),
                    password,
                )
                self.mode = "remoto"
                self.note = f"Respaldo: SSH a {cfg.get('remote_host')} (vm_stat)."
            except Exception as exc:  # paramiko lanza varios tipos
                self.mode = "no_disponible"
                self.note = f"No se pudo abrir el SSH: {exc}"
        else:
            self.mode = "no_disponible"
            self.note = (
                "LM Studio está en otra máquina y el monitor remoto está "
                "desactivado. Actívalo en ⚙️ Configuración para ver la RAM real."
            )

    # -- ciclo de vida ------------------------------------------------------

    def start(self) -> None:
        if self.mode == "no_disponible":
            return
        self._t0 = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def _loop(self) -> None:
        if psutil is not None:
            psutil.cpu_percent(interval=None)  # cebar el contador por si acaso
        fallos_macmon = 0
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                sample = self._leer(fallos_macmon)
                if sample is None:
                    fallos_macmon += 1
                    # Tras unos segundos sin datos, se enciende el respaldo.
                    if fallos_macmon == 5:
                        self._preparar_respaldo()
                else:
                    sample.ts = time.time()
                    sample.t = sample.ts - self._t0
                    with self._lock:
                        self.samples.append(sample)
            except Exception as exc:
                self.note = f"Fallo al muestrear: {exc}"
            self._stop.wait(max(0.0, self.interval - (time.perf_counter() - started)))

    def _leer(self, fallos: int) -> Sample | None:
        """Una muestra. macmon primero; el lector antiguo solo si hace falta."""
        from . import power

        if not self._usa_macmon:
            return self._leer_respaldo()

        p = power.LIVE.fresca(antiguedad_max=10.0)
        if p is not None and p.ram_total_gb:
            sample = Sample(
                ram_used_gb=p.ram_used_gb or 0.0,
                ram_total_gb=p.ram_total_gb,
                ram_percent=(
                    100.0 * (p.ram_used_gb or 0.0) / p.ram_total_gb
                    if p.ram_total_gb else 0.0
                ),
                cpu_percent=p.cpu_usage_pct,
            )
            _adjuntar_potencia(sample, p)
            if self.mode not in ("macmon",):
                self.mode = "macmon"
                self.note = (
                    "macmon: memoria, CPU, consumo y temperatura en una lectura."
                )
            return sample

        # Sin macmon: respaldo.
        if not self._respaldo_listo:
            return None if fallos < 5 else self._leer_respaldo()
        return self._leer_respaldo()

    def _leer_respaldo(self) -> Sample | None:
        if self.mode == "local":
            sample = _read_local()
        elif self._reader is not None:
            sample = self._reader.read()
        else:
            return None
        from . import power

        p = power.LIVE.fresca(antiguedad_max=10.0)
        if p is not None:
            _adjuntar_potencia(sample, p)
        return sample

    # -- lectura ------------------------------------------------------------

    def snapshot(self) -> list[Sample]:
        with self._lock:
            return list(self.samples)

    def latest(self) -> Sample | None:
        with self._lock:
            return self.samples[-1] if self.samples else None

    def peak_ram_gb(self) -> float:
        return max((s.ram_used_gb for s in self.snapshot()), default=0.0)

    def peak_cpu(self) -> float | None:
        vals = [s.cpu_percent for s in self.snapshot() if s.cpu_percent is not None]
        return max(vals) if vals else None

    def total_ram_gb(self) -> float:
        last = self.latest()
        return last.ram_total_gb if last else 0.0

    def peak_vram_gb(self) -> float | None:
        vals = self._serie("vram_used_gb")
        return max(vals) if vals else None

    def total_vram_gb(self) -> float | None:
        """Capacidad de la tarjeta. Es constante, así que basta la última."""
        vals = self._serie("vram_total_gb")
        return vals[-1] if vals else None

    def gpu_uso_medio(self) -> float | None:
        vals = self._serie("gpu_usage_pct")
        return sum(vals) / len(vals) if vals else None

    def gpu_uso_pico(self) -> float | None:
        vals = self._serie("gpu_usage_pct")
        return max(vals) if vals else None

    # -- consumo y temperatura ---------------------------------------------

    def _serie(self, campo: str) -> list[float]:
        return [
            v for v in (getattr(s, campo) for s in self.snapshot()) if v is not None
        ]

    def energia_julios(self) -> float:
        """Integra la potencia a lo largo de la prueba (regla del trapecio).

        Se integra de verdad en vez de multiplicar media por duración: las
        muestras no llegan a intervalos perfectamente regulares, y en pruebas
        cortas ese descuadre se nota.
        """
        muestras = [s for s in self.snapshot() if s.power_total_w is not None]
        if len(muestras) < 2:
            return 0.0
        julios = 0.0
        for anterior, actual in zip(muestras, muestras[1:]):
            dt = actual.t - anterior.t
            if 0 < dt < 60:  # ignora huecos absurdos por reconexión
                julios += (anterior.power_total_w + actual.power_total_w) / 2.0 * dt
        return julios

    def potencia_media_w(self) -> float | None:
        vals = self._serie("power_total_w")
        return sum(vals) / len(vals) if vals else None

    def potencia_pico_w(self) -> float | None:
        vals = self._serie("power_total_w")
        return max(vals) if vals else None

    def gpu_media_w(self) -> float | None:
        vals = self._serie("power_gpu_w")
        return sum(vals) / len(vals) if vals else None

    def temp_pico(self, campo: str) -> float | None:
        vals = self._serie(campo)
        return max(vals) if vals else None

    def temp_media(self, campo: str) -> float | None:
        vals = self._serie(campo)
        return sum(vals) / len(vals) if vals else None

    def fan_pico(self) -> float | None:
        vals = self._serie("fan_rpm")
        return max(vals) if vals else None

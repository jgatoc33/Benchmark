"""Consumo eléctrico y temperatura del Mac Studio.

**Fuente principal: `macmon`** (https://github.com/vladkens/macmon), instalado en
`~/bin/macmon` de la Mac. Se eligió frente a `powermetrics` por dos razones:
no necesita `sudo` —así no hay que guardar contraseñas ni tocar `sudoers`— y sí
expone temperatura en grados, que `powermetrics` no da en esta máquina (el
sampler `smc` no existe en macOS 26).

**Respaldo: `powermetrics`**, solo en modo remoto, donde hay contraseña
disponible para `sudo -S`. Da potencia pero no temperatura.

Dos detalles que condicionan el diseño:

* macmon calcula la potencia **por diferencia entre muestras**, así que la
  primera sale en cero. Hay que descartarla.
* Por eso, y para no pagar el arranque del proceso en cada lectura, se mantiene
  **un único proceso de larga vida** cuya salida se va leyendo. Ese mismo flujo
  alimenta tanto la barra en vivo de la cabecera como el muestreo de las
  pruebas: un solo proceso en la Mac, no dos.

**Windows: `psutil` + `Core Temp` + `ADL`.** Cuando el destino es esta máquina,
la sonda junta tres fuentes, todas dentro del propio proceso —ni subprocesos ni
SSH—:

* `psutil` — memoria del sistema y uso de CPU.
* `Core Temp` — vatios del paquete de CPU y temperatura por núcleo, leídos de
  su memoria compartida (ver `modules/coretemp.py`). Core Temp ya carga el
  controlador que hace falta para los MSR; aquí solo se lee lo que publica.
* `ADL` — vatios, uso, VRAM y temperatura de la GPU AMD, leídos de
  `atiadlxx.dll`, la librería del propio driver (ver `modules/amdgpu.py`). Esta
  no necesita que haya ninguna aplicación abierta.

Las dos últimas son opcionales y se detectan en cada vuelta: lo que falte queda
en `None`, que la interfaz pinta como un guion, y el modo de la sonda lista las
fuentes que sí estaban (`coretemp+adl`, `adl`, `coretemp`, `psutil`).

`total_w` suma CPU y GPU. Con la inferencia corriendo en la tarjeta, quedarse
solo con el paquete de CPU dejaría fuera la mayor parte del consumo.

Se midieron las alternativas antes de decidirlo: no hay GPU NVIDIA (luego no
hay `nvidia-smi`), `MSAcpi_ThermalZoneTemperature` responde «Incompatible» —lo
normal en un equipo de sobremesa— y el contador `\\GPU Engine(*)` tarda del
orden de cinco segundos por lectura, más que el propio intervalo de muestreo.
Pagar eso metería en la medición justo el ruido de cliente contra el que avisa
la consola. La lectura de Core Temp, en cambio, cuesta 27 µs.

**No es la misma magnitud que en la Mac.** Core Temp da la potencia del paquete
de CPU (RAPL); macmon da CPU+GPU+ANE del SoC entero. Ninguna de las dos es el
consumo de la pared y no son intercambiables, por eso cada corrida guarda su
`power_source` y el histórico avisa antes de compararlas.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

GB = 1024 ** 3


def es_modo_local(modo: str) -> bool:
    """¿Este modo de sonda es el de la máquina local (psutil y sus añadidos)?

    Los modos locales se nombran listando las fuentes activas —`coretemp+adl`,
    `adl`, `coretemp`, `psutil`—, así que la interfaz no puede compararlos con
    una constante fija y pregunta aquí.
    """
    return modo == "psutil" or "coretemp" in modo or "adl" in modo


# Rutas donde buscar macmon en la Mac, en orden de preferencia.
RUTAS_MACMON = (
    "$HOME/bin/macmon",
    "/opt/homebrew/bin/macmon",
    "/usr/local/bin/macmon",
)


@dataclass
class PowerSample:
    """Una lectura instantánea de consumo y temperatura."""

    ts: float = 0.0
    cpu_w: float | None = None
    gpu_w: float | None = None
    ane_w: float | None = None
    ram_w: float | None = None
    total_w: float | None = None      # CPU + GPU + ANE
    sys_w: float | None = None        # consumo del sistema completo
    cpu_temp_c: float | None = None
    gpu_temp_c: float | None = None
    fan_rpm: float | None = None
    fan_max_rpm: float | None = None
    thermal_pressure: str | None = None
    gpu_freq_mhz: float | None = None
    # Uso en porcentaje y memoria. macmon ya los trae, así que la cabecera
    # puede pintarlos sin depender del muestreo por SSH de `vm_stat`.
    cpu_usage_pct: float | None = None
    gpu_usage_pct: float | None = None
    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    # Solo los rellena Core Temp en Windows. `cpu_temp_c` guarda la media entre
    # núcleos —lo mismo que informa macmon— y estos dos dan el núcleo más
    # caliente y el punto en que el procesador se estrangularía.
    cpu_temp_max_c: float | None = None
    tj_max_c: float | None = None
    # VRAM dedicada de la GPU. En la Mac no aplica: la memoria es unificada y
    # ya sale en `ram_used_gb`, así que ahí se quedan en None.
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    gpu_temp_hotspot_c: float | None = None

    @property
    def util(self) -> bool:
        """¿Trae algo aprovechable? La primera muestra de macmon viene en cero."""
        return self.total_w is not None or self.cpu_temp_c is not None

    def as_row(self) -> dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------
# Parseo
# --------------------------------------------------------------------------

def parse_macmon(linea: str) -> PowerSample | None:
    """Convierte una línea JSON de `macmon pipe` en una muestra."""
    linea = linea.strip()
    if not linea.startswith("{"):
        return None
    try:
        d = json.loads(linea)
    except json.JSONDecodeError:
        return None

    temp = d.get("temp") or {}
    ventiladores = d.get("fans") or []
    rpm = max((f.get("rpm") or 0) for f in ventiladores) if ventiladores else None
    rpm_max = max((f.get("max_rpm") or 0) for f in ventiladores) if ventiladores else None

    # macmon expresa el uso como fracción 0–1; aquí se pasa a porcentaje.
    mem = d.get("memory") or {}
    cpu_uso = d.get("cpu_usage_pct")
    gpu_uso = d.get("gpu_active_ratio")

    return PowerSample(
        ts=time.time(),
        cpu_w=d.get("cpu_power"),
        gpu_w=d.get("gpu_power"),
        ane_w=d.get("ane_power"),
        ram_w=d.get("ram_power"),
        total_w=d.get("all_power"),
        sys_w=d.get("sys_power"),
        cpu_temp_c=temp.get("cpu_temp_avg"),
        gpu_temp_c=temp.get("gpu_temp_avg"),
        fan_rpm=rpm or None,
        fan_max_rpm=rpm_max or None,
        gpu_freq_mhz=d.get("gpu_freq_mhz"),
        cpu_usage_pct=(cpu_uso * 100.0) if cpu_uso is not None else None,
        gpu_usage_pct=(gpu_uso * 100.0) if gpu_uso is not None else None,
        ram_used_gb=(mem.get("ram_usage") / GB) if mem.get("ram_usage") else None,
        ram_total_gb=(mem.get("ram_total") / GB) if mem.get("ram_total") else None,
    )


_RE_POTENCIA = re.compile(r"^(CPU|GPU|ANE|Combined) Power[^:]*:\s+([\d.]+)\s*mW", re.M)
_RE_PRESION = re.compile(r"Current pressure level:\s*(\w+)")


def parse_powermetrics(bloque: str) -> PowerSample | None:
    """Convierte un bloque de texto de `powermetrics` en una muestra.

    Ojo: cuando el sampler `gpu_power` también está activo, «GPU Power» aparece
    dos veces. Se queda con la primera, la del bloque de resumen.
    """
    valores: dict[str, float] = {}
    for etiqueta, mw in _RE_POTENCIA.findall(bloque):
        valores.setdefault(etiqueta, float(mw) / 1000.0)
    if not valores:
        return None
    presion = _RE_PRESION.search(bloque)
    return PowerSample(
        ts=time.time(),
        cpu_w=valores.get("CPU"),
        gpu_w=valores.get("GPU"),
        ane_w=valores.get("ANE"),
        total_w=valores.get("Combined"),
        thermal_pressure=presion.group(1) if presion else None,
    )


# --------------------------------------------------------------------------
# Sonda de larga vida
# --------------------------------------------------------------------------

class LiveProbe:
    """Mantiene un flujo abierto y guarda siempre la última lectura.

    Vive como singleton de módulo por la misma razón que `bench_state`:
    Streamlit re-ejecuta el script en cada interacción y un objeto creado en el
    script se perdería en cada clic, dejando procesos huérfanos en la Mac.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._latest: PowerSample | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._client = None
        self._proc = None
        # macmon | powermetrics | psutil | no_disponible | detenido
        self.mode = "detenido"
        self.note = ""
        self.muestras = 0
        self._cfg_firma: tuple | None = None
        # macmon calcula la potencia por diferencia y su primera muestra sale
        # en cero; la sonda de psutil no tiene ese problema y su primera
        # lectura ya es buena.
        self._descartar_primera = True

    # -- arranque ----------------------------------------------------------

    def ensure(self, cfg: dict[str, Any]) -> None:
        """Arranca la sonda si no está corriendo. Idempotente y barata."""
        objetivo = cfg.get("objetivo", "mac")
        # `power_enabled` es la casilla de «medir vatios y grados», que solo
        # tiene sentido donde hay sensores. En Windows la sonda sigue haciendo
        # falta para la memoria y la CPU de la cabecera, así que no la apaga.
        if objetivo == "mac" and not cfg.get("power_enabled", True):
            return
        firma = (
            objetivo,
            cfg.get("base_url"), cfg.get("remote_host"), cfg.get("remote_user"),
            bool(cfg.get("remote_monitor_enabled")),
        )
        with self._lock:
            vivo = self._thread is not None and self._thread.is_alive()
            if vivo and firma == self._cfg_firma:
                return
            if vivo:
                # Cambió la configuración: se reinicia contra el destino nuevo.
                self._detener_sin_lock()
            self._cfg_firma = firma
            # Cada arranque empieza de cero: si no, la última lectura de la
            # máquina anterior seguiría en pantalla mientras la nueva sonda
            # despierta, y el descarte de la primera muestra no volvería a
            # aplicarse nunca tras un cambio de destino.
            self._latest = None
            self.muestras = 0
            self._descartar_primera = True
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._bucle, args=(dict(cfg),), daemon=True
            )
            self._thread.start()

    def _bucle(self, cfg: dict[str, Any]) -> None:
        try:
            objetivo = cfg.get("objetivo", "mac")
            if objetivo == "windows":
                self._psutil(cfg)
                return
            if objetivo == "linux":
                with self._lock:
                    self.mode = "no_disponible"
                    self.note = (
                        "El destino Linux todavía no tiene sonda implementada."
                    )
                return

            # Destino macOS: el reparto lo decide dónde corre LM Studio.
            from .sysmon import target_is_local

            if target_is_local(cfg.get("base_url", "")):
                self._local(cfg)
            else:
                self._remoto(cfg)
        except Exception as exc:
            with self._lock:
                self.mode = "no_disponible"
                self.note = f"{type(exc).__name__}: {exc}"

    # -- backend local (la app corre en la Mac) ----------------------------

    def _local(self, cfg: dict[str, Any]) -> None:
        import os
        import shutil
        import subprocess

        ruta = None
        for candidata in RUTAS_MACMON:
            expandida = os.path.expandvars(os.path.expanduser(candidata))
            if os.access(expandida, os.X_OK):
                ruta = expandida
                break
        if ruta is None:
            ruta = shutil.which("macmon")
        if ruta is None:
            with self._lock:
                self.mode = "no_disponible"
                self.note = (
                    "macmon no está instalado en esta máquina. Descárgalo de "
                    "github.com/vladkens/macmon y déjalo en ~/bin/macmon."
                )
            return

        with self._lock:
            self.mode = "macmon"
            self.note = f"macmon local ({ruta})"

        self._proc = subprocess.Popen(
            [ruta, "pipe", "-s", "0", "-i", "1000"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        try:
            for linea in self._proc.stdout:  # type: ignore[union-attr]
                if self._stop.is_set():
                    break
                self._guardar(parse_macmon(linea))
        finally:
            self._matar_proceso()

    # -- backend Windows (la app y LM Studio corren en el mismo equipo) ----

    def _psutil(self, cfg: dict[str, Any]) -> None:
        """Memoria y CPU con psutil, más consumo y grados si Core Temp está.

        Deliberadamente barata: `virtual_memory()`, `cpu_percent()` y una
        lectura de memoria compartida por segundo, las tres dentro de este
        proceso. Medido: 27 µs la de Core Temp. La prueba que se está midiendo
        no debe competir con su propio instrumento.

        Core Temp es **opcional**. Si está abierto hay vatios y temperatura; si
        no, se sigue midiendo memoria y CPU y esas columnas quedan sin medir,
        que es distinto de valer cero. El modo se recalcula en cada vuelta, así
        que abrir o cerrar Core Temp a mitad de una prueba se nota solo.
        """
        try:
            import psutil
        except ImportError:
            with self._lock:
                self.mode = "no_disponible"
                self.note = "psutil no está instalado; sin memoria ni CPU en vivo."
            return

        from . import amdgpu, coretemp

        with self._lock:
            self._descartar_primera = False
        self._anotar_modo_local(coretemp.leer() is not None,
                                amdgpu.leer() is not None)

        # `cpu_percent(interval=None)` mide desde la llamada anterior: la
        # primera devolvería el promedio desde el arranque del proceso.
        psutil.cpu_percent(interval=None)
        intervalo = max(0.25, float(cfg.get("sample_interval", 1.0)))
        self._stop.wait(intervalo)

        fuentes = None
        try:
            while not self._stop.is_set():
                vm = psutil.virtual_memory()
                muestra = PowerSample(
                    ts=time.time(),
                    cpu_usage_pct=psutil.cpu_percent(interval=None),
                    ram_used_gb=(vm.total - vm.available) / GB,
                    ram_total_gb=vm.total / GB,
                )

                cpu = coretemp.leer()
                if cpu is not None:
                    muestra.cpu_w = cpu.power_w
                    muestra.cpu_temp_c = cpu.cpu_temp_c
                    muestra.cpu_temp_max_c = cpu.cpu_temp_max_c
                    muestra.tj_max_c = cpu.tj_max_c

                gpu = amdgpu.leer()
                if gpu is not None:
                    muestra.gpu_w = gpu.power_w
                    muestra.gpu_usage_pct = gpu.usage_pct
                    muestra.gpu_temp_c = gpu.temp_c
                    muestra.gpu_temp_hotspot_c = gpu.temp_hotspot_c
                    muestra.fan_rpm = gpu.fan_rpm
                    muestra.vram_used_gb = gpu.vram_used_gb
                    muestra.vram_total_gb = gpu.vram_total_gb

                # `total_w` es lo que integra la energía y alimenta el mJ por
                # token, así que suma lo que de verdad se haya podido medir.
                # Con la inferencia en la tarjeta, quedarse solo con la CPU
                # dejaría fuera la mayor parte del consumo. Si no hay ninguna
                # de las dos se queda en None: sin medir, no en cero.
                partes = [w for w in (muestra.cpu_w, muestra.gpu_w) if w is not None]
                muestra.total_w = sum(partes) if partes else None

                ahora = (cpu is not None, gpu is not None)
                if ahora != fuentes:
                    fuentes = ahora
                    self._anotar_modo_local(*ahora)

                self._guardar(muestra)
                self._stop.wait(intervalo)
        finally:
            amdgpu.cerrar()

    def _anotar_modo_local(self, con_cpu: bool, con_gpu: bool) -> None:
        """Deja dicho de dónde salen los datos, que es lo que se guarda luego
        en `power_source` de cada corrida.

        El nombre del modo lista las fuentes activas, para que en el histórico
        se distinga una corrida medida solo con CPU de otra que además tenía la
        GPU: no son el mismo consumo ni comparables entre sí.
        """
        with self._lock:
            partes = ["coretemp"] if con_cpu else []
            if con_gpu:
                partes.append("adl")
            self.mode = "+".join(partes) if partes else "psutil"

            detalle = ["psutil: memoria y CPU"]
            if con_cpu:
                detalle.append("Core Temp: vatios del paquete de CPU y grados por núcleo")
            if con_gpu:
                detalle.append("ADL: vatios, uso, VRAM y temperatura de la GPU AMD")
            self.note = " · ".join(detalle) + "."
            if not con_cpu:
                self.note += " Core Temp no está en marcha."
            if not con_gpu:
                self.note += " Sin telemetría de GPU AMD."

    # -- backend remoto (la app corre en Windows) --------------------------

    def _remoto(self, cfg: dict[str, Any]) -> None:
        from . import config as config_mod

        password = config_mod.remote_password()
        host = str(cfg.get("remote_host") or "")
        user = str(cfg.get("remote_user") or "")
        if not (password and host and user):
            with self._lock:
                self.mode = "no_disponible"
                self.note = (
                    "LM Studio es remoto y no hay credencial SSH: define "
                    f"`{cfg.get('remote_pass_env')}` para medir consumo."
                )
            return

        import paramiko

        cliente = paramiko.SSHClient()
        cliente.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        cliente.connect(
            hostname=host, username=user, password=password,
            look_for_keys=False, allow_agent=False, timeout=15,
        )
        self._client = cliente

        ruta = self._buscar_macmon_remoto(cliente)
        if ruta:
            with self._lock:
                self.mode = "macmon"
                self.note = f"macmon por SSH ({ruta})"
            self._leer_macmon_remoto(cliente, ruta)
        else:
            with self._lock:
                self.mode = "powermetrics"
                self.note = "macmon no está en la Mac; usando powermetrics con sudo"
            self._leer_powermetrics_remoto(cliente, password)

    @staticmethod
    def _buscar_macmon_remoto(cliente) -> str | None:
        prueba = " || ".join(f"test -x {r} && echo {r}" for r in RUTAS_MACMON)
        _i, out, _e = cliente.exec_command(
            f"{prueba} || command -v macmon", timeout=20
        )
        ruta = out.read().decode("utf-8", "replace").strip().splitlines()
        return ruta[0].strip() if ruta and ruta[0].strip() else None

    def _leer_macmon_remoto(self, cliente, ruta: str) -> None:
        _i, out, _e = cliente.exec_command(f"{ruta} pipe -s 0 -i 1000", timeout=None)
        canal = out.channel
        canal.settimeout(30)
        buffer = ""
        while not self._stop.is_set():
            try:
                trozo = canal.recv(65536).decode("utf-8", "replace")
            except Exception:
                break
            if not trozo:
                break
            buffer += trozo
            while "\n" in buffer:
                linea, buffer = buffer.split("\n", 1)
                self._guardar(parse_macmon(linea))
        canal.close()

    def _leer_powermetrics_remoto(self, cliente, password: str) -> None:
        cmd = (
            "sudo -S -k -p '' powermetrics "
            "--samplers cpu_power,gpu_power,ane_power,thermal -n 0 -i 1000 -b 1"
        )
        entrada, out, _e = cliente.exec_command(cmd, timeout=None)
        entrada.write(password + "\n")
        entrada.flush()
        canal = out.channel
        canal.settimeout(30)
        buffer = ""
        while not self._stop.is_set():
            try:
                trozo = canal.recv(65536).decode("utf-8", "replace")
            except Exception:
                break
            if not trozo:
                break
            buffer += trozo
            # Cada muestra termina cuando empieza la siguiente cabecera.
            while "*** Sampled system activity" in buffer[1:]:
                corte = buffer.index("*** Sampled system activity", 1)
                self._guardar(parse_powermetrics(buffer[:corte]))
                buffer = buffer[corte:]
        canal.close()

    # -- estado ------------------------------------------------------------

    def _guardar(self, muestra: PowerSample | None) -> None:
        if muestra is None:
            return
        with self._lock:
            self.muestras += 1
            # La primera lectura de macmon sale en cero porque se calcula por
            # diferencia: se descarta para no ensuciar medias ni picos. La
            # sonda de psutil no la descarta, porque su primera lectura ya es
            # válida y ahí `util` siempre sería falso (nunca hay vatios).
            if self._descartar_primera and self.muestras == 1 and not muestra.util:
                return
            self._latest = muestra

    def latest(self) -> PowerSample | None:
        with self._lock:
            return self._latest

    def fresca(self, antiguedad_max: float = 15.0) -> PowerSample | None:
        """La última lectura, solo si no está rancia."""
        m = self.latest()
        if m and (time.time() - m.ts) <= antiguedad_max:
            return m
        return None

    def estado(self) -> tuple[str, str]:
        with self._lock:
            return self.mode, self.note

    # -- parada ------------------------------------------------------------

    def _matar_proceso(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                pass
            self._proc = None

    def _detener_sin_lock(self) -> None:
        self._stop.set()
        self._matar_proceso()
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        self.mode = "detenido"

    def stop(self) -> None:
        with self._lock:
            self._detener_sin_lock()


LIVE = LiveProbe()

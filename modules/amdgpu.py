"""Telemetría de GPU AMD en Windows, leída de `atiadlxx.dll` (ADL).

ADL es la librería del propio driver de AMD: viene con Adrenalin y vive en
`System32`. **No depende de que ninguna aplicación esté abierta**, que es la
diferencia importante frente a Core Temp: aquí no hay que acordarse de dejar
nada corriendo.

De la GPU se sacan cuatro cosas que la consola no tenía en Windows: potencia en
vatios, VRAM ocupada, porcentaje de uso y temperatura. Con eso la medición de
energía deja de ser solo del procesador — que es lo que importa ahora que la
inferencia corre en la tarjeta y no en la CPU.

**Cómo se identificaron los sensores.** `ADL2_New_QueryPMLogData_Get` devuelve
un vector de 256 sensores sin nombres: solo índices, y cuáles están soportados
depende de la tarjeta. Los del enum documentado de ADL encajaron a la primera
—índice 40 = 2 y 41 = 16 son generación y ancho del PCIe, que coinciden con la
ranura ×16—, pero la potencia no estaba donde dice el SDK (`ASIC_POWER`, 23, no
está soportado en RDNA4). Así que se identificó midiendo: se tomó una línea
base en reposo, se lanzó una generación en la GPU y se miró qué se movía.

    índice    reposo     bajo carga     conclusión
         1      37         3405         reloj GFX (MHz)
        19       2 %        100 %       uso de GPU
        73      24          120         potencia (W)
        14    1115         1297         ventilador (rpm)
         8      48           52         temperatura de borde (°C)
        27      50           65         temperatura de hotspot (°C)

Medido en una Radeon RX 9060 XT con el driver 32.0.31041. **En otra tarjeta los
índices pueden no coincidir**, así que cada lectura pasa por un filtro de
plausibilidad: un valor fuera de rango se descarta y se informa como no medido,
en vez de colarse en el histórico como si fuera bueno.

La VRAM no sale de ahí sino de `ADL2_Adapter_DedicatedVRAMUsage_Get`, que da
megabytes de memoria dedicada en uso. Cuidado con `ADL2_Adapter_VRAMUsage_Get`,
que suena parecido pero devuelve el total comprometido incluyendo memoria del
sistema (en esta máquina, 249 GB) y no sirve para esto.

Coste medido: 10 ms inicializar una vez, y **2.6 ms por lectura**. A una
muestra por segundo es el 0.26 % de un núcleo.
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import POINTER, byref, c_char, c_int, c_longlong, c_void_p
from dataclasses import dataclass

ADL_OK = 0
ADL_MAX_PATH = 256
ADL_PMLOG_MAX_SENSORS = 256
VENDOR_AMD = 1002
MB = 1024 ** 2

# Índices de sensor. Los que trae el enum documentado de ADL van comentados con
# su nombre oficial; los identificados a mano llevan la evidencia arriba.
SENSOR_RELOJ_GFX = 1          # PMLOG_CLK_GFXCLK
SENSOR_TEMP_BORDE = 8         # PMLOG_TEMPERATURE_EDGE
SENSOR_TEMP_MEMORIA = 9       # PMLOG_TEMPERATURE_MEM
SENSOR_VENTILADOR_RPM = 14    # PMLOG_FAN_RPM
SENSOR_USO_GFX = 19           # PMLOG_INFO_ACTIVITY_GFX
SENSOR_TEMP_HOTSPOT = 27      # PMLOG_TEMPERATURE_HOTSPOT
SENSOR_POTENCIA = 73          # identificado por comportamiento (ver arriba)

# Rangos de cordura. No son límites físicos sino un cedazo para que un índice
# que signifique otra cosa en otra tarjeta no pase por bueno.
RANGOS = {
    SENSOR_POTENCIA: (0, 1000),        # vatios
    SENSOR_USO_GFX: (0, 100),          # por ciento
    SENSOR_TEMP_BORDE: (0, 150),       # °C
    SENSOR_TEMP_HOTSPOT: (0, 150),
    SENSOR_TEMP_MEMORIA: (0, 150),
    SENSOR_VENTILADOR_RPM: (0, 10000),
    SENSOR_RELOJ_GFX: (0, 10000),      # MHz
}


class _AdapterInfo(ctypes.Structure):
    _fields_ = [
        ("iSize", c_int), ("iAdapterIndex", c_int),
        ("strUDID", c_char * ADL_MAX_PATH),
        ("iBusNumber", c_int), ("iDeviceNumber", c_int),
        ("iFunctionNumber", c_int), ("iVendorID", c_int),
        ("strAdapterName", c_char * ADL_MAX_PATH),
        ("strDisplayName", c_char * ADL_MAX_PATH),
        ("iPresent", c_int), ("iExist", c_int),
        ("strDriverPath", c_char * ADL_MAX_PATH),
        ("strDriverPathExt", c_char * ADL_MAX_PATH),
        ("strPNPString", c_char * ADL_MAX_PATH),
        ("iOSDisplayIndex", c_int),
    ]


class _SingleSensor(ctypes.Structure):
    _fields_ = [("supported", c_int), ("value", c_int)]


class _PMLogDataOutput(ctypes.Structure):
    _fields_ = [("size", c_int),
                ("sensors", _SingleSensor * ADL_PMLOG_MAX_SENSORS)]


class _MemoryInfo2(ctypes.Structure):
    _fields_ = [
        ("iMemorySize", c_longlong), ("strMemoryType", c_char * ADL_MAX_PATH),
        ("iMemoryBandwidth", c_longlong), ("iHyperMemorySize", c_longlong),
        ("iInvisibleMemorySize", c_longlong), ("iVisibleMemorySize", c_longlong),
    ]


_MALLOC = ctypes.CFUNCTYPE(c_void_p, c_int)


@_MALLOC
def _reservar(tamano: int) -> int:
    """ADL pide memoria por callback para devolver la lista de adaptadores."""
    return ctypes.cast(ctypes.create_string_buffer(tamano), c_void_p).value


@dataclass
class LecturaGPU:
    """Una lectura. `None` en un campo significa que no se pudo medir."""

    nombre: str = ""
    power_w: float | None = None
    usage_pct: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    temp_c: float | None = None           # borde; es la comparable con macmon
    temp_hotspot_c: float | None = None
    temp_mem_c: float | None = None
    fan_rpm: float | None = None
    clock_mhz: float | None = None

    @property
    def vram_libre_gb(self) -> float | None:
        if self.vram_used_gb is None or self.vram_total_gb is None:
            return None
        return max(self.vram_total_gb - self.vram_used_gb, 0.0)


class _SondaADL:
    """Mantiene un contexto de ADL vivo. Inicializar cuesta 10 ms; leer, 2.6."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._adl = None
        self._ctx: c_void_p | None = None
        self._indice: int | None = None
        self._nombre = ""
        self._vram_total_gb: float | None = None
        self._intentado = False
        self._motivo = ""

    # -- arranque ----------------------------------------------------------

    def _abrir(self) -> bool:
        if self._ctx is not None:
            return True
        if self._intentado:
            return False
        self._intentado = True
        try:
            adl = ctypes.CDLL("atiadlxx.dll")
        except OSError:
            self._motivo = (
                "No hay `atiadlxx.dll`: esta máquina no tiene driver de AMD "
                "instalado, así que no hay GPU AMD que medir."
            )
            return False

        ctx = c_void_p()
        try:
            if adl.ADL2_Main_Control_Create(_reservar, 1, byref(ctx)) != ADL_OK:
                self._motivo = "ADL no se pudo inicializar."
                return False
        except AttributeError:
            self._motivo = "`atiadlxx.dll` no expone ADL2; driver muy antiguo."
            return False

        self._adl, self._ctx = adl, ctx
        if not self._elegir_adaptador():
            self._cerrar()
            return False
        return True

    def _elegir_adaptador(self) -> bool:
        """Se queda con el primer adaptador AMD que devuelva sensores.

        Un mismo chip aparece repetido, una entrada por salida de vídeo, así
        que hay que probar de verdad en vez de fiarse de la primera fila.
        """
        adl, ctx = self._adl, self._ctx
        n = c_int(0)
        if adl.ADL2_Adapter_NumberOfAdapters_Get(ctx, byref(n)) != ADL_OK or n.value <= 0:
            self._motivo = "ADL no encuentra adaptadores."
            return False

        buffer = (_AdapterInfo * n.value)()
        for fila in buffer:
            fila.iSize = ctypes.sizeof(_AdapterInfo)
        if adl.ADL2_Adapter_AdapterInfo_Get(ctx, buffer, ctypes.sizeof(buffer)) != ADL_OK:
            self._motivo = "ADL no devolvió información de los adaptadores."
            return False

        for fila in buffer:
            if not fila.iExist or fila.iVendorID != VENDOR_AMD:
                continue
            salida = _PMLogDataOutput()
            if adl.ADL2_New_QueryPMLogData_Get(
                ctx, fila.iAdapterIndex, byref(salida)
            ) != ADL_OK:
                continue
            if not any(s.supported for s in salida.sensors):
                continue
            self._indice = fila.iAdapterIndex
            self._nombre = fila.strAdapterName.decode("latin-1", "replace").strip()
            self._vram_total_gb = self._leer_vram_total()
            return True

        self._motivo = "Hay driver de AMD pero ninguna GPU publica sensores."
        return False

    def _leer_vram_total(self) -> float | None:
        info = _MemoryInfo2()
        try:
            if self._adl.ADL2_Adapter_MemoryInfo2_Get(
                self._ctx, self._indice, byref(info)
            ) == ADL_OK and info.iMemorySize > 0:
                return info.iMemorySize / (1024 ** 3)
        except AttributeError:
            pass
        return None

    def _cerrar(self) -> None:
        if self._adl is not None and self._ctx is not None:
            try:
                self._adl.ADL2_Main_Control_Destroy(self._ctx)
            except Exception:
                pass
        self._adl, self._ctx, self._indice = None, None, None

    # -- lectura -----------------------------------------------------------

    @staticmethod
    def _cordura(indice: int, valor: int) -> float | None:
        bajo, alto = RANGOS.get(indice, (None, None))
        if bajo is None:
            return float(valor)
        return float(valor) if bajo <= valor <= alto else None

    def leer(self) -> LecturaGPU | None:
        with self._lock:
            if not self._abrir():
                return None
            adl, ctx, idx = self._adl, self._ctx, self._indice

            salida = _PMLogDataOutput()
            try:
                if adl.ADL2_New_QueryPMLogData_Get(ctx, idx, byref(salida)) != ADL_OK:
                    return None
            except OSError:
                return None

            def sensor(i: int) -> float | None:
                if i >= ADL_PMLOG_MAX_SENSORS or not salida.sensors[i].supported:
                    return None
                return self._cordura(i, salida.sensors[i].value)

            vram_usada = None
            usado = c_int(-1)
            try:
                if adl.ADL2_Adapter_DedicatedVRAMUsage_Get(
                    ctx, idx, byref(usado)
                ) == ADL_OK and usado.value >= 0:
                    vram_usada = usado.value / 1024.0   # MB -> GB
            except (AttributeError, OSError):
                pass

            return LecturaGPU(
                nombre=self._nombre,
                power_w=sensor(SENSOR_POTENCIA),
                usage_pct=sensor(SENSOR_USO_GFX),
                vram_used_gb=vram_usada,
                vram_total_gb=self._vram_total_gb,
                temp_c=sensor(SENSOR_TEMP_BORDE),
                temp_hotspot_c=sensor(SENSOR_TEMP_HOTSPOT),
                temp_mem_c=sensor(SENSOR_TEMP_MEMORIA),
                fan_rpm=sensor(SENSOR_VENTILADOR_RPM),
                clock_mhz=sensor(SENSOR_RELOJ_GFX),
            )

    def motivo(self) -> str:
        with self._lock:
            return self._motivo

    def cerrar(self) -> None:
        with self._lock:
            self._cerrar()


_SONDA = _SondaADL()


def leer() -> LecturaGPU | None:
    """Una lectura de la GPU AMD, o `None` si no hay ninguna que medir."""
    return _SONDA.leer()


def disponible() -> bool:
    return leer() is not None


def cerrar() -> None:
    """Suelta el contexto de ADL. Se llama al parar la sonda."""
    _SONDA.cerrar()


def diagnostico() -> tuple[bool, str]:
    """(hay_datos, explicación) para la pantalla de configuración."""
    lectura = leer()
    if lectura is None:
        return False, _SONDA.motivo() or "No se pudo leer la GPU por ADL."

    piezas = [lectura.nombre or "GPU AMD"]
    if lectura.power_w is not None:
        piezas.append(f"{lectura.power_w:,.0f} W")
    if lectura.usage_pct is not None:
        piezas.append(f"{lectura.usage_pct:,.0f} % de uso")
    if lectura.vram_used_gb is not None and lectura.vram_total_gb:
        piezas.append(
            f"VRAM {lectura.vram_used_gb:,.1f} / {lectura.vram_total_gb:,.1f} GB"
        )
    if lectura.temp_c is not None:
        piezas.append(f"{lectura.temp_c:,.0f} °C")
    return True, " · ".join(piezas)

"""Consumo y temperatura de la CPU en Windows, leídos de Core Temp.

Windows no expone potencia ni grados a un proceso normal: hacen falta los MSR
del procesador, y eso vive en anillo 0. `Core Temp` ya instala ese controlador
y —esto es lo aprovechable— **publica sus lecturas en un bloque de memoria
compartida** (`CoreTempMappingObjectEx`) que cualquier proceso puede abrir en
solo lectura, sin privilegios y sin DLL de terceros.

Así que aquí no se instala nada ni se habla con ningún ejecutable: se abre un
objeto de memoria del sistema y se lee una estructura de 4740 bytes. Medido en
la máquina: **11 µs por lectura**, abriendo y cerrando cada vez. Para comparar,
el contador `\\GPU Engine(*)` de Windows que se descartó costaba cinco
segundos. A este precio se puede muestrear a 1 Hz sin que el instrumento
contamine lo que mide.

**No se cachea el handle a propósito.** Abrir y cerrar en cada lectura cuesta
lo mismo que solo leer, y a cambio regala la detección de que Core Temp se ha
cerrado: `OpenFileMapping` falla con `ERROR_FILE_NOT_FOUND` en vez de
devolvernos para siempre una foto congelada de la última lectura buena.

Qué se obtiene y qué no:

* **Sí** — potencia del paquete de CPU (RAPL), temperatura por núcleo, Tj.Max,
  TDP, carga por hilo y frecuencia.
* **No** — GPU. Esta máquina no tiene tarjeta dedicada, y Core Temp no informa
  de la integrada.

**Ojo al comparar con la Mac.** Esto es la potencia del *paquete de CPU*;
macmon informa de CPU+GPU+ANE del SoC entero. Ninguna de las dos es el consumo
de la pared y no son intercambiables, por eso cada corrida guarda de qué fuente
salió (`power_source`).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
from dataclasses import dataclass

# Nombre del objeto de memoria compartida. El `Ex` trae potencia y TDP, que la
# estructura original no tenía; Core Temp publica los dos nombres, así que se
# intenta primero el que da más datos.
NOMBRES_MAPEO = ("CoreTempMappingObjectEx", "CoreTempMappingObject")

_FILE_MAP_READ = 0x0004
_ERROR_FILE_NOT_FOUND = 2


class _CoreTempSharedDataEx(ctypes.Structure):
    """`CORE_TEMP_SHARED_DATA_EX` del SDK de Core Temp.

    El orden y los tamaños son los que publica Core Temp; no se puede tocar sin
    romper el parseo. Los campos de la versión 2 (`uiStructVersion == 2`) van al
    final y solo son válidos si `ucPowerSupported` lo dice.
    """

    _fields_ = [
        ("uiLoad", ctypes.c_uint * 256),       # carga por hilo lógico, en %
        ("uiTjMax", ctypes.c_uint * 128),      # temperatura de estrangulamiento
        ("uiCoreCnt", ctypes.c_uint),          # núcleos por CPU
        ("uiCPUCnt", ctypes.c_uint),           # sockets
        ("fTemp", ctypes.c_float * 256),       # temperatura por núcleo
        ("fVID", ctypes.c_float),
        ("fCPUSpeed", ctypes.c_float),         # MHz
        ("fFSBSpeed", ctypes.c_float),
        ("fMultiplier", ctypes.c_float),
        ("sCPUName", ctypes.c_char * 100),
        ("ucFahrenheit", ctypes.c_ubyte),      # fTemp viene en °F
        ("ucDeltaToTjMax", ctypes.c_ubyte),    # fTemp es distancia a Tj.Max
        # --- versión 2 ---
        ("ucTdpSupported", ctypes.c_ubyte),
        ("ucPowerSupported", ctypes.c_ubyte),
        ("uiStructVersion", ctypes.c_uint),
        ("uiTdp", ctypes.c_uint * 128),        # vatios
        ("fPower", ctypes.c_float * 128),      # potencia del paquete, vatios
        ("fMultipliers", ctypes.c_float * 256),
    ]


@dataclass
class LecturaCoreTemp:
    """Una lectura. `None` en un campo significa que Core Temp no lo informa."""

    cpu_name: str = ""
    nucleos: int = 0
    power_w: float | None = None
    tdp_w: float | None = None
    # Media entre núcleos, para que signifique lo mismo que el `cpu_temp_avg`
    # que macmon da en la Mac y las dos máquinas sean comparables.
    cpu_temp_c: float | None = None
    cpu_temp_max_c: float | None = None
    temps_por_nucleo: tuple[float, ...] = ()
    tj_max_c: float | None = None
    cpu_mhz: float | None = None

    @property
    def margen_termico_c(self) -> float | None:
        """Cuántos grados faltan para que el procesador se estrangule."""
        if self.tj_max_c is None or self.cpu_temp_max_c is None:
            return None
        return self.tj_max_c - self.cpu_temp_max_c


_kernel32: ctypes.WinDLL | None = None


def _api() -> ctypes.WinDLL | None:
    """Carga `kernel32` una sola vez. Fuera de Windows no hay nada que hacer."""
    global _kernel32
    if _kernel32 is None:
        try:
            api = ctypes.WinDLL("kernel32", use_last_error=True)
        except (OSError, AttributeError):
            return None
        api.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        api.OpenFileMappingW.restype = wintypes.HANDLE
        api.MapViewOfFile.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
            ctypes.c_size_t,
        ]
        api.MapViewOfFile.restype = ctypes.c_void_p
        api.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        api.UnmapViewOfFile.restype = wintypes.BOOL
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        _kernel32 = api
    return _kernel32


def _a_celsius(valor: float, en_fahrenheit: bool) -> float:
    return (valor - 32.0) * 5.0 / 9.0 if en_fahrenheit else valor


def _interpretar(d: _CoreTempSharedDataEx) -> LecturaCoreTemp:
    """Convierte la estructura cruda en algo con unidades conocidas.

    Core Temp puede publicar la temperatura en Fahrenheit o como *distancia a
    Tj.Max* en vez de en grados absolutos, según cómo lo tenga configurado el
    usuario. Las dos banderas vienen en la propia estructura, así que se
    respetan aquí y el resto de la app siempre recibe °C absolutos.
    """
    nucleos = max(int(d.uiCoreCnt) * max(int(d.uiCPUCnt), 1), 0)
    nucleos = min(nucleos, 256)

    en_f = bool(d.ucFahrenheit)
    es_delta = bool(d.ucDeltaToTjMax)

    # Tj.Max viene en la misma escala que las temperaturas.
    tj_bruto = float(d.uiTjMax[0]) if d.uiTjMax[0] else None
    tj_max = _a_celsius(tj_bruto, en_f) if tj_bruto is not None else None

    temps: list[float] = []
    for i in range(nucleos):
        bruto = float(d.fTemp[i])
        if es_delta:
            # `bruto` no es una temperatura sino cuántos grados faltan para
            # Tj.Max. Al ser una diferencia, pasar de °F a °C lleva solo el
            # factor de escala, sin el desplazamiento de 32.
            if tj_max is None:
                continue
            delta_c = bruto * 5.0 / 9.0 if en_f else bruto
            temps.append(tj_max - delta_c)
        else:
            temps.append(_a_celsius(bruto, en_f))

    # `fPower` solo es de fiar si la CPU expone los contadores de energía.
    potencia = None
    if bool(d.ucPowerSupported) and d.uiStructVersion >= 2:
        valor = float(d.fPower[0])
        # Un cero aquí es «no informado», no «no consume»: un procesador en
        # marcha nunca gasta cero vatios.
        potencia = valor if valor > 0.0 else None

    tdp = None
    if bool(d.ucTdpSupported) and d.uiStructVersion >= 2 and d.uiTdp[0]:
        tdp = float(d.uiTdp[0])

    return LecturaCoreTemp(
        cpu_name=d.sCPUName.decode("latin-1", "replace").strip("\x00 ").strip(),
        nucleos=nucleos,
        power_w=potencia,
        tdp_w=tdp,
        cpu_temp_c=(sum(temps) / len(temps)) if temps else None,
        cpu_temp_max_c=max(temps) if temps else None,
        temps_por_nucleo=tuple(temps),
        tj_max_c=tj_max,
        cpu_mhz=float(d.fCPUSpeed) or None,
    )


def leer() -> LecturaCoreTemp | None:
    """Una lectura de Core Temp, o `None` si no está disponible.

    `None` significa exactamente «no se pudo medir»: Core Temp cerrado, otra
    plataforma, o una versión que no publica la estructura. Nunca devuelve
    ceros de relleno, porque no medir y medir cero no son lo mismo.
    """
    api = _api()
    if api is None:
        return None

    tamano = ctypes.sizeof(_CoreTempSharedDataEx)
    for nombre in NOMBRES_MAPEO:
        handle = api.OpenFileMappingW(_FILE_MAP_READ, False, nombre)
        if not handle:
            continue
        vista = None
        try:
            vista = api.MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, tamano)
            if not vista:
                continue
            # Se copia a memoria propia antes de interpretar: la vista es de
            # otro proceso y no conviene sostenerla mientras se trabaja.
            crudo = ctypes.string_at(vista, tamano)
            datos = _CoreTempSharedDataEx.from_buffer_copy(crudo)
            if datos.uiCoreCnt == 0 or datos.uiCoreCnt > 256:
                continue   # estructura no reconocida; se prueba el otro nombre
            return _interpretar(datos)
        except (OSError, ValueError):
            continue
        finally:
            if vista:
                api.UnmapViewOfFile(ctypes.c_void_p(vista))
            api.CloseHandle(handle)
    return None


def disponible() -> bool:
    """¿Está Core Temp publicando ahora mismo?"""
    return leer() is not None


def diagnostico() -> tuple[bool, str]:
    """(hay_datos, explicación) para enseñar en la pantalla de configuración."""
    api = _api()
    if api is None:
        return False, "Esta plataforma no es Windows; Core Temp no aplica."

    lectura = leer()
    if lectura is not None:
        piezas = [f"Core Temp está publicando · {lectura.cpu_name}"]
        if lectura.power_w is not None:
            piezas.append(f"{lectura.power_w:,.1f} W")
        if lectura.cpu_temp_c is not None:
            piezas.append(f"{lectura.cpu_temp_c:,.0f} °C de media")
        if lectura.tj_max_c:
            piezas.append(f"Tj.Max {lectura.tj_max_c:,.0f} °C")
        return True, " · ".join(piezas)

    ultimo_error = ctypes.get_last_error()
    if ultimo_error == _ERROR_FILE_NOT_FOUND:
        return False, (
            "Core Temp no está en marcha. Ábrelo y déjalo abierto durante la "
            "prueba para medir vatios y temperatura."
        )
    return False, (
        f"Core Temp no publica datos legibles (código {ultimo_error}). "
        f"Comprueba que sea la versión 1.16 o posterior."
    )

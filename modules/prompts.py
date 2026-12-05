"""Variación de prompts y segunda fase de relectura.

Dos cosas viven aquí:

**Variación.** Mandar el mismo texto a las N sesiones concurrentes falsea la
medición: LM Studio puede reutilizar el prefijo ya procesado (*prompt caching*)
y devolver un prompt processing artificialmente rápido. Variar el principio de
cada prompt —no el final— invalida ese caché y mide el caso real, que es el de
varios agentes preguntando cosas distintas.

Las variantes se construyen sustituyendo piezas de longitud parecida, para que
el número de tokens no se dispare entre una sesión y otra: si un usuario manda
40 tokens y otro 400, comparar sus velocidades deja de tener sentido.

**Relectura.** La fase de generación produce prompts cortos y respuestas largas,
así que mide sobre todo *generation throughput*. Devolverle al modelo lo que
acaba de escribir, pidiéndole una respuesta de una línea, invierte la
proporción: prompt enorme, salida mínima. Eso es lo que aísla el
*prompt processing throughput*.
"""

from __future__ import annotations

import random
import string

# Piezas intercambiables. Longitudes deliberadamente parecidas entre sí.
_CASOS = [
    "un controlador de dominio",
    "un servidor de correo",
    "una estación de trabajo",
    "un servidor de archivos",
    "un balanceador de carga",
    "una base de datos crítica",
    "un firewall perimetral",
    "un servidor de respaldos",
    "una consola de gestión",
    "un nodo de virtualización",
]

_ZONAS = [
    "la sede de Quito",
    "la sede de Guayaquil",
    "la oficina de Cuenca",
    "el centro de datos",
    "la red de sucursales",
    "el entorno de pruebas",
    "la nube privada",
    "la planta industrial",
]

_ENFOQUES = [
    "Prioriza la contención inmediata.",
    "Prioriza la evidencia forense.",
    "Prioriza la continuidad del servicio.",
    "Prioriza la comunicación a dirección.",
    "Prioriza descartar el falso positivo.",
    "Prioriza el alcance del compromiso.",
    "Prioriza la trazabilidad del acceso.",
    "Prioriza la recuperación desde respaldo.",
]

_ALFABETO = string.ascii_uppercase + string.digits


def variar(base: str, indice: int, semilla: str) -> str:
    """Devuelve una variante del prompt para la sesión número `indice`.

    El identificador aleatorio va **al principio**: es lo que rompe el caché de
    prefijo, que solo sirve mientras los primeros tokens coincidan.
    """
    rng = random.Random(f"{semilla}:{indice}")
    codigo = "".join(rng.choices(_ALFABETO, k=6))
    caso = rng.choice(_CASOS)
    zona = rng.choice(_ZONAS)
    enfoque = rng.choice(_ENFOQUES)
    return (
        f"[Expediente {codigo} · {caso} en {zona}]\n\n"
        f"{base}\n\n"
        f"{enfoque}"
    )


def previsualizar(base: str, cuantas: int, semilla: str = "vista") -> list[str]:
    """Muestras para enseñar en la interfaz antes de lanzar la prueba."""
    return [variar(base, i, semilla) for i in range(cuantas)]


# --------------------------------------------------------------------------
# Fase 2 · relectura
# --------------------------------------------------------------------------

INSTRUCCION_RELECTURA = (
    "Lee el texto delimitado y responde ÚNICAMENTE con una línea de menos de "
    "quince palabras que lo resuma. No expliques nada, no añadas preámbulo."
)


def prompt_relectura(texto: str, maximo_caracteres: int = 24000) -> str:
    """Construye el prompt de la segunda fase a partir de una respuesta.

    El recorte existe por seguridad: una respuesta desbocada podría superar la
    ventana de contexto del modelo y hacer fallar la petición, que es
    exactamente el ruido que no queremos en una medición.
    """
    cuerpo = texto.strip()
    if len(cuerpo) > maximo_caracteres:
        cuerpo = cuerpo[:maximo_caracteres]
    return (
        f"{INSTRUCCION_RELECTURA}\n\n"
        f"--- TEXTO ---\n{cuerpo}\n--- FIN DEL TEXTO ---\n\n"
        f"Resumen en una línea:"
    )

# Banco de pruebas de LM Studio · Mac Studio TECSINFO

Consola en Streamlit para medir el **rendimiento real** del motor de inferencia:
cuántas peticiones concurrentes aguanta, cuánta RAM consume y a qué velocidad
procesa el prompt y genera tokens.

Habla **directamente** con la API de LM Studio (`:12345`). No pasa por el proxy
del Firewall, ni por Ollama, ni por OpenWeb UI: lo que mide es el motor, no la
pila de aplicaciones.

---

## Dónde se ejecuta la prueba

Arriba del todo en la barra lateral hay un selector de **destino**. Cambiarlo
cambia el perfil entero —URL del motor, clave y modelo del asistente—, porque
son máquinas distintas con catálogos distintos. Se bloquea mientras una prueba
está en curso.

| Destino | Motor | Memoria y CPU | Consumo y temperatura |
|---|---|---|---|
| 🍎 **macOS** · Mac Studio | `192.168.10.7:12345`, remoto | macmon (respaldo: SSH `vm_stat`) | **Sí** · CPU+GPU+ANE, grados, ventiladores |
| 🪟 **Windows** · esta máquina | `127.0.0.1:12345`, local | `psutil` en proceso | **Sí** · CPU con Core Temp, GPU con ADL (vatios, uso, VRAM y grados) |
| 🐧 **Linux** | — | — | hueco reservado, sin implementar |

El resto de la configuración —concurrencia, `max_tokens`, temperatura,
intervalo de muestreo— es **común a todos los destinos** a propósito: comparar
dos máquinas solo tiene sentido midiéndolas con los mismos parámetros.

Cada corrida guarda en qué máquina se hizo (`objetivo` y `maquina`), y el
histórico deja filtrar por ella. Es importante: la curva de escalado de la Mac
y la de un PC son fenómenos distintos, y mezclarlas en la misma gráfica no
significa nada. Si hay corridas de varias máquinas a la vez, la consola lo
avisa. Las corridas anteriores a esto salen como «sin registrar»; todas son de
la Mac, pero eso lo dice su `base_url` guardado, no una suposición.

### Consumo y temperatura en Windows: Core Temp

Windows no da potencia ni grados a un proceso normal: hacen falta los MSR del
procesador, y eso vive en anillo 0. **[Core Temp](https://www.alcpu.com/CoreTemp/)
ya instala ese controlador y publica sus lecturas en un bloque de memoria
compartida** (`CoreTempMappingObjectEx`) que cualquier proceso puede abrir en
solo lectura. Así que la consola no instala nada ni habla con ningún
ejecutable: abre ese objeto y lee una estructura de 4740 bytes.

**Cuesta 27 µs por lectura**, abriendo y cerrando cada vez. El handle no se
cachea a propósito: reabrir sale igual de barato y a cambio regala la detección
de que Core Temp se ha cerrado, en vez de servir para siempre una foto
congelada de la última lectura buena.

De ahí salen los vatios del paquete de CPU, la temperatura de cada núcleo,
Tj.Max y el TDP. **Core Temp tiene que estar abierto durante la prueba**; si no
lo está, memoria y CPU se siguen midiendo y las columnas de consumo quedan
vacías, con aviso en la barra lateral antes de lanzar.

Se descartaron las alternativas midiéndolas primero:

- **`MSAcpi_ThermalZoneTemperature` responde «Incompatible»**, lo normal en un
  equipo de sobremesa: no expone sensores por WMI.
- **El contador `\GPU Engine(*)` tarda unos cinco segundos por lectura**, más
  que el propio intervalo de muestreo. Pagar eso metería en la medición justo
  el ruido de cliente contra el que avisa esta consola.

### La GPU: `atiadlxx.dll` (ADL)

Para la tarjeta AMD se usa **ADL, la librería del propio driver**, que viene con
Adrenalin y vive en `System32`. A diferencia de Core Temp, **no necesita que
haya ninguna aplicación abierta**. De ahí salen potencia en vatios, porcentaje
de uso, temperatura (borde, hotspot y memoria) y revoluciones del ventilador.
La VRAM ocupada viene de `ADL2_Adapter_DedicatedVRAMUsage_Get` y la capacidad
de `ADL2_Adapter_MemoryInfo2_Get`.

Cuesta **0.8 ms por lectura**, con el contexto de ADL abierto una sola vez
(10 ms).

> Cuidado con `ADL2_Adapter_VRAMUsage_Get`: suena parecido a la anterior pero
> devuelve el total comprometido incluyendo memoria del sistema —en esta
> máquina, 249 GB— y no sirve para esto.

**Cómo se identificaron los sensores.** `ADL2_New_QueryPMLogData_Get` devuelve
256 sensores sin nombres, solo índices, y cuáles están soportados depende de la
tarjeta. Los del enum documentado encajaron a la primera (índice 40 = 2 y
41 = 16 son generación y ancho del PCIe, que coinciden con la ranura ×16), pero
**la potencia no estaba donde dice el SDK**: `ASIC_POWER` (23) no está soportado
en RDNA4. Así que se identificó midiendo — línea base en reposo, generación en
la GPU, y a ver qué se movía:

| índice | reposo | bajo carga | conclusión |
|---|---|---|---|
| 1 | 37 | 3405 | reloj GFX (MHz) |
| 19 | 2 % | 100 % | **uso de GPU** |
| 73 | 24 | 120 | **potencia (W)** |
| 14 | 1115 | 1297 | ventilador (rpm) |
| 8 / 27 | 48 / 50 | 52 / 65 | temperatura borde / hotspot |

Medido en una Radeon RX 9060 XT con el driver 32.0.31041. **En otra tarjeta los
índices pueden no coincidir**, así que cada lectura pasa por un filtro de
plausibilidad: un valor fuera de rango se descarta y se informa como no medido,
en lugar de colarse en el histórico como si fuera bueno.

### `total_w` suma CPU y GPU

Desde que hay tarjeta, la energía integrada y el **mJ por token** salen de
`CPU (paquete) + GPU`. Quedarse solo con la CPU dejaría fuera la mayor parte del
consumo, porque la inferencia ya no corre ahí. El modo de la sonda lista las
fuentes que había —`coretemp+adl`, `adl`, `coretemp`, `psutil`— y se guarda en
`power_source` de cada corrida, para que no se comparen entre sí corridas
medidas con distinto alcance.

> **No compares el mJ/token entre máquinas.** Core Temp mide el **paquete de
> CPU**; macmon mide **CPU+GPU+ANE** del SoC entero. Ninguna de las dos es el
> consumo de la pared y no son la misma magnitud. Cada corrida guarda su
> `power_source`, y el histórico avisa si metes las dos en la misma gráfica de
> eficiencia.

Lo que además sale en Windows y en la Mac no: `load average` y el **RSS de los
procesos de LM Studio**, que macmon ni siquiera expone.

Medición del 2026-08-28 en un i9-10850K, `qwen3.5-9b` por CPU, 1 modelo × 2
sesiones:

| | |
|---|---|
| Potencia media / pico | 143.9 W / 200.3 W (TDP nominal 125 W) |
| Temperatura CPU media / pico | 73.6 °C / 85.4 °C (Tj.Max 100 °C) |
| Energía | 12 190 J |
| Caudal agregado | 4.2 tok/s |
| **Energía por token** | **50 793 mJ** |

Ese último número es el que justifica la Mac: **unos 50 J por token frente a
los 0.96 J de la Mac Studio**, dos órdenes de magnitud, porque aquí se generan
4 tokens por segundo quemando 144 W. Son magnitudes distintas y no se pueden
restar, pero la diferencia es demasiado grande para explicarse solo por eso.

---

## Qué hace

| Pestaña | Para qué |
|---|---|
| 🚀 **Prueba de carga** | Elige de 1 a 4 modelos y de 1 a 128 peticiones concurrentes por modelo. Muestra en vivo tokens de entrada y salida, consumo y temperatura. |
| 📊 **Dashboard** | Curvas y detalle de una corrida: velocidad, memoria, carga, y el desglose petición a petición. |
| 🗂️ **Histórico** | Todas las corridas guardadas, comparación entre ellas y la **curva de escalado** (dónde se satura la máquina). Exporta a CSV. |
| 🤖 **Asistente** | Un LLM del propio LM Studio analiza los resultados y responde preguntas sobre ellos. |
| ⚙️ **Configuración** | URL del motor, modelo del asistente y monitor de RAM remoto. |

## Las velocidades (no las confundas)

La consola las separa a propósito porque responden a preguntas distintas:

- **tokens/s agregados** — tokens generados ÷ duración real de la fase. Es el
  caudal honesto de la máquina; sube al añadir concurrencia hasta que el motor
  se satura.
- **suma de tokens/s por sesión** — lo que dirían todos los usuarios sumados.
  Sale igual o mayor que el anterior.
- **tokens/s por usuario** — esa suma repartida entre las sesiones lanzadas. Es
  lo que **experimenta una persona** cuando hay N usuarios a la vez, y baja
  siempre al subir la concurrencia. Que el caudal total suba mientras este baja
  no es una contradicción: la máquina rinde más en total, pero cada persona
  espera más. El divisor son las sesiones *lanzadas*, no las que acabaron bien:
  una petición fallida también la sufrió alguien.
- **prompt processing** — velocidad de digerir la entrada. Solo se mide de
  verdad con la fase de relectura (abajo).
- **TTFT** (time to first token) — la espera hasta la primera palabra. Bajo
  concurrencia **incluye el tiempo de cola**, así que es latencia percibida.

## Las dos fases de una prueba

**Fase 1 · generación.** Prompt corto, salida larga. Mide *generation
throughput*: lo que tarda el modelo en escribir.

**Fase 2 · relectura** (opcional). Cada respuesta de la fase 1 se le devuelve al
mismo modelo pidiéndole un resumen de una línea. El prompt pasa a ser enorme y
la salida mínima, así que el tiempo se va casi entero en digerir la entrada:
eso es lo que aísla el **prompt processing throughput**. Sin esta fase, el
prompt de la primera es tan corto que su velocidad de proceso apenas se puede
estimar.

Casi siempre la entrada sale varias veces más rápida que la salida —leer se
paraleliza, escribir va token a token—, y el dashboard muestra las dos barras
lado a lado.

Cuanto más larga sea la respuesta de la fase 1, más limpia sale la medida de
entrada. Con menos de ~300 tokens por respuesta la consola avisa.

La fase 2 se enciende o apaga con el interruptor del paso 4 y la elección se
recuerda **por destino**. En Windows arranca apagada: con la Radeon, LM Studio
se cuelga al procesar dos prompts largos a la vez, y sin relectura la prueba se
queda solo con la generación.

## Consumo eléctrico y temperatura

Se mide con **[macmon](https://github.com/vladkens/macmon)**, un binario Rust que
vive en `~/bin/macmon` de la Mac. Se eligió frente a `powermetrics` por dos
razones concretas, ambas verificadas en la máquina:

- **No necesita `sudo`.** No hay contraseñas guardadas ni reglas en `sudoers`.
- **Sí da temperatura en grados.** `powermetrics` no puede: el sampler `smc` no
  existe en macOS 26, y no hay sensores accesibles por `ioreg`.

Es un binario de usuario: **no se instaló nada en el sistema ni se tocó
Homebrew** (que además pertenece a `administrador` y no es escribible por
`desarrollo`). Para desinstalarlo, basta borrar ese archivo. Si algún día no
está, el código cae solo a `powermetrics` con `sudo`, que da vatios pero no
grados.

### Fuente única

macmon trae también **memoria, swap y uso de CPU**, así que se usa para todo:
la barra de la cabecera, el indicador de RAM y las muestras que se guardan en
cada corrida salen de **una sola lectura por segundo**. Antes había además una
conexión SSH por muestra ejecutando `vm_stat`; eso desapareció, y con ello las
pequeñas discrepancias entre lo que mostraba la cabecera y lo que se guardaba.

`psutil` (local) y `vm_stat` (remoto) siguen en el código como **respaldo**, y
solo se activan si macmon deja de responder durante cinco muestras seguidas. En
ese caso se recupera además el RSS de los procesos de LM Studio, que macmon no
expone.

### Qué se guarda en cada corrida

| Métrica | Qué es |
|---|---|
| Potencia media y pico | Vatios de CPU+GPU+ANE durante la prueba |
| GPU media | La GPU se lleva casi todo en inferencia |
| Energía | Julios integrados por la regla del trapecio, no media × duración |
| **mJ por token** | La métrica de eficiencia: energía ÷ tokens generados |
| Temperatura CPU y GPU | Media y pico, en °C |
| Ventiladores | RPM máximas |

En la cabecera hay una tira discreta que muestra vatios y grados **en vivo**,
también fuera de las pruebas. Se alimenta de la misma sonda que usan las
corridas, así que no abre un segundo proceso en la Mac.

Medición real del 2026-08-13, `qwen3.5-122b-a10b`, 1 modelo × 4 sesiones:

| | |
|---|---|
| Potencia media / pico | 72.6 W / 136.4 W |
| Energía | 1907 J = 0.53 Wh |
| Energía por token | 955 mJ |
| GPU | 26 → 41.9 °C |

**La fase de relectura consume el doble que la de generación** (132 W frente a
65 W). Es la misma asimetría que se ve en tokens/s: procesar la entrada satura
la GPU, mientras que generar token a token está limitado por ancho de banda de
memoria y la deja a medio gas.

**Con varios modelos a la vez, la energía por token es del conjunto**, no de
cada modelo: el consumo eléctrico no se puede repartir entre procesos. Para
comparar eficiencia entre modelos, lánzalos de uno en uno.

## Tokens de razonamiento

Varios de los modelos (gemma-4, gpt-oss, qwen3) piensan en voz baja antes de
responder. LM Studio informa cuánto de lo generado se fue en eso, en
`usage.completion_tokens_details.reasoning_tokens`, así que la cifra es
autoritativa y no una estimación. Si algún modelo no la informara, se cuentan
los fragmentos y la consola lo marca como estimado.

**Esto no corrige ninguna velocidad.** Los tokens de razonamiento son tokens
generados de verdad —el motor trabajó para producirlos— y siguen contando en
`agg_tps`, en los tokens/s por usuario y en todo lo demás. El desglose dice *en
qué se gastó* el caudal, no lo recalcula.

El dashboard lo muestra como una barra apilada por modelo: razonamiento frente
a respuesta, con el porcentaje escrito. Sirve para comparar cuánto presupuesto
invierte cada modelo en pensar.

Medido el 2026-08-12 contra esta instalación, con `Explica en un párrafo qué es
un SIEM`:

| Modelo | Generados | Razonamiento | Respuesta |
|---|---|---|---|
| `gemma-4-26b-a4b` | 555 | 410 (74 %) | 145 |

**Ojo con `max_tokens` bajo.** Con 400 tokens, tanto `gemma-4-26b-a4b` como
`qwen3.6-35b-a3b` gastan el **100 %** pensando y no llegan a escribir nada:
la medición de velocidad sigue siendo válida, pero no obtienes respuesta y el
desglose sale degenerado. Por eso el valor por defecto es 600. Si ves el aviso
de «prácticamente todo fue razonamiento», sube ese número.

## Variación de prompts

Mandar el **mismo** texto a todas las sesiones concurrentes falsea la medición:
LM Studio puede reutilizar el prefijo ya procesado (*prompt caching*) y devolver
un prompt processing artificialmente rápido.

La opción **«cada sesión manda una variante distinta»** antepone a cada prompt
un identificador aleatorio y un contexto cambiante. Va al **principio** a
propósito: el caché de prefijo solo sirve mientras los primeros tokens
coincidan. Las piezas que cambian tienen longitudes parecidas, para que el
número de tokens no varíe mucho entre sesiones y las velocidades sigan siendo
comparables.

Para comparar con el uso real —agentes preguntando cosas distintas— usa
variantes. Para medir el mejor caso posible, prompt idéntico.

## Cómo saber cuántas peticiones aguanta la Mac

Lanza la misma prueba (mismo prompt, mismo `max_tokens`, misma temperatura)
subiendo la concurrencia: 1, 2, 4, 8, 16, 32, 64. Luego mira la **curva de
escalado** en 🗂️ Histórico. Donde deja de subir, ahí está el techo: a partir de
ese punto añadir agentes solo reparte el mismo caudal entre más gente y empeora
el TTFT.

Medición del 2026-08-13 con `qwen3.6-35b-a3b`, **50 sesiones simultáneas**:

| | |
|---|---|
| Peticiones en vuelo | 50 (lanzadas en 0.05 s) |
| Caudal agregado | 147.6 tok/s · techo instantáneo ~164 |
| Tokens/s por usuario | 42.3 |
| TTFT medio / p95 | **18.9 s / 35.7 s** |

Lo revelador está en cómo bajó el contador de peticiones en vuelo: **de cuatro
en cuatro** (50 → 46 → 42 → 38…), con el caudal clavado en ~164 tok/s todo el
rato. LM Studio atiende del orden de **cuatro peticiones a la vez** y encola el
resto. Pasado ese punto, subir la concurrencia no da un solo token más por
segundo: solo alarga la espera. Con el tope anterior de 10 esa meseta no se
llegaba a ver.

El deslizador llega a 128 por modelo. A partir de 100 peticiones totales la
consola avisa: son 100 hilos y 100 conexiones abiertas desde el cliente, y parte
de lo que midas puede ser tuyo y no del motor. Para el techo real conviene
correr la prueba en la propia Mac.

---

## Ejecución

### En la Mac (destino final, puerto 8509)

Es el **prototipo 9 del lanzador**, así que arranca junto con los demás:

```bash
cd ~/Prototipos-Control
./prototipos.sh start              # levanta los 9, de 8501 a 8509
./prototipos.sh start Benchmark    # solo este
./prototipos.sh restart Benchmark
./prototipos.sh logs Benchmark
```

Estando ocioso no consume nada relevante: solo carga modelos cuando pulsas
**Lanzar prueba**, así que tenerlo siempre arriba no le quita memoria a los
otros ocho.

Los scripts `iniciar.sh` y `detener.sh` de esta carpeta siguen sirviendo para
levantarlo suelto sin pasar por el lanzador, pero **la vía normal es
`prototipos.sh`**: gestiona orden, esperas de puerto y pidfiles.

Ahí LM Studio es **local**: la RAM se lee con `psutil` y es la medida exacta, sin
SSH de por medio. `config.json` ya apunta a `http://127.0.0.1:12345/v1`.

### En Windows

```powershell
cd G:\code\Benchmark
$env:MAC_TECSINFO_PASS = [Environment]::GetEnvironmentVariable('MAC_TECSINFO_PASS','User')
python -m streamlit run Benchmark.py --server.port 8509
```

Desde aquí se puede medir cualquiera de los dos destinos, según lo que diga el
selector de la barra lateral:

- **Destino macOS.** LM Studio corre en otra máquina, así que la RAM de la Mac
  se lee por SSH (`vm_stat`) como respaldo de macmon. La contraseña se toma
  **siempre** de la variable de entorno `MAC_TECSINFO_PASS`; no se guarda en
  `config.json` ni en ningún archivo del proyecto — de ahí la primera línea.
- **Destino Windows.** Mide el LM Studio de este mismo equipo en
  `127.0.0.1:12345`. No hace falta ninguna variable de entorno ni credencial:
  no hay SSH de por medio. Basta con tener LM Studio arrancado y su servidor
  local activo.

La configuración de los dos destinos convive en el mismo `config.json`, bajo
`perfiles`. Guardar la URL de Windows no toca la de la Mac.

## Instalación

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt     # Windows: venv\Scripts\pip
```

---

## Detalles de implementación que conviene conocer

- **El estado vivo está en `modules/bench_state.py`, no en `st.session_state`.**
  Streamlit re-ejecuta el script entero en cada rerun; un módulo importado se
  ejecuta una sola vez por proceso, así que es el único sitio donde los hilos y
  contadores sobreviven a un clic.
- **El warm-up manda una petición de 8 tokens a cada modelo antes de medir**, y
  su duración se guarda aparte. Sin él, la primera petición cargaría los pesos
  desde disco y arruinaría la medición.
- **Los modelos de razonamiento** (gemma-4, gpt-oss, qwen3) gastan tokens en
  `reasoning_content` antes de escribir la respuesta. Cuentan como tokens
  generados en el benchmark —lo son— y en el asistente se avisa si el modelo
  agota su presupuesto pensando. La fase de relectura también sabe caer a ese
  texto: si el modelo se quedó pensando y nunca llegó a `content`, se le
  devuelve su razonamiento, que para medir procesamiento de entrada sirve
  igual.
- **RAM unificada**: en Apple Silicon la memoria la comparten CPU y GPU. Cargar
  varios modelos grandes a la vez para una prueba de 4 modelos puede llenarla; si
  el pico se acerca a los 256 GB instalados, aparece swap y la velocidad se
  desploma.
- La base de datos vive en `data/benchmark.db` y se crea sola. Las columnas
  nuevas se añaden por migración, así que una base antigua sigue abriéndose.
- **Los perfiles por destino viven en `config.json`, bajo `perfiles`.**
  `config.load()` superpone las claves del perfil activo sobre el nivel
  superior, así que el resto del código sigue leyendo `cfg["base_url"]` sin
  enterarse de que existen. Un `config.json` anterior a esto no tiene ni
  `objetivo` ni `perfiles`: se resuelve a `mac` y los valores de nivel superior
  quedan tal cual, de modo que la instalación de la Mac no cambia de
  comportamiento por actualizar.
- **Añadir un destino nuevo** (Linux, por ejemplo) son tres sitios:
  una entrada en `OBJETIVOS` y otra en `PERFILES_DEFECTO` en
  `modules/config.py`, y una rama en `LiveProbe._bucle` de `modules/power.py`
  con su bucle de muestreo. `sysmon.SystemMonitor` ya cae solo a `psutil` en
  cualquier destino que no sea macOS.
- **`modules/coretemp.py` no depende de nada**: solo `ctypes` y `kernel32`. Si
  Core Temp no está, `leer()` devuelve `None` y la sonda sigue funcionando sin
  consumo. La estructura respeta las banderas `ucFahrenheit` y
  `ucDeltaToTjMax`, así que la app siempre recibe °C absolutos aunque Core Temp
  esté configurado para mostrar otra cosa.
- **`modules/amdgpu.py` tampoco**: solo `ctypes` y `atiadlxx.dll`. Mantiene un
  contexto de ADL abierto porque inicializarlo cuesta 10 ms y leer 0.8; lo
  suelta en `cerrar()`, que llama la sonda al pararse. Elige adaptador
  probando: el mismo chip aparece repetido, una fila por salida de vídeo, así
  que se queda con el primero que de verdad devuelva sensores.
- **La VRAM va en su propia gráfica**, no junto a la RAM del sistema. Son dos
  memorias distintas con dos capacidades distintas; compartir eje sugeriría un
  total que no existe. En la Mac esa gráfica no aparece: allí la memoria es
  unificada y ya está contada en la del sistema.
- **`fileWatcherType = "none"`** en `.streamlit/config.toml`: la app **no
  recarga sola** al cambiar el código. Tras tocar un archivo hay que reiniciar
  el proceso de Streamlit.

## Paleta de las gráficas

Cuatro colores en orden fijo (uno por modelo), validados contra el fondo
`#0e1117`: banda de luminosidad, suelo de croma, separación para daltonismo
(peor par adyacente ΔE 8.4 protan) y contraste ≥ 3:1. Ninguna gráfica usa dos
ejes Y: tokens/s y gigabytes van en paneles separados que comparten el eje de
tiempo.

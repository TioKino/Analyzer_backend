"""
acoustic_fingerprint.py — Huella acustica Chromaprint + matching tolerante.

CORAZON de la memoria colectiva cross-version.

Hoy la memoria colectiva (cues, beat-grid, correcciones, ratings, popularidad)
se agrupa por MD5 del CONTENIDO del archivo (bit-exact). Dos copias del mismo
track con distinto codec / bitrate / tag ID3 caen en claves distintas y NO
comparten memoria. Eso rompe la promesa central del producto: la memoria
colectiva ENTRE usuarios, que rara vez tienen el archivo byte-identico.

Este modulo agrupa por SONIDO. El fingerprint Chromaprint (`fpcalc -raw`) es un
array de subfingerprints uint32:
  - idempotente a filename / tags / container (mismo audio, mismo codec, otro
    tag ID3 -> fingerprint IDENTICO), y
  - ~99.8% identico cross-codec (mismo audio mp3 vs flac -> Hamming ~0.0001,
    verificado empiricamente 2026-05-04; ver CLAUDE.md).

Dos tracks cuyo fingerprint esta dentro de un umbral Hamming pertenecen al
mismo "cluster acustico" y comparten memoria colectiva.

TESTABILIDAD: todo aqui (salvo `compute_raw_chromaprint`) opera sobre arrays de
int, asi que se valida sin fpcalc ni audio real. `compute_raw_chromaprint` es
I/O sobre el binario `fpcalc`. OJO (2026-07-07): Debian de Render NO ofrece
`libchromaprint-tools` en apt, asi que el binario se AUTO-DESCARGA (estatico
oficial de acoustid) a `/data` al primer uso — ver `ensure_fpcalc`. El motor
local (Mac/PC) sigue usando el bundle PyInstaller via FPCALC_BIN.
"""
import base64
import hashlib
import json
import logging
import os
import shutil
import struct
import subprocess
import tarfile
import tempfile
import threading
import time
from collections import OrderedDict

from audio_helpers import ffmpeg_bin

logger = logging.getLogger(__name__)

# ============================================================================
# Auto-provisión de fpcalc (Render no tiene libchromaprint-tools en apt)
# ============================================================================
# Debian de Render NO ofrece el paquete `libchromaprint-tools` (verificado
# 2026-07-07: apt "Unable to locate package"), así que `fpcalc` no llega por el
# Aptfile aunque `libchromaprint1` sí (dependencia de ffmpeg). Sin `fpcalc` NO
# hay huella acústica → la memoria colectiva por sonido queda muerta.
#
# Solución sin tocar el dashboard: al primer uso, si `fpcalc` no está en
# PATH/FPCALC_BIN, descargamos el binario ESTÁTICO oficial de acoustid (bundlea
# ffmpeg, corre en cualquier x86_64 linux) a un directorio persistente. En
# Render `/data` sobrevive a deploys → se descarga UNA vez en la vida del disco.
# Best-effort y memoizado: si la descarga falla, la huella simplemente se salta
# (como antes) y se reintenta en el próximo arranque.
_FPCALC_VERSION = os.environ.get("FPCALC_VERSION", "1.5.1")
_FPCALC_URL = os.environ.get(
    "FPCALC_URL",
    f"https://github.com/acoustid/chromaprint/releases/download/"
    f"v{_FPCALC_VERSION}/chromaprint-fpcalc-{_FPCALC_VERSION}-linux-x86_64.tar.gz",
)
# /data = disco persistente de Render; overridable para tests / otros entornos.
_FPCALC_CACHE_DIR = os.environ.get("FPCALC_CACHE_DIR", "/data/bin")
_FPCALC_AUTODOWNLOAD = os.environ.get("FPCALC_AUTODOWNLOAD", "1") != "0"

_fpcalc_path = None       # ruta resuelta (cache). Solo se cachea el EXITO.
_fpcalc_ultimo_intento = 0.0   # monotonic() del ultimo intento fallido
_fpcalc_fallos = 0             # intentos fallidos seguidos (para el backoff)

# Cuanto esperar antes de volver a intentar resolver fpcalc tras un fallo.
# NO es cero —cada reintento puede acabar en una descarga de red— y NO es
# infinito, que es lo que habia. 5 minutos: un `/analyze` cada pocos segundos
# no machaca nada, y un fallo transitorio al arrancar se cura solo dentro de la
# primera tanda de analisis en vez de durar hasta el proximo deploy.
_FPCALC_REINTENTO_S = float(os.environ.get("FPCALC_RETRY_SECONDS", "300"))


def _resolve_existing_fpcalc():
    """Busca fpcalc SIN descargar: FPCALC_BIN explícito, PATH, o cache previa."""
    env = os.environ.get("FPCALC_BIN")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    found = shutil.which("fpcalc")
    if found:
        return found
    cached = os.path.join(_FPCALC_CACHE_DIR, "fpcalc")
    if os.path.isfile(cached) and os.access(cached, os.X_OK):
        return cached
    return None


def _download_fpcalc():
    """Descarga el fpcalc estático a _FPCALC_CACHE_DIR (fallback /tmp si /data no
    es escribible). Devuelve la ruta o None. Best-effort, nunca lanza."""
    global _FPCALC_CACHE_DIR
    import requests  # import local: solo se necesita en el arranque en Render

    cache_dir = _FPCALC_CACHE_DIR
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        cache_dir = "/tmp/dja_fpcalc"
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[Acoustic] no pude crear cache de fpcalc: {e}")
            return None
    _FPCALC_CACHE_DIR = cache_dir
    dest = os.path.join(cache_dir, "fpcalc")
    tmp_tar = os.path.join(cache_dir, "fpcalc.tar.gz")
    try:
        logger.info(f"[Acoustic] fpcalc ausente; descargando estático de {_FPCALC_URL}")
        resp = requests.get(_FPCALC_URL, timeout=60, stream=True)
        resp.raise_for_status()
        with open(tmp_tar, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        with tarfile.open(tmp_tar, "r:gz") as tf:
            member = next(
                (m for m in tf.getmembers()
                 if m.name == "fpcalc" or m.name.endswith("/fpcalc")),
                None,
            )
            if member is None:
                logger.warning("[Acoustic] el tar de fpcalc no contiene el binario")
                return None
            member.name = "fpcalc"  # aplanar (sin subdirectorio)
            tf.extract(member, cache_dir)
        os.chmod(dest, 0o755)
        try:
            os.remove(tmp_tar)
        except Exception:  # noqa: BLE001
            pass
        smoke = subprocess.run(
            [dest, "-version"], capture_output=True, text=True, timeout=10,
        )
        if smoke.returncode == 0:
            logger.info(
                f"[Acoustic] fpcalc descargado OK "
                f"({(smoke.stdout or smoke.stderr).strip()[:60]})"
            )
            return dest
        logger.warning(f"[Acoustic] fpcalc descargado pero no ejecuta (exit {smoke.returncode})")
        return None
    except Exception as e:  # noqa: BLE001 - nunca romper /analyze por esto
        logger.warning(f"[Acoustic] descarga de fpcalc falló: {e}")
        return None


def ensure_fpcalc():
    """Ruta al binario fpcalc, auto-descargándolo si hace falta. Devuelve None
    si ahora mismo no hay forma de tenerlo (la huella se salta, best-effort).

    SOLO SE CACHEA EL EXITO, y el motivo costo 682 tracks.

    Esto memoizaba el FALLO: un flag `_fpcalc_resolved` se ponia a True pasara
    lo que pasara, asi que si el primer intento del proceso no encontraba el
    binario —descarga que expira, red de Render con hipo al arrancar, /data
    todavia no montado— **todas las llamadas siguientes devolvian None sin
    reintentar**, durante toda la vida del worker. Y como el Procfile levanta
    UN worker, eso es: la huella acustica apagada para TODO el mundo hasta el
    proximo deploy.

    Encaja con lo medido el 2026-09-06: 682 tracks recientes con
    `engine_source='render'` y sin chromaprint, entrando a rafagas, mientras el
    log solo tenia tres `fpcalc exit 2` sueltos. No es que fpcalc fallara 682
    veces: es que no se le llamo 682 veces.

    Y era invisible por partida doble — el `logger.info` de exito solo se
    emitia si habia path, o sea que el fallo no escribia NADA aqui, y la unica
    linea (`fpcalc no disponible`, en compute_raw_chromaprint) ni lleva la
    palabra «error» ni es severidad error.

    Ahora: exito -> se cachea para siempre. Fallo -> se reintenta pasados
    `_FPCALC_REINTENTO_S`, y se avisa con lo que significa.
    """
    global _fpcalc_path, _fpcalc_ultimo_intento, _fpcalc_fallos
    if _fpcalc_path:
        return _fpcalc_path

    ahora = time.monotonic()
    if _fpcalc_fallos and (ahora - _fpcalc_ultimo_intento) < _FPCALC_REINTENTO_S:
        return None

    _fpcalc_ultimo_intento = ahora
    path = _resolve_existing_fpcalc()
    if path is None and _FPCALC_AUTODOWNLOAD:
        path = _download_fpcalc()

    if path:
        if _fpcalc_fallos:
            logger.warning(
                f"[Acoustic] fpcalc RECUPERADO tras {_fpcalc_fallos} intento(s) "
                f"fallido(s): {path}. Los tracks analizados mientras tanto se "
                f"guardaron SIN huella; los cura el cache-hit cuando alguien "
                f"vuelva a subir ese fichero."
            )
        else:
            logger.info(f"[Acoustic] fpcalc en uso: {path}")
        _fpcalc_path = path
        _fpcalc_fallos = 0
        return path

    _fpcalc_fallos += 1
    # Se avisa en CADA fallo, no solo el primero: es un apagon de la memoria
    # colectiva entera y tiene que doler en el log, no pasar de puntillas.
    logger.error(
        f"[Acoustic] fpcalc NO disponible (intento {_fpcalc_fallos}). "
        f"MIENTRAS DURE, NINGUN track sale con huella acustica y la memoria "
        f"colectiva no agrupa nada nuevo. Reintento en {_FPCALC_REINTENTO_S:.0f}s. "
        f"Cache: {_FPCALC_CACHE_DIR}  autodescarga: {_FPCALC_AUTODOWNLOAD}"
    )
    return None


def estado_fpcalc():
    """Para el panel admin: ¿esta la huella acustica funcionando AHORA?

    Sin esto la unica forma de saberlo era leer los logs — y el fallo no lleva
    la palabra «error», asi que ni filtrando por ella aparecia. Un apagon de la
    huella podia durar dias sin que nada lo dijera; de hecho duro.

    TRES ESTADOS, NO UN BOOLEANO. La primera version devolvia
    `disponible: bool(_fpcalc_path)` y el embudo pintaba la alarma roja en
    cuanto era False. En la primera lectura real (2026-09-06) salio
    «APAGADA» con `fallos_seguidos: 0` — o sea la alarma diciendo que no hay
    binario cuando lo que pasaba es que **nadie habia pedido fpcalc todavia en
    ese worker**. Tras cada deploy hay una ventana asi hasta el primer
    `/analyze`, o sea que el aviso saltaba en falso constantemente.

    «No» y «no lo se» compartiendo señal, otra vez — la misma razon por la que
    en Duplicados se separan `clusters` de `without_cluster`. Y una alarma que
    grita en falso es peor que no tenerla: entrena a ignorarla, y la proxima
    caida de verdad pasa desapercibida.

      `ok`            resuelto y en uso.
      `caido`         se intento y fallo. AQUI SI: ningun track sale con huella.
      `sin_intentar`  aun no se ha pedido en este worker. NO es un fallo.

    En `sin_intentar` se mira ademas si el binario ESTA en disco, con
    `_resolve_existing_fpcalc()`, que solo hace `stat`/`which` y **no
    descarga**: que un endpoint admin dispare una descarga seria un efecto
    secundario feo. Asi «no se ha pedido» deja de ser un encogimiento de
    hombros y dice si, cuando se pida, va a estar.
    """
    if _fpcalc_path:
        estado, listo = 'ok', True
    elif _fpcalc_fallos:
        estado, listo = 'caido', False
    else:
        estado = 'sin_intentar'
        try:
            listo = bool(_resolve_existing_fpcalc())
        except Exception:  # noqa: BLE001 - informar nunca puede romper
            listo = None

    return {
        'estado': estado,
        # Se mantiene por compatibilidad, pero SOLO es True en `ok`. No lo uses
        # para decidir: `False` no distingue «caido» de «aun no se ha pedido».
        'disponible': estado == 'ok',
        'binario_en_disco': listo,
        'ruta': _fpcalc_path,
        'fallos_seguidos': _fpcalc_fallos,
        'cache_dir': _FPCALC_CACHE_DIR,
        'autodescarga': _FPCALC_AUTODOWNLOAD,
        'nota': (
            'estado=caido significa que AHORA MISMO ningun track sale con '
            'huella acustica: la memoria colectiva apagada. estado='
            'sin_intentar NO es un fallo — es un worker que aun no ha '
            'analizado nada; mira `binario_en_disco`.'
        ),
    }

# Umbral de distancia Hamming normalizada (0..1) bajo el cual dos fingerprints
# se consideran el MISMO audio. El mismo audio re-encoded a otro codec mide
# ~0.0001 (CLAUDE.md 2026-05-04); audio DISTINTO mide ~0.4-0.5 (aleatorio =
# 0.5). 0.15 deja un margen amplio y seguro entre ambos regimenes.
MATCH_THRESHOLD = 0.15

# Posiciones de desplazamiento a probar al alinear dos fingerprints. Compensa
# el encoder-delay / padding (LAME, boundaries del decoder) que corre el array
# unas pocas posiciones sin cambiar el audio. Cada shift es O(n); barrido barato.
_MAX_ALIGN_SHIFT = 3

# Minimo de subfingerprints solapados para que una comparacion sea fiable. Por
# debajo (tracks muy cortos, fingerprints truncados) no arriesgamos un match
# espurio: se devuelve distancia maxima.
_MIN_OVERLAP = 8

# Una huella que NO DICE NADA no se agrupa con otras (2026-11-19). El
# diagnóstico de la limpieza encontró 282 grupos con temas de nombres
# distintos bajo la misma huella: notas de piano, kicks, hi-hats y sonidos de
# un juego (un segundo de audio son ~8 valores, y con `_MIN_OVERLAP` = 8 casan
# entre sí), y canciones que no tenían nada que ver entre ellas, con la huella
# de un fichero mudo o truncado (siempre el mismo valor). Juntas compartían
# cues, rejilla y notas. Por debajo de `MIN_VALORES_PARA_AGRUPAR` (unos 25 s
# de audio), de `MIN_SEGUNDOS_PARA_AGRUPAR`, o con menos de una cuarta parte
# de valores distintos, el tema se queda en su propio grupo.
MIN_VALORES_PARA_AGRUPAR = 200
MIN_SEGUNDOS_PARA_AGRUPAR = 30.0
MIN_PARTE_DISTINTA = 0.25


def huella_que_no_dice_nada(ints, duration=None):
    """¿Es demasiado corta, o casi siempre el mismo valor (silencio, un
    fichero roto)? Entonces no se agrupa con nadie."""
    n = 0 if ints is None else len(ints)
    if n == 0:
        return True
    if n < MIN_VALORES_PARA_AGRUPAR:
        return True
    if duration is not None and 0 < duration < MIN_SEGUNDOS_PARA_AGRUPAR:
        return True
    try:
        if _np is not None and isinstance(ints, _np.ndarray):
            distintos = len(_np.unique(ints))
        else:
            distintos = len(set(int(x) for x in ints))
    except (TypeError, ValueError):
        return True
    return distintos < MIN_PARTE_DISTINTA * n


def _fpcalc_una_pasada(fpcalc_bin, file_path, timeout):
    """Una invocación de fpcalc. Devuelve `(ints, motivo)`.

    `ints` es la lista de subfingerprints, o None si no salió. `motivo` es una
    cadena corta para el log, o None si fue bien. Se parte así para poder
    llamarlo DOS veces —sobre el original y sobre el transcodificado— sin
    duplicar el parseo ni el manejo de errores.
    """
    try:
        out = subprocess.run(
            [fpcalc_bin, '-raw', '-json', file_path],
            capture_output=True, text=True, timeout=timeout,
        )
    except FileNotFoundError:
        return None, 'fpcalc no instalado'
    except subprocess.TimeoutExpired:
        return None, f'timeout ({timeout}s)'
    except Exception as e:  # noqa: BLE001 - best-effort, nunca romper /analyze
        return None, f'fallo: {e}'

    if out.returncode != 0:
        return None, (
            f"exit {out.returncode}: {(out.stderr or '').strip()[:200]}"
        )
    try:
        data = json.loads(out.stdout)
    except Exception as e:  # noqa: BLE001
        return None, f'json invalido: {e}'
    fp = data.get('fingerprint')
    if isinstance(fp, list) and fp:
        return [int(x) & 0xFFFFFFFF for x in fp], None
    # Exit 0 y sin array: fpcalc dijo que todo bien y no trajo huella. Es otro
    # caso distinto y no tenia mensaje ninguno — se contaba como «sin huella»
    # sin dejar una sola linea en el log.
    return None, 'exit 0 pero sin fingerprint'


def _merece_transcodificar(motivo):
    """¿Vale la pena reintentar este fallo pasando el audio por ffmpeg?

    **Se decide por el MENSAJE, no por el codigo de salida**, y eso costo una
    recomendacion equivocada el 2026-09-08: se habia clasificado `exit 3` como
    «no decodifica» y `exit 2` como «huella vacia», y los logs de produccion
    traian `exit 2` con el mensaje de decodificacion. El codigo de salida de
    fpcalc no separa las dos causas; el texto si.

    Se reintenta cuando fpcalc no supo LEER el audio, porque ahi hay algo que
    ganar: si el analisis de ese track salio bien —y `_attach_acoustic` solo
    corre en ese caso—, librosa pudo con el fichero, asi que ffmpeg tambien
    podra. Son MP3 viejos con la cabecera rota, tipicamente acapellas que
    llevan veinte años rulando.

    NO se reintenta:
      - `Empty fingerprint`: decodifico bien y la huella salio vacia (audio
        demasiado corto o silencio). Transcodificar no lo alarga.
      - timeout: el fichero es largo o el disco va lento; meter un transcode
        delante solo lo empeora.
      - `fpcalc no instalado` / `no disponible`: no es el fichero, es el
        binario. Eso lo cubre `ensure_fpcalc`.
    """
    if not motivo:
        return False
    m = motivo.lower()
    if 'empty fingerprint' in m:
        return False
    if 'timeout' in m or 'no instalado' in m:
        return False
    return 'decoding' in m or 'invalid data' in m


def _transcodificar_a_wav(file_path, timeout):
    """Pasa el audio por ffmpeg a WAV mono 16 kHz. Devuelve la ruta temporal o
    None. Quien llama se encarga de borrarla.

    Mono y 16 kHz no es un capricho de tamaño: fpcalc remuestrea a mono 11 025
    Hz por dentro de todas formas, asi que no se pierde nada que el fingerprint
    fuera a usar, y un WAV de 5 minutos baja de ~50 MB a ~10. En Render, con UN
    worker, esa diferencia importa.

    `-nostdin` porque ffmpeg se come stdin si puede y aqui corre dentro de una
    peticion; `-v error` para que su ruido no se confunda con el nuestro.
    """
    fd, destino = tempfile.mkstemp(suffix='.wav', prefix='fpcalc_')
    os.close(fd)
    try:
        out = subprocess.run(
            [ffmpeg_bin(), '-nostdin', '-v', 'error', '-y',
             '-i', file_path, '-ac', '1', '-ar', '16000', destino],
            capture_output=True, text=True, timeout=timeout,
        )
        if out.returncode != 0 or os.path.getsize(destino) == 0:
            logger.warning(
                f"[Acoustic] ffmpeg no pudo transcodificar: "
                f"{(out.stderr or '').strip()[:200]}"
            )
            os.unlink(destino)
            return None
        return destino
    except Exception as e:  # noqa: BLE001 - best-effort
        logger.warning(f"[Acoustic] ffmpeg fallo: {e}")
        try:
            os.unlink(destino)
        except OSError:
            pass
        return None


# La ultima huella de cada fichero, por (ruta, tamaño, fecha). Un análisis con
# nombre basura pasaba DOS veces por fpcalc sobre el mismo temporal: una en
# `_cluster_clean_identity` (heredar la identidad del cluster antes de AudD) y
# otra en `_attach_acoustic` (guardar la huella). Segundos de CPU tirados por
# tema. Solo se recuerda lo que SALE BIEN: memoizar el fallo es lo que apagó
# la huella para todos hasta el siguiente deploy (`Analyzer_backend#79`).
_HUELLAS_RECIENTES = OrderedDict()
_HUELLAS_LOCK = threading.Lock()
_HUELLAS_MAX = 8


def _clave_de_fichero(file_path):
    try:
        st = os.stat(file_path)
    except (OSError, TypeError, ValueError):
        return None
    return (os.path.abspath(file_path), st.st_size, st.st_mtime_ns)


def compute_raw_chromaprint(file_path, timeout=30, etiqueta=None):
    """`_calcular_raw_chromaprint`, recordando la última huella de cada fichero
    (ver `_HUELLAS_RECIENTES`). Mismo contrato: lista de int o None."""
    clave = _clave_de_fichero(file_path)
    if clave is not None:
        with _HUELLAS_LOCK:
            hecha = _HUELLAS_RECIENTES.get(clave)
            if hecha is not None:
                _HUELLAS_RECIENTES.move_to_end(clave)
                return list(hecha)
    ints = _calcular_raw_chromaprint(file_path, timeout=timeout,
                                     etiqueta=etiqueta)
    if ints and clave is not None:
        with _HUELLAS_LOCK:
            _HUELLAS_RECIENTES[clave] = tuple(ints)
            while len(_HUELLAS_RECIENTES) > _HUELLAS_MAX:
                _HUELLAS_RECIENTES.popitem(last=False)
    return ints


def _calcular_raw_chromaprint(file_path, timeout=30, etiqueta=None):
    """Extrae el fingerprint Chromaprint crudo con `fpcalc -raw -json`.

    Devuelve una lista de int (subfingerprints uint32) o None si fpcalc no esta
    disponible / falla. Mismo binario que usa el cliente desktop, asi que el
    array es consistente entre backend y cliente.

    Resuelve el binario via ensure_fpcalc(): FPCALC_BIN explícito (motor local,
    bundle PyInstaller), 'fpcalc' en PATH, o binario estático auto-descargado a
    disco persistente (Render no ofrece libchromaprint-tools en apt — ver
    ensure_fpcalc). None si no hay forma de tenerlo.

    `etiqueta`: COMO SE LLAMA ESTO EN LOS LOGS, y no es cosmetico.

    En Render `file_path` es un temporal con nombre aleatorio
    (`/tmp/tmpab12cd.mp3`), asi que loguearlo no identifica nada: te enteras de
    que fpcalc fallo tres veces esta semana y no de sobre QUE. Y esa es justo
    la pregunta que decide, porque las dos respuestas piden cosas opuestas —
    fichero roto (no hay nada que arreglar) contra formato que fpcalc no traga
    y el ffmpeg del bundle si (se transcodifica a WAV y se reintenta).

    Quien llama sabe el nombre de verdad (`track_data['filename']`) y la
    huella; aqui solo llega el temporal. Por eso se pasa desde fuera. Si no
    viene, se cae al basename, que al menos da la extension.
    """
    nombre = etiqueta or os.path.basename(file_path or '?')
    fpcalc_bin = ensure_fpcalc()
    if not fpcalc_bin:
        logger.warning("[Acoustic] fpcalc no disponible; sin huella acustica")
        return None

    ints, motivo = _fpcalc_una_pasada(fpcalc_bin, file_path, timeout)
    if ints:
        return ints

    if not _merece_transcodificar(motivo):
        logger.warning(f"[Acoustic] fpcalc {motivo} en {nombre!r}")
        return None

    # SEGUNDA PASADA sobre el audio transcodificado.
    #
    # Medido en produccion el 2026-09-08: TODOS los fallos de huella vivos eran
    # `Error decoding audio frame`, sobre acapellas viejas. Y `_attach_acoustic`
    # solo corre cuando el analisis ha ido bien, asi que en esos ficheros
    # librosa SI pudo leer el audio — el unico que no podia era el decoder que
    # fpcalc lleva dentro. Eran huellas que se estaban tirando pudiendo sacarse.
    logger.warning(
        f"[Acoustic] fpcalc {motivo} en {nombre!r}; reintento via ffmpeg"
    )
    wav = _transcodificar_a_wav(file_path, timeout)
    if not wav:
        return None
    try:
        ints2, motivo2 = _fpcalc_una_pasada(fpcalc_bin, wav, timeout)
        if ints2:
            # Linea propia y contable a proposito: sin ella no habria forma de
            # saber cuantos tracks rescata esto, y «no se nota» es la razon por
            # la que una funcion se queda años sin que nadie sepa si sirve.
            logger.warning(f"[Acoustic] RESCATADO via ffmpeg: {nombre!r}")
            return ints2
        logger.warning(
            f"[Acoustic] ni con ffmpeg: {nombre!r} ({motivo2})"
        )
        return None
    finally:
        try:
            os.unlink(wav)
        except OSError:
            pass


def encode_raw(ints):
    """Serializa el array de subfingerprints a string compacto (base64 de
    uint32 big-endian) para persistir en `tracks.chromaprint`. None si vacio."""
    if not ints:
        return None
    packed = struct.pack(f'>{len(ints)}I', *[i & 0xFFFFFFFF for i in ints])
    return base64.b64encode(packed).decode('ascii')


def decode_raw(s):
    """Inverso de encode_raw. Devuelve lista de int, o [] si es None/invalido."""
    if not s:
        return []
    try:
        packed = base64.b64decode(s)
        n = len(packed) // 4
        if n == 0:
            return []
        return list(struct.unpack(f'>{n}I', packed[:n * 4]))
    except Exception:  # noqa: BLE001 - dato corrupto en BD no debe romper nada
        return []


def decode_raw_np(s):
    """Como `decode_raw` pero devuelve un ndarray uint32 (o None).

    Solo para el CAMINO CALIENTE del clustering: `find_acoustic_cluster`
    decodifica un candidato por track de duracion similar y despues llama a
    `hamming_distance`, que trabaja con numpy. Devolviendo ya el array nos
    ahorramos una conversion lista->ndarray por candidato, que tras vectorizar
    el Hamming pasaba a ser el coste dominante del barrido.

    `decode_raw` se mantiene devolviendo lista a proposito: sus llamadores
    hacen `if not raw`, y sobre un ndarray de longitud >1 eso lanza
    ValueError ("truth value of an array is ambiguous").
    """
    if not s or not _NUMPY_OK:
        return None
    try:
        packed = base64.b64decode(s)
        n = len(packed) // 4
        if n == 0:
            return None
        return _np.frombuffer(packed[:n * 4], dtype='>u4').astype(_np.uint32)
    except Exception:  # noqa: BLE001 - dato corrupto en BD no debe romper nada
        return None


def acoustic_key(ints):
    """Clave EXACTA del fingerprint: MD5 hex del array empaquetado.

    Dos fingerprints identicos (mismo audio + mismo codec, tags/filename
    distintos) dan la MISMA key -> dedup O(1) por indice, sin barrido Hamming.
    Es el 'nuevo cluster id' cuando un audio se ve por primera vez.
    """
    if not ints:
        return None
    packed = struct.pack(f'>{len(ints)}I', *[i & 0xFFFFFFFF for i in ints])
    return hashlib.md5(packed).hexdigest()


# Tabla de popcount por byte, pre-computada una vez. Con numpy, contar los bits
# de un array de uint32 es indexar esta tabla con la vista de bytes del XOR:
# vectorizado y sin bucle Python.
try:
    import numpy as _np

    _POPCOUNT8 = _np.unpackbits(
        _np.arange(256, dtype=_np.uint8)[:, None], axis=1
    ).sum(axis=1).astype(_np.uint16)
    _NUMPY_OK = True
except Exception:  # pragma: no cover - numpy es dependencia fija, pero no rompemos
    _np = None
    _POPCOUNT8 = None
    _NUMPY_OK = False


def _hamming_py(fp_a, fp_b):
    """Implementacion de referencia en Python puro (fallback y oraculo de test)."""
    best = 1.0
    for shift in range(-_MAX_ALIGN_SHIFT, _MAX_ALIGN_SHIFT + 1):
        if shift >= 0:
            a, b = fp_a[shift:], fp_b
        else:
            a, b = fp_a, fp_b[-shift:]
        n = min(len(a), len(b))
        if n < _MIN_OVERLAP:
            continue
        diff_bits = 0
        for i in range(n):
            diff_bits += bin((a[i] ^ b[i]) & 0xFFFFFFFF).count('1')
        dist = diff_bits / (32.0 * n)
        if dist < best:
            best = dist
    return best


def hamming_distance(fp_a, fp_b):
    """Distancia Hamming NORMALIZADA (0..1) entre dos fingerprints Chromaprint.

    Alinea por la longitud minima y prueba pequenos desplazamientos (encoder
    delay), quedandose con el minimo. Devuelve 1.0 si no hay solape suficiente
    (`_MIN_OVERLAP`) para comparar con fiabilidad.

    RENDIMIENTO (auditoria 2026-08-09): esta funcion es el cuello de botella del
    clustering. `find_acoustic_cluster` la llama una vez por candidato con
    duracion similar, y la llaman /analyze, /cache-analysis, /cluster-best y
    /backfill-fingerprint — este ultimo una vez POR TRACK durante el backfill de
    la biblioteca, o sea O(N^2). En Python puro medimos 2,46 ms por comparacion
    con n=950 (7 desplazamientos x 950 enteros con bin().count('1')), lo que a
    500 candidatos son 1,23 s BLOQUEANDO el event loop del unico worker.
    Vectorizada con numpy da 0,126 ms — x19 — y el resultado es identico bit a
    bit (`test_acoustic_fingerprint` lo compara contra `_hamming_py`).
    """
    # OJO: `if not fp_a` lanza ValueError sobre un ndarray de longitud >1
    # ("truth value of an array is ambiguous"). Comprobamos por longitud para
    # aceptar indistintamente listas y arrays — el camino caliente pasa arrays.
    if fp_a is None or fp_b is None or len(fp_a) == 0 or len(fp_b) == 0:
        return 1.0
    if not _NUMPY_OK:
        return _hamming_py(fp_a, fp_b)

    a_full = fp_a if isinstance(fp_a, _np.ndarray) else _np.asarray(fp_a, dtype=_np.uint32)
    b_full = fp_b if isinstance(fp_b, _np.ndarray) else _np.asarray(fp_b, dtype=_np.uint32)

    best = 1.0
    for shift in range(-_MAX_ALIGN_SHIFT, _MAX_ALIGN_SHIFT + 1):
        if shift >= 0:
            a, b = a_full[shift:], b_full
        else:
            a, b = a_full, b_full[-shift:]
        n = min(len(a), len(b))
        if n < _MIN_OVERLAP:
            continue
        # `.view(uint8)` reinterpreta el XOR de uint32 como 4 bytes cada uno;
        # la suma del popcount por byte es la de los 32 bits.
        diff_bits = int(_POPCOUNT8[(a[:n] ^ b[:n]).view(_np.uint8)].sum())
        dist = diff_bits / (32.0 * n)
        if dist < best:
            best = dist
    return best


def fingerprints_match(fp_a, fp_b, threshold=MATCH_THRESHOLD):
    """True si dos fingerprints son el MISMO audio (Hamming < threshold)."""
    return hamming_distance(fp_a, fp_b) < threshold


# ── Descartar rápido ─────────────────────────────────────────
#
# Con 150.000 huellas, cada tema nuevo se comparaba ENTERO con unos 4.700 (los
# de su misma duración ± 2,5 s): más de un segundo de CPU por análisis. Dos
# canciones distintas difieren en la mitad de los bits, así que basta con mirar
# unos cuantos valores repartidos para saber que no son la misma.
_MUESTRA = 256
# Un mismo audio está por debajo de MATCH_THRESHOLD (0,15); dos distintos, en
# 0,5. Con 256 valores (8.192 bits) la muestra se desvía centésimas.
_DESCARTE = 0.28


def las_que_pueden_ser(query, candidatas):
    """De [candidatas] (arrays), los índices de las que pueden ser el mismo
    audio que [query], con las mismas alineaciones que `hamming_distance`. No
    decide: a las que quedan se les mide la distancia entera."""
    if not _NUMPY_OK or not isinstance(query, _np.ndarray):
        return list(range(len(candidatas)))
    s = _MAX_ALIGN_SHIFT
    m = int(len(query) * 0.9)
    if m < 2 * s + _MUESTRA:
        return list(range(len(candidatas)))
    # Una bastante más corta (un fichero cortado) no llega a la muestra: esa se
    # compara entera.
    quedan = [i for i, c in enumerate(candidatas) if len(c) < m]
    largas = [i for i, c in enumerate(candidatas) if len(c) >= m]
    if largas:
        idx = _np.linspace(s, m - s - 1, _MUESTRA).astype(_np.int64)
        b = _np.stack([candidatas[i][idx] for i in largas])
        mejor = _np.full(len(largas), 1.0)
        for shift in range(-s, s + 1):
            bits = _POPCOUNT8[(b ^ query[idx + shift]).view(_np.uint8)]
            mejor = _np.minimum(mejor, bits.sum(axis=1) / (32.0 * _MUESTRA))
        quedan += [i for i, d in zip(largas, mejor) if d <= _DESCARTE]
    return sorted(quedan)

"""
ffmpeg del motor, librosa sin ruido en stderr y beat_track sin sorpresas.
"""
import contextlib
import os
import logging
import sys
import librosa


logger = logging.getLogger(__name__)


def ffmpeg_bin() -> str:
    """La ruta del ffmpeg de ESTE servidor: el que lleva dentro el motor local
    (`local_engine` pone `FFMPEG_BIN`) o, en Render, el del PATH.

    Toda llamada pasa por aquí. Hasta el 2026-12-27 la lectura de repuesto lo
    llamaba por su nombre, y el de la app no está en el PATH: en Windows, donde
    nada más sabe abrirlos, ningún `.m4a` se analizaba con el motor local."""
    return os.environ.get('FFMPEG_BIN') or 'ffmpeg'


def beat_track_seguro(y, sr, **kwargs):
    """`librosa.beat.beat_track` que no se cae con audio sin percusion.

    `trim=True` (el defecto de librosa) recorta los beats debiles del principio
    y del final. Cuando NINGUNO pasa el umbral, librosa hace
    `beats[valid.min():valid.max()]` sobre un array VACIO y revienta con
    «zero-size array to reduction operation minimum which has no identity».
    Es un fallo suyo, no nuestro, y pasa con audio sin percusion, casi silencio
    o muy corto — o sea con intros ambientales y con chunks de un track largo.

    Reintentar sin recorte da el MISMO tempo y se salta la funcion que peta.

    Esta guarda existia desde el 2026-08-19, pero solo en `analyze_audio`, y
    `beat_track` se llama desde tres sitios mas. En los otros el fallo no se
    veia porque cada uno lo tragaba a su manera, que es peor que un error:

      · `/identify` -> el `except Exception` del re-analisis se comia BPM, key
        y energia enteros por no poder recortar unos beats de los bordes.
      · `ChunkedAudioAnalyzer.analyze_chunk_bpm` -> devolvia **120 BPM** de
        default. Un chunk mudo contaminaba el BPM agregado del track largo con
        un numero inventado, sin un solo error en ningun lado. (Desde el
        2026-10-06 ya no hay BPM por trozo: el tema largo se mide como el
        corto, sobre su envolvente cosida — `rasgos_del_tema.tempo_y_beats`.)

    Por eso la regla vive aqui y no repetida en cada sitio.
    """
    try:
        return librosa.beat.beat_track(y=y, sr=sr, **kwargs)
    except ValueError as e:
        if kwargs.get('trim') is False:
            raise
        logger.warning(
            f"[BPM] beat_track fallo ({e}); reintento sin trim. "
            "Audio sin percusion o demasiado corto."
        )
        kwargs['trim'] = False
        return librosa.beat.beat_track(y=y, sr=sr, **kwargs)


@contextlib.contextmanager
def silence_native_stderr():
    """Silencia el FD 2 (stderr) durante la operacion envuelta.

    libmpg123 / libsndfile / libavcodec escriben sus warnings de MP3
    corruptos directamente al descriptor de stderr (no via logging de
    Python), inundando los logs de Render con lineas tipo
    "[src/libmpg123/parse.c:skip_junk():1276] error: Giving up...".
    Nuestro codigo Python ya maneja los fallos via try/except, asi que
    esos mensajes son ruido. Aqui redirigimos FD 2 a /dev/null solo
    durante la llamada (deberia durar ~1-2s para una carga de audio).

    Si por lo que sea no podemos redirigir, dejamos pasar la operacion
    sin silenciar — perderemos limpieza de logs pero no funcionalidad.
    """
    if os.name == 'nt' or not hasattr(os, 'dup2'):
        yield
        return
    try:
        sys.stderr.flush()
    except Exception:
        pass
    devnull_fd = None
    saved_fd = None
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_fd = os.dup(2)
        os.dup2(devnull_fd, 2)
    except OSError:
        if saved_fd is not None:
            try:
                os.close(saved_fd)
            except OSError:
                pass
            saved_fd = None
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass
            devnull_fd = None
        yield
        return
    try:
        yield
    finally:
        try:
            os.dup2(saved_fd, 2)
        except OSError:
            pass
        try:
            os.close(saved_fd)
        except OSError:
            pass
        try:
            os.close(devnull_fd)
        except OSError:
            pass



# NOTA: `classify_track_type` (version string vieja) se borro aqui — estaba
# muerta (no la importaba nadie). La version viva es
# `rasgos_del_tema.classify_track_type` (Fase 1 v2: devuelve dict con
# confidence + alternativas), la MISMA para los dos caminos de /analyze desde
# el 2026-10-06 (antes el de trozos tenia una copia). No la recrees aqui.
# Y `detect_vocals_improved` tambien se borro ese dia: decia «con voces» a
# casi cualquier tema con agudos (ver `main.analyze_audio`).

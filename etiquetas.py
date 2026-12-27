"""Las etiquetas de un fichero de audio: artista, título, sello, género…

Un solo lector para todos los formatos que se aceptan (`config.SUPPORTED_FORMATS`).
Hasta el 2026-12-27 solo se leían MP3, FLAC y M4A: un AIFF o un WAV comprado —con
su ID3 dentro— entraba con el nombre del fichero, el género de una búsqueda y la
tonalidad del DSP. Y una etiqueta con VARIOS valores (dos artistas en ID3v2.4) la
da mutagen con un NUL en medio: «Bicep\\x00Hammer» se veía pegado en la app y
dejaba ilegible el XML entero de un export a Rekordbox o Traktor.
"""
import logging
import os
import re
import struct
from typing import Dict, List

logger = logging.getLogger(__name__)

CAMPOS = ('title', 'artist', 'album', 'label', 'year', 'genre', 'bpm', 'key',
          'isrc')

# Campo → dónde lo guarda cada formato, por orden de preferencia.
_ID3 = {
    'title': ('TIT2',), 'artist': ('TPE1',), 'album': ('TALB',),
    'label': ('TPUB',), 'year': ('TDRC', 'TYER', 'TDRL'), 'genre': ('TCON',),
    'bpm': ('TBPM',), 'isrc': ('TSRC',),
    # TKEY son 3 caracteres y no admite «Bbm»: Mixed In Key y otros la dejan
    # en un TXXX.
    'key': ('TKEY', 'TXXX:INITIALKEY', 'TXXX:INITIAL KEY', 'TXXX:KEY'),
}
_VORBIS = {
    'title': ('title',), 'artist': ('artist',), 'album': ('album',),
    'label': ('label', 'organization', 'publisher'),
    'year': ('date', 'year'), 'genre': ('genre',), 'bpm': ('bpm',),
    'key': ('initialkey', 'key'), 'isrc': ('isrc',),
}
_ITUNES = '----:com.apple.iTunes:'
_MP4 = {
    'title': ('\xa9nam',), 'artist': ('\xa9ART',), 'album': ('\xa9alb',),
    'label': (_ITUNES + 'LABEL', _ITUNES + 'publisher'),
    'year': ('\xa9day',), 'genre': ('\xa9gen',), 'bpm': ('tmpo',),
    'key': (_ITUNES + 'initialkey', _ITUNES + 'KEY', _ITUNES + 'Initial Key'),
    'isrc': (_ITUNES + 'ISRC',),
}
_WMA = {
    'title': ('Title',), 'artist': ('Author',), 'album': ('WM/AlbumTitle',),
    'label': ('WM/Publisher',), 'year': ('WM/Year',), 'genre': ('WM/Genre',),
    'bpm': ('WM/BeatsPerMinute',), 'key': ('WM/InitialKey',),
    'isrc': ('WM/ISRC',),
}
# El «LIST INFO» de un WAV, que es lo que escriben ffmpeg y muchos editores.
_INFO = {
    'title': ('INAM',), 'artist': ('IART',), 'album': ('IPRD',),
    'year': ('ICRD',), 'genre': ('IGNR',),
}


def _valores(v) -> List[str]:
    """Los valores de una etiqueta, cada uno en una línea y sin repetir."""
    if v is None:
        return []
    if not isinstance(v, (list, tuple)):  # un marco de ID3
        v = getattr(v, 'genres', None) or getattr(v, 'text', None) or [v]
    salen: List[str] = []
    for x in v:
        if isinstance(x, bytes):
            x = x.decode('utf-8', 'ignore')
        for parte in str(x).split('\x00'):
            parte = ' '.join(re.sub(r'[\x00-\x1f\x7f]', ' ', parte).split())
            if parte and parte not in salen:
                salen.append(parte)
    return salen


def _en_minusculas(etiquetas) -> Dict:
    """Cada programa escribe «INITIALKEY», «initialkey» o «InitialKey»."""
    return {k.lower(): v for k, v in etiquetas.items()}


def _abrir(ruta: str):
    """(tabla de campos, etiquetas) del fichero, o (None, {})."""
    from mutagen import File
    from mutagen._vorbis import VComment
    from mutagen.asf import ASFTags
    from mutagen.id3 import ID3, ID3NoHeaderError
    from mutagen.mp4 import MP4Tags

    if ruta.lower().endswith(('.mp3', '.aac')):
        # Sin pasar por el audio: un MP3 truncado conserva sus etiquetas, y el
        # ID3 que un AAC suelto lleva delante mutagen no lo mira.
        try:
            return _ID3, _en_minusculas(ID3(ruta))
        except ID3NoHeaderError:
            pass
    t = getattr(File(ruta), 'tags', None)
    for clase, tabla in ((ID3, _ID3), (VComment, _VORBIS), (MP4Tags, _MP4),
                         (ASFTags, _WMA)):
        if isinstance(t, clase):
            return tabla, _en_minusculas(t)
    return {}, {}


def _info_del_wav(ruta: str) -> Dict[str, str]:
    """Lo que dice el bloque «LIST INFO» de un WAV. Se salta el audio."""
    info: Dict[str, str] = {}
    with open(ruta, 'rb') as f:
        if f.read(12)[:4] not in (b'RIFF', b'RF64'):
            return info
        for _ in range(64):
            cab = f.read(8)
            if len(cab) < 8:
                break
            nombre, largo = cab[:4], struct.unpack('<I', cab[4:])[0]
            sigue = f.tell() + largo + (largo & 1)
            if nombre == b'LIST' and largo < 1 << 20 and f.read(4) == b'INFO':
                while f.tell() + 8 <= sigue:
                    clave, n = struct.unpack('<4sI', f.read(8))
                    if n > sigue - f.tell():
                        break
                    crudo = f.read(n + (n & 1))[:n].split(b'\x00')[0]
                    try:
                        texto = crudo.decode('utf-8')
                    except UnicodeDecodeError:
                        texto = crudo.decode('cp1252', 'ignore')
                    info[clave.decode('ascii', 'ignore').lower()] = texto
            f.seek(sigue)
    return info


def _campo(tabla: Dict, etiquetas: Dict, campo: str) -> List[str]:
    for clave in tabla.get(campo, ()):
        try:
            v = _valores(etiquetas.get(clave.lower()))
        except Exception:  # una etiqueta rota no se lleva las demás
            v = []
        if v:
            return v
    return []


def extract_id3_metadata(file_path: str) -> Dict:
    """Las etiquetas de [file_path], de cualquier formato aceptado.

    Best-effort: con un fichero sin etiquetas o roto devuelve todo a `None`, y
    el análisis sigue con el nombre del fichero.
    """
    from audd_helper import isrc_valido

    datos: Dict = {c: None for c in CAMPOS}
    try:
        tabla, etiquetas = _abrir(file_path)
    except ImportError:
        logger.warning("mutagen no instalado. Ejecuta: pip install mutagen")
        return datos
    except Exception as e:
        # Warning, no error: muchos MP3 válidos no tienen ID3, y un fichero a
        # medio bajar (los errores de mutagen no son IOError ni ValueError) no
        # puede tumbar el análisis ni ensuciar el panel de errores.
        logger.warning("Sin etiquetas (%s): %s: %s",
                       os.path.splitext(file_path)[1], type(e).__name__, e)
        tabla, etiquetas = {}, {}

    leido = {c: _campo(tabla, etiquetas, c) for c in CAMPOS}
    if not leido['title'] and file_path.lower().endswith('.wav'):
        try:
            info = _info_del_wav(file_path)
            leido = {c: leido[c] or _campo(_INFO, info, c) for c in CAMPOS}
        except Exception as e:
            logger.warning("LIST INFO ilegible: %s: %s", type(e).__name__, e)

    for c, v in leido.items():
        if v:
            datos[c] = ', '.join(v) if c == 'artist' else v[0]
    if datos['year']:
        anio = re.search(r'\d{4}', datos['year'])
        datos['year'] = anio.group() if anio else None
    if datos['genre'] and datos['genre'].isdigit():
        datos['genre'] = None
    if datos['bpm']:
        n = re.search(r'\d+(?:[.,]\d+)?', datos['bpm'])
        datos['bpm'] = float(n.group().replace(',', '.')) if n else None
    datos['isrc'] = isrc_valido(datos['isrc'])
    return datos

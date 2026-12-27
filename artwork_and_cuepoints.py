"""
DJ ANALYZER - Artwork & Cue Points Module v2.3.0
====================================================
Modulo para extraccion de artwork y deteccion de cue points.

Exporta:
- extract_artwork_from_file()
- extract_id3_metadata()
- detect_cue_points()
- detect_beat_grid()
- save_artwork_to_cache()
- search_artwork_online()
- ARTWORK_CACHE_DIR
"""
from config import LASTFM_API_KEY, ARTWORK_CACHE_DIR
import portadas
import logging
import os
import requests
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

os.makedirs(ARTWORK_CACHE_DIR, exist_ok=True)

# ==================== 0. BUSQUEDA DE ARTWORK ONLINE ====================
#
# Auditado el 2026-09-26. La busqueda cogia el PRIMER resultado que tuviera
# imagen, sin mirar de quien era, y la guardaba bajo la huella: la veian todos
# los que tienen ese fichero. Y el ultimo recurso de Last.fm era la portada del
# ALBUM MAS POPULAR del artista (`artist.getTopAlbums`), o sea casi siempre la
# de otro disco. Ahora:
#   - se limpia el nombre y se prueban variantes (la ultima, solo por titulo,
#     es la unica que encuentra algo con el artista mal escrito);
#   - solo vale un resultado cuyo artista y titulo se parezcan a los buscados;
#   - Deezer primero (1000 px); iTunes solo con dos variantes; Last.fm solo con
#     `track.getInfo` (nombre exacto), sin el album popular;
#   - `buscar_portada` dice si fue «no hay» o «no contesto», que piden cosas
#     opuestas (ver `routes/analysis_artwork.py`).
# Es el espejo de `lib/services/busqueda_de_portadas.dart` en el cliente.

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Tuple

_TIMEOUT = 6


def es_imagen(b) -> bool:
    """JPEG, PNG, GIF o WEBP, por la cabecera."""
    if not b or len(b) < 12:
        return False
    return (b[:3] == b'\xff\xd8\xff' or b[:8] == b'\x89PNG\r\n\x1a\n'
            or b[:4] == b'GIF8' or (b[:4] == b'RIFF' and b[8:12] == b'WEBP'))


def mime_de(b) -> str:
    if b[:8] == b'\x89PNG\r\n\x1a\n':
        return 'image/png'
    if b[:4] == b'GIF8':
        return 'image/gif'
    if b[:4] == b'RIFF' and b[8:12] == b'WEBP':
        return 'image/webp'
    return 'image/jpeg'


def _plano(s: str) -> str:
    s = unicodedata.normalize('NFKD', s or '').lower()
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r'[^a-z0-9]+', ' ', s).strip()
    return s[4:] if s.startswith('the ') else s


def _suave(s: str) -> str:
    r = (s or '').replace('_', ' ')
    r = re.sub(r'\.(mp3|wav|flac|m4a|aiff?|aac|ogg)$', '', r, flags=re.I)
    r = re.sub(r'^\d{3,}[\s.\-]+', '', r)
    r = re.sub(r'(?<=\S)-[a-z0-9]{2,10}$', '', r)
    r = re.sub(r'[()\[\]{}]', ' ', r)
    return re.sub(r'\s+', ' ', r).strip()


def limpiar_titulo(s: str) -> str:
    r = (s or '').replace('_', ' ')
    r = re.sub(r'\([^)]*\)|\[[^\]]*\]|\{[^}]*\}', ' ', r)
    r = _suave(r)
    r = re.sub(r'\s+-\s+[^-]{1,30}$', '', r)
    r = re.sub(r'\b(original|extended|radio|club|album|dub)\s+(mix|edit|version)\b'
               r'|\bremaster(ed)?\b', ' ', r, flags=re.I)
    return re.sub(r'\s+', ' ', r).strip()


_SEPARADORES = re.compile(
    r'\s+(?:feat\.?|ft\.?|featuring|vs\.?|x|with|&|and|y)\s+|[,;/]', re.I)


def artista_principal(a: str) -> str:
    return _SEPARADORES.split(a or '')[0].strip()


def _se_parecen(a: str, b: str, umbral: float) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    corto, largo = sorted((a, b), key=len)
    if len(corto) >= 4 and f' {corto} ' in f' {largo} ':
        return True
    return SequenceMatcher(None, a, b).ratio() >= umbral


def mismo_artista(buscado: str, encontrado: str) -> bool:
    """Tolera una errata, acentos y colaboraciones en los dos lados."""
    b, e = _plano(buscado), _plano(encontrado)
    if _se_parecen(b, e, 0.8):
        return True
    principal = _plano(artista_principal(buscado))
    return any(_se_parecen(principal, _plano(p), 0.8) or _se_parecen(b, _plano(p), 0.8)
               for p in _SEPARADORES.split(encontrado or ''))


def mismo_titulo(buscado: str, encontrado: str) -> bool:
    b, e = _plano(limpiar_titulo(buscado)), _plano(limpiar_titulo(encontrado))
    if len(b) < 3 or len(e) < 3:
        return bool(b) and b == e
    return _se_parecen(b, e, 0.75)


def variantes_de_busqueda(artist: str, title: str):
    """(artista_buscado, titulo_buscado, [(artista|None, titulo), ...]) o None."""
    a, t = (artist or '').strip(), (title or '').strip()
    if not a:
        limpio = t.replace('_', ' ')
        if ' - ' in limpio:
            a, t = limpio.split(' - ', 1)
    a_suave, t_suave, t_fuerte = _suave(a), _suave(t), limpiar_titulo(t)
    if not a_suave or not t_fuerte:
        return None
    vistas, consultas = set(), []
    for ar, ti in ((a_suave, t_suave), (a_suave, t_fuerte),
                   (artista_principal(a_suave), t_fuerte), (None, t_fuerte)):
        clave = (_plano(ar or ''), _plano(ti))
        if ti and clave not in vistas:
            vistas.add(clave)
            consultas.append((ar, ti))
    return a_suave, t_fuerte, consultas


def _descargar(url: str) -> Tuple[Optional[Dict], bool]:
    """(portada, definitivo). Un 404 es «no hay»; lo demas, «no lo se»."""
    try:
        r = requests.get(url, timeout=_TIMEOUT)
    except requests.RequestException:
        return None, False
    if r.status_code == 200 and len(r.content) > 1000 and es_imagen(r.content):
        return {'url': url, 'data': r.content, 'mime_type': mime_de(r.content),
                'size': len(r.content)}, True
    return None, r.status_code in (404, 410)


def _json(url: str):
    """(json, definitivo)."""
    try:
        r = requests.get(url, timeout=_TIMEOUT)
    except requests.RequestException:
        return None, False
    if r.status_code != 200:
        return None, False
    try:
        return r.json(), True
    except ValueError:
        return None, False


def _primera_que_baje(urls, fuente) -> Tuple[Optional[Dict], bool]:
    definitivo = True
    for u in urls[:3]:
        portada, ok = _descargar(u)
        if portada:
            portada['source'] = fuente
            return portada, True
        definitivo = definitivo and ok
    return None, definitivo


def _deezer(consulta, artista_b, titulo_b) -> Tuple[Optional[Dict], bool]:
    from urllib.parse import quote
    ar, ti = consulta
    q = ti if ar is None else f'artist:"{ar}" track:"{ti}"'
    datos, ok = _json(f"https://api.deezer.com/search?q={quote(q)}"
                      f"&limit={25 if ar is None else 10}")
    if not ok or not isinstance(datos, dict) or datos.get('error'):
        return None, False
    urls = []
    for item in datos.get('data') or []:
        album = item.get('album') or {}
        portada = album.get('cover_xl') or album.get('cover_big')
        nombre = (item.get('artist') or {}).get('name') or ''
        titulo = item.get('title_short') or item.get('title') or ''
        if portada and mismo_artista(artista_b, nombre) and mismo_titulo(titulo_b, titulo):
            urls.append(portada)
    return _primera_que_baje(urls, 'deezer')


def _itunes(consulta, artista_b, titulo_b) -> Tuple[Optional[Dict], bool]:
    from urllib.parse import quote
    ar, ti = consulta
    term = f"{ar} {ti}" if ar else ti
    datos, ok = _json(f"https://itunes.apple.com/search?term={quote(term)}"
                      f"&media=music&entity=song&limit={25 if ar is None else 10}")
    if not ok or not isinstance(datos, dict):
        return None, False
    urls = []
    for item in datos.get('results') or []:
        portada = item.get('artworkUrl100') or ''
        if (portada and mismo_artista(artista_b, item.get('artistName') or '')
                and mismo_titulo(titulo_b, item.get('trackName') or '')):
            urls.append(portada.replace('100x100', '600x600'))
    return _primera_que_baje(urls, 'itunes')


def _lastfm(artista_b, titulo_b) -> Tuple[Optional[Dict], bool]:
    """Solo `track.getInfo`: el album de ESE tema. El `artist.getTopAlbums` de
    antes devolvia el album mas popular del artista, casi nunca el bueno."""
    if not LASTFM_API_KEY:
        return None, True
    from urllib.parse import quote
    datos, ok = _json("https://ws.audioscrobbler.com/2.0/?method=track.getInfo"
                      f"&api_key={LASTFM_API_KEY}&artist={quote(artista_b)}"
                      f"&track={quote(titulo_b)}&format=json")
    if not ok or not isinstance(datos, dict):
        return None, False
    if 'error' in datos:
        return None, True
    track = datos.get('track') or {}
    if not (mismo_artista(artista_b, (track.get('artist') or {}).get('name') or '')
            and mismo_titulo(titulo_b, track.get('name') or '')):
        return None, True
    urls = [i.get('#text') for i in reversed((track.get('album') or {}).get('image') or [])
            if i.get('#text')]
    return _primera_que_baje(urls, 'lastfm')


def buscar_portada(artist: str, title: str) -> Tuple[Optional[Dict], bool]:
    """La portada de ESE tema en internet, y si el «no» es definitivo.

    Definitivo = todas las fuentes contestaron y ninguna la tenia. Un 403 de
    iTunes, la cuota de Deezer o un timeout NO lo son: recordarlos como «no
    hay» dejaria el tema sin portada aunque la tenga.
    """
    variantes = variantes_de_busqueda(artist, title)
    if not variantes:
        return None, True
    artista_b, titulo_b, consultas = variantes
    definitivo = True
    for c in consultas:
        portada, ok = _deezer(c, artista_b, titulo_b)
        if portada:
            return portada, True
        definitivo = definitivo and ok
    for c in dict.fromkeys([consultas[0], consultas[-1]]):
        portada, ok = _itunes(c, artista_b, titulo_b)
        if portada:
            return portada, True
        definitivo = definitivo and ok
    portada, ok = _lastfm(artista_b, titulo_b)
    if portada:
        return portada, True
    return None, definitivo and ok


def search_artwork_online(artist: str, title: str, album: str = None) -> Optional[Dict]:
    """Compatibilidad: la portada verificada, o None. Ver `buscar_portada`."""
    if not artist or not title:
        return None
    try:
        return buscar_portada(artist, title)[0]
    except Exception as e:  # noqa: BLE001 - auxiliar, nunca tumba un analisis
        logger.warning(f"Busqueda de portada fallo: {type(e).__name__}: {e}")
        return None


def elegir_portada(file_path: str, artist: str, title: str,
                   audd_artwork: Optional[Dict] = None):
    """La portada que se guarda al analizar: (portada, embebida, fuente).

    **La del fichero gana.** Es parte de su contenido (la huella es el MD5 de
    ese contenido), es la que ensenan Rekordbox, Traktor y VirtualDJ, y una
    busqueda por texto, aunque se verifique, puede traer la de otra edicion.
    Antes se preferia la de internet si pesaba mas, sin comprobar de quien era.
    La unica que puede mejorarla es la de AudD, que identifica el AUDIO exacto.
    Por debajo de 10 KB la del fichero suele ser una miniatura: entonces se
    busca, y si no aparece nada se usa igual.
    """
    embebida = extract_artwork_from_file(file_path)
    tam = embebida.get('size', 0) if embebida else 0
    if audd_artwork and es_imagen(audd_artwork.get('data')) \
            and audd_artwork.get('size', 0) > tam:
        return audd_artwork, False, audd_artwork.get('source', 'audd')
    if embebida and tam >= 10000:
        return embebida, True, 'id3'
    if artist and title:
        online = search_artwork_online(artist, title)
        if online:
            return online, False, online.get('source', 'online')
    if embebida:
        return embebida, True, 'id3'
    return None, False, None


# ==================== 1. EXTRACCIN DE ARTWORK ====================

def extract_artwork_from_file(file_path: str) -> Optional[Dict]:
    """
    Extrae artwork embebido de archivos de audio (MP3, FLAC, M4A)
    
    Returns:
        Dict con 'data' (base64), 'mime_type', 'size' o None si no hay artwork
    """
    try:
        from mutagen import File as MutagenFile
        from mutagen.mp3 import MP3
        from mutagen.id3 import ID3, APIC
        from mutagen.flac import FLAC
        from mutagen.mp4 import MP4
        
        try:
            audio = MutagenFile(file_path)
        except Exception:
            # Tags corruptos/truncados (p.ej. WAV con un ID3 roto) revientan
            # mutagen (mutagen.wave.error / id3 IOError). Sin artwork NO
            # abortamos el analisis del track: devolvemos None y seguimos.
            return None
        
        if audio is None:
            return None
        
        artwork_data = None
        mime_type = 'image/jpeg'
        
        # MP3, y tambien AIFF y WAV: los tres llevan una etiqueta ID3 (en AIFF
        # y WAV, dentro de un bloque del contenedor). Antes AIFF/WAV caian en el
        # fallback generico, que busca `.pictures`, y no la tienen: sus
        # portadas no se leian nunca. Con varias imagenes manda la PORTADA
        # frontal (tipo 3), no la primera que aparezca.
        ext = file_path.lower()
        if (isinstance(audio, MP3) or ext.endswith(('.mp3', '.aiff', '.aif', '.aifc', '.wav'))):
            try:
                tags = audio.tags if getattr(audio, 'tags', None) is not None else ID3(file_path)
                fotos = [tags[k] for k in tags.keys() if k.startswith('APIC')]
                fotos = [f for f in fotos if es_imagen(f.data)]
                fotos.sort(key=lambda f: 0 if getattr(f, 'type', None) == 3 else 1)
                if fotos:
                    artwork_data = fotos[0].data
                    mime_type = fotos[0].mime or 'image/jpeg'
            except Exception:
                pass

        # FLAC
        elif isinstance(audio, FLAC):
            fotos = sorted((p for p in audio.pictures if es_imagen(p.data)),
                           key=lambda p: 0 if p.type == 3 else 1)
            if fotos:
                artwork_data = fotos[0].data
                mime_type = fotos[0].mime or 'image/jpeg'
        
        # M4A/MP4/AAC
        elif isinstance(audio, MP4) or file_path.lower().endswith(('.m4a', '.mp4', '.aac')):
            # audio.tags puede ser None en un MP4 truncado/incompleto (descarga
            # de nube a medias): mutagen lo reconoce como MP4 pero sin atomos de
            # metadata. `'covr' in None` reventaria con TypeError → aqui se
            # guarda antes de indexar.
            if audio.tags and 'covr' in audio.tags:
                covers = audio.tags['covr']
                if covers:
                    artwork_data = bytes(covers[0])
                    # MP4 cover format: 13=JPEG, 14=PNG
                    if hasattr(covers[0], 'imageformat'):
                        mime_type = 'image/png' if covers[0].imageformat == 14 else 'image/jpeg'
        
        # Fallback generico para otros formatos
        else:
            if hasattr(audio, 'pictures') and audio.pictures:
                pic = audio.pictures[0]
                artwork_data = pic.data
                mime_type = getattr(pic, 'mime', 'image/jpeg')
        
        # Lo que no es una imagen no se guarda como portada: se serviria rota.
        if artwork_data and es_imagen(artwork_data):
            return {
                'data': artwork_data,  # Devuelve bytes directamente
                'mime_type': mime_de(artwork_data),
                'size': len(artwork_data),
            }
        
        return None
        
    except ImportError:
        logger.warning("mutagen no instalado. Ejecuta: pip install mutagen")
        return None
    except (FileNotFoundError, IOError, OSError) as e:
        logger.error(f"Error extrayendo artwork: {e}")
        return None
    except Exception as e:
        # Extraer artwork es AUXILIAR: un contenedor corrupto/truncado del
        # cliente (mutagen MP4MetadataError, TypeError sobre tags None, etc.)
        # NO debe tumbar el analisis ni ensuciar la telemetria de errores del
        # backend. Best-effort: warning y seguimos sin artwork.
        logger.warning(f"Artwork ilegible (fichero corrupto?): {type(e).__name__}: {e}")
        return None


_EXTENSIONES = {'image/jpeg': 'jpg', 'image/png': 'png',
                'image/webp': 'webp', 'image/gif': 'gif'}


def save_artwork_to_cache(fingerprint: str, artwork_data: bytes, mime_type: str) -> str:
    """Guarda la portada de una huella y devuelve el nombre del fichero.

    La extension sale de los BYTES, no del MIME que diga quien la manda: un
    WEBP guardado como `.jpg` se servia con el tipo equivocado. Y se borran
    las de otras extensiones de la misma huella, que si no se quedaba
    sirviendose la vieja (GET mira `jpg` antes que `png`).
    """
    ext = _EXTENSIONES.get(mime_de(artwork_data), 'jpg')
    # Reducida a un tamaño razonable si es grande (`portadas.py`, desde el
    # 2026-11-19: 49 GB de portadas a resolución completa llenaban /data).
    filename, _ = portadas.guardar(ARTWORK_CACHE_DIR, fingerprint,
                                   artwork_data, ext)
    return filename


# ==================== EXTRACCIN DE ID3 METADATA ====================

def extract_id3_metadata(file_path: str) -> Dict:
    """
    Extrae metadata completa de ID3 tags (MP3, FLAC, M4A)
    
    Returns:
        Dict con title, artist, album, label, year, genre, bpm, key, isrc
    """
    metadata = {
        'title': None,
        'artist': None,
        'album': None,
        'label': None,
        'year': None,
        'genre': None,
        'bpm': None,
        'key': None,
        'isrc': None,
    }
    
    try:
        from mutagen import File as MutagenFile
        from mutagen.mp3 import MP3
        from mutagen.id3 import ID3
        from mutagen.flac import FLAC
        from mutagen.mp4 import MP4
        
        if file_path.lower().endswith('.mp3'):
            try:
                tags = ID3(file_path)
                
                if 'TIT2' in tags:
                    metadata['title'] = str(tags['TIT2'])
                if 'TPE1' in tags:
                    metadata['artist'] = str(tags['TPE1'])
                if 'TALB' in tags:
                    metadata['album'] = str(tags['TALB'])
                if 'TPUB' in tags:
                    metadata['label'] = str(tags['TPUB'])
                if 'TDRC' in tags:
                    metadata['year'] = str(tags['TDRC'])[:4]
                elif 'TYER' in tags:
                    metadata['year'] = str(tags['TYER'])[:4]
                if 'TCON' in tags:
                    genre = str(tags['TCON'])
                    if not genre.isdigit():
                        metadata['genre'] = genre
                if 'TBPM' in tags:
                    try:
                        metadata['bpm'] = float(str(tags['TBPM']))
                    except:
                        pass
                if 'TKEY' in tags:
                    metadata['key'] = str(tags['TKEY'])
                else:
                    # Mixed In Key y varias herramientas escriben la tonalidad
                    # en un TXXX libre en vez de en TKEY (que esta limitado a 3
                    # caracteres en ID3v2.3 y no admite 'Bbm').
                    for txxx_desc in ('INITIALKEY', 'INITIAL KEY', 'KEY'):
                        frame = tags.getall('TXXX:' + txxx_desc)
                        if frame:
                            metadata['key'] = str(frame[0])
                            break
                if 'TSRC' in tags:
                    metadata['isrc'] = str(tags['TSRC'])
                    
            except Exception as e:
                # Warning, no error: muchos MP3s validos no tienen tag ID3
                # (ej. exportados sin metadata), y un ID3 corrupto/truncado del
                # cliente (ID3NoHeaderError y otros MutagenError NO son subclase
                # de IOError/ValueError) tampoco debe tumbar el analisis. El
                # flujo principal cae a parse_filename y sigue sin problema.
                logger.warning(f"Sin ID3 valido: {type(e).__name__}: {e}")
        
        elif file_path.lower().endswith('.flac'):
            try:
                audio = FLAC(file_path)
                if 'title' in audio:
                    metadata['title'] = audio['title'][0]
                if 'artist' in audio:
                    metadata['artist'] = audio['artist'][0]
                if 'album' in audio:
                    metadata['album'] = audio['album'][0]
                if 'label' in audio or 'organization' in audio:
                    metadata['label'] = audio.get('label', audio.get('organization', [None]))[0]
                if 'date' in audio:
                    metadata['year'] = audio['date'][0][:4]
                if 'genre' in audio:
                    metadata['genre'] = audio['genre'][0]
                if 'bpm' in audio:
                    metadata['bpm'] = float(audio['bpm'][0])
                # La tonalidad de un FLAC no se leia: Rekordbox/Traktor la
                # escriben como INITIALKEY (o KEY) en el bloque Vorbis, asi que
                # todo FLAC etiquetado perdia su key y se re-analizaba a ciegas.
                for key_tag in ('initialkey', 'key'):
                    if key_tag in audio and audio[key_tag]:
                        metadata['key'] = audio[key_tag][0]
                        break
                if 'isrc' in audio and audio['isrc']:
                    metadata['isrc'] = audio['isrc'][0]
            except Exception as e:
                # Best-effort: un FLAC corrupto/truncado (mutagen FLACError y
                # otros MutagenError no son IOError) no debe tumbar el analisis.
                logger.warning(f"Error leyendo FLAC: {type(e).__name__}: {e}")
        
        elif file_path.lower().endswith(('.m4a', '.mp4')):
            try:
                audio = MP4(file_path)
                if '\xa9nam' in audio:
                    metadata['title'] = audio['\xa9nam'][0]
                if '\xa9ART' in audio:
                    metadata['artist'] = audio['\xa9ART'][0]
                if '\xa9alb' in audio:
                    metadata['album'] = audio['\xa9alb'][0]
                if '\xa9day' in audio:
                    metadata['year'] = str(audio['\xa9day'][0])[:4]
                if '\xa9gen' in audio:
                    metadata['genre'] = audio['\xa9gen'][0]
                if 'tmpo' in audio:
                    metadata['bpm'] = float(audio['tmpo'][0])
                # Misma historia que en FLAC: el atomo freeform de iTunes es
                # donde Rekordbox/Mixed In Key dejan la tonalidad en M4A.
                for key_atom in ('----:com.apple.iTunes:initialkey',
                                 '----:com.apple.iTunes:KEY',
                                 '----:com.apple.iTunes:Initial Key'):
                    if key_atom in audio and audio[key_atom]:
                        raw_key = audio[key_atom][0]
                        if isinstance(raw_key, bytes):
                            raw_key = raw_key.decode('utf-8', 'ignore')
                        metadata['key'] = raw_key
                        break
            except Exception as e:
                # Best-effort: un M4A/MP4 truncado del cliente (descarga de nube
                # incompleta) lanza MP4MetadataError / MP4StreamInfoError
                # ("not a MP4 file", "moov not found"), que NO son subclase de
                # IOError/ValueError → escapaban y ensuciaban la telemetria de
                # errores del backend. Warning y seguimos con parse_filename.
                logger.warning(f"Error leyendo M4A: {type(e).__name__}: {e}")
    
    except ImportError:
        logger.warning("mutagen no instalado. Ejecuta: pip install mutagen")

    return metadata


# ==================== 2. CUE POINTS DETECTION ====================

class CuePoint:
    """Representa un cue point profesional"""
    def __init__(self, timestamp: float, cue_type: str, name: str, 
                 energy: float = 0.0, confidence: float = 0.0):
        self.timestamp = timestamp
        self.type = cue_type  # intro, buildup, drop, breakdown, outro, mix_in, mix_out
        self.name = name
        self.energy = energy
        self.confidence = confidence
    
    def to_dict(self):
        return {
            'timestamp': round(self.timestamp, 2),
            'type': self.type,
            'name': self.name,
            'energy': round(self.energy, 3),
            'confidence': round(self.confidence, 2),
        }


def detect_cue_points(y, sr, duration: float, segments: dict) -> List[Dict]:
    """
    Detecta cue points profesionales para DJs
    
    Tipos de cue points:
    - MIX_IN: Punto optimo para empezar a mezclar (inicio del track)
    - INTRO_END: Fin de la intro, empieza el cuerpo
    - BUILDUP: Inicio del buildup antes del drop
    - DROP: El drop principal
    - BREAKDOWN: Inicio del breakdown
    - BREAKDOWN_END: Fin del breakdown (antes del siguiente buildup)
    - MIX_OUT: Punto optimo para empezar a sacar el track
    - OUTRO_START: Inicio del outro
    
    Returns:
        Lista de cue points ordenados por timestamp
    """
    import librosa
    import numpy as np
    
    cue_points = []
    sections = segments.get('sections', [])
    
    if not sections:
        return []
    
    # Calcular energia por seccion mas detallada (segmentos de 4 segundos)
    segment_length = int(sr * 4)
    n_segments = len(y) // segment_length
    
    detailed_energies = []
    for i in range(n_segments):
        segment = y[i*segment_length:(i+1)*segment_length]
        rms = np.mean(librosa.feature.rms(y=segment))
        spectral_flux = np.mean(np.abs(np.diff(librosa.feature.spectral_centroid(y=segment))))
        detailed_energies.append({
            'time': i * 4.0,
            'rms': float(rms),
            'flux': float(spectral_flux),
        })
    
    if not detailed_energies:
        return []
    
    avg_rms = np.mean([e['rms'] for e in detailed_energies])
    max_rms = np.max([e['rms'] for e in detailed_energies])
    
    # ==================== MIX IN POINT ====================
    # Buscar el primer momento con energia suficiente para mezclar
    # Tipicamente despues de 4-8 segundos de intro
    mix_in_time = 0.0
    for e in detailed_energies[:10]:  # Primeros 40 segundos
        if e['rms'] > avg_rms * 0.4:
            mix_in_time = e['time']
            break
    
    # Si no hay nada con energia, usar el inicio
    if mix_in_time == 0.0 and detailed_energies:
        mix_in_time = 4.0  # Default a 4 segundos
    
    cue_points.append(CuePoint(
        timestamp=mix_in_time,
        cue_type='mix_in',
        name='Mix In',
        energy=detailed_energies[int(mix_in_time/4)]['rms'] if int(mix_in_time/4) < len(detailed_energies) else 0,
        confidence=0.8
    ))
    
    # ==================== INTRO END ====================
    # Buscar donde la energia sube significativamente
    intro_end = None
    for i, e in enumerate(detailed_energies[2:15], start=2):  # Entre 8 y 60 segundos
        if e['rms'] > avg_rms * 0.7:
            intro_end = e['time']
            cue_points.append(CuePoint(
                timestamp=intro_end,
                cue_type='intro_end',
                name='Intro End',
                energy=e['rms'],
                confidence=0.7
            ))
            break
    
    # ==================== DROPS ====================
    # Detectar todos los drops (picos de energia significativos)
    drop_indices = []
    drop_threshold = avg_rms * 1.3
    
    for i, e in enumerate(detailed_energies):
        if e['rms'] > drop_threshold:
            # Verificar que sea un pico real (no continuacion de otro drop)
            if not drop_indices or (e['time'] - detailed_energies[drop_indices[-1]]['time']) > 30:
                drop_indices.append(i)
    
    # Anadir cue points para cada drop detectado
    for idx, drop_idx in enumerate(drop_indices):
        drop_time = detailed_energies[drop_idx]['time']
        
        # Buscar el buildup antes del drop (caida de energia seguida de subida)
        buildup_time = drop_time - 16  # Default: 16 segundos antes
        for i in range(max(0, drop_idx - 8), drop_idx):
            if detailed_energies[i]['rms'] < avg_rms * 0.6:
                buildup_time = detailed_energies[i]['time']
                break
        
        if buildup_time > 0:
            cue_points.append(CuePoint(
                timestamp=buildup_time,
                cue_type='buildup',
                name=f'Buildup {idx+1}' if len(drop_indices) > 1 else 'Buildup',
                energy=detailed_energies[int(buildup_time/4)]['rms'] if int(buildup_time/4) < len(detailed_energies) else 0,
                confidence=0.75
            ))
        
        cue_points.append(CuePoint(
            timestamp=drop_time,
            cue_type='drop',
            name=f'Drop {idx+1}' if len(drop_indices) > 1 else 'Drop',
            energy=detailed_energies[drop_idx]['rms'],
            confidence=0.9
        ))
    
    # ==================== BREAKDOWNS ====================
    # Buscar valles de energia significativos (no al principio ni al final)
    breakdown_threshold = avg_rms * 0.5
    in_breakdown = False
    breakdown_start = None
    
    for i, e in enumerate(detailed_energies[5:-5], start=5):  # Evitar intro/outro
        if e['rms'] < breakdown_threshold and not in_breakdown:
            in_breakdown = True
            breakdown_start = e['time']
        elif e['rms'] > avg_rms * 0.7 and in_breakdown:
            in_breakdown = False
            if breakdown_start:
                cue_points.append(CuePoint(
                    timestamp=breakdown_start,
                    cue_type='breakdown',
                    name='Breakdown',
                    energy=e['rms'],
                    confidence=0.7
                ))
                cue_points.append(CuePoint(
                    timestamp=e['time'],
                    cue_type='breakdown_end',
                    name='Breakdown End',
                    energy=e['rms'],
                    confidence=0.7
                ))
            breakdown_start = None
    
    # ==================== MIX OUT / OUTRO ====================
    # Buscar donde empieza a bajar la energia para el outro
    outro_start = None
    mix_out = None
    
    # Buscar desde el final hacia atras
    for i in range(len(detailed_energies) - 1, max(len(detailed_energies) - 20, 0), -1):
        e = detailed_energies[i]
        if e['rms'] > avg_rms * 0.6 and outro_start is None:
            outro_start = e['time']
        if e['rms'] > avg_rms * 0.8 and mix_out is None:
            mix_out = e['time']
    
    if outro_start and outro_start < duration - 8:
        cue_points.append(CuePoint(
            timestamp=outro_start,
            cue_type='outro_start',
            name='Outro Start',
            energy=detailed_energies[int(outro_start/4)]['rms'] if int(outro_start/4) < len(detailed_energies) else 0,
            confidence=0.7
        ))
    
    # Mix out: punto optimo para empezar a mezclar el siguiente track
    if mix_out:
        cue_points.append(CuePoint(
            timestamp=mix_out,
            cue_type='mix_out',
            name='Mix Out',
            energy=detailed_energies[int(mix_out/4)]['rms'] if int(mix_out/4) < len(detailed_energies) else 0,
            confidence=0.8
        ))
    else:
        # Default: 32 segundos antes del final
        mix_out_default = max(duration - 32, duration * 0.8)
        cue_points.append(CuePoint(
            timestamp=mix_out_default,
            cue_type='mix_out',
            name='Mix Out',
            energy=0.5,
            confidence=0.6
        ))
    
    # Ordenar por timestamp y convertir a dict
    cue_points.sort(key=lambda x: x.timestamp)
    return [cp.to_dict() for cp in cue_points]

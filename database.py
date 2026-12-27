import sqlite3
import os
import threading
import time
from datetime import datetime, timedelta, timezone
import json
import logging
import re
import statistics
from typing import List, Dict, Optional, Any

# Como en los demás módulos: `main.py` configura el raíz y esto sale en el log
# de Render. Sin él, el `except` que lo usa revienta con un NameError en vez de
# decir qué falló (lo vigila `test_ningun_nombre_sin_definir.py`).
logger = logging.getLogger(__name__)


def _scrub_volatile_tokens(text: str) -> str:
    """Sustituye tokens VARIABLES de un mensaje de error por placeholders
    estables, para que dos errores del MISMO bug logico que solo difieren en
    el path/hash/numero concreto produzcan la misma clave de agrupacion.

    Sin esto, errores de servidor como
      "NoBackendError: ... for /tmp/u0.mp3"
      "NoBackendError: ... for /tmp/u1.mp3"
    generaban un grupo distinto por cada archivo -> decenas de singletons que
    en la UI se ven identicos (la UI muestra un human_message truncado) y que
    al resolver uno dejaban vivos a los gemelos => "no desaparece".

    Orden importa: paths antes que numeros (un path puede contener digitos).
    """
    # Rutas Windows (C:\foo\bar) y POSIX (/tmp/foo/bar.mp3). Captura tambien
    # la extension. Se hace ANTES de scrubbear numeros/hex.
    text = re.sub(r'[A-Za-z]:\\[^\s\'"]+', '<path>', text)
    text = re.sub(r'(?:/[\w.\-]+){2,}', '<path>', text)
    # Direcciones de memoria y hex largos (md5/sha/fingerprints).
    text = re.sub(r'0x[0-9a-fA-F]+', '<addr>', text)
    text = re.sub(r'\b[0-9a-fA-F]{8,}\b', '<hex>', text)
    # UUIDs.
    text = re.sub(
        r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-'
        r'[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b', '<uuid>', text)
    # Numeros de 2+ digitos (line numbers, tamanos, puertos, timestamps).
    # 2+ para no tocar cosas como "0-dimensional" (un solo digito).
    text = re.sub(r'\b\d{2,}\b', '<n>', text)
    return text


# Lo que `save_track` NO mete en `analysis_json`: el blob de la huella (tiene
# su columna) y el propio `analysis_json` de una fila leída de la BD.
_FUERA_DEL_ANALISIS = ('chromaprint', 'analysis_json')


def anio_de(valor) -> str:
    """El año de un análisis («2019», 2019, «2019-05-03») como texto de cuatro
    cifras, o '' si no lo hay. Es lo que guarda `tracks.year` (el catálogo del
    panel ordena por ella)."""
    m = re.search(r"(?<!\d)(1[89]\d\d|20\d\d|2100)(?!\d)", str(valor or ""))
    return m.group(1) if m else ""


def _anio_del_analisis(datos: Dict[str, Any]) -> str:
    return anio_de(datos.get('year')) if isinstance(datos, dict) else ''


def analisis_sin_anidar(datos: Dict[str, Any]) -> Dict[str, Any]:
    """El análisis que se guarda en `analysis_json`, sin anidar.

    Quien vuelve a guardar una fila leída de la BD (el cache-hit por huella de
    `/analyze`, que solo quiere refrescar el `filename`) le pasa a
    `save_track` lo que da `_row_to_dict`: las COLUMNAS, unos pocos campos
    copiados del JSON y el `analysis_json` entero como texto. Hasta el
    2026-10-13 eso se volcaba tal cual, así que el JSON nuevo llevaba DENTRO
    el viejo, escapado, y a cada reimportación otra capa:

    - en primer nivel solo quedaban las columnas: la estructura, el croma, el
      groove y los demás rasgos se quedaban enterrados, y la ficha que se
      servía después (cache-hit, `/analysis/by-fingerprint`) iba sin ellos;
    - la marca de un fallback (`"analysis_status": "failed"`) quedaba
      escapada, y el panel, que la busca como texto, contaba esa fila como
      «análisis OK sin huella»;
    - y la fila crecía ~1,6× por reimportación.

    Aquí se deshacen las capas: de la más honda a la de fuera, y la de fuera
    manda (es lo último que se escribió), salvo con un `None`, que no borra lo
    que diga una capa de dentro. Un análisis nuevo no trae `analysis_json`, y
    sale igual que siempre: todo menos el `chromaprint`.
    """
    capas = []
    actual: Any = datos
    for _ in range(64):  # más capas que reimportaciones razonables
        if not isinstance(actual, dict):
            break
        capas.append(actual)
        anidado = actual.get('analysis_json')
        if isinstance(anidado, str):
            try:
                actual = json.loads(anidado)
            except (json.JSONDecodeError, TypeError):
                break
        elif isinstance(anidado, dict):
            actual = anidado
        else:
            break
    plano: Dict[str, Any] = {}
    for capa in reversed(capas):
        for k, v in capa.items():
            if k in _FUERA_DEL_ANALISIS:
                continue
            if v is not None or k not in plano:
                plano[k] = v
    return plano


def normalize_error_key(error_msg: Optional[str]) -> str:
    """Clave de agrupacion estable de un error: el mensaje SIN el prefijo
    '[plataforma version]' que anade /client-error, primera linea, tokens
    volatiles scrubbeados (ver _scrub_volatile_tokens), 80 chars.

    Critico para que "[ios 2.9.0] X" y "[ios 2.9.2] X" caigan en el MISMO
    grupo. Antes se agrupaba por substr(error_msg,1,80) crudo, que metia la
    version en la clave -> el mismo bug logico aparecia como N grupos (uno
    por version) que en la UI se veian identicos (la UI muestra clean_msg).
    Resolver uno dejaba los gemelos de otras versiones -> "no desaparece".

    Ademas scrubbea paths/hash/numeros: errores de servidor que solo difieren
    en el archivo concreto (/tmp/aX.mp3) colapsan en un unico grupo en vez de
    generar decenas de singletons identicos a la vista.
    """
    raw = error_msg or ''
    m = re.match(r'^\[([^\]]*)\]\s*(.*)$', raw, re.DOTALL)
    clean = m.group(2) if m else raw
    clean = clean.strip()
    if not clean:
        return ''
    first_line = clean.splitlines()[0]
    return _scrub_volatile_tokens(first_line)[:80]


def derive_error_meta(error_class: str, error_msg: Optional[str],
                      endpoint: Optional[str]) -> Dict[str, Optional[str]]:
    """Deriva metadatos FIABLES de un error a partir de sus campos crudos.

    El `endpoint` es el discriminador fiable cliente/servidor (lo setea el
    backend al persistir): 'client:*' = error reportado por la app Flutter;
    'unhandled:*' / '/analyze' / 'preview' / 'artwork' / '/identify' =
    servidor. El TEXTO del mensaje NO se usa para decidir el origen — esa fue
    justo la causa de los mal-etiquetados historicos (un FileSystemException de
    iOS acababa rotulado como "disco en Render").

    Devuelve origin, platform, app_version, context y clean_msg (el mensaje sin
    el prefijo "[plataforma version]" que anade /client-error), mas un
    human_message SIEMPRE atribuido al origen correcto.
    """
    endpoint = endpoint or ''
    raw = error_msg or ''
    origin = 'client' if endpoint.startswith('client:') else 'server'

    # Errores de cliente vienen con prefijo "[plataforma version] msg".
    platform: Optional[str] = None
    app_version: Optional[str] = None
    clean_msg = raw
    m = re.match(r'^\[([^\]]*)\]\s*(.*)$', raw, re.DOTALL)
    if m:
        tag = m.group(1).split()
        clean_msg = m.group(2)
        if tag:
            platform = tag[0]
            if len(tag) > 1:
                app_version = tag[1]

    context = endpoint.split(':', 1)[1] if ':' in endpoint else endpoint

    where = (
        f"cliente {platform}" if origin == 'client' and platform
        else 'cliente' if origin == 'client'
        else 'servidor'
    )
    summary = (clean_msg or error_class).strip().splitlines()[0][:80]
    human_message = f"[{where}] {summary}" if summary else f"[{where}] {error_class}"

    return {
        'origin': origin,
        'platform': platform,
        'app_version': app_version,
        'context': context,
        'clean_msg': clean_msg,
        'human_message': human_message,
    }

def _un_voto_por_cuenta(votos, cuentas):
    """De `(votante, cuando, valor)` a `{votante: valor}`, uno por CUENTA.

    `cuentas` es {device_id: user_id}; un aparato sin cuenta vota por su cuenta
    (su propio id). Si varios aparatos de la misma cuenta votan distinto, vale
    el voto más reciente: es una sola persona que ha cambiado de opinión.
    """
    ultimo = {}
    for votante, cuando, valor in votos:
        clave = ('u:' + cuentas[votante]) if votante in cuentas else votante
        previo = ultimo.get(clave)
        if previo is None or (cuando or '') >= (previo[0] or ''):
            ultimo[clave] = (cuando, valor)
    return {k: v for k, (_, v) in ultimo.items()}


def _reparto(votos_por_cuenta):
    """{valor: votos}, del más votado al menos."""
    reparto = {}
    for valor in votos_por_cuenta.values():
        reparto[valor] = reparto.get(valor, 0) + 1
    return dict(sorted(reparto.items(), key=lambda kv: -kv[1]))


# Cuántas CUENTAS tienen que coincidir para que un cambio hecho A MANO llegue
# a los demás DJs. Decisión owner 2026-09-26: «un DJ puede estar equivocado,
# pero tres no». Lo que se IMPORTA de un programa de DJ no pasa por aquí: con
# uno basta (ver `lo_importado_de`).
MIN_CUENTAS_CAMBIO_MANUAL = 3

# Dos correcciones de rejilla son «la misma» si el BPM final difiere menos de
# esto y la fase menos de esto otro. Los controles de la app van de 0,01 BPM y
# de 2 ms, así que dos DJs que cuadran el mismo tema caen dentro.
_TOL_BPM_REJILLA = 0.02
_TOL_FASE_REJILLA = 0.005


def _coinciden_rejillas(a, b):
    """¿Dicen lo mismo dos correcciones `(ajuste, fase, bpm_original)`?

    El ajuste es un DELTA sobre el BPM que cada uno tenía, y dos DJs pueden
    partir de BPMs distintos, así que se compara el BPM FINAL cuando los dos lo
    saben. Si alguno no trae el original, solo queda comparar los deltas."""
    if a[2] > 0 and b[2] > 0:
        bpm_iguales = abs((a[2] + a[0]) - (b[2] + b[0])) <= _TOL_BPM_REJILLA
    else:
        bpm_iguales = abs(a[0] - b[0]) <= _TOL_BPM_REJILLA
    return bpm_iguales and abs(a[1] - b[1]) <= _TOL_FASE_REJILLA


def _grupo_que_coincide(correcciones):
    """El grupo más grande de correcciones que coinciden con una de ellas."""
    mejor = []
    for centro in correcciones:
        grupo = [c for c in correcciones if _coinciden_rejillas(centro, c)]
        if len(grupo) > len(mejor):
            mejor = grupo
    return mejor



# Con cuántos denunciantes distintos una nota pública deja de servirse
# (auditoría S2, 2026-11-13). Tres, como el cambio a mano: uno puede
# equivocarse o tener manía a alguien; tres que no se conocen, no.
NOTA_OCULTA_CON_DENUNCIAS = 3

class AnalysisDB:
    # Resuelve device_id -> user_id (vive en sync.db, otra base: lo inyecta
    # main.py). Sin él cada aparato cuenta como un votante, que es como se
    # contaba hasta el 2026-09-26.
    cuentas_de = None

    # Se llama tras apuntar una llamada a AudD. Solo lo cablea el motor local
    # (main.py), para mandar sus cuentas a Render: su `audd_call_log` es de
    # esta máquina y el panel no lo ve.
    al_apuntar_audd = None

    # Resuelve device_id -> todos los aparatos de su cuenta (sync.db; lo
    # inyecta main.py). Para las estrellas propias, que se guardan por aparato
    # y se leen por cuenta. Sin él, cada aparato ve solo las suyas.
    aparatos_de = None

    def _aparatos(self, device_id: str) -> List[str]:
        if not device_id:
            return []
        if self.aparatos_de is None:
            return [device_id]
        try:
            return list(self.aparatos_de(device_id) or [device_id])
        except Exception:  # noqa: BLE001 - leer estrellas nunca falla por esto
            return [device_id]

    def _media_por_cuenta(self, c, fingerprint: str):
        """Media y número de valoraciones de [fingerprint] contando UNA por
        cuenta (la más reciente de sus aparatos). Hasta el 2026-09-26 cada
        aparato era una valoración: quien valoraba en el ordenador y en el
        móvil contaba dos veces en la media."""
        filas = c.execute(
            'SELECT device_id, rating, rated_at FROM track_ratings '
            'WHERE fingerprint = ? ORDER BY rated_at', (fingerprint,)).fetchall()
        cuentas = self.cuentas_de_votantes(f['device_id'] for f in filas)
        por_cuenta = {}
        for f in filas:  # en orden de fecha: gana la más reciente
            por_cuenta[cuentas.get(f['device_id'], f['device_id'])] = f['rating']
        if not por_cuenta:
            return 0.0, 0
        return sum(por_cuenta.values()) / len(por_cuenta), len(por_cuenta)

    def cuentas_de_votantes(self, device_ids) -> Dict[str, str]:
        """{device_id: user_id} de los votantes con cuenta. Best-effort: si
        sync.db no responde, {} y se cuenta por aparato como antes."""
        ids = {d for d in device_ids if d}
        if not ids or self.cuentas_de is None:
            return {}
        try:
            return self.cuentas_de(ids) or {}
        except Exception:  # noqa: BLE001 - contar nunca tumba un voto
            return {}

    def __init__(self, db_path=None):
        if db_path is None:
            db_path = os.getenv("DATABASE_PATH", "/data/analysis.db")
        self.db_path = db_path
        # Conexion persistente POR HILO. Ver la property `conn`.
        self._local = threading.local()
        self.init_db()

    def _open_conn(self):
        """Abre conexion nueva con row_factory = sqlite3.Row.

        Habilita acceso a columnas por NOMBRE (row['artist'], row.keys())
        ademas del acceso por indice tradicional (row[2]). El nuevo
        acceso por nombre es robusto frente a ALTER TABLE ADD COLUMN
        y elimina la fragilidad que documentaba B-M3 del AUDIT 2026-04-20
        (indices hardcodeados en _row_to_dict).

        Las funciones existentes que usan row[N] siguen funcionando
        sin cambios porque sqlite3.Row soporta ambas formas de acceso.
        """
        # timeout=30 + busy_timeout: si otra conexion tiene la BD bloqueada,
        # esperamos hasta 30s en vez de fallar al instante con "database is
        # locked". WAL permite lectores concurrentes con un escritor.
        #
        # CRITICO (fix outage "database is locked" 2026-07-14): NO ejecutar
        # `PRAGMA journal_mode=WAL` aqui. El journal_mode es una propiedad
        # PERSISTENTE del fichero (se fija una vez en init_db); re-aplicarlo en
        # CADA apertura de conexion pide un lock exclusivo momentaneo y, con un
        # solo worker + varias conexiones concurrentes (cada /analyze abre una
        # para el clustering acustico), provocaba una tormenta de "database is
        # locked". Por conexion solo fijamos lo que es per-conexion: busy_timeout
        # y synchronous.
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        return conn

    @property
    def conn(self):
        """Conexion persistente POR HILO con WAL + row_factory (lazy).

        ANTES era UNA conexion compartida (`self._conn`) con
        check_same_thread=False. Funcionaba solo porque todos sus usuarios
        (community cues, search) viven en el event loop
        async, que los serializa. Pero el flag silencia el guard de sqlite3:
        el dia que alguien moviera un endpoint que usa `db.conn` a un
        threadpool (como ya hace /analyze con `analyze_audio`), o llamara a
        `db.conn` desde el hilo worker, el MISMO objeto Connection se usaria
        desde dos hilos -> corrupcion/errores silenciosos ("recursive use of
        cursors", transacciones entrelazadas).

        Thread-local da a cada hilo su propia conexion al mismo fichero WAL
        (el patron concurrente recomendado por SQLite: N conexiones + WAL +
        busy_timeout). Asi `db.conn` es seguro venga del hilo que venga, sin
        cambiar el comportamiento actual (el event loop sigue reutilizando una
        unica conexion de larga vida). El numero de hilos del threadpool es
        acotado, asi que las conexiones no crecen sin limite.
        """
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
            # journal_mode=WAL se fija UNA vez en init_db (propiedad persistente
            # del fichero). Aqui solo lo per-conexion. Ver nota en _open_conn.
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def init_db(self):
        # En init_db no consultamos columnas, solo creamos tablas/indices,
        # asi que no hace falta row_factory.
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        # Fijar WAL AQUI, UNA sola vez: es una propiedad persistente del fichero
        # (sobrevive a reinicios). Todas las conexiones posteriores lo heredan
        # sin re-ejecutar el PRAGMA (que causaba el outage "database is locked").
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        c = conn.cursor()

        # Tabla de analisis
        c.execute('''
            CREATE TABLE IF NOT EXISTS tracks (
                id TEXT PRIMARY KEY,
                filename TEXT,
                artist TEXT,
                title TEXT,
                duration REAL,
                bpm REAL,
                key TEXT,
                camelot TEXT,
                energy_dj INTEGER,
                genre TEXT,
                track_type TEXT,
                analysis_json TEXT,
                analyzed_at TEXT,
                fingerprint TEXT,
                chromaprint TEXT,
                acoustic_id TEXT,
                analysis_version TEXT
            )
        ''')

        # Migracion: anadir columna chromaprint si no existe (BDs antiguas)
        try:
            c.execute('ALTER TABLE tracks ADD COLUMN chromaprint TEXT')
        except sqlite3.OperationalError:
            pass  # Ya existe

        # Migracion: acoustic_id = id del CLUSTER ACUSTICO al que pertenece el
        # track (memoria colectiva por sonido, no por bytes). NULL en tracks
        # analizados antes de esta feature; se rellena al re-analizar. Ver
        # resolve_acoustic_cluster / canonical_community_key.
        try:
            c.execute('ALTER TABLE tracks ADD COLUMN acoustic_id TEXT')
        except sqlite3.OperationalError:
            pass  # Ya existe

        # Migracion: isrc = codigo unico de grabacion (International Standard
        # Recording Code) que devuelve AudD. Clave de IDENTIDAD estable e
        # inequivoca (no depende de artist/title fuzzy) para casar el mismo tema
        # entre versiones/usuarios. NULL en tracks previos a esta feature.
        try:
            c.execute('ALTER TABLE tracks ADD COLUMN isrc TEXT')
        except sqlite3.OperationalError:
            pass  # Ya existe

        # Indices para busquedas rapidas
        c.execute('CREATE INDEX IF NOT EXISTS idx_artist ON tracks(artist)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_genre ON tracks(genre)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_bpm ON tracks(bpm)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_energy ON tracks(energy_dj)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_key ON tracks(key)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_camelot ON tracks(camelot)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_chromaprint ON tracks(chromaprint)')
        # idx_acoustic: lookup O(1) del cluster por fingerprint canonico +
        # candidatos para el barrido Hamming acotado por duracion.
        c.execute('CREATE INDEX IF NOT EXISTS idx_acoustic ON tracks(acoustic_id)')
        # idx_tracks_fingerprint: FALTABA, y se notaba. Todo lo batch de
        # community (rating propio, popularidad, huella acustica) busca por
        # `fingerprint`, y sin indice cada peticion recorria las 122.103
        # filas enteras. Con el cliente mandando ~23 lotes seguidos al
        # cargar la libreria, eso eran los TimeoutException de 12 s en
        # cadena de `/community/my-ratings/batch` (medido 2026-09-23).
        # Habia indice para artista, genero, bpm, energia, key, camelot,
        # chromaprint, acoustic_id e isrc — y no para la columna con la que
        # se busca desde fuera.
        c.execute('CREATE INDEX IF NOT EXISTS idx_tracks_fingerprint ON tracks(fingerprint)')
        # idx_isrc: lookup O(1) del track por su codigo de grabacion (AudD).
        c.execute('CREATE INDEX IF NOT EXISTS idx_isrc ON tracks(isrc)')
        # La ficha de Escuchar (`buscar_analizado`, routes/search.py) busca por
        # artista y titulo SIN mayusculas. Con `LOWER(artist)` ningun indice
        # servia y las tres consultas recorrian la tabla entera, con su
        # `analysis_json` dentro: 35,5 s de «ficha» en la primera pulsacion de
        # la tarde en el iPhone del owner (2026-09-29, log de Render), y
        # ~1 s en caliente en CADA acierto, mas que AudD. NOCASE compara igual
        # que LOWER() (solo ASCII), y con bpm y analyzed_at dentro el indice
        # CUBRE la consulta: hasta la de los dos `LIKE '%…%'` recorre el
        # indice (unos MB) y no la tabla. Medido con 120.000 filas: 150 ms →
        # 0,02 ms la exacta y 142 ms → ~10 ms la aproximada.
        c.execute('CREATE INDEX IF NOT EXISTS idx_tracks_ficha ON tracks('
                  'artist COLLATE NOCASE, title COLLATE NOCASE, bpm, analyzed_at)')
        # `filename` y `duration` tampoco tenian, y los dos se buscan en el
        # camino de CADA analisis (auditoria del flujo de analisis,
        # 2026-10-02). `/analyze` mira por nombre antes que por huella (el
        # atajo que exige las dos), y `find_acoustic_cluster` filtra el cluster
        # por duracion ±2,5 s: dos recorridos de las ~122.000 filas por tema
        # —83 ms cada uno con 120.000 filas en caliente, en local; en Render la
        # misma clase de recorrido fue 1 s en caliente y 35 s en frio— y en un
        # servidor de UN proceso.
        c.execute('CREATE INDEX IF NOT EXISTS idx_tracks_filename ON tracks(filename)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_tracks_duration ON tracks(duration)')

        # Lo que dice un programa de DJ (Rekordbox, Traktor, VirtualDJ) de una
        # huella, tal como llega del XML que importó alguien. Un voto por
        # aparato y campo; reimportar lo sustituye. Va APARTE de la fila del
        # análisis a propósito: así se puede descontar o purgar por fuente y
        # fecha sin tocar nada más (ver `lo_importado_de`).
        c.execute('''
            CREATE TABLE IF NOT EXISTS imported_values (
                fingerprint TEXT NOT NULL,
                field TEXT NOT NULL,
                value TEXT NOT NULL,
                camelot TEXT,
                first_beat REAL,
                source TEXT NOT NULL,
                device_id TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (fingerprint, field, device_id)
            )
        ''')

        # A quién LE LLEGA lo importado (2026-10-24): un aparato que recibe
        # el BPM o la tonalidad de un programa de DJ de OTRA cuenta, en la
        # respuesta de `/analyze` o en su ficha por huella. Una fila por tema,
        # aparato y campo: `primera` es cuándo le llegó por primera vez y
        # `ultima` la última. `imported_values` dice cuánto se comparte; esta,
        # a cuántos sirve (ver `apuntar_lo_importado_recibido`).
        c.execute('''
            CREATE TABLE IF NOT EXISTS imported_recibido (
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                field TEXT NOT NULL,
                primera TEXT NOT NULL,
                ultima TEXT NOT NULL,
                PRIMARY KEY (fingerprint, device_id, field)
            )
        ''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_imported_recibido_primera '
                  'ON imported_recibido(primera)')

        # Quién es cada FICHERO, verificado por Shazam: dos trozos del mismo
        # fichero que dan el mismo tema con los tiempos encajando (la pasada
        # del Mac, veredicto «seguro»; desde el 2026-10-07). Por huella EXACTA:
        # es la grabación de ese fichero, así que su ISRC y su nombre valen
        # para todos los que lo tienen. Una fila por huella: con una
        # verificación basta (como lo importado), y la última manda.
        c.execute('''
            CREATE TABLE IF NOT EXISTS identidad_verificada (
                fingerprint TEXT PRIMARY KEY,
                artist TEXT NOT NULL,
                title TEXT NOT NULL,
                isrc TEXT,
                shazam_id TEXT,
                fuente TEXT NOT NULL,
                device_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_identidad_isrc '
                  'ON identidad_verificada(isrc)')
        # Las veces que NO hizo falta pagar AudD porque ya se sabía quién era
        # el tema, por día y por vía (`apuntar_audd_no_hizo_falta`). Es lo que
        # dice si la identidad verificada ahorra algo.
        c.execute('''
            CREATE TABLE IF NOT EXISTS audd_no_hizo_falta (
                dia TEXT NOT NULL,
                via TEXT NOT NULL,
                n INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (dia, via)
            )
        ''')

        # Correcciones manuales (memoria colectiva)
        c.execute('''
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id TEXT,
                field TEXT,
                old_value TEXT,
                new_value TEXT,
                corrected_at TEXT,
                fingerprint TEXT,
                FOREIGN KEY (track_id) REFERENCES tracks(id)
            )
        ''')

        # Se busca y se muda por clave (`get_consensus`,
        # `_mudar_memoria_al_cluster`): sin indice, cada una recorre la tabla.
        c.execute('CREATE INDEX IF NOT EXISTS idx_corrections_fp '
                  'ON corrections(fingerprint)')

        # Notas DJ
        c.execute('''
            CREATE TABLE IF NOT EXISTS dj_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                track_id TEXT,
                fingerprint TEXT,
                note TEXT,
                created_at TEXT,
                FOREIGN KEY (track_id) REFERENCES tracks(id)
            )
        ''')

        # Community cues (community_cues_endpoint.py)
        c.execute('''
            CREATE TABLE IF NOT EXISTS community_cues (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                cue_type TEXT NOT NULL,
                position_ms INTEGER NOT NULL,
                end_position_ms INTEGER,
                note TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(fingerprint, device_id, cue_type, position_ms)
            )
        ''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_cc_fingerprint ON community_cues(fingerprint)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_cc_device ON community_cues(device_id)')

        conn.execute('''
            CREATE TABLE IF NOT EXISTS beat_grid_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                bpm_adjust REAL DEFAULT 0.0,
                beat_offset REAL DEFAULT 0.0,
                original_bpm REAL DEFAULT 0.0,
                created_at TEXT,
                updated_at TEXT,
                UNIQUE(fingerprint, device_id)
            )
        ''')

        # Migracion: BDs creadas antes de v2.9.3 tienen beat_grid_corrections
        # SIN created_at/updated_at (el CREATE IF NOT EXISTS no altera tablas
        # ya existentes). El INSERT de save_beat_grid_correction referencia
        # ambas columnas -> 500 "no column named created_at". ALTER idempotente.
        for _bg_col in ('created_at', 'updated_at'):
            try:
                conn.execute(f'ALTER TABLE beat_grid_corrections ADD COLUMN {_bg_col} TEXT')
            except sqlite3.OperationalError:
                pass  # Ya existe

        # Migracion (2026-07-04): asegurar UNIQUE(fingerprint, device_id) via
        # INDICE. Mismo patron que las columnas de arriba: las BDs creadas antes
        # de que el CREATE llevara el `UNIQUE(fingerprint, device_id)` inline
        # tienen la tabla SIN esa constraint (CREATE IF NOT EXISTS no altera
        # tablas existentes). El INSERT ... ON CONFLICT(fingerprint, device_id)
        # de submit_beat_grid_correction NO encuentra constraint que casar ->
        # sqlite3.OperationalError -> 500 en CADA POST /community/beat-grid
        # (visto en produccion 2026-07-04, mismo device reintentando). Un UNIQUE
        # INDEX satisface el ON CONFLICT igual que la constraint inline y es
        # idempotente (no-op si la tabla ya la tiene). Deduplicamos primero por
        # si la tabla vieja, sin la constraint, acumulo (fingerprint, device_id)
        # repetidos que harian fallar el CREATE UNIQUE INDEX.
        try:
            conn.execute('''
                DELETE FROM beat_grid_corrections
                WHERE id NOT IN (
                    SELECT MAX(id) FROM beat_grid_corrections
                    GROUP BY fingerprint, device_id
                )
            ''')
            conn.execute('''
                CREATE UNIQUE INDEX IF NOT EXISTS idx_beat_grid_fp_device
                ON beat_grid_corrections(fingerprint, device_id)
            ''')
        except sqlite3.OperationalError:
            pass

        # Track type community overrides (Fase 2 v2).
        # Un device_id puede votar 1 vez por fingerprint. Si N>=3 votos y el
        # winner supera al 2do por >=2, ese tipo gana sobre el algoritmico.
        # Implementacion en `get_track_type_consensus`.
        #
        # DEPRECADO Fase 4: reemplazado por community_overrides (tabla
        # generica con `field` column). Se mantiene viva temporalmente para
        # migrar datos historicos y para que upgrades en caliente no pierdan
        # votos. Helpers nuevos escriben SOLO a community_overrides; los
        # legacy wrappers (submit_track_type_override, etc.) tambien.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS community_track_type_overrides (
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                track_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (fingerprint, device_id)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_cttov_fp ON community_track_type_overrides(fingerprint)')

        # Community overrides genericos (Fase 4 v2).
        # Sistema unificado de votos comunitarios para CUALQUIER campo
        # categorico (track_type, key, camelot, genre, subgenre). Mismas
        # reglas de consensus: >=3 votos al winner y supera al 2do por >=2.
        # `field` y `value` siempre strings; el caller los normaliza/valida
        # segun whitelist por campo (COMMUNITY_VALID_VALUES en main.py).
        conn.execute('''
            CREATE TABLE IF NOT EXISTS community_overrides (
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                field TEXT NOT NULL,
                value TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (fingerprint, device_id, field)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_co_fp_field ON community_overrides(fingerprint, field)')

        # Procedencia de los votos comunitarios (mitigacion SEC-12, auditoria
        # 2026-08-09). El `device_id` de /community/* llega como campo PLANO del
        # cuerpo y sin autenticar, asi que "un dispositivo, un voto" es
        # autodeclarado: tres ids inventados fabrican un consensus_3 (prioridad
        # 80) que gana al motor local (50). El arreglo de fondo es derivar el
        # device_id de la identidad de sync, que ya esta autenticada, pero eso
        # obliga a tocar el cliente. Mientras tanto registramos de que ORIGEN
        # viene cada voto para poder cortar el caso barato: una sola maquina
        # votando el mismo track bajo muchas identidades.
        #
        # La IP se guarda HASHEADA (sha256 truncado): sirve para agrupar, no
        # para identificar a nadie, en linea con el resto del backend.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS community_vote_sources (
                ip_hash     TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                device_id   TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                PRIMARY KEY (ip_hash, fingerprint, device_id)
            )
        ''')
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_cvs_ip_fp '
            'ON community_vote_sources(ip_hash, fingerprint)'
        )
        # SEC-12 fase 1 (observación). El arreglo de fondo es contar el consenso
        # por `user_id` y exigir que el device esté en `user_devices`, pero eso
        # deja fuera a quien nunca vinculó, y hoy NADIE sabe cuántos son. Esta
        # columna anota, por cada identidad que vota, si estaba registrada:
        #   1 = sí, 0 = no, NULL = no se pudo comprobar (o fila anterior al cambio).
        # No cambia ningún comportamiento; solo da el dato para decidir la fase 2
        # con números en vez de a ojo.
        try:
            conn.execute('ALTER TABLE community_vote_sources ADD COLUMN registered INTEGER')
        except sqlite3.OperationalError:
            pass  # ya existe
        # Migracion idempotente: si la tabla legacy tiene votos y la nueva
        # esta vacia para ese fp, copiar como field='track_type'. Sin LOCK
        # porque ON CONFLICT DO NOTHING garantiza idempotencia si se llama
        # multiples veces (ej. reinicio de Render).
        conn.execute('''
            INSERT OR IGNORE INTO community_overrides
                (fingerprint, device_id, field, value, created_at)
            SELECT fingerprint, device_id, 'track_type', track_type, created_at
            FROM community_track_type_overrides
        ''')

        # Notas comunitarias (todos los DJs ven las notas de todos)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS community_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                display_name TEXT DEFAULT 'DJ',
                note_text TEXT NOT NULL,
                note_type TEXT DEFAULT 'general',
                upvotes INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                UNIQUE(fingerprint, device_id, note_text)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_cnotes_fp ON community_notes(fingerprint)')

        # Quien ha votado cada nota. `community_notes.upvotes` era un contador
        # CIEGO: POST /community/notes/{id}/upvote no recibia identidad ninguna
        # y hacia `upvotes = upvotes + 1`, asi que un curl en bucle colocaba
        # cualquier nota la primera. Con esta tabla el upvote es idempotente por
        # votante (device_id si el cliente lo manda, hash de IP si no).
        conn.execute('''
            CREATE TABLE IF NOT EXISTS community_note_upvotes (
                note_id    INTEGER NOT NULL,
                voter      TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (note_id, voter)
            )
        ''')

        # Quién ha DENUNCIADO cada nota (auditoría S2, 2026-11-13). Una nota es
        # texto público, y las tiendas piden poder denunciar lo que escribe
        # otro: con `NOTA_OCULTA_CON_DENUNCIAS` denunciantes distintos deja de
        # servirse a nadie, sin esperar a que el panel la mire. Una por
        # denunciante, como los votos.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS community_note_denuncias (
                note_id    INTEGER NOT NULL,
                voter      TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (note_id, voter)
            )
        ''')

        # Popularidad de tracks
        conn.execute('''
            CREATE TABLE IF NOT EXISTS track_popularity (
                fingerprint TEXT PRIMARY KEY,
                analysis_count INTEGER DEFAULT 1,
                dj_count INTEGER DEFAULT 1,
                avg_rating REAL DEFAULT 0,
                total_ratings INTEGER DEFAULT 0,
                last_analyzed TEXT
            )
        ''')

        # Quien ha analizado cada track (BUG-01). `track_popularity.dj_count`
        # se creaba con DEFAULT 1 y NO SE INCREMENTABA NUNCA: increment_popularity
        # recibia `device_id` y lo ignoraba, asi que /community/popularity
        # devolvia 1 para todo el mundo, siempre. Para contar DJs distintos hay
        # que saber QUIENES son; sin registro no se puede deducir.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS track_analyzers (
                fingerprint TEXT NOT NULL,
                device_id   TEXT NOT NULL,
                first_seen  TEXT NOT NULL,
                PRIMARY KEY (fingerprint, device_id)
            )
        ''')

        # Ratings individuales por DJ
        conn.execute('''
            CREATE TABLE IF NOT EXISTS track_ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL,
                device_id TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                rated_at TEXT NOT NULL,
                UNIQUE(fingerprint, device_id)
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_tr_fp ON track_ratings(fingerprint)')

        # AudD auto-trigger: log de llamadas para honrar cooldown y daily cap.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS audd_call_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint TEXT NOT NULL,
                called_at REAL NOT NULL,
                success INTEGER NOT NULL,
                artist TEXT,
                title TEXT
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_audd_fp ON audd_call_log(fingerprint)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_audd_at ON audd_call_log(called_at)')
        # Migracion: source ('analyze'/'recognize'/'identify') + device_id para
        # (a) contabilidad REAL del gasto AudD por via (antes solo /analyze se
        # logueaba → el panel infravaloraba el gasto de Escuchar) y (b) cap por
        # dispositivo/dia en /recognize. Filas legacy: source NULL = 'analyze'.
        # Migracion: `reason` = POR QUE acabo asi una llamada/sesion de AudD.
        # Sin esto solo sabiamos success 0/1, que mete en el mismo saco dos
        # fallos que exigen decisiones opuestas: "AudD proceso el audio y no
        # conoce el track" (limite de SU base de datos; el usuario no puede
        # hacer nada) vs "AudD no pudo ni generar la huella" (audio mal captado;
        # acercar el micro SI ayuda). /recognize ya distinguia los dos para el
        # mensaje al usuario, pero el dato se tiraba y el panel no podia decir
        # si el 57% de fallos de Escuchar era culpa del catalogo o del micro.
        # Valores: 'matched' | 'no_match' | 'audio_unusable'. Filas legacy NULL.
        # Migracion 2026-09-29: `origen` y `sesion`, solo para /recognize.
        #   - `origen` = QUIEN llamo: 'escuchar' (el boton del movil),
        #     'portada' (backfill de portadas del escritorio), 'editar'
        #     («Identificar» del diálogo Editar) o 'escritorio' (un escritorio
        #     anterior que
        #     no lo dice). Hasta ese dia las tres vias escribian el mismo
        #     marcador de sesion, y la tasa de `no_match` de «Escuchar» llevaba
        #     dentro ficheros de biblioteca del escritorio.
        #   - `sesion` = una PULSACION de Escuchar. El movil manda hasta cuatro
        #     peticiones por pulsacion (reintenta si el audio no vale), y cada
        #     una dejaba su marcador: el cupo contaba peticiones, no usos.
        # Migracion 2026-09-29 (el interruptor de Escuchar): `variante` y `ms`,
        # solo en las filas de Escuchar.
        #   - `variante` = como se hizo esa pulsacion: segundos del PRIMER clip
        #     que grabo el movil y si el audio fue a AudD tal cual o pasado por
        #     ffmpeg (`12s+ffmpeg`, `8s+directo`). Es lo que deja comparar las
        #     dos palancas de latencia contra lo de siempre.
        #   - `ms` (en el marcador de sesion) = lo que tardo el servidor hasta
        #     tener la respuesta de AudD: subida + ffmpeg + AudD, sin ficha ni
        #     portada. Es la parte que cambia el envio directo, y se mide para
        #     TODOS los clientes, tambien los publicados.
        # Migracion 2026-09-30 (ShazamKit delante): `motor` en el marcador de
        #   sesion = quien resolvio esa peticion: 'audd' (/recognize) o
        #   'shazam' (/recognize/shazam, un acierto hecho en el movil, sin
        #   llamada a AudD). NULL = anterior, o sea AudD.
        #   `con_ficha` en el marcador de un acierto de Escuchar: 1 si salio
        #   con la ficha de la comunidad, 0 si no (`apuntar_ficha`). NULL =
        #   anterior, o no fue un acierto.
        for _col in ('source TEXT', 'device_id TEXT', 'reason TEXT',
                     'origen TEXT', 'sesion TEXT', 'variante TEXT',
                     'ms INTEGER', 'motor TEXT', 'con_ficha INTEGER'):
            try:
                conn.execute(f'ALTER TABLE audd_call_log ADD COLUMN {_col}')
            except sqlite3.OperationalError:
                pass  # ya existe
        # Cap por device/dia de /recognize: filtro (source, device_id, called_at).
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_audd_src_dev '
            'ON audd_call_log(source, device_id, called_at)')

        # Lo que gastan en AudD los MOTORES LOCALES (EXE de Windows y DMG),
        # que llaman con su propio token y lo apuntan en su propia BD. Hasta el
        # 2026-09-26 no llegaba aquí y el panel contaba de menos. Un total por
        # día, vía y motor: el motor manda sus totales y se sustituyen, así que
        # repetir un envío no suma dos veces.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS audd_motor_local (
                dia       TEXT NOT NULL,
                source    TEXT NOT NULL,
                motor_id  TEXT NOT NULL,
                llamadas  INTEGER NOT NULL,
                aciertos  INTEGER NOT NULL DEFAULT 0,
                recibido_at TEXT,
                PRIMARY KEY (dia, source, motor_id)
            )
        ''')

        # Las llamadas a AudD que Render hace POR un motor local (desde el
        # 2026-11-13, auditoría S3): el motor ya no lleva el token de AudD y
        # se las pide a Render con el `X-Device-Token` del aparato
        # (`/audd/motor-local/identificar`). Aquí se cuentan los cupos (por
        # cuenta, por IP y en total al día). NO van a `audd_call_log`: el
        # motor sigue apuntando sus llamadas en su BD y mandando los totales
        # (`audd_motor_local`), y contarlas también allí partiría la serie de
        # `by_source_30d` y sumaría dos veces la misma llamada.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS audd_por_render (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT,
                ip        TEXT,
                via       TEXT NOT NULL,
                success   INTEGER NOT NULL DEFAULT 0,
                called_at REAL NOT NULL
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_audd_por_render_at '
                     'ON audd_por_render(called_at)')

        # Tabla de errores de analisis (privacy-first: filename hasheado).
        # Captura fallos de /analyze y /identify para diagnostico operacional
        # desde el panel admin. NO se guarda el filename real, solo su MD5;
        # device_id sirve para drill-down por usuario sin exponer contenido.
        # Schema 1.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS analysis_errors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                device_id TEXT,
                filename_hash TEXT,
                fingerprint TEXT,
                error_class TEXT NOT NULL,
                error_msg TEXT,
                traceback TEXT,
                endpoint TEXT DEFAULT '/analyze',
                resolved INTEGER NOT NULL DEFAULT 0,
                resolved_at TEXT,
                msg_short TEXT GENERATED ALWAYS AS (substr(COALESCE(error_msg,''),1,80)) VIRTUAL
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_aerr_ts ON analysis_errors(timestamp)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_aerr_resolved ON analysis_errors(resolved)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_aerr_device ON analysis_errors(device_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_aerr_class ON analysis_errors(error_class)')

        # Eventos de producto (embudo de onboarding/retencion). Privacy-first:
        # solo device_id (anonimo) + nombre de evento + props minimas (JSON,
        # sin PII). Alimenta /admin/funnel para ver DONDE se cae el usuario
        # (abrio -> onboarding -> import -> primer track -> volvio). No confundir
        # con analysis_errors (eso son errores; esto es telemetria de uso).
        conn.execute('''
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                device_id TEXT,
                event_name TEXT NOT NULL,
                props TEXT,
                platform TEXT,
                app_version TEXT,
                day TEXT GENERATED ALWAYS AS (substr(timestamp,1,10)) VIRTUAL
            )
        ''')
        # Primer dia que se vio cada dispositivo. Tabla APARTE de `events` y
        # que NO se purga NUNCA, y ese es todo el motivo de que exista.
        #
        # `events` se purga a los 90 dias. Mientras el D0 se derivaba de
        # `MIN(day) FROM events`, la purga no borraba solo datos viejos:
        # REESCRIBIA el D0 de todo usuario con mas de 90 dias, que pasaba a
        # figurar como instalado hace poco. Y como esos son justo los usuarios
        # que siguen activos, entraban en la cohorte como altas nuevas y
        # contaban como retenidos casi con seguridad. O sea que la purga
        # INFLABA la retencion, y cuanto mas viejo era el parque, mas.
        #
        # Es una fila de ~50 bytes por dispositivo. Con 317 dispositivos son
        # 16 KB: no hay nada que purgar aqui.
        conn.execute('''
            CREATE TABLE IF NOT EXISTS device_first_seen (
                device_id TEXT PRIMARY KEY,
                first_day TEXT NOT NULL,
                first_platform TEXT,
                first_app_version TEXT
            )
        ''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_dfs_day ON device_first_seen(first_day)')
        # Los aparatos que NO son altas (embudo v3, 2026-11-25; ver
        # `embudo.py`): `prueba` = una build de desarrollo (`flutter run`,
        # `run_device.*`), `reidentificado` = el mismo aparato con un id
        # nuevo tras «Borrar mis datos de la nube». Los pone la app en cada
        # evento y se quedan puestos; el embudo, la retención y las altas los
        # dejan fuera.
        for _col in ('prueba', 'reidentificado'):
            try:
                conn.execute(f'ALTER TABLE device_first_seen ADD COLUMN '
                             f'{_col} INTEGER DEFAULT 0')
            except sqlite3.OperationalError:
                pass  # ya existe
        conn.execute('CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_events_name ON events(event_name)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_events_device ON events(device_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_events_name_day ON events(event_name, day)')

        # Engine source: que motor analizo este track (render | local_engine).
        # Permite calcular ratios desde el panel admin. ALTER TABLE idempotente
        # para no romper BDs antiguas. Default NULL = origen desconocido
        # (tracks pre-instrumentacion).
        try:
            conn.execute("ALTER TABLE tracks ADD COLUMN engine_source TEXT")
        except sqlite3.OperationalError:
            # Columna ya existe.
            pass
        conn.execute('CREATE INDEX IF NOT EXISTS idx_tracks_engine ON tracks(engine_source)')
        # Index para el feed de actividad en vivo del panel admin
        # (ORDER BY analyzed_at DESC LIMIT N + COUNT por ventana de tiempo).
        # El endpoint /admin/activity es de auto-refresh, asi que la query es
        # "caliente" y conviene tenerla indexada.
        conn.execute('CREATE INDEX IF NOT EXISTS idx_tracks_analyzed_at ON tracks(analyzed_at)')

        # Versión del motor de análisis. NULL = "1" (tracks pre-versionado).
        # Incrementar ANALYSIS_VERSION en main.py invalida la cache y fuerza
        # re-análisis automático en la próxima subida/consulta.
        try:
            conn.execute("ALTER TABLE tracks ADD COLUMN analysis_version TEXT")
        except sqlite3.OperationalError:
            pass

        # Plataforma del cliente que pidio el analisis. Es OTRO EJE que
        # engine_source: ese dice que motor lo calculo (render | local_engine),
        # y movil y la build del Mac App Store van los DOS a Render, asi que no
        # los separa.
        #
        # Hace falta para la unica pregunta que decide donde invertir en
        # cobertura de huella: del ~64% de tracks SIN chromaprint, cuanto es
        # movil (donde el backfill no existe) y cuanto es MAS (donde el sandbox
        # impide que fpcalc abra ficheros). Piden arreglos opuestos y hoy van
        # en el mismo numero.
        #
        # El cliente ya mandaba `X-Platform` en cada peticion desde hace
        # versiones; nadie la leia. Esto solo la sella.
        #
        # NULL = pre-instrumentacion. Mientras `unknown` domine el reparto, el
        # porcentaje NO es representativo — mismo aviso que `device_linked`, que
        # dio un «2 de 141» que no media nada.
        try:
            conn.execute("ALTER TABLE tracks ADD COLUMN platform TEXT")
        except sqlite3.OperationalError:
            pass

        # Quien emitio cada correccion. `save_correction` recibia `device_id`
        # desde siempre y NO lo guardaba en ningun sitio: la columna no
        # existia. Sin ella, el consenso contaba `DISTINCT track_id ||
        # corrected_at`, o sea POR MARCA DE TIEMPO — el mismo aparato votando
        # tres veces fabricaba un `consensus_3` (prioridad 80, gana al motor
        # local), sin necesidad de inventarse ni un ID.
        #
        # NULL en todo lo anterior a esto, y esas filas se siguen contando de
        # una en una (ver `get_consensus`): perderlas seria tirar consenso
        # legitimo ya acumulado.
        try:
            conn.execute("ALTER TABLE corrections ADD COLUMN device_id TEXT")
        except sqlite3.OperationalError:
            pass
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_corr_device '
            'ON corrections(fingerprint, field, device_id)')
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_tracks_platform ON tracks(platform)')
        # El filtro «tipo» del catálogo del panel (`catalogo.py`): cada filtro
        # sale de su índice, sin leer la tabla.
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_tracks_track_type ON tracks(track_type)')
        # Ordenarlo por columnas ENCADENADAS (`catalogo.py`, desde el
        # 2026-12-04): un índice con las columnas de la tabla —sin el
        # `analysis_json`— que la foto del orden lee entero. Sustituye a los
        # dos de una columna del 2026-10-28, que no servían para encadenar.
        # Y el año, que no tenía columna (estaba solo dentro del JSON; lo de
        # antes lo rellena `rellenar_el_anio`, en segundo plano).
        try:
            conn.execute('ALTER TABLE tracks ADD COLUMN year TEXT')
        except sqlite3.OperationalError:
            pass  # Ya existe
        conn.execute('DROP INDEX IF EXISTS idx_tracks_titulo')
        conn.execute('DROP INDEX IF EXISTS idx_tracks_camelot_orden')
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_tracks_catalogo ON tracks('
            'bpm, analyzed_at, artist, title, genre, camelot, energy_dj, '
            'track_type, duration, year, id)')

        conn.commit()
        conn.close()

        # Retencion: purga las filas viejas de audd_call_log al arrancar. La
        # tabla crece con cada llamada AudD (sobre todo /recognize); cooldown y
        # caps solo miran HOY, asi que lo viejo es peso muerto. Best-effort: un
        # fallo aqui NO debe abortar el arranque de la BD.
        try:
            self.prune_audd_call_log()
        except Exception:
            pass

    def _row_to_dict(self, row) -> Optional[Dict]:
        """Convierte una sqlite3.Row de la tabla `tracks` a dict.

        Antes (pre B-M3): indices hardcodeados (row[0]=id, row[11]=analysis_json,
        row[14]=chromaprint). Cualquier ALTER TABLE intermedio rompia el
        mapping silenciosamente. Ahora iteramos por `row.keys()`, asi que
        si manana se anade una columna se incluye automaticamente sin
        tocar este metodo.
        """
        if not row:
            return None

        # sqlite3.Row.keys() devuelve los nombres de las columnas del SELECT.
        base_dict = {k: row[k] for k in row.keys()}

        # Enriquecer con campos guardados dentro de analysis_json (artwork_url,
        # label, year, etc.) que no estan como columnas propias.
        analysis_json = base_dict.get('analysis_json')
        if analysis_json:
            try:
                full_analysis = json.loads(analysis_json)
                for key in ['artwork_url', 'artwork_embedded', 'label', 'year', 'album',
                           'isrc', 'bpm_source', 'key_source', 'genre_source',
                           'cue_points', 'first_beat', 'beat_interval', 'drop_timestamp']:
                    if key in full_analysis and full_analysis[key] is not None:
                        base_dict[key] = full_analysis[key]
            except (json.JSONDecodeError, TypeError):
                pass

        return base_dict

    def _rows_to_list(self, rows) -> List[Dict]:
        return [self._row_to_dict(row) for row in rows if row]

    def get_track_by_filename(self, filename):
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('SELECT * FROM tracks WHERE filename = ?', (filename,))
            result = c.fetchone()
            return result
        finally:
            conn.close()

    def get_track_by_id(self, track_id: str) -> Optional[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('SELECT * FROM tracks WHERE id = ?', (track_id,))
            result = c.fetchone()
            return self._row_to_dict(result)
        finally:
            conn.close()

    def get_track_by_fingerprint(self, fingerprint: str) -> Optional[Dict]:
        """Busca un track por su fingerprint de audio (memoria colectiva)"""
        if not fingerprint:
            return None
        conn = self._open_conn()
        try:
            c = conn.cursor()
            # Buscar por fingerprint O por id (que a veces es el fingerprint)
            c.execute('SELECT * FROM tracks WHERE fingerprint = ? OR id = ?', (fingerprint, fingerprint))
            result = c.fetchone()
            return self._row_to_dict(result)
        finally:
            conn.close()

    def poner_identidad(self, fingerprint: str, campos: Dict) -> bool:
        """Pone a la fila de ese audio QUIÉN es (artista, título, álbum, sello,
        año, ISRC, género, portada) sin tocar lo que se midió de él. Los campos
        que no vienen se quedan como están. En una transacción: la fila se lee
        y se escribe sin que otro la cambie entre medias."""
        if not fingerprint or not campos:
            return False
        conn = self._open_conn()
        try:
            conn.execute('BEGIN IMMEDIATE')
            fila = None
            for columna in ('fingerprint', 'id'):
                fila = conn.execute(
                    f'SELECT id, analysis_json FROM tracks WHERE {columna} = ?',
                    (fingerprint,)).fetchone()
                if fila:
                    break
            if not fila:
                conn.rollback()
                return False
            try:
                datos = json.loads(fila['analysis_json'] or '{}')
            except ValueError:
                datos = {}
            datos.update(campos)
            valores = {c: campos[c] for c in ('artist', 'title', 'genre', 'isrc')
                       if c in campos}
            valores['year'] = _anio_del_analisis(datos)
            valores['analysis_json'] = json.dumps(datos)
            conn.execute(
                f"UPDATE tracks SET {', '.join(f'{c} = ?' for c in valores)} "
                "WHERE id = ?", (*valores.values(), fila['id']))
            conn.commit()
            return True
        finally:
            conn.close()

    def completar_isrc(self, fingerprint: str, isrc: Optional[str]) -> bool:
        """Pone el ISRC a la fila de ese fichero si no lo tiene. Nunca pisa uno
        que ya este.

        Para `/cache-analysis` cuando responde «exists»: el motor local que
        vuelve a pasar un fichero por AudD («Limpiar metadata») trae el ISRC de
        la grabacion, y sin esto se quedaba en su BD — Render ya tenia la fila
        y no la tocaba. Es lo que une lo que Escuchar reconoce con la huella
        del fichero (`huellas_del_tema`). Dos UPDATE, por huella y por id, en
        vez de un `OR` entre columnas (ver `_tracks_por_huella_o_id`)."""
        if not fingerprint or not isrc:
            return False
        conn = self._open_conn()
        try:
            n = 0
            for columna in ('fingerprint', 'id'):
                n += conn.execute(
                    f"UPDATE tracks SET isrc = ? WHERE {columna} = ? "
                    "AND (isrc IS NULL OR isrc = '')",
                    (isrc, fingerprint),
                ).rowcount
            conn.commit()
            return n > 0
        finally:
            conn.close()

    def get_track_by_isrc(self, isrc: str) -> Optional[Dict]:
        """Busca un track por su ISRC (codigo unico de grabacion de AudD).
        Identidad exacta, sin fuzzy artist/title. Devuelve el analizado mas
        reciente si hay varias filas con el mismo ISRC (distintas copias)."""
        if not isrc:
            return None
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT * FROM tracks WHERE isrc = ? ORDER BY analyzed_at DESC LIMIT 1',
                (isrc,),
            )
            result = c.fetchone()
            return self._row_to_dict(result)
        finally:
            conn.close()

    def get_analyzed_track_by_isrc(self, isrc: str) -> Optional[Dict]:
        """Como `get_track_by_isrc`, pero solo un tema ANALIZADO (bpm > 0).

        `/recognize` guarda cada deteccion nueva en `tracks` con bpm 0 y un
        genero, una energia y un tipo de relleno (`analysis_status:
        recognize_only`). `get_track_by_isrc` devuelve la fila mas reciente, y
        esa puede ser la deteccion: un analisis de verdad con el mismo ISRC se
        quedaba detras. Para enseñar datos de un tema, esta."""
        if not isrc:
            return None
        conn = self._open_conn()
        try:
            fila = conn.execute(
                "SELECT * FROM tracks WHERE isrc = ? "
                "AND bpm IS NOT NULL AND bpm > 0 "
                "AND instr(COALESCE(analysis_json, ''), 'recognize_only') = 0 "
                "ORDER BY analyzed_at DESC LIMIT 1",
                (isrc,),
            ).fetchone()
            if fila is None:
                fila = self._analizado_verificado_con_isrc(conn, isrc)
            return self._row_to_dict(fila)
        finally:
            conn.close()

    def _analizado_verificado_con_isrc(self, conn, isrc: str):
        """El análisis más reciente de un fichero que Shazam VERIFICÓ con ese
        ISRC (`identidad_verificada`). Su fila de `tracks` puede traer otro
        ISRC de las etiquetas, que `completar_isrc` no pisa: sin esto, la
        ficha de Escuchar no salía por el ISRC justo del fichero verificado."""
        try:
            huellas = [r['fingerprint'] for r in conn.execute(
                'SELECT fingerprint FROM identidad_verificada WHERE isrc = ? '
                'ORDER BY updated_at DESC LIMIT 50', (isrc,))]
        except sqlite3.OperationalError:
            return None
        if not huellas:
            return None
        marcas = ','.join('?' * len(huellas))
        mejor = None
        # Por huella y por id, en dos consultas (ver `_tracks_por_huella_o_id`).
        for columna in ('fingerprint', 'id'):
            for fila in conn.execute(
                    f"SELECT * FROM tracks WHERE {columna} IN ({marcas}) "
                    "AND bpm IS NOT NULL AND bpm > 0 "
                    "AND instr(COALESCE(analysis_json, ''), 'recognize_only') = 0",
                    huellas):
                if mejor is None or (fila['analyzed_at'] or '') > (mejor['analyzed_at'] or ''):
                    mejor = fila
        return mejor

    def huellas_del_tema(self, fingerprint: Optional[str],
                         isrc: Optional[str] = None,
                         limite: int = 500) -> List[str]:
        """Las huellas (MD5 del contenido) de TODOS los ficheros que se conocen
        de un tema: su cluster acustico y los analizados con el mismo ISRC.

        Para que Escuchar diga «EN MI BIBLIOTECA» por el FICHERO y no por el
        nombre: el movil busca estas huellas entre las suyas, y casa aunque
        los tags de su copia sean basura. Hasta el 2026-09-29 solo casaba por
        artista y titulo aproximados (el «NOT IN LIBRARY» de siempre).

        Solo analizados (bpm > 0): la deteccion que siembra /recognize lleva
        de huella un MD5 de «artista|titulo», que no es el de ningun fichero.
        """
        huellas = set(self.fingerprints_in_cluster(fingerprint)) if fingerprint else set()
        if isrc:
            conn = self._open_conn()
            try:
                for fila in conn.execute(
                    "SELECT fingerprint FROM tracks WHERE isrc = ? "
                    "AND bpm IS NOT NULL AND bpm > 0 "
                    "AND instr(COALESCE(analysis_json, ''), 'recognize_only') = 0",
                    (isrc,),
                ):
                    if fila['fingerprint']:
                        huellas.add(fila['fingerprint'])
                # Y los ficheros que Shazam VERIFICÓ con ese ISRC (la pasada
                # del Mac): su fila de `tracks` puede traer otro ISRC de las
                # etiquetas, que `completar_isrc` no pisa.
                try:
                    for fila in conn.execute(
                            'SELECT fingerprint FROM identidad_verificada '
                            'WHERE isrc = ?', (isrc,)):
                        huellas.add(fila['fingerprint'])
                except sqlite3.OperationalError:
                    pass
            finally:
                conn.close()
        return sorted(h for h in huellas if h)[:limite]

    def backfill_track_fingerprint(self, fingerprint, chromaprint_b64, acoustic_id):
        """Backfill LIGERO: escribe chromaprint + acoustic_id en un track YA
        existente (analizado antes de que fpcalc estuviera vivo), SIN re-analizar
        ni tocar bpm/key/genero. La usa POST /backfill-fingerprint cuando el
        CLIENTE calcula la huella localmente y solo hay que asignarle cluster.

        Devuelve True si actualizo alguna fila. Busca por fingerprint O por id
        (que a veces es el mismo valor). Best-effort.
        """
        if not fingerprint or not chromaprint_b64:
            return False
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'UPDATE tracks SET chromaprint = ?, acoustic_id = ? '
                'WHERE fingerprint = ? OR id = ?',
                (chromaprint_b64, acoustic_id, fingerprint, fingerprint),
            )
            actualizadas = c.rowcount
            if actualizadas and acoustic_id:
                # El tema acaba de entrar en un cluster: lo que se guardó bajo
                # su huella se muda con él (ver `_mudar_memoria_al_cluster`).
                claves = {fingerprint}
                for f in self._tracks_por_huella_o_id(c, 'id, fingerprint',
                                                      [fingerprint]):
                    claves.update((f['id'], f['fingerprint']))
                self._mudar_memoria_al_cluster(c, claves, acoustic_id)
            conn.commit()
            return actualizadas > 0
        finally:
            conn.close()

    def find_acoustic_cluster(self, raw_ints, duration=None):
        """Busca el `acoustic_id` de un cluster EXISTENTE cuyo Chromaprint
        matchee `raw_ints` (Hamming < umbral). Devuelve None si no hay ninguno
        — NO crea cluster nuevo. Para LOOKUPS (ej. /cluster-best) donde no
        queremos materializar nada.

        El barrido se acota a tracks de duracion similar (+-2.5s): el mismo
        audio dura lo mismo, reduce O(N) a O(pocos) sin perder matches.
        """
        from acoustic_fingerprint import (
            MATCH_THRESHOLD, decode_raw, decode_raw_np, hamming_distance,
            huella_que_no_dice_nada,
        )
        if not raw_ints:
            return None
        # Ni se busca grupo para una huella que no dice nada (ver
        # `huella_que_no_dice_nada`), ni se entra en el de una de ellas.
        if huella_que_no_dice_nada(raw_ints, duration):
            return None

        conn = self._open_conn()
        try:
            c = conn.cursor()
            if duration is not None and duration > 0:
                # `BETWEEN` y no `ABS(duration - ?) <= 2.5`: con la expresion
                # ningun indice sirve y era un recorrido de la tabla entera
                # en cada analisis nuevo y cada backfill. Es el mismo
                # intervalo cerrado.
                c.execute(
                    'SELECT chromaprint, acoustic_id FROM tracks '
                    'WHERE duration BETWEEN ? AND ? '
                    'AND chromaprint IS NOT NULL AND acoustic_id IS NOT NULL',
                    (duration - 2.5, duration + 2.5),
                )
            else:
                c.execute(
                    'SELECT chromaprint, acoustic_id FROM tracks '
                    'WHERE chromaprint IS NOT NULL AND acoustic_id IS NOT NULL'
                )
            rows = c.fetchall()
        finally:
            conn.close()

        # Camino caliente: se compara `raw_ints` contra CADA candidato de
        # duracion similar. Convertimos la consulta a ndarray UNA vez (no una
        # por candidato) y decodificamos cada candidato directo a ndarray, para
        # no pagar una conversion lista->array por comparacion. Con numpy
        # ausente, decode_raw_np devuelve None y caemos al camino de listas.
        query = raw_ints
        try:
            import numpy as _np

            query = _np.asarray(raw_ints, dtype=_np.uint32)
        except Exception:  # noqa: BLE001 - sin numpy seguimos con listas
            pass

        best_id, best_dist = None, MATCH_THRESHOLD
        for row in rows:
            cand = decode_raw_np(row['chromaprint'])
            if cand is None:
                cand = decode_raw(row['chromaprint'])
            if cand is None or len(cand) == 0:
                continue
            if huella_que_no_dice_nada(cand):
                continue
            d = hamming_distance(query, cand)
            if d < best_dist:
                best_dist, best_id = d, row['acoustic_id']
        return best_id

    def resolve_acoustic_cluster(self, raw_ints, duration=None):
        """Devuelve el `acoustic_id` (cluster acustico) de un fingerprint.

        Busca un cluster existente que matchee (find_acoustic_cluster); si lo
        encuentra, el track nuevo hereda ESE cluster -> comparten memoria
        colectiva. Si no, arranca un cluster nuevo cuyo id es la clave exacta
        (MD5 del array) del primer miembro. Best-effort: None/vacio -> None.
        """
        from acoustic_fingerprint import acoustic_key
        if not raw_ints:
            return None
        found = self.find_acoustic_cluster(raw_ints, duration)
        return found if found is not None else acoustic_key(raw_ints)

    def canonical_community_key(self, fingerprint):
        """Normaliza el fingerprint que llega a un endpoint /community/* a la
        clave del CLUSTER ACUSTICO, para que todas las versiones del mismo
        audio (mp3/flac/otro tag) compartan memoria colectiva.

        Cae al fingerprint original si el track no esta en BD o no tiene
        acoustic_id (compat total con datos previos a esta feature: la memoria
        vieja, guardada bajo el fingerprint MD5, sigue siendo accesible).
        """
        if not fingerprint:
            return fingerprint
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT acoustic_id FROM tracks WHERE fingerprint = ? OR id = ? '
                'LIMIT 1',
                (fingerprint, fingerprint),
            )
            row = c.fetchone()
            if row and row['acoustic_id']:
                return row['acoustic_id']
            return fingerprint
        finally:
            conn.close()

    def _tracks_por_huella_o_id(self, c, columnas: str, fps: List[str],
                                extra: str = ''):
        """Filas de `tracks` cuyo `fingerprint` O cuyo `id` esté en `fps`, en
        DOS queries en vez de un `OR`.

        POR QUÉ DOS Y NO UNA, que es lo que no se deduce leyendo:
        SQLite **no usa índice** en un `OR` entre columnas DISTINTAS — hace
        recorrido completo. Con 122.103 filas y el cliente mandando ~23 lotes
        seguidos al cargar la librería, eso eran los `TimeoutException` de 12 s
        en cadena de `/community/my-ratings/batch` (medido 2026-09-23). Partido
        en dos, cada mitad entra por su índice.

        De regalo, la mitad de parámetros: el `OR` ataba `fps + fps` y SQLite
        tiene tope de variables por sentencia.

        Se mira `fingerprint` **Y** `id` porque en los registros antiguos el id
        ES el MD5; con una sola columna se queda fuera media biblioteca
        histórica. Se deduplica por `id`, que es la clave primaria, así que
        `columnas` TIENE que incluirlo.
        """
        fps = [f for f in (fps or []) if f]
        if not fps:
            return []
        marcas = ','.join('?' * len(fps))
        cond = f' AND {extra}' if extra else ''
        vistas = set()
        salida = []
        for col in ('fingerprint', 'id'):
            c.execute(
                f'SELECT {columnas} FROM tracks WHERE {col} IN ({marcas}){cond}',
                fps,
            )
            for r in c.fetchall():
                if r['id'] in vistas:
                    continue
                vistas.add(r['id'])
                salida.append(r)
        return salida

    def filas_por_huella(self, fingerprints, columnas: str) -> Dict[str, Dict]:
        """{huella -> fila} para un lote, en DOS consultas (ver
        `_tracks_por_huella_o_id`). Una fila casa con la huella por su
        `fingerprint` o por su `id` (en los registros antiguos el id ES el MD5).

        Lo usa el pre-check (`/check-analyzed-by-fingerprint`), que hasta el
        2026-10-06 hacía una consulta y una conexión por huella: 500 seguidas
        en el event loop del único worker por cada lote del móvil."""
        fps = [f for f in (fingerprints or []) if f]
        if not fps:
            return {}
        if 'fingerprint' not in columnas:
            columnas = f'{columnas}, fingerprint'
        if not re.search(r'\bid\b', columnas):
            columnas = f'id, {columnas}'
        conn = self._open_conn()
        try:
            c = conn.cursor()
            salida: Dict[str, Dict] = {}
            # Por trozos: SQLite tiene tope de variables por sentencia.
            for i in range(0, len(fps), 400):
                trozo = fps[i:i + 400]
                pedidas = set(trozo)
                for r in self._tracks_por_huella_o_id(c, columnas, trozo):
                    fila = dict(r)
                    for clave in (fila.get('fingerprint'), fila.get('id')):
                        if clave in pedidas and clave not in salida:
                            salida[clave] = fila
            return salida
        finally:
            conn.close()

    def fichas_por_huella(self, fingerprints) -> Dict[str, Dict]:
        """{huella -> fila de `tracks`} como `get_track_by_fingerprint`, pero
        para un lote y en dos consultas (por `fingerprint` y por `id`, ver
        `_tracks_por_huella_o_id`). Si una huella casa con dos filas, gana la
        que la tiene en `fingerprint`."""
        fps = [f for f in dict.fromkeys(fingerprints or []) if f]
        if not fps:
            return {}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            salida: Dict[str, Dict] = {}
            for i in range(0, len(fps), 400):
                trozo = fps[i:i + 400]
                pedidas = set(trozo)
                for r in self._tracks_por_huella_o_id(c, '*', trozo):
                    fila = self._row_to_dict(r)
                    for clave in (fila.get('fingerprint'), fila.get('id')):
                        if clave in pedidas and clave not in salida:
                            salida[clave] = fila
            return salida
        finally:
            conn.close()

    def canonical_community_keys(self, fingerprints):
        """Version batch de canonical_community_key: mapa {fingerprint ->
        clave del cluster} para una lista, en UNA query. Los que no matchean un
        track con acoustic_id se mapean a si mismos (fallback). Lo usan los
        endpoints batch (columnas de popularidad/rating de la libreria desktop)
        para no disparar N queries."""
        fps = [f for f in (fingerprints or []) if f]
        if not fps:
            return {}
        out = {f: f for f in fps}  # fallback: cada uno a si mismo
        want = set(fps)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            for row in self._tracks_por_huella_o_id(
                    c, 'fingerprint, id, acoustic_id', fps,
                    extra='acoustic_id IS NOT NULL'):
                aid = row['acoustic_id']
                if row['fingerprint'] in want:
                    out[row['fingerprint']] = aid
                if row['id'] in want:
                    out[row['id']] = aid
        finally:
            conn.close()
        return out

    def fingerprints_in_cluster(self, fingerprint):
        """Todos los fingerprints (y track ids) del mismo cluster acustico que
        `fingerprint`, incluido el propio. Sirve para AGREGAR la memoria
        colectiva de TODAS las versiones del mismo audio en la LECTURA, sin
        tocar la escritura (usado por los cues comunitarios, que comparten tabla
        con el sync personal y por eso no se pueden re-key en escritura).

        Si el track no tiene cluster todavia, devuelve solo el propio
        fingerprint (comportamiento identico al de antes de la feature).
        """
        if not fingerprint:
            return []
        keys = {fingerprint}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            # Cluster del fingerprint pedido (por fingerprint o por id). En
            # dos queries y no con un `OR`: ver `_tracks_por_huella_o_id`.
            filas = self._tracks_por_huella_o_id(
                c, 'id, acoustic_id', [fingerprint])
            aid = next((f['acoustic_id'] for f in filas if f['acoustic_id']),
                       None)
            if aid:
                c.execute(
                    'SELECT fingerprint, id FROM tracks WHERE acoustic_id = ?',
                    (aid,),
                )
                for r in c.fetchall():
                    if r['fingerprint']:
                        keys.add(r['fingerprint'])
                    if r['id']:
                        keys.add(r['id'])
        finally:
            conn.close()
        return list(keys)

    # Lo que la memoria colectiva guarda con la clave del CLUSTER
    # (`canonical_community_key`): notas, valoraciones, rejilla corregida,
    # votos de cambios a mano y quién lo analizó. `track_popularity` también,
    # pero es un contador y se suma aparte. Los cues comunitarios NO: van por
    # huella y se leen juntando el cluster (`fingerprints_in_cluster`); y lo
    # importado tampoco, que va por huella EXACTA a propósito.
    _MEMORIA_POR_CLUSTER = (
        'community_notes', 'track_ratings', 'beat_grid_corrections',
        'community_overrides', 'corrections', 'track_analyzers',
    )

    def _mudar_memoria_al_cluster(self, c, viejas, aid) -> int:
        """Muda a la clave del cluster [aid] lo que se guardó bajo [viejas]
        (la huella o el id de un tema) antes de que ese tema tuviera cluster.

        La clave de la memoria colectiva se decide al ESCRIBIR y al LEER con
        `canonical_community_key`: el cluster si el tema lo tiene, y si no, su
        huella. Así que en cuanto un tema recibe su huella acústica (backfill,
        o la cura del cache-hit) la clave CAMBIA, y todo lo escrito antes
        —notas, valoraciones, votos— se queda debajo de la vieja, donde ya no
        lo lee nadie: ni el que lo escribió ni el que tiene otro fichero del
        mismo tema. Medido el 2026-09-26: una nota escrita antes del backfill
        desaparecía después, también para su autor.

        Un choque (el mismo aparato ya tiene fila bajo el cluster) se queda
        donde estaba (`UPDATE OR IGNORE`): la de debajo del cluster es la más
        nueva. No hace commit. Devuelve cuántas filas se mudaron.
        """
        viejas = sorted({k for k in viejas if k and k != aid})
        if not aid or not viejas:
            return 0
        ph = ','.join('?' * len(viejas))
        movidas = 0
        for tabla in self._MEMORIA_POR_CLUSTER:
            try:
                c.execute(
                    f'UPDATE OR IGNORE {tabla} SET fingerprint = ? '
                    f'WHERE fingerprint IN ({ph})', [aid, *viejas])
                movidas += max(c.rowcount, 0)
            except sqlite3.OperationalError:
                continue  # tabla ausente en una BD vieja

        # La popularidad es un contador por clave: se SUMA a la del cluster.
        c.execute(
            'SELECT COALESCE(SUM(analysis_count), 0) AS n, MAX(last_analyzed) AS l, '
            f'COUNT(*) AS filas FROM track_popularity WHERE fingerprint IN ({ph})',
            viejas)
        pop = c.fetchone()
        if pop and pop['filas']:
            c.execute(
                'INSERT INTO track_popularity (fingerprint, analysis_count, last_analyzed) '
                'VALUES (?, ?, ?) ON CONFLICT(fingerprint) DO UPDATE SET '
                'analysis_count = analysis_count + excluded.analysis_count, '
                'last_analyzed = MAX(COALESCE(last_analyzed, \'\'), '
                'COALESCE(excluded.last_analyzed, \'\'))',
                (aid, pop['n'], pop['l']))
            c.execute(f'DELETE FROM track_popularity WHERE fingerprint IN ({ph})',
                      viejas)
            movidas += pop['filas']

        if movidas:
            # Lo que se deriva de lo mudado, recontado sobre el cluster.
            c.execute('SELECT COUNT(*) FROM track_analyzers WHERE fingerprint = ?',
                      (aid,))
            djs = max(1, int((c.fetchone() or [0])[0] or 0))
            media, cuantas = self._media_por_cuenta(c, aid)
            c.execute(
                'UPDATE track_popularity SET dj_count = ?, avg_rating = ?, '
                'total_ratings = ? WHERE fingerprint = ?',
                (djs, media, cuantas, aid))
        return movidas

    def realinear_memoria_colectiva(self) -> int:
        """Muda al cluster lo que se quedó huérfano ANTES de que existiera
        `_mudar_memoria_al_cluster`: todo lo escrito bajo la huella de un tema
        que después recibió cluster. Idempotente y barato (recorre las tablas
        de la memoria, que son pequeñas, no `tracks`). Va al arrancar.
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            por_cluster: Dict[str, set] = {}
            for tabla in (*self._MEMORIA_POR_CLUSTER, 'track_popularity'):
                for col in ('fingerprint', 'id'):
                    try:
                        c.execute(
                            f'SELECT DISTINCT m.fingerprint AS k, t.acoustic_id AS aid '
                            f'FROM {tabla} m JOIN tracks t ON t.{col} = m.fingerprint '
                            'WHERE t.acoustic_id IS NOT NULL '
                            'AND t.acoustic_id != m.fingerprint')
                    except sqlite3.OperationalError:
                        continue
                    for r in c.fetchall():
                        por_cluster.setdefault(r['aid'], set()).add(r['k'])
            movidas = 0
            for aid, viejas in por_cluster.items():
                movidas += self._mudar_memoria_al_cluster(c, viejas, aid)
            conn.commit()
            return movidas
        finally:
            conn.close()

    def aplanar_analisis_anidados(self, lote: int = 200) -> int:
        """Deshace el `analysis_json` anidado de las filas que se volvieron a
        guardar antes del 2026-10-13 (ver `analisis_sin_anidar`). Devuelve
        cuántas filas arregló. Idempotente: una fila plana no se toca.

        Solo cambia `analysis_json`: ni la fecha, ni la huella, ni las columnas.
        Primero junta los ids (un recorrido que lee el JSON de la tabla, una
        vez por arranque) y luego arregla de `lote` en `lote`, fila a fila, sin
        tener la tabla entera en memoria (ver «Los endpoints admin recorren la
        biblioteca ENTERA» en CLAUDE.md).
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT id FROM tracks "
                "WHERE instr(COALESCE(analysis_json, ''), '\"analysis_json\"') > 0")
            ids = [r[0] for r in c.fetchall()]
            arregladas = 0
            for i, track_id in enumerate(ids, 1):
                fila = c.execute(
                    'SELECT analysis_json FROM tracks WHERE id = ?',
                    (track_id,)).fetchone()
                if not fila or not fila[0]:
                    continue
                try:
                    datos = json.loads(fila[0])
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(datos, dict) or 'analysis_json' not in datos:
                    continue
                c.execute(
                    'UPDATE tracks SET analysis_json = ? WHERE id = ?',
                    (json.dumps(analisis_sin_anidar(datos)), track_id))
                arregladas += 1
                if i % lote == 0:
                    conn.commit()
            conn.commit()
            return arregladas
        finally:
            conn.close()

    def rellenar_el_anio(self, lote: int = 500) -> int:
        """Pone `tracks.year` a las filas de antes de la columna (2026-12-04),
        con el año de su `analysis_json` ('' si no lo lleva: así no se vuelve a
        mirar). Devuelve cuántas tocó. Idempotente y por trozos de `lote`
        filas por `rowid`, con un commit por trozo: nunca la tabla entera en
        memoria ni un cerrojo largo. Solo cambia esa columna."""
        conn = self._open_conn()
        try:
            hechas, desde = 0, 0
            while True:
                filas = conn.execute(
                    "SELECT rowid, analysis_json FROM tracks "
                    "WHERE rowid > ? AND year IS NULL ORDER BY rowid LIMIT ?",
                    (desde, lote)).fetchall()
                if not filas:
                    return hechas
                cambios = []
                for rowid, datos in filas:
                    try:
                        d = json.loads(datos or '{}')
                    except (TypeError, ValueError):
                        d = {}
                    cambios.append((_anio_del_analisis(d if isinstance(d, dict) else {}),
                                    rowid))
                conn.executemany('UPDATE tracks SET year = ? WHERE rowid = ?', cambios)
                conn.commit()
                hechas += len(cambios)
                desde = filas[-1][0]
        finally:
            conn.close()

    def lo_de_este_aparato(self, device_id: str) -> Dict[str, list]:
        """Lo que [device_id] dejó para la comunidad en esta BD —valoraciones,
        notas, votos de cambios a mano y rejillas corregidas—, cada cosa con la
        huella de su fichero (ver `/community/de-este-aparato`)."""
        if not device_id:
            return {'ratings': [], 'notes': [], 'overrides': [], 'rejillas': []}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            huellas: Dict[str, Optional[str]] = {}

            def huella(clave):
                if clave not in huellas:
                    fila = None
                    for col in ('fingerprint', 'id', 'acoustic_id'):
                        c.execute(
                            f'SELECT fingerprint FROM tracks WHERE {col} = ? '
                            'AND fingerprint IS NOT NULL LIMIT 1', (clave,))
                        fila = c.fetchone()
                        if fila:
                            break
                    huellas[clave] = fila['fingerprint'] if fila else clave
                return huellas[clave]

            c.execute('SELECT fingerprint, rating FROM track_ratings '
                      'WHERE device_id = ? AND rating > 0', (device_id,))
            ratings = [{'fingerprint': r['fingerprint'], 'rating': r['rating']}
                       for r in c.fetchall()]
            c.execute('SELECT fingerprint, note_text, note_type, display_name '
                      'FROM community_notes WHERE device_id = ?', (device_id,))
            notes = [dict(r) for r in c.fetchall()]
            # Los votos a mano cuentan para la regla de los tres, y las
            # rejillas corregidas también: sin mudarlos, lo que este DJ corrigió
            # con el motor local no contaría nunca.
            c.execute('SELECT fingerprint, field, value FROM community_overrides '
                      'WHERE device_id = ?', (device_id,))
            overrides = [dict(r) for r in c.fetchall()]
            c.execute('SELECT fingerprint, bpm_adjust, beat_offset, original_bpm '
                      'FROM beat_grid_corrections WHERE device_id = ?', (device_id,))
            rejillas = [dict(r) for r in c.fetchall()]
            for fila in (*ratings, *notes, *overrides, *rejillas):
                fila['fingerprint'] = huella(fila['fingerprint'])
            return {'ratings': ratings, 'notes': notes, 'overrides': overrides,
                    'rejillas': rejillas}
        finally:
            conn.close()

    def get_return_rates(self) -> dict:
        """RETENCION "ROLLING": de los que instalaron, cuantos VOLVIERON ALGUNA
        VEZ dentro de los N primeros dias.

        Complementa (no sustituye) a get_retention_cohorts, que usa el criterio
        App Store: "abrio EXACTAMENTE el dia N". Ese criterio es correcto para
        comparar con benchmarks de la industria, pero SUBESTIMA brutalmente con
        muestras pequeñas: un DJ que volvio los dias 3, 5 y 9 cuenta como
        PERDIDO en D7. Con 41 devices en cohorte, la diferencia entre "nadie
        vuelve" y "vuelven pero no justo el septimo dia" cambia una decision de
        producto (activar o posponer el paywall).

        Aqui se cuenta actividad en CUALQUIER dia posterior a D0 y hasta D0+N:
          - install_day (D0) = primer `app_opened` del device.
          - "volvio" = tiene `app_opened` O `session_start` en (D0, D0+N].
          - Solo cohorts con edad suficiente (>= N dias), igual que el otro.

        Devuelve {'d1':{...}, 'd7':{...}, 'd28':{...}} con cohort/returned/rate.
        Best-effort: {} si la tabla no existe."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            out = {}
            # Ventanas LARGAS ademas de las cortas: DJ Analyzer es una
            # herramienta de PREPARACION, no una app de uso diario. El usuario
            # importa su biblioteca en rafagas (compra temas, prepara un bolo,
            # vacaciones) y entre medias la tiene instalada sin abrirla. Medir
            # solo a 1/7/28 dias con criterio de app social pinta como fracaso
            # lo que es el patron NORMAL de una herramienta profesional.
            for label, n in (('d1', 1), ('d7', 7), ('d28', 28),
                             ('d60', 60), ('d90', 90)):
                c.execute(
                    """
                    WITH firsts AS (
                        -- D0 desde `device_first_seen`, NO desde `events`.
                        -- `events` se purga a los 90 dias, y derivar el D0 de
                        -- ahi reescribia la fecha de alta de todo usuario
                        -- veterano: pasaba a figurar como recien instalado, y
                        -- como sigue activo contaba como retenido. La purga
                        -- INFLABA la retencion. Esta tabla no se purga.
                        SELECT device_id, first_day AS d0
                        FROM device_first_seen
                        WHERE device_id IS NOT NULL
                        UNION
                        -- Respaldo para dispositivos que tienen eventos pero
                        -- todavia no fila en `device_first_seen`: datos
                        -- anteriores a que la tabla existiera. Es el D0 malo
                        -- (lo que la purga haya dejado), pero perderlos del
                        -- todo seria peor. Se vacia solo segun `log_event` va
                        -- sellando.
                        SELECT device_id, MIN(day)
                        FROM events
                        WHERE event_name = 'app_opened' AND device_id IS NOT NULL
                          AND device_id NOT IN (SELECT device_id FROM device_first_seen)
                        GROUP BY device_id
                    )
                    SELECT
                        COUNT(*) AS cohort,
                        COALESCE(SUM(
                            CASE WHEN EXISTS (
                                SELECT 1 FROM events e
                                WHERE e.device_id = f.device_id
                                  AND e.event_name IN ('app_opened', 'session_start')
                                  AND e.day > f.d0
                                  AND e.day <= date(f.d0, ?)
                            ) THEN 1 ELSE 0 END
                        ), 0) AS returned
                    FROM firsts f
                    WHERE f.d0 <= date('now', ?)
                    """,
                    (f'+{n} days', f'-{n} days'),
                )
                row = c.fetchone()
                cohort = int(row['cohort'] or 0) if row else 0
                returned = int(row['returned'] or 0) if row else 0
                rate = round(100.0 * returned / cohort, 1) if cohort else 0.0
                out[label] = {
                    'cohort': cohort,
                    'returned': returned,
                    'rate': rate,
                }
            return out
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def get_return_rates_recientes(self, *, hoy=None) -> dict:
        """RETENCION ROLLING de las cohortes RECIENTES, por plataforma.

        La de `get_return_rates` mezcla TODA la historia, y eso tiene un sesgo
        que la hace bajar sola: el D0 sale de `device_first_seen`, que no se
        purga, pero el «volvio» sale de `events`, que se purga a los 90 dias.
        Un veterano que volvio a los tres dias de instalar deja de contar como
        retenido en cuanto esos eventos caducan, y sigue en el denominador.
        Cada dia caen mas, asi que la serie de `retention.csv` baja aunque el
        producto no cambie (lectura 61: D7 21,1 -> 17,5 en 19 dias, con ~220
        aparatos nuevos en la cohorte y la cuenta de retenidos clavada).

        Aqui, para cada DN, los 30 dias de altas que ya han tenido N dias
        enteros (`embudo.ventana`): D1 = altas de hace 2 a 31 dias, D7 = de 8
        a 37 (la MISMA cohorte que el embudo, asi que su D7 es la «vuelta en
        7 dias» del embudo) y D28 = de 29 a 58. Todo dentro de la purga.
        Sin aparatos de prueba ni reidentificados, y cada aparato en el grupo
        de la plataforma de su alta (`embudo.grupo_de`).

        Devuelve {'ventana_dias', 'total': {d1,d7,d28}, 'por_grupo':
        {movil, escritorio, sin}, 'por_plataforma': {ios, android, ...},
        'd7_por_semana': [{'semana', 'cohort', 'returned', 'rate'}]}.
        Best-effort: {} si las tablas no existen."""
        import embudo as _embudo
        from datetime import date as _date
        if hoy is None:
            hoy = datetime.now(timezone.utc).date()
        elif isinstance(hoy, str):
            hoy = _date.fromisoformat(hoy)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            marcados = _embudo.excluir_marcados(
                _embudo._columnas(conn, 'device_first_seen'), 'f')

            def _tasa(d):
                d['rate'] = (round(100.0 * d['returned'] / d['cohort'], 1)
                             if d['cohort'] else 0.0)
                return d

            def _filas(desde, hasta, n):
                # Un aparato por fila: su plataforma y si volvio en (D0, D0+N].
                return c.execute(
                    """
                    SELECT LOWER(COALESCE(f.first_platform, '')) AS plat,
                           EXISTS (
                               SELECT 1 FROM events e
                               WHERE e.device_id = f.device_id
                                 AND e.event_name IN ('app_opened', 'session_start')
                                 AND substr(e.timestamp, 1, 10) > f.first_day
                                 AND substr(e.timestamp, 1, 10) <= date(f.first_day, ?)
                           ) AS volvio,
                           f.first_day AS d0
                    FROM device_first_seen f
                    WHERE f.device_id IS NOT NULL
                      AND f.first_day >= ? AND f.first_day <= ?""" + marcados,
                    (f'+{n} days', desde, hasta)).fetchall()

            total, por_plat, por_grupo = {}, {}, {}
            for label, n in (('d1', 1), ('d7', 7), ('d28', 28)):
                desde, hasta = _embudo.ventana(hoy, n)
                total[label] = {'cohort': 0, 'returned': 0}
                for row in _filas(desde, hasta, n):
                    plat = row['plat'] or 'sin'
                    grupo = _embudo.grupo_de(row['plat']) or 'sin'
                    for d in (total[label],
                              por_plat.setdefault(plat, {}).setdefault(
                                  label, {'cohort': 0, 'returned': 0}),
                              por_grupo.setdefault(grupo, {}).setdefault(
                                  label, {'cohort': 0, 'returned': 0})):
                        d['cohort'] += 1
                        d['returned'] += 1 if row['volvio'] else 0
            for medidas in list(por_plat.values()) + list(por_grupo.values()):
                for d in medidas.values():
                    _tasa(d)
            for d in total.values():
                _tasa(d)

            # El D7 por semana de alta (lunes): la tendencia sin mezclar
            # cohortes. Las semanas de los ultimos ~3 meses con D0+7 ya pasado.
            hasta7 = (hoy - timedelta(days=8)).isoformat()
            desde7 = (hoy - timedelta(days=89)).isoformat()
            semanas_d = {}
            for row in _filas(desde7, hasta7, 7):
                d0 = _date.fromisoformat(row['d0'])
                lunes = (d0 - timedelta(days=d0.weekday())).isoformat()
                s = semanas_d.setdefault(lunes, {'semana': lunes,
                                                 'cohort': 0, 'returned': 0})
                s['cohort'] += 1
                s['returned'] += 1 if row['volvio'] else 0
            semanas = [_tasa(semanas_d[k]) for k in sorted(semanas_d)]
            return {
                'ventana_dias': _embudo.VENTANA_DE_ALTAS,
                'total': total,
                'por_grupo': por_grupo,
                'por_plataforma': por_plat,
                'd7_por_semana': semanas,
            }
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def get_tool_usage_metrics(self) -> dict:
        """METRICAS DE HERRAMIENTA (no de app social).

        DJ Analyzer se usa a RAFAGAS: importas tu biblioteca, y hasta que no
        compras temas / preparas un bolo / tienes un rato libre no vuelves. La
        app sigue instalada. Medir eso con D1/D7 (criterio de app de uso
        diario) pinta como fracaso el patron NORMAL de una herramienta
        profesional — el mismo que tendria Photoshop.

        Devuelve:
          - `ever_returned`: de los que instalaron hace >=`grace` dias, cuantos
            volvieron ALGUNA VEZ despues del dia 0. Sin ventana. Es la pregunta
            honesta: "¿se quedo o desinstalo y adios?".
          - `active_last_30d`: devices con actividad en los ultimos 30 dias.
            Aunque abran una vez al mes, son usuarios VIVOS.
          - `deep_users`: devices que llegaron a IMPORTAR musica (el momento en
            que la herramienta empieza a servir para algo). Un usuario que
            importo 3.000 tracks y vuelve cada dos meses vale mas que diez que
            abrieron y se fueron.
          - `median_days_between_visits`: cada cuanto vuelve la gente que
            vuelve. Si sale ~30, el producto es mensual y las metricas diarias
            sobran.

        Best-effort: {} si la tabla no existe."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            out = {}
            # Margen para no contar como "no volvio" a quien instalo ayer.
            grace = 3

            c.execute(
                """
                WITH firsts AS (
                    -- Ver la nota de get_return_rates: el D0 sale de
                    -- `device_first_seen`, que no se purga.
                    SELECT device_id, first_day AS d0
                    FROM device_first_seen
                    WHERE device_id IS NOT NULL
                    UNION
                    -- Ver la nota de get_return_rates.
                    SELECT device_id, MIN(day)
                    FROM events
                    WHERE event_name = 'app_opened' AND device_id IS NOT NULL
                      AND device_id NOT IN (SELECT device_id FROM device_first_seen)
                    GROUP BY device_id
                )
                SELECT
                    COUNT(*) AS cohort,
                    COALESCE(SUM(
                        CASE WHEN EXISTS (
                            SELECT 1 FROM events e
                            WHERE e.device_id = f.device_id
                              AND e.event_name IN ('app_opened', 'session_start')
                              AND e.day > f.d0
                        ) THEN 1 ELSE 0 END
                    ), 0) AS returned
                FROM firsts f
                WHERE f.d0 <= date('now', ?)
                """,
                (f'-{grace} days',),
            )
            row = c.fetchone()
            cohort = int(row['cohort'] or 0) if row else 0
            returned = int(row['returned'] or 0) if row else 0
            out['ever_returned'] = {
                'cohort': cohort,
                'returned': returned,
                'rate': round(100.0 * returned / cohort, 1) if cohort else 0.0,
            }

            c.execute(
                "SELECT COUNT(DISTINCT device_id) AS n FROM events "
                "WHERE device_id IS NOT NULL AND day >= date('now','-30 days')"
            )
            row = c.fetchone()
            out['active_last_30d'] = int(row['n'] or 0) if row else 0

            c.execute(
                "SELECT COUNT(DISTINCT device_id) AS n FROM events "
                "WHERE device_id IS NOT NULL AND event_name = 'import_completed'"
            )
            row = c.fetchone()
            out['deep_users'] = int(row['n'] or 0) if row else 0

            # Mediana del hueco entre dias activos consecutivos (solo de quien
            # tiene 2+ dias activos: los de un solo dia no tienen "hueco").
            c.execute(
                """
                WITH days AS (
                    SELECT DISTINCT device_id, day
                    FROM events
                    WHERE device_id IS NOT NULL
                      AND event_name IN ('app_opened', 'session_start')
                ),
                gaps AS (
                    SELECT julianday(day) - julianday(
                        LAG(day) OVER (PARTITION BY device_id ORDER BY day)
                    ) AS gap
                    FROM days
                )
                SELECT gap FROM gaps WHERE gap IS NOT NULL ORDER BY gap
                """
            )
            gaps = [r['gap'] for r in c.fetchall() if r['gap'] is not None]
            if gaps:
                mid = len(gaps) // 2
                median = (gaps[mid] if len(gaps) % 2
                          else (gaps[mid - 1] + gaps[mid]) / 2.0)
                out['median_days_between_visits'] = round(float(median), 1)
            else:
                out['median_days_between_visits'] = None

            return out
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def get_library_investment(self) -> dict:
        """INVERSION DEL USUARIO = coste de cambio = mejor predictor de si
        pagaria.

        En una herramienta, la gente no vuelve por enganche: vuelve porque SU
        TRABAJO esta dentro. Un DJ con 3.000 tracks analizados tiene un coste
        de cambio altisimo (rehacerlo en otra app son horas) y es candidato
        natural a pagar aunque abra una vez al mes. Diez que abrieron y se
        fueron no valen nada. Esta metrica separa a unos de otros.

        Suma los tracks de los eventos `import_completed` por device: los que
        ENTRARON (`embudo.temas_que_entraron`, la misma regla del embudo).

        Devuelve devices_with_imports, total_tracks, median/max por device y
        `buckets` (cuantos superan 100 / 500 / 1000 tracks). Best-effort: {}
        si la tabla no existe."""
        import embudo as _embudo
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'import_completed' AND device_id IS NOT NULL"
            )
            per_device = {}
            for row in c.fetchall():
                n = 0
                raw = row['props']
                if raw:
                    try:
                        n = _embudo.temas_que_entraron(json.loads(raw))
                    except (ValueError, TypeError, AttributeError):
                        n = 0
                if n > 0:
                    per_device[row['device_id']] = \
                        per_device.get(row['device_id'], 0) + n

            counts = sorted(per_device.values())
            if not counts:
                return {
                    'devices_with_imports': 0,
                    'total_tracks': 0,
                    'median_tracks': 0,
                    'max_tracks': 0,
                    'buckets': {'gte_100': 0, 'gte_500': 0, 'gte_1000': 0},
                }
            mid = len(counts) // 2
            median = (counts[mid] if len(counts) % 2
                      else (counts[mid - 1] + counts[mid]) / 2.0)
            return {
                'devices_with_imports': len(counts),
                'total_tracks': sum(counts),
                'median_tracks': round(float(median), 1),
                'max_tracks': counts[-1],
                'buckets': {
                    'gte_100': sum(1 for n in counts if n >= 100),
                    'gte_500': sum(1 for n in counts if n >= 500),
                    'gte_1000': sum(1 for n in counts if n >= 1000),
                },
            }
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def get_community_updates_for_library(self, fingerprints, since=None,
                                          exclude_device_id=None,
                                          max_examples=5):
        """MEMORIA COLECTIVA — que gano MI biblioteca desde `since`.

        Dada la lista de fingerprints del usuario, cuenta cuantos de SUS tracks
        recibieron aportaciones de OTROS DJs (cues, beat-grid, correcciones,
        notas, ratings) despues de `since`. Es el gancho de retencion: da un
        motivo real para volver a abrir la app ("12 temas tuyos mejoraron"), y
        es el diferenciador frente a Rekordbox (alli el trabajo de otro DJ no
        te llega nunca).

        `exclude_device_id`: NO contar lo que aporto el propio usuario — si no,
        el aviso diria "tu biblioteca mejoro" por sus propios cues, que es
        mentira y quema la confianza en el mensaje.

        Claves de lectura: cada fingerprint se busca bajo (a) su clave de
        CLUSTER acustico (donde se re-key-ean correcciones/beat-grid/notas/
        ratings) y (b) todos los fingerprints del cluster (los cues NO se
        re-key-ean en escritura porque comparten tabla con el sync personal).
        Asi el conteo ve el mismo audio en otro codec/tag, igual que el resto
        de lecturas community.

        Devuelve {'tracks_updated', 'by_type', 'examples'}; best-effort ({} si
        falta alguna tabla). `since` ISO-8601; None = sin filtro temporal."""
        fps = [f for f in (fingerprints or []) if f]
        if not fps:
            return {'tracks_updated': 0, 'by_type': {}, 'examples': []}

        # (1) clave de cluster por fingerprint (fallback: el propio fp).
        canon = self.canonical_community_keys(fps)

        # (2) lookup_key -> fingerprint MIO al que pertenece. Incluye el propio
        # fp, su clave de cluster y todos los hermanos del cluster.
        owner = {}
        for f in fps:
            owner.setdefault(f, f)
            owner.setdefault(canon.get(f, f), f)

        conn = self._open_conn()
        try:
            c = conn.cursor()
            aids = {v for k, v in canon.items() if v != k}
            if aids:
                ph = ','.join('?' * len(aids))
                c.execute(
                    f'SELECT fingerprint, id, acoustic_id FROM tracks '
                    f'WHERE acoustic_id IN ({ph})',
                    list(aids),
                )
                # aid -> mi fp (el primero que lo reclame; un cluster solo puede
                # corresponder a un track mio a efectos de conteo).
                aid_owner = {}
                for f in fps:
                    a = canon.get(f)
                    if a and a != f:
                        aid_owner.setdefault(a, f)
                for row in c.fetchall():
                    mine = aid_owner.get(row['acoustic_id'])
                    if not mine:
                        continue
                    if row['fingerprint']:
                        owner.setdefault(row['fingerprint'], mine)
                    if row['id']:
                        owner.setdefault(row['id'], mine)

            keys = list(owner.keys())
            if not keys:
                return {'tracks_updated': 0, 'by_type': {}, 'examples': []}
            ph = ','.join('?' * len(keys))

            # (3) una consulta por tabla. Cada una aporta (fingerprint, tipo).
            #     `since` y `exclude_device_id` se aplican como filtros extra.
            sources = [
                ('cues', 'community_cues', 'fingerprint', 'created_at', 'device_id'),
                ('beat_grid', 'beat_grid_corrections', 'fingerprint', 'created_at', 'device_id'),
                ('notes', 'community_notes', 'fingerprint', 'created_at', 'device_id'),
                ('ratings', 'track_ratings', 'fingerprint', 'rated_at', 'device_id'),
                ('corrections', 'corrections', 'fingerprint', 'corrected_at', None),
            ]
            by_type = {}
            touched = set()
            for label, table, fp_col, ts_col, dev_col in sources:
                sql = (f'SELECT DISTINCT {fp_col} AS fp FROM {table} '
                       f'WHERE {fp_col} IN ({ph})')
                params = list(keys)
                if since:
                    sql += f' AND {ts_col} > ?'
                    params.append(since)
                if exclude_device_id and dev_col:
                    sql += f' AND ({dev_col} IS NULL OR {dev_col} != ?)'
                    params.append(exclude_device_id)
                try:
                    c.execute(sql, params)
                except sqlite3.OperationalError:
                    continue  # tabla/columna ausente en BDs viejas: se salta
                hits = {owner[r['fp']] for r in c.fetchall() if r['fp'] in owner}
                if hits:
                    by_type[label] = len(hits)
                    touched |= hits

            # (4) ejemplos legibles (artist - title) para el mensaje de la UI.
            examples = []
            if touched:
                sample = list(touched)[:max_examples]
                try:
                    seen = set()
                    for row in self._tracks_por_huella_o_id(
                            c, 'fingerprint, id, artist, title', sample):
                        key = row['fingerprint'] or row['id']
                        if key in seen:
                            continue
                        seen.add(key)
                        examples.append({
                            'fingerprint': key,
                            'artist': row['artist'] or '',
                            'title': row['title'] or '',
                        })
                except sqlite3.OperationalError:
                    pass

            return {
                'tracks_updated': len(touched),
                'by_type': by_type,
                'examples': examples,
            }
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def cluster_identities(self, acoustic_id):
        """(artist, title) de las copias del cluster que tienen AMBOS campos no
        vacios, mas reciente primero. Sirve para HEREDAR una identidad limpia de
        otra version del mismo audio (rekordbox / AudD previo de otro usuario) y
        AHORRAR la llamada a AudD. El llamador filtra las 'basura'
        (is_garbage_metadata vive en audd_helper, no aqui). Lista vacia si el
        cluster no existe o ninguna copia tiene artist+title."""
        if not acoustic_id:
            return []
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT artist, title FROM tracks WHERE acoustic_id = ? "
                "AND artist IS NOT NULL AND TRIM(artist) != '' "
                "AND title IS NOT NULL AND TRIM(title) != '' "
                "ORDER BY analyzed_at DESC",
                (acoustic_id,),
            )
            return [(r['artist'], r['title']) for r in c.fetchall()]
        finally:
            conn.close()

    def best_cluster_analysis(self, acoustic_id):
        """MEJOR metadata (por campo) entre TODAS las versiones del mismo
        cluster acustico, eligiendo el valor de la fuente MAS FIABLE
        (analysis_ranking). Permite que una copia de fuente dudosa ('analysis')
        adopte automaticamente el BPM/key/genero de una version comprada
        (beatport) o de rekordbox/traktor de OTRO usuario del mismo audio.

        Devuelve un dict con los campos que tienen un valor fiable en el cluster
        (bpm/bpm_source, key/camelot/key_source, genre/genre_source) o None si el
        cluster no aporta nada. NO escribe nada — es de solo lectura; el llamador
        decide si adopta cada campo comparando prioridades.
        """
        if not acoustic_id:
            return None
        from analysis_ranking import get_source_priority

        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT fingerprint, bpm, key, camelot, genre, analysis_json '
                'FROM tracks WHERE acoustic_id = ?',
                (acoustic_id,),
            )
            rows = c.fetchall()
        finally:
            conn.close()
        if not rows:
            return None
        # Lo que los programas de DJ dicen de CUALQUIER versión de este sonido.
        # Hasta el 2026-09-26 no llegaba nada de esto al servidor, así que el
        # ranking de abajo nunca veía un `rekordbox`.
        importado = self.lo_importado_de([r['fingerprint'] for r in rows])

        best = {}
        best_prio = {'bpm': -1, 'key': -1, 'genre': -1}
        for row in rows:
            aj = {}
            if row['analysis_json']:
                try:
                    aj = json.loads(row['analysis_json'])
                except (json.JSONDecodeError, TypeError):
                    aj = {}
            # BPM (la fuente vive en analysis_json.bpm_source).
            bpm = row['bpm']
            if bpm and bpm > 0:
                p = get_source_priority(aj.get('bpm_source'))
                if p > best_prio['bpm']:
                    best_prio['bpm'] = p
                    best['bpm'] = bpm
                    best['bpm_source'] = aj.get('bpm_source')
            # KEY + Camelot (van juntos; fuente = key_source).
            key = row['key']
            if key:
                p = get_source_priority(aj.get('key_source'))
                if p > best_prio['key']:
                    best_prio['key'] = p
                    best['key'] = key
                    best['camelot'] = row['camelot']
                    best['key_source'] = aj.get('key_source')
            # GENRE (fuente = genre_source). Ignora vacios / 'Unknown'.
            genre = row['genre']
            if genre and genre not in ('', 'Unknown'):
                p = get_source_priority(aj.get('genre_source'))
                if p > best_prio['genre']:
                    best_prio['genre'] = p
                    best['genre'] = genre
                    best['genre_source'] = aj.get('genre_source')

        for campo, extras in (('bpm', ()), ('key', ('camelot',))):
            fuente = importado.get(f'{campo}_source')
            p = get_source_priority(fuente)
            if fuente and p > best_prio[campo]:
                best_prio[campo] = p
                best[campo] = importado[campo]
                best[f'{campo}_source'] = fuente
                for e in extras:
                    if importado.get(e):
                        best[e] = importado[e]

        best['_priorities'] = best_prio
        return best if (len(best) > 1) else None

    def save_track(self, track_data):
        conn = self._open_conn()
        try:
            c = conn.cursor()

            # `chromaprint` es un blob tecnico (base64 de varios KB) cuyo sitio es
            # su columna dedicada; fuera del analysis_json para no duplicarlo ni
            # engordar lo que se envia al cliente ni el AnalysisResult del cache-hit.
            # Y una fila leida de la BD trae su `analysis_json`: se deshace en
            # vez de meterlo dentro del nuevo (ver `analisis_sin_anidar`).
            analysis_json_data = analisis_sin_anidar(track_data)

            c.execute('''
                INSERT OR REPLACE INTO tracks
                (id, filename, artist, title, duration, bpm, key, camelot,
                 energy_dj, genre, track_type, analysis_json, analyzed_at,
                 fingerprint, chromaprint, acoustic_id, engine_source,
                 analysis_version, isrc, platform, year)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                track_data['id'],
                track_data['filename'],
                track_data.get('artist'),
                track_data.get('title'),
                track_data['duration'],
                track_data['bpm'],
                track_data.get('key'),
                track_data.get('camelot'),
                track_data['energy_dj'],
                track_data['genre'],
                track_data['track_type'],
                json.dumps(analysis_json_data),
                # La fecha del ANALISIS, no la de la ultima escritura.
                #
                # Esto es un INSERT OR REPLACE y no todos los callers vienen de
                # analizar: el cache-hit por huella de /analyze re-guarda la
                # fila que ya existe solo para refrescar el `filename`. Con
                # `datetime.now()` a pelo, un track analizado en 2024 pasaba a
                # figurar como analizado HOY cada vez que alguien volvia a
                # subir ese fichero.
                #
                # No es cosmetico: `acoustic_gap_breakdown` reparte el hueco de
                # huella por antiguedad, y `newest_without` es EL numero que
                # decide si el hueco es legado (backfill) o una via abierta
                # (taparla). Al bombear las fechas, las filas viejas sin huella
                # aparecian en `last_7d` y las dos causas —que piden arreglos
                # opuestos— quedaban indistinguibles.
                #
                # Un analisis nuevo no trae `analyzed_at` (no esta en
                # AnalysisResult), asi que cae a `now` como siempre.
                track_data.get('analyzed_at') or datetime.now().isoformat(),
                track_data.get('fingerprint'),
                track_data.get('chromaprint'),
                track_data.get('acoustic_id'),
                track_data.get('engine_source'),
                track_data.get('analysis_version'),
                track_data.get('isrc'),
                track_data.get('platform'),
                # Su columna, para ordenar el catálogo por año ('' = no hay).
                _anio_del_analisis(analysis_json_data),
            ))

            # Si el tema llega con cluster, lo que se guardó bajo su huella
            # antes de tenerlo se muda con él (la cura del cache-hit rellena
            # el chromaprint por aquí). Sin nada que mudar son UPDATEs por
            # índice sobre tablas pequeñas.
            if track_data.get('acoustic_id'):
                self._mudar_memoria_al_cluster(
                    c, (track_data['id'], track_data.get('fingerprint')),
                    track_data['acoustic_id'])

            conn.commit()
        finally:
            conn.close()

    def save_correction(self, track_id, field, old_value, new_value, fingerprint=None, device_id=None):
        # Memoria colectiva por SONIDO: agrupar bajo el cluster acustico.
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            c = conn.cursor()

            # Un dispositivo, un voto POR CAMPO. Re-votar sustituye el TUYO.
            #
            # Lo que habia aqui borraba «la correccion mas reciente de este
            # track+campo» sin mirar de quien era, asi que el segundo votante
            # borraba el voto del primero. No era dedup por dispositivo: era
            # ultimo-que-escribe-gana disfrazado. Con dos DJs corrigiendo el
            # mismo tema, el consenso no subia de 1 jamas.
            if device_id and fingerprint:
                c.execute('''
                    DELETE FROM corrections
                    WHERE fingerprint = ? AND field = ? AND device_id = ?
                ''', (fingerprint, field, device_id))

            c.execute('''
                INSERT INTO corrections
                (track_id, field, old_value, new_value, corrected_at,
                 fingerprint, device_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (track_id, field, old_value, new_value,
                  datetime.now().isoformat(), fingerprint, device_id))

            conn.commit()
        finally:
            conn.close()

    def get_consensus(self, fingerprint, field, min_votes=1):
        """
        Obtiene el valor con mas votos para un campo de un track.
        Devuelve (value, vote_count) o (None, 0) si no hay consenso suficiente.
        """
        if not fingerprint:
            return None, 0
        fingerprint = self.canonical_community_key(fingerprint)

        conn = self._open_conn()
        try:
            c = conn.cursor()

            # Un voto por CUENTA, no por aparato ni por marca de tiempo.
            #
            # `DISTINCT track_id || corrected_at` contaba cada correccion como
            # un voto, asi que el mismo aparato pulsando tres veces fabricaba
            # un `consensus_3` — que en `ANALYSIS_SOURCE_PRIORITY` vale 80 y
            # gana al motor local (50) y al id3 (30). Y contando por aparato
            # (2026-08-27 → 2026-09-26) el DJ con escritorio + móvil + tablet
            # valía TRES votos siendo una opinión. La cuenta sale de sync.db
            # (`cuentas_de_votantes`) y se resuelve al LEER, no al escribir:
            # vincular un aparato después de votar tiene que juntar sus votos.
            #
            # `'anon:' || id`: las filas anteriores a la columna tienen
            # `device_id` NULL y cada una sigue valiendo uno, que es lo que
            # valia antes. Sin eso todo el consenso historico caeria a 0 (es la
            # trampa de `COUNT(DISTINCT device_id)`, que ignora los NULL).
            c.execute('''
                SELECT COALESCE(device_id, 'anon:' || id) AS votante,
                       corrected_at, new_value
                FROM corrections
                WHERE fingerprint = ? AND field = ?
            ''', (fingerprint, field))
            filas = [(r['votante'], r['corrected_at'], r['new_value'])
                     for r in c.fetchall()]
        finally:
            conn.close()

        cuentas = self.cuentas_de_votantes(v for v, _, _ in filas)
        reparto = _reparto(_un_voto_por_cuenta(filas, cuentas))
        if not reparto:
            return None, 0
        valor, votos = next(iter(reparto.items()))
        if votos >= min_votes:
            return valor, votos
        return None, 0

    def get_collective_genre(self, fingerprint):
        """Legacy: usa get_consensus con minimo 3 votos."""
        value, count = self.get_consensus(fingerprint, 'genre', min_votes=3)
        return value

    def get_all_consensus(self, fingerprint):
        """
        Obtiene consenso para todos los campos de un track.
        Devuelve dict con {field: (value, vote_count)} para campos con votos.
        """
        if not fingerprint:
            return {}
        fingerprint = self.canonical_community_key(fingerprint)

        conn = self._open_conn()
        try:
            c = conn.cursor()

            # Mismo criterio que `get_consensus`: un voto por CUENTA.
            # Tenerlo distinto en los dos sitios haria que el mismo track diera
            # consensos diferentes segun por donde se preguntara.
            c.execute('''
                SELECT field, COALESCE(device_id, 'anon:' || id) AS votante,
                       corrected_at, new_value
                FROM corrections
                WHERE fingerprint = ?
            ''', (fingerprint,))
            rows = c.fetchall()
        finally:
            conn.close()

        cuentas = self.cuentas_de_votantes(r['votante'] for r in rows)
        por_campo = {}
        for r in rows:
            por_campo.setdefault(r['field'], []).append(
                (r['votante'], r['corrected_at'], r['new_value']))
        result = {}
        for field, filas in por_campo.items():
            reparto = _reparto(_un_voto_por_cuenta(filas, cuentas))
            if reparto:
                result[field] = next(iter(reparto.items()))
        return result

    # ==================== BUSQUEDAS ====================

    def search_by_artist(self, artist: str, limit: int = 50) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('''
                SELECT * FROM tracks
                WHERE artist LIKE ? COLLATE NOCASE
                ORDER BY artist, title
                LIMIT ?
            ''', (f'%{artist}%', limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def search_by_genre(self, genre: str, limit: int = 100) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('''
                SELECT * FROM tracks
                WHERE genre LIKE ? COLLATE NOCASE
                ORDER BY energy_dj DESC, bpm
                LIMIT ?
            ''', (f'%{genre}%', limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def search_by_bpm_range(self, min_bpm: float, max_bpm: float, limit: int = 100) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('''
                SELECT * FROM tracks
                WHERE bpm BETWEEN ? AND ?
                ORDER BY bpm
                LIMIT ?
            ''', (min_bpm, max_bpm, limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def search_by_energy(self, min_energy: int, max_energy: int = 10, limit: int = 100) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('''
                SELECT * FROM tracks
                WHERE energy_dj BETWEEN ? AND ?
                ORDER BY energy_dj DESC, bpm
                LIMIT ?
            ''', (min_energy, max_energy, limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def search_by_key(self, key: str, limit: int = 100) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('''
                SELECT * FROM tracks
                WHERE key = ? COLLATE NOCASE OR camelot = ? COLLATE NOCASE
                ORDER BY bpm, energy_dj
                LIMIT ?
            ''', (key, key, limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def search_compatible_keys(self, camelot: str, limit: int = 50) -> List[Dict]:
        if not camelot or len(camelot) < 2:
            return []

        try:
            number = int(camelot[:-1])
            letter = camelot[-1].upper()
        except (ValueError, IndexError):
            return []

        compatible = [camelot]
        prev_num = 12 if number == 1 else number - 1
        next_num = 1 if number == 12 else number + 1
        compatible.append(f'{prev_num}{letter}')
        compatible.append(f'{next_num}{letter}')
        other_letter = 'B' if letter == 'A' else 'A'
        compatible.append(f'{number}{other_letter}')

        conn = self._open_conn()
        try:
            c = conn.cursor()

            placeholders = ','.join(['?' for _ in compatible])
            c.execute(f'''
                SELECT * FROM tracks
                WHERE camelot IN ({placeholders})
                ORDER BY CASE camelot WHEN ? THEN 0 ELSE 1 END, energy_dj DESC
                LIMIT ?
            ''', (*compatible, camelot, limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def search_by_track_type(self, track_type: str, limit: int = 100) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('''
                SELECT * FROM tracks
                WHERE track_type LIKE ? COLLATE NOCASE
                ORDER BY energy_dj, bpm
                LIMIT ?
            ''', (f'%{track_type}%', limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    # Columnas validas para busquedas - whitelist de seguridad
    _VALID_COLUMNS = frozenset({
        'artist', 'genre', 'bpm', 'energy_dj', 'key', 'camelot', 'track_type',
        'title', 'filename', 'duration', 'fingerprint'
    })

    def search_advanced(self, artist=None, genre=None, min_bpm=None, max_bpm=None,
                       min_energy=None, max_energy=None, key=None, track_type=None, limit=100):
        """Busqueda avanzada con multiples filtros.
        SEGURIDAD: Las condiciones WHERE usan columnas hardcoded (no de user input).
        Los valores siempre van por parametros '?' (nunca interpolados)."""
        conn = self._open_conn()
        try:
            c = conn.cursor()

            conditions = []
            params = []

            if artist:
                conditions.append('artist LIKE ? COLLATE NOCASE')
                params.append(f'%{artist}%')
            if genre:
                conditions.append('genre LIKE ? COLLATE NOCASE')
                params.append(f'%{genre}%')
            if min_bpm is not None:
                conditions.append('bpm >= ?')
                params.append(min_bpm)
            if max_bpm is not None:
                conditions.append('bpm <= ?')
                params.append(max_bpm)
            if min_energy is not None:
                conditions.append('energy_dj >= ?')
                params.append(min_energy)
            if max_energy is not None:
                conditions.append('energy_dj <= ?')
                params.append(max_energy)
            if key:
                conditions.append('(key = ? COLLATE NOCASE OR camelot = ? COLLATE NOCASE)')
                params.extend([key, key])
            if track_type:
                conditions.append('track_type LIKE ? COLLATE NOCASE')
                params.append(f'%{track_type}%')

            where_clause = ' AND '.join(conditions) if conditions else '1=1'

            c.execute(f'''
                SELECT * FROM tracks
                WHERE {where_clause}
                ORDER BY energy_dj DESC, bpm
                LIMIT ?
            ''', (*params, limit))

            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def get_all_tracks(self, limit: int = 1000) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('SELECT * FROM tracks ORDER BY analyzed_at DESC LIMIT ?', (limit,))
            results = c.fetchall()
            return self._rows_to_list(results)
        finally:
            conn.close()

    def get_unique_artists(self) -> List[str]:
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                SELECT DISTINCT artist FROM tracks
                WHERE artist IS NOT NULL AND artist != ''
                ORDER BY artist COLLATE NOCASE
            ''')
            results = [row['artist'] for row in c.fetchall()]
            return results
        finally:
            conn.close()

    def get_unique_genres(self) -> List[str]:
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                SELECT DISTINCT genre FROM tracks
                WHERE genre IS NOT NULL AND genre != ''
                ORDER BY genre COLLATE NOCASE
            ''')
            results = [row['genre'] for row in c.fetchall()]
            return results
        finally:
            conn.close()

    def get_stats(self) -> Dict:
        conn = self._open_conn()
        try:
            c = conn.cursor()

            c.execute('SELECT COUNT(*) AS n FROM tracks')
            total_tracks = c.fetchone()['n']

            c.execute('SELECT COUNT(DISTINCT artist) AS n FROM tracks WHERE artist IS NOT NULL')
            unique_artists = c.fetchone()['n']

            c.execute('SELECT COUNT(DISTINCT genre) AS n FROM tracks WHERE genre IS NOT NULL')
            unique_genres = c.fetchone()['n']

            c.execute('SELECT AVG(bpm) AS v FROM tracks')
            avg_bpm = c.fetchone()['v'] or 0

            c.execute('SELECT AVG(energy_dj) AS v FROM tracks')
            avg_energy = c.fetchone()['v'] or 0

            c.execute('SELECT SUM(duration) AS v FROM tracks')
            total_duration = c.fetchone()['v'] or 0


            return {
                'total_tracks': total_tracks,
                'unique_artists': unique_artists,
                'unique_genres': unique_genres,
                'avg_bpm': round(avg_bpm, 1),
                'avg_energy': round(avg_energy, 1),
                'total_duration_hours': round(total_duration / 3600, 1)
            }
        finally:
            conn.close()

    def save_dj_note(self, track_id: str, note: str, fingerprint: Optional[str] = None):
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                INSERT INTO dj_notes (track_id, fingerprint, note, created_at)
                VALUES (?, ?, ?, ?)
            ''', (track_id, fingerprint, note, datetime.now().isoformat()))
            conn.commit()
        finally:
            conn.close()

    def get_dj_notes(self, track_id: str) -> List[Dict]:
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                SELECT note, created_at FROM dj_notes
                WHERE track_id = ? ORDER BY created_at DESC
            ''', (track_id,))
            results = [{'note': row['note'], 'created_at': row['created_at']} for row in c.fetchall()]
            return results
        finally:
            conn.close()

    def delete_track(self, track_id: str) -> bool:
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('DELETE FROM tracks WHERE id = ?', (track_id,))
            deleted = c.rowcount > 0
            conn.commit()
            return deleted
        finally:
            conn.close()

    def delete_track_by_filename(self, filename: str) -> bool:
        """Elimina un track por su filename para permitir reanalisis completo"""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('DELETE FROM tracks WHERE filename = ?', (filename,))
            deleted = c.rowcount > 0
            conn.commit()
            return deleted
        finally:
            conn.close()

    # ==================== COMMUNITY NOTES ====================

    def save_community_note(self, fingerprint: str, device_id: str,
                            note_text: str, display_name: str = 'DJ',
                            note_type: str = 'general') -> int:
        from datetime import datetime
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                INSERT OR REPLACE INTO community_notes
                (fingerprint, device_id, display_name, note_text, note_type, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (fingerprint, device_id, display_name, note_text, note_type,
                  datetime.utcnow().isoformat()))
            note_id = c.lastrowid
            conn.commit()
            return note_id
        finally:
            conn.close()

    def get_community_notes(self, fingerprint: str) -> List[Dict]:
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                SELECT id, device_id, display_name, note_text, note_type, upvotes, created_at
                FROM community_notes n WHERE fingerprint = ?
                  AND (SELECT COUNT(*) FROM community_note_denuncias d
                       WHERE d.note_id = n.id) < ?
                ORDER BY upvotes DESC, created_at DESC
            ''', (fingerprint, NOTA_OCULTA_CON_DENUNCIAS))
            results = [{
                'id': r['id'],
                'device_id': r['device_id'][:8] + '...',
                'display_name': r['display_name'],
                'note_text': r['note_text'],
                'note_type': r['note_type'],
                'upvotes': r['upvotes'],
                'created_at': r['created_at'],
            } for r in c.fetchall()]
            return results
        finally:
            conn.close()

    def listar_notas_de_la_comunidad(self, limite: int = 100, desde: int = 0) -> Dict:
        """Las notas públicas, la más nueva primero, para MODERAR desde el
        panel (2026-11-12, auditoría S2). Hasta ese día no había ninguna forma
        de verlas todas ni de quitar una: se leían solo tema a tema, y una nota
        la ve cualquiera que tenga ese tema. Lleva el aparato entero: esto solo
        lo sirve una ruta de admin."""
        limite = max(1, min(int(limite), 500))
        desde = max(0, int(desde))
        conn = self._open_conn()
        try:
            c = conn.cursor()
            total = c.execute('SELECT COUNT(*) FROM community_notes').fetchone()[0]
            c.execute('''
                SELECT id, fingerprint, device_id, display_name, note_text,
                       note_type, upvotes, created_at,
                       (SELECT COUNT(*) FROM community_note_denuncias d
                        WHERE d.note_id = n.id) AS denuncias
                FROM community_notes n ORDER BY id DESC LIMIT ? OFFSET ?
            ''', (limite, desde))
            notas = [{
                'id': r['id'],
                'fingerprint': r['fingerprint'],
                'device_id': r['device_id'],
                'display_name': r['display_name'],
                'note_text': r['note_text'],
                'note_type': r['note_type'],
                'upvotes': r['upvotes'],
                'created_at': r['created_at'],
                'denuncias': r['denuncias'],
                'oculta': r['denuncias'] >= NOTA_OCULTA_CON_DENUNCIAS,
            } for r in c.fetchall()]
            return {'total': total, 'notas': notas}
        finally:
            conn.close()

    def borrar_nota_de_la_comunidad(self, note_id: int) -> bool:
        """Quita UNA nota pública y sus votos. Devuelve si existía."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('DELETE FROM community_note_upvotes WHERE note_id = ?',
                      (note_id,))
            c.execute('DELETE FROM community_note_denuncias WHERE note_id = ?',
                      (note_id,))
            c.execute('DELETE FROM community_notes WHERE id = ?', (note_id,))
            borrada = c.rowcount > 0
            conn.commit()
            return borrada
        finally:
            conn.close()

    def denunciar_nota(self, note_id: int, voter: str) -> dict:
        """Apunta la denuncia de [voter] a una nota, una vez por denunciante.
        Devuelve {existe, denuncias, oculta}."""
        from datetime import datetime
        voter = (voter or '').strip()[:128] or 'anon'
        conn = self._open_conn()
        try:
            c = conn.cursor()
            if c.execute('SELECT 1 FROM community_notes WHERE id = ?',
                         (note_id,)).fetchone() is None:
                return {'existe': False, 'denuncias': 0, 'oculta': False}
            c.execute('INSERT OR IGNORE INTO community_note_denuncias '
                      '(note_id, voter, created_at) VALUES (?, ?, ?)',
                      (note_id, voter, datetime.utcnow().isoformat()))
            conn.commit()
            n = c.execute('SELECT COUNT(*) FROM community_note_denuncias '
                          'WHERE note_id = ?', (note_id,)).fetchone()[0]
            return {'existe': True, 'denuncias': n,
                    'oculta': n >= NOTA_OCULTA_CON_DENUNCIAS}
        finally:
            conn.close()

    def upvote_community_note(self, note_id: int, voter: str = '') -> dict:
        """Suma un upvote a una nota, UNA VEZ por votante.

        Antes esto era `upvotes = upvotes + 1` a pelo, sin identidad: cualquiera
        podia repetir la llamada en bucle y fijar la nota que quisiera arriba.
        Ahora la identidad (device_id del cliente, o hash de IP si no lo manda)
        se registra en `community_note_upvotes` y el contador solo sube cuando
        el votante es nuevo. Repetir es idempotente, no un error: la UI puede
        reintentar sin inflar nada.

        Devuelve {'counted': bool, 'upvotes': int}.
        """
        from datetime import datetime
        voter = (voter or '').strip() or 'anon'
        conn = self._open_conn()
        try:
            cur = conn.execute(
                'INSERT OR IGNORE INTO community_note_upvotes '
                '(note_id, voter, created_at) VALUES (?, ?, ?)',
                (note_id, voter, datetime.utcnow().isoformat()),
            )
            counted = cur.rowcount > 0
            if counted:
                conn.execute(
                    'UPDATE community_notes SET upvotes = upvotes + 1 WHERE id = ?',
                    (note_id,),
                )
            conn.commit()
            row = conn.execute(
                'SELECT upvotes FROM community_notes WHERE id = ?', (note_id,)
            ).fetchone()
            return {'counted': counted, 'upvotes': (row[0] if row else 0)}
        finally:
            conn.close()

    # ==================== TRACK POPULARITY & RATINGS ====================

    def increment_popularity(self, fingerprint: str, device_id: str = ''):
        """Suma una reproduccion/analisis y recalcula cuantos DJs DISTINTOS lo
        han analizado.

        BUG-01: `device_id` se recibia y se IGNORABA. `dj_count` entraba con
        DEFAULT 1 y el UPDATE solo tocaba `analysis_count`, asi que
        /community/popularity devolvia 1 para todos los tracks, siempre. El
        mismo DJ analizando un track diez veces tampoco debe contar como diez,
        de ahi que haga falta registrar QUIEN (`track_analyzers`) y no un
        contador ciego.

        `device_id` vacio (cliente que no manda la cabecera) NO se registra: no
        se puede distinguir a un anonimo de otro y contarlos inflaria el dato.
        Por eso el suelo es 1 — si existe fila de popularidad es porque alguien
        lo analizo, aunque no sepamos quien. Ese suelo cubre tambien las filas
        historicas, anteriores a esta tabla: se quedan en 1 (lo que ya decian)
        en vez de caer a 0, que seria peor que el bug.
        """
        from datetime import datetime
        fingerprint = self.canonical_community_key(fingerprint)
        device_id = (device_id or '').strip()
        conn = self._open_conn()
        try:
            c = conn.cursor()
            now = datetime.utcnow().isoformat()

            if device_id:
                c.execute(
                    'INSERT OR IGNORE INTO track_analyzers '
                    '(fingerprint, device_id, first_seen) VALUES (?, ?, ?)',
                    (fingerprint, device_id, now),
                )
            c.execute(
                'SELECT COUNT(*) FROM track_analyzers WHERE fingerprint = ?',
                (fingerprint,),
            )
            djs = max(1, int((c.fetchone() or [0])[0] or 0))

            c.execute('SELECT analysis_count FROM track_popularity WHERE fingerprint = ?', (fingerprint,))
            row = c.fetchone()
            if row:
                c.execute('''UPDATE track_popularity
                             SET analysis_count = analysis_count + 1,
                                 dj_count = ?, last_analyzed = ?
                             WHERE fingerprint = ?''', (djs, now, fingerprint))
            else:
                c.execute('''INSERT INTO track_popularity (fingerprint, analysis_count, dj_count, last_analyzed)
                             VALUES (?, 1, ?, ?)''', (fingerprint, djs, now))
            conn.commit()
        finally:
            conn.close()

    def registrar_analista(self, fingerprint: str, device_id: str) -> bool:
        """El aparato [device_id] tiene este tema analizado, aunque no lo haya
        analizado aquí: un acierto de caché de /analyze. Suma un DJ a la
        popularidad SIN subir `analysis_count` (reimportar la carpeta no es
        analizar otra vez).

        Hasta el 2026-09-26 «N DJs lo han analizado» solo contaba el análisis
        NUEVO: el segundo DJ con el mismo fichero caía en la caché y no sumaba,
        justo en los temas más compartidos. Devuelve True si era un DJ nuevo.
        """
        from datetime import datetime
        fingerprint = self.canonical_community_key(fingerprint)
        device_id = (device_id or '').strip()
        if not fingerprint or not device_id:
            return False
        conn = self._open_conn()
        try:
            c = conn.cursor()
            now = datetime.utcnow().isoformat()
            c.execute('INSERT OR IGNORE INTO track_analyzers '
                      '(fingerprint, device_id, first_seen) VALUES (?, ?, ?)',
                      (fingerprint, device_id, now))
            if c.rowcount == 0:
                return False  # ya contaba: no hay nada que tocar
            c.execute('SELECT COUNT(*) FROM track_analyzers WHERE fingerprint = ?',
                      (fingerprint,))
            djs = max(1, int((c.fetchone() or [0])[0] or 0))
            c.execute(
                'INSERT INTO track_popularity (fingerprint, analysis_count, '
                'dj_count, last_analyzed) VALUES (?, 1, ?, ?) '
                'ON CONFLICT(fingerprint) DO UPDATE SET dj_count = excluded.dj_count',
                (fingerprint, djs, now))
            conn.commit()
            return True
        finally:
            conn.close()

    def registrar_analistas(self, fingerprints, device_id: str) -> int:
        """`registrar_analista` para un LOTE: el pre-check por huella.

        Quien pregunta por la huella de un fichero lo tiene (la saca del
        contenido), y si el servidor ya lo tenía analizado el cliente se salta
        /analyze — o sea que tampoco pasaba por el `registrar_analista` del
        envoltorio. Hasta el 2026-10-06 la popularidad no contaba a nadie que
        entrara por ese atajo: el móvil, que va por el pre-check desde el
        2026-10-02, y el escritorio al reimportar. Una conexión para el lote.
        Devuelve cuántos DJs nuevos ha sumado."""
        from datetime import datetime
        device_id = (device_id or '').strip()
        fps = [f for f in dict.fromkeys(fingerprints or []) if f]
        if not fps or not device_id:
            return 0
        claves = list(dict.fromkeys(self.canonical_community_keys(fps).values()))
        now = datetime.utcnow().isoformat()
        conn = self._open_conn()
        try:
            c = conn.cursor()
            nuevas = []
            for clave in claves:
                c.execute('INSERT OR IGNORE INTO track_analyzers '
                          '(fingerprint, device_id, first_seen) VALUES (?, ?, ?)',
                          (clave, device_id, now))
                if c.rowcount:
                    nuevas.append(clave)
            for clave in nuevas:
                c.execute('SELECT COUNT(*) FROM track_analyzers '
                          'WHERE fingerprint = ?', (clave,))
                djs = max(1, int((c.fetchone() or [0])[0] or 0))
                c.execute(
                    'INSERT INTO track_popularity (fingerprint, analysis_count, '
                    'dj_count, last_analyzed) VALUES (?, 1, ?, ?) '
                    'ON CONFLICT(fingerprint) DO UPDATE SET '
                    'dj_count = excluded.dj_count',
                    (clave, djs, now))
            conn.commit()
            return len(nuevas)
        finally:
            conn.close()

    def rate_track(self, fingerprint: str, device_id: str, rating: int) -> Dict:
        """La valoración de un DJ: UNA por cuenta. Valorar desde otro aparato
        de la misma cuenta sustituye la anterior, y quitarla la quita de todos.
        La media cuenta una por cuenta (`_media_por_cuenta`)."""
        from datetime import datetime
        fingerprint = self.canonical_community_key(fingerprint)
        aparatos = self._aparatos(device_id) or [device_id]
        conn = self._open_conn()
        try:
            c = conn.cursor()
            ph = ','.join('?' * len(aparatos))
            if rating <= 0:
                # rating 0 = el DJ QUITA su valoracion (toggle off en la UI), en
                # todos sus aparatos: si no, la del otro volvería a salir.
                c.execute(f'DELETE FROM track_ratings WHERE fingerprint = ? '
                          f'AND device_id IN ({ph})', [fingerprint, *aparatos])
            else:
                otros = [a for a in aparatos if a != device_id]
                if otros:
                    c.execute(
                        f'DELETE FROM track_ratings WHERE fingerprint = ? AND '
                        f'device_id IN ({",".join("?" * len(otros))})',
                        [fingerprint, *otros])
                ahora = datetime.utcnow().isoformat()
                c.execute('''
                    INSERT INTO track_ratings (fingerprint, device_id, rating, rated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(fingerprint, device_id) DO UPDATE SET rating = ?, rated_at = ?
                ''', (fingerprint, device_id, rating, ahora, rating, ahora))
            avg, count = self._media_por_cuenta(c, fingerprint)
            c.execute('''
                INSERT INTO track_popularity (fingerprint, avg_rating, total_ratings, last_analyzed)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(fingerprint) DO UPDATE SET avg_rating = ?, total_ratings = ?
            ''', (fingerprint, avg, count, datetime.utcnow().isoformat(), avg, count))
            conn.commit()
            return {'avg_rating': round(avg, 1), 'total_ratings': count}
        finally:
            conn.close()

    def get_track_popularity(self, fingerprint: str) -> Dict:
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('SELECT analysis_count, dj_count, avg_rating, total_ratings FROM track_popularity WHERE fingerprint = ?',
                      (fingerprint,))
            row = c.fetchone()
            if row:
                return {
                    'analysis_count': row['analysis_count'],
                    'dj_count': row['dj_count'],
                    'avg_rating': round(row['avg_rating'] or 0, 1),
                    'total_ratings': row['total_ratings'] or 0,
                }
            return {'analysis_count': 0, 'dj_count': 0, 'avg_rating': 0, 'total_ratings': 0}
        finally:
            conn.close()

    def get_track_popularity_batch(self, fingerprints: List[str]) -> Dict[str, Dict]:
        """Popularidad de varios fingerprints en UNA query (columna de libreria
        del cliente desktop). Devuelve {fingerprint: {analysis_count, dj_count,
        avg_rating, total_ratings}}. Los que no esten en la tabla NO aparecen
        (el cliente asume 0). Acota a 500 por si el cliente no trocea."""
        fps = [f for f in (fingerprints or []) if f][:500]
        if not fps:
            return {}
        # Memoria colectiva por sonido: consultar por el cluster acustico, pero
        # devolver keyed por el fingerprint ORIGINAL que mando el cliente.
        canon = self.canonical_community_keys(fps)          # {orig -> cluster}
        keys = list({canon[f] for f in fps})
        placeholders = ','.join('?' * len(keys))
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT fingerprint, analysis_count, dj_count, avg_rating, '
                'total_ratings FROM track_popularity '
                f'WHERE fingerprint IN ({placeholders})',
                keys,
            )
            by_key: Dict[str, Dict] = {}
            for row in c.fetchall():
                by_key[row['fingerprint']] = {
                    'analysis_count': row['analysis_count'] or 0,
                    'dj_count': row['dj_count'] or 0,
                    'avg_rating': round(row['avg_rating'] or 0, 1),
                    'total_ratings': row['total_ratings'] or 0,
                }
            return {f: by_key[canon[f]] for f in fps if canon[f] in by_key}
        finally:
            conn.close()

    def get_my_rating(self, fingerprint: str, device_id: str) -> int:
        """Tu valoración: la de cualquier aparato de tu cuenta, la más nueva."""
        fingerprint = self.canonical_community_key(fingerprint)
        aparatos = self._aparatos(device_id)
        if not aparatos:
            return 0
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT rating FROM track_ratings WHERE fingerprint = ? AND '
                f'device_id IN ({",".join("?" * len(aparatos))}) '
                'ORDER BY rated_at DESC LIMIT 1', [fingerprint, *aparatos])
            row = c.fetchone()
            return row['rating'] if row else 0
        finally:
            conn.close()

    def get_my_ratings_batch(self, fingerprints: List[str], device_id: str) -> Dict[str, int]:
        """Rating PROPIO (de este device_id) de varios tracks en UNA query.
        Lo usa la columna de rating personal de la librería desktop. Devuelve
        {fingerprint: rating}. Los tracks sin valorar por este device NO
        aparecen (el cliente asume 0). Acota a 500 por seguridad."""
        fps = [f for f in (fingerprints or []) if f][:500]
        if not fps or not device_id:
            return {}
        # Query por el cluster acustico, devolver keyed por el original.
        canon = self.canonical_community_keys(fps)          # {orig -> cluster}
        keys = list({canon[f] for f in fps})
        placeholders = ','.join('?' * len(keys))
        conn = self._open_conn()
        try:
            c = conn.cursor()
            # Por CUENTA: lo que valoraste en el ordenador sale en el móvil.
            # En orden de fecha, para que gane la más reciente.
            aparatos = self._aparatos(device_id) or [device_id]
            c.execute(
                'SELECT fingerprint, rating FROM track_ratings '
                f'WHERE device_id IN ({",".join("?" * len(aparatos))}) '
                f'AND fingerprint IN ({placeholders}) ORDER BY rated_at',
                [*aparatos] + keys,
            )
            by_key = {row['fingerprint']: row['rating'] for row in c.fetchall()}
            return {f: by_key[canon[f]] for f in fps if canon[f] in by_key}
        finally:
            conn.close()

    # ==================== IDENTIDAD VERIFICADA POR HUELLA ====================

    def guardar_identidades(self, device_id: str, items: List[Dict]) -> Dict:
        """Guarda quién es cada fichero según Shazam (`identidad_verificada`)
        y le pone el ISRC a su fila de `tracks` si no lo tiene (nunca pisa
        uno): es lo que une lo que Escuchar reconoce con la huella del fichero
        (`huellas_del_tema`, `buscar_analizado`). `items` llega ya validado
        (endpoint). Devuelve {'guardadas', 'isrc_completados'}."""
        if not items:
            return {'guardadas': 0, 'isrc_completados': 0}
        ahora = datetime.utcnow().isoformat()
        conn = self._open_conn()
        try:
            conn.executemany('''
                INSERT INTO identidad_verificada (fingerprint, artist, title,
                    isrc, shazam_id, fuente, device_id, updated_at)
                VALUES (?, ?, ?, ?, ?, 'shazam', ?, ?)
                ON CONFLICT(fingerprint) DO UPDATE SET
                    artist = excluded.artist,
                    title = excluded.title,
                    isrc = COALESCE(excluded.isrc, identidad_verificada.isrc),
                    shazam_id = COALESCE(excluded.shazam_id,
                                         identidad_verificada.shazam_id),
                    device_id = excluded.device_id,
                    updated_at = excluded.updated_at
            ''', [(it['fingerprint'], it['artist'], it['title'], it.get('isrc'),
                   it.get('shazam_id'), device_id, ahora) for it in items])
            completados = 0
            for it in items:
                if not it.get('isrc'):
                    continue
                # Por huella y por id, en dos UPDATE (ver `_tracks_por_huella_o_id`).
                for columna in ('fingerprint', 'id'):
                    completados += conn.execute(
                        f"UPDATE tracks SET isrc = ? WHERE {columna} = ? "
                        "AND (isrc IS NULL OR isrc = '')",
                        (it['isrc'], it['fingerprint']),
                    ).rowcount
            conn.commit()
        finally:
            conn.close()
        return {'guardadas': len(items), 'isrc_completados': completados}

    def retirar_identidades(self, device_id: str, huellas: List[str]) -> Dict:
        """Quita lo que ESTE aparato verificó de esas huellas: el DJ lo
        descartó al revisarlo uno a uno, o su pasada dejó de darlo por seguro.
        Lo que verificó otro aparato no se toca. Y el ISRC que eso puso en
        `tracks` se quita solo si sigue siendo ese y el análisis no lo trae
        (entonces vino de aquí, no de AudD ni de las etiquetas).
        Devuelve {'retiradas', 'isrc_quitados'}."""
        huellas = [h for h in dict.fromkeys(huellas or []) if h]
        if not huellas:
            return {'retiradas': 0, 'isrc_quitados': 0}
        conn = self._open_conn()
        try:
            retiradas = quitados = 0
            for i in range(0, len(huellas), 500):
                trozo = huellas[i:i + 500]
                marcas = ','.join('?' * len(trozo))
                filas = conn.execute(
                    f'SELECT fingerprint, isrc FROM identidad_verificada '
                    f'WHERE device_id = ? AND fingerprint IN ({marcas})',
                    [device_id, *trozo]).fetchall()
                for f in filas:
                    if not f['isrc']:
                        continue
                    for columna in ('fingerprint', 'id'):
                        quitados += conn.execute(
                            f"UPDATE tracks SET isrc = NULL WHERE {columna} = ? "
                            "AND isrc = ? "
                            "AND instr(COALESCE(analysis_json, ''), ?) = 0",
                            (f['fingerprint'], f['isrc'], f['isrc'])).rowcount
                retiradas += conn.execute(
                    f'DELETE FROM identidad_verificada '
                    f'WHERE device_id = ? AND fingerprint IN ({marcas})',
                    [device_id, *trozo]).rowcount
            conn.commit()
        except sqlite3.OperationalError:
            return {'retiradas': 0, 'isrc_quitados': 0}
        finally:
            conn.close()
        return {'retiradas': retiradas, 'isrc_quitados': quitados}

    # Lo que un aparato deja en analysis.db, tabla por tabla. Lo borra
    # `borrar_lo_de_los_aparatos` («Borrar mis datos de la nube», desde el
    # 2026-11-12). Una tabla NUEVA con `device_id` (o `voter`) va aquí y en
    # el borrado: lo exige test_borrar_mis_datos_de_la_nube.py, que recorre el
    # esquema de verdad.
    _TABLAS_DEL_BORRADO = (
        'identidad_verificada', 'imported_values', 'imported_recibido',
        'community_cues', 'beat_grid_corrections',
        'community_track_type_overrides', 'community_overrides',
        'community_vote_sources', 'corrections',
        'community_notes', 'community_note_upvotes', 'community_note_denuncias',
        'track_analyzers', 'track_ratings', 'audd_call_log',
        'analysis_errors', 'events', 'device_first_seen', 'audd_por_render',
    )
    # Las de la lista que no se borran a secas: tienen su propia regla abajo.
    _BORRADO_CON_REGLA = frozenset({
        'identidad_verificada', 'community_notes', 'community_note_upvotes',
        'community_note_denuncias', 'track_analyzers', 'track_ratings', 'audd_call_log', 'audd_por_render',
    })

    def borrar_lo_de_los_aparatos(self, device_ids) -> Dict[str, int]:
        """Borra lo que [device_ids] aportaron a la memoria colectiva y lo que
        quedó apuntado de ellos: la identidad verificada (con el ISRC que puso
        en `tracks`, por la regla de `retirar_identidades`), lo importado de
        su programa de DJ, sus cues, rejillas, votos (también los de
        `corrections`, el consenso a mano), notas y estrellas, los
        temas que tenían (la popularidad), sus errores y sus eventos. Rehace lo
        que se calcula con ello: los DJs de cada tema, la media de estrellas y
        los votos de las notas de otros. El gasto de AudD se queda, sin el
        aparato: es la cuenta de lo que costó, no un dato suyo.

        Idempotente: main.py lo repasa al arrancar con los aparatos borrados
        de los últimos 30 días, por si un aparato de antes mandó algo con su
        id viejo después del borrado, o si este paso quedó a medias.
        Devuelve {tabla: filas}."""
        ids = sorted({str(d) for d in (device_ids or []) if d})
        if not ids:
            return {}
        n: Dict[str, int] = {}

        # 1. La identidad verificada, por la regla de retirar (quita también
        # el ISRC que puso en `tracks` si el análisis no lo trae).
        conn = self._open_conn()
        try:
            huellas_de = {}
            for d in ids:
                try:
                    huellas_de[d] = [f[0] for f in conn.execute(
                        'SELECT fingerprint FROM identidad_verificada '
                        'WHERE device_id = ?', (d,)).fetchall()]
                except sqlite3.OperationalError:
                    huellas_de[d] = []
        finally:
            conn.close()
        n['identidad_verificada'] = 0
        for d, huellas in huellas_de.items():
            if huellas:
                n['identidad_verificada'] += self.retirar_identidades(
                    d, huellas).get('retiradas', 0)

        conn = self._open_conn()
        try:
            c = conn.cursor()
            ph = ','.join('?' * len(ids))

            def borrar(tabla: str, donde: str, args) -> None:
                try:
                    n[tabla] = n.get(tabla, 0) + c.execute(
                        f'DELETE FROM {tabla} WHERE {donde}', args).rowcount
                except sqlite3.OperationalError:
                    n.setdefault(tabla, 0)  # tabla que esta BD aún no tiene

            def huellas(tabla: str) -> List[str]:
                try:
                    return [f[0] for f in c.execute(
                        f'SELECT DISTINCT fingerprint FROM {tabla} '
                        f'WHERE device_id IN ({ph})', ids).fetchall()]
                except sqlite3.OperationalError:
                    return []

            # 2. Las notas: las suyas (con sus votos) y sus votos a las de
            # otros, que bajan su contador.
            try:
                suyas = [f[0] for f in c.execute(
                    f'SELECT id FROM community_notes WHERE device_id IN ({ph})',
                    ids).fetchall()]
            except sqlite3.OperationalError:
                suyas = []
            if suyas:
                borrar('community_note_upvotes',
                       f'note_id IN ({",".join("?" * len(suyas))})', suyas)
                borrar('community_note_denuncias',
                       f'note_id IN ({",".join("?" * len(suyas))})', suyas)
            borrar('community_note_denuncias', f'voter IN ({ph})', ids)
            try:
                c.execute(
                    f'UPDATE community_notes SET upvotes = MAX(0, upvotes - ('
                    f'SELECT COUNT(*) FROM community_note_upvotes u '
                    f'WHERE u.note_id = community_notes.id '
                    f'AND u.voter IN ({ph}))) '
                    f'WHERE id IN (SELECT note_id FROM community_note_upvotes '
                    f'WHERE voter IN ({ph}))', [*ids, *ids])
            except sqlite3.OperationalError:
                pass
            borrar('community_note_upvotes', f'voter IN ({ph})', ids)
            borrar('community_notes', f'device_id IN ({ph})', ids)

            # 3. Estrellas y «N DJs lo tienen»: se borran y se rehacen las
            # cifras de esos temas, con la misma regla que al escribirlas.
            con_estrellas = huellas('track_ratings')
            con_analista = huellas('track_analyzers')
            borrar('track_ratings', f'device_id IN ({ph})', ids)
            borrar('track_analyzers', f'device_id IN ({ph})', ids)
            for fp in con_estrellas:
                media, cuantas = self._media_por_cuenta(c, fp)
                c.execute('UPDATE track_popularity SET avg_rating = ?, '
                          'total_ratings = ? WHERE fingerprint = ?',
                          (media, cuantas, fp))
            for fp in con_analista:
                djs = c.execute('SELECT COUNT(*) FROM track_analyzers '
                                'WHERE fingerprint = ?', (fp,)).fetchone()[0]
                c.execute('UPDATE track_popularity SET dj_count = ? '
                          'WHERE fingerprint = ?', (max(1, int(djs or 0)), fp))

            # 4. Lo demás de la lista, tal cual: por eso basta con apuntar en
            # `_TABLAS_DEL_BORRADO` una tabla nueva para que se borre.
            for tabla in self._TABLAS_DEL_BORRADO:
                if tabla not in self._BORRADO_CON_REGLA:
                    borrar(tabla, f'device_id IN ({ph})', ids)

            # 5. El gasto de AudD se queda, sin el aparato.
            try:
                n['audd_call_log'] = c.execute(
                    f'UPDATE audd_call_log SET device_id = NULL '
                    f'WHERE device_id IN ({ph})', ids).rowcount
            except sqlite3.OperationalError:
                n['audd_call_log'] = 0
            try:
                n['audd_por_render'] = c.execute(
                    f'UPDATE audd_por_render SET device_id = NULL, ip = NULL '
                    f'WHERE device_id IN ({ph})', ids).rowcount
            except sqlite3.OperationalError:
                n['audd_por_render'] = 0
            conn.commit()
        finally:
            conn.close()
        return n

    @staticmethod
    def _identidad_de_fila(r, exacta: bool) -> Dict:
        return {'artist': r['artist'], 'title': r['title'], 'isrc': r['isrc'],
                'shazam_id': r['shazam_id'], 'exacta': exacta}

    def identidades_verificadas(self, huellas: List[str]) -> Dict[str, Dict]:
        """La identidad verificada de cada huella: la de ESE fichero o, si no
        la hay, la de otra copia del mismo sonido (su cluster acústico), con
        `exacta` diciendo cuál. Las que no tienen ninguna no salen.

        Por lotes y en un puñado de consultas, no una por huella: la
        biblioteca de un DJ pregunta por miles."""
        pedidas = [h for h in dict.fromkeys(huellas or []) if h]
        if not pedidas:
            return {}
        salida: Dict[str, Dict] = {}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            for i in range(0, len(pedidas), 500):
                trozo = pedidas[i:i + 500]
                marcas = ','.join('?' * len(trozo))
                for r in c.execute(
                        f'SELECT * FROM identidad_verificada '
                        f'WHERE fingerprint IN ({marcas})', trozo).fetchall():
                    salida[r['fingerprint']] = self._identidad_de_fila(r, True)
            faltan = [h for h in pedidas if h not in salida]
            if not faltan:
                return salida
            # El cluster de las que faltan…
            cluster_de: Dict[str, str] = {}
            pendientes = set(faltan)
            for i in range(0, len(faltan), 500):
                for f in self._tracks_por_huella_o_id(
                        c, 'id, fingerprint, acoustic_id', faltan[i:i + 500]):
                    if not f['acoustic_id']:
                        continue
                    for k in (f['fingerprint'], f['id']):
                        if k in pendientes:
                            cluster_de.setdefault(k, f['acoustic_id'])
            if not cluster_de:
                return salida
            # …los ficheros de esos clusters…
            ficheros_de: Dict[str, str] = {}
            clusters = sorted(set(cluster_de.values()))
            for i in range(0, len(clusters), 500):
                trozo = clusters[i:i + 500]
                marcas = ','.join('?' * len(trozo))
                for r in c.execute(
                        f'SELECT fingerprint, id, acoustic_id FROM tracks '
                        f'WHERE acoustic_id IN ({marcas})', trozo).fetchall():
                    for k in (r['fingerprint'], r['id']):
                        if k:
                            ficheros_de[k] = r['acoustic_id']
            # …y la verificación más reciente de cualquiera de ellos.
            mejor: Dict[str, Dict] = {}
            claves = sorted(ficheros_de)
            for i in range(0, len(claves), 500):
                trozo = claves[i:i + 500]
                marcas = ','.join('?' * len(trozo))
                for r in c.execute(
                        f'SELECT * FROM identidad_verificada '
                        f'WHERE fingerprint IN ({marcas})', trozo).fetchall():
                    aid = ficheros_de[r['fingerprint']]
                    if aid not in mejor or r['updated_at'] > mejor[aid]['updated_at']:
                        mejor[aid] = dict(r)
            for h, aid in cluster_de.items():
                if aid in mejor:
                    salida[h] = self._identidad_de_fila(mejor[aid], False)
            return salida
        except sqlite3.OperationalError:
            return salida
        finally:
            conn.close()

    def identidad_verificada_de(self, fingerprint: Optional[str]) -> Optional[Dict]:
        """`identidades_verificadas` de una sola huella."""
        if not fingerprint:
            return None
        return self.identidades_verificadas([fingerprint]).get(fingerprint)

    def identidad_verificada_del_cluster(self, acoustic_id: Optional[str]) -> Optional[Dict]:
        """La verificación más reciente de cualquier fichero de un cluster
        acústico (`exacta` False). Es la que vale para una copia NUEVA del
        tema —otros bytes, todavía sin fila—, que `identidad_verificada_de`
        no puede encontrar por su huella: `/analyze` saca el cluster del
        audio y pregunta por él."""
        if not acoustic_id:
            return None
        conn = self._open_conn()
        try:
            claves = set()
            for r in conn.execute(
                    'SELECT id, fingerprint FROM tracks WHERE acoustic_id = ?',
                    (acoustic_id,)):
                claves.update(k for k in (r['fingerprint'], r['id']) if k)
            if not claves:
                return None
            mejor = None
            claves = sorted(claves)
            for i in range(0, len(claves), 500):
                trozo = claves[i:i + 500]
                marcas = ','.join('?' * len(trozo))
                for r in conn.execute(
                        f'SELECT * FROM identidad_verificada '
                        f'WHERE fingerprint IN ({marcas})', trozo):
                    if mejor is None or r['updated_at'] > mejor['updated_at']:
                        mejor = r
            return self._identidad_de_fila(mejor, False) if mejor else None
        except sqlite3.OperationalError:
            return None
        finally:
            conn.close()

    def apuntar_audd_no_hizo_falta(self, via: str) -> None:
        """Una vez que NO se pagó AudD porque ya se sabía quién era el tema:
        `identidad` (verificada por Shazam), `limpiar` (lo mismo, en un
        «Limpiar con AudD») o `cluster` (la identidad limpia de otra copia).
        Best-effort: un contador no tumba un análisis."""
        try:
            conn = self._open_conn()
            try:
                conn.execute(
                    'INSERT INTO audd_no_hizo_falta (dia, via, n) VALUES (?, ?, 1) '
                    'ON CONFLICT(dia, via) DO UPDATE SET n = n + 1',
                    (datetime.utcnow().strftime('%Y-%m-%d'), via))
                conn.commit()
            finally:
                conn.close()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[Identidad] contador de AudD fallo: {e}")

    def resumen_identidad_verificada(self, dias: int = 30) -> Dict:
        """Para el panel: cuántas huellas tienen identidad verificada (y con
        ISRC), de cuántos aparatos, cuántas llegaron en la ventana, y cuántas
        veces no hizo falta AudD por vía en la ventana."""
        desde = (datetime.utcnow() - timedelta(days=dias))
        conn = self._open_conn()
        try:
            t = conn.execute(
                "SELECT COUNT(*) AS huellas, "
                "COALESCE(SUM(CASE WHEN isrc IS NOT NULL AND isrc != '' "
                "THEN 1 ELSE 0 END), 0) AS con_isrc, "
                "COUNT(DISTINCT device_id) AS aparatos, "
                "COALESCE(SUM(CASE WHEN updated_at >= ? THEN 1 ELSE 0 END), 0) "
                "AS recientes FROM identidad_verificada",
                (desde.isoformat(),)).fetchone()
            ahorro = {r['via']: r['n'] for r in conn.execute(
                'SELECT via, SUM(n) AS n FROM audd_no_hizo_falta '
                'WHERE dia >= ? GROUP BY via',
                (desde.strftime('%Y-%m-%d'),)).fetchall()}
            en_los_aparatos = self._identidad_en_los_aparatos(conn, dias)
        finally:
            conn.close()
        return {
            'huellas': t['huellas'],
            'con_isrc': t['con_isrc'],
            'aparatos': t['aparatos'],
            'recientes': t['recientes'],
            'dias': dias,
            'audd_no_hizo_falta': ahorro,
            'en_los_aparatos': en_los_aparatos,
        }

    @staticmethod
    def _identidad_en_los_aparatos(conn, dias: int) -> Dict:
        """Lo que les LLEGA a los aparatos, de los eventos
        `identidad_comunidad` (uno por pasada que preguntó algo): cuántos
        aparatos preguntaron, cuántas huellas, cuántas tenían identidad y
        cuántos nombres e ISRC se pusieron. Recorre el cursor."""
        salida = {'aparatos': 0, 'pasadas': 0, 'preguntadas': 0,
                  'con_identidad': 0, 'nombres': 0, 'isrc': 0}
        aparatos = set()

        def _n(v):
            try:
                return max(0, int(v))
            except (TypeError, ValueError):
                return 0

        try:
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'identidad_comunidad' "
                "AND day >= date('now', ?)", (f"-{int(dias)} days",))
        except sqlite3.OperationalError:
            return salida
        for dev, props in cur:
            try:
                p = json.loads(props) if props else {}
            except (TypeError, ValueError):
                p = {}
            if not isinstance(p, dict):
                continue
            salida['pasadas'] += 1
            if dev:
                aparatos.add(dev)
            for k in ('preguntadas', 'con_identidad', 'nombres', 'isrc'):
                salida[k] += _n(p.get(k))
        salida['aparatos'] = len(aparatos)
        return salida

    # ==================== LO IMPORTADO DE LOS PROGRAMAS DE DJ ====================

    def guardar_lo_importado(self, device_id: str, items: List[Dict]) -> int:
        """Guarda lo que el XML de Rekordbox/Traktor/VirtualDJ de un aparato
        dice de cada huella. Un voto por aparato y campo: reimportar lo
        sustituye. `items` llega ya validado (endpoint): `fingerprint`,
        `source` y, cada uno opcional, `bpm` (+ `first_beat`) y `key`
        (+ `camelot`). Devuelve cuántos votos se escribieron."""
        ahora = datetime.utcnow().isoformat()
        filas = []
        for it in items:
            fp, fuente = it['fingerprint'], it['source']
            if it.get('bpm'):
                filas.append((fp, 'bpm', f"{it['bpm']:.2f}", None,
                              it.get('first_beat'), fuente, device_id, ahora))
            if it.get('key'):
                filas.append((fp, 'key', it['key'], it.get('camelot'), None,
                              fuente, device_id, ahora))
        if not filas:
            return 0
        conn = self._open_conn()
        try:
            conn.executemany('''
                INSERT INTO imported_values (fingerprint, field, value, camelot,
                    first_beat, source, device_id, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(fingerprint, field, device_id) DO UPDATE SET
                    value = excluded.value,
                    camelot = excluded.camelot,
                    first_beat = excluded.first_beat,
                    source = excluded.source,
                    updated_at = excluded.updated_at
            ''', filas)
            conn.commit()
        finally:
            conn.close()
        return len(filas)

    # Las fuentes que son un programa de DJ: lo que dicen llega por
    # `imported_values` (o por la fila de otra versión del cluster).
    FUENTES_DE_PROGRAMA = ('rekordbox', 'traktor', 'virtualdj')

    def apuntar_lo_importado_recibido(self, device_id: str,
                                      entregas: Dict[str, Dict]) -> int:
        """Apunta que a `device_id` le ha llegado lo que dice el programa de
        DJ de OTRA cuenta. `entregas` es {huella: {'campos': ['bpm', 'key'],
        'huellas': [las del mismo sonido]}}: los campos de la respuesta cuya
        fuente es un programa de DJ.

        «De otra cuenta» = la cuenta de este aparato no ha votado nada de ese
        sonido en `imported_values` (ni de esa huella ni de otra versión del
        cluster): entonces el valor no puede ser suyo. Un voto propio y uno
        ajeno no se distinguen en el valor ganador, así que con un voto
        propio no se apunta: es una cota inferior, no infla.

        Devuelve cuántas filas nuevas o refrescadas. Best-effort: sin la
        tabla, 0."""
        if not device_id or not entregas:
            return 0
        todas = sorted({h for e in entregas.values()
                        for h in (e.get('huellas') or [])} | set(entregas))
        conn = self._open_conn()
        try:
            votantes = {}
            for i in range(0, len(todas), 500):
                trozo = todas[i:i + 500]
                for f in conn.execute(
                        'SELECT DISTINCT fingerprint, device_id FROM imported_values '
                        f"WHERE fingerprint IN ({','.join('?' * len(trozo))})",
                        trozo):
                    votantes.setdefault(f['fingerprint'], set()).add(f['device_id'])
            aparatos = {d for v in votantes.values() for d in v} | {device_id}
            cuentas = self.cuentas_de_votantes(aparatos)
            receptor = cuentas.get(device_id, device_id)
            ahora = datetime.utcnow().isoformat()
            filas = []
            for huella, e in entregas.items():
                del_sonido = set(e.get('huellas') or []) | {huella}
                suyos = {cuentas.get(d, d) for h in del_sonido
                         for d in votantes.get(h, ())}
                if receptor in suyos:
                    continue
                for campo in dict.fromkeys(e.get('campos') or []):
                    filas.append((huella, device_id, campo, ahora, ahora))
            if not filas:
                return 0
            conn.executemany('''
                INSERT INTO imported_recibido (fingerprint, device_id, field,
                    primera, ultima)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(fingerprint, device_id, field) DO UPDATE SET
                    ultima = excluded.ultima
            ''', filas)
            conn.commit()
            return len(filas)
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def _resumen_lo_recibido(self, conn, dias_recientes: int = 30) -> Dict:
        """A cuántos temas y aparatos (y cuentas) les ha llegado lo importado
        de otros: el total y lo que llegó por PRIMERA vez en los últimos
        `dias_recientes` días, con el reparto por campo."""
        desde = (datetime.utcnow() - timedelta(days=dias_recientes)).isoformat()
        total = conn.execute(
            'SELECT COUNT(DISTINCT fingerprint) AS temas, '
            'COUNT(DISTINCT device_id) AS aparatos FROM imported_recibido'
        ).fetchone()
        recientes = conn.execute(
            'SELECT COUNT(DISTINCT fingerprint) AS temas, '
            'COUNT(DISTINCT device_id) AS aparatos FROM imported_recibido '
            'WHERE primera >= ?', (desde,)
        ).fetchone()
        por_campo = {
            r['field']: r['n'] for r in conn.execute(
                'SELECT field, COUNT(*) AS n FROM imported_recibido '
                'GROUP BY field')
        }
        aparatos = [r['device_id'] for r in conn.execute(
            'SELECT DISTINCT device_id FROM imported_recibido')]
        cuentas = self.cuentas_de_votantes(aparatos)
        return {
            'temas': total['temas'],
            'aparatos': total['aparatos'],
            'cuentas': len({cuentas.get(d, d) for d in aparatos}),
            'por_campo': por_campo,
            f'ultimos_{dias_recientes}d': {
                'temas': recientes['temas'],
                'aparatos': recientes['aparatos'],
            },
        }

    def resumen_lo_importado(self) -> Dict:
        """Cuánto de lo importado ha llegado a la memoria colectiva, para el
        panel: votos, huellas y aparatos distintos, por programa y campo, y
        `recibido`: a cuántos temas y aparatos de OTRAS cuentas les ha llegado
        (`apuntar_lo_importado_recibido`). Agregado de dos tablas pequeñas,
        sin recorrer `tracks`."""
        conn = self._open_conn()
        try:
            total = conn.execute(
                'SELECT COUNT(*) AS votos, COUNT(DISTINCT fingerprint) AS huellas, '
                'COUNT(DISTINCT device_id) AS aparatos FROM imported_values'
            ).fetchone()
            por = conn.execute(
                'SELECT source, field, COUNT(*) AS n FROM imported_values '
                'GROUP BY source, field'
            ).fetchall()
            try:
                recibido = self._resumen_lo_recibido(conn)
            except sqlite3.OperationalError:
                recibido = None
        except sqlite3.OperationalError:
            return {'votos': 0, 'huellas': 0, 'aparatos': 0, 'por_fuente': {},
                    'recibido': None}
        finally:
            conn.close()
        por_fuente = {}
        for r in por:
            por_fuente.setdefault(r['source'], {})[r['field']] = r['n']
        return {
            'votos': total['votos'],
            'huellas': total['huellas'],
            'aparatos': total['aparatos'],
            'por_fuente': por_fuente,
            'recibido': recibido,
        }

    # Las fuentes de `tracks` que son lo MEDIDO sobre el audio (el DSP del
    # servidor o del motor local), no un tag ni un programa de DJ.
    FUENTES_DEL_DSP = ('analysis', 'chunked_analysis', 'local_engine')

    # El CAMINO de cada fuente del DSP. En Render un tema de más de 4 minutos
    # —casi cualquier tema de club— va por trozos y escribe `chunked_analysis`;
    # los cortos, `analysis`; el motor local lo analiza todo entero. Hasta el
    # 2026-10-07 la medida solo miraba `analysis`/`local_engine`, o sea que
    # dejaba fuera justo el camino de la mayoría de los temas.
    CAMINO_DEL_DSP = {
        'analysis': 'corto',
        'chunked_analysis': 'trozos',
        'local_engine': 'motor_local',
    }

    @classmethod
    def _camino_del_dsp(cls, fuente: Optional[str], motor: Optional[str]) -> str:
        """El camino por el MOTOR que lo calculó, no solo por la fuente. Lo
        del motor local llega a Render por `/cache-analysis` con SU fuente
        (`analysis`), y la marca `local_engine` en la fuente es solo de filas
        viejas: hasta el 2026-10-07 todo lo del motor local caía en `corto`, y
        la línea «corto (Render)» de `embudo.sh` lo mezclaba. Quién lo calculó
        lo dice `engine_source`."""
        if motor == 'local_engine':
            return 'motor_local'
        return cls.CAMINO_DEL_DSP.get(fuente, fuente)

    @staticmethod
    def _clase_de_bpm(dsp: float, programa: float) -> Optional[str]:
        """Cómo se parece el BPM medido al del programa de DJ. `igual` es lo
        que un DJ no distingue (±0,5); `doble_o_mitad` es el error típico de
        un detector de tempo, y se cuenta aparte porque pide otro arreglo."""
        if not dsp or not programa or dsp <= 0 or programa <= 0:
            return None
        d = abs(dsp - programa)
        if d <= 0.5:
            return 'igual'
        if d <= 2.0:
            return 'cerca'
        r = dsp / programa
        if abs(r / 2 - 1) <= 0.03 or abs(r * 2 - 1) <= 0.03:
            return 'doble_o_mitad'
        return 'otro'

    @staticmethod
    def _clase_de_tonalidad(dsp: Optional[str], programa: Optional[str]) -> Optional[str]:
        """Cómo se parece la tonalidad medida a la del programa, en Camelot.
        La regla vive en `tonalidad.clase_de_tonalidad` (igual, relativa,
        quinta, paralela, semitono, otra): la usan esta medida y la de los
        perfiles en sombra, y tienen que contar igual."""
        from tonalidad import clase_de_tonalidad
        return clase_de_tonalidad(dsp, programa)

    def dsp_frente_a_lo_importado(self, dias_recientes: int = 30) -> Dict:
        """El DSP medido contra lo que dicen Rekordbox, Traktor y VirtualDJ de
        la MISMA huella (auditoría del flujo de análisis, 2026-10-06).

        Hasta ese día no había forma de saber cuánto acierta el análisis: lo
        importado se usaba para sustituirlo, nunca para medirlo. Es la única
        verdad de referencia que hay a mano —el BPM y la tonalidad que el DJ
        tenía ya en su programa— y está en el mismo audio, no en otra versión.

        Solo cuentan las filas de `tracks` cuya fuente es el DSP
        (`FUENTES_DEL_DSP`): si la fila ya dice `rekordbox` o `id3`, el DSP no
        está ahí para medirlo. Un valor por huella y campo (el voto más
        reciente). Se reparte por CAMINO (`por_camino`: corto, trozos, motor
        local; el #4 de `PENDING.md` es justo comparar el corto con el de
        trozos, que sacan la tonalidad con algoritmos distintos), por programa, porque las tonalidades de Traktor
        anteriores al 2026-09-26 salieron con una tabla mala, y aparte lo
        analizado en los últimos `dias_recientes` (`analyzed_at`): el DSP ha
        cambiado sin subir `ANALYSIS_VERSION` (la rejilla, el afinado del
        intervalo), y lo viejo no dice nada del de hoy. Lo reciente se parte
        además por PLATAFORMA (`recientes_por_plataforma`): las ráfagas de
        análisis de un solo Mac de pruebas (`macos-mas`, ver CLAUDE.md) pesan
        tanto que sin ese reparto no se sabe si lo reciente es el DSP o la
        biblioteca de un aparato. Recorre `imported_values` con el cursor y
        busca las filas de `tracks` por lotes, por índice.
        """
        def vacio():
            return {'comparados': 0, 'igual': 0}

        salida = {campo: {'total': vacio(), 'por_programa': {}, 'recientes': vacio(),
                          'por_camino': {}, 'recientes_por_plataforma': {}}
                  for campo in ('bpm', 'tonalidad')}
        salida['dias_recientes'] = dias_recientes
        desde = (datetime.utcnow() - timedelta(days=dias_recientes)).isoformat()

        def apuntar(campo, programa, clase, reciente, fila, fuente):
            bloque = salida[campo]
            camino = bloque['por_camino'].setdefault(
                self._camino_del_dsp(fuente, fila['engine_source']),
                {'total': vacio(), 'recientes': vacio(), 'por_duracion': {}})
            # Por duración: los temas de 4 minutos o menos de Render van por
            # el corto y los del motor local también, así que «hasta_4min»
            # compara el mismo tipo de tema en los dos motores (el 19 % del
            # corto de Render frente al 48 % del motor local, lectura 55).
            tramo = ('hasta_4min' if (fila['duration'] or 0) <= self.UMBRAL_DEL_CAMINO_POR_TROZOS
                     else 'mas_de_4min')
            for d in (bloque['total'],
                      camino['por_duracion'].setdefault(tramo, vacio()),
                      bloque['por_programa'].setdefault(programa, vacio()),
                      bloque['recientes'] if reciente else None,
                      camino['total'],
                      camino['recientes'] if reciente else None,
                      bloque['recientes_por_plataforma'].setdefault(
                          fila['platform'] or 'unknown', vacio())
                      if reciente else None):
                if d is None:
                    continue
                d['comparados'] += 1
                d[clase] = d.get(clase, 0) + 1

        conn = self._open_conn()
        try:
            try:
                cur = conn.execute(
                    "SELECT fingerprint, field, value, camelot, source, "
                    "MAX(updated_at) AS cuando FROM imported_values "
                    "WHERE field IN ('bpm', 'key') GROUP BY fingerprint, field")
            except sqlite3.OperationalError:
                return salida
            c = conn.cursor()
            while True:
                lote = cur.fetchmany(400)
                if not lote:
                    break
                fps = list({r['fingerprint'] for r in lote})
                filas = {}
                # Las fuentes no son columnas: viven en `analysis_json`.
                for t in self._tracks_por_huella_o_id(
                        c, "id, fingerprint, bpm, camelot, analyzed_at, "
                           "engine_source, platform, duration, "
                           "json_extract(analysis_json, '$.bpm_source') AS bpm_source, "
                           "json_extract(analysis_json, '$.key_source') AS key_source",
                        fps):
                    for clave in (t['fingerprint'], t['id']):
                        if clave and clave not in filas:
                            filas[clave] = t
                for r in lote:
                    t = filas.get(r['fingerprint'])
                    if t is None:
                        continue
                    reciente = (t['analyzed_at'] or '') >= desde
                    if r['field'] == 'bpm':
                        if t['bpm_source'] not in self.FUENTES_DEL_DSP:
                            continue
                        try:
                            clase = self._clase_de_bpm(float(t['bpm'] or 0),
                                                       float(r['value']))
                        except (TypeError, ValueError):
                            clase = None
                        if clase:
                            apuntar('bpm', r['source'], clase, reciente, t,
                                    t['bpm_source'])
                    else:
                        if t['key_source'] not in self.FUENTES_DEL_DSP:
                            continue
                        clase = self._clase_de_tonalidad(t['camelot'], r['camelot'])
                        if clase:
                            apuntar('tonalidad', r['source'], clase, reciente, t,
                                    t['key_source'])
        finally:
            conn.close()
        return salida

    # Los programas cuya tonalidad sirve de verdad de referencia para los
    # perfiles en sombra. Traktor no: su tabla estuvo mal hasta el 2026-09-26
    # y no hay forma de distinguir una buena (lectura 54: 12,5 % de acierto).
    PROGRAMAS_DE_REFERENCIA_TONALIDAD = ('rekordbox', 'virtualdj')

    def tonalidad_en_sombra(self) -> Dict:
        """Cada perfil de tonalidad (`tonalidad.PERFILES` y uno aprendido de
        esta misma música), medido sobre el croma guardado de los temas
        contra la tonalidad que dice su programa de DJ (#4 de PENDING,
        2026-10-07). Nadie ve nada distinto: es para decidir con números qué
        perfil usa /analyze.

        Solo cuentan los temas con el croma de HOY (`tonalidad_metodo` =
        `tonalidad.METODO`: el croma log desde el 2026-11-10). El de antes
        (lineal, sin método) es otra medida y mezclarlos no diría nada: se
        cuentan aparte en `croma_viejo`."""
        from tonalidad import METODO, evaluar_perfiles, guardada_frente_a_la_de_hoy
        temas = []
        por_camino = []
        croma_viejo = 0
        marcas = ','.join('?' * len(self.PROGRAMAS_DE_REFERENCIA_TONALIDAD))
        conn = self._open_conn()
        try:
            try:
                cur = conn.execute(
                    "SELECT fingerprint, camelot, MAX(updated_at) AS cuando "
                    "FROM imported_values WHERE field = 'key' "
                    f"AND source IN ({marcas}) GROUP BY fingerprint",
                    self.PROGRAMAS_DE_REFERENCIA_TONALIDAD)
            except sqlite3.OperationalError:
                return evaluar_perfiles([])
            c = conn.cursor()
            while True:
                lote = cur.fetchmany(400)
                if not lote:
                    break
                verdad = {r['fingerprint']: r['camelot'] for r in lote if r['camelot']}
                vistos = set()
                for t in self._tracks_por_huella_o_id(
                        c, "id, fingerprint, camelot, engine_source, "
                           "json_extract(analysis_json, '$.key_source') AS key_source, "
                           "json_extract(analysis_json, '$.tonalidad_metodo') AS metodo, "
                           "json_extract(analysis_json, '$.croma') AS croma",
                        list(verdad)):
                    clave = t['fingerprint'] if t['fingerprint'] in verdad else t['id']
                    if clave not in verdad or clave in vistos or not t['croma']:
                        continue
                    try:
                        croma = json.loads(t['croma'])
                    except (TypeError, ValueError):
                        continue
                    if isinstance(croma, list) and len(croma) == 12:
                        vistos.add(clave)
                        if t['metodo'] != METODO:
                            croma_viejo += 1
                            continue
                        temas.append((clave, croma, verdad[clave]))
                        por_camino.append((croma, verdad[clave],
                                           self._camino_de_la_tonalidad(t),
                                           t['camelot']))
        finally:
            conn.close()
        salida = evaluar_perfiles(temas)
        salida['metodo'] = METODO
        salida['croma_viejo'] = croma_viejo
        salida['por_camino'] = guardada_frente_a_la_de_hoy(por_camino)
        return salida

    @classmethod
    def _camino_de_la_tonalidad(cls, fila) -> str:
        """Quién puso la tonalidad guardada: el motor local (por
        `engine_source`), el de trozos, el corto o las etiquetas."""
        if fila['engine_source'] == 'local_engine':
            return 'motor_local'
        fuente = fila['key_source']
        if fuente in cls.FUENTES_DEL_DSP:
            return cls.CAMINO_DEL_DSP.get(fuente, fuente)
        return 'etiquetas'

    def resumen_puesta_al_dia(self, dias: int = 30) -> Dict:
        """Lo que la PUESTA AL DÍA (`puesta_al_dia.py`) ha rehecho en los
        ordenadores, desde los eventos `puesta_al_dia` que manda el cliente
        (uno por tanda). Para leer dos cosas: que corre (aparatos, temas,
        fallos, por motor) y qué cambió — sobre todo los *closing* que dejan
        de serlo (#7) y la energía que baja en los largos de Render (#5).

          aparatos, tandas, hechos, errores, ilegibles
          por_motor   {local | render: {hechos, errores, ilegibles}}
          cambios     {energia, tipo, genero, bpm, graves: temas}
          energia     {baja, sube}: temas cuyo nivel bajó o subió
          closing     {siguen, pasan_a: {tipo: temas}}

        Recorre el cursor (la trampa del panel)."""
        conn = self._open_conn()
        try:
            aparatos = set()
            salida = {
                'aparatos': 0, 'tandas': 0,
                'hechos': 0, 'errores': 0, 'ilegibles': 0,
                'por_motor': {},
                'cambios': {},
                'energia': {'baja': 0, 'sube': 0},
                'closing': {'siguen': 0, 'pasan_a': {}},
            }

            def _n(v):
                try:
                    return max(0, int(v))
                except (TypeError, ValueError):
                    return 0

            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'puesta_al_dia' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                except (TypeError, ValueError):
                    p = {}
                if not isinstance(p, dict):
                    continue
                salida['tandas'] += 1
                if dev:
                    aparatos.add(dev)
                motor = 'local' if p.get('motor') == 'local' else 'render'
                pm = salida['por_motor'].setdefault(
                    motor, {'hechos': 0, 'errores': 0, 'ilegibles': 0})
                for k in ('hechos', 'errores', 'ilegibles'):
                    salida[k] += _n(p.get(k))
                    pm[k] += _n(p.get(k))
                cambios = p.get('cambios')
                if isinstance(cambios, dict):
                    for k, v in cambios.items():
                        k = str(k)[:16]
                        salida['cambios'][k] = salida['cambios'].get(k, 0) + _n(v)
                salida['energia']['baja'] += _n(p.get('energia_baja'))
                salida['energia']['sube'] += _n(p.get('energia_sube'))
                salida['closing']['siguen'] += _n(p.get('closing_sigue'))
                pasan = p.get('closing_a')
                if isinstance(pasan, dict):
                    for k, v in pasan.items():
                        k = str(k)[:24]
                        salida['closing']['pasan_a'][k] = (
                            salida['closing']['pasan_a'].get(k, 0) + _n(v))
            salida['aparatos'] = len(aparatos)
            return salida
        finally:
            conn.close()

    # Los eventos de las mezclas (`mezclas.dart` en el cliente).
    EVENTOS_DE_MEZCLAS = ('mezclas_apartadas', 'mezcla_identificada',
                          'mezcla_como_tema', 'mezcla_a_mano',
                          'mezcla_editada', 'mezcla_tramo',
                          'sesiones_pasadas', 'sesiones_aviso')

    def resumen_carpeta_vigilada(self, dias: int = 30) -> Dict:
        """La CARPETA VIGILADA del escritorio (`carpeta_vigilada.dart`, desde el
        2026-11-06), desde sus dos eventos: `carpeta_vigilada` ({accion:
        elegida | dejada}) y `carpeta_vigilada_entran` ({n}: temas que una
        pasada entregó al import). Para saber si alguien la usa y si le sirve.

          con_carpeta    aparatos cuyo ÚLTIMO `carpeta_vigilada` es «elegida»
          la_dejaron     aparatos cuyo último es «dejada»
          entran         temas entregados al import en los últimos `dias`
          aparatos       aparatos en los que entró algo en esos días
          pasadas        pasadas que entregaron algo

        `con_carpeta` y `la_dejaron` miran todo lo que hay en `events`, que se
        purga a los 90 días: es una cota inferior. Recorre el cursor (la trampa
        del panel)."""
        conn = self._open_conn()
        try:
            ultimo: Dict[str, str] = {}
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'carpeta_vigilada' ORDER BY id")
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                except (TypeError, ValueError):
                    p = {}
                accion = p.get('accion') if isinstance(p, dict) else None
                if dev and accion in ('elegida', 'dejada'):
                    ultimo[dev] = accion
            salida = {
                'dias': int(dias),
                'con_carpeta': sum(1 for a in ultimo.values() if a == 'elegida'),
                'la_dejaron': sum(1 for a in ultimo.values() if a == 'dejada'),
                'entran': 0, 'aparatos': 0, 'pasadas': 0,
            }
            aparatos = set()
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'carpeta_vigilada_entran' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                    n = max(0, int(p.get('n') or 0)) if isinstance(p, dict) else 0
                except (TypeError, ValueError):
                    n = 0
                if not n:
                    continue
                salida['entran'] += n
                salida['pasadas'] += 1
                if dev:
                    aparatos.add(dev)
            salida['aparatos'] = len(aparatos)
            return salida
        finally:
            conn.close()

    # Por dónde se cierra el resumen del import (`AccionDelResumen` en el
    # cliente). Lo que no esté aquí cuenta como «otra».
    ACCIONES_DEL_PRIMER_MINUTO = (
        'cerrar', 'identificar', 'repetidos', 'copias', 'mezclas', 'fallados')
    LINEAS_DEL_PRIMER_MINUTO = (
        'conocidos', 'rejillas', 'del_programa', 'repetidos', 'sin_nombre',
        'copias_exactas')

    def resumen_primer_minuto(self, dias: int = 30) -> Dict:
        """EL PRIMER MINUTO (`el_primer_minuto.dart`, desde el 2026-11-10): al
        terminar un import en el escritorio, el resumen dice lo que DJ Analyzer
        ya sabía de esos temas, y al cerrarlo manda `primer_minuto` ({temas,
        conocidos, rejillas, del_programa, sin_nombre, repetidos,
        copias_exactas, accion}). `copias_exactas` (desde el 2026-11-11) son
        FICHEROS que eran copias exactas de un tema que ya estaba y no se
        añadieron; su «Ver» cierra con `copias`.
        Para saber cuánto tiene la app que enseñar al que llega —el anzuelo
        frente a Lexicon, `COMPETENCIA.md` punto 13— y si el DJ hace algo con
        ello.

          resumenes            resúmenes cerrados en los últimos `dias`
          aparatos             aparatos que cerraron alguno
          con_algo             resúmenes con alguna línea
          temas                temas de esos imports (analizados + ya estaban)
          lineas               por línea: {resumenes: en cuántos salió,
                               temas: cuántos suma}
          repetidos_sin_saber  cerrados sin saber los repetidos (el cliente
                               manda -1: aún se buscaban, o Render no
                               contestó). No es «ninguno»
          acciones             por dónde se cerró

        Recorre el cursor (la trampa del panel)."""
        salida = {
            'dias': int(dias), 'resumenes': 0, 'aparatos': 0, 'con_algo': 0,
            'temas': 0,
            'lineas': {l: {'resumenes': 0, 'temas': 0}
                       for l in self.LINEAS_DEL_PRIMER_MINUTO},
            'repetidos_sin_saber': 0,
            'acciones': {},
        }
        aparatos = set()
        conn = self._open_conn()
        try:
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'primer_minuto' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                except (TypeError, ValueError):
                    p = {}
                if not isinstance(p, dict):
                    continue

                def num(clave):
                    try:
                        return int(p.get(clave) or 0)
                    except (TypeError, ValueError):
                        return 0

                salida['resumenes'] += 1
                if dev:
                    aparatos.add(dev)
                salida['temas'] += max(0, num('temas'))
                algo = False
                for linea in self.LINEAS_DEL_PRIMER_MINUTO:
                    n = num(linea)
                    if linea == 'repetidos' and n < 0:
                        salida['repetidos_sin_saber'] += 1
                        continue
                    if n > 0:
                        algo = True
                        salida['lineas'][linea]['resumenes'] += 1
                        salida['lineas'][linea]['temas'] += n
                if algo:
                    salida['con_algo'] += 1
                accion = p.get('accion')
                if accion not in self.ACCIONES_DEL_PRIMER_MINUTO:
                    accion = 'otra'
                salida['acciones'][accion] = salida['acciones'].get(accion, 0) + 1
            salida['aparatos'] = len(aparatos)
            return salida
        finally:
            conn.close()

    def resumen_shazam_pasada(self, dias: int = 30) -> Dict:
        """La pasada de Shazam sobre la biblioteca del Mac, desde que la ven
        todos (Ajustes → Biblioteca, 2026-11-11; antes, en el Developer
        Mode). El cliente manda `shazam_pasada` ({accion: empezada, temas} al
        empezarla, {accion: aplicada, nombres} al aplicar de una vez).

          empezadas  pasadas empezadas en los últimos `dias`
          aparatos   aparatos que la empezaron
          temas      temas que se mandaron a mirar
          aplicadas  veces que se aplicó «de una vez»
          nombres    nombres puestos así

        Recorre el cursor (la trampa del panel)."""
        salida = {'dias': int(dias), 'empezadas': 0, 'aparatos': 0, 'temas': 0,
                  'aplicadas': 0, 'nombres': 0}
        aparatos = set()
        conn = self._open_conn()
        try:
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'shazam_pasada' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                except (TypeError, ValueError):
                    continue
                if not isinstance(p, dict):
                    continue
                try:
                    if p.get('accion') == 'empezada':
                        salida['empezadas'] += 1
                        salida['temas'] += max(0, int(p.get('temas') or 0))
                        if dev:
                            aparatos.add(dev)
                    elif p.get('accion') == 'aplicada':
                        salida['aplicadas'] += 1
                        salida['nombres'] += max(0, int(p.get('nombres') or 0))
                except (TypeError, ValueError):
                    continue
            salida['aparatos'] = len(aparatos)
            return salida
        finally:
            conn.close()

    def resumen_valoraciones(self, dias: int = 30) -> Dict:
        """Cuántas veces se ha pedido la valoración en la tienda
        (`pedir_valoracion.dart`, desde el 2026-11-11): el móvil manda
        `valoracion_pedida` ({aciertos, veces}) cada vez que abre la ventana del
        sistema, tras unos aciertos de Escuchar. La tienda no dice si salió ni
        si el DJ valoró: eso se lee en App Store Connect y en Play Console, con
        estas fechas al lado.

          pedidas        peticiones en los últimos `dias`
          aparatos       aparatos a los que se les pidió
          por_plataforma {ios, android, …}: peticiones
          primera_vez    peticiones que eran la primera de ese aparato

        Recorre el cursor (la trampa del panel)."""
        salida = {'dias': int(dias), 'pedidas': 0, 'aparatos': 0,
                  'por_plataforma': {}, 'primera_vez': 0}
        aparatos = set()
        conn = self._open_conn()
        try:
            cur = conn.execute(
                "SELECT device_id, platform, props FROM events "
                "WHERE event_name = 'valoracion_pedida' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, plataforma, props in cur:
                salida['pedidas'] += 1
                if dev:
                    aparatos.add(dev)
                clave = plataforma or 'desconocida'
                salida['por_plataforma'][clave] = salida['por_plataforma'].get(clave, 0) + 1
                try:
                    p = json.loads(props) if props else {}
                    if isinstance(p, dict) and int(p.get('veces') or 0) == 1:
                        salida['primera_vez'] += 1
                except (TypeError, ValueError):
                    pass
            salida['aparatos'] = len(aparatos)
            return salida
        finally:
            conn.close()

    def resumen_cues_adoptados(self, dias: int = 30) -> Dict:
        """Los cues de la comunidad que los DJs ADOPTAN (`cues_de_la_comunidad.dart`,
        desde el 2026-11-11): en la onda del escritorio, «Adoptar» pone como
        cues suyos los puntos donde al menos dos DJs pusieron uno. El cliente
        manda `cues_adoptados` ({accion: adoptar|deshacer, cues, desde:
        barra|menu}). Lo que se quiere saber es si sirve: cuántos se adoptan y
        cuántos se deshacen al momento.

          veces         adopciones (pulsaciones)
          cues          cues adoptados
          aparatos      aparatos que adoptaron algo
          desde         {barra, menu}: adopciones por cada puerta
          deshechas     adopciones deshechas con DESHACER
          cues_deshechos

        Recorre el cursor (la trampa del panel)."""
        salida = {'dias': int(dias), 'veces': 0, 'cues': 0, 'aparatos': 0,
                  'desde': {}, 'deshechas': 0, 'cues_deshechos': 0}
        aparatos = set()
        conn = self._open_conn()
        try:
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'cues_adoptados' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                    if not isinstance(p, dict):
                        continue
                    n = int(p.get('cues') or 0)
                except (TypeError, ValueError):
                    continue
                accion = p.get('accion')
                if accion == 'adoptar':
                    salida['veces'] += 1
                    salida['cues'] += n
                    if dev:
                        aparatos.add(dev)
                    puerta = str(p.get('desde') or 'otra')
                    salida['desde'][puerta] = salida['desde'].get(puerta, 0) + 1
                elif accion == 'deshacer':
                    salida['deshechas'] += 1
                    salida['cues_deshechos'] += n
            salida['aparatos'] = len(aparatos)
            return salida
        finally:
            conn.close()

    def resumen_desfase_mp3(self, dias: int = 30) -> Dict:
        """La pasada del DESFASE DE LOS MP3 (`conversion_del_desfase.dart`,
        desde el 2026-11-11): el escritorio pasa a la base de DJ Analyzer los
        cues y la rejilla que vinieron de Rekordbox o Traktor (que en un MP3
        con etiqueta de LAME ponen el golpe ~51 ms más tarde), con copia y
        DESHACER. El cliente manda `desfase_mp3` ({accion: pasada|deshacer|
        encender, temas, anclas, cues}). Lo que se quiere saber es si alguien
        la deshace: eso diría que la medida no vale para su música.

          aparatos      aparatos que convirtieron algo
          temas         temas convertidos (suma de las pasadas)
          anclas        rejillas movidas
          cues          cues movidos
          deshechas     veces que un DJ la deshizo
          aparatos_que_deshacen
          encendidas    veces que la volvió a encender

        Recorre el cursor (la trampa del panel)."""
        salida = {'dias': int(dias), 'aparatos': 0, 'temas': 0, 'anclas': 0,
                  'cues': 0, 'deshechas': 0, 'aparatos_que_deshacen': 0,
                  'encendidas': 0}
        convierten, deshacen = set(), set()
        conn = self._open_conn()
        try:
            cur = conn.execute(
                "SELECT device_id, props FROM events "
                "WHERE event_name = 'desfase_mp3' AND day >= date('now', ?)",
                (f"-{int(dias)} days",))
            for dev, props in cur:
                try:
                    p = json.loads(props) if props else {}
                    if not isinstance(p, dict):
                        continue
                    temas = int(p.get('temas') or 0)
                    anclas = int(p.get('anclas') or 0)
                    cues = int(p.get('cues') or 0)
                except (TypeError, ValueError):
                    continue
                accion = p.get('accion')
                if accion == 'pasada':
                    salida['temas'] += temas
                    salida['anclas'] += anclas
                    salida['cues'] += cues
                    if dev:
                        convierten.add(dev)
                elif accion == 'deshacer':
                    salida['deshechas'] += 1
                    if dev:
                        deshacen.add(dev)
                elif accion == 'encender':
                    salida['encendidas'] += 1
            salida['aparatos'] = len(convierten)
            salida['aparatos_que_deshacen'] = len(deshacen)
            return salida
        finally:
            conn.close()

    def resumen_mezclas(self, dias: int = 30) -> Dict:
        """Las MEZCLAS del escritorio (`mezclas.dart`, desde el 2026-11-03):
        un fichero con muchos temas pinchados seguidos, que el import aparta
        en vez de analizarlo como un tema, y su tracklist sacado del FICHERO
        con Shazam. Desde los eventos del cliente:

          mezclas_apartadas    uno por import que apartó alguna
          mezcla_identificada  uno por identificación que corrió
          mezcla_como_tema     «Analizar como tema»: la regla se equivocó
          mezcla_a_mano        el DJ la añadió (biblioteca o fichero)
          mezcla_editada       el DJ cambió una línea del tracklist (moverla,
                               marcar un comienzo, quitarla, ponerle nombre;
                               desde el 2026-11-05)
          mezcla_tramo         el DJ pasó un tramo por Shazam (2026-11-05)
          sesiones_pasadas     sesiones partidas en pistas que estaban como
                               temas y el DJ pasó a SETS GRABADOS, desde la
                               búsqueda de Ajustes o el clic derecho en una
                               carpeta (2026-11-11). Las que aparta el import
                               van en `apartadas.por_motivo.partes`.
          sesiones_aviso       el aviso de la biblioteca «Hay N sesiones
                               partidas en pistas» ({accion: visto | revisar
                               | ahora_no, n}; desde el 2026-11-19). Lo que
                               se pasa desde él sale en `sesiones_pasadas`
                               con `desde: aviso`.

        Devuelve:
          dias, aparatos
          apartadas      {nuevas, ya_estaban, aparatos, por_motivo}
          como_tema      {total, por_motivo}
          a_mano         {total, desde}
          identificadas  {corridas, aparatos, por_corte, trozos, con_tema,
                          temas_por_hora, segundos_por_hora}
          editadas       {total, aparatos, por_que}
          tramos         {total, aparatos, reconocidos, seguros, por_resultado}
                         (`seguros`: el tema que dio avanzaba con la mezcla
                         en dos trozos o más; desde el 2026-11-05)
          sesiones_pasadas {veces, aparatos, sesiones, pistas, fallidas,
                         largos, desde} (desde el 2026-11-11; `largos`, los
                         temas de 20 min o más que pasaron, desde el
                         2026-11-20)
          sesiones_aviso {visto, revisar, ahora_no, aparatos_visto,
                         aparatos_revisar} (desde el 2026-11-19)

        `temas_por_hora` sale de las que TERMINARON (una parada a medias no
        dice cuántos temas tiene la mezcla) y `segundos_por_hora` de las que
        terminaron de una vez (`seguia` falso: la que siguió donde se quedó
        tardó solo lo que le faltaba). `como_tema` frente a `apartadas` es
        cuánto se equivoca la regla, por motivo. Recorre el cursor (la trampa
        del panel)."""
        def _n(v):
            try:
                return max(0, int(v))
            except (TypeError, ValueError):
                return 0

        conn = self._open_conn()
        try:
            aparatos, de_apartadas, de_identificadas = set(), set(), set()
            apartadas = {'nuevas': 0, 'ya_estaban': 0, 'aparatos': 0,
                         'por_motivo': {}}
            como_tema = {'total': 0, 'por_motivo': {}}
            a_mano = {'total': 0, 'desde': {}}
            ident = {'corridas': 0, 'aparatos': 0, 'por_corte': {},
                     'trozos': 0, 'con_tema': 0,
                     'temas_por_hora': None, 'segundos_por_hora': None}
            editadas = {'total': 0, 'aparatos': 0, 'por_que': {}}
            tramos = {'total': 0, 'aparatos': 0, 'reconocidos': 0,
                      'seguros': 0, 'por_resultado': {}}
            de_editadas, de_tramos = set(), set()
            pasadas = {'veces': 0, 'aparatos': 0, 'sesiones': 0, 'pistas': 0,
                       'fallidas': 0, 'largos': 0, 'desde': {}}
            de_pasadas = set()
            aviso = {'visto': 0, 'revisar': 0, 'ahora_no': 0,
                     'aparatos_visto': 0, 'aparatos_revisar': 0}
            de_aviso_visto, de_aviso_revisar = set(), set()
            temas_hechas = minutos_hechas = 0
            segundos_de_una = minutos_de_una = 0
            marcas = ','.join('?' * len(self.EVENTOS_DE_MEZCLAS))
            cur = conn.execute(
                "SELECT device_id, event_name, props FROM events "
                f"WHERE event_name IN ({marcas}) AND day >= date('now', ?)",
                (*self.EVENTOS_DE_MEZCLAS, f"-{int(dias)} days"))
            for dev, nombre, props in cur:
                # Un evento ilegible no cuenta: no se sabe ni qué corrida fue.
                try:
                    p = json.loads(props) if props else {}
                except (TypeError, ValueError):
                    continue
                if not isinstance(p, dict):
                    continue
                if dev:
                    aparatos.add(dev)
                if nombre == 'mezclas_apartadas':
                    if dev:
                        de_apartadas.add(dev)
                    apartadas['nuevas'] += _n(p.get('nuevas'))
                    apartadas['ya_estaban'] += _n(p.get('ya_estaban'))
                    for k, v in p.items():
                        if str(k).startswith('por_'):
                            m = str(k)[4:16]
                            apartadas['por_motivo'][m] = (
                                apartadas['por_motivo'].get(m, 0) + _n(v))
                elif nombre == 'mezcla_como_tema':
                    como_tema['total'] += 1
                    m = str(p.get('motivo') or '?')[:16]
                    como_tema['por_motivo'][m] = como_tema['por_motivo'].get(m, 0) + 1
                elif nombre == 'mezcla_a_mano':
                    a_mano['total'] += 1
                    d = str(p.get('desde') or '?')[:16]
                    a_mano['desde'][d] = a_mano['desde'].get(d, 0) + 1
                elif nombre == 'mezcla_editada':
                    if dev:
                        de_editadas.add(dev)
                    editadas['total'] += 1
                    q = str(p.get('que') or '?')[:20]
                    editadas['por_que'][q] = editadas['por_que'].get(q, 0) + 1
                elif nombre == 'sesiones_pasadas':
                    if dev:
                        de_pasadas.add(dev)
                    pasadas['veces'] += 1
                    pasadas['sesiones'] += _n(p.get('sesiones'))
                    pasadas['pistas'] += _n(p.get('pistas'))
                    pasadas['fallidas'] += _n(p.get('fallidas'))
                    # Los temas de 20 min o más pasados a mezcla (2026-11-20).
                    # `sesiones` los cuenta ya: es el total de mezclas.
                    pasadas['largos'] += _n(p.get('largos'))
                    d = str(p.get('desde') or '?')[:16]
                    pasadas['desde'][d] = (pasadas['desde'].get(d, 0)
                                           + _n(p.get('sesiones')))
                elif nombre == 'sesiones_aviso':
                    acc = str(p.get('accion') or '')
                    if acc in ('visto', 'revisar', 'ahora_no'):
                        aviso[acc] += 1
                    if dev and acc == 'visto':
                        de_aviso_visto.add(dev)
                    if dev and acc == 'revisar':
                        de_aviso_revisar.add(dev)
                elif nombre == 'mezcla_tramo':
                    if dev:
                        de_tramos.add(dev)
                    tramos['total'] += 1
                    res = str(p.get('resultado') or '?')[:16]
                    tramos['por_resultado'][res] = (
                        tramos['por_resultado'].get(res, 0) + 1)
                    if res == 'reconocido':
                        tramos['reconocidos'] += 1
                        if p.get('seguro') is True:
                            tramos['seguros'] += 1
                else:  # mezcla_identificada
                    if dev:
                        de_identificadas.add(dev)
                    ident['corridas'] += 1
                    corte = str(p.get('corte') or '?')[:16]
                    ident['por_corte'][corte] = ident['por_corte'].get(corte, 0) + 1
                    ident['trozos'] += _n(p.get('trozos'))
                    ident['con_tema'] += _n(p.get('con_tema'))
                    if corte == 'hecha':
                        temas_hechas += _n(p.get('temas'))
                        minutos_hechas += _n(p.get('minutos'))
                        if not p.get('seguia'):
                            segundos_de_una += _n(p.get('segundos'))
                            minutos_de_una += _n(p.get('minutos'))
            if minutos_hechas:
                ident['temas_por_hora'] = round(temas_hechas * 60 / minutos_hechas, 1)
            if minutos_de_una:
                ident['segundos_por_hora'] = round(segundos_de_una * 60 / minutos_de_una)
            apartadas['aparatos'] = len(de_apartadas)
            ident['aparatos'] = len(de_identificadas)
            editadas['aparatos'] = len(de_editadas)
            tramos['aparatos'] = len(de_tramos)
            pasadas['aparatos'] = len(de_pasadas)
            aviso['aparatos_visto'] = len(de_aviso_visto)
            aviso['aparatos_revisar'] = len(de_aviso_revisar)
            return {
                'dias': int(dias),
                'aparatos': len(aparatos),
                'apartadas': apartadas,
                'como_tema': como_tema,
                'a_mano': a_mano,
                'identificadas': ident,
                'editadas': editadas,
                'tramos': tramos,
                'sesiones_pasadas': pasadas,
                'sesiones_aviso': aviso,
            }
        finally:
            conn.close()

    # Lo que decide en Render el camino por trozos (`CHUNK_ANALYSIS_THRESHOLD`).
    UMBRAL_DEL_CAMINO_POR_TROZOS = 240

    # Los tramos de duración del reparto de rasgos. 4 minutos es donde Render
    # pasa al camino por trozos (`CHUNK_ANALYSIS_THRESHOLD`); 5, donde
    # `classify_track_type` empieza a sumar a *closing* con un outro.
    TRAMOS_DE_DURACION = (('hasta_4min', 240), ('4_a_5min', 300), ('mas_de_5min', None))

    def rasgos_por_camino(self, dias_recientes: int = 30) -> Dict:
        """La energía y el tipo de tema que da el DSP, por CAMINO (corto,
        trozos, motor local) y por tramo de duración (#5 y #7 de PENDING,
        2026-10-07).

        Para dos cosas: comprobar con datos de verdad que la energía de los
        temas largos de Render salía un nivel arriba y deja de salir (el motor
        local analiza los largos por el camino corto, así que sus «más de 5
        min» son la comparación justa con los de trozos), y ver cuánto
        *closing* sale y dónde antes de decidir qué significa (#7). Lo
        reciente (`analyzed_at` en los últimos `dias_recientes`) va aparte:
        es el DSP de hoy.

        Sin leer `analysis_json`, que es lo caro (~2 KB por fila: 0,6 s por
        cada 40.000 temas contra 0,09 s solo con columnas). El camino sale de
        quién lo calculó (`engine_source`) y, en Render, de la duración, que
        es lo que lo decide (`CHUNK_ANALYSIS_THRESHOLD`). Lo del motor local
        anterior a que se sellara `engine_source` cae por duración: en el
        total, no en lo reciente. Si el tema tiene outro solo se mira en lo
        reciente, con `instr` (el `has_outro` de antes salía de otro detector
        de estructura). Fuera las filas con BPM 0: el fallback de un análisis
        fallido y las que siembra Escuchar llevan energía y tipo de relleno.
        """
        desde = (datetime.utcnow() - timedelta(days=dias_recientes)).isoformat()
        (t1, s1), (t2, s2), (t3, _) = self.TRAMOS_DE_DURACION
        salida = {'dias_recientes': dias_recientes, 'total': {}, 'recientes': {}}
        conn = self._open_conn()
        try:
            try:
                cur = conn.execute(
                    "SELECT"
                    "  CASE WHEN engine_source = 'local_engine' THEN 'motor_local'"
                    "       WHEN duration > ? THEN 'trozos' ELSE 'corto' END AS camino,"
                    "  CASE WHEN COALESCE(duration, 0) <= ? THEN ?"
                    "       WHEN duration <= ? THEN ? ELSE ? END AS tramo,"
                    "  energy_dj AS energia, COALESCE(track_type, '') AS tipo,"
                    "  COALESCE(analyzed_at, '') >= ? AS reciente,"
                    "  COUNT(*) AS n"
                    # `+bpm`: sin el más, SQLite entra por `idx_bpm` y va al
                    # disco fila a fila; aquí se recorre la tabla una vez.
                    " FROM tracks WHERE +bpm > 0 GROUP BY 1, 2, 3, 4, 5",
                    (s1, s1, t1, s2, t2, t3, desde))
                filas = cur.fetchall()
                # El outro, aparte y solo en lo reciente (por el índice de
                # `analyzed_at`): nombrar `analysis_json` en la consulta de
                # arriba la hacía casi tres veces más lenta aunque no se
                # evaluara.
                outros = {(r['camino'], r['tramo']): r['n'] for r in conn.execute(
                    "SELECT"
                    "  CASE WHEN engine_source = 'local_engine' THEN 'motor_local'"
                    "       WHEN duration > ? THEN 'trozos' ELSE 'corto' END AS camino,"
                    "  CASE WHEN COALESCE(duration, 0) <= ? THEN ?"
                    "       WHEN duration <= ? THEN ? ELSE ? END AS tramo,"
                    "  COUNT(*) AS n"
                    # `+bpm`, para que entre por el índice de `analyzed_at` y
                    # no por el de BPM, que es toda la tabla.
                    " FROM tracks WHERE analyzed_at >= ? AND +bpm > 0"
                    "  AND (instr(analysis_json, '\"has_outro\": true') > 0"
                    "       OR instr(analysis_json, '\"has_outro\":true') > 0)"
                    " GROUP BY 1, 2",
                    (s1, s1, t1, s2, t2, t3, desde))}
            except sqlite3.OperationalError:
                return salida
            for r in filas:
                n = r['n']
                for clave in ('total', 'recientes') if r['reciente'] else ('total',):
                    g = salida[clave].setdefault(r['camino'], {}).setdefault(
                        r['tramo'], {'temas': 0, 'energia': {}, 'tipos': {},
                                     'energia_media': None,
                                     '_suma': 0, '_con_energia': 0})
                    g['temas'] += n
                    if r['energia'] is not None:
                        nivel = str(int(r['energia']))
                        g['energia'][nivel] = g['energia'].get(nivel, 0) + n
                        g['_suma'] += int(r['energia']) * n
                        g['_con_energia'] += n
                    tipo = r['tipo'] or 'sin_tipo'
                    g['tipos'][tipo] = g['tipos'].get(tipo, 0) + n
                    if clave == 'recientes':
                        g['con_outro'] = outros.get((r['camino'], r['tramo']), 0)
        finally:
            conn.close()
        for clave in ('total', 'recientes'):
            for tramos in salida[clave].values():
                for g in tramos.values():
                    if g['_con_energia']:
                        g['energia_media'] = round(g['_suma'] / g['_con_energia'], 2)
                    del g['_suma'], g['_con_energia']
        return salida

    def lo_importado_de(self, fingerprints, exacta: Optional[str] = None) -> Dict:
        """Lo que los programas de DJ dicen de estas huellas (las versiones de
        un mismo sonido), listo para competir en el ranking.

        Con UN voto basta (decisión owner 2026-09-26: «con que se detecte una
        vez es suficiente»). Si discrepan, gana el valor con más CUENTAS; a
        igualdad, el programa de más rango.

        La rejilla (`first_beat`) solo sale de la huella `exacta`, nunca de
        otra versión del cluster: dos codificaciones del mismo audio no
        empiezan en la misma muestra (el retardo del codificador MP3 son
        ~25 ms), así que el primer beat de una no vale para la otra. El BPM y
        la tonalidad sí valen.

        Devuelve {} o un dict con `bpm`/`bpm_source`[/`first_beat`] y
        `key`/`camelot`/`key_source`.
        """
        from analysis_ranking import get_source_priority
        fps = [f for f in dict.fromkeys(fingerprints or []) if f]
        if not fps:
            return {}
        marcas = ','.join('?' * len(fps))
        conn = self._open_conn()
        try:
            filas = conn.execute(
                'SELECT fingerprint, field, value, camelot, first_beat, source, '
                f'device_id, updated_at FROM imported_values '
                f'WHERE fingerprint IN ({marcas})',
                fps,
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()
        if not filas:
            return {}

        cuentas = self.cuentas_de_votantes(f['device_id'] for f in filas)
        salida = {}
        for campo in ('bpm', 'key'):
            votos = [
                (f['device_id'], f['updated_at'],
                 (f['value'], f['source'], f['camelot'],
                  f['first_beat'] if f['fingerprint'] == exacta else None))
                for f in filas if f['field'] == campo
            ]
            if not votos:
                continue
            grupos = {}
            for valor, fuente, camelot, primer in _un_voto_por_cuenta(
                    votos, cuentas).values():
                g = grupos.setdefault(valor, {'n': 0, 'fuente': fuente,
                                              'camelot': camelot,
                                              'primer': None})
                g['n'] += 1
                if get_source_priority(fuente) > get_source_priority(g['fuente']):
                    g['fuente'] = fuente
                g['primer'] = g['primer'] or primer
            valor, g = max(
                grupos.items(),
                key=lambda kv: (kv[1]['n'], get_source_priority(kv[1]['fuente']),
                                kv[0]),
            )
            if campo == 'bpm':
                salida['bpm'] = float(valor)
                salida['bpm_source'] = g['fuente']
                if g['primer']:
                    salida['first_beat'] = g['primer']
            else:
                salida['key'] = valor
                salida['key_source'] = g['fuente']
                if g['camelot']:
                    salida['camelot'] = g['camelot']
        return salida

    # ==================== COMMUNITY BEAT GRID ====================

    def submit_beat_grid_correction(self, fingerprint: str, device_id: str,
                                     bpm_adjust: float, beat_offset: float,
                                     original_bpm: float):
        """Guarda o actualiza la correccion de beat grid de un DJ"""
        fingerprint = self.canonical_community_key(fingerprint)
        from datetime import datetime
        now = datetime.utcnow().isoformat()
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                INSERT INTO beat_grid_corrections (fingerprint, device_id, bpm_adjust, beat_offset, original_bpm, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(fingerprint, device_id) DO UPDATE SET
                    bpm_adjust = excluded.bpm_adjust,
                    beat_offset = excluded.beat_offset,
                    original_bpm = excluded.original_bpm,
                    updated_at = excluded.updated_at
            ''', (fingerprint, device_id, bpm_adjust, beat_offset, original_bpm, now, now))
            conn.commit()
        finally:
            conn.close()

    def get_community_beat_grid(self, fingerprint: str) -> Dict:
        """La corrección de rejilla de la comunidad, SOLO si la comparten
        tres cuentas.

        Es un cambio hecho a mano, y la regla del owner (2026-09-26) para
        todo cambio manual que llega a otros es: «un DJ puede estar
        equivocado, pero tres no». Hasta ese día aquí bastaba con UNA: el
        cliente aplicaba cualquier corrección con `contributors > 0`, y
        `validated` pedía dos aparatos (no cuentas) sin mirar siquiera si
        decían lo mismo — se promediaban +0,5 y +0,9 BPM y salía +0,7, que no
        era de nadie.

        Ahora: un voto por CUENTA (el más reciente de sus aparatos), se busca
        el grupo más grande de correcciones que COINCIDEN (mismo BPM final a
        ±0,02 y misma fase a ±5 ms) y solo si ese grupo llega a tres se
        devuelve su media. Si no llega, el ajuste va a CERO: los clientes ya
        publicados aplican cualquier ajuste distinto de cero que les llegue,
        así que callarlo aquí es lo único que los frena.
        """
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT device_id, bpm_adjust, beat_offset, original_bpm, '
                "COALESCE(updated_at, created_at, '') AS cuando "
                'FROM beat_grid_corrections WHERE fingerprint = ?',
                (fingerprint,),
            )
            filas = c.fetchall()
        finally:
            conn.close()

        cuentas = self.cuentas_de_votantes(r['device_id'] for r in filas)
        correcciones = list(_un_voto_por_cuenta(
            ((r['device_id'], r['cuando'],
              (r['bpm_adjust'] or 0.0, r['beat_offset'] or 0.0,
               r['original_bpm'] or 0.0))
             for r in filas),
            cuentas,
        ).values())
        grupo = _grupo_que_coincide(correcciones)
        if len(grupo) >= MIN_CUENTAS_CAMBIO_MANUAL:
            n = len(grupo)
            return {
                'bpm_adjust': round(sum(g[0] for g in grupo) / n, 4),
                'beat_offset': round(sum(g[1] for g in grupo) / n, 6),
                'contributors': n,
                'validated': True,
                'original_bpm': round(sum(g[2] for g in grupo) / n, 2),
            }
        return {
            'bpm_adjust': 0.0,
            'beat_offset': 0.0,
            'contributors': len(grupo),
            'validated': False,
        }

    def get_community_beat_grids(self, fingerprints) -> Dict[str, Dict]:
        """`get_community_beat_grid` para un LOTE, y solo lo VALIDADO: {huella
        -> rejilla} de las que tres cuentas comparten. Lo pide el import de
        escritorio, que hasta el 2026-10-06 hacía un GET por tema nuevo — con
        el pre-check acertando, cientos seguidos y sin esperar a ninguno.

        Casi ninguna huella tiene correcciones: una consulta (por el índice de
        `fingerprint, device_id`) dice cuáles, y el cálculo por cuenta solo se
        hace para esas."""
        fps = [f for f in dict.fromkeys(fingerprints or []) if f]
        if not fps:
            return {}
        canon = self.canonical_community_keys(fps)
        claves = list(dict.fromkeys(canon.values()))
        conn = self._open_conn()
        try:
            con_algo = set()
            for i in range(0, len(claves), 400):
                trozo = claves[i:i + 400]
                con_algo.update(r[0] for r in conn.execute(
                    'SELECT DISTINCT fingerprint FROM beat_grid_corrections '
                    f'WHERE fingerprint IN ({",".join("?" * len(trozo))})', trozo))
        finally:
            conn.close()
        salida = {}
        calculadas = {}
        for fp in fps:
            clave = canon.get(fp, fp)
            if clave not in con_algo:
                continue
            if clave not in calculadas:
                calculadas[clave] = self.get_community_beat_grid(clave)
            rejilla = calculadas[clave]
            if rejilla.get('validated'):
                salida[fp] = rejilla
        return salida

    # ==================== COMMUNITY OVERRIDES GENERICOS (Fase 4) ====================
    # Sistema unificado para CUALQUIER campo categorico: track_type, key,
    # camelot, genre, subgenre. Mismas reglas de consensus (>=3 votos al
    # winner, supera al 2do por >=2). Whitelist por campo en main.py.

    @staticmethod
    def hash_ip(ip: str) -> str:
        """Hash corto y estable de una IP. Agrupa sin identificar."""
        import hashlib as _h
        return _h.sha256((ip or '').encode()).hexdigest()[:16]

    def register_vote_source(self, ip_hash: str, fingerprint: str,
                             device_id: str, registered: Optional[bool] = None) -> int:
        """Registra que `ip_hash` ha votado `fingerprint` como `device_id` y
        devuelve cuantas identidades DISTINTAS lleva usadas esa IP para ese
        track (incluida esta).

        Base de la mitigacion SEC-12: un usuario real vota un track concreto
        desde uno o dos dispositivos; alguien fabricando consenso necesita
        tres o mas identidades. Ver `community_vote_sources` en init_db.

        `registered` es solo OBSERVACION (fase 1): dice si ese device_id estaba
        en `user_devices` al votar. None = no se pudo comprobar. No influye en
        el conteo ni en el corte; alimenta `vote_registration_stats`.
        """
        if not ip_hash or not fingerprint or not device_id:
            return 0
        from datetime import datetime
        fingerprint = self.canonical_community_key(fingerprint)
        reg = None if registered is None else (1 if registered else 0)
        conn = self._open_conn()
        try:
            conn.execute(
                'INSERT OR IGNORE INTO community_vote_sources '
                '(ip_hash, fingerprint, device_id, created_at, registered) '
                'VALUES (?, ?, ?, ?, ?)',
                (ip_hash, fingerprint, device_id, datetime.utcnow().isoformat(), reg),
            )
            # Si la fila ya existia (voto repetido) el INSERT no hace nada, pero
            # el estado de registro SI puede haber cambiado: el usuario pudo
            # vincular el device despues de su primer voto. Se refresca cuando
            # tenemos dato, nunca se pisa un valor conocido con NULL.
            if reg is not None:
                conn.execute(
                    'UPDATE community_vote_sources SET registered = ? '
                    'WHERE ip_hash = ? AND fingerprint = ? AND device_id = ? '
                    'AND (registered IS NULL OR registered != ?)',
                    (reg, ip_hash, fingerprint, device_id, reg),
                )
            conn.commit()
            row = conn.execute(
                'SELECT COUNT(DISTINCT device_id) FROM community_vote_sources '
                'WHERE ip_hash = ? AND fingerprint = ?',
                (ip_hash, fingerprint),
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def vote_registration_stats(self, days: int = 30) -> dict:
        """Cuantas identidades votantes estaban registradas en `user_devices`.

        El dato que decide la fase 2 de SEC-12: si se exige registro para votar,
        `unregistered` es EXACTAMENTE la gente que se queda fuera. Con esto se
        decide con numeros, no a ojo.
        """
        from datetime import datetime, timedelta
        since = (datetime.utcnow() - timedelta(days=days)).isoformat()
        conn = self._open_conn()
        try:
            row = conn.execute(
                'SELECT '
                '  SUM(CASE WHEN registered = 1 THEN 1 ELSE 0 END), '
                '  SUM(CASE WHEN registered = 0 THEN 1 ELSE 0 END), '
                '  SUM(CASE WHEN registered IS NULL THEN 1 ELSE 0 END) '
                'FROM community_vote_sources WHERE created_at >= ?',
                (since,),
            ).fetchone()
            reg, unreg, unknown = (int(v or 0) for v in (row or (0, 0, 0)))
            conocidos = reg + unreg
            return {
                'days': days,
                'registered': reg,
                'unregistered': unreg,
                'unknown': unknown,
                # % sobre los que SI se pudieron comprobar; con 0 comprobados no
                # se inventa un 0% que se leeria como "no hay problema".
                'unregistered_pct': (round(100.0 * unreg / conocidos, 1)
                                     if conocidos else None),
            }
        finally:
            conn.close()

    def submit_community_override(
        self, fingerprint: str, device_id: str, field: str, value: str,
    ) -> None:
        """Voto/cambia voto de un device sobre un campo de un track.

        PK (fingerprint, device_id, field) -> un device puede votar 1 campo
        1 vez por track; segundo POST sobreescribe (cambio de opinion).
        """
        fingerprint = self.canonical_community_key(fingerprint)
        from datetime import datetime
        now = datetime.utcnow().isoformat()
        conn = self._open_conn()
        try:
            conn.execute('''
                INSERT INTO community_overrides
                    (fingerprint, device_id, field, value, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(fingerprint, device_id, field) DO UPDATE SET
                    value = excluded.value,
                    created_at = excluded.created_at
            ''', (fingerprint, device_id, field, value, now))
            conn.commit()
        finally:
            conn.close()

    def get_community_consensus(
        self, fingerprint: str, field: str,
    ) -> Optional[Dict]:
        """Devuelve consensus si los votos son inequivocos para (fp, field).

        Reglas (mismas que Fase 2):
          - >= 3 votos totales al winner.
          - winner supera al 2do por >= 2 votos.
        """
        distribution = self.get_community_votes(fingerprint, field)
        if not distribution:
            return None

        total = sum(distribution.values())
        ranking = list(distribution.items())
        winner_value, winner_votes = ranking[0]
        second_votes = ranking[1][1] if len(ranking) > 1 else 0

        if winner_votes < 3:
            return None
        if winner_votes - second_votes < 2:
            return None

        return {
            'value': winner_value,
            'votes': winner_votes,
            'total': total,
            'distribution': distribution,
        }

    def get_community_consensus_numeric(
        self, fingerprint: str, field: str, threshold: int = 3,
    ) -> Dict:
        """Calcula consensus numerico (Fase 5) usando MEDIANA.

        A diferencia del consensus categorico (Fase 4) que usa MODA + tiebreak,
        este metodo asume que los valores son numericos y calcula la mediana
        sobre todos los votos del campo. La normalizacion previa la hace el
        endpoint POST (ej. BPM colapsado al rango [60, 180] via bpm_utils).

        Args:
            fingerprint: hash del track
            field: 'bpm' o 'energy'
            threshold: minimo de votos para tener consensus (default 3)

        Returns:
            {
                'consensus': float | int | None,  # mediana si N >= threshold
                'consensus_votes': int,            # = total_voters si hay consensus
                'votes_distribution': {value_str: count},
                'total_voters': int
            }

        Notas:
        - Para `bpm` redondeamos a 1 decimal (alineado con bpm_utils).
        - Para `energy` redondeamos a entero (escala DJ 1-10).
        - Si algun valor no parsea a float se ignora (defensivo, los votos
          deberian estar normalizados por _validate_community_field).
        """
        distribution = self.get_community_votes(fingerprint, field)
        total_voters = sum(distribution.values())

        if total_voters < threshold:
            return {
                'consensus': None,
                'consensus_votes': 0,
                'votes_distribution': distribution,
                'total_voters': total_voters,
            }

        # Expandir a lista de floats respetando los conteos.
        flat_values: List[float] = []
        for value_str, count in distribution.items():
            try:
                parsed = float(value_str)
            except (TypeError, ValueError):
                # Voto malformado en BD: ignorar pero no romper.
                continue
            flat_values.extend([parsed] * int(count))

        if not flat_values or len(flat_values) < threshold:
            return {
                'consensus': None,
                'consensus_votes': 0,
                'votes_distribution': distribution,
                'total_voters': total_voters,
            }

        median_value = statistics.median(flat_values)
        if field == 'bpm':
            consensus_value: Any = round(float(median_value), 1)
        elif field == 'energy':
            consensus_value = int(round(median_value))
        else:
            consensus_value = round(float(median_value), 2)

        return {
            'consensus': consensus_value,
            'consensus_votes': total_voters,
            'votes_distribution': distribution,
            'total_voters': total_voters,
        }

    def get_community_votes(self, fingerprint: str, field: str) -> Dict:
        """Reparto de votos por (fp, field), del más votado al menos. Siempre
        devuelve dict.

        Un voto por CUENTA (sync.db), no por aparato: el DJ con escritorio y
        móvil es una opinión, no dos. Si dos aparatos de la misma cuenta votan
        distinto, vale el más reciente. Es la base de los dos consensos
        (`get_community_consensus` y el numérico), así que cuentan igual.
        """
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            rows = conn.execute('''
                SELECT device_id, created_at, value
                FROM community_overrides
                WHERE fingerprint = ? AND field = ?
            ''', (fingerprint, field)).fetchall()
        finally:
            conn.close()
        filas = [(r['device_id'], r['created_at'], r['value']) for r in rows]
        cuentas = self.cuentas_de_votantes(d for d, _, _ in filas)
        return _reparto(_un_voto_por_cuenta(filas, cuentas))

    def delete_community_override(
        self, fingerprint: str, device_id: str, field: str,
    ) -> bool:
        """Retira el voto de un device sobre (fingerprint, field).

        Idempotente: si el voto no existia, devuelve False (no fue eliminado
        pero no es un error). Asi el cliente puede llamar 'retirar voto' sin
        chequear previamente si voto.

        Returns:
            True si se elimino un row, False si no habia voto previo.
        """
        fingerprint = self.canonical_community_key(fingerprint)
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('''
                DELETE FROM community_overrides
                WHERE fingerprint = ? AND device_id = ? AND field = ?
            ''', (fingerprint, device_id, field))
            deleted = c.rowcount > 0
            conn.commit()
            return deleted
        finally:
            conn.close()

    # ==================== TRACK TYPE WRAPPERS (Fase 2 backwards-compat) ====================
    # Mantenidos como wrappers de los genéricos arriba. Asi el codigo legacy
    # de main.py + clientes Flutter pre-Fase 4 siguen funcionando sin cambios.

    def submit_track_type_override(self, fingerprint: str, device_id: str, track_type: str) -> None:
        """Wrapper legacy: delega a submit_community_override(field='track_type')."""
        self.submit_community_override(fingerprint, device_id, 'track_type', track_type)

    def get_track_type_consensus(self, fingerprint: str) -> Optional[Dict]:
        """Wrapper legacy: delega a get_community_consensus(field='track_type').

        Reformatea la respuesta para mantener la shape historica de Fase 2
        (key 'type' en lugar de 'value').
        """
        consensus = self.get_community_consensus(fingerprint, 'track_type')
        if not consensus:
            return None
        return {
            'type': consensus['value'],
            'votes': consensus['votes'],
            'total': consensus['total'],
            'distribution': consensus['distribution'],
        }

    def get_track_type_votes(self, fingerprint: str) -> Dict:
        """Wrapper legacy: delega a get_community_votes(field='track_type')."""
        return self.get_community_votes(fingerprint, 'track_type')

    # ==================== AUDD AUTO-TRIGGER LOG ====================

    def log_audd_call(self, fingerprint: str, success: bool,
                      artist: Optional[str] = None,
                      title: Optional[str] = None,
                      source: str = 'analyze',
                      device_id: Optional[str] = None,
                      reason: Optional[str] = None,
                      origen: Optional[str] = None,
                      sesion: Optional[str] = None,
                      variante: Optional[str] = None,
                      ms: Optional[int] = None,
                      motor: Optional[str] = None) -> Optional[int]:
        """Registra una llamada AudD (incluso fallidas) para honrar cooldown/cap
        y para CONTABILIDAD real del gasto por via. `source`:
          - 'analyze'   → auto-trigger de /analyze (cuenta para AUDD_DAILY_CAP).
          - 'recognize' → Escuchar (/recognize); cuenta para el cap por device.
          - 'identify'  → /identify manual (solo visibilidad).
        Antes solo se logueaba 'analyze' → el panel infravaloraba el gasto.

        `reason` explica el DESENLACE cuando se conoce ('matched' / 'no_match' /
        'audio_unusable'); ver el comentario del ALTER en _init_db. Opcional:
        las vias que no lo distinguen lo dejan a None.

        `origen` y `sesion` solo los pone /recognize: quien llamo (Escuchar,
        portada, editar) y a que pulsacion pertenece. `variante` y `ms`, solo
        Escuchar: como se hizo la pulsacion y lo que tardo hasta AudD. `motor`,
        solo en el marcador de sesion: quien la resolvio ('audd' / 'shazam').
        Ver el ALTER. Devuelve el id de la fila (para `apuntar_ficha`)."""
        if not fingerprint:
            return None
        conn = self._open_conn()
        try:
            cur = conn.execute(
                'INSERT INTO audd_call_log '
                '(fingerprint, called_at, success, artist, title, source, '
                'device_id, reason, origen, sesion, variante, ms, motor) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (fingerprint, time.time(), 1 if success else 0, artist, title,
                 source, device_id, reason, origen, sesion, variante, ms,
                 motor),
            )
            conn.commit()
            fila = cur.lastrowid
        finally:
            conn.close()
        if self.al_apuntar_audd is not None:
            try:
                self.al_apuntar_audd()
            except Exception:  # noqa: BLE001 - avisar nunca tumba el apunte
                pass
        return fila

    def apuntar_ficha(self, fila: Optional[int], con_ficha: bool) -> None:
        """Si el acierto de Escuchar de ese marcador salio con la ficha de la
        comunidad. Se apunta despues del marcador porque la ficha se busca
        despues de AudD (el `ms` del marcador es hasta AudD, sin ficha)."""
        if not fila:
            return
        conn = self._open_conn()
        try:
            conn.execute('UPDATE audd_call_log SET con_ficha = ? WHERE id = ?',
                         (1 if con_ficha else 0, fila))
            conn.commit()
        finally:
            conn.close()

    # ==================== AudD DE LOS MOTORES LOCALES ====================

    _VIAS_AUDD = ('analyze', 'recognize', 'identify')

    def cuentas_audd_por_dia(self, desde_ts: float) -> List[Dict]:
        """Llamadas a AudD de ESTA BD por día y vía desde [desde_ts]. Sin los
        marcadores de sesión de Escuchar, que no son llamadas."""
        conn = self._open_conn()
        try:
            filas = conn.execute(
                "SELECT date(called_at, 'unixepoch') AS dia, "
                "COALESCE(source, 'analyze') AS s, COUNT(*) AS n, "
                "COALESCE(SUM(success), 0) AS ok FROM audd_call_log "
                "WHERE called_at >= ? AND "
                "(source IS NULL OR source != 'recognize_session') "
                "GROUP BY dia, s", (desde_ts,)).fetchall()
            return [{'dia': f['dia'], 'source': f['s'], 'llamadas': f['n'],
                     'aciertos': f['ok']} for f in filas
                    if f['s'] in self._VIAS_AUDD]
        finally:
            conn.close()

    def guardar_audd_motor_local(self, motor_id: str, dias: List[Dict]) -> int:
        """Guarda los totales de un motor local (sustituye, no suma)."""
        from datetime import datetime
        ahora = datetime.utcnow().isoformat()
        conn = self._open_conn()
        try:
            conn.executemany(
                'INSERT OR REPLACE INTO audd_motor_local '
                '(dia, source, motor_id, llamadas, aciertos, recibido_at) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                [(d['dia'], d['source'], motor_id, d['llamadas'],
                  d.get('aciertos', 0), ahora) for d in dias])
            conn.commit()
            return len(dias)
        finally:
            conn.close()

    def resumen_audd_motor_local(self, dias: int = 30) -> Dict:
        """Lo que han gastado en AudD los motores locales en los últimos
        [dias]: por vía, aciertos y cuántos motores lo cuentan."""
        conn = self._open_conn()
        try:
            desde = conn.execute(
                "SELECT date('now', ?)", (f'-{int(dias)} day',)).fetchone()[0]
            por_via = {v: 0 for v in self._VIAS_AUDD}
            aciertos = 0
            for f in conn.execute(
                    'SELECT source, SUM(llamadas) AS n, SUM(aciertos) AS ok '
                    'FROM audd_motor_local WHERE dia >= ? GROUP BY source',
                    (desde,)):
                por_via[f['source']] = int(f['n'] or 0)
                aciertos += int(f['ok'] or 0)
            motores = conn.execute(
                'SELECT COUNT(DISTINCT motor_id) FROM audd_motor_local '
                'WHERE dia >= ?', (desde,)).fetchone()[0]
            # Las que ya no paga el motor con su token: Render por él.
            try:
                por_render = int(conn.execute(
                    'SELECT COUNT(*) FROM audd_por_render WHERE called_at >= ?',
                    (time.time() - int(dias) * 86400,)).fetchone()[0])
            except sqlite3.OperationalError:
                por_render = 0
            return {'by_source': por_via, 'total': sum(por_via.values()),
                    'aciertos': aciertos, 'motores': int(motores or 0),
                    'por_render': por_render}
        finally:
            conn.close()

    def apuntar_audd_por_render(self, device_id: str, ip: Optional[str],
                                via: str, success: bool) -> None:
        """Una llamada a AudD hecha por Render para un motor local."""
        conn = self._open_conn()
        try:
            conn.execute(
                'INSERT INTO audd_por_render '
                '(device_id, ip, via, success, called_at) VALUES (?, ?, ?, ?, ?)',
                (device_id, ip, via, 1 if success else 0, time.time()))
            conn.commit()
        finally:
            conn.close()

    def cuenta_audd_por_render(self, desde_ts: float,
                               aparatos: Optional[List[str]] = None,
                               ip: Optional[str] = None) -> int:
        """Cuántas desde [desde_ts]: de esos aparatos, de esa IP o en total."""
        donde, args = ['called_at >= ?'], [desde_ts]
        if aparatos is not None:
            if not aparatos:
                return 0
            donde.append(f'device_id IN ({",".join("?" * len(aparatos))})')
            args.extend(aparatos)
        if ip is not None:
            donde.append('ip = ?')
            args.append(ip)
        conn = self._open_conn()
        try:
            return int(conn.execute(
                f'SELECT COUNT(*) FROM audd_por_render WHERE {" AND ".join(donde)}',
                args).fetchone()[0])
        finally:
            conn.close()

    def get_last_audd_call(self, fingerprint: str) -> Optional[float]:
        """Devuelve timestamp UNIX de la ultima llamada AudD para este fingerprint, o None."""
        if not fingerprint:
            return None
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT MAX(called_at) AS last FROM audd_call_log WHERE fingerprint = ?',
                (fingerprint,),
            )
            row = c.fetchone()
            return row['last'] if row and row['last'] else None
        finally:
            conn.close()

    def get_last_audd_call_cluster(self, fingerprint: str) -> Optional[float]:
        """Como get_last_audd_call pero AGREGANDO todo el cluster acustico: la
        ultima llamada AudD para CUALQUIER version del mismo audio (otro
        codec/bitrate/tag). Asi si un usuario ya "limpio con AudD" una copia de
        un tema, otra copia distinta del MISMO sonido respeta el cooldown y no
        vuelve a gastar cuota de AudD por lo mismo — que es justo la promesa de
        la memoria colectiva por sonido.

        Cae al fingerprint exacto si el track aun no tiene cluster (compat total
        con el comportamiento anterior: la copia bit-identica ya casaba por
        fingerprint; esto solo AMPLIA la cobertura a las variantes ya
        clusterizadas, nunca la reduce).
        """
        if not fingerprint:
            return None
        keys = self.fingerprints_in_cluster(fingerprint) or [fingerprint]
        if fingerprint not in keys:
            keys = list(keys) + [fingerprint]
        conn = self._open_conn()
        try:
            c = conn.cursor()
            placeholders = ','.join('?' * len(keys))
            c.execute(
                f'SELECT MAX(called_at) AS last FROM audd_call_log '
                f'WHERE fingerprint IN ({placeholders})',
                list(keys),
            )
            row = c.fetchone()
            return row['last'] if row and row['last'] else None
        finally:
            conn.close()

    @staticmethod
    def _utc_today_start() -> float:
        return datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        ).timestamp()

    def count_audd_calls_today(self, device_id: Optional[str] = None) -> int:
        """Cuenta llamadas AudD del auto-trigger de /analyze del dia UTC (para
        AUDD_DAILY_CAP). EXCLUYE Escuchar (/recognize) e /identify, que tienen su
        propia contabilidad — antes contaban todas juntas y una racha de Escuchar
        podia agotar el cap de /analyze. Filas legacy (source NULL) = 'analyze'.

        GROUNDWORK PAYWALL: `device_id` opcional. Sin él (default) cuenta GLOBAL
        — el comportamiento de HOY, todos comparten AUDD_DAILY_CAP. Al activar el
        paywall ("Pro = AudD ilimitado en /analyze") el cap pasa a per-device:
        basta llamar con device_id para que cada usuario tenga su propio cupo.
        La columna device_id ya se registra en cada llamada (ver log_audd_call
        desde enrich_with_audd_if_needed), así que el dato per-device se acumula
        desde ya y el flip es de una línea."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            if device_id:
                c.execute(
                    "SELECT COUNT(*) AS n FROM audd_call_log "
                    "WHERE called_at >= ? "
                    "AND (source IS NULL OR source = 'analyze') "
                    "AND device_id = ?",
                    (self._utc_today_start(), device_id),
                )
            else:
                # Sin las de «Limpiar metadata», que tienen su cupo y su techo
                # (`llamadas_de_limpiar_total_hoy`, desde el 2026-12-07).
                c.execute(
                    "SELECT COUNT(*) AS n FROM audd_call_log "
                    "WHERE called_at >= ? AND (source IS NULL OR source = 'analyze') "
                    "AND (origen IS NULL OR origen != 'limpiar')",
                    (self._utc_today_start(),),
                )
            row = c.fetchone()
            return row['n'] if row else 0
        finally:
            conn.close()

    def get_audd_stats_by_source(self, *, days: int = 30) -> dict:
        """Por VIA (analyze/recognize/identify), cuantas llamadas AudD y cuantas
        con MATCH (success) en los ultimos `days`. Excluye el marcador de sesion
        (recognize_session, que no es una llamada). Sirve para ver DONDE se
        concentran los 'fallos' — que en su mayoria son 'AudD sin match' (normal
        en musica underground, no un error). Devuelve
        {source: {'total','success','fail'}}. Best-effort: {} si no hay tabla."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            cutoff = time.time() - int(days) * 86400
            c.execute(
                "SELECT COALESCE(source,'analyze') AS s, COUNT(*) AS total, "
                "COALESCE(SUM(success),0) AS ok "
                "FROM audd_call_log "
                "WHERE called_at >= ? "
                "AND (source IS NULL OR source != 'recognize_session') "
                "GROUP BY s",
                (cutoff,),
            )
            out = {}
            for r in c.fetchall():
                total = int(r['total'] or 0)
                ok = int(r['ok'] or 0)
                out[r['s']] = {
                    'total': total,
                    'success': ok,
                    'fail': total - ok,
                }
            return out
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def get_recognize_reasons(self, *, days: int = 30) -> dict:
        """Desenlace de las SESIONES de Escuchar (una pulsacion = una sesion) en
        los ultimos `days`, agrupado por `reason`.

        Se mira el marcador source='recognize_session', no las llamadas: lo que
        importa es cuantas VECES el usuario pulso Escuchar y como le fue, no
        cuantas llamadas costo cada una.

        Separa los dos fallos que el success 0/1 mezclaba:
          - 'no_match'       → AudD proceso el audio y no conoce el track. Es el
                               limite de SU catalogo (musica underground/promo);
                               ni el usuario ni nosotros podemos hacer nada.
          - 'audio_unusable' → AudD no pudo generar huella. Micro/ruido: el
                               usuario SI puede mejorarlo.
        La proporcion entre ambos decide si vale la pena tocar la captura de
        audio o si el techo es de AudD. Filas previas al ALTER salen como
        'unknown' (no se puede inferir a posteriori). Best-effort: {} sin tabla."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            cutoff = time.time() - int(days) * 86400
            c.execute(
                "SELECT COALESCE(reason,'unknown') AS r, COUNT(*) AS n "
                "FROM audd_call_log "
                "WHERE called_at >= ? AND source = 'recognize_session' "
                "GROUP BY r",
                (cutoff,),
            )
            return {row['r']: int(row['n'] or 0) for row in c.fetchall()}
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def count_recognition_sessions_today(self, device_id: str) -> int:
        """SESIONES de Escuchar (cada pulsacion de /recognize que llego a AudD)
        hechas HOY (UTC) por este device_id. Base del cap por dispositivo (free
        vs Pro). Se cuenta por SESION, no por llamada AudD: una sesion puede
        gastar hasta 3 llamadas (las 3 estrategias en un fallo), pero para el
        usuario es UN uso -> capar por llamada haria el cupo gratis tacaño. El
        coste real se mide aparte con source='recognize' (una fila por llamada).
        Sin device_id devuelve 0 (no capamos lo que no podemos atribuir; el
        rate-limit por IP cubre el anonimato).

        Desde el 2026-09-29 cuenta PULSACIONES: las peticiones con el mismo
        `sesion` son un uso. Hasta ese dia el movil mandaba hasta cuatro por
        pulsacion con el audio malo y cada una contaba — el cupo gratis se
        gastaba cuatro veces mas rapido justo en un club ruidoso. Las filas sin
        `sesion` (clientes viejos, escritorio) siguen contando una a una."""
        if not device_id:
            return 0
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT COUNT(DISTINCT COALESCE(sesion, 'fila:' || id)) AS n "
                "FROM audd_call_log "
                "WHERE called_at >= ? AND source = 'recognize_session' "
                "AND device_id = ?",
                (self._utc_today_start(), device_id),
            )
            row = c.fetchone()
            return row['n'] if row else 0
        finally:
            conn.close()

    def llamadas_de_portada_hoy(self, device_id: str) -> int:
        """Llamadas a AudD del backfill de portadas (/recognize con
        origen=portada) hechas HOY (UTC) por este aparato. Base de
        `PORTADA_AUDD_DIA`. Entra por `idx_audd_src_dev`."""
        if not device_id:
            return 0
        conn = self._open_conn()
        try:
            fila = conn.execute(
                "SELECT COUNT(*) FROM audd_call_log "
                "WHERE source = 'recognize' AND device_id = ? "
                "AND called_at >= ? AND origen = 'portada'",
                (device_id, self._utc_today_start()),
            ).fetchone()
            return int(fila[0] or 0)
        finally:
            conn.close()

    def llamadas_de_limpiar_total_hoy(self) -> int:
        """Todas las llamadas de «Limpiar metadata» de HOY (UTC) en este
        servidor: el techo `LIMPIAR_AUDD_TOTAL_DIA`."""
        conn = self._open_conn()
        try:
            fila = conn.execute(
                "SELECT COUNT(*) FROM audd_call_log "
                "WHERE source = 'analyze' AND called_at >= ? "
                "AND origen = 'limpiar'",
                (self._utc_today_start(),),
            ).fetchone()
            return int(fila[0] or 0)
        finally:
            conn.close()

    def llamadas_de_limpiar_hoy(self, device_ids: List[str]) -> int:
        """Llamadas a AudD de «Limpiar metadata» (/analyze con force_audd,
        `origen = 'limpiar'`) hechas HOY (UTC) por estos aparatos: los de una
        cuenta. Base de `LIMPIAR_AUDD_DIA`. Entra por `idx_audd_src_dev`."""
        ids = [d for d in (device_ids or []) if d]
        if not ids:
            return 0
        conn = self._open_conn()
        try:
            marcas = ",".join("?" * len(ids))
            fila = conn.execute(
                "SELECT COUNT(*) FROM audd_call_log "
                f"WHERE source = 'analyze' AND device_id IN ({marcas}) "
                "AND called_at >= ? AND origen = 'limpiar'",
                (*ids, self._utc_today_start()),
            ).fetchone()
            return int(fila[0] or 0)
        finally:
            conn.close()

    def sesion_contada_hoy(self, device_id: str, sesion: Optional[str]) -> bool:
        """¿Esta pulsacion ya se conto hoy? El reintento de una pulsacion que
        ya entro en el cupo no puede quedarse fuera por ese mismo cupo."""
        if not device_id or not sesion:
            return False
        conn = self._open_conn()
        try:
            fila = conn.execute(
                "SELECT 1 FROM audd_call_log WHERE called_at >= ? "
                "AND source = 'recognize_session' AND device_id = ? "
                "AND sesion = ? LIMIT 1",
                (self._utc_today_start(), device_id, sesion),
            ).fetchone()
            return fila is not None
        finally:
            conn.close()

    # Orden del desenlace de una PULSACION con varias peticiones: gana lo mejor
    # que llego a pasar. Un audio malo seguido de un acierto es un acierto.
    _RANGO_DESENLACE = {'matched': 3, 'no_match': 2, 'audio_unusable': 1}

    # Lo que fue toda pulsacion de Escuchar antes del interruptor (2026-09-29):
    # las versiones publicadas graban 12 s y el servidor siempre pasaba el
    # audio por ffmpeg. Las filas de Escuchar sin `variante` son eso.
    VARIANTE_DE_SIEMPRE = '12s+ffmpeg'

    @staticmethod
    def _reparto_ms(valores) -> dict:
        """{n, p50, p90} por el vecino mas cercano, sin interpolar: el mismo
        metodo que `_percentil` del panel (cada valor es el de una peticion
        que existio)."""
        orden = sorted(valores)

        def pct(p):
            if not orden:
                return 0
            k = max(0, min(len(orden) - 1,
                           int(round(p / 100.0 * len(orden) + 0.5)) - 1))
            return int(orden[k])
        return {'n': len(orden), 'p50': pct(50), 'p90': pct(90)}

    def resumen_escuchar(self, *, days: int = 30) -> dict:
        """Escuchar DE VERDAD en los ultimos `days`: solo el boton del movil.

        `get_recognize_reasons` mezcla el backfill de portadas y el «Identificar»
        del diálogo Editar del escritorio, que pegan al mismo endpoint, y cuenta peticiones
        en vez de pulsaciones. Esto no:

          pulsaciones   pulsaciones de Escuchar (`origen='escuchar'`), una por
                        `sesion` (las filas sin `sesion` cuentan una a una)
          desenlace     {matched, no_match, audio_unusable} POR PULSACION: el
                        mejor que llego a tener
          peticiones    marcadores de sesion de Escuchar (>= pulsaciones)
          por_origen    {origen: {peticiones, matched, no_match,
                        audio_unusable}} de TODOS los marcadores, por peticion.
                        `sin_origen` = filas anteriores al 2026-09-29.
          llamadas_audd {origen: llamadas reales a AudD}
          por_variante  {variante: {pulsaciones, matched, no_match,
                        audio_unusable, llamadas_audd, ms_hasta_audd}} de
                        Escuchar: la comparacion del interruptor (primer clip
                        y envio directo). `ms_hasta_audd` = {n, p50, p90} por
                        PETICION de lo que tardo el servidor hasta tener la
                        respuesta de AudD. Sin `variante` = VARIANTE_DE_SIEMPRE.
                        Con ShazamKit delante (`shazam+…`) lleva ademas
                        `resueltas_por` {shazam, audd}: de los aciertos,
                        cuantos dio Shazam en el movil y cuantos AudD detras.
                        `con_ficha` (desde el 2026-09-30): de los aciertos,
                        cuantos salieron con la ficha de la comunidad.

        Recorre el cursor, no `fetchall()` (la trampa del panel)."""
        conn = self._open_conn()
        try:
            cutoff = time.time() - int(days) * 86400
            por_pulsacion = {}
            variante_de = {}
            ms_por_variante = {}
            por_origen = {}
            peticiones = 0
            por_shazam = set()
            con_ficha = set()
            cur = conn.execute(
                "SELECT id, COALESCE(origen, 'sin_origen') AS o, sesion, "
                "COALESCE(reason, 'unknown') AS r, "
                "COALESCE(variante, ?) AS v, ms, motor, con_ficha "
                "FROM audd_call_log "
                "WHERE called_at >= ? AND source = 'recognize_session'",
                (self.VARIANTE_DE_SIEMPRE, cutoff),
            )
            for fila in cur:
                o, r = fila['o'], fila['r']
                d = por_origen.setdefault(o, {
                    'peticiones': 0, 'matched': 0, 'no_match': 0,
                    'audio_unusable': 0})
                d['peticiones'] += 1
                if r in d:
                    d[r] += 1
                if o != 'escuchar':
                    continue
                peticiones += 1
                clave = fila['sesion'] or f"fila:{fila['id']}"
                variante_de.setdefault(clave, fila['v'])
                if fila['motor'] == 'shazam' and r == 'matched':
                    por_shazam.add(clave)
                if fila['con_ficha'] == 1:
                    con_ficha.add(clave)
                if fila['ms'] is not None:
                    ms_por_variante.setdefault(fila['v'], []).append(fila['ms'])
                previo = por_pulsacion.get(clave)
                if (previo is None or self._RANGO_DESENLACE.get(r, 0)
                        > self._RANGO_DESENLACE.get(previo, 0)):
                    por_pulsacion[clave] = r
            desenlace = {'matched': 0, 'no_match': 0, 'audio_unusable': 0}
            for r in por_pulsacion.values():
                desenlace[r] = desenlace.get(r, 0) + 1
            llamadas = {}
            for fila in conn.execute(
                "SELECT COALESCE(origen, 'sin_origen') AS o, COUNT(*) AS n "
                "FROM audd_call_log WHERE called_at >= ? "
                "AND source = 'recognize' GROUP BY o",
                (cutoff,),
            ):
                llamadas[fila['o']] = int(fila['n'] or 0)

            por_variante = {}

            def _de(v):
                return por_variante.setdefault(v, {
                    'pulsaciones': 0, 'matched': 0, 'no_match': 0,
                    'audio_unusable': 0, 'llamadas_audd': 0, 'con_ficha': 0,
                    'ms_hasta_audd': self._reparto_ms([])})
            for clave, r in por_pulsacion.items():
                v = variante_de.get(clave, self.VARIANTE_DE_SIEMPRE)
                d = _de(v)
                d['pulsaciones'] += 1
                d[r] = d.get(r, 0) + 1
                if v.startswith('shazam+') and r == 'matched':
                    rp = d.setdefault('resueltas_por', {'shazam': 0, 'audd': 0})
                    rp['shazam' if clave in por_shazam else 'audd'] += 1
                if r == 'matched' and clave in con_ficha:
                    d['con_ficha'] += 1
            for v, lista in ms_por_variante.items():
                _de(v)['ms_hasta_audd'] = self._reparto_ms(lista)
            for fila in conn.execute(
                "SELECT COALESCE(variante, ?) AS v, COUNT(*) AS n "
                "FROM audd_call_log WHERE called_at >= ? "
                "AND source = 'recognize' AND origen = 'escuchar' GROUP BY v",
                (self.VARIANTE_DE_SIEMPRE, cutoff),
            ):
                _de(fila['v'])['llamadas_audd'] = int(fila['n'] or 0)
            return {
                'pulsaciones': len(por_pulsacion),
                'desenlace': desenlace,
                'peticiones': peticiones,
                'por_origen': por_origen,
                'llamadas_audd': llamadas,
                'por_variante': por_variante,
            }
        finally:
            conn.close()

    def prune_audd_call_log(self, days: Optional[int] = None) -> int:
        """Borra filas de audd_call_log mas viejas que `days` (default env
        AUDD_LOG_RETENTION_DAYS o 90). La tabla crece con CADA llamada AudD
        (sobre todo /recognize + su marcador de sesion); el cooldown y los caps
        solo consultan el dia actual, asi que las filas viejas son peso muerto.
        Se llama al arranque (init_db). Best-effort; devuelve nº de filas
        borradas. days<=0 desactiva la purga (conservar todo)."""
        if days is None:
            try:
                days = int(os.getenv('AUDD_LOG_RETENTION_DAYS', '90'))
            except (TypeError, ValueError):
                days = 90
        if days <= 0:
            return 0
        cutoff = time.time() - days * 86400
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('DELETE FROM audd_call_log WHERE called_at < ?', (cutoff,))
            conn.commit()
            return c.rowcount if (c.rowcount and c.rowcount > 0) else 0
        finally:
            conn.close()

    # ─────────────── events (embudo de producto) helpers ───────────────

    def log_event(
        self,
        *,
        device_id: Optional[str],
        event_name: str,
        props: Optional[str] = None,
        platform: Optional[str] = None,
        app_version: Optional[str] = None,
        prueba: bool = False,
        reidentificado: bool = False,
    ) -> int:
        """Registra un evento de producto (embudo onboarding/retencion).

        `props` es un string JSON ya serializado (o None). Best-effort: si la
        tabla no existe en una BD muy antigua, devuelve 0 sin lanzar — y
        `/client-event` lee ese 0 como «no se guardó» (`logged: false`).

        `prueba` y `reidentificado` marcan el aparato para siempre en
        `device_first_seen` (ver `embudo.py`): no es un alta."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'INSERT INTO events '
                '(device_id, event_name, props, platform, app_version) '
                'VALUES (?,?,?,?,?)',
                (
                    device_id,
                    (event_name or 'unknown')[:80],
                    (props or None) and props[:2000],
                    (platform or None) and platform[:20],
                    (app_version or None) and app_version[:20],
                ),
            )
            # El id del EVENTO, ahora: los INSERT de abajo (el D0) cambian
            # `lastrowid` o no según inserten, y el 0 es «no se guardó».
            event_id = c.lastrowid or 0
            # Sellar el D0 real. `INSERT OR IGNORE` -> solo la primera vez;
            # a partir de ahi la fila no se toca por mucho que el device siga
            # mandando eventos. Best-effort dentro del best-effort: si esta
            # tabla falla, el evento se guarda igual.
            #
            # SOLO si hay device_id. Los eventos ANONIMOS —los de la web:
            # `web_visit`, `web_download_click`— llegan con `device_id = NULL`
            # a proposito, y en SQLite un `TEXT PRIMARY KEY` **admite NULL y
            # ademas admite muchos**: dos NULL no chocan en un indice UNIQUE,
            # asi que el `OR IGNORE` no ignora nada y cada visita a la web
            # metia una fila basura mas.
            #
            # Es la peor tabla donde acumular basura: `device_first_seen` es
            # justo la que NO se purga (guarda el D0, y purgarla reescribiria
            # la fecha de alta de los veteranos — el bug que inflaba la
            # retencion). O sea que crecia sin techo y para siempre.
            #
            # La cohorte no llego a contarlos porque el CTE filtra
            # `device_id IS NOT NULL`. Eso lo salvo, pero por casualidad: no
            # hay que fiar el numero que decide el paywall a que todos los
            # consumidores futuros se acuerden del filtro.
            #
            # Y por casualidad solo A MEDIAS. El mismo CTE tiene una segunda
            # rama para los dispositivos cuyo D0 es anterior a que existiera la
            # tabla:
            #
            #     WHERE ... AND device_id NOT IN (SELECT device_id
            #                                     FROM device_first_seen)
            #
            # En SQL, `x NOT IN (<conjunto con un NULL>)` **nunca es cierto**:
            # evalua a desconocido para TODA x. Con una sola fila NULL ahi
            # dentro —o sea, desde la primera visita a la web— esa rama dejaba
            # de devolver una sola fila. Estaba muerta y no lo dijo nadie.
            # El dano real fue pequeño porque `backfill_first_seen` ya habia
            # sembrado a casi todo el parque, pero el fallo no depende de eso.
            # Hay test.
            if device_id:
                try:
                    c.execute(
                        'INSERT OR IGNORE INTO device_first_seen '
                        '(device_id, first_day, first_platform, '
                        ' first_app_version) '
                        "VALUES (?, date('now'), ?, ?)",
                        (device_id, platform, app_version),
                    )
                except sqlite3.OperationalError:
                    pass
                # Las marcas se quedan puestas: un aparato de prueba no deja
                # de serlo porque un evento llegue sin la marca.
                for _col, _si in (('prueba', prueba),
                                  ('reidentificado', reidentificado)):
                    if not _si:
                        continue
                    try:
                        c.execute(f'UPDATE device_first_seen SET {_col} = 1 '
                                  f'WHERE device_id = ? AND '
                                  f'COALESCE({_col}, 0) = 0', (device_id,))
                    except sqlite3.OperationalError:
                        pass
            conn.commit()
            return event_id
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def backfill_first_seen(self) -> int:
        """Siembra `device_first_seen` con lo que quede en `events`.

        Solo sirve UNA vez, al desplegar: recupera el D0 de los dispositivos
        cuyos eventos todavia no ha borrado la purga. **Lo anterior a 90 dias
        esta perdido y no se puede recuperar** — no hay de donde sacarlo.

        Consecuencia practica, y hay que decirla al leer los primeros
        resultados: durante los ~90 dias siguientes al deploy conviven
        dispositivos con D0 de verdad y dispositivos cuyo D0 es "el dia que
        empezamos a mirar". Las cohortes viejas siguen sin ser fiables; las
        nuevas si. A partir de ahi, todas.
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            # Barrer las filas anonimas que dejo el bug del NULL (ver
            # `log_event`): una por cada visita a la web, en la unica tabla
            # que no se purga nunca. No borra ningun D0 real — una fila con
            # `device_id IS NULL` no identifica a nadie y no la lee nadie: el
            # CTE de la cohorte ya las descarta.
            try:
                c.execute('DELETE FROM device_first_seen '
                          'WHERE device_id IS NULL')
            except sqlite3.OperationalError:
                pass
            c.execute(
                'INSERT OR IGNORE INTO device_first_seen '
                '(device_id, first_day) '
                "SELECT device_id, MIN(day) FROM events "
                "WHERE event_name = 'app_opened' AND device_id IS NOT NULL "
                'GROUP BY device_id'
            )
            conn.commit()
            return c.rowcount or 0
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def get_funnel_counts(self, *, days: int = 30) -> dict:
        """Devuelve, para los ultimos `days` dias, cuantos DISPOSITIVOS UNICOS
        dispararon cada evento del embudo. Distinct por device_id → mide
        personas, no repeticiones. La UI calcula el drop-off entre pasos.

        Los eventos ANONIMOS (los de la web, que se mandan sin device_id a
        proposito) cuentan uno por fila: `COUNT(DISTINCT device_id)` ignora los
        NULL en SQL, asi que sin el COALESCE salian 0 por muchos que hubiera.
        Para un evento sin identidad "dispositivos unicos" no esta definido."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT event_name, "
                "       COUNT(DISTINCT COALESCE(device_id, 'anon:' || id)) AS devices, "
                "       COUNT(*) AS total "
                "FROM events "
                "WHERE timestamp >= datetime('now', ?) "
                "GROUP BY event_name",
                (f'-{int(days)} days',),
            )
            rows = c.fetchall()
            return {
                r['event_name']: {'devices': r['devices'], 'total': r['total']}
                for r in rows
            }
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def purge_old_events(self, *, keep_days: int = 90) -> int:
        """Borra eventos mas viejos de `keep_days`. Llamar al arranque para
        que la tabla no crezca sin limite. Devuelve filas borradas."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "DELETE FROM events WHERE timestamp < datetime('now', ?)",
                (f'-{int(keep_days)} days',),
            )
            conn.commit()
            return c.rowcount or 0
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def get_retention_cohorts(self) -> dict:
        """Retencion D1/D7/D28 derivada de los eventos de apertura (mismo
        criterio que App Store: de los que instalaron el dia D0, cuantos
        volvieron a abrir EXACTAMENTE N dias despues).

        - install_day (D0) = primer `app_opened` del device (arranque en frio =
          mejor proxy de "instalo").
        - DN retenido = el device tiene un `app_opened` O `session_start` en
          date(D0, '+N days'). Se incluye `session_start` porque capta tambien
          los foreground desde background (dia activo sin arranque en frio), que
          `app_opened` (solo cold start) se perderia. Retrocompatible: datos
          viejos con solo `app_opened` cuentan igual.
        - Solo cuentan los cohorts con edad suficiente (>= N dias) para poder
          medir DN — si no, el ratio saldria artificialmente bajo.

        Devuelve {'d1':{'cohort','retained','rate'}, 'd7':{...}, 'd28':{...}}.
        `rate` en % (0-100). Best-effort: {} si la tabla no existe."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            out = {}
            for label, n in (('d1', 1), ('d7', 7), ('d28', 28)):
                # firsts: primer dia de apertura por device.
                # eligible: cohorts con D0 <= hoy - N (ya medibles).
                # retained: device con apertura en D0 + N dias exactos.
                c.execute(
                    """
                    WITH firsts AS (
                        -- D0 desde `device_first_seen`, NO desde `events`.
                        -- `events` se purga a los 90 dias, y derivar el D0 de
                        -- ahi reescribia la fecha de alta de todo usuario
                        -- veterano: pasaba a figurar como recien instalado, y
                        -- como sigue activo contaba como retenido. La purga
                        -- INFLABA la retencion. Esta tabla no se purga.
                        SELECT device_id, first_day AS d0
                        FROM device_first_seen
                        WHERE device_id IS NOT NULL
                        UNION
                        -- Respaldo para dispositivos que tienen eventos pero
                        -- todavia no fila en `device_first_seen`: datos
                        -- anteriores a que la tabla existiera. Es el D0 malo
                        -- (lo que la purga haya dejado), pero perderlos del
                        -- todo seria peor. Se vacia solo segun `log_event` va
                        -- sellando.
                        SELECT device_id, MIN(day)
                        FROM events
                        WHERE event_name = 'app_opened' AND device_id IS NOT NULL
                          AND device_id NOT IN (SELECT device_id FROM device_first_seen)
                        GROUP BY device_id
                    )
                    SELECT
                        COUNT(*) AS cohort,
                        COALESCE(SUM(
                            CASE WHEN EXISTS (
                                SELECT 1 FROM events e
                                WHERE e.device_id = f.device_id
                                  AND e.event_name IN ('app_opened', 'session_start')
                                  AND e.day = date(f.d0, ?)
                            ) THEN 1 ELSE 0 END
                        ), 0) AS retained
                    FROM firsts f
                    WHERE f.d0 <= date('now', ?)
                    """,
                    (f'+{n} days', f'-{n} days'),
                )
                row = c.fetchone()
                cohort = int(row['cohort'] or 0) if row else 0
                retained = int(row['retained'] or 0) if row else 0
                rate = round(100.0 * retained / cohort, 1) if cohort else 0.0
                out[label] = {
                    'cohort': cohort,
                    'retained': retained,
                    'rate': rate,
                }
            return out
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    # ─────────────── analysis_errors helpers ───────────────

    def log_analysis_error(
        self,
        *,
        device_id: Optional[str],
        filename: Optional[str],
        fingerprint: Optional[str],
        error_class: str,
        error_msg: str,
        traceback_str: Optional[str] = None,
        endpoint: str = '/analyze',
    ) -> int:
        """Registra un error de analisis con filename HASHEADO (privacy).

        device_id, fingerprint y traceback opcionales (algunos fallos
        ocurren antes de tener el fp). error_msg se trunca a 1000 chars
        para evitar payloads gigantes.
        """
        import hashlib
        filename_hash = (
            hashlib.md5(filename.encode('utf-8', errors='replace')).hexdigest()
            if filename else None
        )
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'INSERT INTO analysis_errors '
                '(device_id, filename_hash, fingerprint, error_class, '
                ' error_msg, traceback, endpoint) '
                'VALUES (?,?,?,?,?,?,?)',
                (
                    device_id,
                    filename_hash,
                    fingerprint,
                    error_class[:120],
                    (error_msg or '')[:1000],
                    (traceback_str or '')[:4000] if traceback_str else None,
                    endpoint,
                ),
            )
            conn.commit()
            return c.lastrowid or 0
        except sqlite3.OperationalError:
            # Tabla no creada todavia en BDs muy antiguas.
            return 0
        finally:
            conn.close()

    def get_analysis_errors(
        self,
        *,
        device_id: Optional[str] = None,
        resolved: Optional[bool] = None,
        limit: int = 200,
    ) -> List[Dict]:
        """Devuelve errores con filename_hash (no filename real)."""
        clauses = []
        params: list = []
        if device_id:
            clauses.append('device_id = ?')
            params.append(device_id)
        if resolved is not None:
            clauses.append('resolved = ?')
            params.append(1 if resolved else 0)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        params.append(int(limit))
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT id, timestamp, device_id, filename_hash, fingerprint, '
                '       error_class, error_msg, traceback, endpoint, '
                '       resolved, resolved_at '
                f'FROM analysis_errors{where} '
                'ORDER BY id DESC LIMIT ?',
                params,
            )
            return [dict(r) for r in c.fetchall()]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    def get_errors_grouped(
        self,
        resolved: Optional[bool] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
    ) -> List[Dict]:
        """Agrupa por (error_class, msg_short) con count y devices_affected.

        `since`/`until` filtran por rango de fechas. DEBEN venir en el mismo
        formato que la columna `timestamp` ('YYYY-MM-DD HH:MM:SS', UTC); si
        llega solo una fecha 'YYYY-MM-DD' se compara igual lexicograficamente.
        Cada grupo se enriquece con origin (cliente/servidor), platform,
        app_version y clean_msg via derive_error_meta — derivados del
        `endpoint`, que es la senal fiable, no del texto."""
        clauses = []
        params: list = []
        if resolved is not None:
            clauses.append('resolved = ?')
            params.append(1 if resolved else 0)
        if since:
            clauses.append('timestamp >= ?')
            params.append(since)
        if until:
            clauses.append('timestamp <= ?')
            params.append(until)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT error_class, error_msg, device_id, timestamp, id, '
                '       resolved, traceback, filename_hash, endpoint '
                f'FROM analysis_errors{where} '
                'ORDER BY id DESC',
                params,
            )
            raw_rows = [dict(r) for r in c.fetchall()]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

        # Agrupacion en Python por (error_class, msg_normalizado). El normalizado
        # quita el prefijo '[plataforma version]' para fusionar el mismo bug a
        # traves de versiones (ver normalize_error_key). msg_short del grupo = la
        # clave normalizada, que es lo que el cliente devuelve para resolver.
        groups: Dict[tuple, dict] = {}
        for r in raw_rows:
            key = (r.get('error_class', ''), normalize_error_key(r.get('error_msg')))
            g = groups.get(key)
            ts = r.get('timestamp')
            if g is None:
                groups[key] = {
                    'error_class': key[0],
                    'msg_short': key[1],
                    'count': 1,
                    '_devices': {r.get('device_id')},
                    'first_seen': ts,
                    'last_seen': ts,
                    'latest_id': r.get('id'),
                    'unresolved_count': 1 if not r.get('resolved') else 0,
                    'sample_msg': r.get('error_msg'),
                    'sample_traceback': r.get('traceback'),
                    'sample_filename': r.get('filename_hash'),
                    'sample_endpoint': r.get('endpoint'),
                }
            else:
                g['count'] += 1
                g['_devices'].add(r.get('device_id'))
                if not r.get('resolved'):
                    g['unresolved_count'] += 1
                if ts and (g['first_seen'] is None or ts < g['first_seen']):
                    g['first_seen'] = ts
                if ts and (g['last_seen'] is None or ts > g['last_seen']):
                    g['last_seen'] = ts

        rows = []
        for g in groups.values():
            g['devices_affected'] = len(g.pop('_devices'))
            meta = derive_error_meta(
                g.get('error_class', ''),
                g.get('sample_msg'),
                g.get('sample_endpoint'),
            )
            g.update(meta)
            rows.append(g)

        rows.sort(key=lambda x: x['count'], reverse=True)
        return rows

    def count_errors(
        self,
        resolved: Optional[bool] = None,
        device_id: Optional[str] = None,
    ) -> int:
        """COUNT(*) de analysis_errors con filtros opcionales. Sustituye los
        `0` hardcodeados que /admin/stats devolvia antes de existir la tabla."""
        clauses = []
        params: list = []
        if resolved is not None:
            clauses.append('resolved = ?')
            params.append(1 if resolved else 0)
        if device_id:
            clauses.append('device_id = ?')
            params.append(device_id)
        where = (' WHERE ' + ' AND '.join(clauses)) if clauses else ''
        conn = self._open_conn()
        try:
            c = conn.cursor()
            row = c.execute(
                f'SELECT COUNT(*) AS n FROM analysis_errors{where}', params
            ).fetchone()
            return int(row['n']) if row else 0
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    # A qué plataforma de alta corresponde cada botón de descarga de la web.
    # Las tiendas (Play, App Store) no se casan: entre el clic y la apertura
    # está la tienda, que pierde gente por su cuenta.
    _ALTA_DE_LA_TIENDA = {
        'windows': ('windows',),
        'dmg': ('macos-dmg',),
        'play': ('android',),
        'appstore_ios': ('ios',),
        'appstore_mac': ('macos-mas',),
    }

    def descargas_web_frente_a_altas(self, dias: int = 30) -> Dict[str, Any]:
        """Clics de descarga de la web por tienda frente a las ALTAS de esa
        plataforma en los mismos días (auditoría P1, 2026-11-13): si de 100
        clics en Windows salen 30 altas y de 100 en el DMG salen 70, la caída
        es el aviso de Windows de «editor desconocido», y eso es lo que decide
        si pagar la firma. Son VECES el clic (la web no lleva identidad) frente
        a APARATOS nuevos: el cociente orienta, no es una tasa exacta."""
        desde = (datetime.now(timezone.utc) - timedelta(days=dias)).strftime('%Y-%m-%d')
        conn = self._open_conn()
        try:
            clics = {r[0] or 'unknown': r[1] for r in conn.execute(
                "SELECT json_extract(props, '$.store'), COUNT(*) FROM events "
                "WHERE event_name = 'web_download_click' AND day >= ? "
                "GROUP BY 1", (desde,)).fetchall()}
            # Las altas de verdad: sin aparatos de prueba ni reidentificados
            # (`embudo.py`).
            import embudo as _embudo
            marcados = _embudo.excluir_marcados(
                _embudo._columnas(conn, 'device_first_seen'))
            altas = {r[0] or 'unknown': r[1] for r in conn.execute(
                "SELECT first_platform, COUNT(*) FROM device_first_seen "
                "WHERE first_day >= ?" + marcados + " GROUP BY 1",
                (desde,)).fetchall()}
        finally:
            conn.close()
        por_tienda = {}
        for tienda, n in sorted(clics.items()):
            plataformas = self._ALTA_DE_LA_TIENDA.get(tienda, ())
            a = sum(altas.get(p, 0) for p in plataformas) if plataformas else None
            por_tienda[tienda] = {
                'clics': n, 'altas': a,
                'altas_por_clic': round(a / n, 3) if a is not None and n else None,
            }
        return {'dias': dias, 'por_tienda': por_tienda, 'altas': altas}

    def prune_old_errors(self, days: int = 180, only_resolved: bool = True) -> int:
        """Borra errores viejos para que la tabla no crezca sin limite.

        Por defecto SOLO purga los ya resueltos (mas viejos que `days`),
        preservando el historial accionable. Devuelve filas borradas. No se
        ejecuta solo: se dispara desde el endpoint admin /errors/prune."""
        from datetime import datetime, timedelta, timezone
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
        clause = 'timestamp < ?'
        params: list = [cutoff]
        if only_resolved:
            clause += ' AND resolved = 1'
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(f'DELETE FROM analysis_errors WHERE {clause}', params)
            conn.commit()
            return c.rowcount
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def resolve_errors_before(self, antes: Optional[str] = None) -> int:
        """«Dar todo por visto» del panel (2026-10-28): marca como resueltos
        los errores sin resolver anteriores a `antes` (UTC; por defecto,
        ahora). No borra nada, y un error que vuelve a pasar entra como una
        fila nueva sin resolver: su grupo sale otra vez. Devuelve cuántos."""
        from datetime import datetime, timezone
        corte = None
        if antes:
            try:
                d = datetime.fromisoformat(antes.replace('Z', '+00:00'))
                if d.tzinfo is not None:
                    d = d.astimezone(timezone.utc)
                corte = d.strftime('%Y-%m-%d %H:%M:%S')
            except ValueError:
                corte = None
        if corte is None:
            corte = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'UPDATE analysis_errors SET resolved = 1, resolved_at = ? '
                'WHERE resolved = 0 AND timestamp <= ?',
                (datetime.now(timezone.utc).isoformat(), corte),
            )
            conn.commit()
            return c.rowcount
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def toggle_error_resolved(self, error_id: int) -> bool:
        """Toggle resolved flag. Devuelve el nuevo valor."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute('SELECT resolved FROM analysis_errors WHERE id = ?', (error_id,))
            row = c.fetchone()
            if not row:
                return False
            new_val = 0 if row['resolved'] else 1
            resolved_at = datetime.now(timezone.utc).isoformat() if new_val else None
            c.execute(
                'UPDATE analysis_errors SET resolved = ?, resolved_at = ? '
                'WHERE id = ?',
                (new_val, resolved_at, error_id),
            )
            conn.commit()
            return bool(new_val)
        except sqlite3.OperationalError:
            return False
        finally:
            conn.close()

    def resolve_error_group(self, error_class: str, msg_short: str) -> int:
        """Marca como resolved TODAS las occurrencias de un grupo, fusionando
        a traves de versiones. `msg_short` es la clave NORMALIZADA (sin prefijo
        '[plataforma version]') que devuelve get_errors_grouped. Resolvemos
        cualquier fila del mismo error_class cuyo mensaje normalice a esa clave,
        no importa la version -> los gemelos de '[ios 2.9.0]' y '[ios 2.9.2]'
        caen todos. Devuelve el numero de filas actualizadas.

        Si msg_short es '' (errores sin mensaje, p.ej. ClientDisconnect) se
        resuelven TODOS los errores sin resolver de ese error_class sin filtrar
        por mensaje — son todos del mismo bug logico."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                'SELECT id, error_msg FROM analysis_errors '
                'WHERE error_class = ? AND resolved = 0',
                (error_class,),
            )
            rows = c.fetchall()
            if msg_short:
                ids = [r['id'] for r in rows if normalize_error_key(r['error_msg']) == msg_short]
            else:
                # msg_short vacio: resolver todos los de este error_class cuyo
                # mensaje normalizado tambien sea vacio (mismo grupo sin mensaje).
                ids = [r['id'] for r in rows if not normalize_error_key(r['error_msg'])]
            if not ids:
                return 0
            resolved_at = datetime.now(timezone.utc).isoformat()
            c.executemany(
                'UPDATE analysis_errors SET resolved = 1, resolved_at = ? '
                'WHERE id = ?',
                [(resolved_at, _id) for _id in ids],
            )
            conn.commit()
            return len(ids)
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def acoustic_coverage(self) -> Dict[str, int]:
        """Estado real de la memoria colectiva POR SONIDO.

        El backfill de huella corre solo en el cliente desktop (automatico,
        2s/track, resumible) y nadie sabia cuanto llevaba hecho: el panel
        reportaba cobertura de preview y artwork, pero no de huella. Sin este
        numero no se puede decidir si el backfill esta terminado, atascado o si
        jamas llego a arrancar.

        La metrica que IMPORTA no es `with_chromaprint` sino
        `tracks_in_multi_clusters`: un track con huella pero solo en su cluster
        no comparte nada con nadie. Lo que cumple la promesa del producto —cues,
        beat-grid y correcciones compartidos entre copias distintas del mismo
        audio— son los tracks agrupados con AL MENOS otro.
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT COUNT(*) AS total,"
                "       SUM(CASE WHEN chromaprint IS NOT NULL AND chromaprint != ''"
                "                THEN 1 ELSE 0 END) AS con_huella,"
                "       SUM(CASE WHEN acoustic_id IS NOT NULL THEN 1 ELSE 0 END)"
                "                AS con_cluster,"
                "       SUM(CASE WHEN fingerprint IS NULL OR fingerprint = ''"
                "                THEN 1 ELSE 0 END) AS sin_md5"
                "  FROM tracks"
            )
            r = c.fetchone()
            total = int(r['total'] or 0)
            con_huella = int(r['con_huella'] or 0)
            con_cluster = int(r['con_cluster'] or 0)
            sin_md5 = int(r['sin_md5'] or 0)

            # Clusters con 2+ miembros = copias del mismo audio que YA comparten
            # memoria. Los de 1 son huella calculada que aun no ha encontrado
            # pareja (normal y esperado en buena parte de la biblioteca).
            c.execute(
                "SELECT COUNT(*) AS grupos, COALESCE(SUM(n), 0) AS tracks FROM ("
                "  SELECT COUNT(*) AS n FROM tracks"
                "   WHERE acoustic_id IS NOT NULL"
                "   GROUP BY acoustic_id HAVING COUNT(*) > 1)"
            )
            r2 = c.fetchone()

            # El reparto por plataforma de lo que NO tiene huella. Es LA
            # pregunta que decide donde invertir, y hasta ahora los dos casos
            # iban en el mismo numero pidiendo arreglos opuestos:
            #
            #   ios / android -> el backfill no existe en movil
            #   macos-mas     -> existe pero el sandbox no deja a fpcalc abrir
            #                    ficheros, asi que no puede funcionar nunca
            #
            # Se cuenta con `platform` sellado en /analyze desde 2026-08-26.
            # Todo lo anterior sale como `unknown`, y mientras `unknown` domine
            # el reparto NO es representativo: es exactamente el error del
            # «2 de 141» de device_linked, que media un paso sin instrumentar.
            c.execute(
                "SELECT COALESCE(platform, 'unknown') AS p, COUNT(*) AS n"
                "  FROM tracks"
                " WHERE chromaprint IS NULL OR chromaprint = ''"
                " GROUP BY p ORDER BY n DESC"
            )
            sin_huella_por_plataforma = {
                str(row['p']): int(row['n'] or 0) for row in c.fetchall()
            }

            return {
                'total_tracks': total,
                'with_chromaprint': con_huella,
                'without_chromaprint': total - con_huella,
                'without_chromaprint_by_platform': sin_huella_por_plataforma,
                'with_cluster': con_cluster,
                'chromaprint_pct': (round(100.0 * con_huella / total, 1)
                                    if total else None),
                'multi_clusters': int(r2['grupos'] or 0),
                'tracks_in_multi_clusters': int(r2['tracks'] or 0),
                # OJO: `fingerprint` NO es `chromaprint`. Son dos cosas
                # distintas con nombres que se confunden constantemente:
                #   chromaprint -> huella ACUSTICA (agrupa por sonido)
                #   fingerprint -> MD5 del CONTENIDO del fichero (identidad
                #                  exacta de bytes)
                # Este contador mide el radio de impacto de SEC-01: desde ese
                # arreglo, una fila sin MD5 ya no puede dar cache-hit por
                # nombre (no se puede verificar que sea tuya) y se REANALIZA.
                # En un Render de un worker, si el numero fuera grande habria
                # que afinar el arreglo; si es residual, no hay nada que hacer.
                'rows_without_md5_fingerprint': sin_md5,
            }
        except sqlite3.OperationalError:
            # BD antigua sin las columnas chromaprint/acoustic_id.
            return {}
        finally:
            conn.close()

    def acoustic_ids_for(self, fingerprints: List[str]) -> Dict[str, str]:
        """Cluster acustico de cada huella, en LOTE.

        Es lo que permite detectar duplicados por SONIDO en la biblioteca del
        usuario: dos ficheros distintos —otro codec, otro bitrate, otro tag—
        del mismo tema caen en el mismo `acoustic_id`. El MD5 del contenido no
        los junta (son bytes distintos) y el nombre tampoco.

        Solo devuelve las que TIENEN cluster. Las que no aparecen en el mapa es
        que no tienen huella acustica todavia, que es distinto de «no tiene
        duplicados» — el cliente no puede confundir las dos cosas si una
        simplemente no viene.

        Se mira `fingerprint` Y `id`: en los registros antiguos el id ES el MD5
        (`tracks.id = tracks.fingerprint`), y buscar solo por una columna
        dejaria fuera media biblioteca historica.
        """
        fps = [f for f in (fingerprints or []) if f]
        if not fps:
            return {}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            # Dos queries, no una por huella: con 500 elementos la diferencia
            # entre un IN y un bucle es de dos ordenes de magnitud. Y dos en
            # vez de un OR porque SQLite no indexa el OR entre columnas — ver
            # `_tracks_por_huella_o_id`.
            fuera: Dict[str, str] = {}
            pedidas = set(fps)
            for r in self._tracks_por_huella_o_id(
                    c, 'id, fingerprint, acoustic_id', fps,
                    extra='acoustic_id IS NOT NULL'):
                ac = r['acoustic_id']
                if not ac:
                    continue
                # La clave devuelta es la que PIDIO el cliente, no la de la BD:
                # si pidio por id legacy y la fila tiene ademas `fingerprint`,
                # devolver esa otra le daria una clave que no reconoce.
                for clave in (r['fingerprint'], r['id']):
                    if clave in pedidas:
                        fuera[clave] = ac
            return fuera
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def chromaprint_status_for(self, fingerprints: List[str]) -> Dict[str, bool]:
        """Dice, en LOTE, cuales de estas huellas estan ANALIZADAS y si ademas
        tienen chromaprint. `{fp: True}` = analizada y con huella acustica;
        `{fp: False}` = analizada y SIN ella. Las que no aparecen en el mapa no
        estan en la tabla.

        Las tres respuestas piden acciones OPUESTAS y por eso no comparten
        cubo (misma regla que `acoustic_ids_for` con `without_cluster`):

          True      no hay nada que hacer.
          False     CURABLE: subir el audio a /backfill-audio y sale con huella
                    sin reanalizar, sin AudD y sin tocar bpm/key.
          ausente   NO analizada. Subirla NO es un backfill: es un analisis
                    completo, con su CPU y su posible AudD detras. El cliente
                    tiene que poder distinguirla o acabaria pagando un analisis
                    creyendo que rellena una huella.

        Se mira `fingerprint` Y `id` por lo mismo que `acoustic_ids_for`: en los
        registros antiguos el id ES el MD5 y buscar por una sola columna dejaria
        fuera media biblioteca historica.
        """
        fps = [f for f in (fingerprints or []) if f]
        if not fps:
            return {}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            fuera: Dict[str, bool] = {}
            pedidas = set(fps)
            for r in self._tracks_por_huella_o_id(
                    c, 'id, fingerprint, chromaprint', fps):
                tiene = bool(r['chromaprint'])
                # La clave devuelta es la que PIDIO el cliente, igual que en
                # acoustic_ids_for: devolverle la otra columna seria darle una
                # clave que no reconoce.
                for clave in (r['fingerprint'], r['id']):
                    if clave in pedidas:
                        # Con dos filas para la misma clave (id legacy + fila
                        # nueva) gana la que SI tiene huella: decir "curable"
                        # de algo ya curado manda a subir audio para nada.
                        fuera[clave] = fuera.get(clave, False) or tiene
            return fuera
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def telemetry_losses(self, *, days: int = 30) -> Dict[str, Any]:
        """Cuantos eventos del embudo NO llegaron, por causa.

        **Todos los numeros del embudo son una cota inferior**, y hasta ahora
        nadie sabia de cuanto: `EventReporter.log` es un POST fire-and-forget,
        asi que lo que se dispara sin red se pierde sin dejar rastro. La nota
        que habia escrita decia —con razon— que medir cuanto se pierde es mas
        barato que construir la cola offline a ciegas. Esto es la medida.

        Dos causas, y piden arreglos OPUESTOS:

          `sin_red`    la peticion ni salio -> lo arregla una cola offline.
          `rechazado`  llego y NO se guardo. `/client-event` devuelve
                       `202 {"logged": false}` cuando el INSERT falla, y el
                       cliente daba por bueno cualquier HTTP: durante el bug de
                       los NULL en `device_first_seen` los eventos de la web se
                       cayeron asi, invisibles desde los dos lados a la vez.
                       Aqui no hay cola que valga: hay un bug en el servidor.

        **MAX por dispositivo, no suma.** El cliente manda un total monotonico
        desde la instalacion, adjunto a cada evento que si sale; sumar las filas
        contaria el mismo evento perdido tantas veces como informes lo lleven.

        `devices_reporting` es el denominador honesto: solo cuenta aparatos que
        han mandado la clave, no todo el parque. Y **lo que esto NO ve** es el
        aparato que pierde eventos y no vuelve a conectar jamas — ese suelo es
        irreducible, porque el contador viaja con el siguiente evento que sale.

        Itera el cursor y solo mira filas cuyo `props` contiene la clave: la
        tabla `events` es la unica que crece con el trafico.
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            por_device: Dict[str, Dict[str, int]] = {}
            c.execute(
                "SELECT device_id, props FROM events "
                " WHERE props IS NOT NULL AND props LIKE '%\"_losses\"%'"
                "   AND timestamp >= datetime('now', ?)",
                (f'-{int(days)} days',),
            )
            for fila in c:
                dev = fila['device_id'] or 'anon'
                try:
                    perdidas = (json.loads(fila['props']) or {}).get('_losses')
                except (TypeError, ValueError):
                    continue
                if not isinstance(perdidas, dict):
                    continue
                acc = por_device.setdefault(dev, {})
                for causa, n in perdidas.items():
                    try:
                        n = int(n)
                    except (TypeError, ValueError):
                        continue
                    # MAX, no suma: el contador del cliente es acumulado.
                    if n > acc.get(str(causa), 0):
                        acc[str(causa)] = n

            por_causa: Dict[str, int] = {}
            for acc in por_device.values():
                for causa, n in acc.items():
                    por_causa[causa] = por_causa.get(causa, 0) + n

            c.execute(
                "SELECT COUNT(DISTINCT device_id) AS n FROM events "
                " WHERE device_id IS NOT NULL"
                "   AND timestamp >= datetime('now', ?)",
                (f'-{int(days)} days',),
            )
            activos = int((c.fetchone() or {'n': 0})['n'] or 0)

            return {
                'window_days': int(days),
                'by_cause': por_causa,
                'devices_reporting': len(por_device),
                'devices_total': activos,
                'note': (
                    'MAX por dispositivo (el contador del cliente es un total '
                    'monotonico). NO ve al aparato que pierde eventos y no '
                    'vuelve a conectar nunca: ese suelo es irreducible.'
                ),
            }
        except sqlite3.OperationalError:
            return {'window_days': int(days), 'by_cause': {},
                    'devices_reporting': 0, 'devices_total': 0}
        finally:
            conn.close()

    def acoustic_gap_breakdown(self) -> Dict[str, Any]:
        """De los tracks SIN huella acustica: ¿son legado, o siguen entrando?

        Es LA pregunta, y no la contestaba nada. El reparto por plataforma
        (`without_chromaprint_by_platform`) dice de donde viene lo NUEVO, pero
        se sella desde 2026-08-26 y no puede explicar el agujero historico.

        Y el agujero historico casi seguro NO es «movil no puede»: `/analyze`
        llama a `_attach_acoustic` INCONDICIONALMENTE sobre el fichero subido,
        asi que todo track analizado por Render sale con huella venga de donde
        venga, movil incluido. Y `/cache-analysis` tambien, porque el motor
        local manda el chromaprint que calculo el. Las tres vias por las que un
        track se queda sin huella son otras:

          1. Se analizo ANTES de que `_attach_acoustic` existiera.
          2. Dio cache-hit en el pre-check por huella y nunca subio el audio.
          3. Venia del motor local ANTES de que este mandara el chromaprint.

        Las tres son legado, y las tres las cierra el backfill del cliente.

        `newest_without` es el numero que decide: si es de hace meses, el
        agujero esta cerrado y solo hace falta que el backfill llegue a mas
        sitios. Si es de hoy, hay algo activo produciendo tracks sin huella y
        ampliar el backfill seria achicar agua sin tapar la via.

        Y cuando la via esta abierta hay DOS ejes que hay que leer juntos, cada
        uno separando una cosa distinta: `by_engine_last_30d` dice QUIEN lo
        analizo y `by_outcome_last_30d` dice si ese analisis SALIO BIEN. Con
        solo el primero, «el fallback de un fichero que librosa no puede leer»
        —que sale sin huella a proposito— y «un analisis correcto que aun asi
        salio sin huella» —que es un bug— son indistinguibles.
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            sin = "chromaprint IS NULL OR chromaprint = ''"

            c.execute(f"SELECT COUNT(*) AS n FROM tracks WHERE {sin}")
            total = int(c.fetchone()['n'] or 0)

            c.execute(
                "SELECT COALESCE(engine_source, 'unknown') AS e, COUNT(*) AS n"
                f"  FROM tracks WHERE {sin} GROUP BY e ORDER BY n DESC"
            )
            por_motor = {str(r['e']): int(r['n'] or 0) for r in c.fetchall()}

            # El MISMO reparto, pero solo sobre lo RECIENTE — y esta es la
            # mitad que de verdad se usa.
            #
            # Medido el 2026-08-27: 62.919 de los 64.264 sin huella son
            # anteriores a 30 dias. Con las dos poblaciones en un solo
            # `by_engine`, el reparto de los ~1.300 recientes queda enterrado
            # bajo el legado y no se puede diagnosticar POR QUE siguen
            # entrando. Es el mismo fallo que tener «AudD no lo reconoce» y
            # «lo tiramos nosotros» compartiendo contador: el numero es
            # correcto y no sirve para decidir nada.
            #
            # Lo que separa: si los recientes son `local_engine`, es un motor
            # viejo que no manda chromaprint y se arregla solo segun actualice
            # la gente. Si son `render`, `_attach_acoustic` esta fallando sobre
            # audio real y hay algo que mirar.
            c.execute(
                "SELECT COALESCE(engine_source, 'unknown') AS e, COUNT(*) AS n"
                f"  FROM tracks WHERE ({sin})"
                "   AND substr(analyzed_at,1,10) >= date('now','-30 days')"
                " GROUP BY e ORDER BY n DESC"
            )
            por_motor_30d = {str(r['e']): int(r['n'] or 0) for r in c.fetchall()}

            # El OTRO eje: de los recientes, ¿el analisis salio bien?
            #
            # `by_engine_last_30d` separa uno de los tres candidatos a la via
            # abierta (`local_engine` = motor viejo que no manda chromaprint, se
            # cura solo). Los otros dos NO los separa, y piden acciones
            # OPUESTAS:
            #
            #   `failed_fallback`  el fallback de `/analyze` para cuando librosa
            #                      no puede con el fichero. Escribe la fila con
            #                      bpm=0, sin key y SIN llamar a
            #                      `_attach_acoustic` — a proposito: un analisis
            #                      fallido no debe sembrar clusters con una
            #                      duracion basura. Sale sin huella POR DISEÑO;
            #                      aqui no hay nada que arreglar.
            #   `never_tried`      `/recognize` guarda su deteccion en `tracks` y
            #                      NO llama a `_attach_acoustic`, tambien a
            #                      proposito: trabaja sobre un fragmento corto
            #                      y la huella de un fragmento la descarta el
            #                      clustering por duracion. Tampoco hay nada
            #                      que arreglar.
            #   `analyzed_ok`      TODO lo demas: filas a las que `_attach_acoustic`
            #                      SI se les paso por encima —el camino normal de
            #                      `/analyze`, el cache-hit por huella, el
            #                      fallback de Render y `/identify`— y aun asi
            #                      salieron sin chromaprint. Corre
            #                      incondicionalmente sobre el fichero subido,
            #                      asi que si la huella falta es que `fpcalc` no
            #                      pudo con ESE audio. AQUI SI HAY BUG.
            #
            # Y OJO al leer `by_engine_last_30d` con esto al lado: el fallback
            # NO sella `engine_source` (decision consciente, ver el comentario
            # de `/analyze`), asi que cae en `unknown`. Un `unknown` RECIENTE no
            # es «no sabemos de donde vino», es casi siempre esto.
            #
            # EL PREDICADO ES EL MARCADOR, NO bpm=0.
            #
            # Aqui habia `bpm <= 0 AND key vacia`, que son las columnas que
            # escribe ese fallback. Parecia equivalente y NO lo es: `/identify`
            # tambien guarda filas —arranca con `bpm = None`, `key = None` y
            # solo las rellena si su re-analisis sale— y tambien llama a
            # `_attach_acoustic`. O sea que una identificacion de AudD cuyo
            # re-analisis no dio BPM caia en `failed_fallback`, que es el cubo
            # etiquetado «por diseño, no hay nada que arreglar» — y ahi SI hay
            # algo: a esa fila `fpcalc` le fallo sobre audio real.
            #
            # El marcador `analysis_status='failed'` lo escribe UN solo sitio
            # (`main.py`, el fallback de /analyze) y viaja dentro de
            # `analysis_json`, porque `save_track` serializa todo `track_data`.
            # Se busca con `instr()` para no sacar los blobs a Python: el
            # analysis_json lleva waveform y curva de energia, y este endpoint
            # ya tumbo produccion una vez por leerlos en memoria.
            #
            # Se aceptan los dos espaciados por si algun dia cambia el
            # `json.dumps` (hoy el de por defecto da `"clave": "valor"`).
            def _marcador(valor):
                return (
                    f"(instr(analysis_json, '\"analysis_status\": \"{valor}\"') > 0"
                    f" OR instr(analysis_json, '\"analysis_status\":\"{valor}\"') > 0)"
                )

            # Y el TERCER caso, que tampoco es un bug: `/recognize` guarda su
            # deteccion en `tracks` y NO pasa por `_attach_acoustic` a
            # proposito — trabaja sobre un fragmento corto, y la huella de un
            # fragmento la descarta el clustering por duracion (±2,5 s).
            #
            # Sin descontarlas, esas filas se contaban como «paso por fpcalc y
            # fallo». Con 407 llamadas en 30 dias son ~218 tracks de ruido
            # justo encima del numero que decide. Sale marcado desde
            # 2026-09-06: las filas ANTERIORES siguen en `analyzed_ok`, asi que
            # ese cubo esta inflado hasta que roten los 30 dias.
            c.execute(
                "SELECT COUNT(*) AS n,"
                f"  SUM(CASE WHEN {_marcador('failed')} THEN 1 ELSE 0 END) AS fallidos,"
                f"  SUM(CASE WHEN {_marcador('recognize_only')} THEN 1 ELSE 0 END)"
                "     AS sin_intento"
                f"  FROM tracks WHERE ({sin})"
                "   AND substr(analyzed_at,1,10) >= date('now','-30 days')"
            )
            r = c.fetchone()
            recientes = int(r['n'] or 0)
            fallidos = int(r['fallidos'] or 0)
            sin_intento = int(r['sin_intento'] or 0)

            # OJO con la comparacion de fechas. `analyzed_at` se guarda con
            # `datetime.now().isoformat()` -> 'YYYY-MM-DDTHH:MM:SS.ffffff',
            # mientras que `datetime('now')` de SQLite da 'YYYY-MM-DD HH:MM:SS'.
            # Comparadas como texto, la 'T' (0x54) es MAYOR que el espacio
            # (0x20), asi que cualquier registro del mismo dia ordena despues y
            # el corte se va un dia. Se compara solo la parte de FECHA, que
            # ademas es lo que el bucket promete.
            c.execute(
                "SELECT"
                "  SUM(CASE WHEN analyzed_at IS NULL THEN 1 ELSE 0 END) AS sin_fecha,"
                "  SUM(CASE WHEN substr(analyzed_at,1,10) >= date('now','-7 days')"
                "           THEN 1 ELSE 0 END) AS d7,"
                "  SUM(CASE WHEN substr(analyzed_at,1,10) >= date('now','-30 days')"
                "           THEN 1 ELSE 0 END) AS d30"
                f"  FROM tracks WHERE {sin}"
            )
            r = c.fetchone()
            sin_fecha = int(r['sin_fecha'] or 0)
            d7 = int(r['d7'] or 0)
            d30 = int(r['d30'] or 0)

            c.execute(
                "SELECT MAX(analyzed_at) AS m FROM tracks"
                f" WHERE ({sin}) AND analyzed_at IS NOT NULL"
            )
            newest = c.fetchone()['m']

            # El MISMO maximo, pero descontando las dos causas que salen sin
            # huella POR DISEÑO. Y es otro numero, no un matiz.
            #
            # `newest_without` mira TODAS las filas sin chromaprint, asi que
            # una sola pulsacion de Escuchar (`recognize_only`) o un fichero
            # que librosa no puede leer (`failed`) lo pone en hoy. Con eso, «la
            # via sigue abierta» y «alguien uso Escuchar esta tarde» dan
            # exactamente la misma lectura — y piden acciones opuestas: la
            # primera es un bug que hay que perseguir, la segunda no es nada.
            #
            # Es el mismo fallo que ya tenia el eje de motor antes de partirlo
            # en `by_outcome`, un nivel mas abajo: alli se partio el CONTEO y
            # se dejo la FECHA compartida.
            #
            # Y ahora mismo es la fecha lo que decide. El 2026-09-06 se arreglo
            # que `ensure_fpcalc` memoizara el FALLO (la huella se apagaba
            # entera para todo el mundo hasta el proximo deploy, ~682 tracks en
            # una rafaga). Esos 682 estan DENTRO de la ventana de 30 dias y la
            # dominan, asi que `by_outcome_last_30d.analyzed_ok` seguira alto
            # un mes entero aunque no vuelva a entrar ni uno. La unica pregunta
            # que queda —¿sigue entrando DESPUES del arreglo?— la contesta esta
            # fecha, y solo si excluye lo que sale sin huella a proposito.
            c.execute(
                "SELECT MAX(analyzed_at) AS m FROM tracks"
                f" WHERE ({sin}) AND analyzed_at IS NOT NULL"
                f"   AND NOT {_marcador('failed')}"
                f"   AND NOT {_marcador('recognize_only')}"
            )
            newest_ok = c.fetchone()['m']

            # Y el reparto por resultado tambien a 7 dias, por lo mismo: con
            # solo la ventana de 30, un arreglo desplegado hoy no se puede
            # comprobar hasta dentro de un mes.
            c.execute(
                "SELECT COUNT(*) AS n,"
                f"  SUM(CASE WHEN {_marcador('failed')} THEN 1 ELSE 0 END) AS fallidos,"
                f"  SUM(CASE WHEN {_marcador('recognize_only')} THEN 1 ELSE 0 END)"
                "     AS sin_intento"
                f"  FROM tracks WHERE ({sin})"
                "   AND substr(analyzed_at,1,10) >= date('now','-7 days')"
            )
            r = c.fetchone()
            recientes7 = int(r['n'] or 0)
            fallidos7 = int(r['fallidos'] or 0)
            sin_intento7 = int(r['sin_intento'] or 0)

            # ¿De CUANTOS APARATOS vienen? Con solo el conteo, «un DJ con 300
            # ficheros rotos» y «300 DJs con uno cada uno» se leen igual, y
            # piden cosas opuestas: lo primero es un lote y se olvida, lo
            # segundo es un fallo del producto. El 2026-09-27 salieron 289
            # fallbacks y 404 analisis OK sin huella en 7 dias, y la unica
            # forma de saber cual de las dos era fue abrir los logs de Render.
            #
            # El aparato ya estaba apuntado: el envoltorio de `/analyze` llama
            # a `registrar_analista` en TODAS sus salidas —el fallback
            # incluido— con el `X-Device-Id` que el cliente manda al analizar.
            # Nadie lo cruzaba. Estas filas no tienen huella acustica, asi que
            # su clave en `track_analyzers` es la huella del fichero.
            #
            # En las DOS ventanas: la de 7 dias para lo de ahora, y la de 30
            # para poder leer una rafaga que ya paso (la del 27-sep sale del
            # corte de 7 dias antes de la lectura siguiente).
            aparatos7 = self._aparatos_de_lo_reciente(c, sin, _marcador, 7)
            aparatos30 = self._aparatos_de_lo_reciente(c, sin, _marcador, 30)

            return {
                'without_chromaprint': total,
                'by_engine': por_motor,
                # El reparto que se usa para decidir: solo lo reciente. El de
                # arriba lo domina el legado y no dice nada del ahora.
                'by_engine_last_30d': por_motor_30d,
                # Y el eje que dice cual de los recientes es un BUG y cual sale
                # sin huella por diseño. Ver el comentario de arriba.
                'by_outcome_last_30d': {
                    'failed_fallback': fallidos,
                    'never_tried': sin_intento,
                    'analyzed_ok': max(recientes - fallidos - sin_intento, 0),
                },
                'by_age': {
                    'last_7d': d7,
                    # Acumulados, no excluyentes: 'last_30d' INCLUYE los 7.
                    'last_30d': d30,
                    'older': max(total - d30 - sin_fecha, 0),
                    'no_date': sin_fecha,
                },
                'by_outcome_last_7d': {
                    'failed_fallback': fallidos7,
                    'never_tried': sin_intento7,
                    'analyzed_ok': max(recientes7 - fallidos7 - sin_intento7, 0),
                },
                # De cuantos aparatos y de que plataforma vienen los de arriba.
                # `None` = no se pudo calcular (BD sin `track_analyzers`).
                'devices_last_7d': aparatos7,
                'devices_last_30d': aparatos30,
                # El dato que decide si esto es legado o una via abierta.
                #
                # OJO: este mira TODAS las filas sin huella, las que salen asi
                # por diseño incluidas. Se mantiene por continuidad de la serie
                # de `funnel_data/`, pero para decidir usa el de abajo.
                'newest_without': newest,
                # El mismo maximo SIN las dos causas por diseño. Este es el que
                # dice si la via sigue abierta: si es anterior al ultimo
                # arreglo, esta cerrada por muy alto que siga el conteo de 30
                # dias (que arrastra la rafaga vieja durante un mes).
                'newest_analyzed_ok_without': newest_ok,
            }
        except sqlite3.OperationalError:
            # BD antigua sin chromaprint/engine_source.
            return {}
        finally:
            conn.close()

    @staticmethod
    def _aparatos_de_lo_reciente(c, sin: str, marcador,
                                 dias: int) -> Optional[Dict]:
        """De las filas sin huella de los ultimos [dias] dias, por resultado:
        de cuantos aparatos vienen y de que plataforma.

        `failed_fallback` y `analyzed_ok` (los dos que importan; `never_tried`
        es `/recognize` y no entra por `/analyze`). Para cada uno:

          devices              aparatos distintos que tienen esas filas
          rows_without_device  filas sin ningun aparato apuntado (cliente que
                               no mando `X-Device-Id`, o anterior al
                               2026-09-26, cuando `registrar_analista` empezo
                               a correr en todas las salidas de /analyze)
          by_platform          filas por plataforma. En el fallback, `unknown`
                               es lo anterior al 2026-09-29, cuando empezo a
                               sellarla.
        """
        grupos = {
            'failed_fallback': marcador('failed'),
            'analyzed_ok': (f"NOT {marcador('failed')}"
                            f" AND NOT {marcador('recognize_only')}"),
        }
        corte = f"date('now','-{int(dias)} days')"
        base = (f"FROM tracks t WHERE ({sin})"
                f" AND substr(t.analyzed_at,1,10) >= {corte}")
        salida = {}
        try:
            for nombre, cond in grupos.items():
                c.execute(
                    "SELECT COUNT(DISTINCT ta.device_id) AS d FROM tracks t"
                    " JOIN track_analyzers ta ON ta.fingerprint = t.fingerprint"
                    f" WHERE ({sin})"
                    f" AND substr(t.analyzed_at,1,10) >= {corte}"
                    f" AND {cond}"
                )
                aparatos = int(c.fetchone()['d'] or 0)
                c.execute(
                    "SELECT COUNT(*) AS n " + base + f" AND {cond}"
                    " AND NOT EXISTS (SELECT 1 FROM track_analyzers ta"
                    "                 WHERE ta.fingerprint = t.fingerprint)"
                )
                sin_aparato = int(c.fetchone()['n'] or 0)
                c.execute(
                    "SELECT COALESCE(t.platform, 'unknown') AS p, COUNT(*) AS n "
                    + base + f" AND {cond} GROUP BY p ORDER BY n DESC"
                )
                por_plataforma = {str(r['p']): int(r['n'] or 0)
                                  for r in c.fetchall()}
                salida[nombre] = {
                    'devices': aparatos,
                    'rows_without_device': sin_aparato,
                    'by_platform': por_plataforma,
                }
        except sqlite3.OperationalError:
            # BD sin `track_analyzers` o sin `platform`: mejor «no lo se» que
            # un cero que parezca una medida.
            return None
        return salida

    def count_engine_sources(self) -> Dict[str, int]:
        """Counts de tracks por engine_source.

        Los NULL (origen sin sellar) se reportan como 'unknown' EN VEZ de
        excluirse: ocultarlos hacia que el panel mostrara "todo render" cuando
        en realidad los analisis locales entran via /cache-analysis y se
        guardaban sin engine_source. Mostrarlos como 'unknown' refleja la
        realidad y deja ver como crece 'local_engine' segun se sellan."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT COALESCE(engine_source, 'unknown') AS engine_source, "
                'COUNT(*) AS n FROM tracks GROUP BY 1'
            )
            return {r['engine_source']: r['n'] for r in c.fetchall()}
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

    def backfill_engine_source(self, value: str = 'local_engine',
                               dry_run: bool = True) -> Dict:
        """Sella engine_source en los tracks historicos sin etiquetar (NULL).

        Esos NULL vienen casi todos de /cache-analysis (subidas del motor
        local guardadas antes de instrumentar engine_source); los de Render ya
        estan sellados 'render'. dry_run=True solo inspecciona (cuantos NULL y
        su reparto por bpm_source, para verlo antes de tocar). dry_run=False
        aplica UPDATE engine_source=value WHERE engine_source IS NULL."""
        conn = self._open_conn()
        try:
            c = conn.cursor()
            total = c.execute('SELECT COUNT(*) AS n FROM tracks').fetchone()['n']
            null_before = c.execute(
                'SELECT COUNT(*) AS n FROM tracks WHERE engine_source IS NULL'
            ).fetchone()['n']
            # Reparto por bpm_source de los NULL — best-effort (requiere json1).
            # Util para ver cuantos son analisis reales ('local_engine') vs
            # imports/reconocimiento ('id3', 'rekordbox', 'audd', ...).
            bpm_breakdown: Dict[str, int] = {}
            try:
                rows = c.execute(
                    "SELECT COALESCE(json_extract(analysis_json,'$.bpm_source'),"
                    "'(sin bpm_source)') AS bs, COUNT(*) AS n "
                    'FROM tracks WHERE engine_source IS NULL GROUP BY bs '
                    'ORDER BY n DESC'
                ).fetchall()
                bpm_breakdown = {r['bs']: r['n'] for r in rows}
            except sqlite3.OperationalError:
                bpm_breakdown = {'(json_extract no disponible)': null_before}
            updated = 0
            if not dry_run and null_before:
                c.execute(
                    'UPDATE tracks SET engine_source = ? WHERE engine_source IS NULL',
                    (value,),
                )
                conn.commit()
                updated = c.rowcount
            return {
                'dry_run': dry_run,
                'value': value,
                'total_tracks': total,
                'null_before': null_before,
                'bpm_source_breakdown': bpm_breakdown,
                'updated': updated,
            }
        except sqlite3.OperationalError:
            return {'error': 'tabla tracks no disponible'}
        finally:
            conn.close()

    def get_fingerprint_stats(self) -> Dict[str, int]:
        """Stats agregadas para el panel admin: cuantos tracks tienen
        fingerprint, cuantos no, y cuantas colisiones hay (mismo fp,
        distinto id). Las colisiones son la senal mas clara de que el
        dedup actual exact-match esta dejando pasar duplicados — si la
        cifra crece con el tiempo, justifica invertir en Hamming distance
        (item 9 del backlog).
        """
        conn = self._open_conn()
        try:
            c = conn.cursor()
            stats = {
                'total_tracks': 0,
                'with_fingerprint': 0,
                'without_fingerprint': 0,
                'unique_fingerprints': 0,
                'collision_groups': 0,
                'collision_extra_rows': 0,
            }
            r = c.execute('SELECT COUNT(*) AS n FROM tracks').fetchone()
            stats['total_tracks'] = int(r['n']) if r else 0

            r = c.execute(
                'SELECT COUNT(*) AS n FROM tracks '
                "WHERE fingerprint IS NOT NULL AND fingerprint != ''"
            ).fetchone()
            stats['with_fingerprint'] = int(r['n']) if r else 0
            stats['without_fingerprint'] = stats['total_tracks'] - stats['with_fingerprint']

            r = c.execute(
                'SELECT COUNT(DISTINCT fingerprint) AS n FROM tracks '
                "WHERE fingerprint IS NOT NULL AND fingerprint != ''"
            ).fetchone()
            stats['unique_fingerprints'] = int(r['n']) if r else 0

            # Colisiones: grupos con >=2 tracks distintos compartiendo fp.
            # "collision_extra_rows" = filas que sobran (cada grupo de N
            # aporta N-1). Si suma 0, el dedup actual cubre todo.
            r = c.execute(
                'SELECT COUNT(*) AS groups, COALESCE(SUM(n - 1), 0) AS extras '
                'FROM (SELECT fingerprint, COUNT(*) AS n FROM tracks '
                "      WHERE fingerprint IS NOT NULL AND fingerprint != '' "
                '      GROUP BY fingerprint HAVING n > 1)'
            ).fetchone()
            if r:
                stats['collision_groups'] = int(r['groups'])
                stats['collision_extra_rows'] = int(r['extras'])
            return stats
        except sqlite3.OperationalError:
            return {
                'total_tracks': 0,
                'with_fingerprint': 0,
                'without_fingerprint': 0,
                'unique_fingerprints': 0,
                'collision_groups': 0,
                'collision_extra_rows': 0,
            }
        finally:
            conn.close()

    def count_analysis_sources(self) -> Dict[str, Dict[str, int]]:
        """Breakdown agregado de `*_source` (bpm, key, genre, track_type)
        a partir de los analisis guardados en `tracks.analysis_json`.

        Las columnas fisicas no existen — los sources viven dentro del
        JSON. Usamos `json_extract` (SQLite json1, presente en builds
        modernas). Si el motor no tiene json1, devuelve dict vacio.

        Returns:
            {
              'bpm': {'rekordbox': 12, 'local_engine': 80, ...},
              'key': {...},
              'genre': {...},
              'track_type': {...},
            }
        """
        fields = ('bpm_source', 'key_source', 'genre_source', 'track_type_source')
        out: Dict[str, Dict[str, int]] = {f.replace('_source', ''): {} for f in fields}
        conn = self._open_conn()
        try:
            c = conn.cursor()
            for field in fields:
                short = field.replace('_source', '')
                try:
                    rows = c.execute(
                        f"SELECT COALESCE(json_extract(analysis_json, '$.{field}'), 'unknown') AS src, "
                        '       COUNT(*) AS n '
                        '  FROM tracks '
                        ' WHERE analysis_json IS NOT NULL '
                        ' GROUP BY src'
                    ).fetchall()
                    for r in rows:
                        src = r['src'] or 'unknown'
                        out[short][str(src)] = int(r['n'])
                except sqlite3.OperationalError:
                    # json1 no disponible en este SQLite — saltar el campo.
                    continue
            return out
        finally:
            conn.close()

    def count_client_errors_by_context(self, since_hours: int = 24) -> Dict[str, int]:
        """Counts de errores cliente agrupados por context (sufijo despues
        de 'client:'). Util para el panel: ver de un vistazo si chromaprint
        / sync / analysis_api estan petando mas de lo normal en las ultimas
        24h. Tambien cuenta los 'unhandled:*' (middleware global) bajo la
        clave especial '_unhandled'.
        """
        from datetime import datetime, timedelta, timezone
        since_iso = (datetime.now(timezone.utc) - timedelta(hours=since_hours)).strftime('%Y-%m-%d %H:%M:%S')
        conn = self._open_conn()
        try:
            c = conn.cursor()
            rows = c.execute(
                'SELECT endpoint, COUNT(*) AS n FROM analysis_errors '
                'WHERE timestamp >= ? '
                "  AND (endpoint LIKE 'client:%' OR endpoint LIKE 'unhandled:%') "
                'GROUP BY endpoint',
                (since_iso,),
            ).fetchall()
            out: Dict[str, int] = {}
            for r in rows:
                ep = r['endpoint'] or ''
                if ep.startswith('client:'):
                    out[ep[len('client:'):]] = int(r['n'])
                elif ep.startswith('unhandled:'):
                    out['_unhandled'] = out.get('_unhandled', 0) + int(r['n'])
            return out
        except sqlite3.OperationalError:
            return {}
        finally:
            conn.close()

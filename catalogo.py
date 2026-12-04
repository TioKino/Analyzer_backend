"""El catálogo del panel admin: «la biblioteca de DJ Analyzer» (2026-10-24).

Owner: «un catálogo global de todos los tracks analizados». Sale de la tabla
`tracks` de `analysis.db`, que es la memoria colectiva (por huella, sin dueño),
y NO de `sync.db` (las bibliotecas personales): por eso no lleva nombre de
fichero ni aparato. Lo que sí lleva: portada y preview (por huella), BPM y de
dónde salió, tonalidad, género, energía, tipo, cuántos DJs lo tienen, si tiene
huella acústica, cuántas versiones del mismo audio hay (su cluster), la
plataforma que lo analizó y la fecha.

**El orden es una FOTO, y va ENCADENADO** (desde el 2026-12-04, auditoría del
catálogo; owner: «si ordeno por tonalidad y después por género deberían de
salirme todos los del mismo género ordenados por tonalidad»):

  - `orden`/`dir` es la columna que manda y `luego` las que desempatan, en el
    orden en que el DJ las pulsó por última vez (`genero:asc,tonalidad:desc`).
    Detrás van siempre artista, título y el id: dos temas nunca empatan, y el
    orden no depende del `rowid`, que cambia cada vez que una fila se vuelve a
    guardar (`INSERT OR REPLACE`).
  - La primera página ordena TODO lo que casa y guarda los ids (`foto`); las
    siguientes son trozos de esa lista. Hasta ese día cada página era un
    `LIMIT/OFFSET` sobre la tabla viva, y con Render analizando mientras se
    bajaba salían temas repetidos y otros no salían nunca.
  - El texto se ordena sin mayúsculas ni acentos («techno» va con «Techno» y
    «Ábaco» con la A), y lo que no tiene valor va al final en los dos sentidos.
    La tonalidad, como la biblioteca: 1A…12A y después 1B…12B. El año sale de
    su columna (`tracks.year`, que rellena `AnalysisDB.rellenar_el_anio`).
  - Se lee SOLO el índice `idx_tracks_catalogo`, que lleva las columnas de la
    tabla y no el `analysis_json`: con 120.000 temas son unos MB, no 878.
    Buscando se miran TODAS las coincidencias (antes, como mucho 2.000, y eran
    las primeras por artista: ordenando por fecha no salían las más nuevas).
  - **Por nº de DJs** sigue aparte (`_por_djs`, desde `track_popularity`); la
    app no lo pide.
"""

import json
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
from collections import OrderedDict
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional, Tuple

from database import anio_de

POR_PAGINA = 50
MAX_POR_PAGINA = 100
# Por nº de DJs buscando: como mucho cuántos temas se ordenan en memoria.
MAX_COINCIDENCIAS = 2000

_COLUMNAS = (
    "t.fingerprint, t.artist, t.title, t.bpm, t.key, t.camelot, t.genre, "
    "t.energy_dj, t.track_type, t.duration, t.analyzed_at, t.platform, "
    "t.engine_source, t.acoustic_id, t.isrc, t.year, "
    "(t.chromaprint IS NOT NULL AND t.chromaprint != '') AS con_huella, "
    "t.analysis_json"
)


def _fuentes(analysis_json: Optional[str]) -> Dict[str, Optional[str]]:
    """De dónde salió cada dato (solo las de primer nivel: `save_track` aplana
    el JSON al guardar)."""
    try:
        d = json.loads(analysis_json or "{}")
    except (TypeError, ValueError):
        d = {}
    if not isinstance(d, dict):
        d = {}
    anio = d.get("year")
    return {
        "bpm_source": d.get("bpm_source"),
        "key_source": d.get("key_source"),
        "genre_source": d.get("genre_source"),
        "year": str(anio) if anio not in (None, "", 0) else None,
    }


def _fila(r: sqlite3.Row, djs: Dict[str, int], versiones: Dict[str, int],
          con_preview: Callable[[str], bool], base_url: str) -> dict:
    fp = r["fingerprint"] or ""
    cluster = r["acoustic_id"] or ""
    fila = {
        "fingerprint": fp,
        "artist": r["artist"] or "",
        "title": r["title"] or "",
        "bpm": r["bpm"],
        "key": r["key"],
        "camelot": r["camelot"],
        "genre": r["genre"],
        "energy_dj": r["energy_dj"],
        "track_type": r["track_type"],
        "duration": r["duration"],
        "analyzed_at": r["analyzed_at"],
        "platform": r["platform"],
        "engine_source": r["engine_source"],
        "isrc": r["isrc"],
        "con_huella": bool(r["con_huella"]),
        "cluster": cluster or None,
        "versiones": versiones.get(cluster, 1) if cluster else 1,
        "djs": djs.get(cluster or fp, 0),
        "con_preview": bool(fp) and con_preview(fp),
        # A Render y sin buscar en internet: la del catálogo es la que hay.
        "artwork_url": f"{base_url}/artwork/{fp}?online=0" if fp and base_url else "",
    }
    fila["preview_url"] = (f"{base_url}/preview/{fp}"
                           if fila["con_preview"] and base_url else "")
    fila.update(_fuentes(r["analysis_json"]))
    # El de su columna, que es por el que se ordena (el del JSON, si aún no
    # la ha rellenado `rellenar_el_anio`).
    fila["year"] = r["year"] or fila["year"]
    return fila


def _djs_de(conn, claves: List[str]) -> Dict[str, int]:
    claves = [c for c in claves if c]
    if not claves:
        return {}
    marcas = ",".join("?" for _ in claves)
    try:
        return {
            r[0]: int(r[1] or 0)
            for r in conn.execute(
                f"SELECT fingerprint, dj_count FROM track_popularity "
                f"WHERE fingerprint IN ({marcas})", claves)
        }
    except sqlite3.OperationalError:  # BD sin la tabla (tests, motor local)
        return {}


def _versiones_de(conn, clusters: List[str]) -> Dict[str, int]:
    clusters = sorted({c for c in clusters if c})
    if not clusters:
        return {}
    marcas = ",".join("?" for _ in clusters)
    return {
        r[0]: int(r[1])
        for r in conn.execute(
            f"SELECT acoustic_id, COUNT(*) FROM tracks INDEXED BY idx_acoustic "
            f"WHERE acoustic_id IN ({marcas}) GROUP BY acoustic_id", clusters)
    }


def _como_like(q: str) -> str:
    q = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{q}%"


# Los valores que guarda el clasificador (`spectral_classifier.py`); el cliente
# los enseña con su nombre (`trackTypes` de `genre_constants.dart`).
TIPOS = ("opener", "warmup", "builder", "peak_time", "anthem", "cooldown",
         "closing")
MOTORES = ("render", "local_engine", "sin_sellar")


def _buscando(q: str):
    return ("SELECT rowid FROM tracks INDEXED BY idx_tracks_ficha "
            "WHERE (artist LIKE ? ESCAPE '\\' OR title LIKE ? ESCAPE '\\') "
            "AND bpm > 0 LIMIT ?", [_como_like(q), _como_like(q), MAX_COINCIDENCIAS])


def _conjuntos(*, q, cluster, genero, bpm_min, bpm_max, camelot, energia_min,
               energia_max, tipo, plataforma, motor, huella, isrc,
               sin_bpm_fuera=True):
    """Cada filtro, como el conjunto de `rowid` que saca SU índice (sin leer
    la tabla). `dentro`: el tema tiene que estar; `fuera`: no puede."""
    dentro, fuera = [], []
    if q:
        dentro.append(_buscando(q))
    if cluster:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_acoustic "
                       "WHERE acoustic_id = ?", [cluster]))
    if genero:
        # Sin mayúsculas: el índice entero (solo el índice, sin la tabla).
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_genre "
                       "WHERE genre = ? COLLATE NOCASE", [genero]))
    if bpm_min is not None or bpm_max is not None:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_bpm "
                       "WHERE bpm > 0 AND bpm >= ? AND bpm <= ?",
                       [float(bpm_min or 0), float(bpm_max if bpm_max is not None else 1e9)]))
    elif sin_bpm_fuera:
        # Solo lo ANALIZADO: fuera las filas a 0 (un fallback, lo que siembra
        # Escuchar), que son pocas. (La foto ya pide `bpm > 0` en su índice.)
        fuera.append(("SELECT rowid FROM tracks INDEXED BY idx_bpm "
                      "WHERE bpm IS NULL OR bpm <= 0", []))
    if camelot:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_camelot "
                       "WHERE camelot = ?", [camelot.upper()]))
    if energia_min is not None or energia_max is not None:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_energy "
                       "WHERE energy_dj >= ? AND energy_dj <= ?",
                       [int(energia_min or 0), int(energia_max if energia_max is not None else 99)]))
    if tipo:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_tracks_track_type "
                       "WHERE track_type = ?",
                       [tipo.strip().lower().replace(" ", "_")]))
    if plataforma:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_tracks_platform "
                       "WHERE platform = ?", [plataforma]))
    if motor == "sin_sellar":
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_tracks_engine "
                       "WHERE engine_source IS NULL OR engine_source = ''", []))
    elif motor:
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_tracks_engine "
                       "WHERE engine_source = ?", [motor]))
    if huella in ("con", "sin"):
        # Las huellas pesan KB: del índice solo se leen las que NO hay.
        sin = ("SELECT rowid FROM tracks INDEXED BY idx_chromaprint "
               "WHERE chromaprint IS NULL OR chromaprint = ''", [])
        (dentro if huella == "sin" else fuera).append(sin)
    if isrc == "con":
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_isrc "
                       "WHERE isrc > ''", []))
    elif isrc == "sin":
        dentro.append(("SELECT rowid FROM tracks INDEXED BY idx_isrc "
                       "WHERE isrc IS NULL OR isrc = ''", []))
    return dentro, fuera


def _dia_siguiente(dia: str) -> str:
    return (date.fromisoformat(dia) + timedelta(days=1)).isoformat()


# ── El orden encadenado (2026-12-04) ──────────────────────────────────────
# Cada columna de la tabla, con su columna de `tracks` y cómo se compara. Los
# nombres son los de `kOrdenDelCatalogo` del cliente.
COLUMNAS = {
    "fecha": "analyzed_at",
    "titulo": "title",
    "artista": "artist",
    "genero": "genre",
    "bpm": "bpm",
    "tonalidad": "camelot",
    "energia": "energy_dj",
    "tipo": "track_type",
    "duracion": "duration",
    "anio": "year",
}
# Cuántas columnas encadenadas se atienden (la que manda incluida).
MAX_ORDENES = 5
# Fotos guardadas a la vez (cada una son los ids de lo que casa: ~10 MB con
# 120.000 temas) y cuánto vale una.
MAX_FOTOS = 3
FOTO_VALE_S = 30 * 60

_SUELTAS = {"ø": "o", "æ": "ae", "œ": "oe", "ł": "l", "đ": "d", "ß": "ss",
            "ð": "d", "þ": "th", "ı": "i"}


def clave_de_texto(s) -> Optional[str]:
    """Sin mayúsculas ni acentos, y sin lo que no es letra ni número delante
    («¡Hola!», « Espacio», «(Remix)»). `None` = sin valor. Espejo de
    `claveDeTexto` (`orden_del_catalogo.dart`)."""
    if s is None:
        return None
    s = str(s)
    if s.isascii():
        t = s.lower().strip()
    else:
        t = unicodedata.normalize("NFKD", s)
        t = "".join(c for c in t if not unicodedata.combining(c)).lower()
        t = "".join(_SUELTAS.get(c, c) for c in t).strip()
    if t and not t[0].isalnum():
        i = 0
        while i < len(t) and not t[i].isalnum():
            i += 1
        if i < len(t):
            t = t[i:]
    return t or None


_CAMELOT = re.compile(r"^\s*0*(\d{1,2})\s*([ab])\s*$", re.I)


def clave_de_tonalidad(camelot) -> Optional[int]:
    """1A…12A son 1…12 y 1B…12B son 13…24, como `TrackSorter` de la
    biblioteca. Lo que no es un Camelot, sin valor."""
    m = _CAMELOT.match(str(camelot or ""))
    if not m:
        return None
    n = int(m.group(1))
    if not 1 <= n <= 12:
        return None
    return n + (12 if m.group(2).lower() == "b" else 0)


def _positivo(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _entero(v) -> Optional[int]:
    try:
        return int(v) if v is not None and v != "" else None
    except (TypeError, ValueError):
        return None


def _fecha(v) -> Optional[str]:
    v = (v or "").strip() if isinstance(v, str) else v
    return v or None


def _anio(v) -> Optional[int]:
    a = anio_de(v)
    return int(a) if a else None


_CLAVES = {
    "fecha": _fecha,
    "titulo": clave_de_texto,
    "artista": clave_de_texto,
    "genero": clave_de_texto,
    "bpm": _positivo,
    "tonalidad": clave_de_tonalidad,
    "energia": _entero,
    "tipo": clave_de_texto,
    "duracion": _positivo,
    "anio": _anio,
}


def leer_ordenes(orden: str, dir: str, luego: str = "") -> List[Tuple[str, str]]:
    """La columna que manda y las que desempatan, sin repetir ninguna. Lo que
    no se entiende se ignora (un cliente viejo manda solo `orden`)."""
    salida: List[Tuple[str, str]] = []
    pares = [(orden, dir)] + [
        tuple((p.split(":", 1) + ["asc"])[:2]) for p in (luego or "").split(",") if p]
    for col, d in pares:
        col = (col or "").strip()
        if col not in COLUMNAS or any(c == col for c, _ in salida):
            continue
        salida.append((col, "asc" if (d or "").strip() == "asc" else "desc"))
        if len(salida) >= MAX_ORDENES:
            break
    return salida or [("fecha", "desc")]


def ordenar(filas: List[tuple], ordenes: List[Tuple[str, str]]) -> List[tuple]:
    """[filas] son `(id, clave de la 1.ª columna, de la 2.ª…, artista, título)`
    con las claves ya calculadas (`None` = sin valor). Ordena por la primera,
    desempata con las siguientes y después con artista, título e id. Lo que no
    tiene valor va al final en los dos sentidos. Pasadas estables de la menos
    importante a la que manda (el `reverse` de Python conserva el orden de los
    empates)."""
    n = len(ordenes)
    # Los desempates fijos, en ascendente y de una vez.
    filas = sorted(filas, key=lambda f: (f[n + 1] is None, f[n + 1] or "",
                                         f[n + 2] is None, f[n + 2] or "", f[0]))
    for k in range(n - 1, -1, -1):
        i, desc = k + 1, ordenes[k][1] == "desc"
        hay = next((f[i] for f in filas if f[i] is not None), None)
        if hay is None:
            continue  # nadie tiene valor: no cambia nada
        neutro = 0 if isinstance(hay, (int, float)) else ""
        sin_valor = any(f[i] is None for f in filas)
        if not desc:
            filas.sort(key=lambda f: (f[i] is None, neutro if f[i] is None else f[i]))
            continue
        filas.sort(key=lambda f: neutro if f[i] is None else f[i], reverse=True)
        if sin_valor:
            filas.sort(key=lambda f: f[i] is None)
    return filas


_fotos: "OrderedDict[str, tuple]" = OrderedDict()
_cerrojo_fotos = threading.Lock()
_cerrojo_hacer = threading.Lock()


def _foto_guardada(token: Optional[str], clave: tuple) -> Optional[List[str]]:
    if not token:
        return None
    with _cerrojo_fotos:
        f = _fotos.get(token)
        if not f or f[0] != clave or time.monotonic() - f[2] > FOTO_VALE_S:
            return None
        return f[1]


def _guardar_foto(clave: tuple, ids: List[str]) -> str:
    token = secrets.token_hex(8)
    with _cerrojo_fotos:
        _fotos[token] = (clave, ids, time.monotonic())
        while len(_fotos) > MAX_FOTOS:
            _fotos.popitem(last=False)
    return token


def olvidar_las_fotos() -> None:
    """Para los tests."""
    with _cerrojo_fotos:
        _fotos.clear()


def _hacer_la_foto(conn, *, q, ordenes, filtros, desde, hasta, cluster) -> List[str]:
    """Los ids de lo que casa, en su orden. Solo lee `idx_tracks_catalogo`
    (y los índices de los filtros que no lleva)."""
    columnas = [COLUMNAS[c] for c, _ in ordenes]
    donde = ["bpm > 0"]
    params: list = []
    if q:
        donde.append("(artist LIKE ? ESCAPE '\\' OR title LIKE ? ESCAPE '\\')")
        params += [_como_like(q), _como_like(q)]
    if desde:
        donde.append("analyzed_at >= ?")
        params.append(desde)
    if hasta:
        donde.append("analyzed_at < ?")
        params.append(hasta)
    dentro, fuera = _conjuntos(q=None, cluster=cluster, sin_bpm_fuera=False, **filtros)
    for sql, ps in dentro:
        donde.append(f"rowid IN ({sql})")
        params += ps
    for sql, ps in fuera:
        donde.append(f"rowid NOT IN ({sql})")
        params += ps
    sql = (f"SELECT id, {', '.join(columnas)}, artist, title "
           f"FROM tracks INDEXED BY idx_tracks_catalogo WHERE {' AND '.join(donde)}")
    # Artistas y géneros se repiten mucho: cada texto se pasa una vez.
    memo: Dict[str, Optional[str]] = {}

    def texto(v):
        if v is None:
            return None
        k = memo.get(v, memo)
        if k is memo:
            k = memo[v] = clave_de_texto(v)
        return k

    claves = [texto if _CLAVES[c] is clave_de_texto else _CLAVES[c] for c, _ in ordenes]
    filas = [(r[0], *(f(v) for f, v in zip(claves, r[1:1 + len(claves)])),
              texto(r[-2]), texto(r[-1]))
             for r in conn.execute(sql, params)]
    return [f[0] for f in ordenar(filas, ordenes)]


def pagina_del_catalogo(
    conn: sqlite3.Connection,
    *,
    q: str = "",
    orden: str = "fecha",
    luego: str = "",
    genero: Optional[str] = None,
    bpm_min: Optional[float] = None,
    bpm_max: Optional[float] = None,
    camelot: Optional[str] = None,
    energia_min: Optional[int] = None,
    energia_max: Optional[int] = None,
    tipo: Optional[str] = None,
    plataforma: Optional[str] = None,
    motor: Optional[str] = None,
    huella: Optional[str] = None,
    isrc: Optional[str] = None,
    desde: Optional[str] = None,
    hasta: Optional[str] = None,
    cluster: Optional[str] = None,
    dir: str = "desc",
    foto: Optional[str] = None,
    pagina: int = 0,
    por_pagina: int = POR_PAGINA,
    con_preview: Callable[[str], bool] = lambda _fp: False,
    base_url: str = "",
) -> dict:
    """Una página del catálogo. Solo temas ANALIZADOS (`bpm > 0`): las filas a
    0 son el fallback de un análisis fallido o lo que siembra Escuchar."""
    conn.row_factory = sqlite3.Row
    por_pagina = max(1, min(int(por_pagina or POR_PAGINA), MAX_POR_PAGINA))
    pagina = max(0, int(pagina or 0))
    q = (q or "").strip()
    dir = "asc" if dir == "asc" else "desc"
    filtros = dict(
        genero=genero, bpm_min=bpm_min, bpm_max=bpm_max, camelot=camelot,
        energia_min=energia_min, energia_max=energia_max, tipo=tipo,
        plataforma=plataforma, motor=motor if motor in MOTORES else None,
        huella=huella, isrc=isrc)

    token = None
    if orden == "djs":
        ordenes = [("djs", dir)]
        if not q and not cluster:
            # Con este orden no se cruzan filtros: obligaría a recorrer la tabla.
            filas, total, hay_mas = _por_djs(conn, pagina, por_pagina)
        else:
            dentro, fuera = _conjuntos(q=q, cluster=cluster, **filtros)
            filas, total, hay_mas = _por_conjuntos(
                conn, dentro, fuera, desde=None, hasta=None, orden="djs",
                pagina=pagina, por_pagina=por_pagina)
    else:
        ordenes = leer_ordenes(orden, dir, luego)
        if desde or hasta:
            try:
                desde = date.fromisoformat(desde).isoformat() if desde else None
                hasta = _dia_siguiente(hasta) if hasta else None
            except ValueError:
                desde = hasta = None
        clave = (q, tuple(ordenes), tuple(sorted(filtros.items(), key=lambda kv: kv[0])),
                 desde, hasta, cluster)
        ids = _foto_guardada(foto, clave)
        if ids is not None:
            token = foto
        else:
            # Una a la vez: cada una tiene la lista entera en memoria mientras
            # se ordena.
            with _cerrojo_hacer:
                ids = _hacer_la_foto(conn, q=q, ordenes=ordenes, filtros=filtros,
                                     desde=desde, hasta=hasta, cluster=cluster)
            token = _guardar_foto(clave, ids)
        total = len(ids)
        hay_mas = (pagina + 1) * por_pagina < total
        filas = _filas_por_id(conn, ids[pagina * por_pagina:(pagina + 1) * por_pagina])

    djs = _djs_de(conn, [r["acoustic_id"] or r["fingerprint"] for r in filas])
    versiones = _versiones_de(conn, [r["acoustic_id"] for r in filas])
    primera = ordenes[0]
    return {
        "temas": [_fila(r, djs, versiones, con_preview, base_url) for r in filas],
        "pagina": pagina,
        "por_pagina": por_pagina,
        "total": total,
        "hay_mas": hay_mas,
        "orden": primera[0],
        "dir": primera[1],
        "luego": ",".join(f"{c}:{d}" for c, d in ordenes[1:]),
        # La foto de este orden: las páginas siguientes la mandan y salen de
        # la MISMA lista, aunque Render guarde temas mientras tanto.
        "foto": token,
        # Desde el 2026-12-04 se mira todo lo que casa: ya no hay tope.
        "tope": MAX_COINCIDENCIAS,
        "al_tope": False,
    }


def _filas_por_id(conn, ids: List[str]) -> List[sqlite3.Row]:
    """Las filas de [ids], en ese orden. Una que ya no está (borrada por la
    limpieza) no sale; una que se volvió a guardar sale con lo de ahora."""
    if not ids:
        return []
    marcas = ",".join("?" for _ in ids)
    por_id = {r["id"]: r for r in conn.execute(
        f"SELECT t.id AS id, {_COLUMNAS} FROM tracks t WHERE t.id IN ({marcas})", ids)}
    return [por_id[i] for i in ids if i in por_id]


def _filas_en_orden(conn, rowids: List[int]) -> List[sqlite3.Row]:
    if not rowids:
        return []
    marcas = ",".join("?" for _ in rowids)
    por_id = {r["rid"]: r for r in conn.execute(
        f"SELECT t.rowid AS rid, {_COLUMNAS} FROM tracks t "
        f"WHERE t.rowid IN ({marcas})", rowids)}
    return [por_id[i] for i in rowids if i in por_id]


def _por_conjuntos(conn, dentro, fuera, *, desde, hasta, orden, pagina,
                   por_pagina):
    """Con cualquier filtro: se recorre el índice de la fecha (solo el
    índice) mirando si cada `rowid` está en los conjuntos, y de la tabla solo
    se leen los temas de la página."""
    donde, params = [], []
    for sql, ps in dentro:
        donde.append(f"rowid IN ({sql})")
        params += ps
    for sql, ps in fuera:
        donde.append(f"rowid NOT IN ({sql})")
        params += ps
    if desde:
        donde.append("analyzed_at >= ?")
        params.append(desde)
    if hasta:
        donde.append("analyzed_at < ?")
        params.append(hasta)
    where = " AND ".join(donde) or "1"
    recorrido = (f"SELECT rowid FROM tracks INDEXED BY idx_tracks_analyzed_at "
                 f"WHERE {where} ORDER BY analyzed_at DESC")

    if orden == "djs":
        # Buscando (o dentro de un cluster): pocas filas, se ordenan aquí.
        ids = [r[0] for r in conn.execute(f"{recorrido} LIMIT ?",
                                          params + [MAX_COINCIDENCIAS])]
        claves = {}
        for i in range(0, len(ids), 500):
            trozo = ids[i:i + 500]
            marcas = ",".join("?" for _ in trozo)
            for r in conn.execute(
                    f"SELECT rowid, acoustic_id, fingerprint, analyzed_at FROM tracks "
                    f"WHERE rowid IN ({marcas})", trozo):
                claves[r[0]] = (r[1] or r[2], r[3] or "")
        djs = _djs_de(conn, [c for c, _ in claves.values()])
        ids.sort(key=lambda i: (djs.get(claves.get(i, ("", ""))[0], 0),
                                claves.get(i, ("", ""))[1]), reverse=True)
        total = len(ids)
        trozo = ids[pagina * por_pagina:(pagina + 1) * por_pagina]
        return _filas_en_orden(conn, trozo), total, (pagina + 1) * por_pagina < total

    ids = [r[0] for r in conn.execute(f"{recorrido} LIMIT ? OFFSET ?",
                                      params + [por_pagina + 1, pagina * por_pagina])]
    hay_mas = len(ids) > por_pagina
    # El total, del mismo recorrido: solo índices.
    total = conn.execute(
        f"SELECT COUNT(*) FROM tracks INDEXED BY idx_tracks_analyzed_at WHERE {where}",
        params).fetchone()[0]
    return _filas_en_orden(conn, ids[:por_pagina]), total, hay_mas


def opciones_del_catalogo(conn: sqlite3.Connection) -> dict:
    """Lo que hay para elegir en los filtros, de los índices (sin la tabla)."""
    def grupos(columna, indice):
        return [
            {"valor": r[0], "temas": int(r[1])}
            for r in conn.execute(
                f"SELECT {columna}, COUNT(*) FROM tracks INDEXED BY {indice} "
                f"WHERE {columna} IS NOT NULL AND {columna} != '' "
                f"GROUP BY {columna} ORDER BY COUNT(*) DESC LIMIT 300")
        ]
    return {
        "generos": grupos("genre", "idx_genre"),
        "plataformas": grupos("platform", "idx_tracks_platform"),
        "tipos": list(TIPOS),
        "motores": list(MOTORES),
    }


def _por_djs(conn, pagina, por_pagina):
    """Una fila por tema, de los que más DJs tienen a los que menos."""
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM track_popularity").fetchone()[0]
        claves = conn.execute(
            "SELECT fingerprint FROM track_popularity "
            "ORDER BY dj_count DESC, last_analyzed DESC LIMIT ? OFFSET ?",
            [por_pagina + 1, pagina * por_pagina]).fetchall()
    except sqlite3.OperationalError:
        return [], 0, False
    hay_mas = len(claves) > por_pagina
    filas = []
    for (clave,) in claves[:por_pagina]:
        # La clave es el cluster si el tema lo tiene, y si no su huella.
        r = conn.execute(
            f"SELECT {_COLUMNAS} FROM tracks t WHERE t.acoustic_id = ? AND +t.bpm > 0 "
            f"ORDER BY t.analyzed_at DESC LIMIT 1", [clave]).fetchone()
        if r is None:
            r = conn.execute(
                f"SELECT {_COLUMNAS} FROM tracks t WHERE t.fingerprint = ? AND +t.bpm > 0 "
                f"LIMIT 1", [clave]).fetchone()
        if r is not None:
            filas.append(r)
    return filas, total, hay_mas

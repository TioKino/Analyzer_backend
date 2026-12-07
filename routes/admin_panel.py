"""
Admin Panel endpoints for DJ Analyzer Pro.

Provides read-only endpoints for the Flutter AdminScreen to view
users, tracks, previews, sessions, and global statistics.

Auth: X-Admin-Secret header checked against ADMIN_SECRET env var.
"""

import asyncio
import csv
import hmac
import io
import json
import logging
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

import catalogo
import limpieza
import portadas
import embudo
import resumen_diario
from validation import DESKTOP_PLATFORMS, is_desktop_platform, is_mobile_platform

logger = logging.getLogger(__name__)

# Importar paths desde config (unica fuente de verdad). Antes leiamos
# ENV var con default relativo, lo que en Render hacia que buscaramos
# en directorios que NO eran los persistentes (/data/...). Resultado:
# total_previews=0 aunque /data/previews tuviera 800 mp3s.
from config import (  # noqa: E402  (import dinamico tras logger)
    PREVIEWS_DIR as _PREVIEWS_DIR,
    ARTWORK_CACHE_DIR as _ARTWORK_CACHE_DIR,
)

_SYNC_DB_PATH = os.environ.get("SYNC_DB_PATH", "/data/sync.db")


# ── Auth dependency ─────────────────────────────────────────

def _get_admin_secret() -> str:
    # Preferencia: ADMIN_TOKEN (env var unica para todos los admin endpoints).
    # Fallback a ADMIN_SECRET para compat legacy — los deploys mas viejos la
    # tenian. Si los dos estan, gana ADMIN_TOKEN.
    return os.environ.get("ADMIN_TOKEN") or os.environ.get("ADMIN_SECRET") or ""


async def _verify_admin_secret(request: Request):
    """Verify X-Admin-Secret header against ADMIN_SECRET env var."""
    secret = _get_admin_secret()
    if not secret:
        if os.getenv("RENDER") or os.getenv("RAILWAY_ENVIRONMENT"):
            raise HTTPException(500, "ADMIN_SECRET required in production")
        return  # Dev mode: no auth
    header = request.headers.get("X-Admin-Secret", "")
    # Constant-time comparison para evitar timing attack (finding B-H1 que
    # se habia pasado por alto en este router; sync_endpoints y routes/admin
    # si lo tenian aplicado desde el AUDIT 2026-04-20).
    if not hmac.compare_digest(header, secret):
        raise HTTPException(401, "Invalid or missing X-Admin-Secret")


# ── Router ──────────────────────────────────────────────────

admin_panel_router = APIRouter(
    prefix="/admin",
    tags=["admin-panel"],
    dependencies=[],  # auth applied per-endpoint via _verify_admin_secret
)


def _get_sync_conn() -> sqlite3.Connection:
    # NO re-ejecutar `journal_mode=WAL` por llamada (sync.db ya esta en WAL desde
    # sync_endpoints): re-aplicarlo pide lock exclusivo y contribuia al outage
    # "database is locked". Solo lo per-conexion (fix 2026-07-14).
    conn = sqlite3.connect(_SYNC_DB_PATH, check_same_thread=False, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    conn.row_factory = sqlite3.Row
    return conn


# ── Helpers ─────────────────────────────────────────────────

def _parse_analysis_payload(payload_str: str) -> dict:
    """Parse an analysis payload, returning the tracks dict."""
    try:
        payload = json.loads(payload_str)
        if isinstance(payload, dict):
            return payload.get("tracks", payload)
    except (json.JSONDecodeError, TypeError):
        pass
    return {}


def _compute_telemetry_from_sync(conn) -> dict:
    """Itera sync_items WHERE data_type='analysis' UNA sola vez y devuelve
    fingerprint_stats + sources_breakdown + total_users + platforms.

    Justificacion: los tracks "reales" de los usuarios viven en sync.db
    (payload de sync_items), NO en analysis.db. La BD de analysis solo
    se llena cuando un cliente analiza directamente contra /analyze de
    Render — pero la mayoria usa motor local y solo sincroniza. Por eso
    las metricas tienen que mirar aqui para reflejar la realidad.

    Tolerante a payloads camelCase (cliente Flutter via cloud_sync) y
    snake_case (re-uploads desde local_engine).
    """
    fp_total = 0
    fp_with = 0
    fp_seen: dict[str, int] = {}  # fingerprint -> count para detectar colisiones
    sources = {
        'bpm': {},
        'key': {},
        'genre': {},
        'track_type': {},
    }
    # Artwork breakdown: cuantos tracks tienen artwork conseguido via el
    # flow de analisis (ID3 embedded, iTunes, Deezer, LastFM, Discogs).
    # NO mide el cache server-side de /data/artwork_cache (eso es otra
    # cosa). Esta metrica refleja la realidad del USUARIO: cuantos de sus
    # tracks lograron artwork con cualquier fuente.
    artwork_total = 0
    artwork_embedded_count = 0
    artwork_url_only_count = 0  # tiene URL pero no embedded (online)
    artwork_sources: dict[str, int] = {}

    def _get(track: dict, *keys: str):
        """Devuelve el primer valor truthy entre las keys dadas."""
        for k in keys:
            v = track.get(k)
            if v not in (None, '', 0):
                return v
        return None

    def _bump(bucket: dict, key, value):
        if value is None or value == '':
            value = 'unknown'
        bucket[str(value)] = bucket.get(str(value), 0) + 1

    # Devices: contar sobre TODOS los data_types (consistente con /admin/stats),
    # no solo 'analysis' — un device puede sincronizar sesiones/favoritos sin
    # haber analizado nada. Antes contaba solo 'analysis', que daba 44 frente a
    # los 50 de /admin/stats.
    distinct_devices: set[str] = set()
    device_types: dict[str, str] = {}  # device_id -> device_type
    for drow in conn.execute(
        "SELECT last_device_id, device_type FROM sync_items GROUP BY last_device_id"
    ).fetchall():
        ddid = drow["last_device_id"]
        if ddid:
            distinct_devices.add(ddid)
            if drow["device_type"]:
                device_types[ddid] = drow["device_type"]

    # Metricas de tracks/sources/fingerprints/artwork: solo de payloads
    # 'analysis', y SIEMPRE sobre el conjunto deduplicado.
    #
    # Antes esto leia solo `payload` (sin item_key), asi que no podia
    # distinguir el formato incremental del blob legacy: para una fila
    # incremental (un track suelto) _parse_analysis_payload devolvia el track
    # entero y `.values()` iteraba sus CAMPOS como si cada uno fuera un track.
    # Resultado en produccion: 304.232 "tracks" contados de los que 274.125
    # salian con todas las fuentes en 'unknown' — eran campos, no tracks. Y
    # como los tracks reales de las filas incrementales nunca se contaban, los
    # usuarios en version actual quedaban INVISIBLES en estas metricas: solo
    # aportaban clientes legacy. Ademas ninguna rama deduplicaba entre devices.
    # Cursor SIN fetchall(): se itera fila a fila. fetchall() materializaba en
    # una lista TODAS las cargas utiles de analisis a la vez —cada una con su
    # waveform, curva de energia, secciones y cue points en JSON—, que es el
    # pico de memoria que revienta el contenedor de Render (2GB, un worker).
    # sqlite3 devuelve un cursor iterable que trae las filas por lotes, asi que
    # el pico pasa a ser una fila.
    rows = conn.execute(
        "SELECT item_key, payload FROM sync_items WHERE data_type = 'analysis' AND deleted = 0"
    )
    tracks_by_id, _no_id = _dedupe_analysis_tracks(rows)
    for t in tracks_by_id.values():
        fp_total += 1

        fp = _get(t, 'fingerprint')
        if fp:
            fp_with += 1
            fp_seen[str(fp)] = fp_seen.get(str(fp), 0) + 1

        _bump(sources['bpm'], None, _get(t, 'bpm_source', 'bpmSource'))
        _bump(sources['key'], None, _get(t, 'key_source', 'keySource'))
        _bump(sources['genre'], None, _get(t, 'genre_source', 'genreSource'))
        _bump(sources['track_type'], None,
              _get(t, 'track_type_source', 'trackTypeSource'))

        # Artwork: cuenta tracks con cualquier fuente de artwork.
        # Tolerante a shapes camelCase (cliente) y snake_case (backend).
        art_url = _get(t, 'artwork_url', 'artworkUrl')
        art_embed = bool(
            t.get('artwork_embedded') or t.get('hasArtworkEmbedded')
        )
        art_source = _get(t, 'artwork_source', 'artworkSource')
        if art_url or art_embed:
            artwork_total += 1
            if art_embed:
                artwork_embedded_count += 1
            elif art_url:
                artwork_url_only_count += 1
            # Determinar fuente: si declara art_source la usamos, sino
            # inferimos 'id3' para embedded y 'unknown' para URL suelta.
            src = art_source or ('id3' if art_embed else 'unknown')
            artwork_sources[str(src)] = artwork_sources.get(str(src), 0) + 1

    # Colisiones: cuantos fingerprints aparecen >1 vez y cuantas filas extra
    # aportan en total.
    #
    # OJO al leerlo: ahora se cuenta sobre tracks YA deduplicados por
    # identidad, asi que una "colision" son tracks con IDENTIDAD DISTINTA que
    # comparten fingerprint — es decir, el mismo audio guardado con otro
    # nombre/tamano de fichero (copias reales que la memoria colectiva puede
    # unificar). Antes se contaba por fila, asi que el mismo track sincronizado
    # desde PC + movil ya salia como "colision" y el numero no significaba nada.
    collision_groups = sum(1 for n in fp_seen.values() if n > 1)
    collision_extras = sum((n - 1) for n in fp_seen.values() if n > 1)

    # Platforms sobre TODOS los devices distintos (incluye los que no declaran
    # device_type, como 'unknown') -> la suma cuadra con total_users.
    platforms: dict[str, int] = {}
    for did in distinct_devices:
        key = (device_types.get(did) or 'unknown').lower()
        platforms[key] = platforms.get(key, 0) + 1

    return {
        'fingerprints': {
            'total_tracks': fp_total,
            'with_fingerprint': fp_with,
            'without_fingerprint': fp_total - fp_with,
            'unique_fingerprints': len(fp_seen),
            'collision_groups': collision_groups,
            'collision_extra_rows': collision_extras,
        },
        'sources': sources,
        'total_users': len(distinct_devices),
        'platforms': platforms,
        'artwork_coverage': {
            'total_tracks': fp_total,
            'with_artwork': artwork_total,
            'with_artwork_embedded': artwork_embedded_count,
            'with_artwork_url_only': artwork_url_only_count,
            'rate': round(artwork_total / fp_total, 3) if fp_total else 0.0,
            'sources': artwork_sources,
        },
    }


def _parse_session_payload(payload_str: str) -> list:
    """Parse a session payload, returning the sessions list."""
    try:
        payload = json.loads(payload_str)
        if isinstance(payload, dict):
            return payload.get("sessions", [])
        if isinstance(payload, list):
            return payload
    except (json.JSONDecodeError, TypeError):
        pass
    return []


# Listado de previews cacheado unos segundos. NO es una optimizacion de
# adorno: `_preview_exists` se llama UNA VEZ POR TRACK, y con ~76.000 tracks
# unicos eso eran 76.000 accesos al disco persistente de Render DENTRO de una
# sola peticion. Medido el 2026-09-08 contra produccion:
#
#     /health          0,18 s
#     /admin/stats    30,19 s
#     /admin/errors    0,71 s
#
# El servidor estaba perfectamente sano; solo ese endpoint tardaba 30 s. Y eso
# tenia un efecto que no parecia relacionado: el dialogo del token de admin
# valida contra `/admin/stats` con dos intentos de 20 s, asi que **el token
# correcto era rechazado por timeout**. El gate fallaba por una razon que no
# tiene nada que ver con lo que pregunta.
#
# El TTL es corto a proposito: esto alimenta paneles de administracion, donde
# un preview que aparezca unos segundos tarde no cambia ninguna decision.
_previews_cache: set = set()
_previews_cache_ts: float = 0.0
_PREVIEWS_CACHE_TTL_S = 30.0


def _previews_en_disco():
    """Fingerprints con preview en disco, leyendo el directorio UNA vez.

    Devuelve None si el directorio no se puede listar — y entonces quien llama
    cae al `os.path.isfile` de siempre. Devolver un set vacio ahi seria peor
    que ser lento: diria «ningun track tiene preview», que es una respuesta
    creible y falsa, justo el tipo de fallo silencioso que este repo persigue.
    """
    global _previews_cache, _previews_cache_ts
    ahora = time.monotonic()
    if _previews_cache_ts and (ahora - _previews_cache_ts) < _PREVIEWS_CACHE_TTL_S:
        return _previews_cache
    try:
        nombres = os.listdir(_PREVIEWS_DIR)
    except OSError as e:
        logger.warning(f"[Admin] no pude listar previews ({e}); voy fichero a fichero")
        return None
    _previews_cache = {n[:-4] for n in nombres if n.endswith('.mp3')}
    _previews_cache_ts = ahora
    return _previews_cache


# ── LO PESADO DEL PANEL, FUERA DEL EVENT LOOP (2026-10-25) ──────
# Render corre UN proceso de uvicorn, y estas rutas eran `async def` que hacían
# todo su trabajo de SQLite en el event loop: mientras una recorría `sync.db`
# entera (/users, /stats, el embudo, la retención, la telemetría), Render no
# atendía a NADIE más — ni a /analyze ni a Escuchar —, y con la foto diaria del
# Resumen corriendo a la vez, dos recorridos de la biblioteca de todos se
# juntaban en memoria. El owner lo vio el 2026-10-25 como «Usuarios, Errores y
# Técnico se quedan pensando hasta que sale un error». Hoy cada una corre en un
# hilo (`_en_un_hilo`) y las pesadas, además, de una en una (`_pesado`, con la
# foto del Resumen dentro del mismo cerrojo): la memoria de UN recorrido, no la
# de varios a la vez.
_cerrojo_pesado = threading.Lock()


def _de_uno_en_uno(fn, *args, **kwargs):
    with _cerrojo_pesado:
        return fn(*args, **kwargs)


async def _pesado(fn, *args, **kwargs):
    """Una consulta que recorre la biblioteca de todos: en un hilo y de una en
    una (ver arriba)."""
    return await run_in_threadpool(_de_uno_en_uno, fn, *args, **kwargs)


async def _en_un_hilo(fn, *args, **kwargs):
    """Una consulta que no cabe en el event loop pero no recorre todo."""
    return await run_in_threadpool(fn, *args, **kwargs)


# ── LO PESADO, EN SEGUNDO PLANO: LA PANTALLA NUNCA ESPERA (2026-10-28) ──────
# Con lo de arriba Render ya atendía a todos, pero el panel seguía en
# «TimeoutException after 0:02:00» en Usuarios y en el embudo, la retención y
# la telemetría de Técnico (owner, 2026-10-28): esos recorridos tardan más de
# dos minutos con la biblioteca de todos (`embudo.sh` les da 240 s), y al ir de
# uno en uno cada pestaña esperaba además a la anterior —y a la foto del
# Resumen, la primera del día—. Hoy cada uno se calcula en un trabajador de
# fondo (el mismo cerrojo de siempre, uno a la vez) y la ruta contesta AL
# MOMENTO con el último resultado (`_foto` dice de hace cuánto) o, si todavía
# no hay ninguno, con un 202 `calculando` que el cliente vuelve a pedir. Un
# resultado viejo se sirve mientras se rehace. `?esperar=N` (segundos) espera
# a que haya uno: es para `embudo.sh`, que necesita los datos en la primera.
_FOTO_VALE_S = {
    "users": 600,
    "stats": 600,
    "summary": 600,
    "telemetry": 900,
    "funnel": 1800,
    "retention": 1800,
}
# Solo para la suite de tests (lo pone `conftest.py`): calcula al pedir y no
# guarda foto. Cada test monta su propia BD, y una foto guardada por otro test
# le devolvería los números de aquel.
CALCULAR_AL_PEDIR = False

_fotos: Dict[tuple, dict] = {}
_fotos_pendientes: set = set()
_fotos_cerrojo = threading.Lock()
_fotos_cola: "queue.Queue" = queue.Queue()
_fotos_trabajador: Optional[threading.Thread] = None


def _trabajar_las_fotos():
    while True:
        clave, fn, params = _fotos_cola.get()
        t0 = time.monotonic()
        try:
            valor = _de_uno_en_uno(fn, request=None, **params)
            tardo = round(time.monotonic() - t0, 1)
            with _fotos_cerrojo:
                _fotos[clave] = {"valor": valor, "cuando": time.time(),
                                 "tardo_s": tardo, "error": None}
            logger.info(f"[Admin] {clave[0]} {params or ''} calculado en {tardo} s")
        except Exception as e:  # noqa: BLE001 - se queda la anterior
            with _fotos_cerrojo:
                prev = _fotos.get(clave)
                if prev is not None:
                    prev["error"] = f"{type(e).__name__}: {e}"[:300]
            logger.warning(f"[Admin] {clave[0]} {params or ''} falló: {e}")
        finally:
            with _fotos_cerrojo:
                _fotos_pendientes.discard(clave)


def _pedir_foto(clave: tuple, fn, params: dict) -> None:
    """La pone en la cola del trabajador si no está ya pedida."""
    global _fotos_trabajador
    with _fotos_cerrojo:
        if clave in _fotos_pendientes:
            return
        _fotos_pendientes.add(clave)
        if _fotos_trabajador is None or not _fotos_trabajador.is_alive():
            _fotos_trabajador = threading.Thread(
                target=_trabajar_las_fotos, daemon=True, name="fotos-admin")
            _fotos_trabajador.start()
    _fotos_cola.put((clave, fn, params))


def _con_su_foto(f: dict, clave: tuple) -> dict:
    valor = f["valor"]
    out = dict(valor) if isinstance(valor, dict) else {"valor": valor}
    out["_foto"] = {
        "hace_s": round(time.time() - f["cuando"], 1),
        "tardo_s": f["tardo_s"],
        "actualizando": clave in _fotos_pendientes,
        "error": f["error"],
    }
    return out


async def _desde_la_foto(request: Request, nombre: str, fn, **params):
    """El último resultado de `fn(**params)`, sin esperar a calcularlo (ver
    arriba). Si es viejo, o no lo hay, lo pide al trabajador."""
    if CALCULAR_AL_PEDIR:
        return await _pesado(fn, request=request, **params)
    clave = (nombre,) + tuple(sorted(params.items()))
    with _fotos_cerrojo:
        f = _fotos.get(clave)
    if f is None or time.time() - f["cuando"] > _FOTO_VALE_S.get(nombre, 600):
        _pedir_foto(clave, fn, params)
    try:
        esperar = min(900.0, max(0.0, float(request.query_params.get("esperar", 0))))
    except (TypeError, ValueError):
        esperar = 0.0
    limite = time.monotonic() + esperar
    while f is None and time.monotonic() < limite:
        await asyncio.sleep(1)
        with _fotos_cerrojo:
            f = _fotos.get(clave)
    if f is None:
        return JSONResponse(status_code=202, content={
            "calculando": True,
            "_foto": {"hace_s": None, "tardo_s": None, "actualizando": True,
                      "error": None},
        })
    with _fotos_cerrojo:
        return _con_su_foto(f, clave)


def _preview_exists(fingerprint: str) -> bool:
    """Check if a preview MP3 exists for the given fingerprint."""
    if not fingerprint:
        return False
    en_disco = _previews_en_disco()
    if en_disco is None:
        path = os.path.join(_PREVIEWS_DIR, f"{fingerprint}.mp3")
        return os.path.isfile(path)
    return fingerprint in en_disco


def _get_sync_auth_adoption(days: int = 30) -> dict:
    """Lee sync_auth_stats (sync.db) y resume el estado de la auth de sync.

    Devuelve:
      {"total": N,
       "by_secret_slot": {"0": n, "1": n, ...},   # -1 = sin firma (dev mode)
       "device_token": {"with": n, "without": n, "pct": 0.0}}

    Best-effort: {} si la tabla aun no existe (backend sin desplegar el fix).
    """
    conn = _get_sync_conn()
    try:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=int(days))
        ).strftime('%Y-%m-%d')
        rows = conn.execute(
            "SELECT secret_slot, has_token, SUM(n) AS n FROM sync_auth_stats "
            "WHERE day >= ? GROUP BY secret_slot, has_token",
            (cutoff,),
        ).fetchall()
    except sqlite3.OperationalError:
        conn.close()
        return {}

    # FASE 2.5: cuantos dispositivos estan YA protegidos (token exigido). Es la
    # metrica del despliegue, y NO es lo mismo que `device_token.pct`: ese es un
    # porcentaje de PETICIONES de los ultimos 30 dias, este es un censo de
    # DISPOSITIVOS. Tampoco vale contar `device_token IS NOT NULL`: el servidor
    # emite token a cualquiera que llame a /sync/register, incluidos los
    # clientes viejos que no saben guardarlo. Solo `token_seen_at` demuestra que
    # ese aparato SABE mandarlo, que es lo unico que permite exigirselo.
    #
    # OJO CON EL SILENCIO: la primera version tragaba el OperationalError y
    # devolvia 0/0, que es INDISTINGUIBLE de "aun no hay ninguno protegido".
    # Y paso de verdad nada mas desplegar: el ALTER de `token_seen_at` vive en
    # `sync_endpoints._init_tables`, que solo corre cuando una peticion de
    # /sync/* crea la conexion singleton del proceso. Con ~20 syncs al dia, tras
    # un deploy puede pasar un buen rato sin que ninguna entre, y mientras tanto
    # el panel decia "0 dispositivos protegidos de 0" como si fuera un dato.
    # El tell era `total: 0`: con cientos de dispositivos, COUNT(*) no puede dar
    # cero. Ahora se distingue explicitamente y no hay que deducirlo.
    enforced = total_devices = 0
    pending_migration = False
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(user_devices)")}
        if "token_seen_at" not in cols:
            pending_migration = True
        else:
            r = conn.execute(
                "SELECT COUNT(*) AS total, "
                "       SUM(CASE WHEN token_seen_at IS NOT NULL THEN 1 ELSE 0 "
                "           END) AS enforced "
                "FROM user_devices"
            ).fetchone()
            if r:
                total_devices = int(r["total"] or 0)
                enforced = int(r["enforced"] or 0)
    except sqlite3.OperationalError:
        pending_migration = True
    finally:
        conn.close()

    by_slot: dict = {}
    with_token = 0
    without_token = 0
    for r in rows:
        n = int(r["n"] or 0)
        slot = str(r["secret_slot"])
        by_slot[slot] = by_slot.get(slot, 0) + n
        if int(r["has_token"] or 0):
            with_token += n
        else:
            without_token += n
    total = with_token + without_token
    return {
        "total": total,
        "by_secret_slot": by_slot,
        "device_token": {
            "with": with_token,
            "without": without_token,
            "pct": round(with_token / total * 100, 1) if total else 0.0,
        },
        # Censo de DISPOSITIVOS con el token ya exigido (fase 2.5). Sube solo,
        # segun cada usuario actualiza; no hay que hacer nada para moverlo.
        # `pending_migration: True` = la columna aun no existe en sync.db (el
        # ALTER corre al primer /sync/* tras el deploy). NO es "cero
        # protegidos": es "todavia no se puede saber".
        "enforced_devices": (
            {"pending_migration": True} if pending_migration else {
                "protected": enforced,
                "total": total_devices,
                "pct": (round(enforced / total_devices * 100, 1)
                        if total_devices else 0.0),
            }
        ),
    }


# Unicos campos que el panel necesita de un track. Todo lo demas del payload
# —waveform (~12K frames), curva de energia, secciones de estructura, cue
# points— se descarta nada mas parsearlo.
#
# NO es una optimizacion opcional: la primera version de _dedupe_analysis_tracks
# retenia el payload COMPLETO de cada track en un dict, y como telemetry() la
# llama dos veces, el endpoint pasaba de leer fila a fila (memoria constante) a
# mantener decenas de miles de analisis enteros en RAM a la vez. En Render, con
# un solo worker, eso mataba el proceso: /health seguia respondiendo y
# /admin/telemetry devolvia 502.
#
# Se guardan las dos grafias (snake_case del backend y camelCase del cliente
# Flutter) porque _get() las busca indistintamente.
_TELEMETRY_TRACK_FIELDS = frozenset((
    'id', 'fingerprint',
    'bpm_source', 'bpmSource',
    'key_source', 'keySource',
    'genre_source', 'genreSource',
    'track_type_source', 'trackTypeSource',
    'artwork_url', 'artworkUrl',
    'artwork_embedded', 'hasArtworkEmbedded',
    'artwork_source', 'artworkSource',
))


def _slim_track(track: dict) -> dict:
    """Proyecta un track a los campos que el panel usa. Ver comentario arriba."""
    if not track:
        return {}
    return {k: v for k, v in track.items() if k in _TELEMETRY_TRACK_FIELDS}


def _slim_score(slim: dict) -> int:
    """Cuantos campos utiles trae la proyeccion (para 'gana el mas completo')."""
    return sum(1 for v in slim.values() if v not in (None, '', 0))


def _dedupe_analysis_tracks(analysis_rows):
    """Normaliza filas de sync_items(data_type='analysis') a tracks UNICOS.

    Fuente de verdad UNICA para todo el panel: cualquier metrica que cuente
    "tracks de los usuarios" tiene que salir de aqui, para que el numerador y
    el denominador hablen del mismo conjunto.

    Maneja los DOS formatos que coexisten en produccion:

      1. Incremental (v2.9.3+): cada fila es UN track, item_key=<trackId>,
         payload = el track suelto (un dict de campos: id, bpm, key, ...).
         NO viene envuelto en {"tracks": {...}}. La identidad del track es
         directamente el item_key. OJO: pasar este payload por
         _parse_analysis_payload + .values() iteraria los CAMPOS del track
         como si cada uno fuera un track => inflaba el contador a cientos de
         miles. Por eso se trata por separado mirando el item_key.

      2. Blob legacy (clientes < v2.9.3): item_key='all_analysis',
         payload = {"tracks": {trackId: {...}}}. Aqui si se itera el dict.

    Identidad canonica = track.id (idempotente al filename/tags/re-codec e
    identico cross-device para el mismo archivo), con fallback a fingerprint
    y al item_key / key del dict. Deduplica el mismo track sincronizado desde
    varios devices (PC+Mac+movil) y entre el blob legacy y las filas
    incrementales. La precedencia id -> fingerprint es la MISMA en las dos
    ramas a proposito: antes la rama incremental miraba fingerprint primero,
    asi que un track que llegaba por los dos formatos se contaba DOS veces.

    Cuando el mismo track llega desde varios devices con payloads de distinta
    riqueza (el movil manda menos campos que el PC), nos quedamos con el mas
    completo para no perder bpm_source / artwork por el orden de lectura.

    Devuelve (tracks_by_id: dict[ident -> dict], no_id_tracks: int).
    """
    tracks_by_id: dict = {}
    no_id_tracks = 0

    def _remember(ident, track):
        slim = _slim_track(track)
        prev = tracks_by_id.get(ident)
        # "Gana el mas completo" se mide sobre la PROYECCION (campos con valor),
        # no sobre el payload crudo: un movil puede mandar un payload enorme de
        # waveform y aun asi no traer bpm_source.
        if prev is None or _slim_score(slim) > _slim_score(prev):
            tracks_by_id[ident] = slim

    for arow in analysis_rows:
        try:
            ikey = arow["item_key"] or ""
        except (KeyError, IndexError, TypeError):
            ikey = ""
        raw = arow["payload"]

        if ikey and ikey != "all_analysis":
            # Incremental: una fila = un track. item_key ES el trackId.
            payload = {}
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except (json.JSONDecodeError, TypeError):
                pass
            ident = payload.get("id") or payload.get("fingerprint") or ikey
            _remember(str(ident), payload)
            continue

        # Blob legacy all_analysis: iterar el dict de tracks.
        tracks = _parse_analysis_payload(raw)
        for tkey, t in tracks.items():
            td = t if isinstance(t, dict) else {}
            ident = td.get("id") or td.get("fingerprint") or tkey
            if ident:
                _remember(str(ident), td)
            else:
                no_id_tracks += 1

    return tracks_by_id, no_id_tracks


def _track_preview_key(track):
    """Clave con la que se guarda la preview de un track en disco.

    Espeja `TrackMeta.previewId` del cliente: fingerprint y, para tracks
    pre-v2.8.0 que nunca lo tuvieron, el id.
    """
    return track.get("fingerprint") or track.get("id") or ""


def _count_unique_tracks(analysis_rows, check_previews: bool = True):
    """Cuenta tracks UNICOS a partir de filas sync_items (data_type='analysis').

    Wrapper fino sobre _dedupe_analysis_tracks; ver alli el detalle de los dos
    formatos y de la identidad canonica.

    Devuelve (seen_ids:set, preview_fps:set, no_id_tracks:int).
    """
    tracks_by_id, no_id_tracks = _dedupe_analysis_tracks(analysis_rows)

    preview_fps: set = set()
    if check_previews:
        # Sobre el conjunto YA deduplicado: antes se hacia un stat de disco por
        # FILA (cientos de miles en produccion) para acabar en el mismo set.
        for track in tracks_by_id.values():
            fp = _track_preview_key(track)
            if fp and fp not in preview_fps and _preview_exists(fp):
                preview_fps.add(fp)

    return set(tracks_by_id.keys()), preview_fps, no_id_tracks


# ── GET /admin/users ────────────────────────────────────────

@admin_panel_router.get("/users")
async def list_users(request: Request):
    await _verify_admin_secret(request)
    return await _desde_la_foto(request, "users", _list_users)


def _list_users(request: Request):
    conn = _get_sync_conn()
    try:
        # Get all distinct devices from sync_items
        rows = conn.execute("""
            SELECT last_device_id, device_type,
                   MAX(updated_at) as last_sync_at,
                   MIN(updated_at) as first_seen_at
            FROM sync_items
            GROUP BY last_device_id
        """).fetchall()

        users = []
        for row in rows:
            device_id = row["last_device_id"]

            # Count tracks from analysis payloads. Usa fetchall() + helper:
            # con sync incremental v2.9.3 un device tiene MUCHAS filas analysis
            # (una por track, item_key=<trackId>), no una sola. El antiguo
            # fetchone()+len(tracks) devolvia basura para esos usuarios (contaba
            # los CAMPOS de un unico track). _count_unique_tracks dedup-ea por id
            # y maneja blob legacy + incremental por igual.
            analysis_rows = conn.execute(
                "SELECT item_key, payload FROM sync_items WHERE +data_type = 'analysis' AND last_device_id = ? AND deleted = 0",
                (device_id,),
            ).fetchall()
            u_ids, u_prev, u_noid = _count_unique_tracks(analysis_rows)
            track_count = len(u_ids) + u_noid
            preview_count = len(u_prev)

            # Count sessions
            session_row = conn.execute(
                "SELECT payload FROM sync_items WHERE +data_type = 'session' AND last_device_id = ?",
                (device_id,),
            ).fetchone()
            session_count = 0
            if session_row:
                sessions = _parse_session_payload(session_row["payload"])
                session_count = len(sessions)

            users.append({
                "device_id": device_id,
                "device_type": row["device_type"] or "unknown",
                "track_count": track_count,
                "preview_count": preview_count,
                "session_count": session_count,
                "last_sync_at": row["last_sync_at"],
                "first_seen_at": row["first_seen_at"],
            })

        return {"users": users, "total": len(users)}
    finally:
        conn.close()


# ── GET /admin/users/{device_id}/tracks ─────────────────────

@admin_panel_router.get("/users/{device_id}/tracks")
async def user_tracks(device_id: str, request: Request):
    await _verify_admin_secret(request)
    conn = _get_sync_conn()
    try:
        # Get analysis data — could be uploaded by this device or by any device
        # We search all analysis items and look for tracks belonging to this device
        row = conn.execute(
            "SELECT payload FROM sync_items WHERE +data_type = 'analysis' AND last_device_id = ? AND deleted = 0",
            (device_id,),
        ).fetchone()

        if not row:
            return {"tracks": [], "total": 0}

        tracks_map = _parse_analysis_payload(row["payload"])
        result = []
        base_url = os.environ.get("BASE_URL", "").rstrip("/")

        for track_id, t in tracks_map.items():
            if not isinstance(t, dict):
                continue
            fingerprint = t.get("fingerprint", "")
            has_preview = _preview_exists(fingerprint)

            # Build artwork URL
            artwork_url = t.get("artworkUrl", "")
            if not artwork_url and fingerprint and base_url:
                artwork_url = f"{base_url}/artwork/{fingerprint}"

            # Extract nested fields
            track_info = t.get("track", t)
            tempo_info = t.get("tempo", t)
            key_info = t.get("key", t)
            energy_info = t.get("energy", t)

            result.append({
                "track_id": track_id,
                "file_name": track_info.get("fileName", t.get("fileName", "")),
                "artist": track_info.get("artist", t.get("artist", "")),
                "title": track_info.get("title", t.get("title", "")),
                "bpm": tempo_info.get("bpm", t.get("bpm")),
                "key": key_info.get("key", t.get("key", "")),
                "camelot": key_info.get("camelot", t.get("camelot", "")),
                "genre": t.get("genre", ""),
                "energy": energy_info.get("energy_dj", t.get("energy_dj", t.get("energy"))),
                "track_type": t.get("trackType", t.get("track_type", "")),
                "analyzed_at": t.get("analyzedAt", t.get("analyzed_at", "")),
                "has_preview": has_preview,
                "artwork_url": artwork_url,
            })

        return {"tracks": result, "total": len(result)}
    finally:
        conn.close()


# ── GET /admin/users/{device_id}/previews ───────────────────

@admin_panel_router.get("/users/{device_id}/previews")
async def user_previews(device_id: str, request: Request):
    await _verify_admin_secret(request)
    conn = _get_sync_conn()
    try:
        row = conn.execute(
            "SELECT payload FROM sync_items WHERE +data_type = 'analysis' AND last_device_id = ? AND deleted = 0",
            (device_id,),
        ).fetchone()

        if not row:
            return {"previews": [], "total": 0}

        tracks_map = _parse_analysis_payload(row["payload"])
        base_url = os.environ.get("BASE_URL", "").rstrip("/")
        result = []

        for track_id, t in tracks_map.items():
            if not isinstance(t, dict):
                continue
            fingerprint = t.get("fingerprint", "")
            if not _preview_exists(fingerprint):
                continue

            track_info = t.get("track", t)
            preview_url = f"{base_url}/preview/{fingerprint}" if base_url else ""

            result.append({
                "track_id": track_id,
                "file_name": track_info.get("fileName", t.get("fileName", "")),
                "artist": track_info.get("artist", t.get("artist", "")),
                "title": track_info.get("title", t.get("title", "")),
                "preview_url": preview_url,
            })

        return {"previews": result, "total": len(result)}
    finally:
        conn.close()


# ── GET /admin/users/{device_id}/sessions ───────────────────

@admin_panel_router.get("/users/{device_id}/sessions")
async def user_sessions(device_id: str, request: Request):
    await _verify_admin_secret(request)
    conn = _get_sync_conn()
    try:
        row = conn.execute(
            "SELECT payload FROM sync_items WHERE +data_type = 'session' AND last_device_id = ?",
            (device_id,),
        ).fetchone()

        if not row:
            return {"sessions": [], "total": 0}

        sessions = _parse_session_payload(row["payload"])
        return {"sessions": sessions, "total": len(sessions)}
    finally:
        conn.close()


# ── GET /admin/stats ────────────────────────────────────────

# ── GET /admin/all-tracks: BORRADO el 2026-10-24 ────────────
# Leía `sync.db` (las bibliotecas PERSONALES) y devolvía el nombre del fichero
# y el aparato de cada tema —lo contrario de lo que promete la cabecera de
# este módulo— y no lo usaba ningún cliente. El catálogo de todo lo analizado
# es `GET /admin/catalogo`, que sale de la memoria colectiva (`tracks` de
# `analysis.db`, por huella y sin dueño).


# ── GET /admin/all-previews ────────────────────────────────

@admin_panel_router.get("/all-previews")
async def all_previews(request: Request):
    """Return all available previews from all users (for admin user)."""
    await _verify_admin_secret(request)
    conn = _get_sync_conn()
    try:
        # Cursor sin fetchall(): ver la nota en _compute_telemetry_from_sync.
        analysis_rows = conn.execute(
            "SELECT last_device_id, payload FROM sync_items WHERE data_type = 'analysis' AND deleted = 0"
        )

        base_url = os.environ.get("BASE_URL", "").rstrip("/")
        result = []
        seen_fingerprints = set()

        for arow in analysis_rows:
            tracks = _parse_analysis_payload(arow["payload"])

            for track_id, t in tracks.items():
                if not isinstance(t, dict):
                    continue
                fingerprint = t.get("fingerprint", "")
                if not fingerprint or fingerprint in seen_fingerprints:
                    continue
                seen_fingerprints.add(fingerprint)

                if not _preview_exists(fingerprint):
                    continue

                track_info = t.get("track", t)
                result.append({
                    "track_id": track_id,
                    "fingerprint": fingerprint,
                    "artist": track_info.get("artist", t.get("artist", "")),
                    "title": track_info.get("title", t.get("title", "")),
                    "preview_url": f"{base_url}/preview/{fingerprint}" if base_url else "",
                })

        return {"previews": result, "total": len(result)}
    finally:
        conn.close()


# ── GET /admin/stats ────────────────────────────────────────

@admin_panel_router.get("/stats")
async def global_stats(request: Request):
    await _verify_admin_secret(request)
    return await _desde_la_foto(request, "stats", _global_stats)


def _global_stats(request: Request):
    conn = _get_sync_conn()
    try:
        # Distinct devices
        device_rows = conn.execute("""
            SELECT last_device_id, device_type
            FROM sync_items
            GROUP BY last_device_id
        """).fetchall()

        total_users = len(device_rows)
        # Familias desde `validation`, no listas a mano: con la lista literal
        # que habia aqui, los Mac dejaron de contar como escritorio en cuanto
        # `platformHeader` paso a `macos-dmg`/`macos-mas` — y tampoco caian en
        # movil, asi que desaparecian del reparto sin que nada fallara.
        desktop_users = sum(1 for r in device_rows
                            if is_desktop_platform(r["device_type"]))
        mobile_users = sum(1 for r in device_rows
                           if is_mobile_platform(r["device_type"]))

        # Count tracks and previews across all devices, DEDUPLICADO por track.id.
        # Antes se hacia total_tracks += len(tracks) por cada fila de sync_items,
        # lo que contaba la MISMA cancion una vez por cada device que la sincroniza
        # (PC + Mac + movil = x3). Peor aun: con la sync incremental v2.9.3 cada
        # fila es UN track suelto (item_key=<trackId>, payload sin wrapper
        # "tracks"), y al pasarla por _parse_analysis_payload().items() se
        # iteraban sus CAMPOS como si fueran tracks => el contador se disparaba a
        # cientos de miles. _count_unique_tracks maneja ambos formatos y dedup-ea
        # por track.id (chromaprint MD5, identico cross-device). Ver su docstring.
        # Cursor sin fetchall(): ver la nota en _compute_telemetry_from_sync.
        analysis_rows = conn.execute(
            "SELECT item_key, payload FROM sync_items WHERE data_type = 'analysis' AND deleted = 0"
        )
        seen_ids, preview_fps, no_id_tracks = _count_unique_tracks(analysis_rows)
        total_tracks = len(seen_ids) + no_id_tracks
        total_previews = len(preview_fps)

        # Count sessions. Cursor SIN fetchall(): mismo motivo que arriba y que
        # en `_compute_telemetry_from_sync` — `fetchall()` se trae todos los
        # payloads a memoria de golpe, y ese patron ya tumbo produccion con un
        # OOM. Iterar el cursor cuesta lo mismo y no acumula.
        total_sessions = 0
        session_rows = conn.execute(
            "SELECT payload FROM sync_items WHERE data_type = 'session'"
        )
        for srow in session_rows:
            sessions = _parse_session_payload(srow["payload"])
            total_sessions += len(sessions)

        return {
            "total_users": total_users,
            "total_tracks": total_tracks,
            "total_previews": total_previews,
            "total_sessions": total_sessions,
            "desktop_users": desktop_users,
            "mobile_users": mobile_users,
            # Conteos reales desde analysis_errors (analysis.db). Antes
            # estaban hardcodeados a 0 (la tabla no existia); ya existe, asi
            # que el panel mostraba siempre 0 errores aunque los hubiera.
            "errors_unresolved": _get_db().count_errors(resolved=False),
            "errors_resolved": _get_db().count_errors(resolved=True),
        }
    finally:
        conn.close()


# ── GET /admin/users/{device_id}/summary ────────────────────
# Counts agregados por usuario (privacy-first: solo numeros, sin
# nombres de archivo, artistas ni titulos). Reemplaza el granular
# /admin/users/{id}/{tracks,previews,sessions} que el cliente Flutter
# privacy-first ya no consume.

@admin_panel_router.get("/users/{device_id}/summary")
async def user_summary(device_id: str, request: Request):
    await _verify_admin_secret(request)
    return await _desde_la_foto(request, "summary", _user_summary,
                                device_id=device_id)


def _user_summary(device_id: str, request: Request):
    conn = _get_sync_conn()
    try:
        def _count_payload(data_type: str, key: str = "") -> int:
            row = conn.execute(
                "SELECT payload FROM sync_items WHERE +data_type = ? AND last_device_id = ? AND deleted = 0",
                (data_type, device_id),
            ).fetchone()
            if not row:
                return 0
            try:
                data = json.loads(row["payload"])
            except (json.JSONDecodeError, TypeError):
                return 0
            if isinstance(data, dict):
                if key:
                    inner = data.get(key, data)
                else:
                    inner = data
                if isinstance(inner, dict):
                    return len(inner)
                if isinstance(inner, list):
                    return len(inner)
            if isinstance(data, list):
                return len(data)
            return 0

        tracks = _count_payload("analysis", "tracks")
        sessions = _count_payload("session")
        folders = _count_payload("folder")
        collections = _count_payload("collection")
        cues = _count_payload("cue")
        favorites = _count_payload("favorite")
        overrides = _count_payload("override")

        # Previews: contar fingerprints del usuario que tienen .mp3 cacheado
        previews = 0
        arow = conn.execute(
            "SELECT payload FROM sync_items WHERE +data_type = 'analysis' AND last_device_id = ? AND deleted = 0",
            (device_id,),
        ).fetchone()
        if arow:
            tracks_map = _parse_analysis_payload(arow["payload"])
            for t in tracks_map.values():
                fp = t.get("fingerprint", "") if isinstance(t, dict) else ""
                if _preview_exists(fp):
                    previews += 1

        return {
            "device_id": device_id,
            "counts": {
                "tracks": tracks,
                "previews": previews,
                "sessions": sessions,
                "folders": folders,
                "collections": collections,
                "cues": cues,
                "favorites": favorites,
                "overrides": overrides,
                # Conteo real de errores sin resolver de este device.
                "errors_unresolved": _get_db().count_errors(
                    resolved=False, device_id=device_id),
            },
        }
    finally:
        conn.close()


# ── Errors endpoints ───────────────────────────────────────
# Consultan la tabla analysis_errors via los helpers de AnalysisDB.
# Lazy-import del modulo main para evitar circular imports a load time.

def _get_db():
    """Lazy import del singleton AnalysisDB definido en main.py."""
    import main
    return main.db


def _acoustic_coverage() -> dict:
    """Cobertura de huella acustica. Best-effort: una metrica de observacion
    nunca debe tumbar el panel entero."""
    try:
        return _get_db().acoustic_coverage()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Admin] acoustic_coverage no disponible: {e}")
        return {}


def _write_auth_adoption(days: int = 30) -> dict:
    """Adopcion de la firma HMAC en las escrituras colectivas.

    Es el dato que decide la FASE 2 (`REQUIRE_WRITE_AUTH=1`). Hasta ahora la
    condicion escrita era «cuando los logs muestren que casi nadie llega sin
    firmar», o sea rebuscar en los logs de Render a mano — y esos rotan. La
    decision se tomaba a ojo, y equivocarse devuelve 401 a todos los motores
    locales ya publicados.

    `unsigned_pct` es el numero: cuando este cerca de 0, se puede activar.
    Mirar tambien `by_path`: si lo que queda sin firmar es un solo endpoint,
    puede cerrarse ese antes que el resto.
    """
    try:
        db_path = os.environ.get(
            "DATABASE_PATH",
            os.environ.get("ANALYSIS_DB_PATH", "analysis.db"),
        )
        if not os.path.exists(db_path):
            return {}
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cutoff = (
                datetime.now(timezone.utc) - timedelta(days=int(days))
            ).strftime('%Y-%m-%d')
            filas = conn.execute(
                "SELECT signed, path, SUM(n) AS n FROM write_auth_stats "
                "WHERE day >= ? GROUP BY signed, path",
                (cutoff,),
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.OperationalError:
        # La tabla se crea en la primera escritura colectiva tras el deploy.
        return {}
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Admin] write_auth_adoption no disponible: {e}")
        return {}

    firmadas = sum(int(r[2] or 0) for r in filas if r[0])
    sin_firmar = sum(int(r[2] or 0) for r in filas if not r[0])
    total = firmadas + sin_firmar
    por_path: dict = {}
    for signed, path, n in filas:
        d = por_path.setdefault(str(path), {"signed": 0, "unsigned": 0})
        d["signed" if signed else "unsigned"] += int(n or 0)

    return {
        "days": days,
        "signed": firmadas,
        "unsigned": sin_firmar,
        "total": total,
        # None y no 0 cuando no hay trafico: 0 % se leeria como «ya no llega
        # nadie sin firmar», que es justo la conclusion que activaria la fase 2
        # por error.
        "unsigned_pct": round(100.0 * sin_firmar / total, 1) if total else None,
        "by_path": por_path,
    }


def _acoustic_gap() -> dict:
    """Reparto de los tracks SIN huella: legado o via abierta. Best-effort,
    igual que el resto de metricas de observacion."""
    try:
        return _get_db().acoustic_gap_breakdown()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Admin] acoustic_gap_breakdown no disponible: {e}")
        return {}


def _estado_fpcalc() -> dict:
    """¿Esta la huella acustica viva ahora mismo? Best-effort.

    Un apagon de fpcalc no lo decia nada: el fallo no lleva la palabra «error»
    ni es severidad error, asi que ni filtrando los logs por «error» aparecia.
    Duro dias y se descubrio por el contador de tracks sin huella, no por el
    sitio donde estaba escrito."""
    try:
        from acoustic_fingerprint import estado_fpcalc
        return estado_fpcalc()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Admin] estado_fpcalc no disponible: {e}")
        return {}


def _telemetry_losses() -> dict:
    """Cuantos eventos del embudo NO llegaron, por causa. Best-effort.

    Es el denominador que faltaba: todos los numeros del embudo son una cota
    inferior y hasta ahora nadie sabia de cuanto."""
    try:
        return _get_db().telemetry_losses(days=30)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Admin] telemetry_losses no disponible: {e}")
        return {}


def _vote_registration_stats() -> dict:
    """Reparto registrado/no-registrado de las identidades que votan en
    /community/* (SEC-12 fase 1). Best-effort: el panel nunca debe caerse por
    una metrica de observacion, y en BDs anteriores al cambio la columna puede
    no existir todavia."""
    try:
        return _get_db().vote_registration_stats(days=30)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Admin] vote_registration_stats no disponible: {e}")
        return {"days": 30, "registered": 0, "unregistered": 0,
                "unknown": 0, "unregistered_pct": None}


@admin_panel_router.get("/users/{device_id}/errors")
async def user_errors(device_id: str, request: Request, resolved: Optional[int] = None):
    await _verify_admin_secret(request)
    return await _en_un_hilo(_user_errors, device_id=device_id, request=request, resolved=resolved)


def _user_errors(device_id: str, request: Request, resolved: Optional[int] = None):
    resolved_bool = None if resolved is None else bool(resolved)
    errors = _get_db().get_analysis_errors(
        device_id=device_id, resolved=resolved_bool, limit=200,
    )
    return {"device_id": device_id, "errors": errors, "total": len(errors)}


@admin_panel_router.get("/errors")
async def global_errors(request: Request, resolved: Optional[int] = None, limit: int = 200):
    await _verify_admin_secret(request)
    return await _en_un_hilo(_global_errors, request=request, resolved=resolved, limit=limit)


def _global_errors(request: Request, resolved: Optional[int] = None, limit: int = 200):
    resolved_bool = None if resolved is None else bool(resolved)
    errors = _get_db().get_analysis_errors(resolved=resolved_bool, limit=limit)
    return {"errors": errors, "total": len(errors)}


def _norm_since(s: Optional[str]) -> Optional[str]:
    """Normaliza una fecha de query al formato de la columna `timestamp`
    ('YYYY-MM-DD HH:MM:SS', UTC). Acepta 'YYYY-MM-DD' (compara igual)."""
    return s.strip() if s else None


def _norm_until(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = s.strip()
    # Fecha sin hora: hacer el rango inclusivo hasta el final del dia.
    return (s + ' 23:59:59') if len(s) == 10 else s


@admin_panel_router.get("/errors-grouped")
async def errors_grouped(
    request: Request,
    resolved: Optional[int] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
):
    await _verify_admin_secret(request)
    return await _en_un_hilo(_errors_grouped, request=request, resolved=resolved, since=since, until=until)


def _errors_grouped(
    request: Request,
    resolved: Optional[int] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
):
    resolved_bool = None if resolved is None else bool(resolved)
    groups = _get_db().get_errors_grouped(
        resolved=resolved_bool, since=_norm_since(since), until=_norm_until(until),
    )
    return {"groups": groups, "total": len(groups), "since": since, "until": until}


@admin_panel_router.get("/errors-grouped.csv")
async def errors_grouped_csv(
    request: Request,
    resolved: Optional[int] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
):
    """Igual que /errors-grouped pero como CSV descargable, para bajar el
    historial de un dia/rango y analizarlo offline. Ej:
      curl -H "X-Admin-Secret: $ADMIN_TOKEN" \\
        "https://<render>/admin/errors-grouped.csv?since=2026-05-26&until=2026-05-27" -o errores.csv
    """
    await _verify_admin_secret(request)
    resolved_bool = None if resolved is None else bool(resolved)
    groups = _get_db().get_errors_grouped(
        resolved=resolved_bool, since=_norm_since(since), until=_norm_until(until),
    )
    cols = [
        'error_class', 'origin', 'platform', 'app_version', 'human_message',
        'count', 'devices_affected', 'unresolved_count', 'first_seen',
        'last_seen', 'context', 'clean_msg', 'sample_filename',
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction='ignore')
    writer.writeheader()
    for g in groups:
        writer.writerow({k: ('' if g.get(k) is None else g.get(k)) for k in cols})
    fname = f"errores_{since or 'all'}_{until or 'now'}.csv".replace(' ', '_').replace(':', '')
    return Response(
        content=buf.getvalue(),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{fname}"'},
    )


@admin_panel_router.post("/errors/prune")
async def prune_errors(request: Request, days: int = 180, only_resolved: int = 1):
    """Purga errores viejos (por defecto solo resueltos de mas de `days` dias)
    para que la tabla no crezca sin limite. Manual a proposito: el backend NO
    auto-borra telemetria por su cuenta."""
    await _verify_admin_secret(request)
    n = _get_db().prune_old_errors(days=days, only_resolved=bool(only_resolved))
    return {"deleted": n, "days": days, "only_resolved": bool(only_resolved)}


@admin_panel_router.post("/engine-source/backfill")
async def backfill_engine_source(
    request: Request, dry_run: int = 1, value: str = "local_engine"
):
    """Sella engine_source de los tracks historicos sin etiquetar (NULL ->
    'local_engine', que es de donde vienen casi todos via /cache-analysis).
    `dry_run=1` (default) SOLO inspecciona: devuelve cuantos NULL hay y su
    reparto por bpm_source. `dry_run=0` aplica el UPDATE. Ej:
      curl -H "X-Admin-Secret: $ADMIN_TOKEN" -X POST \\
        ".../admin/engine-source/backfill?dry_run=1"   # ver antes
      curl -H "X-Admin-Secret: $ADMIN_TOKEN" -X POST \\
        ".../admin/engine-source/backfill?dry_run=0"   # aplicar
    """
    await _verify_admin_secret(request)
    return _get_db().backfill_engine_source(value=value, dry_run=bool(dry_run))


# Orden importante: /errors/group/resolve va ANTES que /errors/{error_id}/resolve.
# FastAPI usa first-match routing, asi que con el orden inverso un POST a
# /errors/group/resolve matcheaba la ruta {error_id} con error_id="group",
# fallaba int_parsing y devolvia 422 sin nunca llegar a este handler.
# Era el origen de los 422 que aparecen en el log del panel admin.
@admin_panel_router.post("/errors/group/resolve")
async def resolve_error_group_endpoint(request: Request):
    await _verify_admin_secret(request)
    # await request.json() lanza JSONDecodeError -> FastAPI lo convierte a
    # 422 sin contexto util. Cliente real envia application/json valido,
    # pero el panel a veces hace POST vacio (botones doble click, sondas).
    # Devolvemos 400 con mensaje explicito en lugar del 422 generico.
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(400, "Body debe ser JSON valido")
    if not isinstance(body, dict):
        raise HTTPException(400, "Body debe ser un objeto JSON")
    error_class = body.get("error_class", "")
    msg_short = body.get("msg_short", "")  # puede ser '' para errores sin mensaje
    if not error_class:
        raise HTTPException(400, "error_class requerido")
    # msg_short puede ser vacio (errores sin mensaje como ClientDisconnect).
    # En ese caso resolve_error_group resuelve por error_class sin filtro de msg.
    n = _get_db().resolve_error_group(error_class, msg_short)
    return {"resolved": n}


@admin_panel_router.post("/errors/resolve-all")
async def resolve_all_errors(request: Request, antes: Optional[str] = None):
    """«Dar todo por visto»: resuelve los errores sin resolver hasta `antes`
    (por defecto, ahora). No borra nada; lo que vuelva a pasar sale otra vez."""
    await _verify_admin_secret(request)
    n = await _en_un_hilo(lambda: _get_db().resolve_errors_before(antes))
    return {"resolved": n}


# ── MODERAR LAS NOTAS PÚBLICAS (2026-11-12, auditoría S2) ───────────────────
# Una nota de la comunidad la ve cualquiera que tenga ese tema, y hasta este
# día no había forma de verlas todas ni de quitar una. `total` dice cuántas
# hay, que es lo primero que hace falta para decidir qué se hace con ellas.

@admin_panel_router.get("/notas")
async def listar_notas(request: Request, limite: int = 100, desde: int = 0):
    """Las notas públicas de la comunidad, la más nueva primero."""
    await _verify_admin_secret(request)
    return await _en_un_hilo(
        lambda: _get_db().listar_notas_de_la_comunidad(limite, desde))


@admin_panel_router.delete("/notas/{note_id}")
async def borrar_nota(note_id: int, request: Request):
    """Quita una nota pública (y sus votos). 404 si no existe."""
    await _verify_admin_secret(request)
    borrada = await _en_un_hilo(
        lambda: _get_db().borrar_nota_de_la_comunidad(note_id))
    if not borrada:
        raise HTTPException(404, "Nota no encontrada")
    logger.info(f"[Admin] nota {note_id} borrada")
    return {"id": note_id, "borrada": True}


@admin_panel_router.post("/errors/{error_id}/resolve")
async def resolve_error(error_id: int, request: Request):
    await _verify_admin_secret(request)
    new_state = _get_db().toggle_error_resolved(error_id)
    return {"id": error_id, "resolved": new_state}


# ── GET /admin/telemetry ────────────────────────────────────
# Snapshot agregado privacy-first para tu panel. Cuenta llamadas a
# AudD (success/fail) desde audd_call_log y le suma cobertura de
# previews y artwork sobre el total de tracks. NO devuelve filenames,
# artistas ni titulos.

@admin_panel_router.get("/telemetry")
async def telemetry(request: Request):
    await _verify_admin_secret(request)
    return await _desde_la_foto(request, "telemetry", _telemetry)


def _telemetry(request: Request):
    # 1) AudD stats desde la BD de analisis. La tabla vive en analysis.db
    # (no sync.db), por eso abrimos otra conexion.
    analysis_db_path = os.environ.get(
        "DATABASE_PATH",
        os.environ.get("ANALYSIS_DB_PATH", "analysis.db"),
    )
    audd_total = 0
    audd_success = 0
    audd_last_7d = 0
    audd_last_30d = 0
    audd_by_source_30d = {}   # {'analyze': n, 'recognize': n, 'identify': n}
    recognize_sessions_30d = 0
    # Filtro comun: 'recognize_session' es un MARCADOR de sesion (uso de la
    # feature Escuchar), NO una llamada AudD -> se EXCLUYE de los contadores de
    # llamadas para no inflar el coste. Filas legacy (source NULL) = 'analyze'.
    NOT_SESSION = "(source IS NULL OR source != 'recognize_session')"
    if os.path.exists(analysis_db_path):
        adb = sqlite3.connect(f"file:{analysis_db_path}?mode=ro", uri=True)
        try:
            r = adb.execute(
                f"SELECT COUNT(*), COALESCE(SUM(success),0) FROM audd_call_log "
                f"WHERE {NOT_SESSION}"
            ).fetchone()
            if r:
                audd_total, audd_success = int(r[0] or 0), int(r[1] or 0)
            # called_at es REAL (UNIX timestamp) — comparamos con timestamps,
            # no con datetime('now',...) que devuelve string. Verificado
            # 2026-05-13: la query antigua daba siempre 0 porque comparaba
            # numero vs string lexicograficamente.
            import time as _time
            now_ts = _time.time()
            r7 = adb.execute(
                f"SELECT COUNT(*) FROM audd_call_log "
                f"WHERE called_at >= ? AND {NOT_SESSION}",
                (now_ts - 7 * 86400,),
            ).fetchone()
            audd_last_7d = int(r7[0]) if r7 else 0
            r30 = adb.execute(
                f"SELECT COUNT(*) FROM audd_call_log "
                f"WHERE called_at >= ? AND {NOT_SESSION}",
                (now_ts - 30 * 86400,),
            ).fetchone()
            audd_last_30d = int(r30[0]) if r30 else 0
            # Desglose por VIA (30d): de donde viene el gasto AudD real. Antes
            # solo /analyze se logueaba -> el panel infravaloraba Escuchar.
            for row in adb.execute(
                f"SELECT COALESCE(source,'analyze') AS s, COUNT(*) "
                f"FROM audd_call_log WHERE called_at >= ? AND {NOT_SESSION} "
                f"GROUP BY s",
                (now_ts - 30 * 86400,),
            ).fetchall():
                audd_by_source_30d[row[0]] = int(row[1])
            # Sesiones de Escuchar (uso de la feature, no llamadas).
            rs = adb.execute(
                "SELECT COUNT(*) FROM audd_call_log "
                "WHERE source = 'recognize_session' AND called_at >= ?",
                (now_ts - 30 * 86400,),
            ).fetchone()
            recognize_sessions_30d = int(rs[0]) if rs else 0
        except sqlite3.OperationalError:
            # Tabla no existe en BDs antiguas — skip silencioso.
            pass
        finally:
            adb.close()
    audd_success_rate = (audd_success / audd_total) if audd_total else 0.0

    # Desglose success/fail POR VIA (30d): para ver DONDE se concentran los
    # 'fallos' de AudD, que en su mayoria son 'sin match' (normal en musica
    # underground), no errores. Helper testeable en AnalysisDB.
    try:
        audd_by_source_stats_30d = _get_db().get_audd_stats_by_source(days=30)
    except Exception:  # noqa: BLE001 - best-effort
        audd_by_source_stats_30d = {}

    # POR QUE fallan las sesiones de Escuchar. El success 0/1 metia en el mismo
    # saco "AudD no conoce el track" (techo de su catalogo, nada que hacer) y
    # "no se pudo fingerprintear el audio" (micro/ruido, accionable). Sin este
    # desglose no habia forma de decidir si tocar la captura de audio.
    try:
        recognize_reasons_30d = _get_db().get_recognize_reasons(days=30)
    except Exception:  # noqa: BLE001 - best-effort
        recognize_reasons_30d = {}

    # Estado de la auth de sync (30d). Responde a DOS decisiones que hoy solo
    # se pueden tomar a ojo:
    #   - `by_secret_slot`: cuantas peticiones valida cada secreto de la lista
    #     rotada de SYNC_AUTH_SECRET. Slot 0 = el vigente; 1+ = los que se
    #     mantienen por compatibilidad. Cuando un slot viejo llegue a 0 se puede
    #     retirar de la env var sin dejar tirado a nadie.
    #   - `device_token`: cuantas peticiones llegan ya con X-Device-Token. Es
    #     el requisito para poder EXIGIRLO (fase 3): mientras haya trafico sin
    #     token, endurecer deja usuarios fuera de sus propios datos.
    try:
        sync_auth_30d = _get_sync_auth_adoption(days=30)
    except Exception:  # noqa: BLE001 - best-effort
        sync_auth_30d = {}

    # 2) Cobertura preview + artwork sobre el total de tracks sync.
    #
    # Mismo denominador que el bloque `fingerprints` de mas abajo, por
    # construccion: los dos salen de _dedupe_analysis_tracks. Antes este bucle
    # contaba por fila y sin distinguir formato incremental de blob legacy, asi
    # que el denominador estaba inflado ~10x y preview_rate/artwork_rate daban
    # cifras de un solo digito que no describian nada real.
    conn = _get_sync_conn()
    try:
        with_preview = 0
        with_artwork = 0
        # _ARTWORK_CACHE_DIR viene de config (persistente /data/ en Render).
        # Antes leiamos env var directa con default 'artwork_cache' relativo,
        # asi que en Render contaba siempre 0 aunque hubiera artwork en disco.
        artwork_dir = _ARTWORK_CACHE_DIR
        artwork_dir_exists = os.path.isdir(artwork_dir)
        # Cursor sin fetchall(): ver la nota en _compute_telemetry_from_sync.
        arows = conn.execute(
            "SELECT item_key, payload FROM sync_items WHERE data_type = 'analysis' AND deleted = 0"
        )
        cov_tracks, cov_no_id = _dedupe_analysis_tracks(arows)
        total_tracks = len(cov_tracks) + cov_no_id
        for t in cov_tracks.values():
            fp = _track_preview_key(t)
            if _preview_exists(fp):
                with_preview += 1
            # Artwork file convencion: <fp>.jpg / <fp>.png
            if fp and artwork_dir_exists:
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    if os.path.exists(os.path.join(artwork_dir, f"{fp}{ext}")):
                        with_artwork += 1
                        break
    finally:
        conn.close()
    preview_rate = (with_preview / total_tracks) if total_tracks else 0.0
    artwork_rate = (with_artwork / total_tracks) if total_tracks else 0.0

    # 3) Errores agregados de analysis_errors via AnalysisDB helpers.
    db = _get_db()
    unresolved_errs = db.get_analysis_errors(resolved=False, limit=999999)
    resolved_errs = db.get_analysis_errors(resolved=True, limit=999999)
    # Top-N grupos de errores no resueltos para que el panel los muestre
    # sin tener que hacer otra request.
    top_groups = db.get_errors_grouped(resolved=False)[:5]

    # 4) Engine source breakdown. 'unknown' = tracks sin engine_source sellado
    # (entraron via /cache-analysis antes del fix). Se exponen aparte en vez de
    # ocultarse, que era lo que hacia parecer "todo render".
    engine_counts = db.count_engine_sources()
    engine_render = engine_counts.get('render', 0)
    engine_local = engine_counts.get('local_engine', 0)
    engine_unknown = engine_counts.get('unknown', 0)
    engine_tagged = engine_render + engine_local
    engine_total = engine_tagged + engine_unknown

    # 5/7/8) Fingerprints + sources + usuarios/plataformas: TODO sale de
    # sync.db, no de analysis.db. La razon: los usuarios analizan en
    # local_engine y suben el resultado via /sync; analysis.db solo se
    # llena cuando alguien analiza directamente contra Render, que es
    # un caso minoritario. _compute_telemetry_from_sync hace UNA pasada
    # sobre sync_items y deriva todas las metricas a la vez.
    sync_telemetry = {}
    try:
        sconn2 = _get_sync_conn()
        try:
            sync_telemetry = _compute_telemetry_from_sync(sconn2)
        finally:
            sconn2.close()
    except sqlite3.OperationalError:
        sync_telemetry = {
            'fingerprints': {
                'total_tracks': 0, 'with_fingerprint': 0,
                'without_fingerprint': 0, 'unique_fingerprints': 0,
                'collision_groups': 0, 'collision_extra_rows': 0,
            },
            'sources': {'bpm': {}, 'key': {}, 'genre': {}, 'track_type': {}},
            'total_users': 0,
            'platforms': {},
        }
    fp_stats = sync_telemetry['fingerprints']
    sources_breakdown = sync_telemetry['sources']
    total_users = sync_telemetry['total_users']
    platforms = sync_telemetry['platforms']
    artwork_coverage_real = sync_telemetry['artwork_coverage']
    # total_devices = usuarios distintos vistos en sync (mismo dato que
    # total_users porque por ahora cada device es un user). En el futuro,
    # cuando se introduzca user_id agrupando varios devices, separar.
    total_devices = sum(platforms.values()) if platforms else total_users

    # 6) Errores del cliente / no manejados en las ultimas 24h.
    client_errors_24h = db.count_client_errors_by_context(since_hours=24)

    # Flag visible: hay token configurado en este entorno? Permite al panel
    # decir "AudD no configurado" en vez de un 0% misterioso si Render no
    # tiene la env var.
    audd_token_present = bool(os.environ.get("AUDD_API_TOKEN", "").strip())
    audd_auto_enabled = (os.environ.get("AUDD_AUTO_ENABLED", "true").lower() == "true")

    return {
        "audd": {
            "configured": audd_token_present,
            "auto_enabled": audd_auto_enabled,
            "total_calls": audd_total,
            "success_calls": audd_success,
            "fail_calls": audd_total - audd_success,
            "success_rate": round(audd_success_rate, 3),
            "calls_last_7d": audd_last_7d,
            "calls_last_30d": audd_last_30d,
            # De donde viene el gasto AudD (30d): analyze / recognize / identify.
            "by_source_30d": audd_by_source_30d,
            # Lo que gastan los MOTORES LOCALES (EXE y DMG) con su propio token,
            # que hasta el 2026-09-26 no llegaba aquí. Aparte, y no sumado a
            # `by_source_30d`, para no partir la serie de `funnel_data/`: el
            # gasto real de 30 días es la suma de los dos.
            "motor_local_30d": _resumen_audd_motor_local(),
            # Success/fail por via (30d): {source: {total, success, fail}}. La
            # mayoria de 'fail' = AudD sin match (normal), NO errores.
            "by_source_stats_30d": audd_by_source_stats_30d,
            # Uso de Escuchar como feature (sesiones, no llamadas) en 30d.
            "recognize_sessions_30d": recognize_sessions_30d,
            # Desenlace de esas sesiones: matched / no_match / audio_unusable.
            # 'unknown' = sesiones anteriores al ALTER que anadio la columna;
            # no se puede inferir a posteriori, se vacia solo con el tiempo.
            "recognize_reasons_30d": recognize_reasons_30d,
        },
        # Escuchar DE VERDAD (desde el 2026-09-29). `recognize_sessions_30d` y
        # `recognize_reasons_30d` de arriba siguen como estaban para no partir
        # la serie, pero mezclan el backfill de portadas y el «Identificar» del
        # diálogo Editar del escritorio y cuentan peticiones, no pulsaciones. Aqui:
        #   servidor_30d  lo que ve /recognize, por pulsacion y por origen
        #   movil_30d     lo que cuenta el propio movil (eventos listen_*):
        #                 latencia, sin permiso, sin red, guardadas, enlaces
        # None = ese resumen FALLO (no «servidor anterior»: ahi falta la clave).
        "escuchar": {
            "servidor_30d": _resumen_escuchar(),
            "movil_30d": _escuchar_segun_el_movil(),
        },
        # Estado de la auth de /sync: que secreto valida (para poder retirar el
        # viejo con datos) y cuanto trafico manda ya X-Device-Token (requisito
        # para exigirlo). Ver _get_sync_auth_adoption.
        "sync_auth_30d": sync_auth_30d,
        "coverage": {
            "total_tracks": total_tracks,
            "with_preview": with_preview,
            "with_artwork": with_artwork,
            "preview_rate": round(preview_rate, 3),
            "artwork_rate": round(artwork_rate, 3),
        },
        # Estado de la memoria colectiva POR SONIDO. Faltaba: el panel medía
        # preview y artwork pero no la huella, asi que no habia forma de saber
        # si el backfill (automatico en el cliente desktop) iba por la mitad,
        # atascado o sin arrancar. Mirar `tracks_in_multi_clusters`, no
        # `with_chromaprint`: una huella sola no comparte nada con nadie.
        "acoustic": _acoustic_coverage(),
        # De los que NO tienen huella: ¿legado, o sigue entrando gente sin
        # ella? `newest_without` es el que decide. Si es de hace meses, el
        # agujero esta cerrado y solo falta que el backfill llegue a mas
        # sitios; si es de hoy, hay una via abierta y ampliar el backfill seria
        # achicar agua sin taparla.
        "acoustic_gap": _acoustic_gap(),
        # ¿Esta la huella funcionando AHORA? Es lo primero que hay que mirar
        # cuando `analyzed_ok` sube: si fpcalc no esta, no es que falle sobre
        # ficheros concretos, es que no se le llama.
        "fpcalc": _estado_fpcalc(),
        "telemetry_losses": _telemetry_losses(),
        # Decide la FASE 2 del HMAC de escritura (`REQUIRE_WRITE_AUTH=1`).
        # Activarlo con `unsigned` > 0 devuelve 401 a los motores locales
        # ya publicados, que no firman.
        "write_auth_30d": _write_auth_adoption(days=30),
        # SEC-12 fase 1 — el dato que decide si se puede exigir registro para
        # votar en /community/*. `unregistered` es EXACTAMENTE la gente que se
        # quedaria fuera al activar la fase 2. `unknown` son votos anteriores a
        # esta instrumentacion (o donde no se pudo comprobar); mientras domine,
        # el porcentaje aun no es representativo.
        "community_votes": _vote_registration_stats(),
        "errors": {
            "unresolved": len(unresolved_errs),
            "resolved": len(resolved_errs),
            "top_groups": [
                {
                    "error_class": g["error_class"],
                    "msg_short": g["msg_short"],
                    "count": g["count"],
                    "devices_affected": g["devices_affected"],
                    "last_seen": g["last_seen"],
                }
                for g in top_groups
            ],
        },
        "engine_source": {
            "render": engine_render,
            "local_engine": engine_local,
            "unknown": engine_unknown,
            "render_pct": round(engine_render / engine_tagged, 3) if engine_tagged else None,
            "tagged_total": engine_tagged,
            "total": engine_total,
            "note": (
                "Los 'unknown' son tracks sin engine_source sellado (entraron "
                "via /cache-analysis antes del fix). Los analisis nuevos ya se "
                "reparten en render/local_engine."
                if engine_unknown else None
            ),
        },
        # "fingerprints" informa la decision de invertir en Hamming distance
        # (item 9 PENDING). collision_extra_rows > 0 significa que el dedup
        # actual exact-match esta dejando entrar tracks duplicados — si
        # esa cifra crece, vale la pena el threshold de Hamming.
        "fingerprints": {
            "total_tracks": fp_stats.get('total_tracks', 0),
            "with_fingerprint": fp_stats.get('with_fingerprint', 0),
            "without_fingerprint": fp_stats.get('without_fingerprint', 0),
            "unique_fingerprints": fp_stats.get('unique_fingerprints', 0),
            "collision_groups": fp_stats.get('collision_groups', 0),
            "collision_extra_rows": fp_stats.get('collision_extra_rows', 0),
            "coverage_pct": (
                round(fp_stats.get('with_fingerprint', 0) / fp_stats.get('total_tracks', 1), 3)
                if fp_stats.get('total_tracks', 0) > 0 else None
            ),
        },
        # "client_errors_24h": contadores por context para que el panel pinte
        # un health-check rapido. _unhandled = errores no manejados (middleware
        # global). El resto son contexts que reporto Flutter via /client-error.
        "client_errors_24h": client_errors_24h,
        # "sources": breakdown de bpm/key/genre/track_type sources en la BD.
        # Permite calcular % "fiable" en el cliente sin enviar datos pesados.
        "sources": sources_breakdown,
        # "users": numero total + dispositivos por plataforma. Privacidad:
        # solo conteos agregados, jamas device_ids.
        "users": {
            "total_users": total_users,
            "total_devices": total_devices,
            "platforms": platforms,
        },
        # "artwork_real": cobertura de artwork conseguido por el flow de
        # analisis (ID3 embedded + iTunes/Deezer/LastFM/Discogs en /analyze)
        # leyendo los payloads de sync. NO es el cache server-side del HDD
        # persistente (eso esta en coverage.with_artwork y siempre sera
        # bajo porque solo se sube cuando el motor local lo decide). Esta
        # metrica refleja "del total de tracks de los usuarios, cuantos
        # tienen ALGUNA fuente de artwork".
        "artwork_real": artwork_coverage_real,
        # Lo que los programas de DJ de los usuarios dicen de sus temas y ha
        # llegado a la memoria colectiva (`imported_values`, desde el
        # 2026-09-26). OJO: `sources` de arriba sale de sync.db, o sea de las
        # bibliotecas PERSONALES, y por eso enseñaba `rekordbox` mientras al
        # servidor no llegaba ni uno. Esto es lo que de verdad comparten.
        "lo_importado": _resumen_lo_importado(),
        # Cuánto acierta el DSP: el BPM y la tonalidad MEDIDOS contra lo que
        # dicen Rekordbox/Traktor/VirtualDJ de la misma huella (desde el
        # 2026-10-06). La única verdad de referencia que hay a mano.
        "dsp_frente_a_lo_importado": _dsp_frente_a_lo_importado(),
        "tonalidad_en_sombra": _tonalidad_en_sombra(),
        "rasgos_por_camino": _rasgos_por_camino(),
        # Lo que la puesta al día ha rehecho en los ordenadores (desde el
        # 2026-10-07, apagada hasta que se pone `PUESTA_AL_DIA` en Render).
        "puesta_al_dia": _puesta_al_dia(),
        # Quién es cada fichero según Shazam (la pasada del Mac, desde el
        # 2026-10-07) y cuántas veces no hizo falta AudD por saberlo.
        "identidad_verificada": _identidad_verificada(),
        # Las mezclas del escritorio (`mezclas.dart`, desde el 2026-11-03):
        # cuántas aparta el import, cuántas se identifican y cuántas eran un
        # tema («Analizar como tema»: lo que la regla falla).
        # Clics de descarga de la web por tienda frente a las altas de esa
        # plataforma (auditoría P1, 2026-11-13): ¿se pierde gente en Windows
        # entre el clic y la primera apertura?
        "descargas_web": _descargas_web(),
        "mezclas": _resumen_mezclas(),
        # La carpeta vigilada del escritorio (`carpeta_vigilada.dart`, desde el
        # 2026-11-06): cuántos aparatos la tienen y cuántos temas entran por ella.
        "carpeta_vigilada": _carpeta_vigilada(),
        # El resumen del import en el escritorio («el primer minuto», desde el
        # 2026-11-10): qué sabía ya la app de lo que se importó, y si el DJ
        # hace algo con ello (identificar, ver los repetidos).
        "primer_minuto": _primer_minuto(),
        # Cuántas veces el móvil abrió la ventana de valorar de la tienda, tras
        # unos aciertos de Escuchar (`pedir_valoracion.dart`, 2026-11-11).
        "valoraciones": _valoraciones(),
        # Las cuentas que borraron sus datos de la nube desde la app
        # («Borrar mis datos de la nube», 2026-11-12).
        "borrados": _borrados(),
        # La pasada de Shazam del Mac desde que la ven todos (2026-11-11).
        "shazam_pasada": _shazam_pasada(),
        # Los cues de la comunidad que el DJ adopta en la onda (2026-11-11).
        "cues_adoptados": _cues_adoptados(),
        "desfase_mp3": _desfase_mp3(),
    }


def _resumen_audd_motor_local():
    # `_get_db()`, no `db`: este módulo no tiene un `db` global. Con `db` a
    # secas saltaba un NameError que el `except` de abajo se tragaba, y el
    # panel decía «servidor anterior al 2026-09-26» con el servidor al día
    # (medido en la lectura del 2026-09-27).
    try:
        return _get_db().resumen_audd_motor_local(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] AudD de los motores locales fallo: {e}")
        return None


def _resumen_escuchar():
    try:
        return _get_db().resumen_escuchar(days=30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] resumen de Escuchar fallo: {e}")
        return None


_EVENTOS_ESCUCHAR = ('listen_result', 'listen_saved', 'listen_wrong',
                     'listen_link', 'listen_pendiente', 'listen_set_ended')


def _escuchar_segun_el_movil(dias: int = 30):
    """Escuchar contado por el MOVIL: los eventos `listen_*` (desde el
    2026-09-29). Hasta ese dia no habia ni uno, y la latencia, el permiso
    denegado o la falta de red no se podian ver desde ningun lado: el servidor
    solo ve las peticiones que le llegan.

      pulsaciones    `listen_result`, una por pulsacion
      aparatos       aparatos distintos que pulsaron
      por_desenlace  {outcome: n}: found, no_match, audio_unusable, silencio,
                     sin_permiso, sin_red, error_servidor, cap, cancelado
      ms_acierto     {n, p50, p90} de `ms` en los aciertos: desde que empieza a
                     escuchar hasta que se ve el tema. EL numero a bajar.
      ms_servidor    {n, p50, p90} de lo que tarda /recognize por dentro
      guardadas      `listen_saved`: el DJ pulso GUARDAR. Solo versiones
                     anteriores al 2026-10-01: desde ese dia el acierto se
                     guarda solo y no hay boton, asi que deja de crecer
      equivocadas    `listen_wrong`: el DJ pulso «No es este» (desde el
                     2026-09-29) y no lo deshizo
      precision      1 - equivocadas / aciertos (`found`), o None sin
                     aciertos (desde el 2026-10-01). En el servidor una
                     deteccion equivocada cuenta como `matched`: esto es lo
                     unico que la ve. Vale para versiones viejas y nuevas
                     (todas mandan un `listen_result` por acierto)
      enlaces        {destino: n} de `listen_link`
      pendientes     {outcome: n} de `listen_pendiente`: capturas sin red que
                     se identificaron despues
      pendientes_resueltas_por
                     {shazam, audd} de los `listen_pendiente` encontrados
                     (desde el 2026-09-30): con Shazam delante, una captura
                     sin red lleva su firma de Shazam y se busca ahi antes
                     que en AudD. `shazam` = una llamada a AudD ahorrada
      por_entrada    {entrada: n} de `listen_result` (desde el 2026-09-30):
                     `boton` (la pantalla principal), `atajo` (el del icono de
                     la app), `pantalla` (otra pulsacion dentro de Escuchar) y
                     `sin_dato` (versiones anteriores)
      por_variante   {variante: {pulsaciones, por_desenlace, ms_acierto,
                     guardadas, equivocadas}}: la
                     comparacion del interruptor de Escuchar. La variante sale
                     de `clip_s` y `envio` del evento (`8s+directo`); sin ellos
                     es la de siempre, `12s+ffmpeg` (ver
                     `AnalysisDB.VARIANTE_DE_SIEMPRE`). Con `motor=shazam`
                     lleva el prefijo (`shazam+12s+ffmpeg`) y, en los
                     aciertos, `resueltas_por` {shazam, audd} (`resuelto_por`
                     del evento)
      modo_set       el modo set (desde el 2026-09-30), de `listen_set_ended`:
                     {sets, aparatos, minutos, temas, temas_por_hora,
                     por_motivo {boton, tope, sin_audio, error}, errores}.
                     Muchos sets con pocos temas por hora = Shazam no
                     reconoce lo que pinchan (o un set sin musica)
      shazam_errores {codigo: n} de `listen_result.shazam_error` (desde el
                     2026-09-30): ShazamKit fallo en el movil y la pulsacion
                     siguio solo con AudD. Si crece, algo le pasa a Shazam
                     (el App ID sin el servicio, la red de Apple)
      rescatadas_por_tempo
                     {'+4': n, '-2': n…} de `listen_result.tempo_pct` (desde
                     el 2026-10-01, `ESCUCHAR_SHAZAM_TEMPO`): aciertos que
                     Shazam solo dio con el audio a otra velocidad, o sea
                     temas pinchados con el pitch movido que sin esto serian
                     «no lo conoce»
      cancelados     las pulsaciones canceladas segun lo que oyo el micro
                     (desde el 2026-12-07, `sonido` de `listen_result`):
                     {n, con_sonido, sin_sonido, sin_dato, con_aviso, ms}.
                     Muchas `sin_sonido` = no habia musica cerca (lo arregla
                     explicar); muchas `con_sonido` = sonaba y tardo demasiado
                     (lo arregla ser mas rapido)
      nuevos         lo mismo que `por_desenlace` pero solo de quien no habia
                     identificado nada en ese aparato (`nuevo`, desde el
                     2026-12-07): {pulsaciones, aparatos, por_desenlace}.
                     Es la primera experiencia, la que decide si vuelve
      shazam_senal   como caso Shazam (desde el 2026-10-01, iOS):
                     {aciertos, equivocados}, cada uno {n, skew_abs_p50,
                     skew_abs_p90, offset_s_p50, varios_candidatos}, de
                     `shazam_skew`, `shazam_offset_s` y `shazam_candidatos`
                     de `listen_result` (todos los aciertos de Shazam) y de
                     `listen_wrong` (los que el DJ rechazo). Existe por *Pure
                     NRG*: Shazam no lo tiene y devolvio cinco temas de trance
                     parecidos. Si los equivocados se separan de los aciertos
                     en alguna de estas, ahi esta el filtro

    None si falla (el panel no miente: None es «fallo», no «cero»).
    """
    # La misma BD en la que escribe /client-event (`_get_db()`), no una ruta
    # sacada del entorno: dos caminos a «la» BD pueden no ser la misma.
    try:
        adb = _get_db()._open_conn()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Admin] Escuchar segun el movil: {e}")
        return None
    pulsaciones = 0
    aparatos = set()
    por_desenlace = {}
    ms_acierto = []
    ms_servidor = []
    guardadas = 0
    equivocadas = 0
    enlaces = {}
    pendientes = {}
    pendientes_resueltas_por = {'shazam': 0, 'audd': 0}
    rescatadas_por_tempo = {}
    por_variante = {}
    por_entrada = {}
    shazam_errores = {}
    modo_set = {'sets': 0, 'aparatos': set(), 'minutos': 0.0, 'temas': 0,
                'por_motivo': {}, 'errores': 0}
    senal = {'aciertos': [], 'equivocados': []}
    cancelados = {'n': 0, 'con_sonido': 0, 'sin_sonido': 0, 'sin_dato': 0,
                  'con_aviso': 0}
    ms_cancelado = []
    nuevos = {'pulsaciones': 0, 'aparatos': set(), 'por_desenlace': {}}

    def _senal_de(p):
        """(|skew|, offset, candidatos) de un evento con la senal de
        Shazam, o None."""
        if p.get('resuelto_por') != 'shazam':
            return None
        skew = _num_con_signo(p.get('shazam_skew'))
        if skew is None:
            return None
        cand = _num(p.get('shazam_candidatos'))
        return (abs(skew), _num(p.get('shazam_offset_s')),
                int(cand) if cand is not None else None)

    def _de_variante(p):
        return por_variante.setdefault(_variante_del_evento(p), {
            'pulsaciones': 0, 'por_desenlace': {}, 'ms_acierto': [],
            'guardadas': 0, 'equivocadas': 0})

    def _num(v):
        try:
            n = float(v)
        except (TypeError, ValueError):
            return None
        return n if n >= 0 else None

    try:
        marcas = ",".join("?" for _ in _EVENTOS_ESCUCHAR)
        cur = adb.execute(
            "SELECT device_id, event_name, props FROM events "
            f"WHERE event_name IN ({marcas}) AND day >= date('now', ?)",
            _EVENTOS_ESCUCHAR + (f"-{int(dias)} days",),
        )
        for dev, nombre, props in (tuple(f) for f in cur):
            try:
                p = json.loads(props) if props else {}
            except (TypeError, ValueError):
                p = {}
            if not isinstance(p, dict):
                p = {}
            if nombre == 'listen_result':
                pulsaciones += 1
                if dev:
                    aparatos.add(dev)
                o = str(p.get('outcome') or 'sin_dato')[:32]
                por_desenlace[o] = por_desenlace.get(o, 0) + 1
                pv = _de_variante(p)
                pv['pulsaciones'] += 1
                ent = str(p.get('entrada') or 'sin_dato')[:16]
                por_entrada[ent] = por_entrada.get(ent, 0) + 1
                pv['por_desenlace'][o] = pv['por_desenlace'].get(o, 0) + 1
                if o == 'cancelado':
                    cancelados['n'] += 1
                    son = p.get('sonido')
                    clave = ('con_sonido' if son is True else
                             'sin_sonido' if son is False else 'sin_dato')
                    cancelados[clave] += 1
                    if p.get('aviso_silencio') is True:
                        cancelados['con_aviso'] += 1
                    ms = _num(p.get('ms'))
                    if ms is not None:
                        ms_cancelado.append(ms)
                if p.get('nuevo') is True:
                    nuevos['pulsaciones'] += 1
                    if dev:
                        nuevos['aparatos'].add(dev)
                    nuevos['por_desenlace'][o] = (
                        nuevos['por_desenlace'].get(o, 0) + 1)
                if o == 'found':
                    ms = _num(p.get('ms'))
                    if ms is not None:
                        ms_acierto.append(ms)
                        pv['ms_acierto'].append(ms)
                    if p.get('motor') == 'shazam':
                        quien = ('shazam' if p.get('resuelto_por') == 'shazam'
                                 else 'audd')
                        rp = pv.setdefault('resueltas_por',
                                           {'shazam': 0, 'audd': 0})
                        rp[quien] += 1
                    # Como caso Shazam: se compara con los «No es este».
                    sn = _senal_de(p)
                    if sn:
                        senal['aciertos'].append(sn)
                    # Un acierto de Shazam con el audio a otra velocidad:
                    # sin `ESCUCHAR_SHAZAM_TEMPO` seria un «no lo conoce».
                    t = _num_con_signo(p.get('tempo_pct'))
                    if t:
                        k = f"{t:+g}"
                        rescatadas_por_tempo[k] = (
                            rescatadas_por_tempo.get(k, 0) + 1)
                if p.get('shazam_error'):
                    c = str(p.get('shazam_error'))[:32]
                    shazam_errores[c] = shazam_errores.get(c, 0) + 1
                srv = _num(p.get('ms_servidor'))
                if srv is not None:
                    ms_servidor.append(srv)
            elif nombre == 'listen_saved':
                guardadas += 1
                _de_variante(p)['guardadas'] += 1
            elif nombre == 'listen_wrong':
                equivocadas += 1
                _de_variante(p)['equivocadas'] += 1
                sn = _senal_de(p)
                if sn:
                    senal['equivocados'].append(sn)
            elif nombre == 'listen_link':
                d = str(p.get('destino') or 'sin_dato')[:32]
                enlaces[d] = enlaces.get(d, 0) + 1
            elif nombre == 'listen_set_ended':
                modo_set['sets'] += 1
                if dev:
                    modo_set['aparatos'].add(dev)
                modo_set['minutos'] += _num(p.get('minutos')) or 0
                modo_set['temas'] += int(_num(p.get('temas')) or 0)
                modo_set['errores'] += int(_num(p.get('errores')) or 0)
                m = str(p.get('motivo') or 'sin_dato')[:16]
                modo_set['por_motivo'][m] = modo_set['por_motivo'].get(m, 0) + 1
            else:
                o = str(p.get('outcome') or 'sin_dato')[:32]
                pendientes[o] = pendientes.get(o, 0) + 1
                if o == 'found':
                    quien = ('shazam' if p.get('resuelto_por') == 'shazam'
                             else 'audd')
                    pendientes_resueltas_por[quien] += 1
    except sqlite3.Error as e:
        logger.warning(f"[Admin] Escuchar segun el movil: {e}")
        return None
    finally:
        adb.close()

    def _reparto(valores):
        orden = sorted(valores)
        return {'n': len(orden), 'p50': int(_percentil(orden, 50)),
                'p90': int(_percentil(orden, 90))}

    def _precision(desenlaces, mal):
        bien = desenlaces.get('found', 0)
        return round(1 - min(mal, bien) / bien, 3) if bien else None

    def _resumen_senal(filas):
        skews = sorted(f[0] for f in filas)
        offsets = sorted(f[1] for f in filas if f[1] is not None)
        return {
            'n': len(filas),
            'skew_abs_p50': round(_percentil(skews, 50), 4) if skews else None,
            'skew_abs_p90': round(_percentil(skews, 90), 4) if skews else None,
            'offset_s_p50': (round(_percentil(offsets, 50), 1)
                             if offsets else None),
            'varios_candidatos': sum(1 for f in filas
                                     if f[2] is not None and f[2] > 1),
        }

    return {
        'pulsaciones': pulsaciones,
        'aparatos': len(aparatos),
        'por_desenlace': por_desenlace,
        'ms_acierto': _reparto(ms_acierto),
        'ms_servidor': _reparto(ms_servidor),
        'guardadas': guardadas,
        'equivocadas': equivocadas,
        'precision': _precision(por_desenlace, equivocadas),
        'shazam_senal': {k: _resumen_senal(v) for k, v in senal.items()},
        'cancelados': {**cancelados, 'ms': _reparto(ms_cancelado)},
        'nuevos': {'pulsaciones': nuevos['pulsaciones'],
                   'aparatos': len(nuevos['aparatos']),
                   'por_desenlace': nuevos['por_desenlace']},
        'enlaces': enlaces,
        'pendientes': pendientes,
        'pendientes_resueltas_por': pendientes_resueltas_por,
        'por_entrada': por_entrada,
        'shazam_errores': shazam_errores,
        'rescatadas_por_tempo': rescatadas_por_tempo,
        'modo_set': {
            'sets': modo_set['sets'],
            'aparatos': len(modo_set['aparatos']),
            'minutos': round(modo_set['minutos'], 1),
            'temas': modo_set['temas'],
            'temas_por_hora': (round(modo_set['temas'] * 60
                                     / modo_set['minutos'], 1)
                               if modo_set['minutos'] > 0 else None),
            'por_motivo': modo_set['por_motivo'],
            'errores': modo_set['errores'],
        },
        'por_variante': {
            v: {'pulsaciones': d['pulsaciones'],
                'por_desenlace': d['por_desenlace'],
                'ms_acierto': _reparto(d['ms_acierto']),
                'guardadas': d['guardadas'],
                'equivocadas': d['equivocadas'],
                'precision': _precision(d['por_desenlace'], d['equivocadas']),
                **({'resueltas_por': d['resueltas_por']}
                   if 'resueltas_por' in d else {})}
            for v, d in por_variante.items()},
    }


def _num_con_signo(v):
    """Un numero con signo (el tempo de un rescate), o None."""
    try:
        n = float(v)
    except (TypeError, ValueError):
        return None
    return n if -50 <= n <= 50 else None


def _variante_del_evento(props: dict) -> str:
    """La variante de una pulsacion segun el movil: `{clip_s}s+{envio}`, con
    la misma forma que `audd_call_log.variante`. Lo que falte es lo de
    siempre (12 s y ffmpeg), que es lo que hacia todo movil antes del
    interruptor. Con `motor=shazam`, el prefijo `shazam+` (el clip y el envio
    son los de AudD, que va detras), `+auddNs` si AudD espero N segundos
    (`ESCUCHAR_AUDD_TRAS_S`) y `+tempo` si se probo Shazam a otras
    velocidades (`ESCUCHAR_SHAZAM_TEMPO`). Espejo de `_variante_de_escuchar`
    (main)."""
    try:
        clip = int(float(props.get('clip_s')))
    except (TypeError, ValueError):
        clip = 12
    if not 1 <= clip <= 60:
        clip = 12
    envio = str(props.get('envio') or '').strip().lower()
    if envio not in ('ffmpeg', 'directo'):
        envio = 'ffmpeg'
    base = f"{clip}s+{envio}"
    if props.get('motor') != 'shazam':
        return base
    # AudD esperó más que el clip (`ESCUCHAR_AUDD_TRAS_S`): `+audd15s`.
    try:
        tras = int(float(props.get('audd_tras_s')))
    except (TypeError, ValueError):
        tras = 0
    sufijo = f"+audd{tras}s" if clip < tras <= 60 else ''
    if props.get('shazam_tempo') in (True, 1, '1', 'true'):
        sufijo += '+tempo'
    return f"shazam+{base}{sufijo}"


def _dsp_frente_a_lo_importado():
    try:
        return _get_db().dsp_frente_a_lo_importado(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] DSP frente a lo importado fallo: {e}")
        return None


def _tonalidad_en_sombra():
    try:
        return _get_db().tonalidad_en_sombra()
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] tonalidad en sombra fallo: {e}")
        return None


def _rasgos_por_camino():
    try:
        return _get_db().rasgos_por_camino(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] rasgos por camino fallo: {e}")
        return None


def _puesta_al_dia():
    try:
        return _get_db().resumen_puesta_al_dia(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] puesta al día fallo: {e}")
        return None


def _carpeta_vigilada():
    try:
        return _get_db().resumen_carpeta_vigilada(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] carpeta vigilada fallo: {e}")
        return None


def _primer_minuto():
    try:
        return _get_db().resumen_primer_minuto(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] primer minuto fallo: {e}")
        return None


def _shazam_pasada():
    try:
        return _get_db().resumen_shazam_pasada(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] shazam pasada fallo: {e}")
        return None


def _cues_adoptados():
    try:
        return _get_db().resumen_cues_adoptados(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] cues adoptados fallo: {e}")
        return None


def _desfase_mp3():
    try:
        return _get_db().resumen_desfase_mp3(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] desfase mp3 fallo: {e}")
        return None


def _valoraciones():
    try:
        return _get_db().resumen_valoraciones(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] valoraciones fallo: {e}")
        return None


def _borrados():
    try:
        from sync_endpoints import resumen_de_borrados
        return resumen_de_borrados(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] borrados fallo: {e}")
        return None


def _descargas_web():
    try:
        return _get_db().descargas_web_frente_a_altas(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] descargas web fallo: {e}")
        return None


def _resumen_mezclas():
    try:
        return _get_db().resumen_mezclas(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] mezclas fallo: {e}")
        return None


def _identidad_verificada():
    try:
        return _get_db().resumen_identidad_verificada(30)
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] identidad verificada fallo: {e}")
        return None


def _resumen_lo_importado():
    try:
        return _get_db().resumen_lo_importado()
    except Exception as e:  # noqa: BLE001 - el panel no se cae por esto
        logger.warning(f"[Admin] resumen de lo importado fallo: {e}")
        return None


# ── GET /admin/funnel ──────────────────────────────────────
# Embudo de onboarding/retencion: cuantos DISPOSITIVOS UNICOS llegaron a cada
# paso en los ultimos 30d, para ver DONDE se cae el usuario. Lee la tabla
# `events` (poblada por /client-event). Privacy-first: nunca devuelve props ni ids.
#
# El conteo dedupe por device_id, pero OJO con los eventos ANONIMOS: los de la
# web (`web_visit`, `web_download_click`) se mandan a proposito SIN device_id,
# y `COUNT(DISTINCT device_id)` IGNORA los NULL en SQL -> salian 0 SIEMPRE, por
# muchas visitas que hubiera. Se agrupa por `COALESCE(device_id, 'anon:'||id)`:
# los identificados siguen dedupeando por aparato y cada evento anonimo cuenta
# como uno. Para un evento sin identidad "dispositivos unicos" no esta definido;
# lo unico medible es cuantas veces paso, que es justo lo que la web quiere.

# LOS PASOS DEL EMBUDO viven en `embudo.py` desde el 2026-11-25 (v3): una
# cohorte MADURA (altas de hace 8 a 37 dias, cada paso en los 7 dias
# siguientes), contada por el paso mas lejano al que llego cada aparato y con
# los pasos de SU plataforma. Hasta ese dia estaban aqui, en dos listas de
# eventos sueltos (`_FUNNEL_DEFAULT`, `_FUNNEL_MOBILE`), y cada paso contaba sus
# aparatos por su cuenta: un paso superaba al anterior, el escritorio tenia un
# paso que su app no emitia y el total aplicaba los pasos del escritorio al
# movil. Ver la cabecera de `embudo.py`.


def _grupo_de_la_peticion(platform):
    """(`escritorio`|`movil`|None, plataforma concreta o None)."""
    if not platform:
        return None, None
    p = platform.strip().lower()
    if p in ("mobile", "movil"):
        return "movil", None
    if p in ("desktop", "escritorio"):
        return "escritorio", None
    return embudo.grupo_de(p), p


# Grupos de plataforma: la mayoria de DJs tienen la musica en PC/discos, no en
# el movil -> el embudo de 'desktop' es el que mide valor real. `?platform=`
# acepta un grupo (desktop/mobile) o una plataforma concreta (macos/windows/...).
#
# `macos-mas` y `macos-dmg` van dentro de "desktop" aunque HOY el cliente
# todavia mande `macos` a secas en los eventos. Y no es por si acaso: son DOS
# vocabularios distintos para la misma palabra, en la misma BD.
#
#   tracks.platform  <- cabecera `X-Platform` <- PlatformUtils.platformHeader
#                       -> distingue macos-mas de macos-dmg
#   events.platform  <- cuerpo de /client-event <- EventReporter._platformName
#                       -> dice `macos` para los dos
#
# El dia que el emisor de eventos se alinee con el de tracks —que es lo que
# toca, porque MAS y DMG son justo los dos sitios donde la huella acustica se
# comporta distinto— los usuarios del Mac App Store se caerian FUERA del grupo
# desktop sin un solo error: el embudo de escritorio perderia una plataforma
# entera y pareceria una fuga de producto. Dejarlo preparado cuesta dos lineas.
_PLATFORM_GROUPS = {
    "desktop": ("macos", "macos-mas", "macos-dmg", "windows", "linux"),
    "mobile": ("ios", "android"),
}


def _platform_filter(platform):
    """Devuelve (sql_extra, params) para filtrar events por plataforma. `platform`
    puede ser None (todas), un grupo ('desktop'/'mobile') o un valor concreto."""
    if not platform:
        return "", []
    values = _PLATFORM_GROUPS.get(platform.lower(), (platform.lower(),))
    placeholders = ",".join("?" for _ in values)
    return f" AND LOWER(platform) IN ({placeholders})", list(values)


def _orden_de_version(v):
    """Clave para ordenar versiones. `2.9.9` NO es mayor que `2.9.11`.

    Ordenar estas cadenas como texto es un error silencioso y facil: '2.9.9'
    sale POR ENCIMA de '2.9.11' porque compara caracter a caracter y '9' > '1'.
    O sea que la tabla de adopcion enseñaria como version mas reciente una que
    no lo es, justo en el momento en que se usa para decidir si un fix ha
    llegado. Se parte en enteros.
    """
    partes = []
    for trozo in str(v or '').replace('+', '.').split('.'):
        try:
            partes.append(int(trozo))
        except ValueError:
            partes.append(-1)  # sufijos raros al final, no delante
    return partes


def _reparto_por_version(adb, dias, plat_sql, plat_params):
    """Que version corre CADA dispositivo activo, agregado.

    Por que hace falta: hasta hoy no habia forma de saber si una release
    llegaba a alguien. Lo unico parecido era el `download_count` de GitHub
    Releases, que cuenta descargas (bots y reintentos incluidos) y no dice
    cuanta gente EJECUTA esa version. El 2026-09-12 marcaba 6 descargas del
    zip de Windows de la 2.9.11 en cinco dias, con ~275 escritorios activos, y
    de ahi no se podia concluir nada firme.

    Y la pregunta no es teorica: el snapshot 37 vio 281 tracks entrando sin
    huella acustica desde un motor local de Windows, y las dos causas posibles
    —motor viejo (se cura al actualizar) y motor sin fpcalc (no se cura
    jamas)— se separan sabiendo en que version esta ese parque.

    LA ULTIMA VERSION VISTA, NO LA PRIMERA. `device_first_seen.first_app_version`
    contesta otra pregunta («con que version entro cada uno»), que sirve para
    hablar de altas, no de adopcion. Mezclarlas daria una foto que envejece al
    reves: cuanto mas actualiza la gente, mas viejo pareceria el parque.

    NULL es un valor legitimo y NO se inventa una etiqueta para el: son
    clientes anteriores a que se mandara `app_version`. Van aparte en
    `sin_version` en vez de colarse como una version mas — el mismo criterio
    que `client_platform`, que devuelve None y no un 'unknown' fabricado.
    """
    desde = (datetime.now(timezone.utc) - timedelta(days=dias)).strftime('%Y-%m-%d')
    # La ultima fila de cada dispositivo. El truco de columnas desnudas junto a
    # MAX() esta DEFINIDO en SQLite (devuelve la fila del maximo) y evita una
    # window function, que exige 3.25+.
    sql = (
        "SELECT device_id, app_version, platform, MAX(timestamp) FROM events "
        "WHERE device_id IS NOT NULL AND timestamp >= ?" + plat_sql +
        " GROUP BY device_id"
    )
    por_version = {}
    # Y por PLATAFORMA (`macos-mas`, `macos-dmg`, `windows`…), la de esa
    # misma ultima fila. Lectura 56 (2026-10-13): dos tercios del escritorio
    # seguian en la 2.9.11 dos semanas despues de la 2.10.1, con el appcast
    # sirviendola. Las dos causas piden cosas distintas —el Mac App Store
    # actualiza con la tienda; el DMG y Windows, con Sparkle— y sin partirlo
    # no se sabe cual es.
    por_plataforma = {}
    sin_version = 0
    total = 0
    # Cursor iterado, no fetchall: estos endpoints recorren la tabla entera y
    # un fetchall ya tumbo produccion con un OOM una vez.
    for _dev, ver, plat, _ts in adb.execute(sql, [desde] + list(plat_params)):
        total += 1
        if not ver:
            sin_version += 1
            continue
        por_version[ver] = por_version.get(ver, 0) + 1
        suya = por_plataforma.setdefault(plat or "(sin)", {})
        suya[ver] = suya.get(ver, 0) + 1

    def _ordenar(d):
        return dict(sorted(d.items(), key=lambda kv: _orden_de_version(kv[0]), reverse=True))

    ordenadas = _ordenar(por_version)
    return {
        "devices": total,
        "por_version": ordenadas,
        "por_plataforma": {
            p: _ordenar(v) for p, v in sorted(por_plataforma.items())
        },
        "sin_version": sin_version,
        "nota": (
            "ultima version vista por dispositivo en la ventana. `sin_version` "
            "son clientes que no mandan app_version todavia, no una version."
        ),
    }


@admin_panel_router.get("/funnel")
async def funnel(request: Request, platform: str = None):
    await _verify_admin_secret(request)
    return await _desde_la_foto(request, "funnel", _funnel, platform=platform)


def _funnel(request: Request, platform: str = None):
    analysis_db_path = os.environ.get(
        "DATABASE_PATH",
        os.environ.get("ANALYSIS_DB_PATH", "analysis.db"),
    )
    grupo, plataforma = _grupo_de_la_peticion(platform)
    plat_sql, plat_params = _platform_filter(platform)
    counts = {}
    window = {}
    versions = {}
    vinculacion = None
    puertas = None
    emb = None
    if os.path.exists(analysis_db_path):
        adb = sqlite3.connect(f"file:{analysis_db_path}?mode=ro", uri=True)
        try:
            # ── EL EMBUDO: `embudo.py`, la misma definicion para todos ──
            #
            # Con su propio except: si falla, se queda vacio el embudo y el
            # resto (actividad, versiones, vinculacion) sigue.
            try:
                emb = embudo.calcular(adb)
                if plataforma:
                    emb_vista = embudo.calcular(adb, plataforma=plataforma)
                    emb["vista"] = embudo.vista(emb_vista, grupo)
            except sqlite3.Error as e:  # noqa: BLE001
                logger.warning(f"[Funnel] el embudo no se pudo calcular: {e}")
                emb = None

            # Las cuentas de abajo son las de la COHORTE ABIERTA (altas de los
            # ultimos 30 dias, sin madurar, eventos sin limite): ya no son el
            # embudo. Siguen por la vinculacion y las puertas del movil, que
            # cuentan su propia cohorte en su linea, y por `raw`, que lee
            # algun cliente viejo. Sin aparatos de prueba ni reidentificados.
            marcados = embudo.excluir_marcados(
                embudo._columnas(adb, "device_first_seen"))
            FIRSTS = (
                "WITH firsts AS ("
                " SELECT device_id, first_day AS d0 FROM device_first_seen"
                " WHERE device_id IS NOT NULL" + marcados +
                " UNION"
                " SELECT device_id, MIN(substr(timestamp,1,10)) FROM events"
                " WHERE event_name = 'app_opened' AND device_id IS NOT NULL"
                "   AND device_id NOT IN (SELECT device_id FROM device_first_seen)"
                " GROUP BY device_id"
                ") "
            )
            rows = adb.execute(
                FIRSTS +
                "SELECT e.event_name, COUNT(DISTINCT e.device_id) AS devices "
                "FROM events e "
                "JOIN firsts f ON f.device_id = e.device_id "
                "WHERE f.d0 >= date('now','-30 days')"
                + plat_sql.replace(" AND LOWER(platform)", " AND LOWER(e.platform)") +
                " GROUP BY e.event_name",
                plat_params,
            ).fetchall()
            counts = {r[0]: int(r[1] or 0) for r in rows}

            # La cuenta del mes por evento, sin cohorte: «cuanta gente hizo X
            # este mes». Los eventos ANONIMOS (los de la web, sin device_id)
            # no tienen alta, asi que no estan en ninguna cohorte (ni en el
            # embudo ni en `raw`): se cuentan aqui, en `window_devices`, uno
            # por fila (`COUNT(DISTINCT device_id)` ignora los NULL). La
            # primera lectura que los busco en `raw` dio «79 visitas -> 0».
            wrows = adb.execute(
                "SELECT event_name, "
                "       COUNT(DISTINCT COALESCE(device_id, 'anon:' || id)) AS devices "
                "FROM events WHERE timestamp >= datetime('now','-30 days')"
                + plat_sql +
                " GROUP BY event_name",
                plat_params,
            ).fetchall()
            window = {r[0]: int(r[1] or 0) for r in wrows}

            # Adopcion por version. Su propio except: un agregado que se añade
            # no puede ampliar el radio de lo que se rompe (2026-09-12).
            try:
                versions = _reparto_por_version(adb, 30, plat_sql, plat_params)
            except sqlite3.Error as e:  # noqa: BLE001
                logger.debug(f"[Funnel] reparto por version no disponible: {e}")
                versions = {}

            # La vinculacion del movil, contada donde vive de verdad: sync.db.
            if grupo == "movil":
                try:
                    vinculacion = _vinculacion_segun_sync(
                        adb, FIRSTS, plat_sql, plat_params)
                except sqlite3.Error as e:  # noqa: BLE001
                    logger.debug(f"[Funnel] vinculacion segun sync no disponible: {e}")
                    vinculacion = None
                try:
                    puertas = _puertas_de_vinculacion(
                        adb, FIRSTS, plat_sql, plat_params)
                except sqlite3.Error as e:  # noqa: BLE001
                    logger.debug(f"[Funnel] puertas de vinculacion no disponibles: {e}")
                    puertas = None
        except sqlite3.OperationalError:
            # `events` o `device_first_seen` aun no existen (BD vieja).
            counts = {}
        finally:
            adb.close()

    else:
        # Sin base de datos no hay nadie: el embudo vacio, con sus pasos a 0.
        emb = embudo.vacio()

    # La vista que se pide: un grupo, una plataforma concreta o el total. Si
    # el calculo FALLO (`emb` None), los pasos salen igual, a cero: un paso
    # sin datos no desaparece. El fallo lo dice `embudo: None`.
    bloque = (emb.get("vista") or embudo.vista(emb, grupo)) if emb is not None \
        else embudo.vista(embudo.vacio(), grupo)
    steps = embudo.pasos_para_el_panel(bloque)
    cohort_size = bloque["cohorte"]
    bienvenida = bloque["bienvenida"]

    # La bienvenida medida contra los que LA VIERON, en la misma cohorte que
    # el embudo. Saltar (movil) es una decision; abandonar, una fuga.
    _ob_shown = bienvenida.get("vista", 0)
    _ob_done = bienvenida.get("completada", 0)
    _ob_skip = bienvenida.get("saltada", 0)
    onboarding = {
        "shown": _ob_shown,
        "completed": _ob_done,
        "skipped": _ob_skip,
        "abandoned": max(_ob_shown - _ob_done - _ob_skip, 0),
        "completion_pct": (
            round(100.0 * _ob_done / _ob_shown, 1) if _ob_shown else None
        ),
    }

    return {
        # Dias de ALTAS que entran (la cohorte), no una ventana de eventos.
        "window_days": embudo.VENTANA_DE_ALTAS,
        "platform": platform or "all",
        # Que mide `steps`, dicho en la propia respuesta: la cohorte madura de
        # `embudo.py`, contada por el paso mas lejano al que llego cada aparato.
        "basis": "cohorte_madura",
        "definicion": embudo.DEFINICION,
        "cohort_size": cohort_size,
        "steps": steps,
        "onboarding": onboarding,
        "steps_note": (
            "movil: empezar = escuchar, importar o vincular; valor = "
            "identificar un tema o ver su musica"
            if grupo == "movil" else None
        ),
        # El embudo entero, por plataforma y en total (lo leen `embudo.sh` y
        # el panel de Tecnico). `None` = no se pudo calcular; ausente =
        # servidor anterior al 2026-11-25.
        "embudo": emb,
        # Actividad del mes por evento, sin cohorte. NO es un embudo.
        "window_devices": window,
        "versions": versions,
        "vinculacion_segun_sync": vinculacion,
        "puertas_vinculacion": puertas,
        # Eventos de la cohorte ABIERTA (altas de 30 dias, sin madurar). NO es
        # el embudo: se queda para clientes viejos.
        "raw": counts,
    }


# Que `device_type` es un ordenador se decide en UN sitio (`validation`): una
# lista a mano aqui se dejaria fuera el siguiente valor nuevo, como ya paso con
# `macos-dmg` en /sync/publish.
_TIPOS_ORDENADOR = tuple(sorted(DESKTOP_PLATFORMS))


def _en_lotes(valores, n=500):
    """Trozos de como mucho [n]: SQLite no admite mas de 999 `?` por consulta."""
    valores = list(valores)
    for i in range(0, len(valores), n):
        yield valores[i:i + n]


def _puertas_de_vinculacion(adb, firsts_sql, plat_sql, plat_params) -> dict:
    """Por que puerta llega el movil a vincular, sobre la misma cohorte.

    La hoja de vincular se abre desde TRES sitios que se ofrecen a gente
    distinta —Ajustes, el estado vacio de la biblioteca y, desde el
    2026-09-24, la salida «Tengo mi musica en el ordenador» del onboarding—, y
    `link_sheet_opened` lleva en `props.origen` cual fue. Sin esto, la puerta
    nueva del onboarding se habria puesto a ciegas: no habria forma de saber si
    alguien la usa ni si los que entran por ella acaban vinculando.

      hoja_por_origen        {origen: {abrieron, vincularon}}. `vincularon` es
                             cuantos de los que abrieron por ahi tienen
                             `device_linked` (el evento del que TECLEA el
                             codigo, que en el camino del onboarding es el
                             propio movil). Un aparato que abrio la hoja por
                             dos puertas cuenta en las dos.
      onboarding_por_accion  {accion: aparatos} de `onboarding_completed`
                             (`listen`, `linkComputer`, `importMusic`).

    `sin_dato` = cliente anterior a que el evento llevara la prop. Se vacia
    solo segun actualice el parque; no lo leas como una puerta mas.
    """
    # La MISMA cohorte que el embudo (`embudo.ventana`: altas de hace 8 a 37
    # dias) y lo que hicieron en sus 7 dias siguientes: hasta el 2026-11-25
    # contaba las altas de 0 a 30 dias, otros aparatos que los del embudo.
    desde, hasta = embudo.ventana()
    plat_e = plat_sql.replace(" AND LOWER(platform)", " AND LOWER(e.platform)")
    en_su_semana = (
        " AND substr({t}.timestamp, 1, 10) >= f.d0"
        " AND substr({t}.timestamp, 1, 10) <= date(f.d0, '+{n} days')"
    )
    cohorte = (
        "JOIN firsts f ON f.device_id = e.device_id "
        "WHERE f.d0 >= ? AND f.d0 <= ?" + plat_e
        + en_su_semana.format(t="e", n=embudo.DIAS_PARA_MADURAR)
    )
    params = [desde, hasta] + list(plat_params)
    hoja = {}
    for origen, abrieron, vincularon in adb.execute(
        firsts_sql +
        "SELECT COALESCE(json_extract(e.props, '$.origen'), 'sin_dato') AS o, "
        "       COUNT(DISTINCT e.device_id), "
        "       COUNT(DISTINCT CASE WHEN EXISTS ("
        "           SELECT 1 FROM events l WHERE l.device_id = e.device_id "
        "           AND l.event_name = 'device_linked'"
        + en_su_semana.format(t="l", n=embudo.DIAS_PARA_MADURAR) + ") "
        "         THEN e.device_id END) "
        "FROM events e " + cohorte +
        " AND e.event_name = 'link_sheet_opened' GROUP BY o",
        params,
    ):
        hoja[str(origen)] = {
            "abrieron": int(abrieron or 0),
            "vincularon": int(vincularon or 0),
        }
    onboarding = {
        str(r[0]): int(r[1] or 0)
        for r in adb.execute(
            firsts_sql +
            "SELECT COALESCE(json_extract(e.props, '$.accion'), 'sin_dato') AS a, "
            "       COUNT(DISTINCT e.device_id) "
            "FROM events e " + cohorte +
            " AND e.event_name = 'onboarding_completed' GROUP BY a",
            params,
        )
    }
    return {"hoja_por_origen": hoja, "onboarding_por_accion": onboarding}


def _vinculacion_segun_sync(adb, firsts_sql, plat_sql, plat_params) -> dict:
    """La vinculacion del movil contada en `sync.db`, no en los eventos.

    El paso `device_linked` del embudo sale de un evento del cliente, y ese
    evento solo lo emite el aparato que TECLEA el codigo (`joinWithCode`). Si
    el codigo se genera en el movil y se teclea en el ordenador —la hoja del
    movil ofrece las dos cosas— el evento sale del ordenador y el embudo de
    movil no lo ve nunca. Ademas solo existe desde la 2.9.10 y se pierde si no
    hay red en ese momento. O sea que el 3-4 % que daba ese paso era una cota
    inferior de tamano desconocido: no se podia saber si media la vinculacion
    o la instrumentacion.

    `sync.db` tiene la verdad, venga el codigo de donde venga y la version que
    sea: cada aparato se registra con su propia cuenta, y vincularse lo MUEVE a
    la cuenta del otro. Un movil de la cohorte esta vinculado si su cuenta tiene
    dos o mas aparatos.

    Devuelve, sobre los moviles de la cohorte (mismo filtro que los pasos):

      registrados            tienen fila en `user_devices` (llegaron a sync)
      vinculados             su cuenta tiene >= 2 aparatos
      con_ordenador          ... y al menos uno de ellos es un ordenador
      recibieron_biblioteca  se les ha entregado al menos un analisis subido
                             por OTRO aparato (`device_seen` cruzado con
                             `sync_items.last_device_id`). Lo suyo propio no
                             cuenta: un pull full=true tambien devuelve el eco.
    """
    # La MISMA cohorte que el embudo (altas de hace 8 a 37 dias): asi el
    # numero de los eventos (`embudo.grupos.movil.caminos.device_linked`) y el
    # de sync.db hablan de los mismos aparatos. Hasta el 2026-11-25 eran las
    # altas de 0 a 30 dias.
    desde, hasta = embudo.ventana()
    ids = [r[0] for r in adb.execute(
        firsts_sql +
        "SELECT DISTINCT f.device_id FROM firsts f "
        "WHERE f.d0 >= ? AND f.d0 <= ?" +
        ("" if not plat_sql else
         " AND EXISTS (SELECT 1 FROM events e2 WHERE e2.device_id = f.device_id"
         + plat_sql.replace(" AND LOWER(platform)", " AND LOWER(e2.platform)")
         + ")"),
        [desde, hasta] + list(plat_params),
    ).fetchall()]
    res = {
        "cohorte": len(ids),
        "registrados": 0,
        "vinculados": 0,
        "con_ordenador": 0,
        "recibieron_biblioteca": 0,
    }
    if not ids:
        return res

    sconn = _get_sync_conn()
    try:
        usuario_de = {}
        for lote in _en_lotes(ids):
            ph = ",".join("?" * len(lote))
            for r in sconn.execute(
                f"SELECT device_id, user_id FROM user_devices "
                f"WHERE device_id IN ({ph})", lote,
            ):
                usuario_de[r[0]] = r[1]
        res["registrados"] = len(usuario_de)

        aparatos, ordenadores = {}, {}
        tipos_ph = ",".join("?" * len(_TIPOS_ORDENADOR))
        for lote in _en_lotes(set(usuario_de.values())):
            ph = ",".join("?" * len(lote))
            for r in sconn.execute(
                f"SELECT user_id, COUNT(*), "
                f"       SUM(CASE WHEN LOWER(device_type) IN ({tipos_ph}) "
                f"           THEN 1 ELSE 0 END) "
                f"FROM user_devices WHERE user_id IN ({ph}) GROUP BY user_id",
                list(_TIPOS_ORDENADOR) + lote,
            ):
                aparatos[r[0]] = int(r[1] or 0)
                ordenadores[r[0]] = int(r[2] or 0)

        vinculados = [d for d, u in usuario_de.items() if aparatos.get(u, 0) >= 2]
        res["vinculados"] = len(vinculados)
        res["con_ordenador"] = sum(
            1 for d in vinculados if ordenadores.get(usuario_de[d], 0) >= 1)

        recibieron = set()
        for lote in _en_lotes(vinculados):
            ph = ",".join("?" * len(lote))
            for r in sconn.execute(
                f"SELECT DISTINCT ds.device_id FROM device_seen ds "
                f"JOIN sync_items si ON si.key = ds.item_key "
                f"WHERE ds.device_id IN ({ph}) "
                f"  AND si.data_type IN ('analysis', 'all_analysis') "
                f"  AND si.last_device_id != ds.device_id",
                lote,
            ):
                recibieron.add(r[0])
        res["recibieron_biblioteca"] = len(recibieron)
    finally:
        sconn.close()
    return res


# ── GET /admin/retention ───────────────────────────────────
# Retencion D1/D7/D28 (mismo criterio que App Store) derivada de los eventos
# `app_opened`: de los que abrieron por primera vez el dia D0, cuantos volvieron
# EXACTAMENTE N dias despues. Solo cuentan cohorts con edad suficiente. Es la
# metrica que dice si las mejoras de onboarding hacen que la gente VUELVA.

@admin_panel_router.get("/retention")
async def retention(request: Request):
    await _verify_admin_secret(request)
    return await _desde_la_foto(request, "retention", _retention)


def _retention(request: Request):
    try:
        cohorts = _get_db().get_retention_cohorts()
    except Exception:  # noqa: BLE001 - best-effort, tabla vieja / sin datos
        cohorts = {}
    # `returns`: retencion ROLLING ("volvio ALGUNA vez en los N primeros dias")
    # frente a `cohorts`, que es el criterio App Store ("volvio EXACTAMENTE el
    # dia N"). El estricto sirve para comparar con benchmarks, pero subestima
    # con muestras pequeñas: quien volvio los dias 3, 5 y 9 cuenta como perdido
    # en D7. Se devuelven LOS DOS para no decidir sobre un artefacto de la
    # definicion. Clave nueva -> los clientes viejos la ignoran.
    try:
        returns = _get_db().get_return_rates()
    except Exception:  # noqa: BLE001
        returns = {}
    # `returns_recientes`: la rolling de las cohortes de los ultimos ~3 meses,
    # por plataforma. La de arriba baja sola (los eventos de «volvio» se
    # purgan a los 90 dias y el D0 no): ver `get_return_rates_recientes`.
    # `None` = fallo; ausente = servidor anterior.
    try:
        returns_recientes = _get_db().get_return_rates_recientes()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Retention] returns_recientes no disponible: {e}")
        returns_recientes = None
    # `tool`: metricas de HERRAMIENTA, no de app social. DJ Analyzer se usa a
    # rafagas (importas la biblioteca y no vuelves hasta que compras temas o
    # preparas un bolo); la app sigue instalada. D1/D7 pintan como fracaso ese
    # patron, que es el NORMAL aqui. Ver get_tool_usage_metrics.
    try:
        tool = _get_db().get_tool_usage_metrics()
    except Exception:  # noqa: BLE001
        tool = {}
    # `investment`: cuanta biblioteca tiene cada usuario. En una herramienta el
    # coste de cambio (rehacer 3.000 tracks en otra app) predice la disposicion
    # a pagar MUCHO mejor que la frecuencia de apertura. Es EL numero del
    # paywall, asi que hay que sacarlo de donde esta la verdad.
    #
    # La verdad son las bibliotecas de `sync.db`, no los eventos. La version
    # anterior sumaba los `import_completed` de cada device, y eso fallaba por
    # los dos lados a la vez:
    #
    #   - Por abajo: `events` se purga a los 90 dias. Quien importo sus 5.000
    #     tracks hace cuatro meses contaba CERO. O sea que los usuarios con mas
    #     coste de cambio —los que llevan mas tiempo, los que pagarian— eran
    #     justo los invisibles.
    #   - Por arriba: reimportar la misma carpeta vuelve a disparar el evento y
    #     los numeros se SUMABAN. Cuatro pasadas de 500 tracks daban 2.000.
    #
    # Con los dos sesgos jugando en direcciones opuestas, la mediana no se
    # podia corregir a ojo. Y la mediana era el numero que decidia.
    #
    # UN escaneo de `sync_items` para los dos consumidores: el reparto y el
    # diagnostico de los que se quedan cortos. Ese escaneo recorre la
    # biblioteca entera, asi que hacerlo dos veces por peticion no es una
    # ineficiencia menor — es el camino que ya tumbo produccion con un OOM.
    try:
        _por_device = _tracks_por_device()
    except Exception:  # noqa: BLE001
        _por_device = None
    try:
        investment = _library_investment_real(_por_device)
    except Exception:  # noqa: BLE001
        investment = {}
    # `stalled`: de los que tienen biblioteca pequena, POR QUE se quedaron ahi.
    # Con su propio try/except a proposito. La leccion es de `#87`: un agregado
    # nuevo que comparte el except de otro amplia el radio de lo que se rompe,
    # y aquel dia una excepcion aqui devolvio el embudo ENTERO a ceros.
    try:
        stalled = _por_que_se_quedan_cortos(_por_device)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Retention] diagnostico de cortos no disponible: {e}")
        stalled = {}
    # Y si el aviso para los cortos («Trae tu biblioteca») sirve de algo. Su
    # propio try/except por lo mismo que `stalled`.
    try:
        trae = _trae_tu_biblioteca(_por_device)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Retention] trae_tu_biblioteca no disponible: {e}")
        trae = None
    # El coste de cambio POR CUENTA (2026-11-25): la unidad del paywall.
    # `investment` (por aparato) se queda por la serie de `funnel_data/`.
    try:
        inversion_cuenta = _inversion_por_cuenta()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Retention] inversion por cuenta no disponible: {e}")
        inversion_cuenta = None
    # La cuenta vieja se conserva bajo otro nombre: mide algo distinto y real
    # (actividad de import del trimestre), solo que no es "cuanta biblioteca
    # tiene la gente".
    try:
        imports_90d = _get_db().get_library_investment()
    except Exception:  # noqa: BLE001
        imports_90d = {}
    return {
        "cohorts": cohorts,
        "returns": returns,
        "returns_recientes": returns_recientes,
        "tool": tool,
        "investment": investment,
        # `None` = el calculo fallo; ausente = servidor anterior.
        "investment_por_cuenta": inversion_cuenta,
        "stalled": stalled,
        # `None` = el calculo fallo; ausente = servidor anterior. `embudo.sh`
        # los distingue (ver «el panel no miente» en CLAUDE.md).
        "trae_tu_biblioteca": trae,
        "import_activity_90d": imports_90d,
    }


def _percentil(ordenados, pct):
    """Percentil `pct` de una lista YA ORDENADA, por el metodo del vecino mas
    cercano (sin interpolar).

    Sin interpolacion a proposito: son numeros de tracks de un dispositivo
    real, y un p90 de "312,5 tracks" describe a un usuario que no existe. El
    valor que se devuelve es siempre el de alguien.
    """
    if not ordenados:
        return 0
    k = max(0, min(len(ordenados) - 1,
                   int(round(pct / 100.0 * len(ordenados) + 0.5)) - 1))
    return ordenados[k]


# El recuento por aparato se reusa mientras `sync_items` no cambie (mismas
# filas de análisis y la misma última) y durante como mucho estos segundos:
# el Resumen, el embudo, la retención y «Trae tu biblioteca» lo piden en la
# misma visita al panel, y eran cuatro recorridos de la biblioteca de todos.
_POR_DEVICE_VALE_S = 600
_por_device_guardado: dict = {"clave": None, "cuando": 0.0, "valor": None}
_por_device_cerrojo = threading.Lock()


def _tracks_por_device() -> Dict[str, int]:
    """`{device_id: numero de tracks}` de las bibliotecas de `sync.db`.

    Se saco a funcion propia para que el escaneo de `sync_items` —que recorre
    la biblioteca ENTERA y ya tumbo produccion con un OOM una vez— se haga UNA
    sola vez y lo compartan sus consumidores: el reparto de `investment`, el
    diagnostico de los que se quedan cortos, «Trae tu biblioteca» y la foto
    del Resumen. Desde el 2026-10-25 se recorre APARATO A APARATO (hasta ese
    día guardaba en memoria las filas de todos con su payload antes de
    contar), sin mirar los previews (solo hace falta el número) y se reusa
    mientras `sync_items` no cambie (ver `_POR_DEVICE_VALE_S`).

    **`+data_type`, no `data_type`** (2026-10-29): con las dos columnas en el
    WHERE, SQLite elegía `idx_sync_items_type`, y `data_type = 'analysis'` son
    casi todas las filas: cada aparato recorría el análisis de TODOS, con su
    payload. Mil ochocientos recorridos por llamada: la retención tardó 4.957 s
    en Render y Usuarios 10-15 min. El `+` deja ese índice fuera y entra por
    `idx_sync_items_device`. Vale para toda consulta de un aparato en
    `sync_items` (lo ata `test_el_panel_cuenta_por_aparato.py`).

    Solo salen devices con al menos un track: un device sin biblioteca no es un
    device con biblioteca de tamano cero, es otra cosa.
    """
    conn = _get_sync_conn()
    try:
        # Cuántas filas de análisis hay, la última y cuántas borradas: si no
        # cambian, el recuento tampoco (salvo un blob legacy reescrito, que
        # caduca por tiempo). Las borradas, porque un borrado es un UPDATE
        # (`deleted = 1`) que no mueve ni el número de filas ni la última.
        clave = (_SYNC_DB_PATH,) + tuple(conn.execute(
            "SELECT COUNT(*), MAX(rowid), SUM(deleted) FROM sync_items "
            "WHERE data_type = 'analysis'").fetchone())
        with _por_device_cerrojo:
            g = _por_device_guardado
            if (g["valor"] is not None and g["clave"] == clave
                    and time.monotonic() - g["cuando"] < _POR_DEVICE_VALE_S):
                return dict(g["valor"])
            out = {}
            aparatos = [r[0] for r in conn.execute(
                "SELECT DISTINCT last_device_id FROM sync_items")]
            for dev in aparatos:
                if not dev:
                    continue
                filas = conn.execute(
                    "SELECT item_key, payload FROM sync_items "
                    "WHERE +data_type = 'analysis' AND last_device_id = ? AND deleted = 0", (dev,))
                ids, _prev, sin_id = _count_unique_tracks(
                    filas, check_previews=False)
                n = len(ids) + sin_id
                if n > 0:
                    out[dev] = n
            g.update(clave=clave, cuando=time.monotonic(), valor=out)
            return dict(out)
    finally:
        conn.close()


_por_cuenta_guardado: dict = {"clave": None, "cuando": 0.0, "valor": None}
_por_cuenta_cerrojo = threading.Lock()


def _tracks_por_cuenta() -> Dict[str, dict]:
    """`{cuenta: {"temas": n, "sin_audio": m}}` de las bibliotecas de `sync.db`.

    POR CUENTA, no por aparato (2026-11-25). `_tracks_por_device` cuenta las
    filas cuyo ULTIMO escritor es cada aparato: un DJ con el Mac y el PC parte
    su biblioteca en dos aparatos de media biblioteca, y el movil vinculado
    sale sin biblioteca aunque tenga la misma. Para el coste de cambio —el
    numero del paywall— la unidad es quien pagaria: la cuenta. Un aparato sin
    cuenta (filas de antes de las cuentas) cuenta como la suya propia.

    Sin los BORRADOS (`deleted = 1`): hasta el 2026-11-25 ningun recuento del
    panel los quitaba. `sin_audio` son las fichas de un XML sin su fichero
    (`imp_…`): biblioteca, pero sin nada analizado.

    No lee el payload de las filas incrementales (el `item_key` ES el tema);
    solo el de los blobs de los clientes de antes de la 2.9.3.
    """
    conn = _get_sync_conn()
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(sync_items)")}
        if "user_id" in cols:
            cuenta = ("COALESCE(NULLIF(user_id, ''), "
                      "'aparato:' || last_device_id)")
            sin_colectivo = " AND COALESCE(user_id, '') != '__collective__'"
        else:
            cuenta, sin_colectivo = "'aparato:' || last_device_id", ""
        clave = (_SYNC_DB_PATH,) + tuple(conn.execute(
            "SELECT COUNT(*), MAX(rowid), SUM(deleted) FROM sync_items "
            "WHERE data_type = 'analysis'").fetchone())
        with _por_cuenta_cerrojo:
            g = _por_cuenta_guardado
            if (g["valor"] is not None and g["clave"] == clave
                    and time.monotonic() - g["cuando"] < _POR_DEVICE_VALE_S):
                return dict(g["valor"])
            temas: Dict[str, set] = {}
            for c, ikey in conn.execute(
                    f"SELECT {cuenta}, item_key FROM sync_items "
                    "WHERE data_type = 'analysis' AND deleted = 0 "
                    "AND item_key != 'all_analysis'" + sin_colectivo):
                if ikey:
                    temas.setdefault(c, set()).add(str(ikey))
            for c, raw in conn.execute(
                    f"SELECT {cuenta}, payload FROM sync_items "
                    "WHERE data_type = 'analysis' AND deleted = 0 "
                    "AND item_key = 'all_analysis'" + sin_colectivo):
                for tkey, t in _parse_analysis_payload(raw).items():
                    td = t if isinstance(t, dict) else {}
                    ident = td.get("id") or td.get("fingerprint") or tkey
                    if ident:
                        temas.setdefault(c, set()).add(str(ident))
            out = {
                c: {"temas": len(ids),
                    "sin_audio": sum(1 for i in ids if i.startswith("imp_"))}
                for c, ids in temas.items() if ids
            }
            g.update(clave=clave, cuando=time.monotonic(), valor=out)
            return dict(out)
    finally:
        conn.close()


def _inversion_por_cuenta(por_cuenta: Optional[Dict[str, dict]] = None) -> dict:
    """El coste de cambio POR CUENTA, con el mismo reparto que `investment`.

    `con_audio` es lo mismo sin las fichas sin audio: un DJ que importa su
    Rekordbox entero sin los ficheros tiene 10.000 temas de biblioteca y
    ninguno analizado aqui. Los dos numeros dicen cosas distintas.
    """
    if por_cuenta is None:
        por_cuenta = _tracks_por_cuenta()

    def _reparto(conteos):
        d = dict(_library_investment_real(conteos))
        d["unidad"] = "cuenta"
        d["cuentas_con_biblioteca"] = d.pop("devices_with_library", 0)
        return d

    salida = _reparto({c: v["temas"] for c, v in por_cuenta.items()})
    salida["con_audio"] = _reparto({
        c: v["temas"] - v["sin_audio"] for c, v in por_cuenta.items()
        if v["temas"] - v["sin_audio"] > 0})
    return salida


def _library_investment_real(
    por_device: Optional[Dict[str, int]] = None,
) -> dict:
    """Inversion por usuario contada sobre las bibliotecas de `sync.db`.

    Es la misma fuente y el mismo dedup que usa `/admin/users` para el
    `track_count` de cada device, asi que los dos numeros cuadran.

    `por_device` se puede pasar ya calculado para que el llamante comparta UN
    escaneo de `sync_items` entre este reparto y el diagnostico de los que se
    quedan cortos: ese escaneo recorre la biblioteca entera y ya tumbo
    produccion con un OOM una vez, asi que hacerlo dos veces por peticion no es
    una ineficiencia menor.
    """
    if por_device is None:
        por_device = _tracks_por_device()
    counts = sorted(por_device.values())
    if not counts:
        return {
            'source': 'sync.db',
            'devices_with_library': 0,
            'total_tracks': 0,
            'median_tracks': 0,
            'max_tracks': 0,
            'buckets': {
                'gte_10': 0, 'gte_25': 0, 'gte_50': 0,
                'gte_100': 0, 'gte_200': 0, 'gte_500': 0, 'gte_1000': 0,
            },
            'percentiles': {'p50': 0, 'p75': 0, 'p90': 0, 'p95': 0},
        }
    mid = len(counts) // 2
    median = (counts[mid] if len(counts) % 2
              else (counts[mid - 1] + counts[mid]) / 2.0)
    return {
        # Se dice de donde sale: el denominador de `sync.db` (bibliotecas
        # de usuarios) NO es el mismo universo que el de `analysis.db`
        # (analisis del backend, con borrados y nunca sincronizados
        # dentro). El panel los enseña juntos y eso ya despisto una vez.
        'source': 'sync.db',
        'devices_with_library': len(counts),
        'total_tracks': sum(counts),
        'median_tracks': round(float(median), 1),
        'max_tracks': counts[-1],
        # Los cortes finos (10/25/50/200) NO son adorno: son los unicos
        # con los que se puede ELEGIR donde poner el limite del plan
        # gratuito. Con solo 100/500/1000 y una mediana de 4, entre la
        # mediana y el primer bucket hay un agujero donde vive casi todo
        # el parque, y cualquier limite ahi dentro se elige a ojo.
        # Cuestan cero: `counts` ya esta en memoria y ordenado.
        'buckets': {
            'gte_10': sum(1 for n in counts if n >= 10),
            'gte_25': sum(1 for n in counts if n >= 25),
            'gte_50': sum(1 for n in counts if n >= 50),
            'gte_100': sum(1 for n in counts if n >= 100),
            'gte_200': sum(1 for n in counts if n >= 200),
            'gte_500': sum(1 for n in counts if n >= 500),
            'gte_1000': sum(1 for n in counts if n >= 1000),
        },
        'percentiles': {
            'p50': _percentil(counts, 50),
            'p75': _percentil(counts, 75),
            'p90': _percentil(counts, 90),
            'p95': _percentil(counts, 95),
        },
    }


def _por_que_se_quedan_cortos(
    por_device: Optional[Dict[str, int]] = None,
    umbral: int = 10,
) -> dict:
    """De los dispositivos con biblioteca PEQUENA, por que se quedaron ahi.

    El 2026-09-17 el reparto de `investment` enseno que 217 de 359
    dispositivos con biblioteca tienen menos de 10 tracks — el 60 %. Ese
    numero es EL numero del producto, y hasta ahora era un solo contador para
    tres situaciones que piden arreglos OPUESTOS:

      - **Probo y le valio**: sigue abriendo la app, su import termino bien, y
        simplemente no ha traido su biblioteca de verdad todavia. No hay nada
        roto; falta una razon para volver con la carpeta entera.
      - **Se le atasco el import**: empezo mas imports de los que termino. Si
        eso es un bug, es trabajo de producto AHORA.
      - **No volvio**: instalo, probo y desaparecio. Eso es activacion /
        primera impresion, y no lo arregla tocar el import.

    Con un solo numero, «ampliar el onboarding» parece la respuesta en los tres
    casos y no lo es en ninguno. Es la misma leccion que `failedAudd` y que
    `by_outcome` de la huella: dos causas que piden arreglos opuestos no pueden
    compartir contador.

    **El ORDEN de las comprobaciones manda**, y va de menos a mas concluyente:

      1. `recien_llegado` — alta hace menos de 7 dias. **No esta estancado
         todavia**: tener 3 tracks el primer dia es lo normal. Si no se saca
         primero, cada alta nueva engorda el numero que intentamos bajar.
      2. `import_sin_terminar` — mas `import_started` que `import_completed`.
      3. `no_volvio` — sin ningun evento en los ultimos 30 dias.
      4. `activo_sin_traer_mas` — el resto: sigue vivo y no ha traido mas.

    ⚠️ **`import_sin_terminar` es una COTA SUPERIOR, no una medida de bugs.**
    Abrir el dialogo de import y cancelar dispara `import_started` sin
    `import_completed`, y eso es un usuario cambiando de opinion, no una
    averia. El numero sirve para saber si merece la pena mirar; no para decir
    cuantos imports fallan.

    ⚠️ **`events` se purga a los 90 dias.** Un veterano que importo hace seis
    meses no tiene ni un evento, asi que cae en `no_volvio` aunque siga
    abriendo la app... salvo que la abra, porque entonces tiene eventos
    recientes. El sesgo real es otro: de un veterano activo NO se puede saber
    si su import de hace seis meses termino. Por eso `sin_rastro_de_import`
    se cuenta aparte en vez de repartirse.
    """
    if por_device is None:
        por_device = _tracks_por_device()

    cortos = {d: n for d, n in por_device.items() if n < umbral}
    # Los de biblioteca grande solo se miran para una cosa: si siguen vivos.
    # Sin eso no se sabe cuántos de ellos son parque real, y todas las
    # proporciones de los cortos van sobre un total que podría estar inflado.
    grandes = {d for d, n in por_device.items() if n >= umbral}
    vacio = {
        'umbral': umbral,
        'devices': len(cortos),
        'de_un_total_de': len(por_device),
        'por_causa': {},
        'nota': 'sin datos de eventos',
    }
    if not cortos:
        return vacio

    analysis_db_path = os.environ.get("ANALYSIS_DB_PATH", "analysis.db")
    try:
        adb = sqlite3.connect(f"file:{analysis_db_path}?mode=ro", uri=True)
    except sqlite3.Error as e:  # noqa: BLE001
        logger.debug(f"[Cortos] analysis.db no disponible: {e}")
        return vacio

    try:
        # Agregados por device en UNA pasada, y se guarda solo lo de los que
        # nos interesan: el cursor se itera, nada de `fetchall()`.
        eventos = {}
        ultimo_de_grande = {}
        rows = adb.execute(
            "SELECT device_id,"
            " MAX(substr(timestamp,1,10)) AS ultimo,"
            " SUM(CASE WHEN event_name='import_started' THEN 1 ELSE 0 END),"
            " SUM(CASE WHEN event_name='import_completed' THEN 1 ELSE 0 END)"
            " FROM events WHERE device_id IS NOT NULL GROUP BY device_id"
        )
        for dev, ultimo, ini, fin in rows:
            if dev in cortos:
                eventos[dev] = (ultimo, int(ini or 0), int(fin or 0))
            elif dev in grandes:
                ultimo_de_grande[dev] = ultimo

        altas = {}
        try:
            for dev, primer_dia in adb.execute(
                "SELECT device_id, first_day FROM device_first_seen"
                " WHERE device_id IS NOT NULL"
            ):
                if dev in cortos:
                    altas[dev] = primer_dia
        except sqlite3.Error as e:  # noqa: BLE001  (BD vieja sin la tabla)
            logger.debug(f"[Cortos] device_first_seen no disponible: {e}")
    finally:
        adb.close()

    hoy = datetime.now(timezone.utc).date()
    limite_nuevo = (hoy - timedelta(days=7)).isoformat()
    limite_vivo = (hoy - timedelta(days=30)).isoformat()

    causas = {
        'recien_llegado': 0,
        'import_sin_terminar': 0,
        'no_volvio': 0,
        'activo_sin_traer_mas': 0,
        'sin_rastro_de_import': 0,
    }
    # `ultima_senal`: cuando se le vio por ultima vez a CADA dispositivo corto,
    # este en la causa que este. Va aparte de `por_causa` a proposito, porque
    # contesta una pregunta que `por_causa` NO puede contestar: si la gente se
    # esta yendo AHORA o se fue hace meses.
    #
    # Y hay un motivo por el que no basta con partir `no_volvio`: quien se fue
    # hace cinco dias NO esta en `no_volvio` —tiene un evento dentro de los 30
    # dias— sino en `activo_sin_traer_mas`. O sea que los abandonos recientes
    # estan escondidos justo en el cajon que dice «no hay nada roto». El
    # histograma no depende del corte de 30 dias y por eso si los ve.
    ultima_senal = {
        'hasta_7d': 0, 'de_8_a_30d': 0, 'de_31_a_60d': 0,
        'de_61_a_90d': 0, 'sin_eventos': 0,
    }
    # Y de los que YA no vuelven, cuando se dieron de alta. Una cohorte vieja
    # muriendose es un cementerio heredado; una cohorte de este mes muriendose
    # es una fuga abierta, y son cosas distintas con urgencias distintas.
    idos_por_alta = {
        'alta_ultimos_30d': 0, 'alta_31_a_90d': 0,
        'alta_mas_de_90d': 0, 'sin_fecha_de_alta': 0,
    }

    cortes_senal = [
        (7, 'hasta_7d'), (30, 'de_8_a_30d'),
        (60, 'de_31_a_60d'), (90, 'de_61_a_90d'),
    ]
    limites_senal = [((hoy - timedelta(days=d)).isoformat(), k)
                     for d, k in cortes_senal]
    limite_alta_30 = (hoy - timedelta(days=30)).isoformat()
    limite_alta_90 = (hoy - timedelta(days=90)).isoformat()

    def _cajon_de_senal(ultimo):
        if ultimo is None:
            return 'sin_eventos'
        for limite, clave in limites_senal:
            if ultimo >= limite:
                return clave
        # Mas viejo que 90 dias no deberia existir: `events` se purga ahi. Si
        # aparece, es una fila que la purga no alcanzo.
        return 'sin_eventos'

    # El mismo histograma para los de biblioteca GRANDE (el «hueco conocido»
    # que quedo apuntado el 2026-09-17): cuántos de ellos siguen vivos.
    ultima_senal_grandes = dict.fromkeys(ultima_senal, 0)
    for dev in grandes:
        ultima_senal_grandes[_cajon_de_senal(ultimo_de_grande.get(dev))] += 1

    for dev in cortos:
        alta = altas.get(dev)
        ultimo, ini, fin = eventos.get(dev, (None, 0, 0))

        # Histograma de ultima senal: sobre TODOS los cortos, sin excepciones.
        ultima_senal[_cajon_de_senal(ultimo)] += 1

        if alta and alta >= limite_nuevo:
            causas['recien_llegado'] += 1
            continue
        if ini > fin:
            causas['import_sin_terminar'] += 1
        elif ultimo is None or ultimo < limite_vivo:
            causas['no_volvio'] += 1
            if not alta:
                idos_por_alta['sin_fecha_de_alta'] += 1
            elif alta >= limite_alta_30:
                idos_por_alta['alta_ultimos_30d'] += 1
            elif alta >= limite_alta_90:
                idos_por_alta['alta_31_a_90d'] += 1
            else:
                idos_por_alta['alta_mas_de_90d'] += 1
        elif ini == 0:
            # Sigue vivo pero no hay ni un `import_started` en los 90 dias que
            # sobreviven a la purga: no se puede decir si su import termino.
            # Va aparte en vez de engordar `activo_sin_traer_mas`, que es una
            # afirmacion mas fuerte de lo que este caso sostiene.
            causas['sin_rastro_de_import'] += 1
        else:
            causas['activo_sin_traer_mas'] += 1

    return {
        'umbral': umbral,
        'devices': len(cortos),
        'de_un_total_de': len(por_device),
        'por_causa': causas,
        'ultima_senal': ultima_senal,
        'ultima_senal_grandes': ultima_senal_grandes,
        'idos_por_alta': idos_por_alta,
        'nota': ('import_sin_terminar es COTA SUPERIOR: cancelar el dialogo '
                 'tambien deja un import_started suelto'),
        'nota_senal': ('la purga de events a los 90 dias es el TECHO de lo que '
                       'se puede ver: sin_eventos mezcla purgado con nunca '
                       'reporto, y no se puede fechar'),
    }


_EVENTOS_TRAE = ('bring_library_shown', 'bring_library_cta',
                 'bring_library_dismissed')


def _trae_tu_biblioteca(
    por_device: Optional[Dict[str, int]] = None,
    umbral: int = 10,
) -> dict:
    """«Trae tu biblioteca entera», medido: el aviso a los que se quedan cortos.

    Para el grupo `activo_sin_traer_mas` de `_por_que_se_quedan_cortos` (vivos,
    import OK, menos de `umbral` temas) hay un aviso en la app: el banner de
    escritorio desde la 2.10.0 y la tarjeta de movil desde el 2026-09-29. Sus
    eventos —`bring_library_shown`, `_cta` (con `props.puerta`) y
    `_dismissed`— llevaban una release llegando a `events` y **no los leia
    nadie**: un aviso que no se mide no se puede quitar ni mejorar.

    Por grupo de plataforma (`desktop` / `mobile`, `otra` si no casa):

      vieron        aparatos que lo vieron alguna vez (en la ventana de events)
      pulsaron      aparatos que pulsaron alguna puerta
      por_puerta    {puerta: aparatos}. Escritorio: `carpeta` / `programa`;
                    movil: `vincular` / `anadir`. `sin_dato` = escritorio
                    2.10.0-2.10.1, cuando solo existia la carpeta.
      descartaron   aparatos que le dieron a «no me interesa»
      crecieron     de los que lo vieron, cuantos tienen HOY >= `umbral` temas.
                    El aviso solo sale por debajo, asi que esto es haber
                    traido la biblioteca. Es el numero que dice si sirve.
      crecieron_tras_pulsar   lo mismo, de los que pulsaron
      vincularon_tras_pulsar  de los que pulsaron, cuantos tienen un
                    `device_linked`. En movil es el exito de verdad: vincular
                    no sube sus temas en `sync.db` (los cuenta el aparato que
                    los subio), asi que `crecieron` no lo ve.

    ⚠️ `crecieron` cuenta temas POR APARATO (`_tracks_por_device`, por
    `last_device_id`), igual que el reparto de los cortos. Un movil que
    vincula y recibe 3.000 temas del ordenador sigue siendo «corto» ahi.
    """
    if por_device is None:
        por_device = _tracks_por_device()
    vacio = {'umbral': umbral, 'por_plataforma': {}}

    analysis_db_path = os.environ.get("ANALYSIS_DB_PATH", "analysis.db")
    try:
        adb = sqlite3.connect(f"file:{analysis_db_path}?mode=ro", uri=True)
    except sqlite3.Error as e:  # noqa: BLE001
        logger.debug(f"[TraeTuBiblioteca] analysis.db no disponible: {e}")
        return vacio

    grupo_de = {}
    for grupo, valores in _PLATFORM_GROUPS.items():
        for v in valores:
            grupo_de[v] = grupo

    # device -> {'grupo', 'vio', 'pulso', 'puertas', 'descarto'}
    por_aparato = {}
    try:
        marcas = ",".join("?" for _ in _EVENTOS_TRAE)
        filas = adb.execute(
            "SELECT device_id, LOWER(COALESCE(platform,'')), event_name, "
            "       json_extract(props, '$.puerta') "
            "FROM events WHERE device_id IS NOT NULL "
            f"AND event_name IN ({marcas})",
            _EVENTOS_TRAE,
        )
        for dev, plat, nombre, puerta in filas:
            a = por_aparato.setdefault(dev, {
                'grupo': 'otra', 'vio': False, 'pulso': False,
                'puertas': set(), 'descarto': False,
            })
            a['grupo'] = grupo_de.get(plat, a['grupo'])
            if nombre == 'bring_library_shown':
                a['vio'] = True
            elif nombre == 'bring_library_cta':
                a['pulso'] = True
                a['puertas'].add(str(puerta) if puerta else 'sin_dato')
            else:
                a['descarto'] = True

        vinculados = set()
        pulsadores = [d for d, a in por_aparato.items() if a['pulso']]
        for lote in _en_lotes(pulsadores):
            marcas = ",".join("?" for _ in lote)
            for (dev,) in adb.execute(
                "SELECT DISTINCT device_id FROM events "
                f"WHERE event_name = 'device_linked' AND device_id IN ({marcas})",
                lote,
            ):
                vinculados.add(dev)
    finally:
        adb.close()

    salida = {}
    for dev, a in por_aparato.items():
        g = salida.setdefault(a['grupo'], {
            'vieron': 0, 'pulsaron': 0, 'por_puerta': {}, 'descartaron': 0,
            'crecieron': 0, 'crecieron_tras_pulsar': 0,
            'vincularon_tras_pulsar': 0,
        })
        crecio = por_device.get(dev, 0) >= umbral
        if a['vio']:
            g['vieron'] += 1
            if crecio:
                g['crecieron'] += 1
        if a['pulso']:
            g['pulsaron'] += 1
            for p in a['puertas']:
                g['por_puerta'][p] = g['por_puerta'].get(p, 0) + 1
            if crecio:
                g['crecieron_tras_pulsar'] += 1
            if dev in vinculados:
                g['vincularon_tras_pulsar'] += 1
        if a['descarto']:
            g['descartaron'] += 1

    return {
        'umbral': umbral,
        'por_plataforma': salida,
        'nota': ('crecieron cuenta temas por APARATO: un movil que vincula no '
                 'crece aqui, por eso esta vincularon_tras_pulsar'),
    }


# ── GET /admin/activity ────────────────────────────────────
# Feed cronologico de actividad reciente (analisis + AudD + errores) para ver
# "que esta pasando ahora" desde el panel SIN abrir los logs de Render. Solo
# LECTURA sobre tablas que ya existen (tracks.analyzed_at, audd_call_log,
# analysis_errors) -> cero coste en el hot-path, sin tablas nuevas.
#
# Privacy: el owner es el unico con el ADMIN_TOKEN. A diferencia del resto del
# panel (que oculta artist/title), este feed SI muestra artist/title del
# analisis: es justo la info operativa que el owner ya ve en los logs de Render
# y que este endpoint reemplaza. Los errores siguen anonimizados (el filename
# va hasheado en analysis_errors y aqui ni se devuelve).

@admin_panel_router.get("/activity")
async def activity(request: Request):
    await _verify_admin_secret(request)
    return await _en_un_hilo(_activity, request=request)


def _activity(request: Request):
    import time as _time
    from datetime import datetime

    try:
        limit = max(1, min(200, int(request.query_params.get("limit", "60"))))
    except (TypeError, ValueError):
        limit = 60

    analysis_db_path = os.environ.get(
        "DATABASE_PATH",
        os.environ.get("ANALYSIS_DB_PATH", "analysis.db"),
    )
    now_ts = _time.time()
    _EPOCH = datetime(1970, 1, 1)

    def _iso_to_epoch(s):
        """'YYYY-MM-DDTHH:MM:SS[.ffffff]' o 'YYYY-MM-DD HH:MM:SS' tratado como
        UTC naive -> epoch float. None si no parsea. (Render corre en UTC, asi
        que datetime.now() alli ya es UTC: el delta con now_ts es correcto.)"""
        if not s:
            return None
        try:
            txt = str(s).strip().replace("T", " ")[:19]
            return (datetime.strptime(txt, "%Y-%m-%d %H:%M:%S") - _EPOCH).total_seconds()
        except (ValueError, TypeError):
            return None

    events = []
    pulse = {
        "analyses_10m": 0, "analyses_1h": 0,
        "audd_10m": 0, "audd_1h": 0,
        "errors_10m": 0, "errors_1h": 0,
        "last_analysis_epoch": None,
    }

    if os.path.exists(analysis_db_path):
        adb = sqlite3.connect(f"file:{analysis_db_path}?mode=ro", uri=True)
        adb.row_factory = sqlite3.Row
        try:
            cut10_iso = datetime.utcfromtimestamp(now_ts - 600).isoformat()
            cut60_iso = datetime.utcfromtimestamp(now_ts - 3600).isoformat()
            cut10_sql = datetime.utcfromtimestamp(now_ts - 600).strftime("%Y-%m-%d %H:%M:%S")
            cut60_sql = datetime.utcfromtimestamp(now_ts - 3600).strftime("%Y-%m-%d %H:%M:%S")

            # --- Analisis recientes (tracks.analyzed_at, ISO TEXT) ---
            try:
                for r in adb.execute(
                    "SELECT analyzed_at, artist, title, bpm, genre, engine_source "
                    "FROM tracks WHERE analyzed_at IS NOT NULL "
                    "ORDER BY analyzed_at DESC LIMIT ?", (limit,)
                ).fetchall():
                    ep = _iso_to_epoch(r["analyzed_at"])
                    if ep is None:
                        continue
                    bpm = float(r["bpm"]) if r["bpm"] is not None else 0.0
                    events.append({
                        "kind": "analysis",
                        "ts_epoch": ep,
                        "ok": bpm > 0,  # bpm=0 = fallback "pendiente/fallido"
                        "title": (r["title"] or r["artist"] or "—"),
                        "artist": r["artist"] or "",
                        "bpm": round(bpm, 1) if bpm > 0 else None,
                        "genre": r["genre"] or "",
                        "engine": r["engine_source"] or "",
                    })
                pulse["analyses_10m"] = adb.execute(
                    "SELECT COUNT(*) FROM tracks WHERE analyzed_at >= ?", (cut10_iso,)
                ).fetchone()[0]
                pulse["analyses_1h"] = adb.execute(
                    "SELECT COUNT(*) FROM tracks WHERE analyzed_at >= ?", (cut60_iso,)
                ).fetchone()[0]
                pulse["last_analysis_epoch"] = _iso_to_epoch(
                    adb.execute("SELECT MAX(analyzed_at) FROM tracks").fetchone()[0]
                )
            except sqlite3.OperationalError:
                pass

            # --- AudD recientes (audd_call_log.called_at, epoch REAL) ---
            try:
                for r in adb.execute(
                    "SELECT called_at, artist, title, success FROM audd_call_log "
                    "ORDER BY called_at DESC LIMIT ?", (limit,)
                ).fetchall():
                    if r["called_at"] is None:
                        continue
                    events.append({
                        "kind": "audd",
                        "ts_epoch": float(r["called_at"]),
                        "ok": bool(r["success"]),
                        "title": (r["title"] or r["artist"] or "?"),
                        "artist": r["artist"] or "",
                    })
                pulse["audd_10m"] = adb.execute(
                    "SELECT COUNT(*) FROM audd_call_log WHERE called_at >= ?", (now_ts - 600,)
                ).fetchone()[0]
                pulse["audd_1h"] = adb.execute(
                    "SELECT COUNT(*) FROM audd_call_log WHERE called_at >= ?", (now_ts - 3600,)
                ).fetchone()[0]
            except sqlite3.OperationalError:
                pass

            # --- Errores recientes (analysis_errors.timestamp 'YYYY-MM-DD HH:MM:SS') ---
            try:
                for r in adb.execute(
                    "SELECT timestamp, error_class, msg_short, endpoint "
                    "FROM analysis_errors ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall():
                    ep = _iso_to_epoch(r["timestamp"])
                    if ep is None:
                        continue
                    events.append({
                        "kind": "error",
                        "ts_epoch": ep,
                        "ok": False,
                        "title": r["error_class"] or "Error",
                        "msg": r["msg_short"] or "",
                        "endpoint": r["endpoint"] or "",
                    })
                pulse["errors_10m"] = adb.execute(
                    "SELECT COUNT(*) FROM analysis_errors WHERE timestamp >= ?", (cut10_sql,)
                ).fetchone()[0]
                pulse["errors_1h"] = adb.execute(
                    "SELECT COUNT(*) FROM analysis_errors WHERE timestamp >= ?", (cut60_sql,)
                ).fetchone()[0]
            except sqlite3.OperationalError:
                pass
        finally:
            adb.close()

    # Merge + orden cronologico descendente, recorte al limite global.
    events.sort(key=lambda e: e["ts_epoch"], reverse=True)
    events = events[:limit]

    return {
        "server_now_epoch": now_ts,
        "pulse": pulse,
        "events": events,
    }


# ── GET /admin/disk-usage ──────────────────────────────────
# Breakdown del disco persistente /data/ en Render: tamano de cada BD,
# count y tamano de previews/, count y tamano de artwork_cache/, total
# usado vs libre. Util para diagnosticar uso de HDD persistente sin SSH.

def _du_path(path: str) -> dict:
    """Devuelve {'bytes': total_size, 'files': file_count} para un path
    (archivo o directorio). Si no existe, ceros."""
    if not os.path.exists(path):
        return {'bytes': 0, 'files': 0, 'exists': False}
    if os.path.isfile(path):
        return {'bytes': os.path.getsize(path), 'files': 1, 'exists': True}
    total_bytes = 0
    total_files = 0
    try:
        for root, _dirs, files in os.walk(path):
            for f in files:
                fp = os.path.join(root, f)
                try:
                    total_bytes += os.path.getsize(fp)
                    total_files += 1
                except OSError:
                    pass
    except OSError:
        pass
    return {'bytes': total_bytes, 'files': total_files, 'exists': True}


def _fmt_mb(b: int) -> float:
    return round(b / (1024 * 1024), 1)


@admin_panel_router.get("/disk-usage")
async def disk_usage(request: Request):
    """Reporta uso del disco persistente /data/ con breakdown por
    subdirectorio. Privacy-first: solo tamanos y conteos, jamas nombres
    de archivos o contenido. Util para diagnosticar:
    - Si artwork_cache esta vacio (problema de upload) o lleno.
    - Si los previews crecen segun esperado.
    - Cuanto pesan las dos SQLite (analysis.db, sync.db).
    - Espacio libre restante del disco persistente.
    """
    await _verify_admin_secret(request)

    # Paths principales. Usar los mismos que la app: importados de config.
    analysis_db_path = os.environ.get(
        'DATABASE_PATH',
        os.environ.get('ANALYSIS_DB_PATH', '/data/analysis.db'),
    )
    sync_db_path = _SYNC_DB_PATH

    breakdown = {
        'analysis_db': _du_path(analysis_db_path),
        'sync_db': _du_path(sync_db_path),
        'previews': _du_path(_PREVIEWS_DIR),
        'artwork_cache': _du_path(_ARTWORK_CACHE_DIR),
    }

    # Listar contenido top-level de /data/ para detectar archivos huerfanos
    # (logs, .tmp, backups inesperados). Solo nombres y tamanos.
    data_root_contents = []
    data_root = '/data'
    if os.path.isdir(data_root):
        try:
            for entry in sorted(os.listdir(data_root)):
                full = os.path.join(data_root, entry)
                if os.path.isdir(full):
                    info = _du_path(full)
                    data_root_contents.append({
                        'name': entry + '/',
                        'kind': 'dir',
                        'mb': _fmt_mb(info['bytes']),
                        'files': info['files'],
                    })
                else:
                    try:
                        sz = os.path.getsize(full)
                    except OSError:
                        sz = 0
                    data_root_contents.append({
                        'name': entry,
                        'kind': 'file',
                        'mb': _fmt_mb(sz),
                        'files': 1,
                    })
        except OSError:
            pass

    # Disco completo del FS donde vive /data/
    free_mb = 0
    total_mb = 0
    used_mb = 0
    try:
        import shutil as _sh
        du = _sh.disk_usage('/data' if os.path.isdir('/data') else '/')
        total_mb = _fmt_mb(du.total)
        used_mb = _fmt_mb(du.used)
        free_mb = _fmt_mb(du.free)
    except OSError:
        pass

    return {
        'totals': {
            'disk_total_mb': total_mb,
            'disk_used_mb': used_mb,
            'disk_free_mb': free_mb,
            'used_pct': round(used_mb / total_mb * 100, 1) if total_mb else None,
        },
        'breakdown': {
            'analysis_db_mb': _fmt_mb(breakdown['analysis_db']['bytes']),
            'sync_db_mb': _fmt_mb(breakdown['sync_db']['bytes']),
            'previews': {
                'mb': _fmt_mb(breakdown['previews']['bytes']),
                'files': breakdown['previews']['files'],
                'avg_kb': round(
                    breakdown['previews']['bytes'] / breakdown['previews']['files'] / 1024, 1
                ) if breakdown['previews']['files'] else None,
                'path': _PREVIEWS_DIR,
            },
            'artwork_cache': {
                'mb': _fmt_mb(breakdown['artwork_cache']['bytes']),
                'files': breakdown['artwork_cache']['files'],
                'avg_kb': round(
                    breakdown['artwork_cache']['bytes'] / breakdown['artwork_cache']['files'] / 1024, 1
                ) if breakdown['artwork_cache']['files'] else None,
                'path': _ARTWORK_CACHE_DIR,
            },
        },
        # data_root_contents: lista top-level de /data/ para detectar
        # cualquier cosa fuera de los 4 esperados (analysis.db, sync.db,
        # previews/, artwork_cache/). Si aparecen .log, .tmp, backups o
        # algo raro -> alerta.
        'data_root_contents': data_root_contents,
    }


# ── EL RESUMEN Y EL CATÁLOGO (2026-10-24) ──────────────────────
# Owner: «el panel admin es un caos». El Resumen contesta «¿vamos bien?» con
# ~16 números calculados UNA vez al día (`resumen_diario.py`); el catálogo es
# la biblioteca de DJ Analyzer, la memoria colectiva entera, sin dueño
# (`catalogo.py`). Ver CLAUDE.md → «Admin y datos».

def _ruta_analysis_db() -> str:
    """La de la base que usa el servidor (`main.db`), no la variable de
    entorno: son la misma en Render, y si algún día no lo fueran, el Resumen y
    el catálogo tienen que leer la base de verdad."""
    try:
        return _get_db().db_path
    except Exception:  # noqa: BLE001 - sin `main` montado (scripts sueltos)
        return os.environ.get(
            "DATABASE_PATH", os.environ.get("ANALYSIS_DB_PATH", "analysis.db"))


def _conn_analysis(solo_lectura: bool = False) -> sqlite3.Connection:
    ruta = _ruta_analysis_db()
    if solo_lectura:
        conn = sqlite3.connect(f"file:{ruta}?mode=ro", uri=True,
                               check_same_thread=False, timeout=30.0)
    else:
        conn = sqlite3.connect(ruta, check_same_thread=False, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def _uso_del_resumen() -> dict:
    tool = _get_db().get_tool_usage_metrics() or {}
    return {"activos_30d": tool.get("active_last_30d")}


def _vuelven_del_resumen() -> dict:
    """La vuelta en 7 dias de las cohortes RECIENTES, por plataforma.

    Hasta el 2026-11-25 eran `d7_rolling_pct` y `volvio_alguna_vez_pct`, de
    toda la historia: bajaban solos (la purga de `events` se lleva el «volvio»
    de los veteranos y no su alta). Claves nuevas a proposito: con la misma
    clave, la flecha contra la foto de ayer habria enseñado un cambio que no
    es del producto."""
    rec = _get_db().get_return_rates_recientes() or {}
    grupos = rec.get("por_grupo") or {}
    return {
        "d7_escritorio_pct": ((grupos.get("escritorio") or {}).get("d7") or {}).get("rate"),
        "d7_movil_pct": ((grupos.get("movil") or {}).get("d7") or {}).get("rate"),
    }


def _embudo_del_resumen() -> dict:
    """Cuantas altas llegan a lo que vale la app (`embudo.py`, el paso
    `valor`): ver su musica en el escritorio; identificar un tema o ver su
    musica en el movil."""
    conn = _conn_analysis(solo_lectura=True)
    try:
        emb = embudo.calcular(conn)
    finally:
        conn.close()

    def _valor(g):
        pasos = (emb["grupos"].get(g) or {}).get("pasos") or []
        return next((p["pct"] for p in pasos if p["paso"] == "valor"), None)

    return {"valor_escritorio_pct": _valor("escritorio"),
            "valor_movil_pct": _valor("movil")}


def _activos_y_altas_del_resumen() -> dict:
    ahora = datetime.now(timezone.utc)
    hace_7 = (ahora - timedelta(days=7)).strftime("%Y-%m-%d")
    hace_30 = (ahora - timedelta(days=30)).strftime("%Y-%m-%d")
    conn = _conn_analysis(solo_lectura=True)
    try:
        activos_7d = conn.execute(
            "SELECT COUNT(DISTINCT device_id) FROM events "
            "WHERE device_id IS NOT NULL AND timestamp >= ?", (hace_7,)).fetchone()[0]
        # Altas de verdad: sin aparatos de prueba ni reidentificados.
        altas = conn.execute(
            "SELECT COUNT(*) FROM device_first_seen WHERE first_day >= ?"
            + embudo.excluir_marcados(
                embudo._columnas(conn, "device_first_seen")),
            (hace_30,)).fetchone()[0]
    finally:
        conn.close()
    return {"activos_7d": activos_7d, "altas_30d": altas}


def _biblioteca_del_resumen() -> dict:
    """El coste de cambio POR CUENTA y sin borrados (2026-11-25). Hasta ese
    dia, `con_biblioteca`/`mediana_temas`/`gte_500`, por aparato y con los
    temas borrados dentro; claves nuevas para no comparar con aquello."""
    inv = _inversion_por_cuenta() or {}
    return {
        "cuentas_con_biblioteca": inv.get("cuentas_con_biblioteca"),
        "mediana_temas_cuenta": inv.get("median_tracks"),
        "cuentas_gte_500": (inv.get("buckets") or {}).get("gte_500"),
    }


def _huella_del_resumen() -> dict:
    return {"cobertura_huella_pct": (_get_db().acoustic_coverage() or {}).get("chromaprint_pct")}


def _audd_del_resumen() -> dict:
    desde = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    conn = _conn_analysis(solo_lectura=True)
    try:
        # El marcador de una pulsación de Escuchar no es una llamada a AudD
        # (el mismo filtro que `/admin/telemetry`).
        render = conn.execute(
            "SELECT COUNT(*) FROM audd_call_log WHERE called_at >= ? "
            "AND (source IS NULL OR source != 'recognize_session')",
            (desde,)).fetchone()[0]
    finally:
        conn.close()
    motor = _resumen_audd_motor_local()
    return {
        "audd_30d_render": render,
        "audd_30d_motor_local": (motor or {}).get("total") if motor is not None else None,
    }


def _errores_del_resumen() -> dict:
    return {"errores_sin_resolver": _get_db().count_errors(resolved=False)}


def _versiones_del_resumen() -> dict:
    import main
    version = getattr(main, "API_VERSION", None)
    conn = _conn_analysis(solo_lectura=True)
    try:
        out = {"version_actual": version}
        for grupo, clave in (("desktop", "adopcion_escritorio_pct"),
                             ("mobile", "adopcion_movil_pct")):
            plat_sql, plat_params = _platform_filter(grupo)
            reparto = _reparto_por_version(conn, 30, plat_sql, plat_params)
            out[clave] = resumen_diario.adopcion_pct(
                reparto.get("por_version") or {}, version)
    finally:
        conn.close()
    return out


def _medidas_del_resumen():
    return {
        "uso": _uso_del_resumen,
        "vuelven": _vuelven_del_resumen,
        "embudo": _embudo_del_resumen,
        "activos_y_altas": _activos_y_altas_del_resumen,
        "biblioteca": _biblioteca_del_resumen,
        "huella": _huella_del_resumen,
        "audd": _audd_del_resumen,
        "errores": _errores_del_resumen,
        "versiones": _versiones_del_resumen,
    }


_resumen_cerrojo = threading.Lock()
_resumen_en_marcha = False


def _hacer_foto_de_hoy() -> dict:
    t0 = time.monotonic()
    datos = resumen_diario.calcular(_medidas_del_resumen())
    segundos = round(time.monotonic() - t0, 2)
    dia = resumen_diario.hoy()
    conn = _conn_analysis()
    try:
        resumen_diario.guardar(conn, dia, datos, segundos)
    finally:
        conn.close()
    fallos = datos.get("_fallos") or []
    logger.info(f"[Resumen] foto del {dia}: {segundos} s, {len(fallos)} fallos"
                + (f" ({'; '.join(fallos)})" if fallos else ""))
    return datos


def _foto_en_segundo_plano() -> bool:
    """Pide la foto de hoy en un hilo. False si ya había una en marcha."""
    global _resumen_en_marcha
    with _resumen_cerrojo:
        if _resumen_en_marcha:
            return False
        _resumen_en_marcha = True

    def correr():
        global _resumen_en_marcha
        try:
            # Con el mismo cerrojo que las rutas pesadas: la foto recorre la
            # biblioteca de todos, igual que /users o el embudo.
            _de_uno_en_uno(_hacer_foto_de_hoy)
        except Exception as e:  # noqa: BLE001 - el panel sigue con la de ayer
            logger.warning(f"[Resumen] la foto de hoy falló: {e}")
        finally:
            with _resumen_cerrojo:
                _resumen_en_marcha = False

    threading.Thread(target=correr, daemon=True, name="resumen-admin").start()
    return True


def _leer_fotos(n: int = 14):
    conn = _conn_analysis()
    try:
        return resumen_diario.ultimas(conn, n)
    finally:
        conn.close()


def _respuesta_del_resumen(fotos, calculando: bool) -> dict:
    return {
        "hoy": fotos[0] if fotos else None,
        "anterior": fotos[1] if len(fotos) > 1 else None,
        "serie": fotos,
        "calculando": calculando,
        "metricas": list(resumen_diario.METRICAS),
    }


@admin_panel_router.get("/resumen")
async def resumen(request: Request):
    """La foto de hoy y las anteriores, leídas de la tabla (milisegundos). Si
    falta la de hoy se calcula en segundo plano, y mientras tanto sale la
    última que haya con `calculando: true`."""
    await _verify_admin_secret(request)
    fotos = await run_in_threadpool(_leer_fotos)
    calculando = _resumen_en_marcha
    if not fotos or fotos[0]["dia"] != resumen_diario.hoy():
        calculando = _foto_en_segundo_plano() or _resumen_en_marcha
    return _respuesta_del_resumen(fotos, calculando)


@admin_panel_router.post("/resumen/recalcular")
async def resumen_recalcular(request: Request):
    """Rehace la foto de hoy y espera a que termine (unos segundos)."""
    await _verify_admin_secret(request)
    await _pesado(_hacer_foto_de_hoy)
    fotos = await run_in_threadpool(_leer_fotos)
    return _respuesta_del_resumen(fotos, False)


@admin_panel_router.get("/limpieza")
async def limpieza_diagnostico(request: Request):
    """La BASURA de la base de datos y del disco, contada y con ejemplos
    (`limpieza.py`). Solo LEE: el borrado se decide con estos números delante
    (owner, 2026-11-19). Recorre `tracks` entera y las carpetas de previews y
    portadas: va de uno en uno con lo pesado del panel. Lo lanza
    `scripts/limpieza.sh` del cliente."""
    await _verify_admin_secret(request)

    def mirar():
        conn = _conn_analysis(solo_lectura=True)
        try:
            return limpieza.diagnostico(
                conn, _PREVIEWS_DIR, _ARTWORK_CACHE_DIR,
                database_path=_ruta_analysis_db())
        finally:
            conn.close()

    return await _pesado(mirar)


_reduccion_de_portadas = None


def _la_reduccion():
    global _reduccion_de_portadas
    if _reduccion_de_portadas is None:
        _reduccion_de_portadas = portadas.Reduccion(_ARTWORK_CACHE_DIR)
    return _reduccion_de_portadas


@admin_panel_router.get("/limpieza/portadas/medir")
async def portadas_medir(request: Request,
                         muestra: int = Query(400, ge=10, le=3000)):
    """Cuánto ocuparían las portadas reducidas (`portadas.py`): reduce en
    memoria una muestra al azar y lo extrapola. No escribe nada."""
    await _verify_admin_secret(request)
    return await _pesado(portadas.medir, _ARTWORK_CACHE_DIR, muestra)


@admin_panel_router.post("/limpieza/portadas/reducir")
async def portadas_reducir(request: Request, confirmar: str = Query("")):
    """Lanza (o para, con `confirmar=PARAR`) la pasada que reduce las
    portadas que ya hay. Va en su propio hilo, una a una y con pausas; se
    sigue con `GET /admin/limpieza/portadas/estado`."""
    await _verify_admin_secret(request)
    r = _la_reduccion()
    if confirmar == "PARAR":
        r.parar()
        return {"parando": True, "estado": r.estado}
    if confirmar != "REDUCIR":
        raise HTTPException(400, "Falta confirmar=REDUCIR")
    return {"empezada": r.empezar(), "estado": r.estado}


@admin_panel_router.get("/limpieza/portadas/estado")
async def portadas_estado(request: Request):
    await _verify_admin_secret(request)
    r = _la_reduccion()
    return {"en_marcha": r.en_marcha(), "estado": r.estado}


@admin_panel_router.get("/limpieza/huellas")
async def huellas_plan(request: Request):
    """Las huellas compartidas por temas distintos y cómo se separarían
    (`limpieza.plan_de_separacion`). Solo lee."""
    await _verify_admin_secret(request)

    def mirar():
        conn = _conn_analysis(solo_lectura=True)
        try:
            plan = limpieza.plan_de_separacion(conn)
            plan.pop('_cambios', None)
            return plan
        finally:
            conn.close()

    return await _pesado(mirar)


@admin_panel_router.post("/limpieza/huellas")
async def huellas_separar(request: Request, confirmar: str = Query("")):
    """Separa esas huellas (`limpieza.separar`): cambia el `acoustic_id` de
    los temas que no se llaman como el grupo. No borra nada."""
    await _verify_admin_secret(request)
    if confirmar != "SEPARAR":
        raise HTTPException(400, "Falta confirmar=SEPARAR")

    def hacer():
        conn = _conn_analysis()
        try:
            return limpieza.separar(conn)
        finally:
            conn.close()

    return await _pesado(hacer)


@admin_panel_router.get("/limpieza/borrar")
async def limpieza_plan_de_borrado(request: Request):
    """Lo que se borraría (`limpieza.plan_de_borrado`). Solo lee."""
    await _verify_admin_secret(request)

    def mirar():
        conn = _conn_analysis(solo_lectura=True)
        try:
            plan = limpieza.plan_de_borrado(
                conn, _PREVIEWS_DIR, _ARTWORK_CACHE_DIR)
            plan.pop('_ids', None)
            plan.pop('_ficheros', None)
            return plan
        finally:
            conn.close()

    return await _pesado(mirar)


@admin_panel_router.post("/limpieza/borrar")
async def limpieza_borrar(request: Request, confirmar: str = Query("")):
    """Borra la fila sin datos, las sesiones subidas pista a pista y los
    ficheros vacíos (`limpieza.borrar`)."""
    await _verify_admin_secret(request)
    if confirmar != "BORRAR":
        raise HTTPException(400, "Falta confirmar=BORRAR")

    def hacer():
        conn = _conn_analysis()
        try:
            return limpieza.borrar(conn, _PREVIEWS_DIR, _ARTWORK_CACHE_DIR)
        finally:
            conn.close()

    return await _pesado(hacer)


@admin_panel_router.get("/catalogo")
async def catalogo_de_todo(
    request: Request,
    q: str = Query("", max_length=100),
    orden: str = Query("fecha", pattern="^(fecha|djs|titulo|artista|genero|bpm|tonalidad|energia|tipo|duracion|anio)$"),
    dir: str = Query("desc", pattern="^(asc|desc)$"),
    # Las columnas que desempatan, en orden: «genero:asc,tonalidad:desc».
    luego: str = Query("", max_length=200, pattern=r"^[a-z:,]*$"),
    # La foto del orden de la primera página (`catalogo.py`).
    foto: Optional[str] = Query(None, max_length=40, pattern="^[0-9a-f]*$"),
    genero: Optional[str] = Query(None, max_length=60),
    bpm_min: Optional[float] = Query(None, ge=0, le=400),
    bpm_max: Optional[float] = Query(None, ge=0, le=400),
    camelot: Optional[str] = Query(None, max_length=3),
    energia_min: Optional[int] = Query(None, ge=0, le=10),
    energia_max: Optional[int] = Query(None, ge=0, le=10),
    tipo: Optional[str] = Query(None, max_length=20),
    plataforma: Optional[str] = Query(None, max_length=20),
    motor: Optional[str] = Query(None, pattern="^(render|local_engine|sin_sellar)$"),
    huella: Optional[str] = Query(None, pattern="^(con|sin)$"),
    isrc: Optional[str] = Query(None, pattern="^(con|sin)$"),
    desde: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    hasta: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    cluster: Optional[str] = Query(None, max_length=80),
    pagina: int = Query(0, ge=0, le=100000),
    por_pagina: int = Query(catalogo.POR_PAGINA, ge=1, le=catalogo.MAX_POR_PAGINA),
):
    """Una página de la biblioteca de DJ Analyzer (la memoria colectiva):
    sin nombre de fichero ni aparato. Ver `catalogo.py`."""
    await _verify_admin_secret(request)
    base_url = os.environ.get("BASE_URL", "").rstrip("/")

    def leer():
        conn = _conn_analysis(solo_lectura=True)
        try:
            return catalogo.pagina_del_catalogo(
                conn, q=q, orden=orden, genero=genero, bpm_min=bpm_min,
                bpm_max=bpm_max, camelot=camelot, energia_min=energia_min,
                energia_max=energia_max, tipo=tipo, plataforma=plataforma,
                motor=motor, huella=huella, isrc=isrc, desde=desde,
                hasta=hasta, cluster=cluster, dir=dir, luego=luego, foto=foto,
                pagina=pagina, por_pagina=por_pagina,
                con_preview=_preview_exists, base_url=base_url)
        finally:
            conn.close()

    return await run_in_threadpool(leer)


# ── La biblioteca de UN usuario, para el catálogo (2026-10-28) ──────────────
# Owner: el catálogo «exactamente igual que la biblioteca, sustitúyeles
# carpetas por usuarios». A la izquierda, «Todos» (la memoria colectiva, de
# `analysis.db`) y cada usuario; al elegir uno, SU biblioteca, de `sync.db`: lo
# que su aparato subió por el sync, con los nombres que él ve (sus overrides).
# Sin la ruta del fichero. Viene entera (como mucho `_MAX_BIBLIOTECA`) y la
# app la ordena como la biblioteca. Es un aparato, no la biblioteca de todos:
# en un hilo, sin el cerrojo de lo pesado.
_MAX_BIBLIOTECA = 25000


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _tema_de_la_biblioteca(track_id: str, t: dict, ov: dict) -> dict:
    info = t.get("track") if isinstance(t.get("track"), dict) else {}
    tempo = t.get("tempo") if isinstance(t.get("tempo"), dict) else {}
    tono = t.get("key") if isinstance(t.get("key"), dict) else {}
    energia = t.get("energy") if isinstance(t.get("energy"), dict) else {}
    ov = ov if isinstance(ov, dict) else {}

    def primero(*vs):
        for v in vs:
            if v not in (None, ""):
                return v
        return None

    bpm = _num(primero(ov.get("bpm"), tempo.get("bpm"), t.get("bpm")))
    if bpm is not None and ov.get("bpm") is None:
        bpm += _num(ov.get("bpmAdjust")) or 0.0
    energia_dj = primero(ov.get("energy") if isinstance(ov.get("energy"), (int, float)) else None,
                         energia.get("energyDJ"), t.get("energy_dj"))
    anio = primero(ov.get("year"), t.get("year"))
    return {
        "id": track_id,
        "fingerprint": t.get("fingerprint") or "",
        "title": primero(ov.get("title"), info.get("title"), t.get("title")) or "",
        "artist": primero(ov.get("artist"), info.get("artist"), t.get("artist")) or "",
        "genre": primero(ov.get("style"), t.get("genre")),
        "bpm": bpm,
        "key": primero(tono.get("key"), t.get("key") if isinstance(t.get("key"), str) else None),
        "camelot": primero(ov.get("camelot"), tono.get("camelot"), t.get("camelot")),
        "energy_dj": int(energia_dj) if isinstance(energia_dj, (int, float)) else None,
        "track_type": primero(ov.get("trackType"), t.get("trackType"), t.get("track_type")),
        "duration": _num(primero(t.get("duration"), info.get("duration"))),
        "year": str(anio) if anio not in (None, "", 0) else None,
        "analyzed_at": t.get("analyzedAt") or t.get("analyzed_at"),
        "sin_audio": t.get("analyzerVersion") == "imported",
    }


def _biblioteca_de(device_id: str) -> dict:
    conn = _get_sync_conn()
    try:
        filas = conn.execute(
            "SELECT item_key, payload FROM sync_items "
            "WHERE +data_type = 'analysis' AND last_device_id = ? AND deleted = 0",
            (device_id,))
        temas = {}
        for fila in filas:
            ikey = fila["item_key"] or ""
            if ikey and ikey != "all_analysis":
                try:
                    t = json.loads(fila["payload"])
                except (TypeError, ValueError):
                    continue
                if isinstance(t, dict):
                    temas[ikey] = t
            else:
                for k, t in _parse_analysis_payload(fila["payload"]).items():
                    if isinstance(t, dict):
                        temas.setdefault(str(k), t)
            if len(temas) >= _MAX_BIBLIOTECA:
                break
        overrides = {}
        fila = conn.execute(
            "SELECT payload FROM sync_items WHERE +data_type = 'override' "
            "AND item_key = 'all_overrides' AND last_device_id = ?",
            (device_id,)).fetchone()
        if fila:
            try:
                datos = json.loads(fila["payload"])
                if isinstance(datos, dict) and isinstance(datos.get("overrides"), dict):
                    overrides = datos["overrides"]
            except (TypeError, ValueError):
                pass
        return {
            "device_id": device_id,
            "temas": [_tema_de_la_biblioteca(k, t, overrides.get(k))
                      for k, t in temas.items()],
            "tope": _MAX_BIBLIOTECA,
        }
    finally:
        conn.close()


@admin_panel_router.get("/catalogo/usuario/{device_id}")
async def catalogo_de_un_usuario(device_id: str, request: Request):
    """La biblioteca de un aparato, con las columnas de la biblioteca."""
    await _verify_admin_secret(request)
    return await _en_un_hilo(_biblioteca_de, device_id)


@admin_panel_router.get("/catalogo/opciones")
async def catalogo_opciones(request: Request):
    """Lo que hay para elegir en los filtros del catálogo (géneros y
    plataformas con cuántos temas tiene cada uno), de los índices."""
    await _verify_admin_secret(request)

    def leer():
        conn = _conn_analysis(solo_lectura=True)
        try:
            return catalogo.opciones_del_catalogo(conn)
        finally:
            conn.close()

    return await _en_un_hilo(leer)

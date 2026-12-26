"""
DJ Analyzer Pro API v2.3.0
==========================
Backend principal - Importa funcionalidad de mdulos separados

Estructura:
- main.py (este archivo) - FastAPI app, endpoints principales
- database.py - Gestin de SQLite
- genre_detection.py - Deteccin de g(c)nero con mltiples fuentes
- artwork_and_cuepoints.py - Extraccin artwork + cue points
- similar_tracks_endpoint.py - Bsqueda de tracks similares
- api_config.py / config.py - Configuracin
"""

from datetime import datetime, timezone
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request, Depends, Form, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import sync_endpoints as _sync_endpoints
import pro as _pro
from sync_endpoints import (sync_router, admin_sync_router, cuentas_de_dispositivos,
                            aparatos_de_la_misma_cuenta, aparatos_borrados,
                            dispositivo_del_token, tipo_de_aparato)
from routes.admin_panel import admin_panel_router
from routes.search import search_router, init as init_search, buscar_analizado
from routes.community import community_router, init as init_community
from routes.preview import preview_router, init as init_preview
from routes.analysis_artwork import router as lookup_router, init as init_lookup
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, JSONResponse
from fastapi.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
import librosa
import numpy as np

# Rejilla de beats (intervalo + fase + downbeat). Modulo propio y compartido
# con el analizador por chunks; el cliente lleva el mismo algoritmo en
# lib/services/beat_grid_detector.dart.
# Lo que los dos caminos de /analyze calculan con las mismas cuentas (el corto
# aqui, el de trozos en `chunked_analyzer`). Se importan con su nombre de
# siempre: hay tests y llamadas que los piden a `main`.
import analisis_fallido
from rasgos_del_tema import (try_bpm_double_half, classify_track_type,
                             pulso_de_beats, rasgos_espectrales,
                             rejilla_y_bpm, energia_del_tema,
                             nivel_de_energia, HOP as HOP_RASGOS)
import puesta_al_dia
import sys
import tempfile
import os
import re
import json
import hashlib
from types import SimpleNamespace
import hmac
import requests
import shutil
import sqlite3
import threading
import time
import uuid
import asyncio
from typing import Any, Dict, List, Optional

# Logger global del modulo, definido temprano para que las llamadas
# logger.info/warning/error en el codigo de inicializacion no fallen
# con NameError. Antes habia prints aqui; B-L1 los migro a logger.
import logging
import sys as _sys

# ============================================================================
# LOS logger.info NO SE VEIAN EN RENDER. NINGUNO. (2026-08-26)
# ============================================================================
# Habia `logger.setLevel(logging.INFO)` y ni un solo HANDLER: ni aqui, ni un
# `basicConfig`, ni nada. Y uvicorn configura solo sus propios loggers
# (`uvicorn`, `uvicorn.error`, `uvicorn.access`), no el root.
#
# Cuando un record no encuentra handler en toda la cadena, Python cae en
# `logging.lastResort`, que es un `_StderrHandler` **a nivel WARNING**. O sea:
#
#     logger.warning(...)  -> se ve            (por eso salia "Sin ID3 valido")
#     logger.info(...)     -> SE TIRA EN SILENCIO
#
# Son **163 llamadas a logger.info** en este backend, incluidas las que dicen
# si AudD se disparo y por que, si un cluster adopto metadata, o que decidio el
# sync. Todas invisibles en produccion desde siempre.
#
# Cuesta encontrarlo porque en LOCAL funciona: `local_engine.py` si llama a
# `logging.basicConfig(...)`. Depuras en local, ves los logs, y das por hecho
# que en Render tambien estan. No estan.
#
# Se configura el ROOT y no solo `dj_analyzer` a proposito: los modulos usan
# `logging.getLogger(__name__)` —`audd_helper`, `sync_endpoints`,
# `acoustic_fingerprint`…— que NO cuelgan de `dj_analyzer`. Ponerle un handler
# solo a este logger habria arreglado main.py y dejado el resto mudo, que es
# justo el error que parece razonable al leerlo por encima.
# ============================================================================
#
# Se configura a mano y NO con `logging.basicConfig(...)`: basicConfig es un
# no-op si el root YA tiene handlers, y eso depende de quien haya importado
# que antes (pytest se los pone, por ejemplo). Depender de esa sutileza para
# algo que solo se nota en produccion es como llegamos aqui.
_LOG_LEVEL = getattr(logging, os.getenv('LOG_LEVEL', 'INFO').upper(),
                     logging.INFO)
_root_logger = logging.getLogger()
_root_logger.setLevel(_LOG_LEVEL)
if not any(isinstance(_h, logging.StreamHandler) for _h in _root_logger.handlers):
    _handler = logging.StreamHandler(_sys.stdout)
    _handler.setFormatter(logging.Formatter('%(levelname)s [%(name)s] %(message)s'))
    _root_logger.addHandler(_handler)

# Las librerias de terceros a WARNING. Sin esto, subir el root a INFO llena el
# log de Render con el ruido de urllib3/PIL/numba y entierra justo lo que
# acabamos de rescatar — cambiar no ver nada por no encontrar nada.
for _ruidoso in ('urllib3', 'httpx', 'httpcore', 'PIL', 'numba', 'matplotlib',
                 'asyncio', 'multipart', 'python_multipart', 'charset_normalizer'):
    logging.getLogger(_ruidoso).setLevel(logging.WARNING)

logger = logging.getLogger('dj_analyzer')
logger.setLevel(logging.INFO)


# Silencia el SPAM de acceso de /artwork y /preview en el access log de uvicorn.
# Un cliente con ~5000 tracks dispara cientos de GET por conexion (200 y 404 de
# huerfanos inocuos) que inundan los logs de Render sin aportar nada. El resto
# del access log (endpoints reales) se mantiene intacto. Overridable por env:
# QUIET_ASSET_LOGS=0 lo desactiva si algun dia hace falta depurar esos GET.
import os as _os_log


class _QuietAssetAccessFilter(logging.Filter):
    _NOISY = ('/artwork/', '/preview/')

    def filter(self, record):  # noqa: A003 - firma de logging.Filter
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(p in msg for p in self._NOISY)


if _os_log.getenv('QUIET_ASSET_LOGS', '1') not in ('0', 'false', 'False'):
    logging.getLogger('uvicorn.access').addFilter(_QuietAssetAccessFilter())

from pydantic import BaseModel
from audio_helpers import silence_native_stderr, beat_track_seguro
from spectral_genre_classifier import classify_genre_advanced  # noqa: F401 (compat)
from audd_helper import (hay_audd, post_a_audd, apuntar_token_del_aparato,
                         VIAS_POR_RENDER, SERVICIOS_DE_AUDD)
from config import (
    AUDD_API_TOKEN,
    AUDD_AUTO_ENABLED,
    AUDD_DAILY_CAP,
    AUDD_COOLDOWN_DAYS,
    AUDD_MIN_DURATION,
    AUDD_MAX_DURATION,
    RECOGNIZE_FREE_DAILY_CAP,
    RECOGNIZE_PRO_DAILY_CAP,
    PORTADA_AUDD_DIA,
    PORTADA_AUDD_DIA_PRO,
    LIMPIAR_AUDD_DIA,
    LIMPIAR_AUDD_DIA_PRO,
    LIMPIAR_AUDD_TOTAL_DIA,
    DISCOGS_TOKEN,
    print_config,
    BASE_URL,
    CORS_ORIGINS,
    DEBUG,
    PREVIEWS_DIR,
    ADMIN_TOKEN,
    RATE_LIMIT_ENABLED,
    DATABASE_PATH,
    ARTWORK_CACHE_DIR as _CONFIG_ARTWORK_CACHE_DIR,
)

#  Importar mdulo de validacin
from validation import (
    validate_bpm_range,
    validate_energy_range,
    validate_limit,
    sanitize_string,
    validate_key,
    validate_camelot,
    validate_track_type,
    validate_genre,
    validate_track_id,
    check_rate_limit,
    get_client_ip,
    client_platform,
    platform_family,
    mismo_secreto,
    ValidationError,
)

if __name__ == "__main__":
    print_config()  # Muestra configuracin al arrancar

try:
    from chunked_analyzer import ChunkedAudioAnalyzer, get_chunked_analyzer
    CHUNKED_ANALYZER_ENABLED = True
    logger.info(" ChunkedAudioAnalyzer disponible para tracks largos")
except ImportError as e:
    CHUNKED_ANALYZER_ENABLED = False
    logger.info(f" ChunkedAudioAnalyzer no disponible: {e}")

# ==================== MODO LOCAL ====================
# Cuando corre via local_engine.py, tiene toda la CPU del usuario.
# No necesita chunked, puede cargar tracks enteros en RAM,
# y usar análisis más intensivos.
IS_LOCAL_ENGINE = os.environ.get('LOCAL_ENGINE', 'false').lower() == 'true'

# Versión del motor de análisis. Incrementar cuando se mejore el algoritmo
# (BPM, key, energy, etc.) para invalidar la cache y forzar re-análisis.
# Convención: NULL en BD == "1" (registros pre-versionado no se reanalizan).
ANALYSIS_VERSION = "1"


# Version de la API, en UN solo sitio. Estaba escrita a mano en TRES —el
# constructor de FastAPI, `/` y `/health`— asi que subir una version y olvidar
# otra dejaba dos numeros distintos conviviendo sin que nada avisara. Es la
# misma forma que tenia `X-Client-Version` en el cliente, clavado en '2.3.0'
# durante seis versiones.
API_VERSION = "2.11.0"

# Commit y rama desplegados. Render los expone como variables de entorno; fuera
# de Render no existen y se devuelven como None.
#
# Motivo: `/health` daba `version` y `uptime_seconds` y nada mas, asi que para
# saber si un deploy concreto habia entrado habia que DEDUCIRLO por el uptime
# —«lleva 40 segundos levantado, debe de ser el mio»— que falla en cuanto Render
# reinicia el worker por su cuenta.
#
# None y no `'unknown'`: una cadena inventada convertiria un hueco en un dato.
DEPLOY_COMMIT = (os.environ.get('RENDER_GIT_COMMIT') or '')[:12] or None
DEPLOY_BRANCH = os.environ.get('RENDER_GIT_BRANCH') or None


def _is_analysis_current(track: dict) -> bool:
    """True si el análisis guardado coincide con ANALYSIS_VERSION actual."""
    return (track.get('analysis_version') or '1') == ANALYSIS_VERSION


if IS_LOCAL_ENGINE:
    CHUNKED_ANALYZER_ENABLED = False  # No necesario: RAM del usuario suficiente
    logger.info("=" * 50)
    logger.info("  MODO LOCAL: Análisis completo activado")
    logger.info("  - Chunked deshabilitado (RAM suficiente)")
    logger.info("  - Track completo en memoria (sr=44100)")
    logger.info("  - Key: Krumhansl-Kessler + multi-pasada")
    logger.info("  - BPM: Smart correction + double/half")
    logger.info("  - Energy: Power curve optimizada")
    logger.info("=" * 50)

# Umbral de duracin para usar anlisis por chunks (en segundos)
# Tracks > 4 minutos usarn el analizador por chunks
# SOLO aplica en Render (IS_LOCAL_ENGINE=false)
CHUNK_ANALYSIS_THRESHOLD = 240  # 4 minutos


# ==================== AUTO-UPLOAD A RENDER (modo local) ====================

RENDER_BACKEND_URL = os.environ.get('RENDER_BACKEND_URL', 'https://dj-analyzer-api.onrender.com')

# ==================== RANKING DE FUENTES (item 8: "mejor gana") ====================
# Logica de prioridad de bpm_source extraida a analysis_ranking.py para
# que sea testeable sin importar la app entera (librosa pesado).
from analysis_ranking import (
    ANALYSIS_SOURCE_PRIORITY,
    get_source_priority,
    should_overwrite_analysis,
)


# ==================== CONCURRENCIA DE ANALISIS ====================
# /analyze corre en UN worker uvicorn (ver Procfile) y analyze_audio (librosa)
# es CPU-bound y SINCRONO. Llamarlo directo en el event loop lo BLOQUEA durante
# segundos -> cualquier peticion ligera concurrente (/admin/stats, /sync/*,
# /artwork) se queda en cola y da timeout en el cliente cuando hay usuarios
# analizando. Solucion: ejecutar el analisis en un threadpool
# (run_in_threadpool) para liberar el event loop, ACOTADO por un semaforo para
# no reventar la RAM de Render con varios arrays de audio a la vez.
#
# =1 mantiene el MISMO perfil CPU/RAM que el modelo bloqueante actual (un solo
# analisis a la vez) pero deja de bloquear el loop. Subir SOLO si hay RAM de
# sobra (cada analisis carga el track entero en memoria a sr=44100).
# ==================== TOPE DE SUBIDA ====================
# Techo unico para TODOS los endpoints que aceptan audio (/analyze, /identify,
# /recognize). Antes solo /analyze lo aplicaba; los otros dos contaban bytes
# pero no comparaban con nada, asi que un endpoint anonimo podia llenar el
# disco persistente de Render con una peticion. Tenerlo en una constante evita
# que el proximo endpoint que acepte audio se olvide otra vez.
MAX_UPLOAD_MB = int(os.environ.get('MAX_UPLOAD_MB', '100'))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

_ANALYSIS_CONCURRENCY = max(1, int(os.environ.get('ANALYSIS_CONCURRENCY', '1')))
_analysis_semaphore: Optional[asyncio.Semaphore] = None


def _get_analysis_semaphore() -> asyncio.Semaphore:
    """Crea el semaforo de forma perezosa DENTRO del event loop en marcha.

    Crearlo a nivel de modulo (import time) lo bindea a un loop que en Python
    3.9 puede no ser el de uvicorn (DeprecationWarning / cross-loop). Crearlo
    en la primera llamada a /analyze garantiza el loop correcto en 3.9 y 3.10+.
    """
    global _analysis_semaphore
    if _analysis_semaphore is None:
        _analysis_semaphore = asyncio.Semaphore(_ANALYSIS_CONCURRENCY)
    return _analysis_semaphore


# ==================== AUTH DE ESCRITURA (rollout por fases) ====================
#
# Los endpoints que ESCRIBEN en la memoria colectiva (/cache-analysis,
# /backfill-fingerprint, /preview/upload, /artwork/upload) nacieron sin
# autenticacion. La auditoria 2026-08-09 demostro que con un solo curl se puede
# sobreescribir el analisis de cualquier huella mandando bpm_source='rekordbox'
# (prioridad 110, gana a todo) y que _apply_cluster_best lo propaga a TODO el
# cluster acustico -> envenenamiento permanente para todos los usuarios.
#
# No se puede exigir firma de golpe: los clientes YA publicados (<=2.9.8) no
# firman y romperiamos el auto-upload del motor local en produccion. Rollout en
# dos fases, igual que se hizo con el anti-replay del sync:
#
#   FASE 1 (esta, por defecto): se VERIFICA la firma si viene, se RECHAZA si
#     viene y es invalida, y se DEJA PASAR si no viene — registrando la
#     peticion sin firmar para poder medir la adopcion en los logs.
#   FASE 2 (cuando los logs muestren que casi nadie llega sin firmar):
#     REQUIRE_WRITE_AUTH=1 y las peticiones sin firma pasan a 401.
#
# Mientras tanto, el vector concreto de envenenamiento SI queda cerrado hoy:
# ver _clamp_untrusted_source en /cache-analysis.
REQUIRE_WRITE_AUTH = os.environ.get('REQUIRE_WRITE_AUTH', '0').lower() in ('1', 'true', 'yes')

try:
    from config import SYNC_AUTH_SECRET as _WRITE_AUTH_SECRET
except ImportError:  # pragma: no cover - config siempre existe
    _WRITE_AUTH_SECRET = ''


def _write_signature_ok(body: bytes, signature: str, timestamp: str) -> bool:
    """Valida HMAC-SHA256 sobre "<ts>.<body>" (o "<body>" sin ts, legacy).

    Mismo esquema y mismo secreto que /sync/*, para no introducir una segunda
    credencial que gestionar. Acepta lista separada por comas (rotacion).
    """
    if not _WRITE_AUTH_SECRET or not signature:
        return False
    secrets_list = [s.strip() for s in _WRITE_AUTH_SECRET.split(',') if s.strip()]
    signed = (timestamp.encode() + b'.' + body) if timestamp else body
    for secret in secrets_list:
        expected = hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
        if mismo_secreto(signature, expected):
            return True
    return False


def _record_write_auth(signed: bool, path: str) -> None:
    """Cuenta (por dia y endpoint) cuantas escrituras colectivas llegan
    firmadas y cuantas no.

    Sin esto, la condicion para la fase 2 —«cuando los logs muestren que casi
    nadie llega sin firmar»— exigia rebuscar en los logs de Render a mano, y
    esos rotan. O sea que la decision de activar `REQUIRE_WRITE_AUTH` se
    tomaba a ojo, y equivocarse devuelve 401 a todos los motores locales ya
    publicados.

    Mismo patron que `sync_auth_stats`, que existe exactamente por lo mismo en
    el HMAC de sync. Best-effort: nunca puede tumbar una escritura.
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH, timeout=5.0)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS write_auth_stats (
                    day    TEXT NOT NULL,
                    signed INTEGER NOT NULL,
                    path   TEXT NOT NULL,
                    n      INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, signed, path)
                )
            """)
            conn.execute(
                "INSERT INTO write_auth_stats (day, signed, path, n) "
                "VALUES (?, ?, ?, 1) "
                "ON CONFLICT(day, signed, path) DO UPDATE SET n = n + 1",
                (datetime.now(timezone.utc).strftime('%Y-%m-%d'),
                 1 if signed else 0, path[:120]),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001
        pass


async def verify_write_auth(request: Request) -> bool:
    """Dependency de los endpoints de escritura colectiva.

    Devuelve True si la peticion venia FIRMADA y valida. Lanza 401 si la firma
    viene y es incorrecta, o si falta y REQUIRE_WRITE_AUTH esta activo.
    En fase 1 una peticion sin firma devuelve False y sigue adelante — el
    llamador decide que privilegios recorta (ver _clamp_untrusted_source).
    """
    signature = request.headers.get('X-Signature', '')
    if signature:
        try:
            body = await request.body()
        except ClientDisconnect:
            raise HTTPException(status_code=499, detail="Client disconnected")
        if not _write_signature_ok(body, signature, request.headers.get('X-Timestamp', '')):
            raise HTTPException(401, "Invalid signature")
        _record_write_auth(True, request.url.path)
        return True
    if REQUIRE_WRITE_AUTH and _WRITE_AUTH_SECRET:
        raise HTTPException(401, "Missing X-Signature header")
    # Se cuenta ADEMAS de loguear: el log dice que paso una vez, la tabla dice
    # cuanto pasa. La fase 2 se decide con lo segundo.
    _record_write_auth(False, request.url.path)
    logger.info(f"[WriteAuth] sin firma: {request.url.path} (fase 1, permitido)")
    return False


def _sign_write_payload(body: bytes) -> Dict[str, str]:
    """Cabeceras de firma para las peticiones que ESTE proceso hace a Render.

    El motor local ya recibe SYNC_AUTH_SECRET por env (LocalEngineService se lo
    pasa), asi que puede firmar su auto-upload y entrar desde el dia uno en el
    grupo "firmado" — subiendo la adopcion que decide cuando activar la fase 2.
    """
    if not _WRITE_AUTH_SECRET:
        return {}
    secret = _WRITE_AUTH_SECRET.split(',')[0].strip()
    if not secret:
        return {}
    ts = str(int(time.time() * 1000))
    signed = ts.encode() + b'.' + body
    return {
        'X-Timestamp': ts,
        'X-Signature': hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest(),
    }


def _upload_to_render_cache(track_data: dict, analista: str = ''):
    """
    Sube resultado de análisis local a Render como cache comunitario.
    Fire & forget: no bloquea si falla.

    [analista] es el aparato que lo analizó: Render lo cuenta en la
    popularidad, que hasta el 2026-09-26 no veía nada de los motores locales.
    """
    import threading
    def _do_upload():
        try:
            payload = {
                'analista': analista,
                'fingerprint': track_data.get('fingerprint', track_data.get('id', '')),
                'filename': track_data.get('filename', ''),
                'artist': track_data.get('artist', ''),
                'title': track_data.get('title', ''),
                'album': track_data.get('album', ''),
                'label': track_data.get('label', ''),
                'duration': track_data.get('duration', 0),
                'bpm': track_data.get('bpm', 0),
                'key': track_data.get('key'),
                'camelot': track_data.get('camelot'),
                'energy_dj': track_data.get('energy_dj', 5),
                'genre': track_data.get('genre', ''),
                'track_type': track_data.get('track_type', ''),
                'bpm_source': track_data.get('bpm_source', 'local_engine'),
                'key_source': track_data.get('key_source', 'local_engine'),
                'genre_source': track_data.get('genre_source', 'local_engine'),
                # Propagar el origen real para que Render no lo marque NULL.
                'engine_source': track_data.get('engine_source') or 'local_engine',
                # Sellar la version: sin esto Render guardaba analysis_version
                # NULL -> _is_analysis_current trataba la fila como stale -> el
                # fallback por fingerprint re-analizaba aunque el dato fuera bueno.
                'analysis_version': track_data.get('analysis_version'),
                # Huella acustica del audio (transferible entre BDs). Render
                # RE-resuelve el cluster (acoustic_id) contra SU BD central en
                # /cache-analysis; el acoustic_id local del motor no viaja.
                'chromaprint': track_data.get('chromaprint'),
                # Detalle COMPLETO del analisis. Antes mandabamos
                # track_data.get('analysis_json', {}) que era SIEMPRE {} porque
                # AnalysisResult no tiene campo 'analysis_json' -> se perdian
                # bpm_confidence/key_confidence/structure_sections/cue_points/
                # beat-grid/has_*, y la fila en Render quedaba "fina" (disparando
                # "[Cache] corrupto" + re-analisis al re-subir el track por filename).
                'analysis_json': {k: v for k, v in track_data.items() if k != 'analysis_json'},
            }
            # Serializamos a bytes AQUI (en vez de pasar json=) para poder
            # firmar exactamente el mismo cuerpo que viaja: si dejaramos que
            # requests re-serializara, cualquier diferencia de separadores
            # invalidaria el HMAC.
            body = json.dumps(payload, default=str).encode('utf-8')
            headers = {'Content-Type': 'application/json'}
            headers.update(_sign_write_payload(body))
            resp = requests.post(
                f"{RENDER_BACKEND_URL}/cache-analysis",
                data=body,
                headers=headers,
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info(f"  [Cache→Render] ✓ Subido: {track_data.get('artist', '?')} - {track_data.get('title', '?')}")
            else:
                logger.error(f"  [Cache→Render] Error {resp.status_code}: {resp.text[:100]}")
        except requests.Timeout:
            logger.info(f"  [Cache→Render] Timeout (Render dormido?)")
        except Exception as e:
            logger.error(f"  [Cache→Render] Error: {e}")

    threading.Thread(target=_do_upload, daemon=True).start()


def _fetch_render_cache(fingerprint: str) -> Optional[dict]:
    """
    Consulta Render para el análisis cacheado de un fingerprint. Solo se
    usa cuando el motor local NO tiene el track en su BD local, como
    fallback antes de invocar librosa.

    El endpoint `/analysis/by-fingerprint/{fp}` en Render solo hace SELECT
    en la BD y devuelve JSON: cero CPU/memoria de análisis, es una lectura
    barata. Acelera escenarios como Mac nuevo / reanalisis post-wipe del
    HDD donde Render ya tiene los análisis del PC.

    Devuelve el dict del análisis si Render lo tiene y es válido
    (bpm > 0, key no vacío, no marcado como `analysis_status='failed'`).
    None si Render no lo tiene, está dormido (timeout), o devuelve datos
    basura que no merecen reusarse.
    """
    if not fingerprint or len(fingerprint) < 16:
        return None
    try:
        resp = requests.get(
            f"{RENDER_BACKEND_URL}/analysis/by-fingerprint/{fingerprint}",
            timeout=5,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
    except (requests.Timeout, requests.RequestException, ValueError):
        return None
    return data if _ficha_de_render_vale(data) else None


def _ficha_de_render_vale(data) -> bool:
    """¿Le sirve al motor local esta ficha de Render? No si es un fallback
    fallido (bpm 0, sin tonalidad, `analysis_status='failed'`): el motor local
    tiene librosa y lo hace mejor. Ni si es de otra versión de análisis."""
    if not isinstance(data, dict):
        return False
    try:
        bpm_val = float(data.get('bpm') or 0)
    except (TypeError, ValueError):
        bpm_val = 0
    key_val = (data.get('key') or '').strip() if data.get('key') else ''
    if bpm_val <= 0 or not key_val:
        return False
    if data.get('analysis_status') == 'failed':
        return False
    # Si Render tiene una versión antigua del análisis, mejor re-analizar local
    if (data.get('analysis_version') or '1') != ANALYSIS_VERSION:
        logger.info(
            f"[Render fallback] version obsoleta "
            f"({data.get('analysis_version') or 'NULL'} != {ANALYSIS_VERSION}), "
            f"re-analizando local"
        )
        return False
    return True


def _fichas_en_render(fingerprints) -> dict:
    """Las fichas que Render tiene de un lote de huellas que el motor local
    no tiene, y que valen aquí (`_ficha_de_render_vale`). UNA petición por
    cada 100, no un GET por huella. Si Render no contesta, lanza: el endpoint
    lo trata como «Render no sabe» y el cliente pide la ficha de una en una o
    analiza, que es la dirección segura."""
    fps = [f for f in (fingerprints or []) if f and len(f) >= 16]
    salida: dict = {}
    for i in range(0, len(fps), 100):
        resp = requests.post(
            f"{RENDER_BACKEND_URL}/analysis/by-fingerprint/batch",
            json={'fingerprints': fps[i:i + 100]},
            timeout=30,
        )
        resp.raise_for_status()
        fichas = (resp.json() or {}).get('fichas') or {}
        for fp, ficha in fichas.items():
            if _ficha_de_render_vale(ficha):
                salida[str(fp)] = ficha
    return salida


def _precheck_en_render(fingerprints, token: Optional[str] = None) -> set:
    """De un lote de huellas que el motor local NO tiene, cuales tiene Render
    con un analisis que valga aqui: de la version de analisis de ESTE motor y
    con BPM y tonalidad (la misma vara que `_fetch_render_cache`).

    UNA peticion por lote de 500, no una por huella: hasta el 2026-10-06 el
    pre-check del motor local llamaba a `_fetch_render_cache` huella a huella,
    bloqueando y con 5 s de timeout cada una. Con Render dormido, una ventana
    de 25 temas del import eran dos minutos sin que el motor atendiera nada.

    Si Render no contesta, lanza: el endpoint lo trata como «Render no sabe»
    y el cliente sube y analiza, que es la direccion segura. Un Render
    anterior a los campos `version`/`con_datos` los ignora y contesta con su
    propia vara; lo que no valga aqui lo filtra despues `_fetch_render_cache`
    al pedir la ficha (404, y el cliente analiza), como antes.

    Con el `X-Device-Token` del cliente, Render cuenta a ese aparato en la
    popularidad de lo que tiene (ver `registrar_analistas`): lo que el motor
    local analizó aquí ya se contó al empujarlo por `/cache-analysis`."""
    fps = [f for f in (fingerprints or []) if f and len(f) >= 16]
    salida: set = set()
    cabeceras = {'X-Device-Token': token} if token else {}
    for i in range(0, len(fps), 500):
        resp = requests.post(
            f"{RENDER_BACKEND_URL}/check-analyzed-by-fingerprint",
            json={'fingerprints': fps[i:i + 500],
                  'version': ANALYSIS_VERSION, 'con_datos': True},
            headers=cabeceras,
            timeout=15,
        )
        resp.raise_for_status()
        salida.update(str(x) for x in (resp.json().get('analyzed') or []))
    logger.info(f"[Dedup] Render tiene {len(salida)} de {len(fps)} huellas "
                f"que este motor no tenia")
    return salida


# ==================== IMPORTS LOCALES ====================
from database import AnalysisDB, MIN_CUENTAS_CAMBIO_MANUAL


# Importar funciones de artwork y cue points
try:
    from artwork_and_cuepoints import (
        extract_artwork_from_file,
        extract_id3_metadata,
        detect_cue_points,
        # detect_beat_grid ya NO se importa: la rejilla vive en beat_grid.py y
        # no depende de que cargue este modulo. Ver el comentario de la seccion
        # BEAT GRID en analyze_audio.
        save_artwork_to_cache,
        search_artwork_online,
        elegir_portada,
        buscar_portada,
        ARTWORK_CACHE_DIR
    )
    ARTWORK_ENABLED = True
except ImportError:
    logger.info("artwork_and_cuepoints.py no encontrado - funciones deshabilitadas")
    ARTWORK_ENABLED = False
    ARTWORK_CACHE_DIR = _CONFIG_ARTWORK_CACHE_DIR
    search_artwork_online = None

# Importar clasificador de géneros
try:
    from genre_detection import GenreDetector
    from api_config import DISCOGS_TOKEN
    genre_detector = GenreDetector(discogs_token=DISCOGS_TOKEN)
    GENRE_DETECTOR_ENABLED = True
    logger.info(f"GenreDetector inicializado (Discogs: {'S' if DISCOGS_TOKEN else 'No'})")
except ImportError as e:
    logger.info(f"genre_detection.py no encontrado: {e}")
    GENRE_DETECTOR_ENABLED = False
    genre_detector = None

# Importar similar tracks
try:
    from similar_tracks_endpoint import (
        SimilarTracksRequest,
        SimilarTrackResult,
        calculate_compatibility_score,
        is_key_compatible,
        CAMELOT_COMPATIBLE
    )
    SIMILAR_TRACKS_ENABLED = True
except ImportError:
    logger.info("similar_tracks_endpoint.py no encontrado")
    SIMILAR_TRACKS_ENABLED = False


# ==================== FLOAT SANITIZER ====================
import math

def sanitize_float(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return 0.0
    return v

def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, float):
        return sanitize_float(obj)
    return obj

class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        content = sanitize_for_json(content)
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")


# ==================== APP ====================

# Swagger/ReDoc/OpenAPI: utiles en local, pero en produccion publicaban el mapa
# COMPLETO de la API (92 rutas, incluidos los endpoints de escritura) a
# cualquiera que abriera /docs. Se apagan cuando corremos en Render/Railway y se
# mantienen en dev. Overridable con ENABLE_API_DOCS=1 para depurar en caliente.
_DOCS_ON = (
    os.getenv('ENABLE_API_DOCS', '').lower() in ('1', 'true', 'yes')
    or not (os.getenv('RENDER') or os.getenv('RAILWAY_ENVIRONMENT'))
)

app = FastAPI(
    title="DJ Analyzer Pro API",
    version=API_VERSION,
    default_response_class=SafeJSONResponse,
    docs_url="/docs" if _DOCS_ON else None,
    redoc_url="/redoc" if _DOCS_ON else None,
    openapi_url="/openapi.json" if _DOCS_ON else None,
)
_startup_time = time.time()
app.include_router(sync_router)
# `admin_sync_router` (/sync/admin/*) llevaba desde siempre DEFINIDO y SIN
# MONTAR: cinco endpoints escritos, documentados y con tests, y las cinco rutas
# devolviendo 404 en produccion. Por eso no habia forma de contestar «por que el
# movil dejo de sincronizar» — la herramienta existia y no estaba enchufada, que
# es peor que no tenerla: se la busca, se la encuentra en el codigo y se
# concluye que el problema es otro.
app.include_router(admin_sync_router)
app.include_router(admin_panel_router)
# Quién tiene Pro, por cuenta (`pro.py`, 2026-12-07).
app.include_router(_pro.pro_router)
app.include_router(_pro.admin_pro_router)

# CORS: en DEBUG permitimos los origins tipicos de dev local (Flutter web,
# desktop con file://, localhost). "*" + allow_credentials es invalido por
# RFC 6750 — los browsers modernos lo rechazan silencio. Ver AUDIT 2026-04-20 B-M5.
_DEBUG_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:8000",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:8080",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if not DEBUG else _DEBUG_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Requested-With", "X-Signature", "X-Device-Id", "X-Original-Path", "X-Admin-Secret"],
)

#  Manejador de errores de validacin
@app.exception_handler(ValidationError)
async def validation_error_handler(request: Request, exc: ValidationError):
    return JSONResponse(
        status_code=400,
        content={
            "error": "validation_error",
            "detail": exc.detail,
            "field": getattr(exc, 'field', None)
        }
    )


# ==================== TELEMETRIA: ERRORES NO MANEJADOS ====================
#
# Antes solo /analyze y /identify capturaban errores en analysis_errors
# (try/except manual). Cualquier endpoint que peteara sin try/except se
# perdia silenciosamente en logs. Este middleware global registra TODO
# 500 no manejado en la misma tabla, marcado con endpoint=request.url.path
# para que el panel admin pueda filtrar por ruta y diagnosticar puntos
# calientes. Las HTTPException intencionales (4xx) NO se loguean — solo
# fallos genuinos. Privacy-first: no se guarda body ni query params.
@app.middleware("http")
async def telemetry_unhandled_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except HTTPException:
        # 4xx intencionales: dejar pasar sin logear como error
        raise
    except ClientDisconnect:
        # El cliente corto la conexion a mitad de peticion (p.ej. cerro la app
        # durante /sync). No es un fallo del servidor: no lo registramos, que
        # ensuciaba el panel como un falso 500.
        raise
    except Exception as exc:
        # "No response returned" lo lanza BaseHTTPMiddleware cuando el cliente
        # se desconecta a mitad de la peticion (p.ej. cierra la app durante un
        # /analyze largo). No es un fallo del servidor: lo dejamos pasar sin
        # registrarlo (ensuciaba el panel como un falso 500).
        if isinstance(exc, RuntimeError) and "No response returned" in str(exc):
            raise
        try:
            import traceback as _tb
            db.log_analysis_error(
                device_id=request.headers.get('X-Device-Id'),
                filename=None,
                fingerprint=None,
                error_class=type(exc).__name__,
                error_msg=str(exc),
                traceback_str=_tb.format_exc(),
                endpoint=f"unhandled:{request.url.path}",
            )
        except Exception as log_err:
            logger.error(f"[Telemetry] No se pudo loguear error no manejado: {log_err}")
        # Re-elevar para que FastAPI devuelva 500 al cliente
        raise


# ==================== BLOQUEO DE IPs ABUSIVAS ====================
#
# Blacklist configurable via env var BLOCKED_IPS (lista separada por
# comas, ej. "143.59.170.73,1.2.3.4"). Bots/scrapers de datacenter que
# martillean la API acaparan logs, queman CPU de Render y cuota de AudD.
# Bloquearlos aqui (antes de cualquier procesamiento) corta el gasto sin
# necesidad de redeploy: basta editar la env var en el dashboard de
# Render y reiniciar.
#
# La IP real del cliente viene en X-Forwarded-For (Render esta detras de
# un proxy; request.client.host daria la IP interna del proxy, inutil
# para filtrar). El primer valor del header es el cliente original:
# "client, proxy1, proxy2".
_BLOCKED_IPS = {
    ip.strip()
    for ip in os.environ.get('BLOCKED_IPS', '').split(',')
    if ip.strip()
}
if _BLOCKED_IPS:
    logger.info(f"[Security] {len(_BLOCKED_IPS)} IP(s) en blacklist")


def _client_ip(request: Request) -> str:
    """IP real del cliente, resistente al spoof de X-Forwarded-For.

    Antes tomaba `xff.split(',')[0]` — la entrada de la IZQUIERDA, que la pone
    el propio cliente y es falseable. Bastaba mandar `X-Forwarded-For: 1.1.1.1`
    para saltarse la blacklist (verificado en la auditoría 2026-08-09: la IP
    bloqueada daba 403, la misma IP con la cabecera daba 200).

    `get_client_ip` (validation.py) ya resuelve esto tomando la entrada que
    añadió nuestro proxy más cercano, contando `TRUSTED_PROXY_HOPS` desde la
    derecha. Reutilizarla mantiene UNA sola definición de "IP del cliente"
    para blacklist y rate-limit, en vez de dos que divergen.
    """
    return get_client_ip(request)


@app.middleware("http")
async def block_abusive_ips(request: Request, call_next):
    if _BLOCKED_IPS:
        ip = _client_ip(request)
        if ip in _BLOCKED_IPS:
            # 403 minimo, sin body util — no damos pistas al bot. No se
            # loguea como error (es trafico esperado-rechazado, no un bug).
            return JSONResponse(status_code=403, content={"detail": "Forbidden"})
    try:
        return await call_next(request)
    except ClientDisconnect:
        return Response(status_code=499)
    except RuntimeError as exc:
        if "No response returned" in str(exc):
            return Response(status_code=499)
        raise


if IS_LOCAL_ENGINE:
    @app.middleware("http")
    async def apuntar_el_token_del_aparato(request: Request, call_next):
        """El motor local no lleva el token de AudD: se lo pide a Render con el
        `X-Device-Token` del aparato (ver `audd_helper.post_a_audd`). La app lo
        manda en sus peticiones al motor; aquí se apunta el último."""
        apuntar_token_del_aparato(request.headers.get("X-Device-Token"))
        return await call_next(request)

    # El último que se añade es el primero que ve la petición: lo que no es de
    # este ordenador no llega ni al CORS (`motor_local_cerrado.py`).
    from motor_local_cerrado import SoloEsteOrdenador
    app.add_middleware(SoloEsteOrdenador)


# ==================== TELEMETRIA: ERRORES DEL CLIENTE ====================
#
# Endpoint para que Flutter reporte sus propios errores (network, parsing,
# Chromaprint, sync). Hasta hoy todo se quedaba en debugPrint local: si en
# produccion peta el sync o falla fpcalc, no nos enteramos. Privacy-first:
# nada de filename real (se hashea), nada de paths sin sanitizar (el cliente
# debe truncar/sanear antes de mandar).
class ClientErrorPayload(BaseModel):
    error_class: str
    error_msg: Optional[str] = None
    stack: Optional[str] = None
    context: str  # "chromaprint", "sync", "analysis_api", "uncaught", ...
    platform: Optional[str] = None  # "windows" | "macos" | "android" | "ios" | "linux"
    app_version: Optional[str] = None
    fingerprint: Optional[str] = None
    filename: Optional[str] = None  # se hashea server-side, NUNCA se persiste literal


@app.post("/client-error")
async def report_client_error(payload: ClientErrorPayload, request: Request):
    """Recibe un error del cliente y lo persiste en analysis_errors.

    El cliente envia error_class + msg + stack truncados y un context que
    identifica el modulo (ej: "chromaprint", "sync"). El endpoint en BD se
    formatea como "client:{context}" para que el panel pueda filtrar.

    Fire-and-forget desde el cliente: la respuesta es siempre 202 si la
    forma es valida, aun si el INSERT falla (no queremos que un fallo de
    telemetria desencadene otro error en el cliente).
    """
    error_class = (payload.error_class or 'Unknown')[:120]
    # Tamanos por encima del limite del schema: el cliente deberia truncar,
    # pero por defensa server-side reaplicamos.
    error_msg = (payload.error_msg or '')[:500]
    stack = (payload.stack or '')[:2000] if payload.stack else None
    context = (payload.context or 'unknown')[:60]
    platform = (payload.platform or '')[:20] or None
    app_version = (payload.app_version or '')[:20] or None

    # Tag platform+version dentro de error_msg para que el panel pueda
    # segmentar sin necesidad de columnas nuevas en el schema. Formato
    # estable, parseable: "[ios 2.8.0] <msg original>".
    tag_parts = []
    if platform:
        tag_parts.append(platform)
    if app_version:
        tag_parts.append(app_version)
    tagged_msg = f"[{' '.join(tag_parts)}] {error_msg}" if tag_parts else error_msg

    try:
        db.log_analysis_error(
            device_id=request.headers.get('X-Device-Id'),
            filename=payload.filename,
            fingerprint=payload.fingerprint,
            error_class=error_class,
            error_msg=tagged_msg,
            traceback_str=stack,
            endpoint=f"client:{context}",
        )
    except Exception as e:
        logger.warning(f"[ClientError] log fallo: {e}")
        # No reelevamos: el cliente no debe sufrir por nuestra telemetria
        return JSONResponse(status_code=202, content={"ok": False, "logged": False})

    return JSONResponse(status_code=202, content={"ok": True, "logged": True})


class ClientEventPayload(BaseModel):
    """Evento de producto (embudo onboarding/retencion). NO es un error.

    `props` es un dict pequeno con metadatos del evento (ej. {"count": 42} en
    import_completed). Privacy-first: sin PII, solo device_id anonimo."""
    event_name: str  # "app_opened", "onboarding_completed", "import_completed", ...
    props: Optional[dict] = None
    platform: Optional[str] = None
    app_version: Optional[str] = None
    # Cuantos eventos NO llegaron, por causa, desde que se instalo la app.
    # Total MONOTONICO (no un delta): el cliente lo adjunta al siguiente evento
    # que si sale, asi que da igual cuantos informes se caigan por el camino.
    # Ver `EventReporter._perdidosPendientes` en el cliente.
    losses: Optional[dict] = None
    # Los aparatos que NO son altas (embudo v3, `embudo.py`): una build de
    # desarrollo (`prueba`) o el mismo aparato con id nuevo tras «Borrar mis
    # datos de la nube» (`reidentificado`). Un cliente de antes no los manda.
    prueba: Optional[bool] = None
    reidentificado: Optional[bool] = None


@app.post("/client-event")
async def report_client_event(payload: ClientEventPayload, request: Request):
    """Recibe un evento de uso del cliente y lo persiste en `events`.

    Espeja /client-error: fire-and-forget (202 siempre que la forma sea valida),
    device_id via header X-Device-Id, tolerante a fallos de BD. Alimenta el
    embudo del panel admin (/admin/funnel)."""
    event_name = (payload.event_name or 'unknown')[:80]
    platform = (payload.platform or '')[:20] or None
    app_version = (payload.app_version or '')[:20] or None
    props_json = None
    # Las perdidas viajan DENTRO de `props`, bajo una clave reservada, para no
    # tocar el esquema de `events` ni la purga. Se sanean a enteros: es un
    # contador que manda el cliente y va derecho a un agregado.
    props_merged = dict(payload.props) if payload.props else {}
    if payload.losses:
        limpio = {}
        for k, v in list(payload.losses.items())[:8]:
            try:
                n = int(v)
            except (TypeError, ValueError):
                continue
            if n > 0:
                limpio[str(k)[:24]] = n
        if limpio:
            props_merged['_losses'] = limpio
    if props_merged:
        try:
            props_json = json.dumps(props_merged, ensure_ascii=False)[:2000]
        except (TypeError, ValueError):
            props_json = None

    try:
        guardado = db.log_event(
            device_id=request.headers.get('X-Device-Id'),
            event_name=event_name,
            props=props_json,
            platform=platform,
            app_version=app_version,
            prueba=bool(payload.prueba),
            reidentificado=bool(payload.reidentificado),
        )
    except Exception as e:
        logger.warning(f"[ClientEvent] log fallo: {e}")
        return JSONResponse(status_code=202, content={"ok": False, "logged": False})
    # `log_event` se traga el `OperationalError` (una BD bloqueada) y devuelve
    # 0. Hasta el 2026-11-25 eso salía como `logged: true`: el evento no se
    # guardaba y el cliente no lo contaba como perdido (`rechazado`).
    if not guardado:
        logger.warning(f"[ClientEvent] no se guardo «{event_name}»")
        return JSONResponse(status_code=202, content={"ok": False, "logged": False})

    return JSONResponse(status_code=202, content={"ok": True, "logged": True})


# Inicializar BD con path de config (no hardcoded)
db = AnalysisDB(db_path=DATABASE_PATH)
# El consenso de la comunidad cuenta por CUENTA, y las cuentas viven en sync.db.
db.cuentas_de = cuentas_de_dispositivos
# Y las estrellas propias se leen por cuenta, no por aparato.
db.aparatos_de = aparatos_de_la_misma_cuenta
# «Borrar mis datos de la nube» borra también lo que esos aparatos aportaron a
# la memoria colectiva, que vive en analysis.db (ver `sync_borrar_mis_datos`).
_sync_endpoints.al_borrar_aparatos = db.borrar_lo_de_los_aparatos


# Lo que un aparato de una cuenta borrada mandó a la comunidad con su id viejo
# DESPUÉS del borrado (un cliente de antes no se entera del 410 del sync y
# puede seguir mandando estrellas o notas un rato), o lo que quedó a medias si
# el borrado se cortó: se repasa al arrancar, con los de los últimos 30 días.
# En segundo plano, y dice SIEMPRE cuántos, también con 0.
def _repasar_aparatos_borrados():
    try:
        _ids = aparatos_borrados(dias=30)
        _n = db.borrar_lo_de_los_aparatos(_ids) if _ids else {}
        logger.info(f"[Borrado] al arrancar: {len(_ids)} aparatos borrados en "
                    f"30 días, {sum(_n.values())} filas que quedaban")
    except Exception as _e:  # noqa: BLE001 - best-effort
        logger.warning(f"[Borrado] repasar los aparatos borrados falló: {_e}")


threading.Thread(target=_repasar_aparatos_borrados, daemon=True,
                 name='repasar-borrados').start()

# El mantenimiento diario (auditoría S8, 2026-11-13): una copia semanal de las
# dos bases de datos en /data/copias, la nube PERSONAL de las cuentas sin usar
# en 24 meses fuera (la memoria colectiva se queda: `caducar_cuenta`) y
# los errores de más de 180 días podados. Solo en Render: un motor local no
# guarda cuentas ni es la memoria colectiva.
if os.environ.get("RENDER") and not IS_LOCAL_ENGINE:
    import mantenimiento as _mantenimiento
    _mantenimiento.arrancar(
        bases={"analysis": DATABASE_PATH, "sync": _sync_endpoints._DB_PATH},
        dir_copias=os.path.join(
            os.path.dirname(os.path.abspath(DATABASE_PATH)), "copias"),
        db=db,
        sin_ver_desde=_sync_endpoints.cuentas_sin_ver_desde,
        caducar=_sync_endpoints.caducar_cuenta,
        del_sync={
            "filas con la clave de otra cuenta, arregladas":
                _sync_endpoints.arreglar_claves_sueltas,
            "copias de análisis que sobraban, quitadas":
                _sync_endpoints.soltar_copias_de_analisis,
        },
    )

# Sembrar `device_first_seen` ANTES de purgar, no despues: la purga borra los
# eventos de los que hay que leer el D0. Al reves, cada deploy tiraria justo lo
# que veniamos a rescatar.
#
# Solo sirve la primera vez (INSERT OR IGNORE); a partir de ahi el D0 lo sella
# `log_event` en caliente. Lo anterior a 90 dias ya estaba perdido antes de que
# esta tabla existiera y no hay de donde sacarlo.
try:
    _sembrados = db.backfill_first_seen()
    if _sembrados:
        logger.info(f"[Events] D0 sembrado para {_sembrados} dispositivos")
except Exception as _e:  # noqa: BLE001 - best-effort
    logger.warning(f"[Events] backfill de first_seen fallo: {_e}")

# La memoria colectiva que se quedó huérfana al entrar su tema en un cluster
# acústico (notas, valoraciones, votos escritos bajo la huella ANTES de que el
# tema tuviera cluster: ver `_mudar_memoria_al_cluster`). Desde 2026-09-26 se
# muda en el momento; esto recoge lo de antes. Idempotente.
try:
    _mudadas = db.realinear_memoria_colectiva()
    # SIEMPRE, también con 0: callado con 0, «no había nada» y «no corrió» se
    # leían igual en el log de arranque (el 2026-09-27 no se pudo saber).
    logger.info(f"[Community] {_mudadas} filas de la memoria mudadas a su cluster")
except Exception as _e:  # noqa: BLE001 - best-effort
    logger.warning(f"[Community] realinear la memoria fallo: {_e}")


# Las filas cuyo `analysis_json` se anidó al volver a guardarlas (hasta el
# 2026-10-13: ver `analisis_sin_anidar`). En segundo plano: el primer arranque
# puede tener muchas, y el servidor no tiene por qué esperarlas. Dice SIEMPRE
# cuántas, también con 0.
def _aplanar_analisis_anidados():
    try:
        _n = db.aplanar_analisis_anidados()
        logger.info(f"[Tracks] {_n} análisis anidados aplanados")
    except Exception as _e:  # noqa: BLE001 - best-effort
        logger.warning(f"[Tracks] aplanar los análisis anidados falló: {_e}")


threading.Thread(target=_aplanar_analisis_anidados, daemon=True,
                 name='aplanar-analisis').start()


# El año de las filas de antes de `tracks.year` (2026-12-04), para ordenar el
# catálogo del panel por año. En segundo plano y por trozos; dice SIEMPRE
# cuántas, también con 0.
def _rellenar_el_anio():
    try:
        _n = db.rellenar_el_anio()
        logger.info(f"[Tracks] {_n} filas con su año en tracks.year")
    except Exception as _e:  # noqa: BLE001 - best-effort
        logger.warning(f"[Tracks] rellenar tracks.year falló: {_e}")


threading.Thread(target=_rellenar_el_anio, daemon=True,
                 name='rellenar-anio').start()

# El motor local manda a Render lo que gasta en AudD (ver
# `_mandar_audd_a_render`): tras cada llamada, con un rato de espera, y una vez
# al arrancar para recoger lo de antes.
if IS_LOCAL_ENGINE:
    db.al_apuntar_audd = lambda: _programar_audd_a_render()

# Purga best-effort de eventos viejos (>90d) para que la tabla `events` del
# embudo no crezca sin limite. No bloquea el arranque si falla.
try:
    _purged = db.purge_old_events(keep_days=90)
    if _purged:
        logger.info(f"[Events] purgados {_purged} eventos > 90d al arranque")
except Exception as _e:  # noqa: BLE001 - best-effort
    logger.warning(f"[Events] purga al arranque fallo: {_e}")

# Purga best-effort de errores viejos. `events` y `audd_call_log` ya se purgaban
# solos; `analysis_errors` era la unica tabla de telemetria que SOLO se limpiaba
# a mano desde /admin/errors/prune (y por defecto solo los resueltos), asi que
# los NO resueltos se acumulaban para siempre — con hasta 2000 caracteres de
# stack por fila — en el mismo disco persistente que las BD y los previews.
# Solo se borran los RESUELTOS y antiguos: un error sin resolver se conserva
# aunque sea viejo, porque sigue siendo un bug abierto.
_ERRORS_KEEP_DAYS = int(os.environ.get('ERRORS_KEEP_DAYS', '180'))
try:
    _pruned_err = db.prune_old_errors(days=_ERRORS_KEEP_DAYS, only_resolved=True)
    if _pruned_err:
        logger.info(
            f"[Errors] purgados {_pruned_err} errores resueltos > {_ERRORS_KEEP_DAYS}d"
        )
except Exception as _e:  # noqa: BLE001 - best-effort
    logger.warning(f"[Errors] purga al arranque fallo: {_e}")

# Registrar endpoints de community cues (/community-cues, /user-cues).
# El modulo community_cues_endpoint.py expone register_community_endpoints
# pero NUNCA se cableaba aqui -> el cliente recibia 404 al subir/leer cues
# de comunidad. La tabla `community_cues` ya se crea en database.py:init_db().
from community_cues_endpoint import register_community_endpoints
register_community_endpoints(app, db)

# Endpoints de busqueda/biblioteca/track (movidos de inline a routes/search.py,
# paso 2 del troceo de main.py). init() inyecta la BD + el mapa Camelot ANTES
# del include_router. CAMELOT_COMPATIBLE solo existe si similar_tracks cargo;
# si no, inyectamos {} (los endpoints siguen vivos, solo /search/compatible
# devuelve la propia key como unica compatible — mismo fallback que el .get()).
init_search(db, CAMELOT_COMPATIBLE if SIMILAR_TRACKS_ENABLED else {})
app.include_router(search_router)

# Endpoints de comunidad (beat-grid, overrides, notes, ratings, popularity),
# movidos de inline a routes/community.py (paso 3 del troceo de main.py).
init_community(db)
app.include_router(community_router)

# Endpoints de preview/artwork batch, movidos de inline a routes/preview.py
# (paso 4). Se inyectan los paths EXACTOS que main resolvio (PREVIEWS_DIR de
# config, ARTWORK_CACHE_DIR de artwork_and_cuepoints o fallback de config).
init_preview(PREVIEWS_DIR, ARTWORK_CACHE_DIR)
app.include_router(preview_router)

# Endpoints de lookup de cache (check-analyzed, analysis/*) + artwork serving,
# movidos de inline a routes/analysis_artwork.py (paso 5). _is_analysis_current
# se inyecta (lo comparte con /analyze). search/save_artwork van con guard
# ARTWORK_ENABLED -> None si el modulo de artwork no cargo (mismo fallback que
# main; save_* solo se invoca tras chequear search_artwork_online truthy).
init_lookup(
    db,
    _is_analysis_current,
    ARTWORK_CACHE_DIR,
    search_online=search_artwork_online,
    save_to_cache=(save_artwork_to_cache if ARTWORK_ENABLED else None),
    # Dice si un «no hay» es definitivo, para recordarlo (auditoria 2026-09-26).
    buscar=(buscar_portada if ARTWORK_ENABLED else None),
    # Solo el motor local pregunta a Render: en Render seria consultarse a si
    # mismo. Hace que el pre-check de dedup del cliente funcione en una maquina
    # recien formateada, donde la BD local esta vacia pero Render lo tiene todo.
    render_cache_lookup=(_fetch_render_cache if IS_LOCAL_ENGINE else None),
    # El pre-check por lotes: lo que el motor local no tiene, a Render en UNA
    # peticion (antes, un GET por huella).
    render_precheck=(_precheck_en_render if IS_LOCAL_ENGINE else None),
    # La popularidad cuenta a quien entra por el pre-check (solo Render).
    registrar=(None if IS_LOCAL_ENGINE else db.registrar_analistas),
    # Las fichas de un lote: lo que el motor local no tiene, a Render en una
    # petición (antes, un GET por huella).
    render_fichas=(_fichas_en_render if IS_LOCAL_ENGINE else None),
    # A quién le llega lo importado de otros (solo Render: el motor local no
    # tiene la memoria colectiva). Lambda: se define más abajo.
    al_entregar=(None if IS_LOCAL_ENGINE
                 else lambda *a: _apuntar_lo_importado_recibido(*a)),
    # Lambda y no la función: `_lo_mejor_para` se define más abajo.
    # Sin ir a Render desde el motor local: es la lectura por huella del
    # pre-check del import, una por tema (ver `_lo_mejor_para`).
    lo_mejor=lambda *a: _lo_mejor_para(*a, a_render=False),
)
app.include_router(lookup_router)

# Crear directorio de cach(c) para artwork
os.makedirs(ARTWORK_CACHE_DIR, exist_ok=True)

# ==================== BUSQUEDA EN BD COLECTIVA ====================

def search_collective_db(artist: str, title: str) -> Optional[Dict]:
    """
    Busca BPM y Key en nuestra BD colectiva.
    Si otro usuario ya analiz este track con (c)xito, usamos esos datos.
    """
    try:
        # Normalizar para bsqueda
        clean_artist = artist.lower().strip()
        clean_title = re.sub(r'\s*\(?(Original Mix|Extended Mix|Radio Edit|Remix)\)?', '', title, flags=re.IGNORECASE).lower().strip()
        
        # Buscar en BD por artista y ttulo similar
        conn = db.conn
        cursor = conn.cursor()
        
        # Bsqueda exacta primero
        # Only query columns that exist in the tracks table schema
        cursor.execute("""
            SELECT bpm, key, camelot, duration, genre, analysis_json
            FROM tracks
            WHERE LOWER(artist) = ? AND LOWER(title) LIKE ?
            AND bpm IS NOT NULL AND bpm > 0
            ORDER BY analyzed_at DESC
            LIMIT 1
        """, (clean_artist, f"%{clean_title}%"))

        row = cursor.fetchone()

        if not row:
            # Bsqueda ms flexible
            cursor.execute("""
                SELECT bpm, key, camelot, duration, genre, analysis_json
                FROM tracks
                WHERE LOWER(artist) LIKE ? AND LOWER(title) LIKE ?
                AND bpm IS NOT NULL AND bpm > 0
                ORDER BY analyzed_at DESC
                LIMIT 1
            """, (f"%{clean_artist}%", f"%{clean_title}%"))
            row = cursor.fetchone()

        if row:
            # Extract label, bpm_source, key_source from analysis_json if available
            label = None
            bpm_source = None
            key_source = None
            if row[5]:
                try:
                    aj = json.loads(row[5])
                    label = aj.get('label')
                    bpm_source = aj.get('bpm_source')
                    key_source = aj.get('key_source')
                except (json.JSONDecodeError, TypeError):
                    pass
            result = {
                'bpm': row[0],
                'key': row[1],
                'camelot': row[2],
                'duration': row[3],
                'genre': row[4],
                'label': label,
                'bpm_source': bpm_source,
                'key_source': key_source,
                'source': 'collective_db'
            }
            return result
        
        return None
        
    except Exception as e:
        logger.error(f" Error buscando en BD colectiva: {e}")
        return None


# ==================== MODELOS ====================

class AnalysisResult(BaseModel):
    title: Optional[str] = None
    artist: Optional[str] = None
    album: Optional[str] = None
    label: Optional[str] = None
    year: Optional[str] = None
    isrc: Optional[str] = None
    duration: float
    bpm: float
    # Los 18 campos extendidos abajo llevan default. Motivo: tracks viejos
    # cuyo analysis_json en BD se guardo ANTES de que existieran estos campos
    # reventaban en AnalysisResult(**analysis_data) (cache-hit por fingerprint,
    # main.py:~2302) -> spam "[Cache] Error parseando analysis_json: 18
    # validation errors". El analisis real siempre los setea explicito, asi que
    # el default solo aplica al parsear JSON legacy. Defaults alineados con el
    # fallback de reconstruccion desde columnas.
    bpm_confidence: float = 0.0
    bpm_source: str = "analysis"
    key: Optional[str] = None
    camelot: Optional[str] = None
    key_confidence: float = 0.0
    key_source: str = "analysis"
    # El croma medio del tema (12 números que suman 1, de Do a Si): lo que la
    # tonalidad mira. Se guarda para medir otros perfiles contra lo importado
    # sin volver a tener el audio (`tonalidad.py`, #4 de PENDING, 2026-10-07).
    croma: Optional[List[float]] = None
    # Cómo se sacó la tonalidad y su croma (`tonalidad.METODO`, 'log+braw' desde
    # el 2026-11-10; vacío = el croma lineal con Krumhansl de antes). La sombra
    # y la puesta al día no pueden mezclar los dos cromas: son otra medida.
    tonalidad_metodo: Optional[str] = None
    energy_raw: float = 0.0
    energy_normalized: float = 0.0
    energy_dj: int = 5
    groove_score: float = 0.0
    swing_factor: float = 0.0
    has_intro: bool = False
    has_buildup: bool = False
    has_drop: bool = False
    has_breakdown: bool = False
    has_outro: bool = False
    structure_sections: List[Dict] = []
    track_type: str = "peak"
    track_type_source: str = "waveform"
    # Fase 1 Track Type v2: confianza algoritmica (0..1) + top-3 alternativas.
    # Permite a la UI mostrar honestidad sobre tracks ambiguos. Cuando
    # `track_type_source == 'beatport'`, confidence=1.0 (señal externa).
    # Cuando viene de la heuristica spectral, confidence depende del margin
    # entre el winner y el segundo. Ver classify_track_type.
    track_type_confidence: float = 0.5
    track_type_alternatives: List[Dict[str, Any]] = []
    genre: str = "unknown"
    subgenre: Optional[str] = None
    genre_source: str = "spectral_analysis"
    has_vocals: bool = False
    has_heavy_bass: bool = False
    has_pads: bool = False
    percussion_density: float = 0.0
    mix_energy_start: float = 0.0
    mix_energy_end: float = 0.0
    drop_timestamp: float = 0.0
    #  Cue Points
    cue_points: List[Dict] = []
    #  Beat Grid
    first_beat: float = 0.0
    beat_interval: float = 0.5
    # De qué programa de DJ sale `first_beat` ('rekordbox', 'traktor',
    # 'virtualdj'), si sale de uno. Lo escribe `_adopt_better_metadata` al
    # adoptar lo importado de la comunidad. Faltaba aquí (estaba solo en el
    # AnalysisResult de models.py): la adopción reventaba a mitad —con el BPM
    # ya cambiado y sin la tonalidad— y el `try` de `_mejorar_con_la_comunidad`
    # se lo tragaba.
    grid_source: Optional[str] = None
    #  Artwork
    artwork_embedded: bool = False
    artwork_url: Optional[str] = None
    # Preview snippet URL (6 segundos)
    preview_url: Optional[str] = None
    # Fingerprint del archivo
    fingerprint: Optional[str] = None
    # Señal honesta para la UI (solo en /analyze?force_audd=true, p.ej.
    # "Limpiar con AudD"): True cuando el usuario forzó AudD pero el cap diario
    # GLOBAL ya estaba agotado, así que AudD NO corrió para este track. La UI
    # muestra "límite diario alcanzado, inténtalo mañana" en vez de un genérico
    # "no identificado". Default False => parsear analysis_json legacy sin el
    # campo no rompe (mismo criterio que los 18 campos extendidos de arriba).
    audd_daily_cap_reached: bool = False
    # Por que AudD NO corrio para este track, cuando el usuario lo forzo desde
    # "Limpiar con AudD". El cap es solo UNO de los motivos, y no el mas comun:
    # `should_trigger_audd` corta ANTES por duracion, y `force` no salta ese
    # corte a proposito (AudD cobra por llamada y un mix de una hora no se
    # identifica ni gastandola). Ese skip se loguea en DEBUG, o sea que era
    # invisible en Render, y el cliente lo contaba como "no se pudo identificar
    # (o se agoto la cuota)" — dos causas distintas en una frase, y ninguna
    # cierta para un megamix de 68 minutos.
    #
    # Valores tal cual los devuelve `should_trigger_audd`: "duracion>720.0s",
    # "daily cap (100/100)", "cooldown (2.1d/7d)"... None = AudD si corrio.
    audd_skipped_reason: Optional[str] = None
    # El cupo de «Limpiar metadata» de la cuenta (`_cupo_de_limpiar`, desde
    # el 2026-12-07): {usadas, cupo, pro}. Solo con force_audd. Con `pro`
    # False y el cupo lleno, la app enseña el aviso de Pro.
    cupo_de_limpiar: Optional[dict] = None
    # Solo en el relleno de un análisis FALLIDO (BPM 0): por qué falló,
    # 'ilegible' o 'error' (`analisis_fallido`). La app no puede distinguirlo
    # del BPM 0, y hasta el 2026-12-26 no decía nada: contaba el fichero como
    # analizado y el tema no salía ni en la biblioteca ni en «Imports
    # fallidos».
    fallo: Optional[str] = None

class CorrectionRequest(BaseModel):
    track_id: str
    field: str
    old_value: str
    new_value: str
    fingerprint: Optional[str] = None
    device_id: Optional[str] = None

# SearchRequest se movio a routes/search.py (lo usa search_advanced, ya no inline).

# ==================== MAPEOS ====================

KEY_TO_CAMELOT = {
    'C': '8B', 'C#': '3B', 'D': '10B', 'D#': '5B',
    'E': '12B', 'F': '7B', 'F#': '2B', 'G': '9B',
    'G#': '4B', 'A': '11B', 'A#': '6B', 'B': '1B',
    'Cm': '5A', 'C#m': '12A', 'Dm': '7A', 'D#m': '2A',
    'Em': '9A', 'Fm': '4A', 'F#m': '11A', 'Gm': '6A',
    'G#m': '1A', 'Am': '8A', 'A#m': '3A', 'Bm': '10A'
}

def get_camelot(key: str) -> str:
    """Convierte key musical a notacion Camelot"""
    return KEY_TO_CAMELOT.get(key, '?')


CAMELOT_TO_KEY = {v: k for k, v in KEY_TO_CAMELOT.items()}


# Alias de notacion tonal -> clave canonica de KEY_TO_CAMELOT.
#
# KEY_TO_CAMELOT solo habla en SOSTENIDOS ('A#m', 'C#'), pero Rekordbox,
# Traktor y Mixed In Key escriben la tonalidad en BEMOLES ('Bbm', 'Db', 'Ab').
# Sin esta tabla, un TKEY escrito por Rekordbox no mapeaba, el codigo lo daba
# por "key no reconocida" y CAIA AL ANALISIS PROPIO EN SILENCIO: el usuario
# veia una tonalidad distinta a la de Rekordbox sin ninguna pista de por que.
_KEY_ENHARMONICS = {
    'DB': 'C#', 'EB': 'D#', 'GB': 'F#', 'AB': 'G#', 'BB': 'A#',
    'DBM': 'C#M', 'EBM': 'D#M', 'GBM': 'F#M', 'ABM': 'G#M', 'BBM': 'A#M',
    # Enarmonicos "raros" que algunas herramientas emiten igualmente.
    'E#': 'F', 'B#': 'C', 'FB': 'E', 'CB': 'B',
    'E#M': 'FM', 'B#M': 'CM', 'FBM': 'EM', 'CBM': 'BM',
}

# KEY_TO_CAMELOT con las claves en mayusculas, para buscar sin importar el caso.
_KEY_TO_CAMELOT_UPPER = {k.upper(): (k, v) for k, v in KEY_TO_CAMELOT.items()}

_CAMELOT_RE = re.compile(r'^(\d{1,2})\s*([AB])$')


def normalize_musical_key(raw):
    """Normaliza una tonalidad escrita por CUALQUIER herramienta DJ.

    Acepta la nota en sostenidos o bemoles ('A#m' / 'Bbm'), con el modo escrito
    de las mil formas que hay en circulacion ('m', 'min', 'minor', 'maj', '-',
    unicode sharp/flat) y tambien el codigo Camelot directo ('8A', '08a').

    Devuelve `(key, camelot)` canonicos -- `key` siempre es una clave de
    KEY_TO_CAMELOT, para que la invariante `camelot == KEY_TO_CAMELOT[key]` se
    cumpla siempre -- o `None` si el valor no es una tonalidad reconocible.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s in ('?', 'Unknown', 'None', '-'):
        return None

    # Unicode musical -> ASCII.
    s = s.replace('\u266f', '#').replace('\u266d', 'b').replace('\u2669', '')
    s = s.upper().replace('\u00a0', ' ')

    # Camelot directo ('8A', '08 A', '8a').
    m = _CAMELOT_RE.match(s.replace(' ', ''))
    if m:
        code = '{}{}'.format(int(m.group(1)), m.group(2))
        key = CAMELOT_TO_KEY.get(code)
        return (key, code) if key else None

    # Open Key de Traktor ('8d' = mayor, '8m' = menor) -> Camelot.
    m = re.match(r'^(\d{1,2})\s*([DM])$', s.replace(' ', ''))
    if m:
        num = int(m.group(1))
        if 1 <= num <= 12:
            # Open Key n -> Camelot ((n+6) mod 12)+1 (1d=8B=Do, 1m=8A=Lam);
            # d=mayor(B), m=menor(A).
            code = '{}{}'.format(((num + 6) % 12) + 1, 'B' if m.group(2) == 'D' else 'A')
            key = CAMELOT_TO_KEY.get(code)
            return (key, code) if key else None

    # Modo escrito con palabra: MINOR/MIN/MOLL -> 'M' final; MAJOR/MAJ/DUR -> nada.
    s = re.sub(r'[\s_\-]*(MINOR|MIN|MOLL)$', 'M', s)
    s = re.sub(r'[\s_\-]*(MAJOR|MAJ|DUR)$', '', s)
    s = s.replace(' ', '')

    # Bemoles -> sostenidos (la 'B' final de un bemol ya no puede confundirse
    # con la nota B porque el modo ya se normalizo a sufijo 'M' o nada).
    s = _KEY_ENHARMONICS.get(s, s)

    hit = _KEY_TO_CAMELOT_UPPER.get(s)
    if hit:
        return hit
    return None


def camelot_to_key(camelot: str) -> str:
    """Convierte notacion Camelot (1A-12B) a nota cruda (C, Cm, F#, etc.).

    Raises ValueError si el input es invalido (incluye None / no-str).
    """
    if not isinstance(camelot, str):
        raise ValueError(f"Invalid Camelot notation: {camelot!r}")
    norm = camelot.strip().upper()
    if norm not in CAMELOT_TO_KEY:
        raise ValueError(f"Invalid Camelot notation: {camelot}")
    return CAMELOT_TO_KEY[norm]


# ==================== HELPERS ====================

def calculate_fingerprint(file_path):
    """MD5 del contenido del fichero, leido por bloques.

    Antes hacia `hashlib.md5(f.read())`: cargaba el fichero ENTERO en memoria
    (hasta 100 MB con el limite de subida) en el mismo proceso que a
    continuacion iba a cargar el audio con librosa. En los 512 MB de Render eso
    es un pico gratuito. Leyendo en bloques de 1 MB el hash es identico y el
    pico de memoria es constante.
    """
    h = hashlib.md5()
    with open(file_path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _etiqueta(track_data):
    """Como se llama este track en los logs de huella.

    El fichero que se le pasa a fpcalc es el temporal de la subida, con nombre
    aleatorio. Lo que sirve para ir a buscarlo es el nombre original mas la
    huella (que es la clave de la fila en `tracks`, asi que con ella se llega a
    la BD). Ambos estan en `track_data`; ninguno esta en el path.
    """
    nombre = (track_data or {}).get('filename') or '?'
    fp = ((track_data or {}).get('fingerprint') or '')[:12]
    return f"{nombre} [{fp}]" if fp else str(nombre)


def _attach_acoustic(track_data, audio_path):
    """Enriquece track_data con la HUELLA ACUSTICA + su cluster antes de
    guardar, para que la memoria colectiva agrupe por SONIDO (no por bytes).

    - `chromaprint`: array Chromaprint del audio (fpcalc -raw), serializado.
    - `acoustic_id`: cluster acustico resuelto contra la BD (Hamming tolerante:
      mismo audio a otro codec/bitrate/tag cae en el mismo cluster).

    Best-effort y NUNCA rompe /analyze: si fpcalc no esta o falla, deja
    acoustic_id sin setear -> la memoria colectiva cae al fingerprint MD5 como
    antes (fallback en canonical_community_key). El acoustic_id es LOCAL a esta
    BD; al propagar a otra BD (Render via /cache-analysis) se re-resuelve alli.
    """
    try:
        from acoustic_fingerprint import compute_raw_chromaprint, encode_raw
        # El nombre REAL para el log. `audio_path` es el temporal de la subida
        # (`/tmp/tmpab12cd.mp3`), que no identifica nada: sin esto te enteras de
        # que fpcalc fallo N veces y no de sobre que ficheros, que es lo que
        # decide si estan rotos o si es un formato que no traga.
        raw = compute_raw_chromaprint(audio_path, etiqueta=_etiqueta(track_data))
        if not raw:
            return
        track_data['chromaprint'] = encode_raw(raw)
        track_data['acoustic_id'] = db.resolve_acoustic_cluster(
            raw, track_data.get('duration'),
        )
    except Exception as e:  # noqa: BLE001 - best-effort, no romper el analisis
        logger.warning(f"[Acoustic] enrich fallo (no critico): {e}")


def _adopt_better_metadata(result, best):
    """Adopta en `result` (AnalysisResult) los campos de `best` cuya fuente sea
    MAS FIABLE que la actual (analysis_ranking: rekordbox/beatport/consenso >
    analysis). Solo SUBE de fiabilidad — nunca degrada. `best` es el dict que
    devuelve `_lo_mejor_para` o el endpoint /cluster-best."""
    if not best:
        return
    from analysis_ranking import get_source_priority
    if ('bpm' in best and best.get('bpm') and get_source_priority(best.get('bpm_source'))
            > get_source_priority(getattr(result, 'bpm_source', None))):
        result.bpm = best['bpm']
        result.bpm_source = best['bpm_source']
    # La rejilla de un programa de DJ va con SU BPM: solo si el BPM que queda
    # es de ese mismo programa. `first_beat` solo viene de la huella exacta
    # (ver `lo_importado_de`).
    if (best.get('first_beat') and best.get('bpm_source')
            and getattr(result, 'bpm_source', None) == best['bpm_source']):
        result.first_beat = best['first_beat']
        result.grid_source = best['bpm_source']
    if ('key' in best and best.get('key') and get_source_priority(best.get('key_source'))
            > get_source_priority(getattr(result, 'key_source', None))):
        result.key = best['key']
        if best.get('camelot'):
            result.camelot = best['camelot']
        result.key_source = best['key_source']
    if ('genre' in best and best.get('genre') and get_source_priority(best.get('genre_source'))
            > get_source_priority(getattr(result, 'genre_source', None))):
        result.genre = best['genre']
        result.genre_source = best['genre_source']


def _sumar_lo_importado(best, exacto):
    """Mete en `best` lo que los programas de DJ dicen de la huella EXACTA, si
    gana en el ranking. Lo del resto del cluster ya viene dentro de `best`
    (`best_cluster_analysis`), pero sin rejilla: esa solo vale para el mismo
    fichero, y es lo que se añade aquí."""
    from analysis_ranking import get_source_priority
    for campo, extras in (('bpm', ('first_beat',)), ('key', ('camelot',))):
        fuente = exacto.get(f'{campo}_source')
        if not fuente:
            continue
        actual = best.get(f'{campo}_source')
        if get_source_priority(fuente) > get_source_priority(actual):
            best[campo] = exacto[campo]
            best[f'{campo}_source'] = fuente
            for e in extras:
                if exacto.get(e):
                    best[e] = exacto[e]
        elif (campo == 'bpm' and actual == fuente and exacto.get('first_beat')
              and best.get('bpm') == exacto['bpm']):
            best['first_beat'] = exacto['first_beat']


def _lo_mejor_para(fingerprint, acoustic_id=None, chromaprint=None,
                   duration=None, a_render=True):
    """Lo MEJOR que la memoria colectiva sabe de este fichero: el análisis más
    fiable del cluster acústico más lo que los programas de DJ de cualquiera
    dicen de él (`imported_values`). None si no aporta nada.

    El motor local no tiene la memoria colectiva (su analysis.db es solo de
    esta máquina): pregunta a Render por `/cluster-best` — pero SOLO si
    `a_render`. Una consulta a Render por tema en los caminos rápidos
    (acierto de caché, lectura por huella) convertía reimportar 5.000 temas
    ya analizados en 5.000 viajes a Render. Ahí se queda con su BD, como
    antes, y la memoria colectiva le llega por el análisis NUEVO y al abrir la
    ficha, que el cliente pregunta directamente a Render."""
    if IS_LOCAL_ENGINE and a_render:
        return _lo_mejor_de_render(fingerprint, chromaprint, duration)
    best = dict(db.best_cluster_analysis(acoustic_id) or {}) if acoustic_id else {}
    if fingerprint:
        _sumar_lo_importado(
            best, db.lo_importado_de([fingerprint], exacta=fingerprint))
    best.pop('_priorities', None)
    return best or None


def _lo_mejor_de_render(fingerprint, chromaprint, duration):
    """(Motor local) `_lo_mejor_para` preguntado a Render. Best-effort: si
    Render duerme o no contesta, None y el análisis local sigue igual."""
    if not fingerprint and not chromaprint:
        return None
    try:
        resp = requests.post(
            f"{RENDER_BACKEND_URL}/cluster-best",
            json={"chromaprint": chromaprint or "", "duration": duration,
                  "fingerprint": fingerprint},
            timeout=5,
        )
        if resp.status_code != 200:
            return None
        best = resp.json()
        return best if best.get('found') else None
    except Exception as e:  # noqa: BLE001 - best-effort
        logger.warning(f"[Cluster] consulta Render /cluster-best fallo (no critico): {e}")
        return None


def _mejorar_con_la_comunidad(result, fingerprint=None, a_render=False):
    """Aplica al resultado de /analyze lo mejor que sabe la memoria colectiva
    de ese fichero, salga por el camino que salga (análisis nuevo, acierto por
    nombre o por huella, fallback a Render).

    Antes solo lo miraba el análisis NUEVO, y un fichero ya analizado —el
    caso de quien reimporta su carpeta— se devolvía tal cual estaba guardado.
    Solo SUBE de fiabilidad; nunca rompe /analyze."""
    from analysis_ranking import get_source_priority
    fp = fingerprint or getattr(result, 'fingerprint', None)
    if not fp:
        return
    # Si el BPM y la tonalidad ya son de un programa de DJ, no hay nada mejor
    # que buscar: ahorra la llamada a Render del motor local.
    if (get_source_priority(getattr(result, 'bpm_source', None)) >= 100
            and get_source_priority(getattr(result, 'key_source', None)) >= 100):
        return
    try:
        fila = db.get_track_by_fingerprint(fp) or {}
        best = _lo_mejor_para(fp, fila.get('acoustic_id'),
                              fila.get('chromaprint'), fila.get('duration'),
                              a_render=a_render)
        _adopt_better_metadata(result, best)
    except Exception as e:  # noqa: BLE001 - best-effort
        logger.warning(f"[Comunidad] mejorar /analyze fallo (no critico): {e}")


def _fuente_de(ficha, campo):
    if isinstance(ficha, dict):
        return ficha.get(campo)
    return getattr(ficha, campo, None)


def _apuntar_lo_importado_recibido(device_id, fichas):
    """(Solo Render) Apunta a qué aparato le llega el BPM o la tonalidad de
    un programa de DJ de OTRA cuenta. `fichas` es {huella: ficha}, la ficha
    tal como sale hacia el cliente (un `AnalysisResult` o el dict de
    `/analysis/by-fingerprint`). Hasta el 2026-10-24 se sabía cuánto se
    comparte (`imported_values`) y no a cuántos les llega. Best-effort: medir
    nunca tumba la respuesta."""
    if not device_id or not fichas:
        return
    try:
        entregas = {}
        for huella, ficha in fichas.items():
            campos = [c for c in ('bpm', 'key')
                      if _fuente_de(ficha, f'{c}_source')
                      in db.FUENTES_DE_PROGRAMA]
            if huella and campos:
                entregas[huella] = {
                    'campos': campos,
                    'huellas': db.fingerprints_in_cluster(huella),
                }
        if entregas:
            db.apuntar_lo_importado_recibido(device_id, entregas)
    except Exception as e:  # noqa: BLE001 - medir nunca tumba nada
        logger.warning(f"[LoImportado] apuntar lo recibido fallo: {e}")


def _pick_clean_identity(identities):
    """De una lista [(artist, title), ...] (mas fiable primero) devuelve la
    primera que NO sea metadata basura, o None. Aislado del fpcalc/BD para poder
    testearlo sin dependencias."""
    from audd_helper import is_garbage_metadata
    for artist, title in identities or []:
        if not is_garbage_metadata(artist, title):
            return (artist, title)
    return None


def _cluster_del_audio(audio_path, duration):
    """El cluster acústico de este audio, o None. Saca la huella del fichero
    (`compute_raw_chromaprint` la recuerda: `_attach_acoustic` no la vuelve a
    sacar). Best-effort: sin fpcalc, None."""
    try:
        from acoustic_fingerprint import compute_raw_chromaprint
        raw = compute_raw_chromaprint(audio_path, etiqueta='(pre-check AudD)')
        if not raw:
            return None
        return db.find_acoustic_cluster(raw, duration)
    except Exception as e:  # noqa: BLE001 - best-effort, no romper el analisis
        logger.warning(f"[AudD-skip] cluster del audio fallo (no critico): {e}")
        return None


def _cluster_clean_identity(audio_path, duration):
    """AHORRO AudD por SONIDO: si el cluster acustico de este audio ya tiene una
    identidad LIMPIA (otra copia con buenos tags / AudD previo de otro usuario),
    la devuelve (artist, title) para HEREDARLA y saltarnos la llamada a AudD.
    None si no hay cluster o toda su identidad es basura. Best-effort — nunca
    rompe el analisis (si fpcalc no esta, cae a AudD como antes)."""
    try:
        acoustic_id = _cluster_del_audio(audio_path, duration)
        if not acoustic_id:
            return None
        return _pick_clean_identity(db.cluster_identities(acoustic_id))
    except Exception as e:  # noqa: BLE001 - best-effort, no romper el analisis
        logger.warning(f"[AudD-skip] cluster identity fallo (no critico): {e}")
        return None


def _verificada_del_sonido(audio_path, duration):
    """La identidad verificada (Shazam) de OTRA copia del mismo sonido, para
    una copia nueva —otros bytes, sin fila todavía—: por su huella no se
    encuentra, por su cluster sí. None si no la hay."""
    try:
        acoustic_id = _cluster_del_audio(audio_path, duration)
        return db.identidad_verificada_del_cluster(acoustic_id) if acoustic_id else None
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Identidad] cluster del audio fallo (no critico): {e}")
        return None


def _audd_no_hizo_falta(via: str) -> None:
    """Apunta que no se pagó AudD porque ya se sabía quién era el tema
    (`audd_no_hizo_falta`). Nunca rompe el análisis."""
    try:
        db.apuntar_audd_no_hizo_falta(via)
    except Exception as e:  # noqa: BLE001 - un contador no tumba nada
        logger.warning(f"[Identidad] contador fallo: {e}")


def _resolver_identidad(id3_data: dict, file_path: str,
                        original_filename: Optional[str]):
    """(artista, título) con los que se va a buscar todo lo demás.

    Las ETIQUETAS mandan si son utilizables. Si les falta un campo, se rellena
    con el NOMBRE del fichero (como siempre). Y si lo que sale de las dos
    juntas es basura —«Unknown Artist», «Track 01»— pero el nombre del fichero
    no, manda el nombre: hasta el 2026-10-06 una etiqueta basura tapaba un
    nombre bueno, y el tema iba a AudD (que cuesta) o se quedaba sin buscar.

    El nombre REAL del fichero (`original_filename`), no el del temporal: el
    basename de `/tmp/tmpXXXX.mp3` daba títulos «tmpXXXX» (bug 2026-06).
    """
    from audd_helper import is_garbage_metadata
    a, t = id3_data.get('artist'), id3_data.get('title')
    if a and t and not is_garbage_metadata(a, t):
        return a, t
    parsed = parse_filename(original_filename or os.path.basename(file_path))
    pa, pt = parsed.get('artist'), parsed.get('title')
    mezcla = (a or pa, t or pt)
    if is_garbage_metadata(*mezcla) and not is_garbage_metadata(pa, pt):
        return pa, pt
    return mezcla


def _titulo_sin_el_artista(artist: Optional[str], title: Optional[str]) -> Optional[str]:
    """El título sin el artista repetido delante («Wannabe Djs - Whoops» de
    Wannabe Djs → «Whoops»), que es como lo dejan muchas etiquetas y nombres
    de fichero. Con él delante, Discogs y MusicBrainz no encuentran el tema y
    la verificación (`mismo_titulo`) tampoco casaría la pista (log de Render,
    2026-10-07). Solo para BUSCAR: el título que ve el DJ no se toca."""
    if not artist or not title:
        return title
    m = re.match(r'^\s*' + re.escape(artist.strip()) + r'\s*[-–—:]\s*(.+)$',
                 title, flags=re.IGNORECASE)
    return m.group(1).strip() if m and m.group(1).strip() else title


def _genero_por_identidad(artist: Optional[str], title: Optional[str]) -> Optional[dict]:
    """Discogs y, si no, MusicBrainz, con la identidad YA RESUELTA.

    Hasta el 2026-10-06 se consultaban con el artista y el título de las
    ETIQUETAS y antes de nada más: un tema identificado por el nombre del
    fichero o heredando la identidad de su cluster no los consultaba nunca, y
    uno con etiquetas basura los consultaba CON la basura. Solo AudD volvía a
    lanzarlos, y ni eso si el fichero traía género en la etiqueta. Ahora corren
    una vez, al final de la identidad (etiquetas → nombre del fichero →
    cluster → AudD), y nunca con una identidad basura.

    Devuelve {'genre', 'source', 'label', 'year'} o None.
    """
    if not (GENRE_DETECTOR_ENABLED and genre_detector):
        return None
    from audd_helper import is_garbage_metadata
    if is_garbage_metadata(artist, title):
        return None
    title = _titulo_sin_el_artista(artist, title)
    logger.info(f"  [Genero] buscando: {artist} - {title}")
    try:
        d = genre_detector.get_discogs_genre(artist, title)
        if d and d.get('genre'):
            logger.info(f"  [Genero] Discogs: {d['genre']} | {d.get('label')} ({d.get('year')})")
            return {'genre': d['genre'], 'source': 'discogs',
                    'label': d.get('label'), 'year': d.get('year')}
    except Exception as e:  # noqa: BLE001 - servicio externo, hay fallback
        logger.warning(f"  [Genero] Discogs no disponible ({type(e).__name__}): {e}")
    try:
        m = genre_detector.get_musicbrainz_info(artist, title)
        if m and m.get('genre'):
            logger.info(f"  [Genero] MusicBrainz: {m['genre']}")
            return {'genre': m['genre'], 'source': 'musicbrainz'}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"  [Genero] MusicBrainz no disponible ({type(e).__name__}): {e}")
    logger.info("  [Genero] ni Discogs ni MusicBrainz lo conocen")
    return None


def _cupo_de_limpiar(device_id: Optional[str]) -> Optional[dict]:
    """El cupo de «Limpiar metadata» de la cuenta de este aparato:
    {usadas, cupo, pro, lleno}. Cuenta las llamadas de HOY de TODOS sus
    aparatos (vincular no da otro cupo). Pro amplía el cupo; con
    `PRO_DECIDE_EL_SERVIDOR` apagado, todos tienen el de Pro (como Escuchar).
    None = no se capa por cuenta: sin aparato, en un motor local (con su token
    paga el DJ; sin él, los cupos los pone Render) o si contar falla (el techo
    total, `LIMPIAR_AUDD_TOTAL_DIA`, sigue). Va en el hilo del análisis."""
    if not device_id or IS_LOCAL_ENGINE:
        return None
    try:
        usadas = db.llamadas_de_limpiar_hoy(aparatos_de_la_misma_cuenta(device_id))
    except Exception as e:  # noqa: BLE001 - contar nunca tumba el análisis
        logger.warning(f"[AudD-limpiar] no se pudo contar el cupo: {e}")
        return None
    pro = (not _pro.decide_el_servidor()) or _pro.es_pro(device_id)
    cupo = LIMPIAR_AUDD_DIA_PRO if pro else LIMPIAR_AUDD_DIA
    lleno = usadas >= cupo
    if lleno:
        logger.info(f"[AudD-limpiar] cupo lleno device={device_id[:8]} "
                    f"usadas={usadas} cupo={cupo} pro={pro}")
    return {'usadas': usadas, 'cupo': cupo, 'pro': pro, 'lleno': lleno}


def _lo_del_cupo_de_limpiar(ident: dict) -> dict:
    """Lo que dice la respuesta de /analyze del cupo de «Limpiar»: el
    motivo y el booleano de siempre si se llenó (los clientes publicados solo
    leen esos), y el cupo entero para el aviso de Pro."""
    c = ident.get('cupo_de_limpiar')
    if not c:
        return {}
    fuera = {'cupo_de_limpiar': {k: c[k] for k in ('usadas', 'cupo', 'pro')}}
    if c.get('lleno'):
        fuera['audd_skipped_reason'] = f"daily cap (cuenta {c['usadas']}/{c['cupo']})"
        fuera['audd_daily_cap_reached'] = True
    return fuera


def _identidad_y_genero(file_path: str, fingerprint: Optional[str],
                        duration: float, id3_data: dict,
                        original_filename: Optional[str],
                        force_audd: bool = False,
                        device_id: Optional[str] = None,
                        con_audd: bool = True) -> dict:
    """Quién es el tema y de qué género: lo mismo para los dos caminos de
    /analyze (el corto y el chunked repetían el bloque entero).

    Orden: etiquetas -> nombre del fichero (`_resolver_identidad`) ->
    identidad del cluster (solo con basura: ahorra AudD) -> AudD (solo con
    basura, con presupuesto) -> Discogs / MusicBrainz con lo que haya salido
    (`_genero_por_identidad`) -> género de la etiqueta. `genre` None = el que
    midió el DSP.

    `con_audd=False` no llama a AudD nunca (la puesta al día de lo ya
    analizado: el nombre no cambia y no hay presupuesto que gastar).
    """
    from audd_helper import is_garbage_metadata
    label = id3_data.get('label')
    year = id3_data.get('year')
    artist_name, title_name = _resolver_identidad(id3_data, file_path, original_filename)

    # QUIÉN ES ESTE FICHERO, SI YA SE SABE (`identidad_verificada`, desde el
    # 2026-10-07): Shazam lo verificó con dos trozos en la pasada de un Mac,
    # este fichero o otra copia del mismo sonido. Con nombre basura, o en un
    # «Limpiar con AudD» (`force_audd`), es la respuesta que daría AudD, y no
    # se paga. Con un nombre limpio no se toca (lo que se ve lo decide el
    # cliente, `origenDelNombre`), pero su ISRC sí vale.
    verificada = None
    if fingerprint:
        try:
            verificada = db.identidad_verificada_de(fingerprint)
        except Exception as e:  # noqa: BLE001 - best-effort, como el cluster
            logger.warning(f"[Identidad] consulta fallo (no critico): {e}")
    # Una copia NUEVA (otros bytes) no tiene fila: ni su huella ni su cluster
    # salen por `identidad_verificada_de`. Si hace falta la identidad (nombre
    # basura o «Limpiar con AudD»), se saca el cluster del AUDIO, que es justo
    # el caso del ahorro: el segundo DJ con el mismo tema mal etiquetado.
    if verificada is None and (force_audd or is_garbage_metadata(artist_name, title_name)):
        verificada = _verificada_del_sonido(file_path, duration)
    ya_se_sabe = bool(verificada) and (
        force_audd or is_garbage_metadata(artist_name, title_name))
    if ya_se_sabe:
        artist_name, title_name = verificada['artist'], verificada['title']
        logger.info(f"[AudD-skip] identidad verificada "
                    f"({'este fichero' if verificada.get('exacta') else 'su cluster'}): "
                    f"{artist_name} - {title_name}")
        if con_audd and AUDD_AUTO_ENABLED and hay_audd(AUDD_API_TOKEN):
            _audd_no_hizo_falta('limpiar' if force_audd else 'identidad')

    # AHORRO AudD (memoria colectiva por SONIDO): si otra copia del mismo audio
    # ya tiene identidad limpia en el cluster (rekordbox / AudD previo de otro
    # usuario), la heredamos y NOS SALTAMOS AudD — el trigger de abajo vera
    # metadata ya utilizable y no dispara. Solo cuando la metadata local sigue
    # siendo basura y no es una peticion force del usuario.
    if AUDD_AUTO_ENABLED and not force_audd and not ya_se_sabe:
        if is_garbage_metadata(artist_name, title_name):
            _inherited = _cluster_clean_identity(file_path, duration)
            if _inherited:
                artist_name, title_name = _inherited
                logger.info(
                    f"[AudD-skip] identidad heredada del cluster: "
                    f"{artist_name} - {title_name}")
                if con_audd and hay_audd(AUDD_API_TOKEN):
                    _audd_no_hizo_falta('cluster')

    # AudD como ultimo recurso si la identidad sigue siendo basura (con
    # presupuesto y cooldown; con `force_audd`, siempre: «Limpiar con AudD»).
    # Beatport iba por aqui y se elimino (WAF de Cloudflare).
    audd_artwork = None  # portada exacta del match AudD (apple_music/deezer/spotify)
    audd_isrc = None  # el ISRC de la grabacion que AudD identifico (`isrc_de_audd`)
    # «Limpiar metadata» tiene su cupo POR CUENTA (`_cupo_de_limpiar`) y su
    # techo total (`LIMPIAR_AUDD_TOTAL_DIA`); el automático, `AUDD_DAILY_CAP`.
    cupo_de_limpiar = None
    va_audd = (con_audd and AUDD_AUTO_ENABLED and hay_audd(AUDD_API_TOKEN)
               and not ya_se_sabe)
    if va_audd and force_audd:
        cupo_de_limpiar = _cupo_de_limpiar(device_id)
        if cupo_de_limpiar and cupo_de_limpiar['lleno']:
            va_audd = False
    if va_audd:
        try:
            from audd_helper import (enrich_with_audd_if_needed,
                                     download_artwork_from_audd, isrc_de_audd)
            audd_track = enrich_with_audd_if_needed(
                file_path=file_path,
                fingerprint=fingerprint,
                duration=duration,
                artist=artist_name,
                title=title_name,
                api_token=AUDD_API_TOKEN,
                db=db,
                min_duration=AUDD_MIN_DURATION,
                max_duration=AUDD_MAX_DURATION,
                daily_cap=LIMPIAR_AUDD_TOTAL_DIA if force_audd else AUDD_DAILY_CAP,
                cooldown_days=AUDD_COOLDOWN_DAYS,
                force=force_audd,
                device_id=device_id,
                origen='limpiar' if force_audd else None,
            )
            if audd_track:
                audd_isrc = isrc_de_audd(audd_track)
                if audd_track.get('artist'):
                    artist_name = audd_track['artist']
                if audd_track.get('title'):
                    title_name = audd_track['title']
                if not label and audd_track.get('label'):
                    label = audd_track['label']
                if not year and audd_track.get('release_date'):
                    year = audd_track['release_date'][:4]
                # Portada exacta del match AudD (Apple Music/Deezer/Spotify):
                # AudD ya identifico el track preciso, asi que su caratula es la
                # oficial del release — mejor que re-buscar por texto. Gratis
                # (la respuesta ya venia con esos campos). Se usa como candidata
                # preferente en el bloque de ARTWORK de abajo.
                audd_artwork = download_artwork_from_audd(audd_track)
        except Exception as e:
            logger.warning(f"  [AudD-auto] error ({type(e).__name__}): {e}")

    genre = genre_source = None
    _g = _genero_por_identidad(artist_name, title_name)
    if _g:
        genre, genre_source = _g['genre'], _g['source']
        if not label and _g.get('label'):
            label = _g['label']
        if not year and _g.get('year'):
            year = str(_g['year'])
    elif id3_data.get('genre'):
        genre, genre_source = id3_data['genre'], 'id3'
        logger.info(f"  [Genero] ID3 (fallback): {genre}")

    return {
        'artist': artist_name, 'title': title_name,
        'label': label, 'year': year,
        'genre': genre, 'genre_source': genre_source,
        'audd_artwork': audd_artwork,
        # El ISRC de la grabación: el de AudD o, si no, el que verificó Shazam
        # (vale aunque el nombre de las etiquetas sea limpio).
        'audd_isrc': audd_isrc or (verificada or {}).get('isrc'),
        'cupo_de_limpiar': cupo_de_limpiar,
    }


def parse_filename(filename: str) -> dict:
    name = re.sub(r'\.(mp3|wav|flac|m4a)$', '', filename, flags=re.IGNORECASE)
    name = re.sub(r'^\d+[\s\-_.]+', '', name)
    name = re.sub(r'[\[\(][A-Z0-9]+[\]\)]', '', name)
    name = re.sub(r'(?i)\(original mix\)|\[original mix\]', '', name)
    name = re.sub(r'(?i)\(extended\)|\[extended\]', '', name)
    
    artist = None
    title = None
    
    if ' - ' in name:
        parts = name.split(' - ', 1)
        artist = parts[0].strip()
        title = parts[1].strip()
    elif '-' in name and len(name.split('-')) == 2:
        parts = name.split('-', 1)
        artist = parts[0].strip()
        title = parts[1].strip()
    else:
        title = name.strip()
    
    if artist:
        artist = ' '.join(artist.split())
    if title:
        title = ' '.join(title.split())
    
    return {'artist': artist, 'title': title if title else name.strip()}

def detect_structure(y, sr, duration):
    segment_length = int(sr * 8)
    n_segments = len(y) // segment_length
    
    if n_segments == 0:
        return {
            'has_intro': False, 'has_buildup': False, 'has_drop': False,
            'has_breakdown': False, 'has_outro': False, 'sections': []
        }
    
    energies = []
    for i in range(n_segments):
        segment = y[i*segment_length:(i+1)*segment_length]
        energies.append(np.mean(librosa.feature.rms(y=segment)))
    
    energies = np.array(energies)
    avg_energy = np.mean(energies)
    
    has_intro = energies[0] < avg_energy * 0.6 if len(energies) > 0 else False
    has_outro = energies[-1] < avg_energy * 0.6 if len(energies) > 0 else False
    has_drop = np.max(energies) > avg_energy * 1.4 if len(energies) > 0 else False
    has_breakdown = np.min(energies[1:-1]) < avg_energy * 0.5 if len(energies) > 2 else False
    has_buildup = has_drop
    
    sections = []
    for i, e in enumerate(energies):
        section_type = "body"
        if i == 0 and has_intro:
            section_type = "intro"
        elif i == len(energies)-1 and has_outro:
            section_type = "outro"
        elif e > avg_energy * 1.4:
            section_type = "drop"
        elif e < avg_energy * 0.5:
            section_type = "breakdown"
        
        sections.append({
            "type": section_type,
            "start": i * 8.0,
            "end": (i + 1) * 8.0,
            "energy": float(e)
        })
    
    return {
        'has_intro': has_intro, 'has_buildup': has_buildup, 'has_drop': has_drop,
        'has_breakdown': has_breakdown, 'has_outro': has_outro, 'sections': sections
    }

def find_drop_timestamp(y, sr, segments: dict) -> float:
    if not segments['sections']:
        return 30.0
    
    for section in segments['sections']:
        if section['type'] == 'drop':
            return section['start'] + 4.0
    
    max_energy = max(s['energy'] for s in segments['sections'])
    for section in segments['sections']:
        if section['energy'] == max_energy:
            return section['start'] + 4.0
    
    duration = segments['sections'][-1]['end'] if segments['sections'] else 180
    return duration / 3

def get_acousticbrainz_genre(fingerprint=None, artist=None, title=None):
    """AcousticBrainz cerró en 2022. Stub que retorna None para no romper llamadas."""
    return None


# ==================== PREVIEW SNIPPET ====================

import subprocess
import threading
import logging as _logging
from pathlib import Path as PathLib

# Logger dedicado para el módulo de previews. Usa handlers heredados de
# local_engine.py (fichero engine.log junto al binario) cuando corremos
# como engine local detached; en Render van a stdout.
_preview_logger = _logging.getLogger('preview_push')
_preview_logger.setLevel(_logging.INFO)

logger = _logging.getLogger('dj_analyzer')
logger.setLevel(_logging.INFO)

# Asegurar directorio de previews
PathLib(PREVIEWS_DIR).mkdir(parents=True, exist_ok=True)


def _push_preview_to_render(fingerprint: str, local_path: str) -> None:
    """
    Sube el snippet MP3 al Render remoto en cuanto lo genera el engine local.
    Patrón "push at source": evita que el cliente tenga que escanear carpetas
    locales y saltar al sync para que otros dispositivos puedan reproducir.

    Activo solo cuando:
      - LOCAL_ENGINE=true (somos el engine de usuario, no el Render)
      - RENDER_SYNC_URL y SYNC_AUTH_SECRET están configurados (Flutter los
        pasa al lanzar el proceso vía LocalEngineService.start()).

    Silencioso si falla: el siguiente sync manual del cliente lo recuperará
    mediante CloudSyncService._uploadLocalPreviews() (red de seguridad).

    Los logs van vía `_preview_logger` → cuando corremos bajo
    local_engine.py, el handler global escribe en `engine.log` junto al
    binario (Flutter no captura el stdout del engine porque lo lanza
    detached, así que `print` se perdería).
    """
    short_fp = fingerprint[:8] if fingerprint else '--------'
    try:
        if not os.getenv('LOCAL_ENGINE'):
            _preview_logger.debug('[Preview] Push skip: LOCAL_ENGINE no set')
            return
        render_url = (os.getenv('RENDER_SYNC_URL') or '').rstrip('/')
        if not render_url:
            _preview_logger.warning('[Preview] Push skip: RENDER_SYNC_URL vacío')
            return
        if not os.path.exists(local_path):
            _preview_logger.warning(f'[Preview] Push skip: archivo inexistente {local_path}')
            return
        # El endpoint /preview/upload no requiere HMAC (preview_router no
        # lleva dependency de _verify_sync_auth). Se autentica por existencia
        # del fingerprint en la petición — bastante para nuestro uso.
        with open(local_path, 'rb') as fp:
            files = {'file': (f'{fingerprint}.mp3', fp, 'audio/mpeg')}
            resp = requests.post(
                f'{render_url}/preview/upload/{fingerprint}',
                files=files,
                timeout=15,
            )
        if resp.status_code == 200:
            _preview_logger.info(f'[Preview] Push -> Render OK: {short_fp}')
        else:
            body = (resp.text or '')[:200]
            _preview_logger.warning(
                f'[Preview] Push -> Render {resp.status_code}: {short_fp} | {body}'
            )
    except Exception as push_err:
        # Fire-and-forget: no queremos reventar el analyze por esto.
        _preview_logger.error(f'[Preview] Push -> Render error ({short_fp}): {push_err}')


def _push_preview_async(fingerprint: str, local_path: str) -> None:
    """Lanza `_push_preview_to_render` en un thread daemon (no bloquea)."""
    threading.Thread(
        target=_push_preview_to_render,
        args=(fingerprint, local_path),
        daemon=True,
    ).start()


def _push_artwork_to_render(fingerprint: str, local_path: str) -> None:
    """Sube el artwork extraído al Render remoto cuando el engine local
    acaba de cachearlo. Sin esto, los devices que sincronicen desde
    Render verían 404 al pedir `/artwork/{fingerprint}` (las portadas
    se quedaban en el disco local del PC).

    Mismo patrón que `_push_preview_to_render`. Silencioso si falla,
    pero loguea el motivo para diagnosticar (engine.log).
    """
    short_fp = fingerprint[:8] if fingerprint else '--------'
    try:
        if not os.getenv('LOCAL_ENGINE'):
            logger.debug('[Artwork] Push skip: LOCAL_ENGINE no set')
            return
        render_url = (os.getenv('RENDER_SYNC_URL') or '').rstrip('/')
        if not render_url:
            logger.warning('[Artwork] Push skip: RENDER_SYNC_URL vacío')
            return
        if not os.path.exists(local_path):
            logger.warning(f'[Artwork] Push skip: archivo inexistente {local_path}')
            return
        ext = os.path.splitext(local_path)[1].lstrip('.') or 'jpg'
        mime = 'image/jpeg' if ext.lower() in ('jpg', 'jpeg') else 'image/png'
        with open(local_path, 'rb') as fp:
            files = {'file': (f'{fingerprint}.{ext}', fp, mime)}
            resp = requests.post(
                f'{render_url}/artwork/upload/{fingerprint}',
                files=files,
                timeout=15,
            )
        if resp.status_code == 200:
            logger.info(f'[Artwork] Push -> Render OK: {short_fp}')
        else:
            body = (resp.text or '')[:200]
            logger.warning(
                f'[Artwork] Push -> Render {resp.status_code}: {short_fp} | {body}'
            )
    except Exception as push_err:
        logger.error(f'[Artwork] Push -> Render error ({short_fp}): {push_err}')


def _push_artwork_async(fingerprint: str, local_path: str) -> None:
    """Lanza `_push_artwork_to_render` en un thread daemon."""
    threading.Thread(
        target=_push_artwork_to_render,
        args=(fingerprint, local_path),
        daemon=True,
    ).start()

def generate_preview_snippet(
    file_path: str,
    fingerprint: str,
    drop_timestamp: float,
    duration: float,
) -> Optional[str]:
    """
    Genera snippet MP3 de 6s desde el punto más interesante del track.
    
    Formato: MP3 mono, 64kbps, 22050Hz ≈ 48KB por track.
    Incluye fade in (0.3s) y fade out (0.5s) via ffmpeg.
    
    Args:
        file_path: Ruta al archivo de audio temporal
        fingerprint: Hash MD5 del archivo (usado como ID)
        drop_timestamp: Timestamp del drop/punto energético (en segundos)
        duration: Duración total del track (en segundos)
    
    Returns:
        Ruta al snippet generado, o None si falla
    """
    output_path = os.path.join(PREVIEWS_DIR, f"{fingerprint}.mp3")
    
    # Si ya existe, no regenerar
    if os.path.exists(output_path):
        logger.info(f"  [Preview] Ya existe snippet para {fingerprint[:8]}...")
        return output_path
    
    # Calcular punto de inicio: 2s antes del drop para capturar buildup
    start = max(0, drop_timestamp - 2.0)
    # Asegurar que no nos pasamos del final
    if start + 6 > duration:
        start = max(0, duration - 6)
    # Si el track dura menos de 6s, empezar desde 0
    if duration < 6:
        start = 0
    
    try:
        # FFmpeg con ruta absoluta cuando FFMPEG_BIN esta seteado (lo pone
        # local_engine.py). Evita WinError 448 en Windows 11 24H2+ cuando
        # hay reparse points en el PATH. Fallback a 'ffmpeg' para produccion
        # Render donde esta en PATH limpio.
        ffmpeg_bin = os.environ.get('FFMPEG_BIN', 'ffmpeg')
        cmd = [
            ffmpeg_bin, '-y',
            '-ss', str(round(start, 2)),
            '-i', file_path,
            '-t', '6',
            # Solo la primera pista de AUDIO. Sin esto, como la salida es .mp3
            # (contenedor que admite caratula incrustada), ffmpeg selecciona
            # automaticamente tambien "la mejor pista de video" = el APIC del
            # ID3, intenta decodificarlo para re-incrustarlo y, si esa imagen
            # esta corrupta o truncada, ABORTA LA CONVERSION ENTERA:
            #   Error while decoding stream #0:1: Invalid data found ...
            #   Error marking filters as finished | Conversion failed!
            # El audio estaba perfecto; se perdia la preview por la caratula.
            '-map', '0:a:0',
            '-vn',
            '-ac', '1',           # Mono
            '-ab', '64k',         # 64kbps
            '-ar', '22050',       # Sample rate bajo (suficiente para preview)
            '-af', 'afade=t=in:st=0:d=0.3,afade=t=out:st=5.5:d=0.5',  # Fade in/out
            output_path
        ]
        
        run_kwargs = dict(capture_output=True, timeout=15, check=True)
        if sys.platform == 'win32':
            run_kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
        proc_result = subprocess.run(cmd, **run_kwargs)
        
        # Verificar que el archivo se generó y tiene tamaño razonable
        if os.path.exists(output_path):
            size = os.path.getsize(output_path)
            if size > 1000:  # Mínimo 1KB
                print(f"  [Preview] Snippet generado: {fingerprint[:8]}... "
                      f"({size//1024}KB, start={start:.1f}s)")
                return output_path
            else:
                logger.info(f"  [Preview] Snippet demasiado pequeño ({size}B), eliminando")
                os.unlink(output_path)
                return None
        
        return None
        
    except subprocess.TimeoutExpired:
        logger.info(f"  [Preview] Timeout generando snippet para {fingerprint[:8]}...")
        if os.path.exists(output_path):
            os.unlink(output_path)
        return None
    except subprocess.CalledProcessError as e:
        # stderr[:200] solo recoge el banner "ffmpeg version 5.1.8..." y
        # disparaba alertas falsas. Filtramos lineas que parecen error real
        # o caemos al tail. (El viejo preview_generator.py, que seguia el
        # mismo patron, se borro en 2026-08-10 por no usarlo nadie.)
        # _preprocess_audio_for_recognition.
        stderr_msg = e.stderr.decode('utf-8', errors='replace') if e.stderr else ''
        err_lines = [
            ln for ln in stderr_msg.splitlines()
            if ln and (
                ln.lower().startswith('error')
                or 'invalid' in ln.lower()
                or 'no such file' in ln.lower()
                or 'permission denied' in ln.lower()
                or 'failed' in ln.lower()
            )
        ]
        real_err = ' | '.join(err_lines[-3:])[:400] if err_lines else stderr_msg[-400:].strip() or 'unknown'
        logger.error(f"  [Preview] ffmpeg exit {e.returncode}: {real_err}")
        if os.path.exists(output_path):
            os.unlink(output_path)
        return None
    except Exception as e:
        logger.error(f"  [Preview] Error generando snippet: {e}")
        if os.path.exists(output_path):
            os.unlink(output_path)
        return None


# ==================== ANALISIS PRINCIPAL ====================

def robust_audio_load(file_path: str, sr: int = 44100, mono: bool = True):
    """Carga audio resiliente. En Render el libsndfile no decodifica algunos
    mp3 y audioread no encuentra backend (-> NoBackendError / LibsndfileError
    'File does not exist or is not a regular file'). ffmpeg SI esta disponible
    (health lo confirma), asi que si librosa.load falla transcodificamos a WAV
    con ffmpeg y lo leemos con soundfile. Si ffmpeg tampoco puede, el archivo
    es de verdad ilegible y propagamos la excepcion (el middleware la registra
    una vez, no en bucle, porque el track ya no se reintenta sin cambios).
    """
    try:
        with silence_native_stderr():
            return librosa.load(file_path, sr=sr, mono=mono)
    except Exception as e:
        logger.warning(
            f"[decode] librosa.load fallo ({type(e).__name__}: {e}); "
            f"reintentando via ffmpeg->wav"
        )
        import soundfile as sf
        wav_path = file_path + '.dec.wav'
        try:
            subprocess.run(
                ['ffmpeg', '-v', 'error', '-y', '-i', file_path,
                 '-ac', '1' if mono else '2', '-ar', str(sr), wav_path],
                capture_output=True, timeout=180, check=True,
            )
            y, file_sr = sf.read(wav_path, dtype='float32')
            if mono and getattr(y, 'ndim', 1) > 1:
                y = y.mean(axis=1)
            return y, file_sr
        finally:
            if os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass


def analyze_audio(file_path: str, fingerprint: str = None, force_audd: bool = False,
                  original_filename: Optional[str] = None,
                  device_id: Optional[str] = None,
                  con_audd: bool = True) -> AnalysisResult:
    import warnings
    warnings.filterwarnings('ignore')

    # Defensa basica contra cleanup race (ver bug del 14/05 con
    # /tmp/tmpyvolczw6.mp3 desaparecido al llegar a librosa.load).
    # Mejor mensaje + falla rapido sin pasear por audioread/soundfile.
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Archivo a analizar no existe en disco: {file_path}. "
            "Posible cleanup race del tmp_path."
        )

    #  Obtener duracin SIN cargar audio completo
    try:
        with silence_native_stderr():
            duration = librosa.get_duration(path=file_path)
    except Exception:
        # soundfile no soporta mp3 nativo en algunos entornos; ffprobe fallback
        try:
            proc = subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                 '-of', 'csv=p=0', file_path],
                capture_output=True, text=True, timeout=30
            )
            duration = float(proc.stdout.strip() or '0')
        except Exception:
            duration = 0.0

    #  Si el track es largo (>4 min), usar anlisis por chunks
    if CHUNKED_ANALYZER_ENABLED and duration > CHUNK_ANALYSIS_THRESHOLD:
        logger.info(f" Track largo ({duration/60:.1f} min) - Usando anlisis por chunks")
        return analyze_audio_chunked(file_path, fingerprint, duration, force_audd=force_audd,
                                     original_filename=original_filename,
                                     device_id=device_id, con_audd=con_audd)

    # Track corto: anlisis tradicional (carga todo en RAM)
    logger.info(f" Track corto ({duration/60:.1f} min) - Usando anlisis tradicional")
    y, sr = robust_audio_load(file_path, sr=44100, mono=True)

    # Guard: fichero que decodifica a señal VACIA (upload corrupto/truncado).
    # Cortamos ANTES del analisis pesado (BPM, onset, chroma_cqt) — si no,
    # chroma_cqt revienta con "Input signal length=0 is too short for 7-octave
    # CQT" y ademas gastamos CPU en vano. Se clasifica como dato del cliente
    # (WARNING, sin telemetria) en el handler del endpoint.
    if y is None or len(y) == 0:
        raise ValueError(
            "empty_audio_signal: el fichero decodifica a 0 muestras — "
            "corrupto o truncado"
        )

    # ==================== ID3 METADATA ====================
    id3_data = {}
    if ARTWORK_ENABLED:
        id3_data = extract_id3_metadata(file_path)
    
    # BPM
    #
    # `trim=True` (el defecto) recorta los beats debiles del principio y el
    # final, y cuando NINGUNO pasa el umbral librosa hace
    # `beats[valid.min():valid.max()]` sobre un array VACIO y revienta con
    # «zero-size array to reduction operation minimum». Es un fallo suyo, no
    # nuestro: pasa con audio sin percusion, casi silencio o muy corto.
    #
    # Tumbaba el analisis ENTERO —BPM, key, energia, genero, waveform,
    # preview— por no poder recortar unos beats de los bordes. Dos usuarios lo
    # comieron el 2026-08-19 y el track no se analizo nunca. Reintentar sin
    # recorte da el mismo tempo y se salta la funcion que peta.
    #
    # El reintento vive en `beat_track_seguro` (audio_helpers) porque la misma
    # guarda hacia falta en los otros tres sitios que llaman a `beat_track`;
    # repetida cuatro veces se habria quedado desalineada al primer cambio.
    try:
        tempo, beats = beat_track_seguro(y, sr)
    except Exception as e2:  # noqa: BLE001
        # Ni asi. El BPM se queda sin medir —y se DICE, con bpm=0 y
        # bpm_source vacio, en vez de inventar un 120— pero el resto del
        # analisis sigue: la key, la energia y el genero no dependen de los
        # beats.
        logger.warning(f"[BPM] sin beats: {type(e2).__name__}: {e2}")
        tempo, beats = 0.0, np.array([], dtype=int)
    # librosa >=0.10 puede devolver tempo como np.ndarray (ej. array([120.5]))
    # en lugar de un escalar. Normalizar antes de convertir a float.
    if hasattr(tempo, '__iter__'):
        tempo = tempo[0] if len(tempo) > 0 else 0.0
    bpm = float(tempo)
    # Si no se pudo medir, NO se firma como «analysis»: eso afirmaria que el
    # backend lo midio. Se deja la fuente vacia, que es lo que la ficha del
    # cliente sabe leer como «no se sabe» (`bpmSourceKnown`). Un 0 con fuente
    # «analysis» es un valor por defecto pintado como un hecho.
    bpm_source = "analysis" if bpm > 0 else ""
    
    # Usar BPM de ID3 si existe y es razonable
    if id3_data.get('bpm') and 60 < id3_data['bpm'] < 200:
        bpm = id3_data['bpm']
        bpm_source = "id3"
    
    # Confianza, groove y swing: las mismas cuentas en los dos caminos.
    bpm_confidence, groove_score, swing_factor = pulso_de_beats(beats, sr)
    
    # Calcular onset_env una sola vez (se reusa en BPM correction + percussion_density)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    
    # MEJORA 3: Auto-correccion half/double tempo si confianza baja
    if bpm_source == "analysis":
        bpm = try_bpm_double_half(y, sr, bpm, bpm_confidence, onset_env=onset_env)

    # ==================== BEAT GRID ====================
    # Fase, downbeat e intervalo afinado, y con el el BPM si lo midio el DSP
    # (`rejilla_y_bpm`, lo mismo en los dos caminos). La envolvente es la de
    # arriba: `beat_grid.onset_envelope` es `onset_strength` con hop 512, o
    # sea la misma.
    # Las bandas van aquí y no abajo, con el tipo de tema: los graves deciden
    # entre el beat y el contratiempo (`beat_grid._fase_del_bombo`).
    from spectral_classifier import bandas_de_audio
    bandas = bandas_de_audio(y, sr)
    first_beat, beat_interval, bpm = rejilla_y_bpm(
        onset_env, sr / HOP_RASGOS, bpm, bpm_del_dsp=(bpm_source == "analysis"),
        graves=bandas[0] if bandas else None)
    
    # Tonalidad: el croma del tema entero con compresión logarítmica y el
    # perfil `braw` (`tonalidad.tonalidad_del_audio`, desde el 2026-11-10; la
    # misma función en el camino de trozos y en /identify). Hasta ese día era
    # el croma lineal con Krumhansl-Kessler: coincidía con el Rekordbox del
    # owner en un 44 % de 287 temas, y esto en un 63 %, igual en mayor que en
    # menor (`scripts/medir_tonalidad.py`).
    from tonalidad import tonalidad_del_audio
    tono = tonalidad_del_audio(y, sr)
    # Defensa contra audio degenerado (silencio, croma plano): sin tonalidad
    # medida, 'C' con confianza 0, que el cliente lee como «no fiable». Antes
    # de 2026-05-20 un best_key None petaba con `None + 'm'`.
    if tono is None:
        logger.warning("[Key] sin tonalidad medible (audio plano). "
                       "Fallback a 'C' con confidence=0.")
        tono = {'key': 'C', 'camelot': KEY_TO_CAMELOT['C'], 'confianza': 0.0,
                'margen_modo': 1.0, 'croma': None, 'metodo': None}
    key = tono['key']
    key_source = "analysis"
    camelot = KEY_TO_CAMELOT.get(key, '?')
    key_confidence = tono['confianza'] if tono['confianza'] > 0 else 0.5
    if tono['metodo'] is None:
        key_confidence = 0.0
    croma_del_tema = tono['croma']
    tonalidad_metodo = tono['metodo']

    # Confianza mayor/menor: si la diferencia es minima, marcar como baja
    # para que Beatport/ID3 tengan prioridad
    if tono['margen_modo'] < 0.05:
        key_confidence = min(key_confidence, 0.55)  # Baja confianza en modo
        logger.info(f"   Key: {key} ({camelot}) [modo ambiguo: margen={tono['margen_modo']:.3f}]")
    
    # Usar Key de ID3 solo si existe y es vlido
    # normalize_musical_key traga bemoles (Rekordbox/Mixed In Key escriben
    # 'Bbm', no 'A#m'), modos en palabra ('F min') y Camelot/Open Key directo.
    # Antes solo se probaba KEY_TO_CAMELOT tal cual, asi que la tonalidad que
    # el usuario habia currado en Rekordbox se descartaba EN SILENCIO y ganaba
    # nuestro DSP: de ahi que la key no coincidiera con la de Rekordbox.
    id3_norm = normalize_musical_key(id3_data.get('key'))
    if id3_norm:
        key, camelot = id3_norm
        key_source = "id3"
    
    # Energía: nivel DJ 1-10 y el principio y el final para mezclar. Las
    # mismas cuentas que el camino por trozos (`energia_del_tema`), que cose
    # este mismo RMS trozo a trozo.
    rms = librosa.feature.rms(y=y)[0]
    energy_raw, energy_dj, mix_energy_start, mix_energy_end = energia_del_tema(rms, sr)
    energy_normalized = energy_dj / 10.0
    logger.info(f"   Energia: raw={energy_raw:.4f} -> DJ level {energy_dj}")
    
    # Structure
    segments = detect_structure(y, sr, duration)
    
    # Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    # Las voces NO se miden: `detect_vocals_improved` decia que si a cualquier
    # tema con agudos (dos de cinco instrumentales sinteticos, sin una sola
    # voz, salian «con voces»: sus cuatro criterios —centroide, planitud,
    # variacion y cruces por cero— los cumple casi cualquier musica). El
    # camino por trozos ya la tenia apagada por eso; ahora ninguno la usa
    # (2026-10-06).
    has_vocals = False

    low_freq_energy = np.mean(np.abs(y[:int(sr*10)]))
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    # Tipo, graves, pads, percusion y genero: las mismas cuentas que el camino
    # por trozos (`rasgos_espectrales`), con el tema entero.
    _rasgos = rasgos_espectrales(
        bpm=bpm, energy_normalized=energy_normalized, segments=segments,
        duration=duration, onset_env=onset_env,
        spectral_centroid=spectral_centroid, rolloff=rolloff,
        bandas=bandas,
        graves_si_falla=low_freq_energy > energy_raw * 0.8)
    track_type = _rasgos['track_type']
    track_type_confidence = _rasgos['track_type_confidence']
    track_type_alternatives = _rasgos['track_type_alternatives']
    has_heavy_bass = _rasgos['has_heavy_bass']
    has_pads = _rasgos['has_pads']
    percussion_density = _rasgos['percussion_density']
    genre = _rasgos['genre']
    genre_source = "spectral_analysis"

    # ==================== IDENTIDAD Y GENERO ====================
    # Etiquetas -> nombre del fichero -> cluster -> AudD, y con eso Discogs /
    # MusicBrainz. Los dos caminos de /analyze pasan por el mismo sitio.
    _ident = _identidad_y_genero(file_path, fingerprint, duration, id3_data,
                                 original_filename, force_audd, device_id,
                                 con_audd=con_audd)
    artist_name, title_name = _ident['artist'], _ident['title']
    label, year = _ident['label'], _ident['year']
    audd_artwork, audd_isrc = _ident['audd_artwork'], _ident['audd_isrc']
    if _ident['genre']:
        genre, genre_source = _ident['genre'], _ident['genre_source']

    drop_time = find_drop_timestamp(y, sr, segments)
    
    # ==================== CUE POINTS ====================
    cue_points = []
    if ARTWORK_ENABLED:
        cue_points = detect_cue_points(y, sr, duration, segments)

    # ==================== ARTWORK ====================
    artwork_embedded = False
    artwork_url = None
    artwork_source = None

    # Quien gana, en `elegir_portada`: la del FICHERO, salvo la exacta de
    # AudD. Antes se preferia la de internet si pesaba mas, sin comprobar
    # que fuera de ese tema (auditoria de portadas, 2026-09-26).
    if ARTWORK_ENABLED and fingerprint:
        portada, artwork_embedded, artwork_source = elegir_portada(
            file_path, artist_name, title_name, audd_artwork)
        if portada:
            saved_filename = save_artwork_to_cache(
                fingerprint, portada['data'], portada['mime_type']
            )
            artwork_url = f"{BASE_URL}/artwork/{fingerprint}"
            _push_artwork_async(
                fingerprint, os.path.join(ARTWORK_CACHE_DIR, saved_filename)
            )
            logger.info(f"   Artwork {artwork_source}: {portada.get('size', 0)} bytes")
        else:
            logger.info("   Sin artwork")

    # ==================== TRACK TYPE: defaults + guards ====================
    track_type_source = 'waveform'
    # Guard: asegurar que track_type / confidence / alternatives existen
    # (por si classify_track_type fallo arriba).
    try:
        track_type
    except NameError:
        track_type = 'peak_time'
    try:
        track_type_confidence
    except NameError:
        track_type_confidence = 0.5
    try:
        track_type_alternatives
    except NameError:
        track_type_alternatives = []

    # ==================== TRACK TYPE: COMMUNITY CONSENSUS (Fase 2) ====================
    # Si NO hay Beatport hint, probar consensus comunitario. Si motor local,
    # pregunta a Render via HTTP (timeout 2s). Si Render no responde o no hay
    # consensus, fallback al algoritmico que ya estaba.
    if track_type_source != 'beatport' and fingerprint:
        try:
            community = (_fetch_community_track_type(fingerprint)
                         if IS_LOCAL_ENGINE
                         else db.get_track_type_consensus(fingerprint))
            if community:
                logger.info(
                    f"  [Community] Track type consensus override: "
                    f"{track_type} -> {community['type']} ({community['votes']} votos)"
                )
                track_type = community['type']
                track_type_source = 'community'
                track_type_confidence = 1.0
                track_type_alternatives = [
                    {'type': community['type'], 'score': float(community['votes'])}
                ]
        except Exception as e:
            logger.debug(f"  [Community] Consensus check fallo: {e}")

    # ==================== GENRE / KEY: COMMUNITY CONSENSUS (Fase 4) ====================
    # Solo aplica si la fuente no es ya autoritativa (beatport / id3 fuerte).
    # Cascada general: beatport > id3 > community > algoritmico/spectral.
    # Si community consensus existe y la fuente actual no es beatport, override.
    if fingerprint:
        # Genre
        if genre_source != 'beatport':
            try:
                cm_genre = (_fetch_community_override(fingerprint, 'genre')
                            if IS_LOCAL_ENGINE
                            else db.get_community_consensus(fingerprint, 'genre'))
                if cm_genre:
                    logger.info(
                        f"  [Community] Genre consensus override: "
                        f"{genre} -> {cm_genre['value']} ({cm_genre['votes']} votos)"
                    )
                    genre = cm_genre['value']
                    genre_source = 'community'
            except Exception as e:
                logger.debug(f"  [Community] Genre consensus fallo: {e}")
        # Key + camelot (derivado de key via KEY_TO_CAMELOT)
        if key_source != 'beatport' and key_source != 'id3':
            try:
                cm_key = (_fetch_community_override(fingerprint, 'key')
                          if IS_LOCAL_ENGINE
                          else db.get_community_consensus(fingerprint, 'key'))
                if cm_key:
                    new_key = cm_key['value']
                    new_camelot = KEY_TO_CAMELOT.get(new_key)
                    if new_camelot:  # Solo override si la key es mapeable
                        logger.info(
                            f"  [Community] Key consensus override: "
                            f"{key} -> {new_key} ({new_camelot}) ({cm_key['votes']} votos)"
                        )
                        key = new_key
                        camelot = new_camelot
                        key_source = 'community'
                        key_confidence = 1.0
            except Exception as e:
                logger.debug(f"  [Community] Key consensus fallo: {e}")

    # Fix 2026-05-13: usar title_name/artist_name (enriquecidos por AudD
    # auto-trigger si se disparo) en vez de id3_data.get(...) crudo. Antes
    # AudD identificaba el track, actualizaba artist_name/title_name local,
    # Discogs corria con ellos (genre correcto) pero la respuesta JSON
    # devolvia los basura originales ("Unknown"/"Track 01") porque se leia
    # de id3_data en este return. Verificado en test ficticio con Oxia -
    # Domino renombrado a track01.mp3 (audd success=1 pero artist="Unknown"
    # en la respuesta).
    return AnalysisResult(
        title=title_name or id3_data.get('title'),
        artist=artist_name or id3_data.get('artist'),
        album=id3_data.get('album'),
        label=label,
        year=year,
        # El de las etiquetas, y si no trae, el que dio AudD al identificar el
        # audio: con el, Escuchar encuentra la ficha y la huella del fichero.
        isrc=id3_data.get('isrc') or audd_isrc,
        duration=duration,
        bpm=bpm,
        bpm_confidence=bpm_confidence,
        bpm_source=bpm_source,
        key=key,
        camelot=camelot,
        key_confidence=key_confidence,
        key_source=key_source,
        croma=croma_del_tema,
        tonalidad_metodo=tonalidad_metodo,
        energy_raw=energy_raw,
        energy_normalized=energy_normalized,
        energy_dj=energy_dj,
        groove_score=groove_score,
        swing_factor=swing_factor,
        has_intro=segments['has_intro'],
        has_buildup=segments['has_buildup'],
        has_drop=segments['has_drop'],
        has_breakdown=segments['has_breakdown'],
        has_outro=segments['has_outro'],
        structure_sections=segments['sections'],
        track_type=track_type,
        track_type_source=track_type_source,
        track_type_confidence=track_type_confidence,
        track_type_alternatives=track_type_alternatives,
        genre=genre,
        genre_source=genre_source,
        has_vocals=has_vocals,
        has_heavy_bass=has_heavy_bass,
        has_pads=has_pads,
        percussion_density=percussion_density,
        mix_energy_start=mix_energy_start,
        mix_energy_end=mix_energy_end,
        drop_timestamp=drop_time,
        cue_points=cue_points,
        first_beat=first_beat,
        beat_interval=beat_interval,
        artwork_embedded=artwork_embedded,
        artwork_url=artwork_url,
        **_lo_del_cupo_de_limpiar(_ident),
    )

def analyze_audio_chunked(file_path: str, fingerprint: str, duration: float, force_audd: bool = False,
                          original_filename: Optional[str] = None,
                          device_id: Optional[str] = None,
                          con_audd: bool = True) -> AnalysisResult:
    """
    Analiza tracks largos por chunks para reducir uso de RAM.
    Usado automticamente para tracks > 4 minutos.
    """
    import gc
    
    # ==================== ID3 METADATA ====================
    # Antes del analisis: el BPM de las etiquetas manda como en el camino corto
    # (sin doble/mitad, sin afinarlo con la rejilla), y el tipo de track y el
    # genero espectral se calculan con el.
    id3_data = {}
    if ARTWORK_ENABLED:
        id3_data = extract_id3_metadata(file_path)

    # Crear analizador por chunks
    analyzer = get_chunked_analyzer(chunk_duration=60)
    
    # Ejecutar anlisis chunked: BPM, rejilla, groove, tipo, graves, pads y
    # genero con las mismas cuentas que el camino corto (`rasgos_del_tema`).
    result = analyzer.full_analysis(file_path, bpm_etiqueta=id3_data.get('bpm'))
    
    # Limpiar memoria
    del analyzer
    gc.collect()

    bpm = result['bpm']
    bpm_source = result['bpm_source']
    
    key = result['key']
    camelot = result['camelot']
    key_source = result['key_source']
    # Mismo normalizador que la ruta no-chunked (ver comentario alli).
    id3_norm = normalize_musical_key(id3_data.get('key'))
    if id3_norm:
        key, camelot = id3_norm
        key_source = "id3"
    
    # ==================== IDENTIDAD Y GENERO ====================
    # La misma cascada que el camino corto (`_identidad_y_genero`). Sin
    # Discogs/MusicBrainz/etiqueta, el genero espectral del analisis, como en
    # el corto (hasta el 2026-10-06 era «Electronic» fijo).
    genre = result.get('genre') or "Electronic"
    genre_source = "spectral_analysis"
    _ident = _identidad_y_genero(file_path, fingerprint, duration, id3_data,
                                 original_filename, force_audd, device_id,
                                 con_audd=con_audd)
    artist_name, title_name = _ident['artist'], _ident['title']
    label, year = _ident['label'], _ident['year']
    audd_artwork, audd_isrc = _ident['audd_artwork'], _ident['audd_isrc']
    if _ident['genre']:
        genre, genre_source = _ident['genre'], _ident['genre_source']

    # ==================== ARTWORK ====================
    # Misma decision que en el flow no-chunked: `elegir_portada`.
    artwork_embedded = False
    artwork_url = None

    if ARTWORK_ENABLED and fingerprint:
        portada, artwork_embedded, _fuente = elegir_portada(
            file_path, artist_name, title_name, audd_artwork)
        if portada:
            saved_filename = save_artwork_to_cache(
                fingerprint, portada['data'], portada['mime_type']
            )
            artwork_url = f"{BASE_URL}/artwork/{fingerprint}"
            _push_artwork_async(
                fingerprint, os.path.join(ARTWORK_CACHE_DIR, saved_filename)
            )
            logger.info(f"   Artwork {_fuente}: {portada.get('size', 0)}b")
    
    # ==================== TRACK TYPE ====================
    track_type = result['track_type']
    track_type_source = 'waveform'
    # Chunked analyzer (chunked_analyzer.py) ya devuelve confidence + alternatives
    # con el mismo shape Fase 1; si por algún motivo no estan, default a neutro.
    track_type_confidence = result.get('track_type_confidence', 0.5)
    track_type_alternatives = result.get('track_type_alternatives', [])

    # ==================== TRACK TYPE: COMMUNITY CONSENSUS (Fase 2) ====================
    # Ver flujo no-chunked para detalle. Mismo patron aqui.
    if track_type_source != 'beatport' and fingerprint:
        try:
            community = (_fetch_community_track_type(fingerprint)
                         if IS_LOCAL_ENGINE
                         else db.get_track_type_consensus(fingerprint))
            if community:
                logger.info(
                    f"  [Community] Track type consensus override: "
                    f"{track_type} -> {community['type']} ({community['votes']} votos)"
                )
                track_type = community['type']
                track_type_source = 'community'
                track_type_confidence = 1.0
                track_type_alternatives = [
                    {'type': community['type'], 'score': float(community['votes'])}
                ]
        except Exception as e:
            logger.debug(f"  [Community] Consensus check fallo: {e}")

    # ==================== GENRE / KEY: COMMUNITY CONSENSUS (Fase 4, chunked) ====================
    if fingerprint:
        if genre_source != 'beatport':
            try:
                cm_genre = (_fetch_community_override(fingerprint, 'genre')
                            if IS_LOCAL_ENGINE
                            else db.get_community_consensus(fingerprint, 'genre'))
                if cm_genre:
                    logger.info(
                        f"  [Community] Genre consensus override (chunked): "
                        f"{genre} -> {cm_genre['value']} ({cm_genre['votes']} votos)"
                    )
                    genre = cm_genre['value']
                    genre_source = 'community'
            except Exception as e:
                logger.debug(f"  [Community] Genre consensus fallo: {e}")
        if key_source != 'beatport' and key_source != 'id3':
            try:
                cm_key = (_fetch_community_override(fingerprint, 'key')
                          if IS_LOCAL_ENGINE
                          else db.get_community_consensus(fingerprint, 'key'))
                if cm_key:
                    new_key = cm_key['value']
                    new_camelot = KEY_TO_CAMELOT.get(new_key)
                    if new_camelot:
                        logger.info(
                            f"  [Community] Key consensus override (chunked): "
                            f"{key} -> {new_key} ({new_camelot})"
                        )
                        key = new_key
                        camelot = new_camelot
                        key_source = 'community'
            except Exception as e:
                logger.debug(f"  [Community] Key consensus fallo: {e}")

    # ==================== RESULTADO ====================
    # Fix 2026-05-13: mismo bug que en analyze_audio — usar title_name/
    # artist_name (enriquecidos por AudD) en vez de id3_data crudo.
    return AnalysisResult(
        title=title_name or id3_data.get('title'),
        artist=artist_name or id3_data.get('artist'),
        album=id3_data.get('album'),
        label=label,
        year=year,
        # El de las etiquetas, y si no trae, el que dio AudD al identificar el
        # audio: con el, Escuchar encuentra la ficha y la huella del fichero.
        isrc=id3_data.get('isrc') or audd_isrc,
        duration=duration,
        bpm=bpm,
        bpm_confidence=result['bpm_confidence'],
        bpm_source=bpm_source,
        key=key,
        camelot=camelot,
        key_confidence=result['key_confidence'],
        key_source=key_source,
        croma=result.get('croma'),
        tonalidad_metodo=result.get('tonalidad_metodo'),
        energy_raw=result['energy_raw'],
        energy_normalized=result['energy_normalized'],
        energy_dj=result['energy_dj'],
        groove_score=result['groove_score'],
        swing_factor=result['swing_factor'],
        has_intro=result['has_intro'],
        has_buildup=result['has_buildup'],
        has_drop=result['has_drop'],
        has_breakdown=result['has_breakdown'],
        has_outro=result['has_outro'],
        structure_sections=result['structure_sections'],
        track_type=track_type,
        track_type_source=track_type_source,
        track_type_confidence=track_type_confidence,
        track_type_alternatives=track_type_alternatives,
        genre=genre,
        genre_source=genre_source,
        has_vocals=result['has_vocals'],
        has_heavy_bass=result['has_heavy_bass'],
        has_pads=result['has_pads'],
        percussion_density=result['percussion_density'],
        mix_energy_start=result['mix_energy_start'],
        mix_energy_end=result['mix_energy_end'],
        drop_timestamp=result['drop_timestamp'],
        cue_points=result['cue_points'],
        first_beat=result['first_beat'],
        beat_interval=result['beat_interval'],
        artwork_embedded=artwork_embedded,
        artwork_url=artwork_url,
        **_lo_del_cupo_de_limpiar(_ident),
    )    

def _is_cached_analysis_valid(analysis_json: dict) -> bool:
    """
    Sanity check del payload `analysis_json` recuperado de la BD antes
    de devolverlo como `AnalysisResult` desde el cache-hit.

    Visto en produccion 2026-05-20: tracks con `analysis_json='{}'` o
    con un payload anidado raro (`{"id": "...", "analysis_json": "{}"}`)
    devolvian un dict sin los campos requeridos y `AnalysisResult(**d)`
    petaba con `ValidationError` de 19 campos missing → 500 al user.

    Solo exigimos los campos OBLIGATORIOS (sin default) del AnalysisResult de
    este modulo: `bpm` y `duration`. El resto (bpm_confidence, key_confidence,
    estructura, cues...) llevan default, asi que AnalysisResult(**analysis_json)
    reconstruye sin petar aunque falten. Exigir los *_confidence aqui (como
    hacia la version previa) rechazaba de mas las filas legitimas que llegaron
    via /cache-analysis del motor local — traen bpm/key/duration pero
    historicamente no aplanaban los confidence — disparando "[Cache] corrupto"
    + un re-analisis inutil en Render. Se valida no-None (no solo presencia)
    para cubrir el caso de un bpm/duration explicito a None.
    """
    if not isinstance(analysis_json, dict) or not analysis_json:
        return False
    required = ('bpm', 'duration')
    return all(analysis_json.get(k) is not None for k in required)


# ==================== ENDPOINTS PRINCIPALES ====================

@app.post("/analyze", response_model=AnalysisResult)
async def analyze_track(
    request: Request,
    file: UploadFile = File(...),
    force: bool = Query(False, description="Forzar reanalisis ignorando cache"),
    force_audd: bool = Query(
        False,
        description="Forzar AudD aunque metadata sea utilizable y saltar cooldown 7d. "
                    "Implica force=true porque el cache existente ya tiene metadata "
                    "que el usuario quiere reemplazar. Daily cap se respeta.",
    ),
):
    result = await _analizar(request, file, force, force_audd)
    if isinstance(result, AnalysisResult):
        await run_in_threadpool(_mejorar_con_la_comunidad, result)
        # Quien sube un tema ya analizado también lo tiene: cuenta como un DJ
        # más en la popularidad (ver `registrar_analista`). En el motor local
        # no: su BD no es la de la comunidad, y lo suyo llega a Render por
        # `/cache-analysis`.
        huella = getattr(result, 'fingerprint', None)
        analista = request.headers.get('X-Device-Id') or ''
        if not IS_LOCAL_ENGINE and huella and analista:
            try:
                await run_in_threadpool(db.registrar_analista, huella, analista)
            except Exception as e:  # noqa: BLE001 - contar nunca tumba /analyze
                logger.warning(f"[Popularidad] registrar analista fallo: {e}")
            # Y si le llega lo que dice el programa de DJ de otro, se apunta
            # (ver `apuntar_lo_importado_recibido`).
            await run_in_threadpool(
                _apuntar_lo_importado_recibido, analista, {huella: result})
    return result


# ==================== PUESTA AL DÍA DE LO YA ANALIZADO ====================
# Las reglas y el interruptor viven en `puesta_al_dia.py`.

class PeticionDePuestaAlDia(BaseModel):
    fingerprints: List[str]
    # Los motivos que sabe rehacer el cliente. Sin él, los de siempre
    # (`closing`, `trozos`): un cliente anterior al 2026-11-10 rehacía un tema
    # por `tonalidad` sin tomarla y lo daba por puesto al día.
    entiende: Optional[List[str]] = None


_tope_de_la_puesta_al_dia = puesta_al_dia.TopeDiario()


@app.post("/puesta-al-dia/candidatos")
async def candidatos_para_poner_al_dia(peticion: PeticionDePuestaAlDia):
    """De un lote de huellas (500 como mucho), cuáles hay que rehacer y por
    qué (`closing`, `trozos`, `tonalidad`: ver `puesta_al_dia.motivos`). Con
    el interruptor apagado (`PUESTA_AL_DIA` sin poner) dice `activa: false` y
    ninguna: el cliente no rehace nada."""
    if len(peticion.fingerprints) > 500:
        raise HTTPException(400, "Como mucho 500 huellas por petición")
    desde = puesta_al_dia.corte()
    respuesta = {
        'activa': desde is not None,
        'corte': desde,
        'tope_diario_render': puesta_al_dia.tope_render(),
        'candidatos': {},
    }
    if desde is None:
        return respuesta
    huellas = [h for h in peticion.fingerprints if h]
    filas = await run_in_threadpool(
        db.filas_por_huella, huellas, puesta_al_dia.COLUMNAS)
    for h in huellas:
        fila = filas.get(h)
        m = puesta_al_dia.motivos(
            fila, desde,
            entiende=peticion.entiende or puesta_al_dia.MOTIVOS_DE_SIEMPRE,
        ) if fila else []
        if m:
            respuesta['candidatos'][h] = m
    return respuesta


@app.post("/puesta-al-dia/analizar", response_model=AnalysisResult)
async def analizar_para_poner_al_dia(request: Request,
                                     file: UploadFile = File(...)):
    """El DSP de HOY sobre un tema ya analizado, y nada más.

    A diferencia de `/analyze`: no mira ninguna caché, no llama a AudD (el
    nombre no cambia), no guarda la fila, no saca portada, preview ni huella
    acústica, no cuenta popularidad y no le aplica la comunidad. El cliente
    toma de aquí solo los rasgos del DSP (energía, tipo, género, graves…) y
    deja lo suyo. En Render, con el interruptor encendido y con tope diario
    por aparato; en el motor local, siempre (es el ordenador del DJ)."""
    check_rate_limit(get_client_ip(request))
    if not IS_LOCAL_ENGINE:
        if puesta_al_dia.corte() is None:
            raise HTTPException(409, "La puesta al día está apagada")
        aparato = (request.headers.get('X-Device-Id')
                   or get_client_ip(request) or '?')
        if not _tope_de_la_puesta_al_dia.apuntar(
                aparato, puesta_al_dia.tope_render()):
            raise HTTPException(429, "Tope diario de la puesta al día")
    tmp_path = await _recibir_audio(file)
    try:
        async with _get_analysis_semaphore():
            return await run_in_threadpool(
                analyze_audio,
                tmp_path,
                None,  # sin huella: ni portada ni comunidad (ver arriba)
                force_audd=False,
                original_filename=file.filename,
                device_id=request.headers.get('X-Device-Id'),
                con_audd=False,
            )
    except Exception as e:  # noqa: BLE001
        _emsg = str(e).lower()
        ilegible = (
            isinstance(e, subprocess.CalledProcessError)
            or _emsg.startswith('empty_audio_signal')
            or (type(e).__name__ == 'ParameterError'
                and ('length=0' in _emsg or 'too short' in _emsg)))
        if ilegible:
            # Del fichero, no del servidor: el cliente no lo vuelve a pedir.
            raise HTTPException(422, "Audio ilegible")
        logger.error(f"[PuestaAlDia] fallo analizando {file.filename!r}: "
                     f"{type(e).__name__}: {e}", exc_info=True)
        raise HTTPException(500, "No se pudo analizar")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


async def _recibir_audio(file: UploadFile) -> str:
    """Valida lo subido y lo escribe a un temporal en bloques; devuelve la
    ruta. Lo comparten `/analyze` y `/puesta-al-dia/analizar`."""
    #  Validacin mejorada de archivo
    if not file.filename:
        raise HTTPException(400, "No se proporcion archivo")

    # AppleDouble (`._nombre`): macOS crea estos sidecars de resource-fork por
    # cada fichero en volumenes NTFS/FAT (HDD tipico). NO son audio, pero llevan
    # la MISMA extension (`._Abilene.m4a`) → pasan el filtro de extension de
    # abajo y al decodificarlos revientan con CalledProcessError tras gastar un
    # ciclo entero librosa->ffmpeg, que en el single-worker bloquea el
    # threadpool. El cliente nuevo ya los filtra (desktop_import_handler.
    # _isAudioFile), pero clientes viejos los siguen subiendo. Defensa en
    # profundidad: rechazar ANTES de tocar disco/decodificar.
    if os.path.basename(file.filename).startswith("._"):
        raise HTTPException(
            400,
            "Fichero AppleDouble (._*), no es audio real",
        )

    # AIFF (.aiff/.aif) es estandar en el mundo DJ Mac (Serato/Rekordbox lo
    # exportan a saco) y libsndfile lo decodifica nativo; opus/wma los abre
    # ffmpeg (fallback de robust_audio_load). Su ausencia causaba 400s en
    # reales (ej. device con biblioteca AIFF rechazada track a track).
    if not file.filename.lower().endswith(
        ('.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg',
         '.aiff', '.aif', '.opus', '.wma')
    ):
        raise HTTPException(
            400,
            "Formato no soportado. Permitidos: mp3, wav, flac, m4a, aac, "
            "ogg, aiff, aif, opus, wma",
        )

    # Upload streaming a disco en bloques de 1 MB. ANTES hacíamos
    # `content = await file.read()` que chupaba hasta 100 MB en RAM de golpe
    # — con 512 MB de Render + librosa + chunked_analyzer nos llevaba a OOM
    # en tracks largos. Ahora el pico en memoria durante el upload es ~1 MB.
    # El análisis posterior ya usa chunked_analyzer para tracks >4 min.
    max_size = MAX_UPLOAD_BYTES  # techo compartido con /identify y /recognize
    min_size = 1000
    total_bytes = 0
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=os.path.splitext(file.filename)[1],
    ) as tmp:
        tmp_path = tmp.name
        while True:
            chunk = await file.read(1024 * 1024)  # 1 MB
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_size:
                tmp.close()
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise HTTPException(400, f"Archivo demasiado grande. Máximo: {MAX_UPLOAD_MB} MB")
            tmp.write(chunk)
    if total_bytes < min_size:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise HTTPException(400, "Archivo demasiado pequeño o corrupto")
    return tmp_path


def _aplicar_el_consenso(result, consensus: dict) -> None:
    """Lo que corrigieron a mano los DJs (tabla `corrections`), sobre el BPM,
    la tonalidad y la energía de un análisis nuevo. `consensus` es lo de
    `db.get_all_consensus`: `{campo: (valor, votos)}`, un voto por cuenta.

      1 o 2 cuentas: no se aplica.
      3 o más (`MIN_CUENTAS_CAMBIO_MANUAL`): se aplica, salvo sobre lo que
        dice un programa de DJ.
      5 o más: también sobre eso.

    Un valor que no se entiende o que no puede ser no se aplica, y **la
    tonalidad se pone con su Camelot**: hasta el 2026-12-26 se cambiaba solo la
    tonalidad, y el tema se guardaba con «Am» y el Camelot de la que midió el
    DSP, que es el número con el que se ordena y se mezcla."""
    def manda(campo, fuente):
        valor, votos = consensus.get(campo) or (None, 0)
        if votos >= 5 or (votos >= MIN_CUENTAS_CAMBIO_MANUAL and fuente not in
                          ('rekordbox', 'traktor', 'virtualdj', 'beatport')):
            return valor, votos
        return None, 0

    valor, votos = manda('bpm', result.bpm_source)
    if votos:
        try:
            bpm = float(valor)
        except (TypeError, ValueError):
            bpm = 0.0
        if 40 <= bpm <= 250:  # `nan` no lo cumple
            result.bpm = bpm
            result.bpm_source = f"consensus_{votos}"

    # La tonalidad se vota escrita («Am») o en Camelot («8A»): la misma cosa.
    for campo in ('key', 'camelot'):
        valor, votos = manda(campo, result.key_source)
        key, camelot = normalize_musical_key(valor) or (None, None)
        if key:
            result.key = key
            result.camelot = camelot or get_camelot(key)
            result.key_source = f"consensus_{votos}"
            break

    valor, votos = manda('energy', None)
    if votos:
        try:
            energia = float(valor)
        except (TypeError, ValueError):
            energia = 0.0
        if 1 <= energia <= 10:
            result.energy_dj = int(energia)


async def _analizar(request: Request, file: UploadFile, force: bool,
                    force_audd: bool):
    """El cuerpo de /analyze. Tiene cinco salidas (acierto por nombre, por
    huella, fallback a Render, análisis nuevo y el de emergencia), y por eso
    lo común a todas va en `analyze_track`, que lo envuelve.

    EL EVENT LOOP NO SE TOCA. Render corre UN proceso de uvicorn (`Procfile`),
    así que lo que bloquea aquí bloquea a todos: el sync, la comunidad y
    Escuchar esperan detrás. Hasta la auditoría del 2026-10-02 solo el DSP iba
    al threadpool; el MD5 del fichero (hasta 100 MB), `fpcalc` sobre el audio
    entero (`_attach_acoustic`), el preview con ffmpeg y la consulta a Render
    del motor local corrían aquí mismo, segundos por análisis y también en los
    aciertos de caché que curan la huella. Todo lo que lee el fichero, lanza
    un subproceso o sale a la red va por `run_in_threadpool`; lo vigila
    `test_analyze_no_bloquea_el_worker.py`."""
    # force_audd implica force=true: el usuario pidio explicitamente AudD y el
    # registro cacheado debe sobreescribirse con el resultado nuevo.
    if force_audd:
        force = True
    # Rate limiting — /analyze es CPU-bound (librosa) y acepta hasta 100MB,
    # por lo que es un vector de DoS trivial sin limite. Ver AUDIT 2026-04-20 B-H2.
    check_rate_limit(get_client_ip(request))

    # Obtener path original del cliente (para generacion de previews).
    # Validar para mitigar path traversal: solo aceptamos rutas absolutas
    # normalizadas; si el cliente envia algo raro lo descartamos silenciosamente.
    # Ver AUDIT 2026-04-20 B-H3.
    # En Render se IGNORA (desde el 2026-11-12, auditoría L4): la app ya no la
    # manda allí, y quien la mandase estaría eligiendo una ruta del SERVIDOR
    # para pasarla por ffmpeg en el cache-hit sin preview.
    raw_original_path = request.headers.get("X-Original-Path", "")
    if os.getenv('RENDER') or os.getenv('RAILWAY_ENVIRONMENT'):
        raw_original_path = ""
    original_path = ""
    if raw_original_path:
        try:
            normalized = os.path.abspath(raw_original_path)
            # Solo usar la ruta si apunta a un fichero existente y legible.
            # La unica razon para aceptarla es que el engine local la use para
            # generar previews desde el mismo PC donde corren backend + app.
            if os.path.isfile(normalized) and os.access(normalized, os.R_OK):
                original_path = normalized
        except (OSError, ValueError):
            original_path = ""

    tmp_path = await _recibir_audio(file)

    # ── SEC-01: el nombre de fichero NO es identidad ──────────────────────
    #
    # La tabla `tracks` de Render es COMPARTIDA por todos los usuarios, y este
    # bloque casaba por `filename` a secas. Con nombres universales en
    # bibliotecas DJ —`01.mp3`, `track01.mp3`, `Untitled.mp3`, `01 - Intro.mp3`—
    # eso significaba:
    #
    #   A tiene en la BD colectiva '01 - Intro.mp3' -> DJ ALPHA / 128 BPM
    #   B sube OTRO audio llamado '01 - Intro.mp3'  -> recibia los datos de A
    #   B reanaliza con force=true                   -> BORRABA el track de A
    #
    # Corrupcion silenciosa de datos ajenos, y ademas contradecia de raiz la
    # promesa "agrupamos por sonido": el camino mas corto del codigo agrupaba
    # por nombre. La huella se calculaba DOCE LINEAS mas abajo, o sea que la
    # identidad real estaba disponible y no se usaba.
    #
    # Ahora se calcula ANTES y manda ella. El fichero ya esta en tmp_path (el
    # upload streaming termino arriba), asi que no cuesta una lectura extra
    # respecto al flujo anterior — solo se adelanta.
    try:
        # En el threadpool, como todo lo que lee el fichero o lanza un
        # subproceso: ver «EL EVENT LOOP NO SE TOCA» en `_analizar`.
        fingerprint = await run_in_threadpool(calculate_fingerprint, tmp_path)
    except (OSError, IOError) as e:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        logger.error(f"[Analyze] No se pudo leer el fichero subido: {e}")
        raise HTTPException(400, "No se pudo leer el archivo subido")

    if force:
        # Borrar SOLO la fila cuyo audio coincide, nunca "la que se llame
        # igual". Si nadie tiene este audio no hay nada que borrar; antes se
        # ejecutaba `DELETE FROM tracks WHERE filename = ?` sin filtro de
        # propietario y se llevaba por delante el track de otro usuario.
        _mismo_audio = db.get_track_by_fingerprint(fingerprint)
        if _mismo_audio and _mismo_audio.get('id'):
            db.delete_track(_mismo_audio['id'])
    else:
        # Verificar si ya existe en BD por filename
        existing = db.get_track_by_filename(file.filename)
        # ...pero solo vale si es EL MISMO AUDIO. Un nombre que coincide con
        # huella distinta es otro track de otra persona: se ignora el cache-hit
        # y se analiza de verdad. Las filas legacy sin huella tampoco valen: no
        # se pueden verificar, y ante la duda es preferible reanalizar a servir
        # el analisis de un desconocido.
        if existing:
            _fp_guardada = (db._row_to_dict(existing) or {}).get('fingerprint')
            if _fp_guardada != fingerprint:
                logger.info(
                    f"[Cache] '{file.filename}' existe en la BD colectiva pero con "
                    f"OTRO audio (huella distinta). Se ignora el cache y se analiza."
                )
                existing = None
            # ...y de la version de analisis de AHORA, como el camino por
            # huella. Sin esto, subir ANALYSIS_VERSION no rehacia el caso mas
            # comun —reimportar el mismo fichero con el mismo nombre—: el
            # pre-check decia «no analizado» (ese si mira la version), el
            # cliente subia el fichero entero y este atajo le devolvia el
            # analisis viejo.
            elif not _is_analysis_current(db._row_to_dict(existing) or {}):
                logger.info(
                    f"[Cache] '{file.filename}' tiene un analisis de otra version; "
                    f"se analiza otra vez."
                )
                existing = None
            # ...y un analisis FALLIDO que se puede reintentar (no era del
            # fichero) no se devuelve: hasta el 2026-10-14 un fallback era
            # para siempre. Ver `analisis_fallido`.
            elif analisis_fallido.se_reintenta(db._row_to_dict(existing) or {}):
                logger.info(
                    f"[Cache] '{file.filename}' fue un analisis fallido; "
                    f"se intenta otra vez."
                )
                existing = None
        if existing:
            analysis_json = json.loads(existing[11]) if len(existing) > 11 and existing[11] else {}

            # Defensa contra cache corrupto: si el row de BD tiene un
            # analysis_json vacio o le faltan campos minimos
            # (visto en produccion 2026-05-20: tracks con
            # analysis_json='{"id": "...", "analysis_json": "{}"}' que al
            # parsear daban un dict sin bpm/key/duration y AnalysisResult
            # petaba con ValidationError de 19 campos missing). En este
            # caso ignoramos el cache-hit y caemos al flujo de re-analisis
            # normal — sin tirar 500 al user.
            if not _is_cached_analysis_valid(analysis_json):
                logger.warning(
                    f"[Cache] Track '{file.filename}' tiene analysis_json corrupto "
                    f"(keys={list(analysis_json.keys())[:5]}). Ignorando cache y re-analizando."
                )
            else:
                # Si no tiene preview, intentar generarlo ahora
                fp = analysis_json.get('fingerprint') or (existing[13] if len(existing) > 13 else None)
                if fp:
                    preview_file = os.path.join(PREVIEWS_DIR, f"{fp}.mp3")
                    if not os.path.exists(preview_file) and original_path and os.path.exists(original_path):
                        logger.debug(f"[Preview] Cache hit pero sin snippet, generando para {fp[:8]}...")
                        try:
                            regen_path = await run_in_threadpool(
                                generate_preview_snippet,
                                file_path=original_path,
                                fingerprint=fp,
                                drop_timestamp=analysis_json.get('drop_timestamp', 30.0),
                                duration=analysis_json.get('duration', 180.0),
                            )
                            if regen_path:
                                _push_preview_async(fp, regen_path)
                        except (FileNotFoundError, IOError, OSError) as e:
                            logger.error(f"[Preview] Error generando desde cache: {e}")

                    # Asegurar que el original_path se guarda para futuras peticiones
                    if original_path and not analysis_json.get('original_file_path'):
                        analysis_json['original_file_path'] = original_path
                        existing_dict = db._row_to_dict(existing) or {}
                        existing_dict['analysis_json'] = json.dumps(analysis_json)
                        # Re-save no es trivial, pero al menos guardamos el path
                # Curar la huella acustica si le falta, igual que hace el
                # cache-hit por fingerprint doce lineas mas abajo.
                #
                # Sin esto la cura no llegaba al caso MAS comun. Este atajo
                # exige nombre igual Y huella igual, o sea el MISMO fichero
                # subido otra vez — que es lo que hace todo el mundo al
                # reimportar su carpeta— y devuelve ANTES de que el camino por
                # huella pueda mirar el chromaprint. La fila legada solo se
                # curaba si el fichero habia cambiado de nombre por el camino.
                #
                # El audio esta aqui, en `tmp_path`, y se borra en la linea de
                # abajo: es la ultima oportunidad. Best-effort y sin coste
                # extra — ni subida (ya esta hecha) ni AudD ni reanalisis.
                _fila = db._row_to_dict(existing) or {}
                if not _fila.get('chromaprint'):
                    def _curar_fila():
                        _attach_acoustic(_fila, tmp_path)
                        if _fila.get('chromaprint'):
                            db.backfill_track_fingerprint(
                                fingerprint,
                                _fila['chromaprint'],
                                _fila.get('acoustic_id'),
                            )
                    await run_in_threadpool(_curar_fila)

                # Limpiar el tmp_path creado durante el upload streaming: este
                # cache-hit no necesita el archivo subido. (No reventamos si ya
                # no existe — race improbable con otro handler.)
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                return AnalysisResult(**analysis_json)

    # tmp_path ya fue creado arriba por el upload streaming. Seguimos.
    try:
        import warnings
        warnings.filterwarnings('ignore')

        # `fingerprint` ya se calculo arriba, antes del cache por filename
        # (SEC-01). Antes se computaba aqui, DESPUES de que el atajo por nombre
        # hubiera podido devolver el analisis de otro usuario.

        # NUEVO: Buscar por fingerprint si no se encontro por filename
        # Esto recupera datos de AudD guardados previamente
        if not force:
            existing_by_fp = db.get_track_by_fingerprint(fingerprint)
            # Un fallo que se puede reintentar no es un acierto de cache
            # (`analisis_fallido`): se analiza otra vez.
            if existing_by_fp and analisis_fallido.se_reintenta(existing_by_fp):
                logger.info(
                    f"[Cache] {fingerprint[:8]}... fue un analisis fallido; "
                    f"se intenta otra vez."
                )
                existing_by_fp = None
            if existing_by_fp and _is_analysis_current(existing_by_fp):
                # Log dedup multi-dispositivo: si un track sube desde móvil
                # con nombre distinto al que tenía en PC, este log permite
                # verificar que NO se reanaliza.
                print(
                    f"[Dedup] Match por fingerprint {fingerprint[:8]}... — "
                    f"{existing_by_fp.get('artist')} - {existing_by_fp.get('title')} "
                    f"(filename original en BD: {existing_by_fp.get('filename')!r}, "
                    f"recibido: {file.filename!r}); reutilizando análisis sin reprocesar."
                )
                
                # Actualizar el filename en la BD para futuras busquedas
                existing_by_fp['filename'] = file.filename
                # Y de paso, curar la huella acustica si le falta.
                #
                # Este es el unico momento en que el audio de un track LEGADO
                # vuelve a estar a mano: la fila se analizo antes de que
                # `_attach_acoustic` existiera, pero el fichero esta aqui, en
                # `tmp_path`, y se va a borrar en cuanto retornemos. Sin esto,
                # una fila sin huella no se cura JAMAS por esta via — da
                # cache-hit una y otra vez, cada vez que alguien sube ese mismo
                # fichero, y se queda fuera de la memoria colectiva para
                # siempre.
                #
                # No cuesta ni una subida ni una llamada a AudD: el fichero ya
                # esta en disco. Y es best-effort, como en el camino normal: si
                # fpcalc falla, se guarda igual.
                def _curar_y_guardar():
                    if not existing_by_fp.get('chromaprint'):
                        _attach_acoustic(existing_by_fp, tmp_path)
                    db.save_track(existing_by_fp)
                await run_in_threadpool(_curar_y_guardar)
                
                # Intentar construir respuesta desde analysis_json
                if existing_by_fp.get('analysis_json'):
                    try:
                        analysis_data = json.loads(existing_by_fp['analysis_json'])
                        # Limpiar archivo temporal antes de retornar
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                        return AnalysisResult(**analysis_data)
                    except Exception as e:
                        logger.error(f"[Cache] Error parseando analysis_json: {e}")
                
                # Si no hay analysis_json valido, construir desde los campos
                try:
                    result = AnalysisResult(
                        title=existing_by_fp.get('title'),
                        artist=existing_by_fp.get('artist'),
                        album=existing_by_fp.get('album'),
                        label=existing_by_fp.get('label'),
                        year=existing_by_fp.get('year'),
                        duration=existing_by_fp.get('duration') or 0,
                        bpm=existing_by_fp.get('bpm') or 0,
                        bpm_confidence=0.8,
                        bpm_source=existing_by_fp.get('bpm_source') or 'cached',
                        key=existing_by_fp.get('key'),
                        camelot=existing_by_fp.get('camelot'),
                        key_confidence=0.8,
                        key_source=existing_by_fp.get('key_source') or 'cached',
                        energy_raw=0,
                        energy_normalized=0,
                        energy_dj=existing_by_fp.get('energy_dj') or 5,
                        genre=existing_by_fp.get('genre') or 'Unknown',
                        genre_source=existing_by_fp.get('genre_source') or 'cached',
                        track_type=existing_by_fp.get('track_type') or 'peak',
                        artwork_url=existing_by_fp.get('artwork_url'),
                        artwork_embedded=existing_by_fp.get('artwork_embedded') or False,
                        has_intro=False,
                        has_buildup=False,
                        has_drop=False,
                        has_breakdown=False,
                        has_outro=False,
                        structure_sections=[],
                        has_vocals=False,
                        has_heavy_bass=False,
                        has_pads=False,
                        groove_score=0,
                        swing_factor=0,
                        percussion_density=0,
                        mix_energy_start=0,
                        mix_energy_end=0,
                        drop_timestamp=0,
                        cue_points=existing_by_fp.get('cue_points') or [],
                        first_beat=existing_by_fp.get('first_beat') or 0,
                        beat_interval=existing_by_fp.get('beat_interval') or 0,
                    )
                    # Limpiar archivo temporal antes de retornar
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                    result.fingerprint = fingerprint
                    return result
                except Exception as e:
                    logger.error(f"[Cache] Error construyendo resultado desde cache: {e}")
                    # Continuar con analisis normal si falla
            elif IS_LOCAL_ENGINE:
                # Fallback Render: el motor local NO tiene el fingerprint
                # en su BD local. Antes de meter librosa a trabajar (segundos
                # de CPU por track), preguntamos a Render si ya existe. El
                # endpoint /analysis/by-fingerprint solo hace SELECT en BD,
                # cero CPU. Acelera reanalisis post-wipe / Mac nuevo / HDD
                # nuevo donde Render ya tiene los analisis de otros equipos
                # del mismo usuario.
                render_cached = await run_in_threadpool(
                    _fetch_render_cache, fingerprint)
                if render_cached:
                    logger.info(
                        f"[Render fallback] Hit {fingerprint[:8]}... — "
                        f"{render_cached.get('artist', '?')} - "
                        f"{render_cached.get('title', '?')} "
                        f"(source={render_cached.get('bpm_source', '?')})"
                    )
                    # Guardar local con el filename actual (para futuras
                    # busquedas por filename) y devolver sin invocar librosa.
                    # No sobreescribir un analisis local si el de Render es
                    # de fuente peor (ranking "mejor gana", item 8).
                    try:
                        if not should_overwrite_analysis(existing_by_fp, render_cached):
                            logger.info(
                                f"[Render fallback] local existente es mejor, "
                                f"no se machaca con Render"
                            )
                        else:
                            to_save = dict(render_cached)
                            to_save['filename'] = file.filename
                            to_save['fingerprint'] = fingerprint
                            to_save['id'] = fingerprint
                            if 'analysis_json' not in to_save:
                                to_save['analysis_json'] = json.dumps(render_cached)
                            # Render manda su analisis, pero no el chromaprint
                            # (es un blob que no viaja en la respuesta). El
                            # audio sigue en `tmp_path`, asi que la huella se
                            # saca aqui en vez de nacer sin ella.
                            def _curar_y_guardar_lo_de_render():
                                if not to_save.get('chromaprint'):
                                    _attach_acoustic(to_save, tmp_path)
                                db.save_track(to_save)
                            await run_in_threadpool(
                                _curar_y_guardar_lo_de_render)
                    except Exception as e:
                        logger.warning(f"[Render fallback] save_track fallo: {e}")
                    if os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
                    try:
                        return AnalysisResult(**render_cached)
                    except Exception as e:
                        logger.warning(
                            f"[Render fallback] No se pudo construir "
                            f"AnalysisResult, cayendo a librosa: {e}"
                        )

        consensus = db.get_all_consensus(fingerprint)

        # Defensa contra "tmp_path desaparecio entre creacion y analisis".
        # Falla rapido y con mensaje claro si pasa, en vez de irse al
        # exception handler de abajo con un LibsndfileError opaco.
        if not os.path.exists(tmp_path):
            logger.error(f"tmp_path {tmp_path} desaparecio antes de analyze_audio")
            raise HTTPException(500, "Archivo temporal desaparecio antes del analisis")

        # Offload del analisis CPU-bound a un threadpool para NO bloquear el
        # event loop del unico worker (acotado por _analysis_semaphore para no
        # disparar la RAM). Asi /admin/stats y demas peticiones ligeras siguen
        # respondiendo mientras se analiza. Ver "CONCURRENCIA DE ANALISIS".
        async with _get_analysis_semaphore():
            result = await run_in_threadpool(
                analyze_audio,
                tmp_path,
                fingerprint,
                force_audd=force_audd,
                original_filename=file.filename,
                # Groundwork paywall: se registra en audd_call_log para acumular
                # gasto per-device (el cap sigue global hoy). Ver
                # count_audd_calls_today(device_id) en database.py.
                device_id=request.headers.get('X-Device-Id'),
            )

        # Señal honesta de cap para la UI de "Limpiar con AudD" (force_audd):
        # si tras forzar AudD el track SIGUE sin metadata utilizable Y el cap
        # diario GLOBAL ya está agotado, AudD no se ejecutó por presupuesto
        # (force ya salta cooldown y garbage-check, así que el cap es lo único
        # que pudo bloquearlo). La UI lo usa para un mensaje honesto ("límite
        # diario alcanzado, inténtalo mañana") en lugar de "no identificado".
        #
        # El cupo POR CUENTA (`_cupo_de_limpiar`, desde el 2026-12-07) ya lo
        # puso el análisis (`audd_skipped_reason`, `cupo_de_limpiar`): AudD
        # no miró el tema, tenga el nombre que tenga. Aquí queda el TECHO
        # total de «Limpiar» en Render (`LIMPIAR_AUDD_TOTAL_DIA`).
        if force_audd and AUDD_AUTO_ENABLED and hay_audd(AUDD_API_TOKEN):
            try:
                from audd_helper import is_garbage_metadata, should_trigger_audd
                # El guard de metadata-basura se queda: si el track SI acabo
                # identificado, AudD hizo su trabajo y no hay nada que excusar.
                # Sin el, un track recien identificado por la llamada que agoto
                # el cap se reportaria como "no corrio", que es falso.
                from audd_helper import cupo_de_render_lleno
                if (IS_LOCAL_ENGINE and not AUDD_API_TOKEN
                        and cupo_de_render_lleno()):
                    # El motor sin token: el cupo es el que pone Render, y con
                    # él lleno AudD no ha mirado el tema, tenga el nombre que
                    # tenga. Sin esto, uno con nombre limpio salía como «ya
                    # estaba bien» y el cliente lo silenciaba para siempre.
                    result.audd_skipped_reason = 'daily cap reached (Render)'
                    result.audd_daily_cap_reached = True
                elif result.audd_skipped_reason:
                    pass  # el cupo de la cuenta: ya lo dice el análisis
                elif is_garbage_metadata(result.artist, result.title) and db is not None:
                    _corrio, _motivo = should_trigger_audd(
                        result.artist,
                        result.title,
                        result.duration or 0,
                        fingerprint,
                        db,
                        min_duration=AUDD_MIN_DURATION,
                        max_duration=AUDD_MAX_DURATION,
                        daily_cap=LIMPIAR_AUDD_TOTAL_DIA,
                        cooldown_days=AUDD_COOLDOWN_DAYS,
                        force=True,
                    )
                    if not _corrio:
                        result.audd_skipped_reason = _motivo
                        # Se mantiene el booleano de antes: hay clientes en la
                        # calle que solo saben leer este campo.
                        if _motivo.startswith('daily cap'):
                            result.audd_daily_cap_reached = True
                        logger.info(
                            "[AudD-force] no corrio para %s: %s",
                            (file.filename or '?')[:60], _motivo,
                        )
            except Exception:
                pass

        # Parsear nombre si falta metadata
        if not result.artist or not result.title:
            parsed = parse_filename(file.filename)
            if not result.artist and parsed['artist']:
                result.artist = parsed['artist']
            if not result.title:
                result.title = parsed['title']

        # Intentar AcousticBrainz (SOLO si no tenemos Discogs/MusicBrainz)
        ab_genre = None
        if result.genre_source not in ["discogs", "musicbrainz"]:
            ab_genre = get_acousticbrainz_genre(
                fingerprint=fingerprint,
                artist=result.artist,
                title=result.title
            )

        # ================================================================
        # PRIORIDAD DE GENERO:
        #   Consenso >=3 > Discogs > MusicBrainz > ID3 > AcousticBrainz > Analisis
        # ================================================================
        # Un cambio hecho a mano llega a los demás con TRES cuentas, nunca con
        # menos (decisión owner 2026-09-26: «un DJ puede estar equivocado,
        # pero tres no»). Hasta ese día dos votos de género se aplicaban como
        # `suggestion_2`, que gana al análisis y a Discogs.
        genre_consensus = consensus.get('genre')
        if genre_consensus and genre_consensus[1] >= MIN_CUENTAS_CAMBIO_MANUAL:
            result.genre = genre_consensus[0]
            result.genre_source = f"consensus_{genre_consensus[1]}"
        elif result.genre_source in ["discogs", "musicbrainz"]:
            pass
        elif result.genre_source == "id3":
            if ab_genre and ab_genre.lower() not in ["electronic", "dance"]:
                result.subgenre = result.genre
                result.genre = ab_genre
                result.genre_source = "acousticbrainz"
        elif ab_genre:
            result.genre = ab_genre
            result.genre_source = "acousticbrainz"

        _aplicar_el_consenso(result, consensus)

        # Guardar en BD. engine_source distingue render vs local_engine
        # para que el panel admin pueda comparar latencias y cobertura por
        # motor. Se marca aqui porque /analyze es la unica via de creacion
        # de tracks "analizados" (vs los del fallback de mas abajo, que son
        # tracks pendientes y no representan analisis reales).
        track_data = result.model_dump()
        track_data['id'] = fingerprint
        track_data['filename'] = file.filename
        track_data['fingerprint'] = fingerprint
        track_data['engine_source'] = 'local_engine' if IS_LOCAL_ENGINE else 'render'
        track_data['analysis_version'] = ANALYSIS_VERSION
        # Plataforma del cliente. Otro eje que engine_source: movil y la build
        # del Mac App Store van los DOS a Render, asi que ese campo no los
        # separa — y son justo los dos sitios donde la huella acustica no se
        # puede generar (en movil no existe el backfill; en MAS el sandbox
        # impide que fpcalc abra ficheros). Sin esto no hay forma de saber cual
        # de los dos pesa mas en el 64% sin huella.
        #
        # La cabecera la manda el cliente desde hace versiones y nadie la leia.
        track_data['platform'] = client_platform(request)
        # Huella acustica + cluster para la memoria colectiva por sonido.
        def _huella_y_guardar():
            _attach_acoustic(track_data, tmp_path)
            db.save_track(track_data)
        await run_in_threadpool(_huella_y_guardar)
        # Lo mejor del cluster acustico (otra version del mismo audio con
        # fuente superior) y lo que los programas de DJ de otros dicen de el
        # lo aplica `_mejorar_con_la_comunidad` al salir de /analyze, para
        # TODOS los caminos. El motor local pregunta a Render SOLO aqui, en el
        # analisis nuevo, que ya tarda segundos: en los aciertos de cache seria
        # un viaje a Render por tema (ver `_lo_mejor_para`).
        if IS_LOCAL_ENGINE:
            await run_in_threadpool(
                _mejorar_con_la_comunidad, result, fingerprint, a_render=True)

        # Incrementar contador de popularidad. El device_id va AHORA (BUG-01):
        # la cabecera ya se leia unas lineas mas arriba para la contabilidad de
        # AudD, pero aqui no se pasaba, asi que `dj_count` no podia contar DJs
        # distintos y devolvia 1 para siempre.
        try:
            db.increment_popularity(
                fingerprint, request.headers.get('X-Device-Id') or '',
            )
        except Exception:
            pass

        # Generar preview snippet (no bloquea si falla).
        # Logueamos fallos en analysis_errors con endpoint='preview' para
        # que el panel admin pueda contar la tasa de fallo del generador.
        try:
            preview_path = await run_in_threadpool(
                generate_preview_snippet,
                file_path=tmp_path,
                fingerprint=fingerprint,
                drop_timestamp=result.drop_timestamp,
                duration=result.duration,
            )
            if preview_path:
                result.preview_url = f"{BASE_URL}/preview/{fingerprint}"
                # Si somos engine local, empuja el snippet al Render remoto
                # para que otros dispositivos puedan reproducirlo al instante.
                _push_preview_async(fingerprint, preview_path)
        except Exception as preview_err:
            logger.error(f"  [Preview] Error (no crítico): {preview_err}")
            try:
                import traceback as _tb
                db.log_analysis_error(
                    device_id=None,
                    filename=file.filename,
                    fingerprint=fingerprint,
                    error_class=type(preview_err).__name__,
                    error_msg=str(preview_err),
                    traceback_str=_tb.format_exc(),
                    endpoint='preview',
                )
            except Exception:
                pass

        # Auto-upload a Render como cache comunitario (solo en modo local)
        if IS_LOCAL_ENGINE:
            _upload_to_render_cache(
                track_data, request.headers.get('X-Device-Id') or '')

        result.fingerprint = fingerprint
        return result
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()

        # Distinguir "audio genuinamente ilegible" (problema de DATOS del
        # cliente, no bug del backend) de un error real accionable. Cuando
        # librosa Y el fallback ffmpeg fallan, robust_audio_load propaga el
        # CalledProcessError de ffmpeg: el fichero subido esta corrupto/vacio
        # o con un codec que ffmpeg no abre. No hay nada que arreglar en el
        # servidor — antes esto ensuciaba el panel admin (ej. 18x desde 1
        # device con ficheros rotos), tratandolo como un fallo del backend.
        # Mismo criterio que los timeouts de AudD: WARNING y NO se registra en
        # la telemetria de errores. El fallback de abajo igualmente devuelve un
        # resultado degradado (pending) + 200, asi que el track aparece con la
        # metadata del filename.
        # Tambien es "dato del cliente" (no bug del backend) cuando el fichero
        # decodifica a una señal VACIA/demasiado corta: librosa revienta aguas
        # abajo con ParameterError "Input signal length=0 is too short for
        # 7-octave CQT". Antes caia en la rama de ERROR real y ensuciaba la
        # telemetria del panel admin igual que el CalledProcessError. Mismo
        # criterio: WARNING, sin telemetria, fallback degradado + 200.
        _emsg = str(e).lower()
        is_empty_signal = (
            (type(e).__name__ == 'ParameterError'
             and ('length=0' in _emsg or 'too short' in _emsg))
            or _emsg.startswith('empty_audio_signal')
        )
        is_corrupt_audio = isinstance(e, subprocess.CalledProcessError) or is_empty_signal

        if is_corrupt_audio:
            logger.warning(
                f"[decode] audio ilegible — cliente subio fichero corrupto: "
                f"{file.filename} ({type(e).__name__})"
            )
        else:
            # exc_info=True asegura que handlers que descartan \n en el message
            # (uvicorn default formatter) sigan recibiendo el traceback via el
            # campo exc_info del LogRecord. Sin esto, en Render solo veiamos
            # "ERROR en anlisis de audio:" sin contexto. Ademas pasamos el
            # tipo y mensaje en el header del log para verlo de un vistazo.
            logger.error(
                f"ERROR en anlisis de audio: {type(e).__name__}: {e}",
                exc_info=True,
            )

            # Telemetria privacy-first: registra el error en analysis_errors
            # para que el panel admin lo muestre. Filename se hashea dentro
            # de log_analysis_error. device_id viene del header X-Device-Id
            # cuando el cliente lo manda (cliente desktop lo hace en sync;
            # /analyze raw no siempre lo incluye).
            try:
                db.log_analysis_error(
                    device_id=request.headers.get("X-Device-Id"),
                    filename=file.filename,
                    fingerprint=None,
                    error_class=type(e).__name__,
                    error_msg=str(e),
                    traceback_str=error_detail,
                    endpoint='/analyze',
                )
            except Exception:
                # No bloquear el flow si la tabla aun no esta migrada.
                pass

        # ==================== FALLBACK: Track corrupto ====================
        # Intentar crear resultado bsico con ID3 y/o filename
        logger.info(f" Intentando fallback para: {file.filename}")

        try:
            # Intentar fingerprint del contenido primero
            try:
                fingerprint = await run_in_threadpool(
                    calculate_fingerprint, tmp_path)
            except Exception:
                # Si falla (archivo muy corrupto), usar md5 del nombre
                fingerprint = hashlib.md5(file.filename.encode()).hexdigest()
            
            # Intentar leer metadatos ID3 aunque el audio est(c) corrupto
            id3_data = {}
            if ARTWORK_ENABLED:
                try:
                    id3_data = await run_in_threadpool(
                        extract_id3_metadata, tmp_path)
                except Exception as e:
                    logger.warning("ID3 extract fallo en %s: %s", file.filename, e)
            
            # Parsear filename
            parsed = parse_filename(file.filename)
            
            artist = id3_data.get('artist') or parsed.get('artist') or 'Artista Desconocido'
            title = id3_data.get('title') or parsed.get('title') or file.filename
            
            # Crear resultado mnimo marcado como "pendiente"
            result = AnalysisResult(
                title=title,
                artist=artist,
                album=id3_data.get('album'),
                duration=0,
                bpm=0,
                bpm_confidence=0,
                bpm_source="pending",  # Marcado como pendiente
                key=None,
                camelot=None,
                key_confidence=0,
                key_source="pending",
                energy_raw=0,
                energy_normalized=0,
                energy_dj=5,  # Valor medio por defecto
                genre=id3_data.get('genre') or 'Unknown',
                genre_source="pending",
                track_type="unknown",
                has_intro=False,
                has_buildup=False,
                has_drop=False,
                has_breakdown=False,
                has_outro=False,
                structure_sections=[],
                has_vocals=False,
                has_heavy_bass=False,
                has_pads=False,
                groove_score=0,
                swing_factor=0,
                percussion_density=0,
                mix_energy_start=0,
                mix_energy_end=0,
                drop_timestamp=0,
                cue_points=[],
                first_beat=0,
                beat_interval=0,
                artwork_embedded=False,
                artwork_url=None,
            )
            
            # Por qué falló y cuántas veces lleva, para saber si se reintenta
            # (`analisis_fallido`): un fichero ilegible no; un error nuestro,
            # como mucho tres veces más. El motivo va también en la respuesta:
            # la app lo enseña en «Imports fallidos».
            result.fallo = (analisis_fallido.ILEGIBLE if is_corrupt_audio
                            else analisis_fallido.ERROR)

            # Guardar en BD (marcado como pendiente de anlisis real)
            track_data = result.model_dump()
            track_data['id'] = fingerprint
            track_data['filename'] = file.filename
            track_data['fingerprint'] = fingerprint
            track_data['analysis_status'] = 'failed'  # Marcador especial
            track_data['intentos_fallidos'] = analisis_fallido.intentos_tras(
                db.get_track_by_fingerprint(fingerprint))
            # La plataforma SI se sella, igual que en el camino normal. El
            # motor (`engine_source`) no, y eso es una decision aparte. Sin la
            # plataforma, una rafaga de fallbacks (289 en 7 dias el 27-sep) no
            # se podia leer sin abrir los logs: ni de donde venia ni si era un
            # solo DJ. El aparato lo apunta `registrar_analista` al salir.
            track_data['platform'] = client_platform(request)
            db.save_track(track_data)
            
            logger.info(f"Fallback creado: {artist} - {title} (anlisis pendiente)")
            
            result.fingerprint = fingerprint
            return result
            
        except Exception as fallback_error:
            logger.error(f"Fallback tambi(c)n fall: {fallback_error}")
            raise HTTPException(500, f"Error analizando: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.post("/correction")
def save_correction(request: CorrectionRequest, http: Request):
    """La corrección a mano de los clientes de hasta la 2.10.x (los de hoy
    votan en `/community/override`). Alimenta `corrections`, que `/analyze`
    aplica con tres cuentas de acuerdo (`_aplicar_el_consenso`).

    Es un voto, así que pasa por lo mismo que los demás desde el 2026-12-26:
    el valor se comprueba y el guard de procedencia mira la IP
    (`_guard_vote_source`). Hasta ese día no miraba nada, y sin `device_id`
    cada petición contaba como un DJ distinto: tres `curl` dictaban el BPM o
    la tonalidad de un tema a todos, y cinco pasaban por encima de Rekordbox.
    Sin aparato, el voto es ahora el de su IP, uno por tema y campo."""
    from routes.community import _guard_vote_source, _validate_community_field

    #  Validar campos
    track_id = validate_track_id(request.track_id)
    field = sanitize_string(request.field, max_length=50, allow_empty=False, field_name="field")
    old_value = sanitize_string(request.old_value, max_length=200, field_name="old_value")
    new_value = sanitize_string(request.new_value, max_length=200, allow_empty=False, field_name="new_value")
    
    # Validar que el campo sea uno permitido
    allowed_fields = {'genre', 'bpm', 'key', 'camelot', 'energy', 'artist', 'title', 'label', 'track_type'}
    if field not in allowed_fields:
        raise HTTPException(400, f"Campo no permitido: {field}. Permitidos: {', '.join(sorted(allowed_fields))}")
    if field in ('key', 'camelot'):
        key, camelot = normalize_musical_key(new_value) or (None, None)
        new_value = (key if field == 'key' else camelot) or ''
        if not new_value:
            raise HTTPException(400, f"{field} no válido")
    elif field == 'bpm':
        # Sin llevarlo a su octava (`_validate_community_field` lo hace para
        # los votos de hoy): aquí se guarda lo que escribió el DJ.
        if _validate_community_field('bpm', new_value)[1]:
            raise HTTPException(400, "bpm no válido")
    elif field in ('energy', 'track_type', 'genre'):
        new_value, error = _validate_community_field(field, new_value)
        if error:
            raise HTTPException(400, error)

    device_id = sanitize_string(request.device_id or '', max_length=80,
                                field_name="device_id")
    if not device_id:
        device_id = f"ip:{db.hash_ip(get_client_ip(http))}"
    if request.fingerprint:
        _guard_vote_source(http, request.fingerprint, device_id)

    db.save_correction(track_id, field, old_value, new_value, request.fingerprint, device_id)

    votes = 0
    status = "saved"
    if request.fingerprint:
        _, votes = db.get_consensus(request.fingerprint, field)
        if votes >= 5:
            status = "applied_override"
        elif votes >= MIN_CUENTAS_CAMBIO_MANUAL:
            status = "applied"
        elif votes >= 2:
            status = "suggestion"
        else:
            status = "saved"

    return {
        "status": "ok",
        "consensus_status": status,
        "votes": votes,
        "message": f"Correccion guardada ({votes} votos, {status})",
    }

# ==================== IDENTIFICAR TRACK CON AUDD ====================

@app.post("/identify")
async def identify_track(request: Request, file: UploadFile = File(...)):
    """
    Identifica un track usando AudD y hace RE-ANALISIS COMPLETO.

    Flujo:
    1. AudD identifica artista/ttulo
    2. Busca g(c)nero en Discogs con el nuevo nombre
    3. Intenta re-analizar audio (BPM, Key, Energy)
    4. Busca artwork online
    5. Actualiza todo en BD
    """
    # Rate limiting — endpoint caro (AudD + Discogs + re-analisis).
    check_rate_limit(get_client_ip(request))

    try:
        from api_config import AUDD_API_TOKEN
    except ImportError:
        AUDD_API_TOKEN = None

    if not hay_audd(AUDD_API_TOKEN):
        raise HTTPException(500, "AudD API token no configurado")
    
    tmp_path = None
    fragment_path = None
    
    try:
        # Upload streaming a disco en bloques de 1 MB (mismo patrón que /analyze)
        # para no cargar el archivo entero en RAM de Render.
        #
        # El tope de tamaño FALTABA aquí (lo tenía /analyze pero no /identify ni
        # /recognize): el bucle escribía a disco sin comparar contra ningún
        # máximo, así que un endpoint anónimo permitía llenar el disco
        # persistente de Render con una sola petición. Mismo límite que
        # /analyze para que el contrato sea uniforme.
        total_bytes = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(400, f"Archivo demasiado grande. Máximo: {MAX_UPLOAD_MB} MB")
                tmp.write(chunk)

        logger.info(f"Identificando track: {file.filename}")

        # Calcular fingerprint del CONTENIDO del archivo (igual que en /analyze)
        fingerprint = calculate_fingerprint(tmp_path)
        logger.info(f"  Fingerprint (contenido): {fingerprint[:12]}...")
        
        # ==================== PASO 1: IDENTIFICAR CON AUDD ====================
        audio_to_send = tmp_path
        
        def _extract_fragment():
            """Recorte de 20 s con librosa (CPU-bound) + escritura a disco."""
            with silence_native_stderr():
                y, sr = librosa.load(tmp_path, sr=22050, mono=True, duration=20, offset=30)
            import soundfile as sf
            out = tmp_path + "_fragment.wav"
            sf.write(out, y, sr)
            return out

        try:
            # librosa es CPU-bound y sincrono: fuera del event loop.
            fragment_path = await run_in_threadpool(_extract_fragment)
            audio_to_send = fragment_path
            logger.info(f"Fragmento extrado: 20 seg desde 0:30")
        except Exception as e:
            logger.info(f"No se pudo extraer fragmento, usando archivo completo: {e}")

        def _post_to_audd(path):
            """POST a AudD (30 s de timeout) — red sincrona, al threadpool.
            Un motor local sin token propio la pide a Render (`post_a_audd`)."""
            return post_a_audd(
                path,
                {'api_token': AUDD_API_TOKEN,
                 'return': 'spotify,deezer,apple_music,musicbrainz'},
                30, via='identify')

        audd_response = await run_in_threadpool(_post_to_audd, audio_to_send)
        
        if audd_response.status_code != 200:
            raise HTTPException(500, f"Error AudD: {audd_response.status_code}")
        
        result = audd_response.json()

        # Contabilidad del gasto AudD tambien en /identify (antes no se logueaba).
        _identify_ok = result.get('status') == 'success' and bool(result.get('result'))
        try:
            _td = result.get('result') or {}
            db.log_audd_call(
                fingerprint=fingerprint, success=_identify_ok,
                artist=_td.get('artist'), title=_td.get('title'),
                source='identify')
        except Exception as _e:
            logger.warning(f"[Identify] log_audd_call fallo: {_e}")

        if result.get('status') != 'success':
            error_msg = result.get('error', {}).get('error_message', 'Unknown')
            return {"status": "error", "message": error_msg}

        track_data = result.get('result')
        
        if not track_data:
            return {"status": "not_found", "message": "No se pudo identificar"}
        
        # Extraer datos de AudD
        artist = track_data.get('artist', '')
        title = track_data.get('title', '')
        album = track_data.get('album')
        label = track_data.get('label')
        release_date = track_data.get('release_date')
        year = release_date[:4] if release_date and len(release_date) >= 4 else None
        isrc = _isrc_de_audd(track_data)

        logger.info(f"  AudD identifico: {artist} - {title}")
        
        # ==================== PASO 2: BUSCAR GENERO EN DISCOGS ====================
        genre = "Electronic"
        genre_source = "default"
        
        if GENRE_DETECTOR_ENABLED and genre_detector and artist and title:
            logger.info(f"Buscando g(c)nero: {artist} - {title}")
            try:
                # Discogs y MusicBrainz son HTTP sincrono (MB ademas duerme 1 s
                # incondicional por su rate-limit, y reintenta con timeout=20).
                # Desde este handler async bloqueaban el event loop del unico
                # worker hasta ~40 s por peticion.
                discogs_result = await run_in_threadpool(
                    genre_detector.get_discogs_genre, artist, title
                )
                if discogs_result and discogs_result.get('genre'):
                    genre = discogs_result['genre']
                    genre_source = "discogs"
                    if not label and discogs_result.get('label'):
                        label = discogs_result['label']
                    if not year and discogs_result.get('year'):
                        year = str(discogs_result['year'])
                    logger.info(f"Discogs: {genre} | {label} ({year})")
            except Exception as e:
                logger.error(f"Error Discogs: {e}")
            
            if genre_source != "discogs":
                try:
                    mb_result = await run_in_threadpool(
                        genre_detector.get_musicbrainz_info, artist, title
                    )
                    if mb_result and mb_result.get('genre'):
                        genre = mb_result['genre']
                        genre_source = "musicbrainz"
                        logger.info(f"MusicBrainz: {genre}")
                except Exception as e:
                    logger.error(f"Error MusicBrainz: {e}")
        
        # ==================== PASO 3: RE-ANALIZAR AUDIO ====================
        bpm = None
        bpm_confidence = 0.0
        key = None
        camelot = None
        energy_dj = 5
        duration = 0.0
        bpm_source = 'pending'
        key_source = 'pending'
        first_beat_re = 0.0
        beat_interval_re = 0.0
        logger.info(f"Re-analizando audio...")
        try:
            # Local: sr=44100 para maxima precision. Render: sr=22050 para ahorrar RAM.
            analysis_sr = 44100 if IS_LOCAL_ENGINE else 22050
            with silence_native_stderr():
                y_full, sr_full = librosa.load(tmp_path, sr=analysis_sr, mono=True)
            duration = librosa.get_duration(y=y_full, sr=sr_full)
            
            # BPM
            # `beat_track_seguro`, no `librosa.beat.beat_track` a pelo: aqui el
            # fallo de `trim` lo recogia el `except Exception` de todo el
            # re-analisis, o sea que se perdian BPM, key Y energia por no poder
            # recortar unos beats de los bordes.
            tempo, beat_frames = beat_track_seguro(y_full, sr_full)
            if hasattr(tempo, '__iter__'):
                tempo = float(tempo[0])
            bpm = round(tempo, 1)
            bpm_source = 'analysis'
            
            # BPM confidence
            beat_intervals = np.diff(librosa.frames_to_time(beat_frames, sr=sr_full))
            bpm_confidence = 1.0 - min(np.std(beat_intervals) * 2, 0.5) if len(beat_intervals) > 0 else 0.5
            
            # MEJORA 3: Auto-correccion half/double
            onset_env_re = librosa.onset.onset_strength(y=y_full, sr=sr_full)
            bpm = try_bpm_double_half(y_full, sr_full, bpm, bpm_confidence, onset_env=onset_env_re)
            # La rejilla, como en /analyze (`rejilla_y_bpm`): hasta el
            # 2026-10-06 este reanalisis guardaba `first_beat` 0 y el BPM del
            # bin de librosa a una cifra.
            from spectral_classifier import bandas_de_audio
            bandas_re = bandas_de_audio(y_full, sr_full)
            first_beat_re, beat_interval_re, bpm = rejilla_y_bpm(
                onset_env_re, sr_full / HOP_RASGOS, bpm, bpm_del_dsp=True,
                graves=bandas_re[0] if bandas_re else None)
            logger.info(f"BPM: {bpm} (confianza: {bpm_confidence:.2f})")
            
            # La tonalidad, con la misma función que /analyze
            # (`tonalidad.tonalidad_del_audio`: croma log y perfil braw desde
            # el 2026-11-10).
            from tonalidad import tonalidad_del_audio
            tono_re = tonalidad_del_audio(y_full, sr_full)
            if tono_re:
                key = tono_re['key']
                camelot = get_camelot(key)
                key_source = 'analysis'
                logger.info(f"Key: {key} ({camelot})")
            
            # Energía: la escala de los dos caminos de /analyze.
            rms = librosa.feature.rms(y=y_full)[0]
            avg_rms = float(np.mean(rms))
            energy_dj = nivel_de_energia(avg_rms)
            logger.info(f"Energy: {energy_dj} (raw: {avg_rms:.4f})")
            
        except Exception as e:
            logger.error(f"Re-anlisis fall: {e}")
            # FALLBACK 1: Buscar en BD colectiva
            if artist and title:
                logger.info(f"Buscando en BD colectiva...")
                collective_data = search_collective_db(artist, title)
                if collective_data:
                    if collective_data.get('bpm'):
                        bpm = collective_data['bpm']
                        bpm_confidence = 0.9
                        bpm_source = 'collective'
                        logger.info(f"BD Colectiva BPM: {bpm}")
                    if collective_data.get('key'):
                        key = collective_data['key']
                        camelot = collective_data.get('camelot') or get_camelot(key)
                        key_source = 'collective'
                        logger.info(f"BD Colectiva Key: {key} ({camelot})")
                    if collective_data.get('duration') and collective_data['duration'] > 0:
                        duration = collective_data['duration']
                else:
                    logger.info(f"No encontrado en BD colectiva")

        # ==================== PASO 4: BUSCAR ARTWORK ====================
        artwork_url = None
        artwork_source = None
        
        if artist and title and search_artwork_online:
            logger.info(f"   Buscando artwork...")
            artwork_info = search_artwork_online(artist, title)
            if artwork_info:
                saved_filename = save_artwork_to_cache(fingerprint, artwork_info['data'], artwork_info['mime_type'])
                artwork_url = f"{BASE_URL}/artwork/{fingerprint}"
                artwork_source = artwork_info.get('source', 'online')
                _push_artwork_async(fingerprint, os.path.join(ARTWORK_CACHE_DIR, saved_filename))
                logger.info(f"Artwork: {artwork_source} ({artwork_info['size']} bytes)")
            else:
                logger.info(f"No se encontr artwork")
        elif not search_artwork_online:
            logger.info(f"search_artwork_online no disponible")
        
        # ==================== PASO 5: ACTUALIZAR BD ====================
        track_db_data = {
            'id': fingerprint,
            'filename': file.filename,
            'fingerprint': fingerprint,
            'title': title,
            'artist': artist,
            'album': album,
            'bpm': bpm,
            'bpm_confidence': bpm_confidence,
            'bpm_source': bpm_source,
            'key': key,
            'camelot': camelot,
            'key_confidence': 0.8 if key else 0,
            'key_source': key_source,
            'energy_raw': 0,
            'energy_normalized': 0,
            'energy_dj': energy_dj,
            'duration': duration,
            'genre': genre,
            'genre_source': genre_source,
            'label': label,
            'year': year,
            'isrc': isrc,
            'artwork_url': artwork_url,
            'artwork_embedded': False,
            'track_type': 'peak_time',
            'track_type_source': 'waveform',
            # Campos necesarios para que AnalysisResult funcione al recuperar
            'has_intro': False,
            'has_buildup': False,
            'has_drop': False,
            'has_breakdown': False,
            'has_outro': False,
            'structure_sections': [],
            'has_vocals': False,
            'has_heavy_bass': False,
            'has_pads': False,
            'groove_score': 0,
            'swing_factor': 0,
            'percussion_density': 0,
            'mix_energy_start': 0,
            'mix_energy_end': 0,
            'drop_timestamp': 0,
            'cue_points': [],
            'first_beat': first_beat_re,
            'beat_interval': beat_interval_re,
        }

        # Huella acustica + cluster para la memoria colectiva por sonido.
        _attach_acoustic(track_db_data, tmp_path)
        db.save_track(track_db_data)
        logger.info(f"  Guardado en BD con fingerprint: {fingerprint[:12]}...")
        
        # ==================== RESPUESTA ====================
        return {
            "status": "found",
            "artist": artist,
            "title": title,
            "album": album,
            "label": label,
            "year": year,
            "genre": genre,
            "genre_source": genre_source,
            "bpm": bpm,
            "bpm_source": bpm_source,
            "key": key,
            "key_source": key_source,
            "camelot": camelot,
            "energy_dj": energy_dj,
            "duration": duration,
            "artwork_url": artwork_url,
            "artwork_source": artwork_source,
            "filename": file.filename,
            "reanalyzed": True,
        }
        
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"Error identificando: {tb}")
        # Persistir en analysis_errors: /identify relanza como HTTPException(500),
        # que el middleware global ignora a proposito (solo loguea 500 NO
        # manejados). Sin esto, un fallo real de /identify solo salia en los
        # logs de Render y era invisible para el panel admin.
        try:
            db.log_analysis_error(
                device_id=request.headers.get('X-Device-Id'),
                filename=getattr(file, 'filename', None),
                fingerprint=None,
                error_class=type(e).__name__,
                error_msg=str(e),
                traceback_str=tb,
                endpoint='/identify',
            )
        except Exception:
            pass
        # El texto de la excepción (rutas, SQL, internals) no debe viajar a un
        # cliente anónimo: ya queda en el log de arriba con el detalle completo.
        raise HTTPException(500, "Error interno")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        if fragment_path and os.path.exists(fragment_path):
            os.unlink(fragment_path)

# ==================== RECONOCIMIENTO DE AUDIO (SHAZAM-LIKE) ====================

# Cuánto audio preprocesa /recognize, como mucho. AudD reconoce con un trozo:
# `_audd_clip_if_large` le manda 0:30→0:50 de lo que salga de aquí, y un
# minuto en WAV (5,3 MB) sigue pasando de su umbral, así que AudD recibe la
# MISMA ventana que antes. Lo que cambia es el coste: el backfill de portadas
# del escritorio sube 6 MB de cada tema (origen=portada), y normalizar el tema
# entero con `loudnorm` eran 10-15 s de CPU por petición, muchas veces pasando
# del tope de 15 s (log de Render, 2026-10-07: «ffmpeg normalize timeout»).
# Un clip de Escuchar dura 12 s: el tope no le toca.
SEGUNDOS_PARA_RECONOCER = 60


def _preprocess_audio_for_recognition(input_path: str, output_path: str, strategy: str = "normalize") -> bool:
    """
    Preprocesa audio para mejorar la detección por AudD.
    Convierte a WAV 44.1kHz mono y aplica filtros según la estrategia.

    Estrategias:
    - "normalize": Normalización de volumen + high-pass filter (elimina ruido grave ambiente)
    - "aggressive": Normalización agresiva + filtro de ruido más fuerte + compresión
    - "raw_wav": Solo conversión a WAV sin procesamiento (fallback)
    """
    import subprocess
    try:
        # Ver comentario en generate_preview_snippet sobre FFMPEG_BIN.
        ffmpeg_bin = os.environ.get('FFMPEG_BIN', 'ffmpeg')
        if strategy == "normalize":
            # Normalizar volumen + filtro high-pass a 80Hz (elimina ruido de ambiente/aire acondicionado)
            # + limitar frecuencias altas innecesarias para fingerprinting
            cmd = [
                ffmpeg_bin, '-y', '-t', str(SEGUNDOS_PARA_RECONOCER), '-i', input_path,
                '-af', 'highpass=f=80,lowpass=f=16000,loudnorm=I=-16:TP=-1.5:LRA=11,silenceremove=start_periods=1:start_silence=0.5:start_threshold=-40dB:stop_periods=-1:stop_silence=0.3:stop_threshold=-40dB',
                '-ar', '44100', '-ac', '1',
                '-acodec', 'pcm_s16le',
                output_path
            ]
        elif strategy == "aggressive":
            # Filtrado más agresivo: banda 200-8000Hz (rango vocal/melódico principal),
            # compresión dinámica fuerte para igualar volúmenes, normalización
            cmd = [
                ffmpeg_bin, '-y', '-t', str(SEGUNDOS_PARA_RECONOCER), '-i', input_path,
                '-af', 'highpass=f=200,lowpass=f=8000,acompressor=threshold=-20dB:ratio=6:attack=5:release=50,loudnorm=I=-14:TP=-1:LRA=7,silenceremove=start_periods=1:start_silence=0.3:start_threshold=-35dB:stop_periods=-1:stop_silence=0.2:stop_threshold=-35dB',
                '-ar', '44100', '-ac', '1',
                '-acodec', 'pcm_s16le',
                output_path
            ]
        else:  # raw_wav
            # Solo convertir a WAV sin procesamiento
            cmd = [
                ffmpeg_bin, '-y', '-t', str(SEGUNDOS_PARA_RECONOCER), '-i', input_path,
                '-ar', '44100', '-ac', '1',
                '-acodec', 'pcm_s16le',
                output_path
            ]

        run_kwargs = {
            'capture_output': True, 'timeout': 15,
        }
        if os.name == 'nt':
            run_kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW

        result = subprocess.run(cmd, **run_kwargs)

        if result.returncode != 0:
            stderr = result.stderr.decode('utf-8', errors='replace')
            # stderr[:200] solo recoge el banner de version de ffmpeg. Nos
            # quedamos con las lineas que parecen errores reales o el tail.
            err_lines = [ln for ln in stderr.splitlines() if ln and (
                ln.lower().startswith('error') or 'invalid' in ln.lower()
                or 'no such file' in ln.lower() or 'failed' in ln.lower()
            )]
            real_err = ' | '.join(err_lines[-3:])[:400] if err_lines else stderr[-400:].strip()
            logger.error(f"  [Recognize] ffmpeg {strategy} exit {result.returncode}: {real_err or 'unknown'}")
            return False

        # Verificar que el archivo resultante tiene contenido útil
        if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            return True

        logger.info(f"  [Recognize] ffmpeg {strategy}: archivo resultante muy pequeño o vacío")
        return False

    except subprocess.TimeoutExpired:
        logger.info(f"  [Recognize] ffmpeg {strategy} timeout")
        return False
    except Exception as e:
        logger.error(f"  [Recognize] ffmpeg {strategy} error: {e}")
        return False


def _audd_clip_if_large(audio_path: str, threshold_mb: float = 4.0) -> Optional[str]:
    """Si el fichero supera [threshold_mb], recorta ~20s a mp3 128k mono con
    ffmpeg y devuelve la ruta del clip (el caller la borra). Devuelve None si
    no hace falta recortar o si ffmpeg falla (→ el caller envía el original).

    AudD rechaza payloads grandes con 413. El preprocesado de /recognize genera
    WAV de pista COMPLETA (varios MB); AudD reconoce con un fragmento, así que
    lo acotamos antes de enviar. Prueba 0:30→0:50 y cae a 0:00→0:20 en tracks
    cortos.
    """
    import subprocess as _sp
    try:
        if os.path.getsize(audio_path) <= threshold_mb * 1024 * 1024:
            return None
    except OSError:
        return None

    clip_path = f"{audio_path}.audd20.mp3"
    for seek in (['-ss', '30'], []):
        try:
            # '-map 0:a:0 -vn': PREVENTIVO, no un fallo observado. Hoy el unico
            # llamador es _send_to_audd desde /recognize, que pasa el WAV ya
            # preprocesado — un WAV no lleva caratula, asi que la trampa de
            # generate_preview_snippet no llega a dispararse aqui. Se blinda
            # igual porque la salida SI es .mp3: el dia que a esta funcion le
            # entre el fichero original (o cualquier formato con APIC) ffmpeg
            # arrastraria la imagen y una caratula corrupta tumbaria el recorte
            # — y aqui el fallo seria MUDO (returncode != 0 → se envia el
            # fichero entero a AudD, que responde 413), no un error en el log.
            cmd = ['ffmpeg', '-y'] + seek + ['-i', audio_path,
                   '-map', '0:a:0', '-vn', '-ac', '1',
                   '-ar', '22050', '-b:a', '128k', '-t', '20', clip_path]
            r = _sp.run(cmd, capture_output=True, timeout=30)
            if r.returncode == 0 and os.path.exists(clip_path) \
                    and os.path.getsize(clip_path) > 0:
                return clip_path
        except (OSError, _sp.SubprocessError):
            break
    if os.path.exists(clip_path):
        try:
            os.unlink(clip_path)
        except OSError:
            pass
    return None


def _recognize_reason(track_data, audio_processed: bool) -> str:
    """Desenlace de un intento/sesion de Escuchar, para `audd_call_log.reason`.

    Los tres casos son los que /recognize ya distinguia para el mensaje al
    usuario; aqui se persisten para poder medirlos:
      - 'matched'        → hubo match.
      - 'no_match'       → AudD proceso el audio y NO conoce el track. Techo de
                           su catalogo: reintentar es tirar cuota.
      - 'audio_unusable' → AudD no pudo generar huella (ruido/silencio/corto).
                           Acercar el micro SI puede ayudar.
    """
    if track_data:
        return 'matched'
    return 'no_match' if audio_processed else 'audio_unusable'


def _send_to_audd(audio_path: str, api_token: str, timeout: int = 30):
    """
    Envía audio a AudD. Devuelve (track_data, processed_ok):
      - track_data: dict del match o None si no se identifica.
      - processed_ok: True si AudD PROCESO el audio (status='success', haya match
        o no). False si AudD no pudo generar huella (audio invalido/silencioso) o
        hubo error HTTP / no se envio.
    La distincion importa para el fan-out de estrategias: si AudD proceso el
    audio pero no hubo match, el track NO esta en su base — reintentar con otro
    preprocesado del MISMO contenido no va a crear un match (se ahorran llamadas).
    Solo merece la pena reintentar cuando AudD no pudo fingerprintear.
    """
    clip_path = _audd_clip_if_large(audio_path)
    send_path = clip_path or audio_path

    # Guard duro: AudD rechaza payloads >10MB con 413 (y consume igual el cap
    # global de llamadas). Si tras intentar recortar el fichero SIGUE por encima
    # del límite —típico de un MP3 con basura/headers rotos que ni ffmpeg pudo
    # decodificar para generar el clip— no lo mandamos: sería un 413 garantizado.
    # Mejor omitir (el track no se identifica, pero no gastamos cuota ni ancho
    # de banda ni bloqueamos el worker con un upload inútil).
    try:
        send_size = os.path.getsize(send_path)
        if send_size > 9 * 1024 * 1024:
            logger.warning(
                f"  [AudD] payload {send_size // 1024 // 1024}MB > límite 10MB y "
                f"el recorte no lo redujo (audio ilegible); se omite el envío."
            )
            if clip_path and os.path.exists(clip_path):
                try:
                    os.unlink(clip_path)
                except OSError:
                    pass
            return None, False  # no se envio -> otro preprocesado podria valer
    except OSError:
        pass

    try:
        # Un motor local sin token propio la pide a Render (`post_a_audd`).
        audd_response = post_a_audd(
            send_path,
            {'api_token': api_token,
             # Sin 'musicbrainz': /recognize no lo usa y lo pediamos en
             # cada llamada (cada servicio extra es metadata que AudD
             # tiene que ir a buscar antes de contestar).
             'return': 'spotify,deezer,apple_music'},
            timeout, via='recognize')
    finally:
        if clip_path and os.path.exists(clip_path):
            try:
                os.unlink(clip_path)
            except OSError:
                pass

    if audd_response.status_code != 200:
        logger.error(f"  [AudD] HTTP error: {audd_response.status_code}")
        return None, False

    result = audd_response.json()

    if result.get('status') != 'success':
        error_msg = result.get('error', {}).get('error_message', 'Unknown error')
        # AudD devuelve mensajes largos (~500 chars con links y FAQ).
        # Truncamos para no inundar logs. Bajamos a warning porque el
        # caso comun es "audio invalido / silencioso / muy corto" que no
        # es un bug nuestro y tenemos fallback con preprocesamiento.
        short_msg = error_msg.split('.')[0][:140] if error_msg else 'unknown'
        logger.warning(f"  [AudD] API rechazo audio: {short_msg}")
        return None, False  # no pudo fingerprintear -> reintentar SI vale la pena

    track_data = result.get('result')
    if track_data:
        logger.info(f"  [AudD] ✓ Identificado: {track_data.get('artist')} - {track_data.get('title')}")
    else:
        # status=success pero sin match: AudD fingerprinteo bien y no conoce el
        # track. processed_ok=True -> el caller NO reintenta (seria en balde).
        logger.info("  [AudD] audio procesado pero sin match (track no en AudD)")

    return track_data, True


# Quien llama a /recognize (ver el ALTER de `origen` en database.py). El mismo
# endpoint sirve al boton Escuchar del movil y, desde el escritorio, al backfill
# de portadas y al «Identificar» del diálogo Editar. Hasta el 2026-09-29 no se
# distinguian, y
# la tasa de `no_match` «de Escuchar» llevaba dentro ficheros de biblioteca.
_ORIGENES_RECOGNIZE = ('escuchar', 'portada', 'editar')
_SESION_VALIDA = re.compile(r'^[A-Za-z0-9_-]{1,64}$')


def _origen_de_recognize(origen: Optional[str],
                         device_id: Optional[str]) -> Optional[str]:
    """Quien llama. Lo dice el cliente desde el 2026-09-29; si no lo dice (un
    cliente anterior), el tipo de aparato con que se registro: un movil es
    Escuchar, y un escritorio es el backfill de portadas o el «Identificar» del
    diálogo Editar, sin poder separarlos ('escritorio'). None = no se sabe."""
    o = (origen or '').strip().lower()
    if o in _ORIGENES_RECOGNIZE:
        return o
    try:
        familia = platform_family(tipo_de_aparato(device_id)) if device_id else None
    except Exception:  # noqa: BLE001 - clasificar nunca tumba Escuchar
        familia = None
    if familia == 'mobile':
        return 'escuchar'
    if familia == 'desktop':
        return 'escritorio'
    return None


# ── Escuchar: el interruptor de la latencia (2026-09-29) ──
# De los ~15 s que tarda un acierto, ~12 son la grabacion del primer clip, y
# todo el audio de Escuchar pasa por ffmpeg (loudnorm + WAV de ~1 MB) antes de
# ir a AudD. Las dos cosas pueden bajar el tiempo y las dos pueden empeorar el
# acierto, asi que se cambian desde aqui, SIN release, y cada pulsacion apunta
# con cual se hizo (`audd_call_log.variante`) para compararlas en el panel:
#
#   ESCUCHAR_PRIMER_CLIP_S  segundos del PRIMER clip que graba el movil (5-12;
#                           12 = lo de siempre). Lo lee el movil de
#                           /escuchar/ajustes al arrancar; solo lo obedecen las
#                           versiones desde la 2026-09-29.
#   ESCUCHAR_ENVIO          'directo' = el primer intento manda a AudD el AAC
#                           tal cual lo grabo el movil (~190 KB, sin ffmpeg);
#                           si AudD no saca huella, se sigue con los
#                           preprocesados de siempre. Cualquier otro valor =
#                           'ffmpeg', lo de siempre. Lo aplica el servidor, asi
#                           que vale para TODOS los moviles, tambien los
#                           publicados. Solo Escuchar: el escritorio (portadas,
#                           Editar) manda ficheros enteros y no espera a nadie.
#   ESCUCHAR_MOTOR          'shazam' = el movil reconoce con ShazamKit EN EL
#                           APARATO (en streaming, gratis) y solo si Shazam no
#                           lo encuentra manda a /recognize el MISMO audio que
#                           ya grabo (AudD detras). Cualquier otro valor =
#                           'audd', lo de siempre. Lo obedecen solo los moviles
#                           que lo tienen (iPhone desde la 2026-09-30); los
#                           demas siguen con AudD sin enterarse.
#   ESCUCHAR_AUDD_TRAS_S    con Shazam delante: segundos de grabacion antes de
#                           mandar a AudD el PRIMER segmento (entre el primer
#                           clip y 20, lo que Shazam sigue escuchando). AudD
#                           recibe igual los ULTIMOS `primer_clip_s` segundos;
#                           lo que cambia es cuanto se le deja a Shazam antes
#                           de pagar AudD. Sin la variable, o por debajo del
#                           clip = al cerrar el primer clip, lo de siempre.
#                           Motivo: en la primera prueba, Panic salio a AudD a
#                           los 12 s y Shazam lo caso a los 13,5 (y AudD dio
#                           otro tema). Se decide con `resueltas_por` y las
#                           llamadas a AudD por pulsacion de cada variante.
#   ESCUCHAR_SHAZAM_TEMPO   '1' = con Shazam delante, si la pulsacion acaba
#                           sin acierto, el movil prueba Shazam con el audio
#                           a otras velocidades (±2/4/6/8 %): un DJ que pincha
#                           con el pitch movido deja el tema irreconocible
#                           para una huella hecha a su velocidad. Firma y
#                           busqueda en el aparato, gratis (no toca AudD).
#                           Experimento: el panel cuenta los rescates en
#                           `movil_30d.rescatadas_por_tempo` y la variante
#                           lleva `+tempo`.
#
# En Render: Environment → cambiar la variable → «Save and deploy» (reinicia
# con el mismo codigo). Volver atras es borrar la variable.
_CLIP_DE_SIEMPRE = 12   # lo que graban todas las versiones publicadas
_CLIP_MINIMO = 5
_ENVIOS_ESCUCHAR = ('ffmpeg', 'directo')
_AUDD_TRAS_MAXIMO = 20  # lo que Shazam sigue escuchando (`shazamHastaS`)
_MOTORES_ESCUCHAR = ('audd', 'shazam')


def _ajustes_de_escuchar() -> dict:
    """El interruptor. Se lee en cada peticion, no al importar el modulo, para
    que los tests puedan cambiarlo (en Render cambiar la variable reinicia el
    servicio igual)."""
    try:
        clip = int((os.getenv('ESCUCHAR_PRIMER_CLIP_S') or '').strip()
                   or _CLIP_DE_SIEMPRE)
    except ValueError:
        clip = _CLIP_DE_SIEMPRE
    clip = max(_CLIP_MINIMO, min(_CLIP_DE_SIEMPRE, clip))
    envio = (os.getenv('ESCUCHAR_ENVIO') or '').strip().lower()
    if envio not in _ENVIOS_ESCUCHAR:
        envio = 'ffmpeg'
    ajustes = {'primer_clip_s': clip, 'envio': envio,
               'motor': _motor_de(os.getenv('ESCUCHAR_MOTOR'))}
    # Solo si retrasa algo: sin ella, la respuesta es la de siempre.
    tras = _audd_tras_de(os.getenv('ESCUCHAR_AUDD_TRAS_S'), clip,
                         _AUDD_TRAS_MAXIMO)
    if tras:
        ajustes['audd_tras_s'] = tras
    # Solo si esta encendido: sin el, la respuesta es la de siempre.
    if _si(os.getenv('ESCUCHAR_SHAZAM_TEMPO')):
        ajustes['shazam_tempo'] = True
    return ajustes


def _si(valor) -> bool:
    """'1', 'si', 'true', 'on'… Lo que no sea un si claro es no."""
    return str(valor or '').strip().lower() in ('1', 'si', 'sí', 'true', 'on',
                                                'yes')


def _audd_tras_de(valor: Optional[str], clip: int,
                  maximo: int = 60) -> Optional[int]:
    """Segundos de grabacion antes del primer envio a AudD con Shazam
    delante, si retrasan algo (mas que el primer clip); si no, None = al
    cerrar el primer clip, lo de siempre."""
    try:
        s = int(str(valor).strip())
    except (TypeError, ValueError):
        return None
    if s <= clip:
        return None
    return min(s, maximo)


def _motor_de(valor: Optional[str]) -> str:
    """'shazam' o 'audd'. Lo que no sea 'shazam' es lo de siempre."""
    m = (valor or '').strip().lower()
    return m if m in _MOTORES_ESCUCHAR else 'audd'


def _primer_clip_de(valor: Optional[str]) -> int:
    """Los segundos del primer clip de la pulsacion, segun el movil. Sin dato
    (una version publicada, que no lo manda) = 12: es lo que graban todas."""
    try:
        s = int(str(valor).strip())
    except (TypeError, ValueError):
        return _CLIP_DE_SIEMPRE
    return s if 1 <= s <= 60 else _CLIP_DE_SIEMPRE


def _variante_de_escuchar(primer_clip_s: int, envio: str,
                          motor: str = 'audd',
                          audd_tras_s: Optional[int] = None,
                          tempo: bool = False) -> str:
    """`12s+ffmpeg`, `8s+directo`… La etiqueta de la pulsacion en el panel.
    Con Shazam delante lleva el prefijo (`shazam+12s+ffmpeg`): el clip y el
    envio son los de AudD, que va detras con el mismo audio. Y si AudD esperó
    mas que el clip (`ESCUCHAR_AUDD_TRAS_S`), el sufijo:
    `shazam+12s+ffmpeg+audd15s`; y `+tempo` si se prueba Shazam a otras
    velocidades (`ESCUCHAR_SHAZAM_TEMPO`). Espejo de `_variante_del_evento`
    (panel) y de `AjustesDeEscuchar.variante` (movil)."""
    base = f"{primer_clip_s}s+{envio}"
    if motor != 'shazam':
        return base
    sufijo = (f"+audd{audd_tras_s}s"
              if audd_tras_s and audd_tras_s > primer_clip_s else '')
    if tempo:
        sufijo += '+tempo'
    return f"shazam+{base}{sufijo}"


def _sesion_de_recognize(sesion_id: Optional[str]) -> Optional[str]:
    """La pulsacion a la que pertenece la peticion, o None si no viene o no
    tiene forma de id (es texto del cliente: no se guarda cualquier cosa)."""
    s = (sesion_id or '').strip()
    return s if _SESION_VALIDA.match(s) else None


def _portada_de_audd(track_data: dict) -> Optional[str]:
    """La portada que AudD ya trae del tema reconocido: Spotify, Apple Music o
    Deezer. Es la del audio EXACTO que sono y no cuesta ni una peticion."""
    def _d(v):
        return v if isinstance(v, dict) else {}
    album_sp = _d(_d(track_data.get('spotify')).get('album'))
    imagenes = album_sp.get('images')
    if isinstance(imagenes, list) and imagenes and isinstance(imagenes[0], dict) \
            and imagenes[0].get('url'):
        return imagenes[0]['url']
    url_am = _d(_d(track_data.get('apple_music')).get('artwork')).get('url')
    if isinstance(url_am, str) and url_am:
        return url_am.replace('{w}', '600').replace('{h}', '600')
    album_dz = _d(_d(track_data.get('deezer')).get('album'))
    for k in ('cover_xl', 'cover_big', 'cover_medium'):
        if isinstance(album_dz.get(k), str) and album_dz[k]:
            return album_dz[k]
    return None


def _portada_servible(ficha: Optional[dict]) -> Optional[str]:
    """La portada de la ficha SOLO si este servidor la tiene: la URL se arma
    aqui con la huella, no se copia la cadena guardada en la fila. Esa cadena
    puede ser la de OTRO servidor (el motor local que analizo el tema:
    127.0.0.1, que un movil no alcanza nunca) o una de Render cuyo fichero ya
    no esta. Hasta el 2026-09-29 Escuchar la mandaba tal cual y por DELANTE
    de la de AudD, y el movil pintaba un hueco (visto con «Adagio for
    Strings», que tiene ficha en la comunidad)."""
    fp = (ficha or {}).get('fingerprint')
    if not fp or not ARTWORK_CACHE_DIR:
        return None
    for ext in ('jpg', 'png', 'jpeg', 'webp', 'gif'):
        if os.path.exists(os.path.join(ARTWORK_CACHE_DIR, f"{fp}.{ext}")):
            return f"{BASE_URL}/artwork/{fp}"
    return None


def _mejorar_ficha_con_la_comunidad(ficha: dict) -> dict:
    """La ficha de Escuchar con lo MEJOR que sabe la memoria colectiva de ese
    tema (`_lo_mejor_para`: el cluster acustico y lo importado de Rekordbox,
    Traktor y VirtualDJ), no la fila suelta que casó. Hasta el 2026-09-29
    Escuchar —la pantalla que mas presume de memoria colectiva— enseñaba la
    fila tal cual. Solo SUBE de fiabilidad; best-effort."""
    fp = ficha.get('fingerprint')
    if not fp:
        return ficha
    try:
        # a_render=False: en el motor local (el escritorio identificando con
        # su propio motor) no se hace un viaje a Render por cada tema.
        best = _lo_mejor_para(fp, ficha.get('acoustic_id'), a_render=False)
        if not best:
            return ficha
        campos = ('bpm', 'bpm_source', 'key', 'camelot', 'key_source',
                  'genre', 'genre_source', 'first_beat', 'grid_source')
        ns = SimpleNamespace(**{c: ficha.get(c) for c in campos})
        _adopt_better_metadata(ns, best)
        for c in campos:
            v = getattr(ns, c)
            if v is not None and v != ficha.get(c):
                ficha[c] = v
    except Exception as e:  # noqa: BLE001 - mejorar nunca tumba la ficha
        logger.warning(f"[Recognize] mejorar la ficha con la comunidad fallo: {e}")
    return ficha


def _isrc_de_audd(track_data) -> Optional[str]:
    """El ISRC de un resultado de AudD, venga arriba o dentro de
    apple_music/spotify/deezer/musicbrainz (`audd_helper.isrc_de_audd`)."""
    from audd_helper import isrc_de_audd
    return isrc_de_audd(track_data)


def _ficha_para_recognize(artist: str, title: str,
                          isrc: Optional[str]) -> Optional[dict]:
    """La ficha del tema reconocido si alguien lo analizo: la MISMA busqueda
    que /search-analyzed (`buscar_analizado`, que ya no devuelve las
    detecciones de bpm 0) y mejorada con la comunidad. Con esto el movil ya no
    tiene que volver a preguntar por /search-analyzed tras cada acierto."""
    ficha = buscar_analizado(artist, title, isrc)
    if not ficha:
        return None
    ficha = _mejorar_ficha_con_la_comunidad(ficha)
    try:
        ficha['huellas_del_tema'] = db.huellas_del_tema(
            ficha.get('fingerprint'), isrc or ficha.get('isrc'))
    except Exception as e:  # noqa: BLE001 - sin huellas, el móvil casa por nombre
        logger.warning(f"[Recognize] huellas del tema fallo: {e}")
    return ficha


def _guardar_deteccion(artist: str, title: str, album, label, isrc,
                       buscar_portada: bool) -> Optional[str]:
    """Apunta en la BD colectiva un tema que Escuchar reconocio y nadie ha
    analizado, y si se pide busca y guarda su portada. Devuelve la URL de la
    portada guardada, o None. Best-effort.

    Hace red (la busqueda de portada: Deezer, iTunes y Last.fm, 6 s de timeout
    cada una), asi que NUNCA se llama a pelo desde el `async def`: hasta el
    2026-09-29 corria dentro de /recognize y congelaba el worker entero."""
    artwork_url = None
    try:
        detect_id = hashlib.md5(
            f"{artist.lower().strip()}|{title.lower().strip()}".encode()).hexdigest()
        if buscar_portada and search_artwork_online:
            artwork_info = search_artwork_online(artist, title)
            if artwork_info:
                save_artwork_to_cache(detect_id, artwork_info['data'],
                                      artwork_info['mime_type'])
                artwork_url = f"{BASE_URL}/artwork/{detect_id}"
                logger.info(f"Artwork guardado para deteccion: {detect_id[:12]}")
        detect_data = {
            'id': detect_id,
            'filename': f"{artist} - {title}",
            'fingerprint': detect_id,
            'title': title,
            'artist': artist,
            'album': album,
            'label': label,
            'duration': 0,
            'bpm': 0,
            'key': None,
            'camelot': None,
            'energy_dj': 5,
            'genre': 'Electronic',
            'track_type': 'peak_time',
            'bpm_source': 'pending',
            'key_source': 'pending',
            'isrc': isrc,
            # Esta fila NO pasa por `_attach_acoustic` — y esta bien asi:
            # /recognize trabaja sobre un fragmento corto, y la huella de un
            # fragmento la descarta el clustering por duracion (±2,5 s), igual
            # que pasaria con el snippet de 6 s. Sacarla seria gastar CPU en
            # sembrar basura.
            #
            # Pero sin decirlo, estas filas caian en `analyzed_ok` del reparto
            # de `acoustic_gap_breakdown`, o sea contadas como «paso por fpcalc
            # y fallo: hay bug». Con 407 llamadas en 30 dias eso son ~218
            # tracks de ruido encima del numero que decide. Se marca para poder
            # descontarlas. Y por lo mismo (bpm 0, genero y energia de relleno)
            # `buscar_analizado` no la devuelve nunca como ficha.
            'analysis_status': 'recognize_only',
        }
        if not db.get_track_by_fingerprint(detect_id):
            db.save_track(detect_data)
            logger.info(f"Deteccion guardada en BD colectiva: {detect_id[:12]}")
    except Exception as e:  # noqa: BLE001 - best-effort
        logger.error(f"Error guardando deteccion en BD: {e}")
    return artwork_url


def _ms(segundos: float) -> int:
    return int(round(segundos * 1000))


def _cupo_de_escuchar_agotado(device_id: Optional[str], is_pro: bool,
                              sesion: Optional[str],
                              origen: Optional[str]) -> Optional[dict]:
    """La respuesta `cap_reached` si este aparato ya gasto el cupo de hoy, o
    None. Cuenta PULSACIONES: el reintento de una pulsacion que ya entro en el
    cupo no se queda fuera por ese mismo cupo. Sin device_id no se capa. Lo
    comparten /recognize y /recognize/shazam: el cupo es de pulsaciones, no de
    lo que cuesta cada una."""
    if not device_id:
        return None
    # El `is_pro` de la app solo vale con PRO_DECIDE_EL_SERVIDOR apagado.
    is_pro = _pro.es_pro_para_escuchar(device_id, is_pro)
    recognize_cap = RECOGNIZE_PRO_DAILY_CAP if is_pro else RECOGNIZE_FREE_DAILY_CAP
    try:
        used_today = db.count_recognition_sessions_today(device_id)
    except Exception:
        used_today = 0
    if used_today < recognize_cap:
        return None
    try:
        if db.sesion_contada_hoy(device_id, sesion):
            return None
    except Exception:
        pass
    logger.info(
        f"[Recognize] cap alcanzado device={device_id[:8]} "
        f"used={used_today} cap={recognize_cap} pro={is_pro} "
        f"origen={origen}")
    return {
        "status": "cap_reached",
        "is_pro": is_pro,
        "cap": recognize_cap,
        "used": used_today,
        "message": "Límite diario de Escuchar alcanzado. Vuelve mañana."
        if is_pro else
        "Has alcanzado el límite diario gratuito de Escuchar.",
    }


def _cupo_de_portadas_agotado(device_id: Optional[str],
                              origen: Optional[str]) -> Optional[dict]:
    """La respuesta `cap_reached` si este aparato ya gastó hoy sus
    `PORTADA_AUDD_DIA` llamadas a AudD buscando portadas, o None. Cuenta
    LLAMADAS (lo que cuesta), no peticiones. Solo el backfill de portadas
    (origen=portada): ni Escuchar ni el «Identificar» de Editar, que los pide
    el DJ. Sin device_id no se capa (el rate-limit por IP lo cubre)."""
    if origen != 'portada' or not device_id:
        return None
    try:
        usadas = db.llamadas_de_portada_hoy(device_id)
    except Exception:  # noqa: BLE001 - contar nunca tumba la petición
        return None
    if usadas < PORTADA_AUDD_DIA:
        return None
    # Pasado el cupo gratis, se mira si es Pro (no antes: es una consulta más).
    es_pro = _pro.es_pro(device_id)
    cupo = PORTADA_AUDD_DIA_PRO if es_pro else PORTADA_AUDD_DIA
    if usadas < cupo:
        return None
    logger.info(f"[Recognize] cupo de portadas lleno device={device_id[:8]} "
                f"usadas={usadas} cupo={cupo}")
    return {
        "status": "cap_reached",
        "origen": "portada",
        "is_pro": es_pro,
        "cap": cupo,
        "used": usadas,
        "message": "Cupo diario de portadas lleno. Mañana sigue.",
    }


class AciertoDeShazam(BaseModel):
    """Lo que ShazamKit encontro en el movil (`SHMediaItem`). Texto del
    cliente: se acota antes de guardarlo."""
    artist: str
    title: str
    isrc: Optional[str] = None
    apple_music_url: Optional[str] = None
    artwork_url: Optional[str] = None
    web_url: Optional[str] = None
    shazam_id: Optional[str] = None
    device_id: Optional[str] = None
    is_pro: bool = True
    origen: Optional[str] = None
    sesion_id: Optional[str] = None
    primer_clip_s: Optional[str] = None
    audd_tras_s: Optional[str] = None
    shazam_tempo: Optional[str] = None


def _texto_de_shazam(v: Optional[str], largo: int = 300) -> Optional[str]:
    v = (v or '').strip()
    return v[:largo] if v else None


def _url_de_shazam(v: Optional[str]) -> Optional[str]:
    """Solo https: es una URL que el movil va a abrir o a pintar."""
    v = _texto_de_shazam(v, 1000)
    return v if v and v.startswith('https://') else None


@app.post("/recognize/shazam")
async def recognize_shazam(acierto: AciertoDeShazam, request: Request,
                           background_tasks: BackgroundTasks):
    """Un acierto de ShazamKit (2026-09-30, `ESCUCHAR_MOTOR=shazam`).

    Shazam reconoce EN EL MOVIL y en streaming, asi que aqui no llega audio:
    llega el tema. Lo que hace el servidor es lo mismo que tras un acierto de
    AudD —la ficha de la memoria colectiva, la portada y el apunte de la
    deteccion— y el marcador de la pulsacion, para que el cupo y el panel la
    cuenten como una de Escuchar (`motor='shazam'`, sin llamada a AudD). La
    respuesta tiene la MISMA forma que la de /recognize.
    """
    t_inicio = time.perf_counter()
    check_rate_limit(get_client_ip(request))
    artist = _texto_de_shazam(acierto.artist)
    title = _texto_de_shazam(acierto.title)
    if not artist or not title:
        raise HTTPException(400, "artist y title requeridos")
    isrc = _texto_de_shazam(acierto.isrc, 20)
    device_id = _texto_de_shazam(acierto.device_id, 100)
    origen = _origen_de_recognize(acierto.origen, device_id)
    sesion = _sesion_de_recognize(acierto.sesion_id)
    ajustes = _ajustes_de_escuchar() if origen == 'escuchar' else None
    envio = ajustes['envio'] if ajustes else 'ffmpeg'
    clip = _primer_clip_de(acierto.primer_clip_s)
    variante = (_variante_de_escuchar(clip, envio, 'shazam',
                                      _audd_tras_de(acierto.audd_tras_s, clip),
                                      _si(acierto.shazam_tempo))
                if origen == 'escuchar' else None)

    cupo = _cupo_de_escuchar_agotado(device_id, acierto.is_pro, sesion, origen)
    if cupo:
        return cupo

    fila_marcador = None
    try:
        fila_marcador = db.log_audd_call(
            fingerprint='recognize_session', success=True, artist=artist,
            title=title, source='recognize_session', device_id=device_id,
            reason='matched', origen=origen, sesion=sesion, variante=variante,
            motor='shazam')
    except Exception as e:  # noqa: BLE001 - apuntar nunca tumba el acierto
        logger.warning(f"[Recognize/Shazam] log sesion fallo: {e}")

    t0 = time.perf_counter()
    try:
        backend_analysis = await run_in_threadpool(
            _ficha_para_recognize, artist, title, isrc)
    except Exception as e:  # noqa: BLE001 - sin ficha, el acierto vale igual
        logger.warning(f"[Recognize/Shazam] buscar la ficha fallo: {e}")
        backend_analysis = None
    ms_ficha = _ms(time.perf_counter() - t0)
    try:
        db.apuntar_ficha(fila_marcador, bool(backend_analysis))
    except Exception as e:  # noqa: BLE001 - apuntar nunca tumba el acierto
        logger.warning(f"[Recognize/Shazam] apuntar la ficha fallo: {e}")

    apple_music_url = _url_de_shazam(acierto.apple_music_url)
    web_url = _url_de_shazam(acierto.web_url)
    # La portada de Shazam es la de la grabacion EXACTA que sono (como la de
    # AudD); detras, la de la ficha solo si Render la sirve.
    portada = (_url_de_shazam(acierto.artwork_url)
               or _portada_servible(backend_analysis))
    if backend_analysis:
        backend_analysis['artwork_url'] = portada
    else:
        background_tasks.add_task(
            _guardar_deteccion, artist, title, None, None, isrc, True)

    logger.info(
        f"[Recognize/Shazam] origen={origen or 'sin_origen'} "
        f"variante={variante or '-'} ficha={'si' if backend_analysis else 'no'} "
        f"ficha_ms={ms_ficha} total={_ms(time.perf_counter() - t_inicio)}ms")
    return {
        "status": "found",
        "motor": "shazam",
        "artist": artist,
        "title": title,
        "album": None,
        "release_date": None,
        "label": None,
        "isrc": isrc,
        "spotify": None,
        "deezer": None,
        # Las guias de ShazamKit piden enlazar el tema en Apple Music.
        "apple_music": {"url": apple_music_url} if apple_music_url else None,
        "shazam": {"url": web_url,
                   "id": _texto_de_shazam(acierto.shazam_id, 40)},
        "artwork_url": portada,
        "backend_analysis": backend_analysis,
        "busco_ficha": True,
        "envio": envio,
        "ajustes": ajustes,
        "ms_servidor": _ms(time.perf_counter() - t_inicio),
    }


@app.get("/escuchar/ajustes")
async def escuchar_ajustes():
    """Lo que el movil tiene que saber del interruptor antes de grabar: los
    segundos del primer clip y el motor (`audd` / `shazam`). Va tambien
    `envio`, para que el movil apunte en su telemetria con que variante se
    hizo cada pulsacion."""
    return _ajustes_de_escuchar()


@app.get("/shazam/token")
async def shazam_developer_token():
    """El token de ShazamKit para Android (2026-09-30, `shazam_token.py`):
    en Android el SDK pide un JWT firmado con la clave Media Services de la
    cuenta de Apple Developer, que no puede ir dentro de la app. 503 si
    Render no tiene `SHAZAM_TEAM_ID`, `SHAZAM_KEY_ID` y `SHAZAM_PRIVATE_KEY`:
    el movil sigue entonces con AudD solo. Sin auth, como el token de MusicKit
    de una web: da acceso al catalogo de Shazam, no a nada nuestro."""
    import shazam_token
    t = await run_in_threadpool(shazam_token.token_de_shazam)
    if not t:
        raise HTTPException(status_code=503, detail="ShazamKit sin configurar")
    return t


@app.post("/recognize")
async def recognize_audio(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    device_id: Optional[str] = Form(None),
    is_pro: bool = Form(True),
    origen: Optional[str] = Form(None),
    sesion_id: Optional[str] = Form(None),
    primer_clip_s: Optional[str] = Form(None),
    motor: Optional[str] = Form(None),
    audd_tras_s: Optional[str] = Form(None),
    shazam_tempo: Optional[str] = Form(None),
):
    """
    Reconoce una canción a partir de audio grabado usando AudD API.
    Preprocesa el audio (normalización, filtrado de ruido) y reintenta
    con diferentes estrategias si el primer intento falla. Con el envio
    directo (`_ajustes_de_escuchar`, solo Escuchar) el primer intento va sin
    preprocesar.

    `device_id` + `is_pro`: cableado del paywall. Escuchar es GRATIS pero con un
    cap por dispositivo/dia (RECOGNIZE_FREE_DAILY_CAP); Pro tiene uno mucho mas
    amplio (RECOGNIZE_PRO_DAILY_CAP). Sin device_id no se capa (compat con
    clientes viejos; el rate-limit por IP cubre el anonimato). El auto-AudD de
    /analyze tiene su propio cap GLOBAL, independiente de este.

    `origen` (quien llama: 'escuchar' / 'portada' / 'editar') y `sesion_id`
    (la pulsacion de Escuchar; sus reintentos mandan la misma) llegan desde el
    2026-09-29. Ver `_origen_de_recognize` y el ALTER de database.py.

    `primer_clip_s` (desde el 2026-09-29): los segundos del PRIMER clip de la
    pulsacion, que el movil saca del interruptor (`_ajustes_de_escuchar`).
    Viaja en todas las peticiones de la pulsacion: es su variante, no el largo
    de esta captura.

    `motor='shazam'` (desde el 2026-09-30): la pulsacion va con ShazamKit
    delante (`ESCUCHAR_MOTOR`) y esto es AudD detras, con el mismo audio. Solo
    cambia la variante (`shazam+12s+ffmpeg`); lo que Shazam encuentra llega
    por `/recognize/shazam`, sin audio. `audd_tras_s` (desde el 2026-10-01):
    los segundos que espero el movil antes de este primer envio a AudD
    (`ESCUCHAR_AUDD_TRAS_S`), solo para la variante (`+audd15s`). Y
    `shazam_tempo` (desde el 2026-10-01), si la pulsacion prueba Shazam a
    otras velocidades (`ESCUCHAR_SHAZAM_TEMPO`): `+tempo`.
    """
    t_inicio = time.perf_counter()
    # Rate limiting — endpoint caro (preprocesado + AudD retries).
    check_rate_limit(get_client_ip(request))

    try:
        from api_config import AUDD_API_TOKEN
    except ImportError:
        AUDD_API_TOKEN = None

    if not hay_audd(AUDD_API_TOKEN):
        raise HTTPException(500, "AudD API token no configurado en api_config.py")

    origen = _origen_de_recognize(origen, device_id)
    sesion = _sesion_de_recognize(sesion_id)
    # El interruptor solo toca Escuchar (ver `_ajustes_de_escuchar`). Va
    # tambien en la respuesta: si el movil no pudo preguntar al arrancar (Render
    # reiniciando, mala red), se entera aqui para la pulsacion siguiente.
    ajustes = _ajustes_de_escuchar() if origen == 'escuchar' else None
    envio = ajustes['envio'] if ajustes else 'ffmpeg'
    clip = _primer_clip_de(primer_clip_s)
    variante = (_variante_de_escuchar(clip, envio, _motor_de(motor),
                                      _audd_tras_de(audd_tras_s, clip),
                                      _si(shazam_tempo))
                if origen == 'escuchar' else None)

    # Cap por dispositivo/dia ANTES de gastar AudD/CPU. Sin device_id no capamos.
    cupo = _cupo_de_escuchar_agotado(device_id, is_pro, sesion, origen)
    if cupo:
        return cupo
    cupo = await run_in_threadpool(_cupo_de_portadas_agotado, device_id, origen)
    if cupo:
        return cupo

    tiempos = {'subida': 0.0, 'ffmpeg': 0.0, 'audd': 0.0, 'ficha': 0.0,
               'portada': 0.0}

    # Cada llamada a AudD de Escuchar se REGISTRA (source='recognize') para la
    # contabilidad real del gasto y para el cap por device. Antes /recognize no
    # se logueaba → el panel infravaloraba el gasto de la feature estrella.
    async def _audd_and_log(path):
        # AudD con timeout=30 es I/O de red SINCRONA. Llamarla directa desde este
        # handler async BLOQUEA el event loop del unico worker: una sesion de
        # Escuchar encadena hasta 3 intentos, o sea hasta 90 s con la API entera
        # congelada (mismo patron que ya se corrigio para librosa en /analyze).
        t0 = time.perf_counter()
        td, processed_ok = await run_in_threadpool(
            _send_to_audd, path, AUDD_API_TOKEN, 30
        )
        tiempos['audd'] += time.perf_counter() - t0
        try:
            db.log_audd_call(
                fingerprint='recognize', success=bool(td),
                artist=(td or {}).get('artist'), title=(td or {}).get('title'),
                source='recognize', device_id=device_id,
                reason=_recognize_reason(td, processed_ok),
                origen=origen, sesion=sesion, variante=variante,
            )
        except Exception as e:
            logger.warning(f"[Recognize] log_audd_call fallo: {e}")
        return td, processed_ok

    def _tiempos_al_log(desenlace: str) -> None:
        # Una linea por peticion, pase lo que pase: sin esto no hay forma de
        # saber donde se van los segundos de una pulsacion (ver HISTORIAL,
        # 2026-09-29: se estimaba sobre el codigo porque no se media en ningun
        # sitio).
        logger.info(
            f"[Recognize] origen={origen or 'sin_origen'} "
            f"variante={variante or '-'} desenlace={desenlace} "
            f"subida={_ms(tiempos['subida'])}ms ffmpeg={_ms(tiempos['ffmpeg'])}ms "
            f"audd={_ms(tiempos['audd'])}ms ficha={_ms(tiempos['ficha'])}ms "
            f"portada={_ms(tiempos['portada'])}ms "
            f"total={_ms(time.perf_counter() - t_inicio)}ms")

    tmp_path = None
    processed_paths = []
    try:
        # Upload streaming a disco (1 MB por bloque) para no saturar RAM.
        # El tope FALTABA: se contaban los bytes pero nunca se comparaban con un
        # máximo, así que este endpoint anónimo podía llenar el disco de Render.
        # Una captura de micro son ~100 KB; 100 MB es el mismo techo que /analyze
        # y sobra por varios órdenes de magnitud.
        t0 = time.perf_counter()
        total_bytes = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix='.m4a') as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(400, f"Audio demasiado grande. Máximo: {MAX_UPLOAD_MB} MB")
                tmp.write(chunk)
        tiempos['subida'] = time.perf_counter() - t0

        logger.info(f"[Recognize] Audio recibido: {file.filename} ({total_bytes} bytes)")

        if total_bytes < 1000:
            return {"status": "not_found", "message": "Audio demasiado corto o vacío"}

        # ── Estrategia multi-intento con FAN-OUT INTELIGENTE ──
        # Intento 1: Audio normalizado + filtro de ruido ambiente
        # Intento 2: Filtrado agresivo (banda vocal/melódica) + compresión
        # Intento 3: WAV sin procesar (por si los filtros eliminaron info útil)
        # Las estrategias solo se escalan si AudD NO PUDO fingerprintear el audio
        # (audio malo -> otro preprocesado puede ayudar). Si AudD proceso el
        # audio pero no hubo match, el track NO esta en AudD y reintentar con
        # otro preprocesado del mismo contenido es tirar cuota -> paramos. Caso
        # comun del DJ: temas underground/promo que AudD no conoce (huella OK,
        # sin match) -> 1 llamada en vez de 3.
        #
        # Con el envio directo (el interruptor, `_ajustes_de_escuchar`) el
        # intento 1 es el AAC tal cual, sin ffmpeg, y los preprocesados pasan a
        # ser el 2 y el 3 (solo si AudD no pudo sacar huella, como siempre).
        # `raw_wav` sobra ahi: es el mismo audio que el directo, en WAV.
        if envio == 'directo':
            strategies = ["directo", "normalize", "aggressive"]
        else:
            strategies = ["normalize", "aggressive", "raw_wav"]
        track_data = None
        audio_processed = False  # ¿AudD llego a fingerprintear algun intento?

        for i, strategy in enumerate(strategies):
            logger.info(f"[Recognize] Intento {i+1}/3 - estrategia: {strategy}")
            processed_ok = False

            if strategy == "directo":
                track_data, processed_ok = await _audd_and_log(tmp_path)
            else:
                processed_path = tmp_path.replace(
                    '.m4a', f'_processed_{strategy}.wav')
                processed_paths.append(processed_path)
                # ffmpeg: subproceso bloqueante, fuera del loop igual que AudD.
                t0 = time.perf_counter()
                preprocesado = await run_in_threadpool(
                    _preprocess_audio_for_recognition, tmp_path, processed_path,
                    strategy
                )
                tiempos['ffmpeg'] += time.perf_counter() - t0
                if preprocesado:
                    processed_size = os.path.getsize(processed_path)
                    logger.info(f"  Procesado: {processed_size} bytes")
                    track_data, processed_ok = await _audd_and_log(processed_path)
                else:
                    logger.info(f"  Intento {i+1} ({strategy}): preprocesamiento falló")
                    # Si normalize falla, intentar enviar el original
                    # directamente (con el envio directo ya se mando).
                    if strategy == "normalize" and envio != 'directo':
                        logger.info(f"  Intentando enviar archivo original sin procesar...")
                        track_data, processed_ok = await _audd_and_log(tmp_path)

            audio_processed = audio_processed or processed_ok
            if track_data:
                logger.info(f"[Recognize] ✓ Éxito en intento {i+1} ({strategy})")
                break
            if processed_ok:
                # AudD proceso el audio y no hubo match -> el track no esta en su
                # base. Otro preprocesado no va a crear un match: paramos.
                logger.info(
                    f"[Recognize] AudD sin match con audio válido (intento {i+1})"
                    f" -> no reintentar (track no está en AudD)")
                break
            logger.info(f"  Intento {i+1} ({strategy}): audio no procesable, reintentando")

        # Marcador de SESION (una peticion de /recognize que llego a AudD), base
        # del cap por dispositivo. Se registra tanto si identifico como si no
        # (un fallo tambien cuenta como uso), pero NO cuando salto el cap arriba
        # (ahi devolvimos antes sin llegar aqui). Independiente del log por
        # llamada (source='recognize') que mide el coste real. Lleva `origen` y
        # `sesion`: el cap cuenta pulsaciones y el panel separa Escuchar del
        # escritorio (`resumen_escuchar`).
        # El desenlace se calcula UNA vez y se usa para las dos cosas: sellarlo
        # en el marcador de sesion (de ahi sale el desglose del panel) y elegir
        # el mensaje que ve el usuario. Antes solo existia lo segundo y el dato
        # se perdia, asi que no habia forma de saber si los fallos de Escuchar
        # eran por el catalogo de AudD o por audio mal captado.
        session_reason = _recognize_reason(track_data, audio_processed)
        fila_marcador = None
        try:
            fila_marcador = db.log_audd_call(
                fingerprint='recognize_session', success=bool(track_data),
                artist=(track_data or {}).get('artist'),
                title=(track_data or {}).get('title'),
                source='recognize_session', device_id=device_id,
                reason=session_reason, origen=origen, sesion=sesion,
                variante=variante,
                ms=_ms(time.perf_counter() - t_inicio) if variante else None,
                motor='audd' if variante else None,
            )
        except Exception as _e:
            logger.warning(f"[Recognize] log sesion fallo: {_e}")

        if not track_data:
            # Distinguimos DOS fallos muy distintos para un mensaje honesto y
            # para que el movil decida si merece la pena reintentar:
            #   - audio_ok=True : AudD proceso el audio y NO conoce el track
            #     (no esta en su base). Reintentar es en balde -> el movil deberia
            #     parar. Mensaje: "no encontrado" (no es culpa del micro).
            #   - audio_ok=False: AudD no pudo generar huella (ruido/silencio/
            #     audio muy corto). Reintentar/acercar el micro SI puede ayudar.
            _tiempos_al_log(session_reason)
            ms_servidor = _ms(time.perf_counter() - t_inicio)
            if session_reason == 'no_match':
                logger.info("[Recognize] ✗ audio válido pero sin match (track no en AudD)")
                return {
                    "status": "not_found",
                    "audio_ok": True,
                    "reason": session_reason,
                    "message": "No encontramos esta canción en la base de datos.",
                    "ms_servidor": ms_servidor,
                    "envio": envio,
                    "ajustes": ajustes,
                }
            logger.info("[Recognize] ✗ audio no procesable (ruido/silencio)")
            return {
                "status": "not_found",
                "audio_ok": False,
                "reason": session_reason,
                "message": "No se captó bien el audio. Acerca el micro y evita el ruido.",
                "ms_servidor": ms_servidor,
                "envio": envio,
                "ajustes": ajustes,
            }

        # ── Extraer datos del resultado ──
        artist = track_data.get('artist', 'Unknown Artist')
        title = track_data.get('title', 'Unknown Title')
        album = track_data.get('album')
        release_date = track_data.get('release_date')
        label = track_data.get('label')
        isrc = _isrc_de_audd(track_data)

        spotify_data = track_data.get('spotify')
        deezer_data = track_data.get('deezer')
        apple_music_data = track_data.get('apple_music')

        logger.info(f"[Recognize] Resultado: {artist} - {title}")

        # ── La ficha de la memoria colectiva ──
        # Misma busqueda que /search-analyzed (ISRC primero, luego artista y
        # titulo) y mejorada con lo mejor del cluster. Toca SQLite (LIKE sobre
        # toda la tabla en el peor caso): fuera del event loop.
        t0 = time.perf_counter()
        try:
            backend_analysis = await run_in_threadpool(
                _ficha_para_recognize, artist, title, isrc)
        except Exception as e:  # noqa: BLE001 - sin ficha, el acierto vale igual
            logger.warning(f"[Recognize] buscar la ficha fallo: {e}")
            backend_analysis = None
        tiempos['ficha'] = time.perf_counter() - t0
        if backend_analysis:
            logger.info(f"  Ficha de la comunidad: {backend_analysis.get('id')}")
        try:
            # Cuantos aciertos salen SIN ficha (panel: `con_ficha`).
            db.apuntar_ficha(fila_marcador, bool(backend_analysis))
        except Exception as e:  # noqa: BLE001 - apuntar nunca tumba el acierto
            logger.warning(f"[Recognize] apuntar la ficha fallo: {e}")

        response = {
            "status": "found",
            "artist": artist,
            "title": title,
            "album": album,
            "release_date": release_date,
            "label": label,
            "isrc": isrc,
            "spotify": spotify_data,
            "deezer": deezer_data,
            "apple_music": apple_music_data,
            # La ficha ya viene aqui, encontrada o no (None), aplanada y con lo
            # mejor del cluster: el material del DIFERENCIADOR vs Shazam.
            # `busco_ficha` le dice al movil que este servidor ya busco como
            # /search-analyzed, asi que no hace falta volver a preguntar (un
            # servidor anterior no lo manda y el movil pregunta como siempre).
            "backend_analysis": backend_analysis,
            "busco_ficha": True,
            # Con que se mando el audio a AudD: el movil lo apunta en su
            # telemetria para comparar las variantes del interruptor.
            "envio": envio,
            "ajustes": ajustes,
        }

        # Guardar reconocimiento en BD colectiva para enriquecer futuras consultas
        if not backend_analysis and artist and title:
            if origen == 'escuchar':
                # Escuchar: el DJ esta mirando la pantalla. La portada que
                # enseña es la que AudD ya trae (la del audio exacto), y la
                # busqueda propia + el apunte en la BD van DESPUES de
                # responder. Hasta el 2026-09-29 se hacian aqui, en el camino
                # critico, y encima el movil tiraba esa portada.
                response["artwork_url"] = _portada_de_audd(track_data)
                background_tasks.add_task(
                    _guardar_deteccion, artist, title, album, label, isrc, True)
            else:
                # Escritorio (portada / editar): su contrato es la portada
                # verificada de Render en `artwork_url`, asi que se espera —
                # pero en un hilo, nunca congelando el worker.
                t0 = time.perf_counter()
                artwork_url = await run_in_threadpool(
                    _guardar_deteccion, artist, title, album, label, isrc, True)
                tiempos['portada'] = time.perf_counter() - t0
                if artwork_url:
                    response["artwork_url"] = artwork_url
        elif origen == 'escuchar':
            # La de AudD primero: es la del audio exacto, y la regla de
            # `elegir_portada` deja que AudD mejore hasta la del fichero.
            # Detras, la de la ficha solo si Render la sirve de verdad. Y la
            # ficha lleva la MISMA: el movil mira la suya antes que la de la
            # respuesta, y una URL muerta ahi tapaba la buena.
            portada = (_portada_de_audd(track_data)
                       or _portada_servible(backend_analysis))
            response["artwork_url"] = portada
            backend_analysis['artwork_url'] = portada

        _tiempos_al_log(session_reason)
        response["ms_servidor"] = _ms(time.perf_counter() - t_inicio)
        return response

    except HTTPException:
        # Los 4xx que lanzamos a propósito (p.ej. el tope de subida) tienen que
        # llegar al cliente tal cual. Sin esta rama caían en el `except
        # Exception` de abajo y se convertían en un 500 con el mensaje
        # reempaquetado, dando un error del servidor por lo que en realidad era
        # una petición inválida — y ensuciando la telemetría de errores.
        raise
    except requests.Timeout:
        logger.info("[Recognize] AudD timeout")
        raise HTTPException(504, "Timeout conectando con AudD")
    except Exception as e:
        import traceback
        logger.error(f"[Recognize] Error: {traceback.format_exc()}")
        raise HTTPException(500, "Error interno procesando el audio")
    finally:
        # Limpiar todos los archivos temporales
        for path in [tmp_path] + processed_paths:
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                except Exception:
                    pass

# ==================== CACHE COMUNITARIO (LOCAL ENGINE → RENDER) ====================

# Fuentes "profesionales" (rekordbox/traktor/virtualdj, prioridad >=100 en
# analysis_ranking). Solo pueden nacer de un import de biblioteca LOCAL en el
# cliente; el backend nunca las genera por su cuenta y los ghosts importados
# jamas pasan por /cache-analysis. Por tanto, si llegan por red SIN firmar, o
# son un cliente muy raro o son el ataque de envenenamiento.
_UNTRUSTED_SOURCE_CEILING = 100
_CLAMPED_SOURCE = 'local_engine'


def _clamp_untrusted_source(data: dict, signed: bool) -> None:
    """Degrada in-place las fuentes de maxima prioridad en payloads sin firmar.

    Se DEGRADA en lugar de rechazar para no tirar analisis legitimos de un
    cliente inesperado: el dato se guarda igual, pero con la prioridad de un
    motor local (50) en vez de la de Rekordbox (110). Asi deja de poder pisar
    el consenso comunitario y el resto del cluster acustico.
    """
    if signed:
        return
    for field in ('bpm_source', 'key_source', 'genre_source'):
        src = data.get(field)
        if get_source_priority(src) >= _UNTRUSTED_SOURCE_CEILING:
            logger.warning(
                f"[Cache] fuente '{src}' sin firmar en {field} -> degradada a "
                f"'{_CLAMPED_SOURCE}' (fp={str(data.get('fingerprint'))[:12]})"
            )
            data[field] = _CLAMPED_SOURCE


def _isrc_del_motor_local(data: dict) -> Optional[str]:
    """El ISRC que manda un motor local en `/cache-analysis`: arriba o dentro
    del detalle anidado (`analysis_json`, que es donde va hoy)."""
    from audd_helper import isrc_valido
    nested = data.get('analysis_json')
    if isinstance(nested, str):
        try:
            nested = json.loads(nested)
        except (json.JSONDecodeError, TypeError):
            nested = None
    candidatos = [data.get('isrc')]
    if isinstance(nested, dict):
        candidatos.append(nested.get('isrc'))
    for c in candidatos:
        v = isrc_valido(c)
        if v:
            return v
    return None


@app.post("/cache-analysis")
async def cache_analysis(request: Request, signed: bool = Depends(verify_write_auth)):
    """
    Recibe resultado de análisis desde motor local y lo guarda como cache comunitario.
    Esto permite que tracks analizados localmente estén disponibles para todos los usuarios
    en las búsquedas por artist/title (e.g. desde /recognize o /search-analyzed).

    El motor local envía esto automáticamente tras cada análisis exitoso.
    No sobreescribe datos existentes con mejor calidad.
    """
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(400, "JSON inválido")

    fingerprint = data.get('fingerprint')
    if not fingerprint:
        raise HTTPException(400, "fingerprint requerido")

    # Lo que analiza un motor local cuenta en la popularidad (hasta el
    # 2026-09-26 no contaba: solo sumaba el análisis hecho AQUÍ). Antes del
    # ranking, porque un tema que Render ya tiene («exists») también lo ha
    # analizado este DJ. Solo firmado: sin firma cualquiera inflaría los DJs.
    analista = str(data.pop('analista', '') or '')[:64]
    if signed and analista:
        try:
            db.increment_popularity(fingerprint, analista)
        except Exception as e:  # noqa: BLE001 - contar nunca tumba la caché
            logger.warning(f"[Popularidad] motor local: {e}")

    # Cortar el envenenamiento ANTES de que el ranking mire las prioridades.
    _clamp_untrusted_source(data, signed)
    nested_pre = data.get('analysis_json')
    if isinstance(nested_pre, dict):
        _clamp_untrusted_source(nested_pre, signed)

    # Ranking "mejor gana": comparamos bpm_source nuevo vs existente y
    # solo sobreescribimos si la nueva fuente tiene mayor prioridad (o
    # empate con existente vacio). Ver ANALYSIS_SOURCE_PRIORITY arriba.
    existing = db.get_track_by_fingerprint(fingerprint)
    if existing and not should_overwrite_analysis(existing, data):
        existing_source = '?'
        try:
            ej_raw = existing.get('analysis_json')
            if ej_raw:
                ej = json.loads(ej_raw) if isinstance(ej_raw, str) else ej_raw
                existing_source = ej.get('bpm_source', '?')
        except (json.JSONDecodeError, TypeError):
            pass
        # Lo que la fila no tiene se completa aunque no se sustituya: el ISRC
        # que AudD dio al motor local («Limpiar metadata») es lo que une lo que
        # Escuchar reconoce con la huella de este fichero.
        isrc_nuevo = _isrc_del_motor_local(data)
        if isrc_nuevo and db.completar_isrc(fingerprint, isrc_nuevo):
            logger.info(f"[Cache] {fingerprint[:12]} gana el ISRC {isrc_nuevo}")
        logger.info(
            f"[Cache] {fingerprint[:12]} skip (existente={existing_source} "
            f"prio={get_source_priority(existing_source)} "
            f">= nuevo={data.get('bpm_source', '?')} "
            f"prio={get_source_priority(data.get('bpm_source'))})"
        )
        return {"status": "exists", "fingerprint": fingerprint}

    # Detalle completo que el motor local manda anidado en `analysis_json`.
    # Lo aplanamos al top-level para que la fila guardada sea tan RICA como una
    # de /analyze directo. Antes se guardaba el nested como string (en la
    # practica "{}" por el bug del productor) y la columna quedaba "fina" — sin
    # bpm_confidence/key_confidence/structure_sections/cue_points/beat-grid — lo
    # que disparaba "[Cache] corrupto" + re-analisis cuando el track se re-subia
    # por filename desde otro dispositivo.
    nested = data.get('analysis_json')
    if isinstance(nested, str):
        try:
            nested = json.loads(nested)
        except (json.JSONDecodeError, TypeError):
            nested = {}
    if not isinstance(nested, dict):
        nested = {}

    # Construir datos para guardar: base = detalle completo anidado; encima los
    # campos resumen explicitos del payload (autoritativos: pueden venir ya
    # limpiados por AudD / corregidos por la comunidad). save_track serializa el
    # track_data ENTERO como la columna analysis_json, asi que NO re-anidamos un
    # 'analysis_json' string -> la columna queda flat, completa y parseable por
    # AnalysisResult(**analysis_json) con todo el detalle.
    track_data = {
        **{k: v for k, v in nested.items() if k != 'analysis_json'},
        'id': fingerprint,
        'fingerprint': fingerprint,
        'filename': data.get('filename', ''),
        'artist': data.get('artist', ''),
        'title': data.get('title', ''),
        'album': data.get('album', ''),
        'label': data.get('label', ''),
        'duration': data.get('duration', 0),
        'bpm': data.get('bpm', 0),
        'key': data.get('key'),
        'camelot': data.get('camelot'),
        'energy_dj': data.get('energy_dj', 5),
        'genre': data.get('genre', ''),
        'track_type': data.get('track_type', ''),
        'bpm_source': data.get('bpm_source', 'local_engine'),
        'key_source': data.get('key_source', 'local_engine'),
        'genre_source': data.get('genre_source', 'local_engine'),
        # /cache-analysis es POR DEFINICION la via por la que un analisis hecho
        # FUERA de Render (motor local) se cachea en el servidor. Sellamos el
        # origen — antes quedaba NULL y el panel lo excluia, haciendo que el
        # reparto engine pareciera "todo render". Respetamos un valor explicito
        # si el cliente lo manda.
        'engine_source': data.get('engine_source') or 'local_engine',
        # Sellar la version (explicita del payload o la del detalle anidado).
        # Sin esto quedaba NULL -> _is_analysis_current la trataba como stale.
        'analysis_version': data.get('analysis_version') or nested.get('analysis_version'),
    }

    # Huella acustica: el chromaprint (transferible) lo computo el motor local;
    # llega en el payload (top-level) o dentro del detalle anidado. Render
    # RE-resuelve el cluster contra SU BD central (el acoustic_id es local a
    # cada BD). Best-effort: sin chromaprint -> acoustic_id NULL -> fallback.
    _cp = data.get('chromaprint') or nested.get('chromaprint')
    if _cp:
        track_data['chromaprint'] = _cp
        try:
            from acoustic_fingerprint import decode_raw
            _raw = decode_raw(_cp)
            if _raw:
                track_data['acoustic_id'] = db.resolve_acoustic_cluster(
                    _raw, track_data.get('duration'),
                )
        except Exception as _e:  # noqa: BLE001 - best-effort
            logger.warning(f"[Acoustic] cache resolve fallo: {_e}")

    db.save_track(track_data)
    logger.info(f"[Cache] Análisis local cacheado: {data.get('artist', '?')} - {data.get('title', '?')} ({fingerprint[:12]})")

    return {"status": "cached", "fingerprint": fingerprint}


class ClusterBestRequest(BaseModel):
    chromaprint: str = ""       # huella acustica serializada (encode_raw base64)
    duration: Optional[float] = None
    # La huella de CONTENIDO del fichero, si se sabe: con ella entra también
    # lo que los programas de DJ dicen de ese fichero exacto, rejilla incluida.
    fingerprint: Optional[str] = None


@app.post("/cluster-best")
async def cluster_best_endpoint(request: ClusterBestRequest):
    """Dada la HUELLA ACUSTICA (chromaprint) de un track, resuelve el cluster en
    ESTA BD (Render, con la memoria colectiva de todos) y devuelve la MEJOR
    metadata (fuente mas fiable: rekordbox/beatport/consenso).

    Lo consulta el MOTOR LOCAL al analizar: como el acoustic_id es local a cada
    BD y el dedup por MD5 solo casa copias bit-identicas, este endpoint permite
    que el motor local adopte el mejor analisis de OTRO usuario del mismo audio
    aunque sea otra copia distinta. Solo lectura: no crea cluster ni guarda nada.
    """
    from acoustic_fingerprint import decode_raw
    acoustic_id = None
    raw = decode_raw(request.chromaprint) if request.chromaprint else None
    if raw:
        acoustic_id = db.find_acoustic_cluster(raw, request.duration)
    fp = re.sub(r'[^a-fA-F0-9]', '', request.fingerprint or '') or None
    if not acoustic_id and fp:
        acoustic_id = db.acoustic_ids_for([fp]).get(fp)
    if not acoustic_id and not fp:
        return {"found": False}
    best = _lo_mejor_para(fp, acoustic_id)
    if not best:
        return {"found": False}
    return {
        "found": True,
        "acoustic_id": acoustic_id,
        "bpm": best.get('bpm'),
        "bpm_source": best.get('bpm_source'),
        "first_beat": best.get('first_beat'),
        "key": best.get('key'),
        "camelot": best.get('camelot'),
        "key_source": best.get('key_source'),
        "genre": best.get('genre'),
        "genre_source": best.get('genre_source'),
    }


# ==================== LO IMPORTADO → MEMORIA COLECTIVA ====================

# Solo los programas de DJ: su BPM, su tonalidad y su rejilla los midió el
# programa y los cuadró una persona delante de los platos. El género NO viaja:
# en un XML es una etiqueta que pone cada uno, y con prioridad 110 ganaría al
# consenso de tres DJs — o sea, un cambio a mano de uno solo pasaría por
# delante de la regla de los tres.
PROGRAMAS_DE_DJ = ('rekordbox', 'traktor', 'virtualdj')
_MAX_LO_IMPORTADO = 500


class LoImportadoItem(BaseModel):
    fingerprint: str
    source: str
    bpm: Optional[float] = None
    first_beat: Optional[float] = None
    key: Optional[str] = None


class LoImportadoRequest(BaseModel):
    items: List[LoImportadoItem]


def _limpiar_lo_importado(items):
    """Lo que de verdad se guarda de un lote: huella MD5 bien formada, un
    programa de DJ, BPM entre 40 y 250, tonalidad que se entienda. Lo demás se
    descarta sin tumbar el lote."""
    validos = []
    for it in items:
        fp = re.sub(r'[^a-fA-F0-9]', '', it.fingerprint or '').lower()
        fuente = (it.source or '').lower()
        if len(fp) != 32 or fuente not in PROGRAMAS_DE_DJ:
            continue
        item = {'fingerprint': fp, 'source': fuente}
        if it.bpm is not None and 40 <= it.bpm <= 250:
            item['bpm'] = round(float(it.bpm), 2)
            if it.first_beat is not None and 0 < it.first_beat < 600:
                item['first_beat'] = float(it.first_beat)
        norm = normalize_musical_key(it.key) if it.key else None
        if norm:
            item['key'], item['camelot'] = norm
        if 'bpm' in item or 'key' in item:
            validos.append(item)
    return validos


@app.post("/community/imported")
async def lo_importado_endpoint(req: LoImportadoRequest, request: Request):
    """Lo que el Rekordbox, Traktor o VirtualDJ de este aparato dice de sus
    temas, para que llegue a todos los que tienen ese sonido.

    Hasta el 2026-09-26 lo importado se quedaba en el aparato de quien lo
    importaba (y en su sync, que es personal): el servidor tenía montado el
    ranking que lo adoptaría y nunca le llegaba nada. Con UN aparato basta
    (decisión owner: «con que se detecte una vez es suficiente»), pero tiene
    que ser uno REGISTRADO: sin `X-Device-Token` válido, 401. Es la misma
    credencial que pisar una portada.
    """
    device = dispositivo_del_token(request.headers.get("X-Device-Token", ""))
    if not device:
        raise HTTPException(401, "Device token required")
    if len(req.items) > _MAX_LO_IMPORTADO:
        raise HTTPException(400, f"Máximo {_MAX_LO_IMPORTADO} temas por petición")
    validos = _limpiar_lo_importado(req.items)
    votos = await run_in_threadpool(db.guardar_lo_importado, device, validos)
    return {"status": "ok", "votos": votos,
            "descartados": len(req.items) - len(validos)}


# ==================== IDENTIDAD VERIFICADA POR HUELLA ====================
#
# Quién es cada FICHERO según Shazam, verificado con dos trozos que encajan (la
# pasada del Mac, veredicto «seguro»). La manda el aparato que lo verificó y la
# reciben todos los que tienen ese sonido: el ISRC une lo que Escuchar
# reconoce con la huella del fichero, `/analyze` deja de pagar AudD por un tema
# que ya se sabe quién es, y el cliente pone el nombre con su propia regla
# (`IdentidadDeLaComunidad`). Lo que se manda ya viene filtrado por el cliente
# (sin «Shazam sucio»): la clasificación vive en Dart y no se reimplementa.

_MAX_IDENTIDADES = 500


class IdentidadItem(BaseModel):
    fingerprint: str
    artist: str
    title: str
    isrc: Optional[str] = None
    shazam_id: Optional[str] = None


class IdentidadesRequest(BaseModel):
    items: List[IdentidadItem]


class ConsultaIdentidadRequest(BaseModel):
    huellas: List[str]


def _limpiar_identidades(items):
    """Lo que de verdad se guarda: huella MD5 bien formada, un artista y un
    título que no sean basura, y el ISRC solo si tiene su formato. Lo demás se
    descarta sin tumbar el lote."""
    from audd_helper import is_garbage_metadata, isrc_valido
    validos = []
    for it in items:
        fp = re.sub(r'[^a-fA-F0-9]', '', it.fingerprint or '').lower()
        artista = (it.artist or '').strip()[:200]
        titulo = (it.title or '').strip()[:300]
        if len(fp) != 32 or is_garbage_metadata(artista, titulo):
            continue
        shazam_id = re.sub(r'[^0-9A-Za-z_.-]', '', it.shazam_id or '')[:40]
        validos.append({'fingerprint': fp, 'artist': artista, 'title': titulo,
                        'isrc': isrc_valido(it.isrc),
                        'shazam_id': shazam_id or None})
    return validos


@app.post("/identidad/verificada")
async def guardar_identidad_verificada(req: IdentidadesRequest, request: Request):
    """Quién es cada fichero según la pasada de Shazam de un aparato. Con una
    verificación basta, pero tiene que venir de un aparato REGISTRADO: sin
    `X-Device-Token` válido, 401 (la misma credencial que lo importado)."""
    device = dispositivo_del_token(request.headers.get("X-Device-Token", ""))
    if not device:
        raise HTTPException(401, "Device token required")
    if len(req.items) > _MAX_IDENTIDADES:
        raise HTTPException(400, f"Máximo {_MAX_IDENTIDADES} temas por petición")
    validos = _limpiar_identidades(req.items)
    hecho = await run_in_threadpool(db.guardar_identidades, device, validos)
    logger.info(f"[Identidad] {hecho['guardadas']} guardadas "
                f"({hecho['isrc_completados']} ISRC nuevos en tracks), "
                f"{len(req.items) - len(validos)} descartadas")
    return {"status": "ok", **hecho,
            "descartadas": len(req.items) - len(validos)}


@app.post("/identidad/verificada/retirar")
async def retirar_identidad_verificada(req: ConsultaIdentidadRequest,
                                       request: Request):
    """Quita lo que ESTE aparato verificó de esas huellas (el DJ lo descartó
    al revisarlo, o su pasada dejó de darlo por seguro). Lo de otros aparatos
    se queda. Mismo token que mandarlo."""
    device = dispositivo_del_token(request.headers.get("X-Device-Token", ""))
    if not device:
        raise HTTPException(401, "Device token required")
    if len(req.huellas) > _MAX_IDENTIDADES:
        raise HTTPException(400, f"Máximo {_MAX_IDENTIDADES} huellas por petición")
    huellas = [re.sub(r'[^a-fA-F0-9]', '', h or '').lower() for h in req.huellas]
    huellas = [h for h in huellas if len(h) == 32]
    hecho = await run_in_threadpool(db.retirar_identidades, device, huellas)
    logger.info(f"[Identidad] {hecho['retiradas']} retiradas "
                f"({hecho['isrc_quitados']} ISRC quitados de tracks)")
    return {"status": "ok", **hecho}


@app.post("/identidad/verificada/consulta")
async def consultar_identidad_verificada(req: ConsultaIdentidadRequest):
    """La identidad verificada de un lote de huellas: la de ese fichero o la
    de otra copia del mismo sonido (`exacta` dice cuál). Las que no tienen
    ninguna no salen. Sin token: es lo mismo que da una ficha por huella."""
    if len(req.huellas) > _MAX_IDENTIDADES:
        raise HTTPException(400, f"Máximo {_MAX_IDENTIDADES} huellas por petición")
    huellas = [re.sub(r'[^a-fA-F0-9]', '', h or '').lower() for h in req.huellas]
    huellas = [h for h in huellas if len(h) == 32]
    identidades = await run_in_threadpool(db.identidades_verificadas, huellas)
    return {"identidades": identidades}


@app.get("/community/de-este-aparato")
async def lo_de_este_aparato(device_id: str):
    """SOLO en el motor local: lo que este aparato dejó en la memoria colectiva
    MIENTRAS apuntaba al motor local (valoraciones, notas, votos de cambios a
    mano y rejillas corregidas).

    Hasta el 2026-09-26 el escritorio mandaba todo `/community/*` a
    `backendUrl`, que con el motor local arrancado es 127.0.0.1: las notas,
    las estrellas, las zonas de cues y los votos del EXE de Windows y del DMG
    se guardaban en la BD de esta máquina y no salían de ella. Hoy van a
    Render, y la app usa esto UNA vez para llevarse lo que quedó aquí. Las
    valoraciones sobre todo: son personales, solo viven en el servidor, y sin
    mudarlas el DJ vería desaparecer sus estrellas.

    Cada fila sale con la HUELLA del fichero, no con la clave local: el
    cluster de esta BD es de esta máquina y en Render no significa nada.

    En Render da 404: listar lo de un aparato por su id no se ofrece ahí.
    """
    if not IS_LOCAL_ENGINE:
        raise HTTPException(404, "Solo en el motor local")
    return await run_in_threadpool(db.lo_de_este_aparato, device_id)


# ==================== AudD DE LOS MOTORES LOCALES ====================
#
# El motor local (EXE de Windows y DMG) llama a AudD con su propio token al
# analizar y en Escuchar, y lo apunta en SU `audd_call_log`. Hasta el
# 2026-09-26 eso no llegaba a Render, así que `by_source_30d` —el número con el
# que se decide el precio de Pro— contaba de menos, en la proporción de
# análisis locales. Ahora cada motor manda sus totales por día y vía (sin
# huellas ni títulos) y el panel los enseña al lado de los de Render.

_DIAS_AUDD_A_RENDER = 35
_temporizador_audd: Optional[threading.Timer] = None
_cerrojo_audd = threading.Lock()


def _id_del_motor() -> str:
    """Un id estable por instalación del motor local, guardado junto a su BD.
    No es el aparato del usuario: solo sirve para que dos motores no se pisen
    los totales en Render."""
    ruta = os.path.join(os.path.dirname(os.path.abspath(DATABASE_PATH)), 'motor_id')
    try:
        with open(ruta, encoding='utf-8') as f:
            guardado = f.read().strip()
        if 8 <= len(guardado) <= 64:
            return guardado
    except OSError:
        pass
    nuevo = uuid.uuid4().hex
    try:
        with open(ruta, 'w', encoding='utf-8') as f:
            f.write(nuevo)
    except OSError:
        pass
    return nuevo


def _mandar_audd_a_render() -> bool:
    """Manda a Render los totales de AudD de este motor (los últimos días;
    Render los sustituye, así que repetir no suma). Best-effort."""
    if not IS_LOCAL_ENGINE:
        return False
    try:
        dias = db.cuentas_audd_por_dia(time.time() - _DIAS_AUDD_A_RENDER * 86400)
        if not dias:
            logger.info("[AudD→Render] nada que contar en los últimos días")
            return True
        body = json.dumps({'motor_id': _id_del_motor(), 'dias': dias}).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        headers.update(_sign_write_payload(body))
        resp = requests.post(f"{RENDER_BACKEND_URL}/audd/motor-local",
                             data=body, headers=headers, timeout=10)
        if resp.status_code != 200:
            logger.warning(f"[AudD→Render] {resp.status_code}: {resp.text[:100]}")
            return False
        logger.info(f"[AudD→Render] {sum(d['llamadas'] for d in dias)} llamadas "
                    f"de {len(dias)} días y vías, enviadas")
        return True
    except Exception as e:  # noqa: BLE001 - contar nunca tumba el motor
        logger.warning(f"[AudD→Render] sin enviar: {e}")
        return False


def _programar_audd_a_render(espera: float = 60.0) -> None:
    """Junta las llamadas de un rato en un solo envío."""
    global _temporizador_audd
    with _cerrojo_audd:
        if _temporizador_audd is not None:
            _temporizador_audd.cancel()
        _temporizador_audd = threading.Timer(espera, _mandar_audd_a_render)
        _temporizador_audd.daemon = True
        _temporizador_audd.start()


if IS_LOCAL_ENGINE:
    # Lo gastado antes de esta versión (y lo que no salió por falta de red),
    # una vez al arrancar.
    _programar_audd_a_render(espera=30.0)


class UsoAuddDia(BaseModel):
    dia: str
    source: str
    llamadas: int
    aciertos: int = 0


class UsoAuddMotorLocal(BaseModel):
    motor_id: str
    dias: List[UsoAuddDia]


_DIA = re.compile(r'\d{4}-\d{2}-\d{2}')


@app.post("/audd/motor-local")
async def audd_motor_local(req: UsoAuddMotorLocal, request: Request,
                           signed: bool = Depends(verify_write_auth)):
    """Lo que un motor local ha gastado en AudD, por día y vía (ver arriba).

    Pide la firma de escritura, como `/cache-analysis`: el motor la tiene. Lo
    que no cuadra (una vía desconocida, una fecha rara, cifras imposibles) se
    descarta sin tumbar el resto.
    """
    if not signed:
        raise HTTPException(401, "Missing X-Signature header")
    if not 8 <= len(req.motor_id) <= 64 or len(req.dias) > 100:
        raise HTTPException(400, "Envío fuera de rango")
    validos = [d.model_dump() for d in req.dias
               if _DIA.fullmatch(d.dia) and d.source in db._VIAS_AUDD
               and 0 <= d.aciertos <= d.llamadas <= 100_000]
    guardados = await run_in_threadpool(
        db.guardar_audd_motor_local, req.motor_id, validos)
    return {"status": "ok", "dias": guardados,
            "descartados": len(req.dias) - len(validos)}


# ==================== AudD PARA UN MOTOR LOCAL ====================
#
# Desde el 2026-11-13 (auditoría S3) el motor local no lleva el token de AudD
# (iba compilado en el EXE y el DMG y se sacaba con `strings`): manda aquí el
# trozo que antes mandaba a api.audd.io, con el `X-Device-Token` del aparato, y
# Render lo pasa a AudD con su token. Los cupos los pone Render: por cuenta, por
# IP y en total, al día. La respuesta es la de AudD tal cual, para que las tres
# vías del motor (`call_audd`, /identify y /recognize) no cambien.

AUDD_MOTOR_LOCAL_CUENTA_DIA = int(os.getenv('AUDD_MOTOR_LOCAL_CUENTA_DIA', '300'))
AUDD_MOTOR_LOCAL_IP_DIA = int(os.getenv('AUDD_MOTOR_LOCAL_IP_DIA', '500'))
AUDD_MOTOR_LOCAL_TOTAL_DIA = int(os.getenv('AUDD_MOTOR_LOCAL_TOTAL_DIA', '3000'))
_MAX_TROZO_PARA_AUDD = 10 * 1024 * 1024   # lo que acepta AudD


def _cupo_del_motor_local(device: str, ip: str) -> Optional[str]:
    """El primer cupo del día que ya está lleno, o None."""
    desde = time.time() - 86400
    aparatos = db._aparatos(device)   # los de su cuenta (o él solo)
    if device not in aparatos:
        aparatos.append(device)
    if db.cuenta_audd_por_render(desde, aparatos=aparatos) >= AUDD_MOTOR_LOCAL_CUENTA_DIA:
        return 'cuenta'
    if db.cuenta_audd_por_render(desde, ip=ip) >= AUDD_MOTOR_LOCAL_IP_DIA:
        return 'ip'
    if db.cuenta_audd_por_render(desde) >= AUDD_MOTOR_LOCAL_TOTAL_DIA:
        return 'total'
    return None


@app.post("/audd/motor-local/identificar")
async def audd_para_el_motor_local(request: Request,
                                   file: UploadFile = File(...),
                                   via: str = Form('analyze'),
                                   servicios: str = Form('', alias='return')):
    if IS_LOCAL_ENGINE:
        raise HTTPException(404, "Solo en Render")
    device = dispositivo_del_token(request.headers.get("X-Device-Token", ""))
    if not device:
        raise HTTPException(401, "Device token required")
    if not AUDD_API_TOKEN:
        raise HTTPException(503, "AudD no configurado")
    if via not in VIAS_POR_RENDER:
        raise HTTPException(400, "Vía desconocida")
    ip = get_client_ip(request)
    lleno = await run_in_threadpool(_cupo_del_motor_local, device, ip)
    if lleno:
        logger.info(f"[AudD←motor] cupo de {lleno} lleno ({device[:8]}…)")
        return JSONResponse(status_code=429,
                            content={"detail": "Cupo de identificaciones lleno",
                                     "cupo": lleno},
                            headers={"Retry-After": "3600"})
    pedidos = ','.join(x for x in servicios.split(',') if x in SERVICIOS_DE_AUDD)

    tmp_path = None
    try:
        total = 0
        sufijo = os.path.splitext(file.filename or '')[1][:8] or '.wav'
        with tempfile.NamedTemporaryFile(delete=False, suffix=sufijo) as tmp:
            tmp_path = tmp.name
            while True:
                bloque = await file.read(1024 * 1024)
                if not bloque:
                    break
                total += len(bloque)
                if total > _MAX_TROZO_PARA_AUDD:
                    raise HTTPException(400, "Trozo demasiado grande")
                tmp.write(bloque)
        if total < 1024:
            raise HTTPException(400, "Trozo vacío")

        r = await run_in_threadpool(
            post_a_audd, tmp_path,
            {'api_token': AUDD_API_TOKEN, 'return': pedidos}, 30, via)
        if r.status_code != 200:
            raise HTTPException(502, f"AudD: HTTP {r.status_code}")
        try:
            cuerpo = r.json()
        except ValueError:
            raise HTTPException(502, "AudD: respuesta no es JSON")
        acierto = cuerpo.get('status') == 'success' and bool(cuerpo.get('result'))
        await run_in_threadpool(db.apuntar_audd_por_render, device, ip, via, acierto)
        return JSONResponse(content=cuerpo)
    except requests.RequestException as e:
        raise HTTPException(502, f"AudD: {type(e).__name__}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class BackfillFingerprintRequest(BaseModel):
    fingerprint: str            # id/fingerprint del track existente en la BD
    chromaprint: str            # huella acustica (encode_raw base64) calculada por el CLIENTE
    duration: Optional[float] = None


@app.post("/backfill-fingerprint")
async def backfill_fingerprint_endpoint(
        request: BackfillFingerprintRequest,
        signed: bool = Depends(verify_write_auth)):
    """Backfill LIGERO de la huella acustica de un track YA analizado.

    Pasa por `verify_write_auth` desde el 2026-11-12 (auditoría, L3): el
    comentario de «AUTH DE ESCRITURA» lo contaba entre los endpoints con fase
    1 y no la llevaba, así que no salía en `write_auth_stats` y la decisión de
    `REQUIRE_WRITE_AUTH=1` no lo veía. En fase 1 nada cambia para quien llega
    sin firma (el cliente de hoy no firma esta petición): se cuenta y pasa.
    **Antes de la fase 2, el cliente tiene que firmarla**, o su backfill de
    huella pasaría a 401; `write_auth_30d.by_path` dice cuándo.

    El CLIENTE calcula el chromaprint localmente (fpcalc bundled) y lo manda con
    el fingerprint del track. Aqui resolvemos/creamos el cluster (Hamming) y le
    escribimos chromaprint + acoustic_id al track existente. NO re-analiza, NO
    sube audio, NO gasta AudD -> permite activar la memoria colectiva por sonido
    sobre la biblioteca vieja (analizada antes de que fpcalc estuviera vivo) de
    forma barata. Devuelve el cluster + la mejor metadata del cluster para que el
    cliente la adopte si sube de fiabilidad.
    """
    from acoustic_fingerprint import decode_raw
    raw = decode_raw(request.chromaprint)
    if not raw:
        return {"ok": False, "reason": "chromaprint_invalido"}
    try:
        acoustic_id = db.resolve_acoustic_cluster(raw, request.duration)
        updated = db.backfill_track_fingerprint(
            request.fingerprint, request.chromaprint, acoustic_id,
        )
    except Exception as e:  # noqa: BLE001 - best-effort, nunca 500 por esto
        logger.warning(f"[Backfill] fallo (no critico): {e}")
        return {"ok": False, "reason": "error"}
    best = db.best_cluster_analysis(acoustic_id) if acoustic_id else None
    return {
        "ok": True,
        "updated": updated,
        "acoustic_id": acoustic_id,
        "best": {
            "bpm": best.get('bpm'),
            "bpm_source": best.get('bpm_source'),
            "key": best.get('key'),
            "camelot": best.get('camelot'),
            "key_source": best.get('key_source'),
            "genre": best.get('genre'),
            "genre_source": best.get('genre_source'),
        } if best else None,
    }


@app.post("/backfill-audio")
async def backfill_audio_endpoint(
    request: Request,
    file: UploadFile = File(...),
):
    """Backfill de huella acustica SUBIENDO EL AUDIO — el que si funciona en el
    Mac App Store y en movil.

    `/backfill-fingerprint` es mas barato (el cliente calcula el chromaprint con
    su `fpcalc` y manda 4 KB), pero necesita ese binario: en la build MAS el
    sandbox no le deja abrir ficheros y en movil no existe. Esas dos
    plataformas no podian rehacer la huella de su legado NUNCA, y son justo las
    que mas legado sin huella tienen.

    Aqui el trabajo lo hace el servidor. Es exactamente la cura que /analyze ya
    hace en su cache-hit por huella, pero sin nada de lo demas:

      - NO reanaliza (no toca bpm, key, energia, genero ni analysis_json).
      - NO llama a AudD.
      - NO genera preview.
      - NO reescribe la fila: es un UPDATE de dos columnas
        (`backfill_track_fingerprint`), asi que `analyzed_at` no se bombea.

    El coste real es el ANCHO DE BANDA de subir el audio, y por eso el cliente
    lo gatea (a peticion, con wifi y en tandas). El servidor no lo gatea: aqui
    solo se paga CPU de fpcalc, que es lo mismo que ya paga cualquier /analyze.

    Cuatro respuestas, y ninguna es un error HTTP — todas son informacion que el
    cliente necesita para no repetir trabajo:

      `curada`       tenia hueco y ahora esta en la memoria colectiva.
      `ya_tenia`     otro aparato se adelanto. No volver a subirla.
      `no_analizado` el audio no esta en la tabla. **No se analiza**: eso seria
                     un analisis completo disfrazado de backfill.
      `sin_huella`   fpcalc no pudo con este fichero (audio ilegible). Es
                     permanente para ESTE fichero: el cliente lo marca hecho y
                     no lo reintenta en cada tanda.
    """
    # Mismo rate limit que /analyze: acepta subidas de hasta MAX_UPLOAD_MB y sin
    # limite seria el mismo vector de DoS.
    check_rate_limit(get_client_ip(request))

    if not file.filename:
        raise HTTPException(400, "No se proporcionó archivo")
    if os.path.basename(file.filename).startswith("._"):
        raise HTTPException(400, "Fichero AppleDouble (._*), no es audio real")

    max_size = MAX_UPLOAD_BYTES
    total_bytes = 0
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=os.path.splitext(file.filename)[1],
    ) as tmp:
        tmp_path = tmp.name
        while True:
            chunk = await file.read(1024 * 1024)  # 1 MB
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_size:
                tmp.close()
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise HTTPException(
                    400, f"Archivo demasiado grande. Máximo: {MAX_UPLOAD_MB} MB")
            tmp.write(chunk)

    try:
        if total_bytes < 1000:
            raise HTTPException(400, "Archivo demasiado pequeño o corrupto")
        # Fuera del event loop: el MD5 lee el fichero entero, `fpcalc` (y su
        # reintento por ffmpeg) son subprocesos de segundos y el cluster barre
        # la BD. Render corre UN proceso de uvicorn, y en el loop eso dejaba a
        # todo el mundo esperando — Escuchar incluido — mientras alguien subia
        # su biblioteca (2026-10-20; la misma regla que /analyze).
        return await run_in_threadpool(_backfill_audio_de, tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _backfill_audio_de(tmp_path):
    """El trabajo de `/backfill-audio` con el fichero ya en disco. Sincrono a
    proposito: se llama por `run_in_threadpool`."""
    try:
        fingerprint = calculate_fingerprint(tmp_path)
    except (OSError, IOError) as e:
        logger.error(f"[BackfillAudio] No se pudo leer el fichero subido: {e}")
        raise HTTPException(400, "No se pudo leer el archivo subido")

    fila = db.get_track_by_fingerprint(fingerprint)
    if not fila:
        # Deliberado: NO se analiza. Este endpoint rellena huecos de la
        # memoria colectiva, no da de alta tracks — analizar aqui gastaria
        # CPU y posiblemente AudD por una peticion que el usuario creia
        # gratis. El cliente ya sabe cuales son cuales por /acoustic/pending.
        return {"ok": False, "status": "no_analizado", "fingerprint": fingerprint}

    if fila.get('chromaprint'):
        return {
            "ok": True,
            "status": "ya_tenia",
            "fingerprint": fingerprint,
            "acoustic_id": fila.get('acoustic_id'),
        }

    _attach_acoustic(fila, tmp_path)
    if not fila.get('chromaprint'):
        # `_attach_acoustic` es best-effort y se traga la excepcion: si no
        # dejo huella, fpcalc no pudo con este fichero. Decirlo en vez de
        # devolver un OK vacio es lo que permite al cliente marcarlo y no
        # volver a subir los mismos megas en cada tanda.
        return {"ok": False, "status": "sin_huella", "fingerprint": fingerprint}

    # UPDATE de dos columnas, NO `save_track`: reescribir la fila entera
    # arriesga `analyzed_at` (el numero que decide si el hueco de huella es
    # legado o una via abierta) sin ganar nada.
    db.backfill_track_fingerprint(
        fingerprint, fila['chromaprint'], fila.get('acoustic_id'),
    )
    best = (db.best_cluster_analysis(fila.get('acoustic_id'))
            if fila.get('acoustic_id') else None)
    return {
        "ok": True,
        "status": "curada",
        "fingerprint": fingerprint,
        "acoustic_id": fila.get('acoustic_id'),
        "best": {
            "bpm": best.get('bpm'),
            "bpm_source": best.get('bpm_source'),
            "key": best.get('key'),
            "camelot": best.get('camelot'),
            "key_source": best.get('key_source'),
            "genre": best.get('genre'),
            "genre_source": best.get('genre_source'),
        } if best else None,
    }


# ==================== CACHE-LOOKUP / ARTWORK ====================
# Movidos a routes/analysis_artwork.py (paso 5 del troceo de main.py). Se montan
# via init_lookup(...) + app.include_router(lookup_router) arriba. _is_analysis_current
# (lo usa /analyze) y search/save_artwork (las usan /analyze, /identify, etc) SE QUEDAN.

# ==================== ENDPOINTS DE BUSQUEDA ====================

# ==================== ENDPOINTS DE BUSQUEDA / BIBLIOTECA / TRACK ====================
# Movidos a routes/search.py (paso 2 del troceo de main.py). Se montan via
# init_search(db, CAMELOT_COMPATIBLE) + app.include_router(search_router) arriba.

# ==================== ENDPOINTS SIMILAR TRACKS ====================
#
# `POST /similar-tracks` y `GET /similar-tracks/{id}` se quitaron el 2026-11-12
# (auditoría, S6). El cliente tuvo `ApiService.searchSimilarTracks` desde el
# primer commit y no lo llamó nadie nunca: «Suggest» se calcula en el aparato,
# con la biblioteca del DJ (`SmartSuggestEngine`). Lo que hacía la ruta era
# cargar 5.000 filas de `tracks` con su `analysis_json` en CADA petición,
# anónima y dentro del event loop, y devolver nombres de fichero de otros.
# `similar_tracks_endpoint.py` se queda: su `calculate_compatibility_score`
# tiene tests y `CAMELOT_COMPATIBLE` sale de ahí.

# ==================== INFO ====================

# ==================== PREVIEW / ARTWORK BATCH ====================
# Movidos a routes/preview.py (paso 4 del troceo de main.py). Se montan via
# init_preview(PREVIEWS_DIR, ARTWORK_CACHE_DIR) + include_router(preview_router) arriba.


# ==================== INFO ====================

@app.get("/")
async def root():
    return {
        "name": "DJ Analyzer Pro API",
        "version": API_VERSION,
        "status": "running",
        "modules": {
            "artwork": ARTWORK_ENABLED,
            "genre_detector": GENRE_DETECTOR_ENABLED,
            "similar_tracks": SIMILAR_TRACKS_ENABLED,
            "preview_snippets": True,
        },
        "features": [
            "BPM detection (ID3 + analysis)",
            "Key & Camelot (ID3 + analysis)",
            "Energy analysis (1-10 scale)",
            "Structure analysis (intro/drop/breakdown/outro)",
            "Cue points detection",
            "Beat grid detection",
            "Artwork extraction (ID3)",
            "Genre detection (ID3/AcousticBrainz/spectral)",
            "Collective memory",
            "Preview snippets (6s streaming)",
        ]
    }

@app.get("/announcement")
async def announcement():
    """
    Anuncio in-app para todos los clientes (canal de comunicacion del
    owner). La app lo consulta al arrancar y muestra un banner dismissable
    si hay uno nuevo (compara el `id` con el ultimo descartado en prefs).

    Controlado por env vars en Render (sin tabla, sin redeploy de codigo):
      ANNOUNCEMENT_MESSAGE  texto a mostrar (vacio/ausente = sin anuncio)
      ANNOUNCEMENT_ID       id estable; cambialo para forzar re-mostrar a
                            quien ya lo descarto. Si no se setea, usamos
                            un hash del mensaje (cambiar el texto = nuevo
                            id automatico).
      ANNOUNCEMENT_URL      link opcional "saber mas"
      ANNOUNCEMENT_LEVEL    "info" (default) | "warning"

    Publico, sin auth: es un mensaje para todos. Privacy-first: no recibe
    ni guarda nada del cliente.
    """
    msg = (os.environ.get('ANNOUNCEMENT_MESSAGE') or '').strip()
    if not msg:
        return {"active": False}
    ann_id = (os.environ.get('ANNOUNCEMENT_ID') or '').strip()
    if not ann_id:
        import hashlib
        ann_id = hashlib.md5(msg.encode('utf-8', errors='replace')).hexdigest()[:12]
    return {
        "active": True,
        "id": ann_id,
        "message": msg[:500],
        "url": (os.environ.get('ANNOUNCEMENT_URL') or '').strip() or None,
        "level": (os.environ.get('ANNOUNCEMENT_LEVEL') or 'info').strip(),
    }


def _estado_fpcalc_health() -> dict:
    """Estado de fpcalc para `/health`, sin romper nunca el endpoint.

    `/health` tiene que responder aunque `acoustic_fingerprint` no se pueda
    importar: un health que revienta no informa de nada. Por eso el import va
    dentro y la excepcion se traga a un estado explicito en vez de propagarse.
    """
    try:
        from acoustic_fingerprint import estado_fpcalc
        return estado_fpcalc()
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[Health] estado_fpcalc no disponible: {e}")
        return {"estado": "desconocido"}


@app.get("/health")
async def health():
    # Database check
    db_status = "ok"
    try:
        conn = sqlite3.connect(DATABASE_PATH, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("SELECT 1")
        conn.close()
    except Exception as e:
        # /health es público: el texto de la excepción de SQLite delata la ruta
        # del fichero en disco ("unable to open database file: /data/..."). El
        # detalle va al log; al cliente solo el estado.
        logger.error(f"[Health] fallo comprobando la BD: {e}")
        db_status = "error"

    # FFmpeg check: solo verificar que es accesible como archivo.
    # NO usamos subprocess.run porque en Windows 11 24H2+ lanza WinError 448
    # si algun dir del PATH tiene un reparse point (OneDrive/junctions/symlinks).
    # Basta con saber que el binario existe para el health check.
    ffmpeg_bin = os.environ.get('FFMPEG_BIN')
    if ffmpeg_bin and os.path.isfile(ffmpeg_bin):
        ffmpeg_status = "available"
    elif shutil.which('ffmpeg'):
        ffmpeg_status = "available"
    else:
        ffmpeg_status = "not_found"

    # Disk space
    try:
        disk_usage = shutil.disk_usage("/")
        disk_space_mb = round(disk_usage.free / (1024 * 1024), 1)
    except OSError:
        disk_space_mb = -1

    uptime_seconds = round(time.time() - _startup_time, 1)

    return {
        "status": "ok",
        "version": API_VERSION,
        # Que commit esta corriendo AHORA. Sin esto, saber si un deploy entro
        # exigia deducirlo por el uptime («lleva 40 segundos, debe de ser el
        # mio»), que falla en cuanto Render reinicia el worker por su cuenta.
        # None fuera de Render: es «no lo se», no un valor inventado.
        "commit": DEPLOY_COMMIT,
        "branch": DEPLOY_BRANCH,
        "uptime_seconds": uptime_seconds,
        # El instante del arranque, en absoluto. `uptime_seconds` solo dice
        # cuanto lleva; para cruzarlo con la hora de un merge hace falta esto.
        "started_at": datetime.fromtimestamp(_startup_time, timezone.utc)
                              .isoformat(),
        # Qué SQLite trae el Python de Render. El plan de una consulta (si un
        # `OR` entre columnas usa índice o recorre la tabla) depende de la
        # versión, y sin esto solo se podía medir en otra máquina.
        "sqlite": sqlite3.sqlite_version,
        "checks": {
            "database": db_status,
            "ffmpeg": ffmpeg_status,
            # fpcalc: el binario del que depende la memoria colectiva ENTERA, y
            # el unico cuyo fallo es COMPLETAMENTE SILENCIOSO. Sin ffmpeg no hay
            # previews y se nota; sin fpcalc el analisis sale perfecto —bpm,
            # key, energia, genero— y lo unico que falta es el chromaprint, o
            # sea que ese track queda fuera de la agrupacion por sonido sin que
            # el usuario vea nada raro nunca.
            #
            # Aqui pesa sobre todo por el MOTOR LOCAL: en Render el binario se
            # auto-descarga y ademas sale en /admin/telemetry, pero un motor
            # local sin `fpcalc.exe` bundleado solo lo decia con un
            # `logger.warning` en un log de la maquina del usuario que no lee
            # nadie. El 2026-09-12 se midieron 281 tracks entrando por
            # /cache-analysis con `engine_source=local_engine`,
            # `platform=windows` y sin chromaprint, y desde fuera no habia forma
            # de distinguir «motor viejo que no manda huella» (se cura solo al
            # actualizar) de «motor sin el binario» (no se cura jamas). Con esto
            # se distingue con un curl al propio motor.
            #
            # Usa `estado_fpcalc()`, que da TRES estados y no un booleano
            # (`ok` / `caido` / `sin_intentar`), y que NO dispara la descarga:
            # un /health con efectos secundarios no seria un /health.
            "fpcalc": _estado_fpcalc_health(),
            "disk_space_mb": disk_space_mb,
        },
    }

# ==================== ADMIN / RESET ====================

# HTTPBearer security scheme declarado para que Swagger UI (`/docs`) muestre
# el boton "Authorize" y mande el header `Authorization: Bearer <token>`
# automaticamente. `auto_error=False` deja que `_verify_admin_bearer` devuelva
# nuestro 401 con mensaje consistente en lugar del 403 default de FastAPI.
bearer_scheme = HTTPBearer(auto_error=False, description="ADMIN_TOKEN")


def _verify_admin_bearer(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
):
    """Auth Bearer para endpoints admin destructivos. Mismo esquema que
    routes/admin.py y sync_endpoints.py. En dev local sin ADMIN_TOKEN
    configurado se permite sin auth; en Render/Railway sin token se rechaza
    con 500 para fallar fast."""
    if not ADMIN_TOKEN:
        if os.getenv('RENDER') or os.getenv('RAILWAY_ENVIRONMENT'):
            raise HTTPException(500, "ADMIN_TOKEN required in production")
        return  # Dev local: sin token
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(401, "Admin token requerido")
    if not mismo_secreto(credentials.credentials, ADMIN_TOKEN):
        raise HTTPException(401, "Admin token requerido")


@app.delete("/admin/reset-database", dependencies=[Depends(_verify_admin_bearer)])
async def reset_database(
    confirm: str = Query(..., description="Escribe 'CONFIRMAR' para borrar"),
    wipe_assets: bool = Query(
        False,
        description="Si true, TAMBIEN borra previews+artwork del disco. Por "
                    "DEFECTO false: los previews/artwork son assets DURABLES "
                    "keyed por huella y sobreviven al reset (regenerarlos exige "
                    "el audio original). Ver nota abajo.",
    ),
):
    """
    PELIGROSO: Borra la base de datos (wipe brutal de tablas).

    Requiere `Authorization: Bearer $ADMIN_TOKEN` y `?confirm=CONFIRMAR`.

    Borra SIEMPRE:
        analysis.db: tracks, corrections, dj_notes, community_cues,
            community_notes, track_ratings, track_popularity,
            beat_grid_corrections, audd_call_log, imported_values,
            imported_recibido
        sync.db: sync_items, device_seen, users, user_devices,
            link_codes, detected_tracks_sync, listen_sets_sync
        (NO `aparatos_borrados`: es lo que impide que un aparato cuyo dueño
        pidió borrar sus datos vuelva a subirlos; ver `sync_borrar_mis_datos`)

    Borra SOLO con `?wipe_assets=true`:
        Filesystem: ARTWORK_CACHE_DIR, PREVIEWS_DIR (.mp3 cacheados)

    Por que los assets se PRESERVAN por defecto (decision owner 2026-07-14):
        Los previews (snippet 6s) y artwork son assets COMPARTIDOS keyed por
        huella (MD5 del contenido), no datos personales. Regenerarlos exige el
        AUDIO ORIGINAL + reanalisis. Que un reset de BD los borrara obligaba a
        reanalizar toda la biblioteca (con los ficheros presentes) solo para
        recuperar los previews, y dejaba en 404 a cualquier device SIN el
        fichero (movil / HDD desconectado) hasta que alguien reanalizara. Ahora
        el reset limpia la BD pero deja los .mp3/.jpg intactos: siguen
        sirviendose por `GET /preview/{fp}` y `GET /artwork/{fp}`. Los ficheros
        huerfanos (sin track en la BD nueva) son inocuos (se sirven si se piden
        por huella; si molesta el disco, `wipe_assets=true` los purga).

    Tras este reset los devices vinculados pierden su user_id y deben
    volver a /sync/register desde la app.
    """
    if confirm != "CONFIRMAR":
        raise HTTPException(400, "Debes escribir 'CONFIRMAR' para borrar la base de datos")

    try:
        # ── Assets (previews + artwork): DURABLES por defecto ──
        # Solo se borran si wipe_assets=true. Ver docstring: regenerarlos exige
        # el audio original, asi que un reset de BD no debe destruirlos.
        artwork_cleared = False
        previews_cleared = False
        previews_count = 0
        if wipe_assets:
            if ARTWORK_CACHE_DIR and os.path.exists(ARTWORK_CACHE_DIR):
                shutil.rmtree(ARTWORK_CACHE_DIR)
                os.makedirs(ARTWORK_CACHE_DIR, exist_ok=True)
                artwork_cleared = True

            if PREVIEWS_DIR and os.path.exists(PREVIEWS_DIR):
                try:
                    previews_count = sum(1 for _ in os.scandir(PREVIEWS_DIR))
                except OSError:
                    previews_count = 0
                shutil.rmtree(PREVIEWS_DIR)
                os.makedirs(PREVIEWS_DIR, exist_ok=True)
                previews_cleared = True

        # ── Wipe analysis DB ──
        analysis_tables = (
            "tracks", "corrections", "dj_notes",
            "community_cues", "community_notes",
            "track_ratings", "track_popularity",
            "beat_grid_corrections", "audd_call_log", "imported_values",
            "imported_recibido",
            "audd_motor_local", "identidad_verificada", "audd_no_hizo_falta",
        )
        conn = sqlite3.connect(db.db_path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        c = conn.cursor()
        cleared_analysis = []
        for table in analysis_tables:
            try:
                c.execute(f"DELETE FROM {table}")
                cleared_analysis.append(table)
            except sqlite3.OperationalError:
                pass  # Tabla no existe en BDs antiguas — skip silencioso
        conn.commit()
        conn.close()

        # ── Wipe sync DB ──
        sync_db_path = os.environ.get("SYNC_DB_PATH", "/data/sync.db")
        sync_tables = (
            "sync_items", "device_seen", "bloques_servidos", "users",
            "user_devices", "link_codes", "detected_tracks_sync",
            "listen_sets_sync",
        )
        cleared_sync = []
        sync_cleared = False
        if os.path.exists(sync_db_path):
            sync_conn = sqlite3.connect(sync_db_path, timeout=30.0)
            sync_conn.execute("PRAGMA busy_timeout=30000")
            for table in sync_tables:
                try:
                    sync_conn.execute(f"DELETE FROM {table}")
                    cleared_sync.append(table)
                except sqlite3.OperationalError:
                    pass
            sync_conn.commit()
            sync_conn.close()
            sync_cleared = True

        return {
            "status": "ok",
            "message": "Base de datos reseteada (tablas)."
                       + (" Assets (previews+artwork) TAMBIEN borrados."
                          if wipe_assets
                          else " Previews+artwork PRESERVADOS (durables)."),
            "assets_wiped": wipe_assets,
            "artwork_cache": ("limpiado" if artwork_cleared else "preservado"),
            "previews_cache": {
                "cleared": previews_cleared,
                "files_deleted": previews_count,
                "preserved": not wipe_assets,
            },
            "analysis_tables_cleared": cleared_analysis,
            "sync_tables_cleared": cleared_sync if sync_cleared else "no encontrado",
        }
    except (sqlite3.DatabaseError, OSError, PermissionError) as e:
        raise HTTPException(500, f"Error reseteando: {str(e)}")


@app.delete("/admin/clear-artwork-cache", dependencies=[Depends(_verify_admin_bearer)])
async def clear_artwork_cache():
    """Limpia solo el caché de artwork. Auth Bearer requerida."""
    try:
        if os.path.exists(ARTWORK_CACHE_DIR):
            shutil.rmtree(ARTWORK_CACHE_DIR)
            os.makedirs(ARTWORK_CACHE_DIR, exist_ok=True)
        return {"status": "ok", "message": "Caché de artwork limpiado"}
    except (OSError, PermissionError) as e:
        # El texto de la excepción (rutas, SQL, internals) no debe viajar a un
        # cliente anónimo: ya queda en el log de arriba con el detalle completo.
        raise HTTPException(500, "Error interno")

# ==================== COMMUNITY (beat-grid / overrides / notes / ratings) ====================
# Movidos a routes/community.py (paso 3 del troceo de main.py). Se montan via
# init_community(db) + app.include_router(community_router) arriba.

def _fetch_community_override(fingerprint: str, field: str) -> Optional[Dict]:
    """Si somos motor local, pregunta a Render por consensus de (fp, field).

    Si no somos motor local (estamos en Render), devuelve None — el caller
    consultara db.get_community_consensus directo. Si Render no responde,
    fail-open (devuelve None).
    """
    if not IS_LOCAL_ENGINE or not fingerprint:
        return None
    render_url = (os.getenv('RENDER_SYNC_URL') or '').rstrip('/')
    if not render_url:
        return None
    try:
        r = requests.get(
            f"{render_url}/community/override/{field}/{fingerprint}",
            timeout=2.0,
        )
        if r.status_code == 200:
            data = r.json()
            if data.get('consensus'):
                return {
                    'value': data['consensus'],
                    'votes': data.get('consensus_votes', 0),
                }
    except (requests.RequestException, ValueError):
        pass
    return None


def _fetch_community_track_type(fingerprint: str) -> Optional[Dict]:
    """Wrapper legacy: delega al generico con field='track_type'.

    Shape Fase 2 ('type' en lugar de 'value') para no romper callers.
    """
    result = _fetch_community_override(fingerprint, 'track_type')
    if not result:
        return None
    return {'type': result['value'], 'votes': result['votes']}

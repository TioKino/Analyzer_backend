# ============================================================================
# SYNC ENDPOINTS v6.0 — DJ Analyzer Pro (Multi-Tenant)
# ============================================================================
# CAMBIOS vs v5.0:
#   1. MULTI-TENANT — Aislamiento total entre usuarios
#   2. USER ACCOUNTS — Registro anónimo + vinculación de dispositivos por código
#   3. MEMORIA COLECTIVA — data_types compartidos entre todos los usuarios
#   4. ADMIN ENDPOINTS — Vista completa de todos los usuarios y datos
#   5. MIGRACIÓN AUTOMÁTICA — Datos existentes se asignan al primer usuario
#
# ARQUITECTURA:
#   - Cada usuario tiene un user_id (UUID)
#   - Cada device_id se vincula a un user_id
#   - Pull/Push/Pending solo ven datos del MISMO usuario
#   - Tipos "collective" se comparten entre todos
#   - Admin con ADMIN_TOKEN ve todo
# ============================================================================

import hmac as _hmac
import logging
import secrets
import uuid

from fastapi import APIRouter, Request, HTTPException, Depends, Response
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from pydantic import BaseModel, Field
from typing import Any, Callable, Dict, List, NamedTuple, Optional
from datetime import datetime, timezone, timedelta

# Dias sin que NINGUN compañero suba nada para dejar de llamarlo «al dia» y
# empezar a llamarlo «el emisor esta callado». No es un juicio de si esta bien
# o mal —esta app se usa a rafagas, ~6 sesiones al mes— sino el corte que separa
# dos causas que piden mirar aparatos distintos. Ver el comentario del verdict.
_DIAS_EMISOR_CALLADO = 3
import functools, gzip, json, hashlib, sqlite3, os, threading, time
import fusion
from validation import is_desktop_platform, is_mobile_platform, mismo_secreto

from config import SYNC_AUTH_SECRET, ADMIN_TOKEN

logger = logging.getLogger(__name__)


# ── CADA RUTA, EN SU HILO ───────────────────────────────────

def en_su_hilo(fn):
    """Para una ruta (`def`) que escribe con `_get_conn()`: si acaba a medias
    —una excepción entre el INSERT y el commit—, se deshace. La conexión es
    del hilo y sigue viva: una transacción abierta tendría cerrada la base a
    los demás hasta que alguien volviera a caer en ESE hilo."""
    @functools.wraps(fn)
    def dentro(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            conn = _get_conn()
            if conn.in_transaction:
                conn.rollback()
    return dentro


_cerrojo_de_cuentas = threading.Lock()


def de_una_en_una(fn):
    """Las rutas que miran una cuenta y luego la cambian (registrar, vincular,
    desvincular) van en fila: dos registros a la vez del mismo aparato
    acababan uno en un 500 y con dos cuentas. Antes las ponía en fila el
    bucle, por no hacer nada más mientras."""
    @functools.wraps(fn)
    def dentro(*args, **kwargs):
        with _cerrojo_de_cuentas:
            return fn(*args, **kwargs)
    return dentro


# ── LIMITES ─────────────────────────────────────────────────
# Soft cap de dispositivos por usuario. Evita abuso (alguien registrando
# miles de device_ids contra el mismo user_id) y mantiene la UI manejable.
# 20 cubre uso normal con margen (2-3 desktops + movil + tablet + trabajo
# + sobra). Si se alcanza, /sync/link/join devuelve 409 con code
# "MAX_DEVICES_REACHED" y el cliente muestra mensaje claro al usuario.
MAX_DEVICES_PER_USER = 20


# ── HMAC-SHA256 Auth ─────────────────────────────────────────
# Si SYNC_AUTH_SECRET está configurado, todos los endpoints de sync
# requieren header X-Signature con HMAC-SHA256(secret, body).
# Si NO está configurado, auth se desactiva (modo desarrollo).

# Ventana de frescura (segundos) para el esquema anti-replay con X-Timestamp.
# Generosa por defecto para tolerar reloj desajustado del dispositivo; bajar
# via env cuando se confirme que no genera 401s en campo.
SYNC_REPLAY_WINDOW_SEC = int(os.getenv('SYNC_REPLAY_WINDOW_SEC', '3600'))


async def _verify_sync_auth(request: Request):
    """Dependency de FastAPI que valida HMAC si el secret está configurado."""
    if not SYNC_AUTH_SECRET:
        # Dev mode: solo permitir sin auth si es entorno local
        if os.getenv('RENDER') or os.getenv('RAILWAY_ENVIRONMENT'):
            raise HTTPException(status_code=500, detail="SYNC_AUTH_SECRET required in production")
        return  # Dev mode local: sin auth

    try:
        body = await request.body()
    except ClientDisconnect:
        raise HTTPException(status_code=499, detail="Client disconnected")
    signature = request.headers.get("X-Signature", "")

    if not signature:
        raise HTTPException(status_code=401, detail="Missing X-Signature header")

    # SYNC_AUTH_SECRET admite una LISTA separada por comas para ROTAR el secret
    # SIN downtime: durante la transicion se pone "nuevo,viejo" y aceptamos la
    # firma si coincide con CUALQUIERA. Asi los clientes viejos (firman con el
    # viejo) siguen sincronizando hasta que actualizan; luego quitas el viejo de
    # la env var. Un solo valor (sin coma) se comporta igual que antes.
    # OJO con el nombre: llamar `secrets` a esta lista SOMBREABA el modulo
    # `secrets` de la stdlib dentro de la funcion. Nadie lo usaba aqui todavia,
    # pero el modulo si se usa en este fichero (_issue_device_token), asi que
    # era una mina esperando a que alguien anadiera una linea.
    auth_secrets = [s.strip() for s in SYNC_AUTH_SECRET.split(',') if s.strip()]

    # ANTI-REPLAY (rollout por fases, backward-compatible):
    # - Cliente NUEVO manda `X-Timestamp` (unix ms) y firma "<ts>.<body>". Aqui
    #   verificamos freshness (rechaza peticiones viejas = replay) + esa firma.
    # - Cliente VIEJO (sin `X-Timestamp`) firma solo "<body>": se acepta como antes
    #   (SIN anti-replay) para NO romper sync durante la transicion.
    # Cuando la mayoria este actualizada, endurecer = exigir X-Timestamp (fase 2).
    # Ventana generosa (`SYNC_REPLAY_WINDOW_SEC`, default 3600s) para tolerar reloj
    # desajustado del dispositivo; bajarla cuando se confirme que no da 401s.
    ts = request.headers.get("X-Timestamp", "")
    valid = False
    # Slot del secreto que valida: 0 = el primero de la lista (el vigente),
    # 1+ = los que se mantienen por rotacion. Se registra para poder retirar
    # un secreto viejo SOLO cuando nadie lo use ya (hoy eso se decidia a ojo).
    matched_slot = -1
    if ts:
        try:
            ts_ms = int(ts)
        except (ValueError, TypeError):
            ts_ms = 0
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if ts_ms <= 0 or abs(now_ms - ts_ms) > SYNC_REPLAY_WINDOW_SEC * 1000:
            raise HTTPException(status_code=401, detail="Stale or invalid timestamp")
        signed = ts.encode() + b"." + body
        for slot, secret in enumerate(auth_secrets):
            expected = _hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
            if mismo_secreto(signature, expected):
                valid = True
                matched_slot = slot
                break
    else:
        for slot, secret in enumerate(auth_secrets):
            expected = _hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            if mismo_secreto(signature, expected):
                valid = True
                matched_slot = slot
                break

    if not valid:
        raise HTTPException(status_code=401, detail="Invalid signature")

    # ── Auth POR DISPOSITIVO (fase 1 de 3) ──────────────────────────────
    # El HMAC de arriba solo demuestra "tengo el secreto de la app", y ese
    # secreto lo tiene cualquiera que abra el binario con `strings`. NO
    # demuestra ser el dueño del device_id, que es lo unico que separa la
    # biblioteca de un usuario de la de otro.
    #
    # FASE 1 (esto): si el cliente manda X-Device-Token, se EXIGE que sea el
    # suyo. Si no lo manda, se acepta igual que hasta ahora. Los dispositivos
    # ya en campo siguen funcionando sin tocar nada, y los clientes nuevos
    # empiezan a acreditarse.
    # FASE 3 (mas adelante, NO aqui): exigirlo siempre. Solo se puede hacer
    # cuando sync_auth_stats demuestre que practicamente todo el parque manda
    # token — endurecer antes deja gente fuera de SUS PROPIOS datos.
    #
    # Mientras tanto el agujero sigue abierto para quien omita la cabecera.
    # Esta fase NO lo cierra: despliega el mecanismo y mide, que es el unico
    # camino seguro hasta poder cerrarlo.
    token = request.headers.get("X-Device-Token", "")
    device_id = _device_id_from_request(request, body)
    # Lee y escribe sync.db en cada petición del sync: en un hilo.
    await run_in_threadpool(_comprobar_el_aparato, device_id, token,
                            matched_slot)


@en_su_hilo
def _comprobar_el_aparato(device_id: Optional[str], token: str,
                          matched_slot: int) -> None:
    if device_id:
        conn = _get_conn()
        row = conn.execute(
            "SELECT device_token, token_seen_at FROM user_devices "
            "WHERE device_id = ?",
            (device_id,),
        ).fetchone()
        stored = row[0] if row and row[0] else None
        enforced = bool(row and row[1])

        if token:
            # Si el dispositivo aun no tiene token emitido NO se rechaza: es un
            # cliente ya actualizado hablando de un device_id que todavia no lo
            # ha reclamado. Rechazarlo romperia sync justo en la migracion.
            if stored and not mismo_secreto(token, stored):
                raise HTTPException(
                    status_code=401, detail="Invalid device token")
            # Token correcto: a partir de AHORA se le exige. Se sella una sola
            # vez (WHERE token_seen_at IS NULL) para no escribir en cada
            # peticion de sync.
            if stored and not enforced:
                try:
                    conn.execute(
                        "UPDATE user_devices SET token_seen_at = ? "
                        "WHERE device_id = ? AND token_seen_at IS NULL",
                        (_now_iso(), device_id),
                    )
                    conn.commit()
                except sqlite3.Error:
                    pass  # sellar es best-effort, nunca tumba un sync
        elif enforced:
            # FASE 2.5 — este dispositivo YA demostro saber mandar su token y
            # ahora llega sin el. O es un downgrade del cliente (raro) o es
            # alguien suplantando el device_id con el secreto global, que es
            # justo el agujero que esto cierra.
            #
            # Se cierra POR DISPOSITIVO, no con un dia D: cada usuario queda
            # protegido en cuanto actualiza, sin esperar a que se actualice
            # nadie mas. Esperar al 100 % del parque —el criterio de la fase 3
            # original— es esperar a un numero que no llega nunca, y mientras
            # tanto el agujero sigue abierto para todos.
            raise HTTPException(
                status_code=401, detail="Device token required")

    if device_id:
        _apuntar_visto(device_id)
    _record_sync_auth(matched_slot, bool(token))


# Un aparato se apunta como visto como mucho una vez al día por proceso: el
# sync hace muchas peticiones seguidas y esto no puede escribir en cada una.
_visto_hoy: Dict[str, str] = {}


def _apuntar_visto(device_id: str) -> None:
    hoy = _now_iso()[:10]
    if _visto_hoy.get(device_id) == hoy:
        return
    try:
        conn = _get_conn()
        conn.execute("UPDATE user_devices SET visto_at = ? WHERE device_id = ?",
                     (_now_iso(), device_id))
        conn.commit()
        _visto_hoy[device_id] = hoy
    except sqlite3.Error:
        pass  # best-effort: nunca tumba un sync


def cuentas_sin_ver_desde(antes_de: str, limite: int = 200) -> List[Dict]:
    """Las cuentas cuyos aparatos llevan TODOS sin verse desde [antes_de]
    (ISO), con sus aparatos. Una cuenta sin aparatos no sale: no hay a quién
    poner la lápida."""
    conn = sqlite3.connect(_DB_PATH, timeout=30.0)
    try:
        filas = conn.execute(
            "SELECT user_id, GROUP_CONCAT(device_id) FROM user_devices "
            "WHERE device_id NOT IN (SELECT device_id FROM aparatos_borrados) "
            "GROUP BY user_id "
            "HAVING MAX(COALESCE(visto_at, linked_at)) < ? LIMIT ?",
            (antes_de, limite)).fetchall()
        return [{"user_id": u, "aparatos": (a or "").split(",")}
                for u, a in filas if a]
    finally:
        conn.close()


# Prefijo de la `solicitud` de las lápidas de una cuenta CADUCADA. Lo que
# lleva este prefijo NO es un «Borrar mis datos de la nube»: no se cuenta como
# tal en el panel ni lo repasa el borrado de la memoria colectiva al arrancar.
SOLICITUD_CADUCADA = "caducada:"


def caducar_cuenta(user_id: str, aparatos: List[str]) -> Dict[str, int]:
    """Vacía la NUBE PERSONAL de una cuenta abandonada (auditoría S8; owner,
    2026-11-13: «lo que interesa es que la base de datos de los análisis y
    todo se mantenga por siempre para que crezca el efecto comunidad»).

    Se va lo que es SUYO y solo le sirve a él: su biblioteca sincronizada, lo
    que vio cada aparato, sus detecciones, sus sets y sus códigos de vincular.
    **Se queda TODO lo de la memoria colectiva** (analysis.db: análisis, cues
    compartidos, rejillas, lo importado de su programa de DJ, la identidad
    verificada, estrellas, notas, «N DJs lo tienen»): por eso NO llama a
    `al_borrar_aparatos`, que es el borrado que pide el dueño con «Borrar mis
    datos de la nube». Y se quedan `users` y `user_devices` (sin el nombre del
    aparato): son los que dicen qué aparatos son una misma cuenta, y sin ellos
    lo que votó desde tres aparatos contaría por tres.

    Deja lápidas: si un aparato vuelve, el 410 le dice que su nube está vacía
    y la app le ofrece volver a subirla como una cuenta nueva."""
    conn = sqlite3.connect(_DB_PATH, timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        marcas = ",".join("?" * len(aparatos))
        ahora = _now_iso()
        n: Dict[str, int] = {}
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO aparatos_borrados "
                "(device_id, borrado_at, solicitud) VALUES (?, ?, ?)",
                [(a, ahora, SOLICITUD_CADUCADA + user_id) for a in aparatos])
            n["sync_items"] = conn.execute(
                "DELETE FROM sync_items WHERE user_id = ?", (user_id,)).rowcount
            n["sync_items"] += conn.execute(
                f"DELETE FROM sync_items WHERE (user_id = '' OR user_id IS NULL) "
                f"AND last_device_id IN ({marcas})", aparatos).rowcount
            n["device_seen"] = conn.execute(
                f"DELETE FROM device_seen WHERE device_id IN ({marcas})",
                aparatos).rowcount
            conn.execute(f"DELETE FROM bloques_servidos "
                         f"WHERE device_id IN ({marcas})", aparatos)
            for tabla in ("detected_tracks_sync", "listen_sets_sync"):
                n[tabla] = conn.execute(
                    f"DELETE FROM {tabla} WHERE user_id = ? "
                    f"OR device_id IN ({marcas})", [user_id, *aparatos]).rowcount
            n["link_codes"] = conn.execute(
                "DELETE FROM link_codes WHERE user_id = ?", (user_id,)).rowcount
            conn.execute(
                f"UPDATE user_devices SET device_name = '' "
                f"WHERE device_id IN ({marcas})", aparatos)
        return n
    finally:
        conn.close()


async def _rechazar_aparato_borrado(request: Request):
    """410 a un aparato cuyos datos se borraron a petición de su dueño
    («Borrar mis datos de la nube», desde el 2026-11-12; ver
    `sync_borrar_mis_datos`). Va aparte de `_verify_sync_auth` porque esa se
    sale sin mirar nada cuando no hay `SYNC_AUTH_SECRET` (desarrollo y tests),
    y esto tiene que valer siempre.

    Sin esto, los OTROS aparatos de la cuenta volvían a subirlo todo: un 403
    los registra solos con una cuenta nueva y empujan su copia local. Un
    cliente de antes no entiende el 410 y se queda sin sincronizar, que es
    justo lo que pidió su dueño; uno de ahora pausa el sync y lo avisa."""
    try:
        body = await request.body()
    except ClientDisconnect:
        return
    device_id = _device_id_from_request(request, body)
    if device_id and await run_in_threadpool(_aparato_borrado, device_id):
        raise HTTPException(status_code=410, detail="Device data deleted")


sync_router = APIRouter(
    prefix="/sync",
    tags=["sync"],
    dependencies=[Depends(_verify_sync_auth),
                  Depends(_rechazar_aparato_borrado)],
)

# ── SQLite persistente ───────────────────────────────────────

_DB_PATH = os.environ.get("SYNC_DB_PATH", "/data/sync.db")


class _Principal(sqlite3.Connection):
    """La conexión que creó las tablas: sabe de qué fichero es y qué hilo la
    abrió, que es el único que la usa."""
    ruta = ""
    hilo = 0


_conn: Optional[sqlite3.Connection] = None
_conn_lock = threading.Lock()
_por_hilo = threading.local()


def _get_conn() -> sqlite3.Connection:
    """La conexión de sync.db DE ESTE HILO.

    La primera se crea UNA vez y se publica solo cuando sus tablas ya están
    (desde el 2026-11-12). Antes se asignaba a `_conn` antes de `_init_tables`,
    y un hilo que la pidiera a la vez la usaba a medias: `no such column:
    user_id` en el primer registro.

    Hasta el 2026-12-26 era una para todos: la compartían el bucle y los hilos
    del threadpool que preguntan por una cuenta o un token, y un `commit` de
    uno cerraba la transacción a medias de otro. Y como las rutas de aquí
    corrían en el bucle, cualquiera que esperase el cerrojo de la base (hasta
    30 s) paraba a Render entero. Hoy las rutas son `def` (FastAPI las corre en
    un hilo) y cada hilo tiene la suya; ver `en_su_hilo`."""
    global _conn
    if _conn is None:
        with _conn_lock:
            if _conn is None:
                os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
                c = sqlite3.connect(_DB_PATH, check_same_thread=False,
                                    timeout=30.0, factory=_Principal)
                c.ruta, c.hilo = _DB_PATH, threading.get_ident()
                # journal_mode=WAL una vez: se queda en el fichero.
                c.execute("PRAGMA journal_mode=WAL")
                # busy_timeout FALTABA: sin el, cualquier escritura de /sync/*
                # fallaba al instante con "database is locked" bajo contienda
                # (fix outage 2026-07-14).
                c.execute("PRAGMA busy_timeout=30000")
                _init_tables(c)
                _conn = c
    principal = _conn
    ruta = getattr(principal, "ruta", "")
    if not ruta or principal.hilo == threading.get_ident():
        return principal
    if getattr(_por_hilo, "de", None) is not principal:
        c = sqlite3.connect(ruta, check_same_thread=False, timeout=30.0)
        c.execute("PRAGMA busy_timeout=30000")
        _por_hilo.conn, _por_hilo.de = c, principal
    return _por_hilo.conn


def _init_tables(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sync_items (
            key         TEXT PRIMARY KEY,
            data_type   TEXT NOT NULL,
            item_key    TEXT NOT NULL,
            payload     TEXT NOT NULL,
            deleted     INTEGER DEFAULT 0,
            updated_at  TEXT NOT NULL,
            last_device_id TEXT NOT NULL,
            device_type TEXT DEFAULT 'unknown',
            hash        TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sync_items_device
            ON sync_items(last_device_id);
        CREATE INDEX IF NOT EXISTS idx_sync_items_type
            ON sync_items(data_type);

        CREATE TABLE IF NOT EXISTS device_seen (
            device_id TEXT NOT NULL,
            item_key  TEXT NOT NULL,
            hash      TEXT NOT NULL,
            payload   TEXT,
            PRIMARY KEY (device_id, item_key)
        );

        -- El bloque que se le ha mandado a un aparato y que aún no ha
        -- confirmado. Es lo que tendrá cuando lo confirme, aunque para
        -- entonces otro aparato lo haya cambiado (`_recibido_de`).
        CREATE TABLE IF NOT EXISTS bloques_servidos (
            device_id TEXT NOT NULL,
            item_key  TEXT NOT NULL,
            hash      TEXT NOT NULL,
            payload   TEXT NOT NULL,
            PRIMARY KEY (device_id, item_key)
        ) WITHOUT ROWID;

        -- v6.0: Multi-tenant tables
        CREATE TABLE IF NOT EXISTS users (
            user_id     TEXT PRIMARY KEY,
            created_at  TEXT NOT NULL,
            label       TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS user_devices (
            device_id   TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            device_type TEXT DEFAULT 'unknown',
            device_name TEXT DEFAULT '',
            linked_at   TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
        CREATE INDEX IF NOT EXISTS idx_user_devices_user
            ON user_devices(user_id);

        CREATE TABLE IF NOT EXISTS link_codes (
            code        TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            created_at  TEXT NOT NULL,
            expires_at  TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );

        CREATE TABLE IF NOT EXISTS detected_tracks_sync (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id TEXT NOT NULL,
            artist TEXT NOT NULL,
            title TEXT NOT NULL,
            payload TEXT NOT NULL,
            detected_at TEXT NOT NULL,
            UNIQUE(device_id, artist, title)
        );
        CREATE INDEX IF NOT EXISTS idx_dts_device
            ON detected_tracks_sync(device_id);
        CREATE INDEX IF NOT EXISTS idx_dts_date
            ON detected_tracks_sync(detected_at);

        -- Los sets del modo set de Escuchar (2026-09-30): el tracklist con
        -- horas de un set entero, para verlo en el escritorio. Por cuenta,
        -- como las detecciones.
        CREATE TABLE IF NOT EXISTS listen_sets_sync (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            device_id TEXT NOT NULL,
            set_id TEXT NOT NULL,
            nombre TEXT NOT NULL DEFAULT '',
            empezado_en TEXT NOT NULL,
            payload TEXT NOT NULL,
            actualizado_en TEXT NOT NULL,
            user_id TEXT NOT NULL DEFAULT '',
            UNIQUE(device_id, set_id)
        );
        CREATE INDEX IF NOT EXISTS idx_lss_user
            ON listen_sets_sync(user_id, empezado_en);

        -- Adopcion de la auth por dispositivo + que secreto valida cada
        -- peticion. Agregado por dia, sin device_id ni nada identificable.
        -- Existe para poder tomar DOS decisiones con datos en vez de a ojo:
        --   1) retirar el secreto viejo de la lista rotada de SYNC_AUTH_SECRET
        --      sin dejar tirado a ningun cliente que aun firme con el;
        --   2) saber cuando TODOS los clientes mandan ya X-Device-Token, que es
        --      el requisito para EXIGIRLO (fase 3) sin bloquear a nadie.
        CREATE TABLE IF NOT EXISTS sync_auth_stats (
            day         TEXT NOT NULL,
            secret_slot INTEGER NOT NULL,
            has_token   INTEGER NOT NULL,
            n           INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (day, secret_slot, has_token)
        );

        -- «Borrar mis datos de la nube» (2026-11-12): los aparatos de una
        -- cuenta borrada. Es lo ÚNICO que queda de ella (un id al azar, la
        -- hora y la petición, que agrupa los aparatos de un mismo borrado), y
        -- es lo que impide que esos aparatos vuelvan a subirlo todo: el sync
        -- les contesta 410. NO lo vacía el reset de admin, por lo mismo.
        CREATE TABLE IF NOT EXISTS aparatos_borrados (
            device_id   TEXT PRIMARY KEY,
            borrado_at  TEXT NOT NULL,
            solicitud   TEXT NOT NULL
        );
    """)

    # Migration: token POR DISPOSITIVO.
    #
    # Por que hace falta: SYNC_AUTH_SECRET viaja compilado en el binario de
    # cada cliente (--dart-define), asi que cualquiera puede extraerlo con
    # `strings` del .app/.exe/.apk. No es un secreto "comprometido": es que un
    # secreto compartido dentro de una app distribuida NO PUEDE serlo. Y hoy
    # ese HMAC es la UNICA puerta: _require_user_id solo comprueba que el
    # device_id este registrado, no que quien llama SEA ese dispositivo. Con el
    # secreto (extraible) y un device_id conocido se puede leer y sobrescribir
    # la biblioteca de cualquier usuario.
    #
    # El token es aleatorio, se emite UNA sola vez por dispositivo y no viaja
    # en ningun binario, asi que un device_id filtrado deja de bastar.
    try:
        conn.execute("ALTER TABLE user_devices ADD COLUMN device_token TEXT")
    except sqlite3.OperationalError:
        pass  # Already exists

    # FASE 2.5 — marca de que este dispositivo YA DEMOSTRO saber mandar su
    # token. Se sella la primera vez que llega una peticion con el token
    # correcto, y a partir de ahi se le EXIGE (ver _verify_sync_auth).
    #
    # Hace falta una columna aparte y no vale `device_token IS NOT NULL`: el
    # plan original decia "si ya tiene token emitido, exigelo", pero eso es
    # FALSO como premisa. `_issue_device_token` se llama en TODO /sync/register
    # sin mirar la version del cliente, asi que un cliente <= 2.9.8 recibe el
    # token en la respuesta, lo IGNORA (su codigo no conoce el campo) y deja el
    # device_token guardado en el servidor. Exigirlo por "emitido" habria
    # echado de su propia biblioteca a todo ese parque — el 71 % de las
    # peticiones de sync todavia llegan sin token.
    try:
        conn.execute("ALTER TABLE user_devices ADD COLUMN token_seen_at TEXT")
    except sqlite3.OperationalError:
        pass  # Already exists

    # Cuándo se vio por última vez a cada aparato (auditoría S8, 2026-11-13),
    # para que una cuenta abandonada caduque (`mantenimiento.py`). Lo de antes
    # de existir la columna cuenta como visto HOY: nadie caduca por no tener
    # fecha.
    try:
        conn.execute("ALTER TABLE user_devices ADD COLUMN visto_at TEXT")
        conn.execute("UPDATE user_devices SET visto_at = ? WHERE visto_at IS NULL",
                     (_now_iso(),))
    except sqlite3.OperationalError:
        pass  # Already exists

    # Migration: add payload column to device_seen if missing
    try:
        conn.execute("ALTER TABLE device_seen ADD COLUMN payload TEXT")
    except sqlite3.OperationalError:
        pass  # Already exists

    # De dónde sale cada bloque de organización (`fusion.py`, 2026-12-25):
    #   0  de antes de ese día: el último que llegó, sin mirar qué pisaba
    #   1  lo juntó el servidor con los cambios de dos aparatos. No es el eco
    #      de nadie: le tiene que llegar también al que lo subió
    #   2  lo subió un aparato que partía de lo que había
    try:
        conn.execute("ALTER TABLE sync_items "
                     "ADD COLUMN fusion INTEGER NOT NULL DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # Already exists

    # Lo que tenía el aparato antes de lo último que se le mandó y no ha
    # confirmado, en JSON: de un bloque, el bloque; de un tema, su hash;
    # `null`, nada o no se sabe. Ver `_base_de` y `_no_le_llego`.
    try:
        conn.execute("ALTER TABLE device_seen ADD COLUMN antes TEXT")
    except sqlite3.OperationalError:
        pass  # Already exists

    # Cuántas descargas seguidas ha pedido sin subir nada después. Ver
    # `_pide_otra_sin_haber_subido`.
    try:
        conn.execute("ALTER TABLE user_devices "
                     "ADD COLUMN sin_respuesta INTEGER NOT NULL DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # Already exists

    # Migración: añadir user_id a sync_items si no existe
    _migrate_add_user_id(conn)
    _migrate_detecciones_borradas(conn)

    # Quién tiene Pro, por cuenta (`pro.py`, 2026-12-07). Import aquí dentro:
    # `pro` importa este módulo.
    from pro import init_tables as _tablas_de_pro
    _tablas_de_pro(conn)

    conn.commit()


def _migrate_add_user_id(conn: sqlite3.Connection):
    """Añade columna user_id a sync_items y detected_tracks_sync si no existe."""
    # sync_items
    cols = [row[1] for row in conn.execute("PRAGMA table_info(sync_items)").fetchall()]
    if "user_id" not in cols:
        conn.execute("ALTER TABLE sync_items ADD COLUMN user_id TEXT DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sync_items_user ON sync_items(user_id)")
        logger.info("Migrated sync_items: added user_id column")

    # detected_tracks_sync (puede no existir aún)
    try:
        cols_dt = [row[1] for row in conn.execute("PRAGMA table_info(detected_tracks_sync)").fetchall()]
        if cols_dt and "user_id" not in cols_dt:
            conn.execute("ALTER TABLE detected_tracks_sync ADD COLUMN user_id TEXT DEFAULT ''")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_dts_user ON detected_tracks_sync(user_id)")
            logger.info("Migrated detected_tracks_sync: added user_id column")
    except sqlite3.OperationalError:
        pass  # Table doesn't exist yet


def _migrate_detecciones_borradas(conn: sqlite3.Connection):
    """`borrado_at` en `detected_tracks_sync` (2026-10-01): una deteccion
    quitada se MARCA, no se borra, para que el pull pueda decirle a los otros
    aparatos de la cuenta que la quiten. Va en la misma fila, asi que vincular
    y la cuenta abandonada se la llevan con lo demas."""
    try:
        cols = [row[1] for row in conn.execute(
            "PRAGMA table_info(detected_tracks_sync)").fetchall()]
        if cols and "borrado_at" not in cols:
            conn.execute(
                "ALTER TABLE detected_tracks_sync ADD COLUMN borrado_at TEXT")
            logger.info("Migrated detected_tracks_sync: added borrado_at")
    except sqlite3.OperationalError:
        pass  # la tabla aun no existe


# ── Tipos compartidos entre TODOS los usuarios: retirados ────
#
# Lo que un aparato subía con uno de estos tipos lo descargaban todos los
# aparatos de todas las cuentas, y ninguna versión de la app los sube ni los
# aplica: solo servían para que cualquiera con la firma (que sale del binario)
# metiera lo que quisiera en la sincronización de los demás. Desde el
# 2026-12-25 no se guardan ni se sirven. La memoria colectiva de verdad va por
# huella, en `/community/*`, con sus topes.

COLLECTIVE_DATA_TYPES = frozenset({
    "cue_memory",
    "collective_notes",
    "manual_edits",
})


# ── Helpers ──────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _payload_hash(payload) -> str:
    normalized = _normalize_for_hash(payload)
    raw = json.dumps(normalized, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()


def _normalize_for_hash(obj):
    if isinstance(obj, dict):
        skip_keys = {"filePath", "artworkUrl"}
        return {k: _normalize_for_hash(v) for k, v in obj.items() if k not in skip_keys}
    if isinstance(obj, list):
        return [_normalize_for_hash(i) for i in obj]
    return obj


# ── User / Device helpers ───────────────────────────────────

def _get_user_id_for_device(conn: sqlite3.Connection, device_id: str) -> Optional[str]:
    """Busca el user_id asociado a un device_id. Retorna None si no está registrado."""
    row = conn.execute(
        "SELECT user_id FROM user_devices WHERE device_id = ?", (device_id,)
    ).fetchone()
    return row[0] if row else None


def cuentas_de_dispositivos(device_ids) -> Dict[str, str]:
    """{device_id: user_id} de los que están registrados, en lotes.

    Para contar el consenso de la comunidad por CUENTA y no por aparato
    (`AnalysisDB.cuentas_de`, lo cablea main.py): el DJ con escritorio y móvil
    es una opinión. Los que no están registrados no salen, y se cuentan por su
    propio id. Si sync.db falla, {} — contar nunca tumba un voto.
    """
    ids = [d for d in set(device_ids) if d]
    out: Dict[str, str] = {}
    try:
        conn = _get_conn()
        for i in range(0, len(ids), 500):
            lote = ids[i:i + 500]
            ph = ','.join('?' * len(lote))
            for d, u in conn.execute(
                f"SELECT device_id, user_id FROM user_devices "
                f"WHERE device_id IN ({ph})", lote):
                if u:
                    out[d] = u
    except sqlite3.Error:
        return {}
    return out


def tipo_de_aparato(device_id: str) -> Optional[str]:
    """El `device_type` con el que se registro [device_id] (`ios`, `android`,
    `windows`, `macos`…), o None si no esta o sync.db falla.

    Para clasificar las llamadas a `/recognize` de clientes anteriores al
    2026-09-29, que no dicen quien llama: un movil es Escuchar, un escritorio
    es el backfill de portadas o el «Identificar» del diálogo Editar."""
    if not device_id:
        return None
    try:
        fila = _get_conn().execute(
            "SELECT device_type FROM user_devices WHERE device_id = ?",
            (device_id,),
        ).fetchone()
    except sqlite3.Error:
        return None
    return (fila[0] or None) if fila else None


def aparatos_de_la_misma_cuenta(device_id: str) -> List[str]:
    """Los aparatos de la cuenta de [device_id], él incluido. Para lo personal
    que vive en analysis.db por aparato (las estrellas): el móvil vinculado
    tiene que ver las que pusiste en el ordenador. Sin cuenta, o si sync.db
    falla, solo él — que es como estaba."""
    if not device_id:
        return []
    try:
        conn = _get_conn()
        user_id = _get_user_id_for_device(conn, device_id)
        if not user_id:
            return [device_id]
        aparatos = _get_all_device_ids_for_user(conn, user_id)
    except sqlite3.Error:
        return [device_id]
    return sorted(set(aparatos) | {device_id})


def _get_all_device_ids_for_user(conn: sqlite3.Connection, user_id: str) -> list[str]:
    """Retorna todos los device_id vinculados a un user_id."""
    rows = conn.execute(
        "SELECT device_id FROM user_devices WHERE user_id = ?", (user_id,)
    ).fetchall()
    return [r[0] for r in rows]


def _get_all_devices_for_user(conn: sqlite3.Connection, user_id: str) -> list[dict]:
    """Retorna info completa de todos los dispositivos de un user_id."""
    rows = conn.execute(
        "SELECT device_id, device_type, device_name, linked_at FROM user_devices WHERE user_id = ?",
        (user_id,),
    ).fetchall()
    return [
        {"device_id": r[0], "device_type": r[1], "device_name": r[2], "linked_at": r[3]}
        for r in rows
    ]


def _issue_device_token(conn: sqlite3.Connection, device_id: str) -> Optional[str]:
    """El token de un dispositivo: lo emite si aun no tiene, y lo devuelve.

    Devuelve None si ese token YA SE HA USADO (`token_seen_at`). Esto es
    deliberado y es la parte importante: un token que el aparato ya manda no
    se revela nunca mas. Si /sync/register lo devolviera siempre, cualquiera
    con el secreto global (que es cualquiera: viaja en el binario) podria
    pedir el de un device_id conocido y quedarse con la cuenta — justo lo que
    este mecanismo existe para impedir.

    Mientras NO se ha usado nunca, se devuelve el MISMO, cada vez que se pida
    (decision owner, 2026-10-16: «si quieren token nuevo, que actualicen la
    app»). Hasta ese dia se entregaba una sola vez, y 74 aparatos (el 5 % del
    parque el 27-sep) lo recibieron con una version que lo ignoraba: aunque
    actualizaran, `reclamarToken` no volvia a recibirlo y no podian mandar
    nada de lo que exige token (lo importado, los cues por lotes, pisar una
    portada). Repetirlo no abre nada: sin usarlo, ese aparato no tiene token
    exigido (`token_seen_at` nulo), asi que con su device_id ya se entra
    igual, como en los que aun no lo tienen emitido. El MISMO y no uno nuevo:
    dos registros a la vez darian dos tokens, el cliente se quedaria con uno y
    el servidor con el otro, y su sync acabaria en «Invalid device token».

    Consecuencia asumida durante la migracion: los dispositivos ya registrados
    no tienen token, asi que el PRIMERO que llame a register se lo lleva. En la
    practica sera su cliente legitimo al actualizar, y mientras el token no sea
    obligatorio (fase 3) reclamarlo no da mas acceso del que el secreto global
    ya da hoy. Cuando un dispositivo pierde sus prefs pierde tambien su
    device_id (los dos viven en SharedPreferences), asi que vuelve como
    dispositivo nuevo y recibe token nuevo: no hay estado irrecuperable.
    """
    row = conn.execute(
        "SELECT device_token, token_seen_at FROM user_devices "
        "WHERE device_id = ?",
        (device_id,),
    ).fetchone()
    if row is None:
        return None
    if row[0]:
        # Usado: no se revela nunca mas. Sin usar: el mismo, otra vez.
        return None if row[1] else row[0]
    token = secrets.token_urlsafe(32)
    conn.execute(
        "UPDATE user_devices SET device_token = ? WHERE device_id = ?",
        (token, device_id),
    )
    conn.commit()
    return token


def dispositivo_del_token(token: str) -> Optional[str]:
    """El `device_id` dueño de este `X-Device-Token`, o None.

    Para lo que no es /sync y quiere saber si quien llama es un aparato
    registrado: hoy, pisar la portada de una huella. El token es aleatorio y
    de un solo aparato, así que basta con buscarlo. Best-effort: si
    sync.db falla, None — nunca tumba la petición de fuera.
    """
    if not token or len(token) < 16:
        return None
    try:
        row = _get_conn().execute(
            "SELECT device_id FROM user_devices WHERE device_token = ?",
            (token,),
        ).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def _record_sync_auth(secret_slot: int, has_token: bool) -> None:
    """Cuenta (por dia) que secreto valido y si venia token. Best-effort: nunca
    puede tumbar una peticion de sync."""
    try:
        conn = _get_conn()
        day = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        conn.execute(
            "INSERT INTO sync_auth_stats (day, secret_slot, has_token, n) "
            "VALUES (?, ?, ?, 1) "
            "ON CONFLICT(day, secret_slot, has_token) DO UPDATE SET n = n + 1",
            (day, int(secret_slot), 1 if has_token else 0),
        )
        conn.commit()
    except Exception:  # noqa: BLE001
        pass


def _device_id_from_request(request: Request, body: bytes) -> Optional[str]:
    """device_id de la peticion, venga por path (/pull/{device_id}) o por body.

    Se resuelve aqui, en la dependency, y no en cada endpoint: asi la
    verificacion del token vive en UN sitio y no hay que tocar las ocho firmas
    que hoy llaman a _require_user_id (ninguna recibe el Request).

    **Los `/sync/admin/*` quedan fuera, y no es una excepcion de conveniencia.**
    En `/sync/pull/{device_id}` el id de la ruta ES quien llama, y por eso se
    le pide su token. En `/sync/admin/device/{device_id}` es justo al reves: el
    id de la ruta es el aparato del que se PREGUNTA, y quien llama es el
    administrador con su Bearer. Confundirlos hacia que diagnosticar un
    dispositivo con el token endurecido devolviera 401 «Device token
    required» — o sea que la herramienta no podia mirar exactamente el caso
    para el que se hizo, que es el unico del que un cliente no sale solo.
    Se vio en la primera pasada real: cuatro aparatos salieron en blanco.

    El admin ya esta autenticado dos veces (HMAC de sync + `ADMIN_TOKEN`), asi
    que saltar la tercera no abre nada: pedir el token del aparato ajeno seria
    pedir una credencial que el administrador no tiene ni debe tener.
    """
    if request.url.path.startswith('/sync/admin/'):
        return None

    did = request.path_params.get('device_id')
    if did:
        return str(did)
    if not body:
        return None
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if isinstance(data, dict):
        v = data.get('device_id')
        if v:
            return str(v)
    return None


def _require_user_id(conn: sqlite3.Connection, device_id: str) -> str:
    """Obtiene user_id o lanza 403 si el dispositivo no está registrado."""
    user_id = _get_user_id_for_device(conn, device_id)
    if not user_id:
        raise HTTPException(
            status_code=403,
            detail=f"Device '{device_id}' not registered. Call POST /sync/register first."
        )
    return user_id


def _generate_link_code() -> str:
    """Genera un código alfanumérico de 6 caracteres (sin ambigüedades).

    Usa `secrets`, NO `random`: un código de vinculación da acceso COMPLETO a
    la cuenta (pull de toda la biblioteca y push a todos sus dispositivos), así
    que es material criptográfico. `random.choices` usa Mersenne Twister, cuyo
    estado interno se puede reconstruir observando suficientes salidas — y
    cualquiera puede pedir códigos propios para obtenerlas.
    """
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # sin 0/O/1/I
    return "".join(secrets.choice(chars) for _ in range(6))


# Fuerza bruta contra /sync/link/join: el espacio es 32^6 (~1.07e9) pero los
# códigos viven 10 minutos y puede haber varios activos a la vez, así que sin
# límite de intentos el ataque es viable con paciencia. Ventana deslizante en
# memoria por IP; el proceso es único (un worker) así que basta con un dict.
_JOIN_MAX_ATTEMPTS = int(os.getenv('LINK_JOIN_MAX_ATTEMPTS', '20'))
_JOIN_WINDOW_SEC = int(os.getenv('LINK_JOIN_WINDOW_SEC', '600'))
_join_attempts: dict = {}


def _check_join_attempts(ip: str) -> None:
    """Cuenta intentos FALLIDOS de join por IP y corta al superar el umbral."""
    import time as _time

    now = _time.time()
    recent = [t for t in _join_attempts.get(ip, []) if now - t < _JOIN_WINDOW_SEC]
    # Purga de claves vacías: sin esto el dict crece con cada IP vista.
    if recent:
        _join_attempts[ip] = recent
    else:
        _join_attempts.pop(ip, None)
    if len(recent) >= _JOIN_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=429,
            detail="Demasiados intentos de vinculación. Espera unos minutos.",
            headers={"Retry-After": str(_JOIN_WINDOW_SEC)},
        )


def _record_join_failure(ip: str) -> None:
    import time as _time

    ahora = _time.time()
    _join_attempts.setdefault(ip, []).append(ahora)
    # `_check_join_attempts` solo purga la IP que vuelve.
    if len(_join_attempts) > 1000:
        for otra in [k for k, v in _join_attempts.items()
                     if ahora - v[-1] >= _JOIN_WINDOW_SEC]:
            _join_attempts.pop(otra, None)


def _is_collective(data_type: str) -> bool:
    """¿Es uno de los tipos compartidos retirados?"""
    return data_type in COLLECTIVE_DATA_TYPES


# ── REGISTER & LINK ────────────────────────────────────────

class RegisterRequest(BaseModel):
    device_id: str
    device_type: str = "unknown"
    device_name: str = ""


@sync_router.post("/register")
@de_una_en_una
@en_su_hilo
def sync_register(req: RegisterRequest):
    """
    Registra un dispositivo. Si ya existe, retorna su user_id.
    Si es nuevo, crea un usuario nuevo y lo vincula.
    """
    conn = _get_conn()

    existing = _get_user_id_for_device(conn, req.device_id)
    if existing:
        devices = _get_all_devices_for_user(conn, existing)
        # Migracion de los dispositivos que se registraron antes de que
        # existieran los tokens: se les emite aqui, la primera vez que su
        # cliente actualizado vuelva a llamar. Si ya lo han usado,
        # _issue_device_token devuelve None y NO se revela — ver su docstring.
        issued = _issue_device_token(conn, req.device_id)
        resp = {
            "user_id": existing,
            "device_id": req.device_id,
            "already_registered": True,
            "linked_devices": devices,
            "max_devices": MAX_DEVICES_PER_USER,
        }
        if issued:
            resp["device_token"] = issued
        return resp

    # Crear usuario nuevo
    user_id = str(uuid.uuid4())
    now = _now_iso()

    conn.execute(
        "INSERT INTO users (user_id, created_at) VALUES (?, ?)",
        (user_id, now),
    )
    conn.execute(
        "INSERT INTO user_devices (device_id, user_id, device_type, device_name, linked_at) VALUES (?, ?, ?, ?, ?)",
        (req.device_id, user_id, req.device_type, req.device_name, now),
    )

    # Migración: asignar datos existentes sin user_id a este usuario
    _assign_orphan_data(conn, req.device_id, user_id)

    conn.commit()
    logger.info(f"New user registered: {user_id} (device: {req.device_id})")

    devices = _get_all_devices_for_user(conn, user_id)
    resp = {
        "user_id": user_id,
        "device_id": req.device_id,
        "already_registered": False,
        "linked_devices": devices,
        "max_devices": MAX_DEVICES_PER_USER,
    }
    # Dispositivo nuevo: token recien emitido. En cuanto lo use no se vuelve
    # a entregar (ver _issue_device_token); el cliente tiene que persistirlo.
    issued = _issue_device_token(conn, req.device_id)
    if issued:
        resp["device_token"] = issued
    return resp


def _llevar_a_la_cuenta(conn: sqlite3.Connection, user_id: str, filas,
                        aparatos: List[str], ya_estaba: bool = False) -> int:
    """Pasa [filas] (`key, data_type, item_key`) a la cuenta [user_id], cada
    una con la CLAVE de esa cuenta. Devuelve cuántas.

    Hasta el 2026-12-25 al vincular solo se cambiaba `user_id`, y la clave
    seguía llevando la cuenta vieja delante (`vieja|cue|all_cues`): la cuenta
    se quedaba con DOS bloques de cada, el bueno y el del móvil, y como cada
    aparato se aplica los bloques sustituyendo los suyos, el PC perdía sus
    cues, favoritos y sesiones por los del móvil recién vinculado (a menudo
    vacíos). Y un tema así no se podía borrar: el borrado creaba otra fila.

    Un bloque que ya está en la cuenta se junta con el que llega
    (`fusion.py`). Un tema que ya está se queda como está allí, salvo que
    estuviera borrado y el que llega sea posterior.

    [ya_estaba]: no es una vinculación de ahora, sino el arreglo de una de
    antes (`arreglar_claves_sueltas`). Entonces un bloque que otro aparato ya
    se bajó, o que el suyo ya ha vuelto a subir con la clave buena, no se
    junta: traería de vuelta lo que hayan quitado desde entonces."""
    n = 0
    for key, data_type, item_key in filas:
        buena = f"{user_id}|{data_type}|{item_key}"
        if key == buena or _is_collective(data_type):
            conn.execute("UPDATE sync_items SET user_id = ? WHERE key = ?",
                         ("__collective__" if _is_collective(data_type)
                          else user_id, key))
            continue
        n += 1
        columnas = ("SELECT payload, deleted, updated_at, last_device_id, "
                    "device_type, hash FROM sync_items WHERE key = ?")
        hay = conn.execute(columnas, (buena,)).fetchone()
        if hay is None:
            conn.execute("UPDATE sync_items SET key = ?, user_id = ? "
                         "WHERE key = ?", (buena, user_id, key))
        else:
            llega = conn.execute(columnas, (key,)).fetchone()
            guardar = None
            if item_key in fusion.BLOQUES and not llega[1]:
                if not (ya_estaba and _ya_se_lo_llevaron(
                        conn, key, buena, llega[3], aparatos)):
                    guardar = _bloques_de_dos_cuentas(item_key, hay, llega)
            elif hay[1] and not llega[1] and llega[2] > hay[2]:
                guardar = (llega[0], llega[5], 0)
            if guardar:
                conn.execute(_UPSERT_ITEM, (
                    buena, data_type, item_key, guardar[0], 0, _now_iso(),
                    llega[3], llega[4], guardar[1], user_id, guardar[2]))
            conn.execute("DELETE FROM sync_items WHERE key = ?", (key,))
        for a in aparatos:
            # Lo que ese aparato vio de la clave vieja es lo que tiene. Si ya
            # había visto la buena, manda esa (salvo que acabe de llegar).
            conn.execute(
                f"UPDATE OR {'IGNORE' if ya_estaba else 'REPLACE'} device_seen "
                "SET item_key = ? WHERE device_id = ? AND item_key = ?",
                (buena, a, key))
            conn.execute("DELETE FROM device_seen "
                         "WHERE device_id = ? AND item_key = ?", (a, key))
            conn.execute("DELETE FROM bloques_servidos "
                         "WHERE device_id = ? AND item_key = ?", (a, key))
    return n


def _bloques_de_dos_cuentas(item_key: str, hay, llega) -> Optional[tuple]:
    """(payload, hash, fusion) del bloque [hay] de una cuenta junto con el que
    [llega] de otra, o None si no aporta nada. En lo que choquen manda lo que
    ya estaba."""
    if hay[1]:
        return llega[0], llega[5], 0
    try:
        suyo = json.loads(hay[0])
        junto = fusion.fusionar(item_key, None, suyo, json.loads(llega[0]))
    except Exception as e:  # noqa: BLE001 - se queda lo de la cuenta
        logger.warning(f"[Fusion] {item_key} de dos cuentas, sin juntar: {e}")
        return None
    if fusion.igual(junto, suyo):
        return None
    return json.dumps(junto, default=str), _payload_hash(junto), 1


def _ya_se_lo_llevaron(conn, key: str, buena: str, de_quien: str,
                       aparatos: List[str]) -> bool:
    marcas = ",".join("?" * len(aparatos))
    return conn.execute(
        f"SELECT 1 FROM device_seen WHERE (item_key = ? "
        f"AND device_id IN ({marcas}) AND device_id != ?) "
        f"OR (item_key = ? AND device_id = ?) LIMIT 1",
        (key, *aparatos, de_quien, buena, de_quien)).fetchone() is not None


def _assign_orphan_data(conn: sqlite3.Connection, device_id: str, user_id: str):
    """Asigna datos huérfanos (sin user_id) que pertenecen a este device_id."""
    _llevar_a_la_cuenta(conn, user_id, conn.execute(
        "SELECT key, data_type, item_key FROM sync_items "
        "WHERE last_device_id = ? AND (user_id = '' OR user_id IS NULL)",
        (device_id,)).fetchall(), [device_id])
    for tabla in ('detected_tracks_sync', 'listen_sets_sync'):
        try:
            conn.execute(
                f"UPDATE {tabla} SET user_id = ? WHERE device_id = ? AND (user_id = '' OR user_id IS NULL)",
                (user_id, device_id),
            )
        except sqlite3.OperationalError:
            pass  # Table may not exist yet


def _migrate_abandoned_account(conn: sqlite3.Connection, old_user: str,
                               new_user: str, device_id: str):
    """Si el device era el ULTIMO de su cuenta vieja, se lleva sus datos.

    `_assign_orphan_data` solo rescata items SIN `user_id`. Pero un dispositivo
    que sincroniza antes de vincularse no tiene datos huerfanos: tiene datos de
    la cuenta que el servidor le creo solo. Al vincularlo, esos items se
    quedaban bajo la cuenta vieja, invisibles para siempre — no los ve el otro
    dispositivo, no los cuenta `/sync/publish`, y no hay forma de borrarlos.
    Reportado por el owner: analizo 4 tracks en el movil antes de vincular y no
    hubo manera ni de verlos desde el Mac ni de quitarlos.

    **Solo si la cuenta vieja se queda SIN dispositivos.** Si le quedan otros,
    esos items son parte de SU biblioteca y llevarselos seria quitarselos a un
    usuario que sigue usandolos. Cuando no queda ninguno, en cambio, los datos
    son inalcanzables para todo el mundo: migrarlos no se los quita a nadie.

    Se llama DESPUES del INSERT del device en la cuenta nueva, para que la rama
    de MAX_DEVICES (que revierte y lanza 409) no deje datos movidos a medias.
    Los items colectivos llevan `user_id='__collective__'`, asi que el WHERE por
    la cuenta vieja no los toca.
    """
    quedan = conn.execute(
        "SELECT COUNT(*) FROM user_devices WHERE user_id = ?", (old_user,)
    ).fetchone()[0]
    if quedan > 0:
        return

    movidos = _llevar_a_la_cuenta(conn, new_user, conn.execute(
        "SELECT key, data_type, item_key FROM sync_items WHERE user_id = ?",
        (old_user,)).fetchall(), [device_id])
    for tabla in ('detected_tracks_sync', 'listen_sets_sync'):
        try:
            conn.execute(
                f"UPDATE {tabla} SET user_id = ? WHERE user_id = ?",
                (new_user, old_user),
            )
        except sqlite3.OperationalError:
            pass  # la tabla puede no existir en BDs viejas
    # El Pro de la cuenta abandonada va con el aparato: es la misma persona
    # (tecleó el código del otro). `app_user_id` se queda: es con el que se
    # compró, y por él llegan los avisos de la tienda.
    try:
        conn.execute("UPDATE pro_compras SET user_id = ? WHERE user_id = ?",
                     (new_user, old_user))
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute("DELETE FROM users WHERE user_id = ?", (old_user,))
    except sqlite3.OperationalError:
        pass
    logger.info(
        f"Cuenta {old_user} sin dispositivos: {movidos} items migrados a {new_user}"
    )


def arreglar_claves_sueltas() -> int:
    """Las filas que una vinculación de antes del 2026-12-25 dejó con la clave
    de la cuenta vieja (ver `_llevar_a_la_cuenta`). La llama el mantenimiento
    diario; cuando ya no queda ninguna son dos cuentas por índice y cuenta."""
    conn = sqlite3.connect(_DB_PATH, timeout=30.0)
    arregladas = 0
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        cuentas = [u for (u,) in conn.execute(
            "SELECT DISTINCT user_id FROM sync_items") if u
            and u != "__collective__"]
        for u in cuentas:
            # '}' es el carácter que va detrás de '|'.
            desde, hasta = f"{u}|", f"{u}}}"
            total = conn.execute("SELECT COUNT(*) FROM sync_items "
                                 "WHERE user_id = ?", (u,)).fetchone()[0]
            buenas = conn.execute(
                "SELECT COUNT(*) FROM sync_items WHERE key >= ? AND key < ?",
                (desde, hasta)).fetchone()[0]
            if total == buenas:
                continue
            sueltas = conn.execute(
                "SELECT key, data_type, item_key FROM sync_items "
                "WHERE user_id = ? AND NOT (key >= ? AND key < ?)",
                (u, desde, hasta)).fetchall()
            aparatos = _get_all_device_ids_for_user(conn, u)
            for i in range(0, len(sueltas), _PUSH_POR_TANDA):
                conn.execute("BEGIN IMMEDIATE")
                arregladas += _llevar_a_la_cuenta(
                    conn, u, sueltas[i:i + _PUSH_POR_TANDA], aparatos,
                    ya_estaba=True)
                conn.commit()
        return arregladas
    finally:
        conn.close()


def soltar_copias_de_analisis(tanda: int = 2000, pausa_s: float = 0.05) -> int:
    """Quita de `device_seen` las copias de los análisis, que ya no usa nadie
    (ver `_apuntar_seen`). El fichero no encoge, pero su sitio se reutiliza y
    la copia semanal (`VACUUM INTO`) deja de llevarlas. Por tandas y con
    pausa: el sync escribe en la misma base."""
    conn = sqlite3.connect(_DB_PATH, timeout=30.0)
    quitadas = desde = 0
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        ultima = conn.execute("SELECT MAX(rowid) FROM device_seen"
                              ).fetchone()[0] or 0
        while desde <= ultima:
            hasta = desde + tanda
            n = conn.execute(
                "UPDATE device_seen SET payload = NULL "
                "WHERE rowid > ? AND rowid <= ? AND payload IS NOT NULL "
                "AND item_key LIKE '%|analysis|%' "
                "AND item_key NOT LIKE '%|analysis|all_analysis'",
                (desde, hasta)).rowcount
            conn.commit()
            quitadas += n
            desde = hasta
            if n and pausa_s:
                time.sleep(pausa_s)
        return quitadas
    finally:
        conn.close()


class LinkGenerateRequest(BaseModel):
    device_id: str


@sync_router.post("/link/generate")
@de_una_en_una
@en_su_hilo
def sync_link_generate(req: LinkGenerateRequest):
    """
    Genera un código de vinculación de 6 caracteres (válido 10 minutos).
    El dispositivo que genera el código ya debe estar registrado.
    """
    conn = _get_conn()
    user_id = _require_user_id(conn, req.device_id)

    # Limpiar códigos expirados
    conn.execute("DELETE FROM link_codes WHERE expires_at < ?", (_now_iso(),))

    code = _generate_link_code()
    now = _now_iso()
    expires = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()

    conn.execute(
        "INSERT INTO link_codes (code, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (code, user_id, now, expires),
    )
    conn.commit()

    return {
        "code": code,
        "expires_at": expires,
        "user_id": user_id,
        # Los que hay ahora: uno más, y es que alguien ha usado el código.
        "linked_devices": _get_all_devices_for_user(conn, user_id),
        "max_devices": MAX_DEVICES_PER_USER,
    }


class LinkJoinRequest(BaseModel):
    device_id: str
    code: str
    device_type: str = "unknown"
    device_name: str = ""


@sync_router.post("/link/join")
@de_una_en_una
@en_su_hilo
def sync_link_join(req: LinkJoinRequest, request: Request):
    """
    Vincula un dispositivo a un usuario existente usando el código de 6 caracteres.
    Si el dispositivo ya está registrado con otro usuario, se re-vincula.
    """
    from validation import get_client_ip

    ip = get_client_ip(request)
    _check_join_attempts(ip)

    conn = _get_conn()

    # Buscar código válido
    row = conn.execute(
        "SELECT user_id, expires_at FROM link_codes WHERE code = ?",
        (req.code.upper(),),
    ).fetchone()

    if not row:
        _record_join_failure(ip)
        raise HTTPException(status_code=404, detail="Invalid or expired link code")

    target_user_id, expires_at = row
    if expires_at < _now_iso():
        conn.execute("DELETE FROM link_codes WHERE code = ?", (req.code.upper(),))
        conn.commit()
        _record_join_failure(ip)
        raise HTTPException(status_code=410, detail="Link code expired")

    now = _now_iso()

    # Si el dispositivo ya estaba registrado, re-vincular
    existing_user = _get_user_id_for_device(conn, req.device_id)
    if existing_user == target_user_id:
        # Ya vinculado al mismo usuario
        conn.commit()
        devices = _get_all_devices_for_user(conn, target_user_id)
        return {
            "user_id": target_user_id,
            "device_id": req.device_id,
            "already_linked": True,
            "linked_devices": devices,
            "max_devices": MAX_DEVICES_PER_USER,
        }

    # El token del dispositivo se preserva a traves del DELETE/INSERT de abajo.
    # Vincular es una operacion de CUENTA (a que usuario pertenece el device),
    # mientras que el token acredita la IDENTIDAD del device: cambiar de usuario
    # no lo convierte en otro aparato. Sin esto, unir dos dispositivos con el
    # codigo le borraria el token al que se une, y en fase 3 (token obligatorio)
    # eso seria dejarlo fuera de sus propios datos.
    # FASE 2.5: se preserva TAMBIEN `token_seen_at`. Si solo se arrastrara el
    # token, un dispositivo YA PROTEGIDO que se vincule a otra cuenta volveria a
    # aceptar peticiones sin token — o sea, vincular reabriria el agujero justo
    # en el aparato que ya estaba cerrado, y en silencio.
    _tok_row = conn.execute(
        "SELECT device_token, token_seen_at FROM user_devices "
        "WHERE device_id = ?",
        (req.device_id,),
    ).fetchone()
    preserved_token = _tok_row[0] if _tok_row else None
    preserved_seen = _tok_row[1] if _tok_row else None

    if existing_user:
        # Re-vincular de un usuario a otro
        conn.execute("DELETE FROM user_devices WHERE device_id = ?", (req.device_id,))

    # Soft cap: max dispositivos por usuario.
    # Si el user ya tiene MAX_DEVICES_PER_USER, bloquear el join.
    # Si el device venia re-vinculandose desde otro user, ya hicimos DELETE
    # arriba asi que el count refleja el estado sin el nuevo device.
    current_count = conn.execute(
        "SELECT COUNT(*) FROM user_devices WHERE user_id = ?",
        (target_user_id,),
    ).fetchone()[0]
    if current_count >= MAX_DEVICES_PER_USER:
        # Si hicimos DELETE antes, restaurar para no corromper estado.
        if existing_user:
            conn.execute(
                "INSERT INTO user_devices (device_id, user_id, device_type, device_name, "
                "linked_at, device_token, token_seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (req.device_id, existing_user, req.device_type, req.device_name, now,
                 preserved_token, preserved_seen),
            )
            conn.commit()
        raise HTTPException(
            status_code=409,
            detail={
                "code": "MAX_DEVICES_REACHED",
                "message": f"Max {MAX_DEVICES_PER_USER} devices per user. Unlink one to add another.",
                "current": current_count,
                "max": MAX_DEVICES_PER_USER,
            },
        )

    conn.execute(
        "INSERT INTO user_devices (device_id, user_id, device_type, device_name, "
        "linked_at, device_token, token_seen_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (req.device_id, target_user_id, req.device_type, req.device_name, now,
         preserved_token, preserved_seen),
    )

    # Migrar datos huérfanos
    _assign_orphan_data(conn, req.device_id, target_user_id)
    if existing_user and existing_user != target_user_id:
        _migrate_abandoned_account(conn, existing_user, target_user_id,
                                   req.device_id)

    # No consumir el código: se mantiene válido hasta que expire (10 min)
    # para permitir vincular múltiples dispositivos con el mismo código.
    conn.commit()

    devices = _get_all_devices_for_user(conn, target_user_id)
    logger.info(f"Device {req.device_id} linked to user {target_user_id} via code {req.code}")

    return {
        "user_id": target_user_id,
        "device_id": req.device_id,
        "already_linked": False,
        "linked_devices": devices,
        "max_devices": MAX_DEVICES_PER_USER,
    }


class UnlinkRequest(BaseModel):
    device_id: str
    target_device_id: str


@sync_router.post("/link/unlink")
@de_una_en_una
@en_su_hilo
def sync_link_unlink(req: UnlinkRequest):
    """
    Desvincula un dispositivo del usuario actual.
    El dispositivo desvinculado queda como un nuevo usuario independiente.
    No se puede desvincular a uno mismo.
    """
    conn = _get_conn()
    user_id = _require_user_id(conn, req.device_id)

    if req.device_id == req.target_device_id:
        raise HTTPException(status_code=400, detail="Cannot unlink yourself")

    # Verificar que el target pertenece al mismo usuario
    target_user = _get_user_id_for_device(conn, req.target_device_id)
    if target_user != user_id:
        raise HTTPException(status_code=404, detail="Target device not found in your account")

    # Crear nuevo usuario para el dispositivo desvinculado
    new_user_id = str(uuid.uuid4())
    now = _now_iso()

    conn.execute(
        "INSERT INTO users (user_id, created_at) VALUES (?, ?)",
        (new_user_id, now),
    )

    # Mover el dispositivo al nuevo usuario
    conn.execute(
        "UPDATE user_devices SET user_id = ? WHERE device_id = ?",
        (new_user_id, req.target_device_id),
    )

    conn.commit()

    # Retornar lista actualizada de dispositivos del usuario
    remaining = conn.execute(
        "SELECT device_id, device_type, device_name, linked_at FROM user_devices WHERE user_id = ?",
        (user_id,),
    ).fetchall()

    devices_list = [
        {"device_id": r[0], "device_type": r[1], "device_name": r[2], "linked_at": r[3]}
        for r in remaining
    ]

    logger.info(f"Device {req.target_device_id} unlinked from user {user_id}")

    return {
        "user_id": user_id,
        "unlinked_device_id": req.target_device_id,
        "linked_devices": devices_list,
    }


# ── Models ──────────────────────────────────────────────────

class SyncChange(BaseModel):
    data_type: str
    item_key: str
    payload: Any
    deleted: bool = False
    updated_at: Optional[str] = None


class PushRequest(BaseModel):
    device_id: str
    device_type: str = "unknown"
    changes: list[SyncChange]
    # «Lo de este aparato es lo bueno»: los bloques de organización sustituyen
    # a los del servidor en vez de juntarse con ellos (rechazar los cambios del
    # móvil desde el escritorio). Un cliente anterior al 2026-12-25 no lo manda.
    sustituye: bool = False
    # «Lo que me falta no lo he borrado»: un aparato que perdió sus datos (un
    # borrado total, que es solo local) y vuelve. Lo último que tuvo sigue
    # apuntado aquí, y contra eso todo lo que ya no tiene pasaría por borrado
    # en los demás. Se junta todo lo de los dos.
    sin_base: bool = False


# ── PUSH ─────────────────────────────────────────────────────

# Cuántos elementos por transacción. Cada petición del sync escribe en sync.db
# (`_record_sync_auth`): una transacción larga dejaría esperando el cerrojo a
# los demás aparatos.
_PUSH_POR_TANDA = 200


@sync_router.post("/push")
def sync_push(req: PushRequest):
    """Lo que un aparato sube de su biblioteca.

    Multi-tenant: cada item se etiqueta con el user_id del dispositivo.

    Un análisis (un item por tema) lo sustituye el último que llega. Los seis
    bloques de organización se JUNTAN con lo que haya subido otro aparato
    mientras tanto (`fusion.py`, desde el 2026-12-25). Y nadie pisa nada
    repitiendo lo que ya tenía: ver `_push_con`.

    En un hilo desde ese mismo día: la primera subida de una biblioteca de
    5.000 temas son 20 MB de JSON que calcular y guardar.
    """
    return _push_de(req, _require_user_id(_get_conn(), req.device_id))


def _push_de(req: PushRequest, user_id: str) -> dict:
    conn = _conexion_para_un_hilo()
    propia = conn is not _get_conn()
    try:
        return _push_con(conn, req, user_id)
    except BaseException:
        conn.rollback()
        raise
    finally:
        if propia:
            conn.close()


def _apuntar_seen(conn: sqlite3.Connection, device_id: str, key: str,
                  item_hash: str, payload_json: Optional[str]) -> None:
    """Lo que [device_id] tiene de [key], dicho por él: lo que acaba de subir o
    lo que confirma que le llegó. La copia solo se guarda de los bloques: es la
    BASE de su próxima fusión. De un análisis basta el hash — guardar otra
    copia de cada tema por aparato era media sync.db (3,8 GB el 2026-11-21)."""
    conn.execute(
        """INSERT INTO device_seen (device_id, item_key, hash, payload, antes)
           VALUES (?, ?, ?, ?, NULL)
           ON CONFLICT(device_id, item_key)
           DO UPDATE SET hash = excluded.hash, payload = excluded.payload,
                         antes = NULL""",
        (device_id, key, item_hash, payload_json))


def _apuntar_servido(conn: sqlite3.Connection, device_id: str, key: str,
                     item_hash: str, payload_json: Optional[str]) -> None:
    """Lo que se le MANDA a un aparato que no confirma (hasta la 2.11.0). Se da
    por visto para no mandarlo otra vez, y se guarda qué tenía antes, por si
    resulta que no le llegó."""
    conn.execute(
        """INSERT INTO device_seen (device_id, item_key, hash, payload, antes)
           VALUES (?, ?, ?, ?, 'null')
           ON CONFLICT(device_id, item_key) DO UPDATE SET
               antes = CASE
                   WHEN device_seen.hash = excluded.hash
                       THEN device_seen.antes
                   WHEN device_seen.antes IS NOT NULL
                       THEN device_seen.antes
                   WHEN excluded.payload IS NULL
                       THEN '"' || device_seen.hash || '"'
                   ELSE COALESCE(device_seen.payload, 'null')
               END,
               hash = excluded.hash, payload = excluded.payload""",
        (device_id, key, item_hash, payload_json))


def _no_le_llego(conn: sqlite3.Connection, device_id: str,
                 con_los_que_ya_tenia: bool) -> None:
    """Lo último que se le mandó no le llegó: `device_seen` vuelve a decir lo
    de antes, y así sale otra vez.

    Un bloque del que ya tenía una versión solo si hay pruebas de que no la
    cambió ([con_los_que_ya_tenia]): esos clientes se lo aplican ENCIMA del
    suyo, donde puede haber cambios que aún no han subido."""
    conn.execute("DELETE FROM device_seen "
                 "WHERE device_id = ? AND antes = 'null'", (device_id,))
    conn.execute("UPDATE device_seen SET hash = TRIM(antes, '\"'), antes = NULL "
                 "WHERE device_id = ? AND antes LIKE '\"%'", (device_id,))
    if con_los_que_ya_tenia:
        for key, antes in conn.execute(
                "SELECT item_key, antes FROM device_seen "
                "WHERE device_id = ? AND antes IS NOT NULL",
                (device_id,)).fetchall():
            _apuntar_seen(conn, device_id, key,
                          _payload_hash(json.loads(antes)), antes)


def _pide_otra_sin_haber_subido(conn: sqlite3.Connection,
                                device_id: str) -> None:
    """La app sube lo suyo nada más aplicarse una descarga. Si pide otra sin
    haber subido nada, la anterior no le llegó entera (espera 30 s como mucho,
    y una biblioteca grande con mala conexión tarda más; o se cerró a medias).
    Hasta el 2026-12-25 el servidor ya la daba por entregada y no la volvía a
    mandar: el segundo ordenador se quedaba sin la biblioteca, en verde.

    Dos veces como mucho, por si es uno que no tenía nada que subir."""
    fila = conn.execute("SELECT sin_respuesta FROM user_devices "
                        "WHERE device_id = ?", (device_id,)).fetchone()
    if fila and 1 <= fila[0] <= 2:
        logger.info(f"[Sync] {device_id}: la descarga anterior no le llegó, "
                    "se le manda otra vez")
        _no_le_llego(conn, device_id, con_los_que_ya_tenia=False)
        conn.commit()


def _ha_subido(conn: sqlite3.Connection, device_id: str,
               no_le_llego: bool) -> None:
    """Lo último de cada subida: da por llegados los temas que se le mandaron,
    o por perdidos si sus bloques dicen que no ([no_le_llego])."""
    fila = conn.execute("SELECT sin_respuesta FROM user_devices "
                        "WHERE device_id = ?", (device_id,)).fetchone()
    if not no_le_llego and not (fila and fila[0]):
        return
    conn.execute("BEGIN IMMEDIATE")
    if no_le_llego:
        _no_le_llego(conn, device_id, con_los_que_ya_tenia=True)
    else:
        conn.execute("UPDATE device_seen SET antes = NULL "
                     "WHERE device_id = ? AND antes IS NOT NULL "
                     "AND payload IS NULL", (device_id,))
    conn.execute("UPDATE user_devices SET sin_respuesta = 0 "
                 "WHERE device_id = ?", (device_id,))
    conn.commit()


def _con_copia(data_type: str, item_key: str) -> bool:
    """¿Se guarda en `device_seen` la copia, además del hash? De todo menos de
    los análisis por tema (el blob `all_analysis` es de clientes anteriores a
    la 2.9.3, y `/sync/pending` cuenta sus diferencias con ella)."""
    return data_type != "analysis" or item_key == "all_analysis"


def _quitable_por(conn: sqlite3.Connection, device_id: str,
                  user_id: str) -> Callable[[Any], bool]:
    """¿Pudo [device_id] quitar a propósito este tema de un favorito, una
    sesión o una carpeta, o sus ediciones o sus cues? No, si el tema está vivo
    en la cuenta y él no lo tiene: hasta la 2.11.0 la app, al arrancar, limpiaba
    de sus favoritos y sesiones los temas que no reconocía, y subía la lista
    recortada. Un móvil recién vinculado, con la biblioteca a medio bajar,
    vaciaba así los favoritos y las sesiones del escritorio. Y borrar un tema
    del móvil se llevaba las ediciones que el DJ había hecho en el PC."""
    vistos: Dict[str, bool] = {}

    def puede(tema: Any) -> bool:
        if not isinstance(tema, str):
            return True
        if tema not in vistos:
            key = f"{user_id}|analysis|{tema}"
            fila = conn.execute(
                "SELECT last_device_id, deleted FROM sync_items WHERE key = ?",
                (key,)).fetchone()
            if fila is None or fila[1]:
                vistos[tema] = True
            else:
                visto = conn.execute(
                    "SELECT hash FROM device_seen "
                    "WHERE device_id = ? AND item_key = ?",
                    (device_id, key)).fetchone()
                vistos[tema] = (not (visto[0] or "").startswith(_QUITADO)
                                if visto else fila[0] == device_id)
        return vistos[tema]

    return puede


_UPSERT_ITEM = """INSERT INTO sync_items
       (key, data_type, item_key, payload, deleted, updated_at,
        last_device_id, device_type, hash, user_id, fusion)
   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
   ON CONFLICT(key) DO UPDATE SET
       payload = excluded.payload,
       deleted = excluded.deleted,
       updated_at = excluded.updated_at,
       last_device_id = excluded.last_device_id,
       device_type = excluded.device_type,
       hash = excluded.hash,
       user_id = excluded.user_id,
       fusion = excluded.fusion"""


# Lo que un móvil ha quitado de SU biblioteca y sigue en la cuenta. Va en el
# hash de `device_seen` con el que tenía detrás: no se le vuelve a mandar
# (salvo si pide la cuenta entera) y se reconoce si lo recupera.
_QUITADO = "quitado:"
_NO_LO_QUITO = (f"(ds.hash IS NULL OR substr(ds.hash, 1, {len(_QUITADO)}) "
                f"!= '{_QUITADO}')")


def _quitar_solo_del_movil(conn: sqlite3.Connection, req: PushRequest,
                           user_id: str) -> set:
    """Los temas que este móvil borra y tiene otro aparato de la cuenta: se
    quitan de él y nada más. Devuelve sus ids.

    «El PC manda»: ningún aparato hace caso de lo que borra un móvil. Hasta el
    2026-12-26 aquí se marcaba borrado para todos, así que el ordenador se
    quedaba el tema, pero uno nuevo ya no lo recibía, y las ediciones que el
    móvil quitaba con él desaparecían también del ordenador."""
    temas = [c.item_key for c in req.changes
             if c.deleted and c.data_type == "analysis"]
    if not temas or not is_mobile_platform(req.device_type):
        return set()
    otros = [r[0] for r in conn.execute(
        "SELECT device_id FROM user_devices WHERE user_id = ? "
        "AND device_id != ?", (user_id, req.device_id))]
    if not otros:
        return set()
    marcas = ",".join("?" for _ in otros)
    quitados = set()
    for i in range(0, len(temas), _PUSH_POR_TANDA):
        conn.execute("BEGIN IMMEDIATE")
        for tema in temas[i:i + _PUSH_POR_TANDA]:
            key = f"{user_id}|analysis|{tema}"
            fila = conn.execute(
                "SELECT deleted, last_device_id FROM sync_items "
                "WHERE key = ?", (key,)).fetchone()
            if fila is None or fila[0]:
                continue
            if fila[1] == req.device_id and conn.execute(
                    "SELECT 1 FROM device_seen ds WHERE item_key = ? "
                    f"AND device_id IN ({marcas}) AND {_NO_LO_QUITO} LIMIT 1",
                    (key, *otros)).fetchone() is None:
                continue  # solo lo tiene él: borrarlo es borrarlo
            visto = conn.execute(
                "SELECT hash FROM device_seen "
                "WHERE device_id = ? AND item_key = ?",
                (req.device_id, key)).fetchone()
            antes = (visto[0] or "") if visto else ""
            if not antes.startswith(_QUITADO):
                _apuntar_seen(conn, req.device_id, key, _QUITADO + antes, None)
            quitados.add(tema)
        conn.commit()
    return quitados


def _push_con(conn: sqlite3.Connection, req: PushRequest,
              user_id: str) -> dict:
    now = _now_iso()
    synced = skipped = 0
    fusionados: List[str] = []
    no_le_llego = False
    sueltos = []
    # Antes que los bloques: un aparato no quita del favorito, la sesión ni las
    # ediciones de la cuenta un tema que él ya no tiene (`_quitable_por`).
    solo_de_aqui = _quitar_solo_del_movil(conn, req, user_id)

    for change in req.changes:
        if _is_collective(change.data_type):
            skipped += 1  # ver COLLECTIVE_DATA_TYPES
            continue
        if (change.deleted and change.data_type == "analysis"
                and change.item_key in solo_de_aqui):
            synced += 1
            continue
        key = f"{user_id}|{change.data_type}|{change.item_key}"
        if (not change.deleted
                and _TIPO_DEL_BLOQUE.get(change.item_key) == change.data_type):
            plan = _guardar_bloque(conn, req, user_id, key, change, now)
            synced += plan.como != "igual"
            skipped += plan.como == "igual"
            no_le_llego = no_le_llego or plan.no_le_llego
            if plan.como == "junto":
                fusionados.append(change.item_key)
            continue
        sueltos.append((
            key, change.data_type, change.item_key,
            json.dumps(change.payload, default=str),
            1 if change.deleted else 0, change.updated_at or now,
            _payload_hash(change.payload)))

    for i in range(0, len(sueltos), _PUSH_POR_TANDA):
        conn.execute("BEGIN IMMEDIATE")
        for (key, data_type, item_key, payload_json, borrado, cuando,
             nuevo) in sueltos[i:i + _PUSH_POR_TANDA]:
            fila = conn.execute(
                "SELECT hash, deleted, device_type FROM sync_items "
                "WHERE key = ?", (key,)).fetchone()
            visto = conn.execute(
                "SELECT hash FROM device_seen "
                "WHERE device_id = ? AND item_key = ?",
                (req.device_id, key)).fetchone()
            copia = payload_json if _con_copia(data_type, item_key) else None
            lo_quito = bool(visto) and visto[0].startswith(_QUITADO)
            if fila and fila[0] == nuevo and bool(fila[1]) == bool(borrado):
                skipped += 1
            elif (fila and lo_quito and not borrado and not fila[1]
                    and visto[0] == _QUITADO + nuevo):
                # Lo recupera en el móvil, y otro aparato lo ha cambiado
                # entretanto: vuelve a tener lo de antes, y le llega lo nuevo.
                skipped += 1
            elif fila and visto and not lo_quito and not borrado and (
                    visto[0] == nuevo or _borrado_por_el_pc(fila, visto, req)):
                # Sube otra vez lo que ya tenía, y otro aparato lo ha cambiado
                # después; o el PC lo borró y el móvil no lo sabe todavía. No
                # se pisa. `visto` se queda como está, que es lo que hace que
                # le llegue el cambio.
                skipped += 1
                continue
            else:
                conn.execute(_UPSERT_ITEM, (
                    key, data_type, item_key, payload_json, borrado, cuando,
                    req.device_id, req.device_type, nuevo, user_id, 0))
                synced += 1
            _apuntar_seen(conn, req.device_id, key, nuevo, copia)
        conn.commit()
    _ha_subido(conn, req.device_id, no_le_llego)

    return {"synced": synced, "skipped": skipped, "conflicts": [],
            "fusionados": fusionados, "junta": True, "timestamp": now,
            "user_id": user_id}


def _borrado_por_el_pc(fila, visto, req: PushRequest) -> bool:
    """¿Este tema lo borró un escritorio y el móvil que lo sube no se ha
    enterado? Entonces no lo resucita («el PC manda»): lo que sube suele ser un
    retoque automático (el ISRC, la portada), y al sincronizar le llegará el
    borrado, a su papelera."""
    hash_actual, borrado, tipo = fila
    return (bool(borrado) and visto[0] != hash_actual
            and is_desktop_platform(tipo)
            and is_mobile_platform(req.device_type))


class _Plan(NamedTuple):
    """Qué hacer con un bloque que sube un aparato."""
    como: str                     # `guardado`, `junto` o `igual`
    payload: Optional[str]        # lo que se guarda (`igual`: nada)
    hash: Optional[str]
    visto: tuple                  # (hash, copia) para device_seen
    no_le_llego: bool = False     # lo último que se le mandó


def _guardar_bloque(conn: sqlite3.Connection, req: PushRequest, user_id: str,
                    key: str, change: SyncChange, now: str) -> _Plan:
    """Guarda un bloque de organización, junto con lo que haya subido otro
    aparato de la cuenta.

    La fusión se calcula FUERA de la transacción (los cues de una biblioteca
    grande son más de 1 MB) y al escribir se comprueba que nadie lo haya
    cambiado entretanto."""
    for _ in range(5):
        fila = conn.execute(
            "SELECT hash, deleted, payload, last_device_id, device_type, "
            "       fusion FROM sync_items WHERE key = ?", (key,)).fetchone()
        visto = conn.execute(
            "SELECT hash, payload, antes FROM device_seen "
            "WHERE device_id = ? AND item_key = ?",
            (req.device_id, key)).fetchone()
        plan = _decidir(conn, req, user_id, change, fila, visto)

        conn.execute("BEGIN IMMEDIATE")
        ahora = conn.execute("SELECT hash, deleted FROM sync_items "
                             "WHERE key = ?", (key,)).fetchone()
        if ahora != (fila[:2] if fila else None):
            conn.rollback()  # otro aparato ha escrito mientras se juntaba
            continue
        if plan.payload is not None:
            conn.execute(_UPSERT_ITEM, (
                key, change.data_type, change.item_key, plan.payload, 0,
                change.updated_at or now, req.device_id, req.device_type,
                plan.hash, user_id, 1 if plan.como == "junto" else 2))
        elif plan.visto[0] != fila[0] and fila[3] == req.device_id:
            # Se queda lo del servidor, que lo escribió este mismo aparato: sin
            # la marca, el filtro del eco no se lo devolvería.
            conn.execute("UPDATE sync_items SET fusion = 1 WHERE key = ?",
                         (key,))
        _apuntar_seen(conn, req.device_id, key, *plan.visto)
        conn.commit()
        return plan
    raise HTTPException(status_code=503, detail="Sync busy, try again")


def _decidir(conn, req: PushRequest, user_id: str, change: SyncChange,
             fila, visto) -> _Plan:
    nuevo = _payload_hash(change.payload)
    payload_json = json.dumps(change.payload, default=str)
    lo_suyo = (nuevo, payload_json)
    guardar = _Plan("guardado", payload_json, nuevo, lo_suyo)
    if fila is None or fila[1] or req.sustituye:
        return guardar
    if fila[0] == nuevo:
        return _Plan("igual", None, None, lo_suyo)
    try:
        suyo = json.loads(fila[2])
        base, lo_que_tenia, perdido = (
            (None, None, False) if req.sin_base
            else _base_de(req, change, fila, visto))
        if base is not None and fusion.igual(base, change.payload):
            # Lo mismo que ya tenía: no dice nada nuevo, y lo del servidor sí.
            return _Plan("igual", None, None, lo_que_tenia, perdido)
        junto = fusion.fusionar(
            change.item_key, base, change.payload, suyo,
            quitable=_quitable_por(conn, req.device_id, user_id))
        if fusion.igual(junto, change.payload):
            return guardar._replace(no_le_llego=perdido)
        if fusion.igual(junto, suyo):
            return _Plan("igual", None, None, lo_suyo, perdido)
    except Exception as e:  # noqa: BLE001 - un bloque raro no tumba el sync
        logger.warning(f"[Fusion] {change.item_key} no se pudo juntar ({e}): "
                       "se queda lo que llega")
        return guardar
    logger.info(f"[Fusion] {change.item_key} de dos aparatos de una cuenta, "
                "juntos")
    return _Plan("junto", json.dumps(junto, default=str),
                 _payload_hash(junto), lo_suyo, perdido)


# Los bloques que un escritorio con carpetas propias NO se aplica si vienen de
# un móvil (`_rejectMobileBlockOnDesktop`, hasta la 2.11.0).
_LOS_DEL_PC = frozenset({"all_folders", "all_collections"})


def _base_de(req: PushRequest, change: SyncChange, fila, visto) -> tuple:
    """(de qué partía este aparato, qué se apunta si no trae nada nuevo, si lo
    último que se le mandó se quedó por el camino)."""
    if visto is None:
        return None, None, False
    su_hash, copia, antes = visto
    perdido = antes is not None and not fusion.se_aplico(
        json.loads(antes), json.loads(copia), change.payload)
    if perdido:
        copia = antes
        if (change.item_key in _LOS_DEL_PC
                and is_desktop_platform(req.device_type)
                and is_mobile_platform(fila[4])):
            perdido = False  # le llegó y lo rechazó: no se le insiste
        else:
            su_hash = _payload_hash(json.loads(antes))
    base = json.loads(copia) if copia else None
    if _de_antes(fila[5], fila[4], req.device_type):
        base = None
    return base, (su_hash, copia), perdido


def _de_antes(marca: int, tipo_de_quien_lo_subio: Optional[str],
              tipo_de_este: Optional[str]) -> bool:
    """¿Este bloque lo dejó un MÓVIL antes del 2026-12-25? Entonces pudo pisar
    lo del ordenador sin verlo, y lo que ahí falta no es un borrado: se junta
    todo lo de los dos, una vez."""
    return (marca == 0 and is_mobile_platform(tipo_de_quien_lo_subio)
            and is_desktop_platform(tipo_de_este))


def _rescatar_lo_pisado(conn: sqlite3.Connection, device_id: str,
                        user_id: str) -> None:
    """Antes de que un ordenador se aplique un bloque que un móvil subió ENCIMA
    del suyo (hasta el 2026-12-25), se junta con lo último que tuvo ese
    ordenador (ver `_de_antes`). Son seis búsquedas por clave, y solo escribe
    la primera vez."""
    fila = conn.execute("SELECT device_type FROM user_devices "
                        "WHERE device_id = ?", (device_id,)).fetchone()
    if not fila or not is_desktop_platform(fila[0]):
        return
    claves = [f"{user_id}|{tipo}|{bloque}"
              for bloque, tipo in _TIPO_DEL_BLOQUE.items()]
    for key, item_key, tipo, marca, su_hash, suyo, mio in conn.execute(
            "SELECT si.key, si.item_key, si.device_type, si.fusion, si.hash, "
            "       si.payload, ds.payload "
            "FROM sync_items si JOIN device_seen ds "
            "  ON ds.device_id = ? AND ds.item_key = si.key "
            f"WHERE si.key IN ({','.join('?' * len(claves))}) "
            "  AND si.fusion = 0 AND si.deleted = 0 "
            "  AND si.last_device_id != ? AND ds.hash != si.hash "
            "  AND ds.payload IS NOT NULL",
            (device_id, *claves, device_id)).fetchall():
        if not _de_antes(marca, tipo, fila[0]):
            continue
        try:
            suyo = json.loads(suyo)
            junto = fusion.fusionar(item_key, None, json.loads(mio), suyo)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[Fusion] {item_key} de antes, sin juntar: {e}")
            continue
        if fusion.igual(junto, suyo):
            continue
        conn.execute(
            "UPDATE sync_items SET payload = ?, hash = ?, fusion = 1, "
            "updated_at = ? WHERE key = ? AND hash = ?",
            (json.dumps(junto, default=str), _payload_hash(junto), _now_iso(),
             key, su_hash))
        logger.info(f"[Fusion] {item_key}: rescatado lo que un móvil pisó")
    conn.commit()


_TIPO_DEL_BLOQUE = {
    "all_favorites": "favorite",
    "all_sessions": "session",
    "all_folders": "folder",
    "all_collections": "collection",
    "all_overrides": "override",
    "all_cues": "cue",
}


# ── PULL ─────────────────────────────────────────────────────

@sync_router.get("/pull/{device_id}")
def sync_pull(
    request: Request,
    device_id: str,
    since: Optional[str] = None,
    full: bool = False,
    types: Optional[str] = None,
    limit: int = 0,   # 0 = sin paginación (compat con clientes viejos)
    offset: int = 0,  # solo se usa cuando limit > 0
    confirmar: bool = False,
):
    """Descarga items cuyo hash sea DIFERENTE al que este dispositivo conoce.

    Multi-tenant: solo devuelve items del MISMO usuario.
    Filtra por user_id (no por device_id como antes).

    full=true → IGNORA device_seen Y la exclusión por `last_device_id`, y
    reenvía TODO lo del usuario, incluido lo que subió este mismo dispositivo
    (sin eso, un PC que se formatea recibe 0: es él quien había subido casi
    todo). Necesario
    cuando un cliente se quedó a medias aplicando un pull anterior (p.ej. la
    app se congeló/cerró tras recibir la respuesta pero antes de persistir):
    el servidor ya había marcado esos items como "vistos", así que un pull
    normal los saltaría para siempre. El cliente pide full=true para reparar.

    types=folder,collection,... → limita el pull a esos data_types. El cliente
    móvil lo usa con full=true para reparar SOLO la estructura (carpetas/
    colecciones), sin re-bajar los miles de items per-track de análisis que ya
    tiene en caché (re-bajarlos sería un OOM inútil en móvil).

    limit/offset → paginación para installs frescos con bibliotecas grandes.
    El cliente móvil descarga 200 items a la vez y aplica cada página antes
    de pedir la siguiente. Así el pico de RAM es ~200 items en vez de ~5000.
    has_more=true en la respuesta indica que quedan páginas por descargar.

    confirmar=true (desde el 2026-12-25) → lo que sale NO se da por visto:
    el aparato lo dice después, con `POST /sync/recibido`, cuando ya lo ha
    aplicado. Sin eso, una descarga que se corta (30 s de espera, una
    biblioteca grande) se perdía para siempre: el servidor la daba por
    entregada y no volvía a mandarla.
    """
    user_id = _require_user_id(_get_conn(), device_id)
    type_list = (
        [t.strip() for t in types.split(",") if t.strip()] if types else None
    )
    # La respuesta sale ya montada y comprimida de este hilo: Render corre UN
    # proceso de uvicorn, y hasta el 2026-12-25 el JSON lo hacía FastAPI en el
    # bucle: la descarga de 5.000 temas paraba a todo el mundo dos segundos.
    cuerpo, cabeceras = _pull_en_json(
        device_id, user_id, full, type_list, limit, offset,
        confirmar, "gzip" in request.headers.get("accept-encoding", ""))
    return Response(cuerpo, media_type="application/json", headers=cabeceras)


def _pull_en_json(*args) -> tuple:
    """(cuerpo, cabeceras) de `/sync/pull`. El payload de cada elemento va tal
    como está guardado, que ya es JSON: no se lee para volver a escribirlo.

    Comprimido son unas SIETE veces menos bytes (17 MB → 2,5 con 5.000 temas),
    y la app deja la descarga a los 30 s. Todas las versiones lo entienden: el
    HttpClient de Dart pide gzip y lo deshace solo."""
    *args, acepta_gzip = args
    r = _pull_de(*args)
    cambios = ",".join(
        json.dumps(c)[:-1] + ', "payload": ' + payload + "}"
        for c, payload in r.pop("changes"))
    cuerpo = (json.dumps(r)[:-1] + ', "changes": [' + cambios + "]}").encode()
    if not acepta_gzip or len(cuerpo) < 1024:
        return cuerpo, {"Vary": "Accept-Encoding"}
    return gzip.compress(cuerpo, 5), {"Content-Encoding": "gzip",
                                      "Vary": "Accept-Encoding"}


def _conexion_para_un_hilo() -> sqlite3.Connection:
    """Una conexión de sync.db para un trabajo largo, que se cierra al acabar
    (y con ella lo que haya leído a memoria). Si la del módulo no está en un
    fichero (una BD en memoria), se usa esa."""
    principal = _get_conn()
    ruta = ""
    try:
        for _, nombre, fichero in principal.execute("PRAGMA database_list"):
            if nombre == "main":
                ruta = fichero or ""
    except sqlite3.Error:
        ruta = ""
    if not ruta:
        return principal
    c = sqlite3.connect(ruta, timeout=30.0)
    c.execute("PRAGMA busy_timeout=30000")
    return c


def _pull_de(device_id: str, user_id: str, full: bool,
             type_list: Optional[List[str]], limit: int, offset: int,
             confirmar: bool = False) -> dict:
    """El cuerpo de `/sync/pull`. Hasta el 2026-11-13 leía TODAS las filas de
    la cuenta con su payload, hacía `json.loads` de todas y solo entonces
    recortaba la página: el primer pull de un móvil con 10.000 elementos eran
    50 páginas que releían la cuenta entera (6,9 s medidos, creciendo con el
    cuadrado). Hoy la página la recorta SQLite y solo se decodifica lo que
    sale. Lo atan `test_sync_pagination.py` y `test_el_pull_pagina_en_sql.py`."""
    conn = _conexion_para_un_hilo()
    propia = conn is not _get_conn()
    try:
        _rescatar_lo_pisado(conn, device_id, user_id)
        # Con `limit` y sin `full`, pedir la página siguiente es lo normal.
        se_vigila = not (full or confirmar or limit)
        if se_vigila:
            _pide_otra_sin_haber_subido(conn, device_id)
        r = _pull_con(conn, device_id, user_id, full, type_list,
                      limit, offset, confirmar)
        if se_vigila and r["changes"]:
            conn.execute("UPDATE user_devices "
                         "SET sin_respuesta = sin_respuesta + 1 "
                         "WHERE device_id = ?", (device_id,))
            conn.commit()
        return r
    finally:
        if propia:
            conn.close()


def _pull_con(conn, device_id, user_id, full, type_list, limit, offset,
              confirmar):
    # Orden por rowid: paginación estable (rowid no cambia para las filas que
    # ya existen; las nuevas van al final).
    #
    # El filtro `last_device_id != ?` evita el eco en un pull normal. Con
    # full=true hay que QUITARLO: lo pide un aparato que perdió sus datos, y
    # el PC —que subió casi todo— recibiría CERO (un Mac formateado pidió
    # full=true sobre 5.000 temas y recibió 0). Y se devuelve
    # `last_device_id` para que el cliente reconozca su propio eco y no lo
    # aplique encima de datos más nuevos (`_esEcoPropioSobreDatos`): los
    # bloques de organización se aplican por SUSTITUCIÓN completa. Ese filtro
    # NO se puede hacer aquí.
    #
    # Sin full, lo que este aparato ya conoce con ese mismo hash
    # (`device_seen`) no sale: lo filtra el JOIN, no Python.
    #
    # Un bloque que juntó el servidor (`fusion = 1`) no es el eco de nadie:
    # sale también para el aparato que lo subió, y SIN `last_device_id`, para
    # que el cliente no lo tome por su propio eco y lo tire.
    sql = (
        "SELECT si.key, si.data_type, si.item_key, si.payload, si.deleted, "
        "       si.updated_at, si.device_type, si.hash, "
        "       CASE WHEN si.fusion = 1 THEN NULL ELSE si.last_device_id END "
        "FROM sync_items si "
    )
    params: list = []
    if not full:
        sql += ("LEFT JOIN device_seen ds ON ds.device_id = ? "
                "AND ds.item_key = si.key ")
        params.append(device_id)
    sql += "WHERE si.user_id = ?"
    params.append(user_id)
    if not full:
        sql += (" AND (si.last_device_id != ? OR si.fusion = 1) "
                f"AND ds.hash IS NOT si.hash AND {_NO_LO_QUITO}")
        params.append(device_id)
    if type_list:
        placeholders = ",".join("?" for _ in type_list)
        sql += f" AND si.data_type IN ({placeholders})"
        params.extend(type_list)
    sql += " ORDER BY si.rowid"

    # Paginación. Los dos modos usan cursores DISTINTOS y mezclarlos pierde
    # items en silencio (SYNC-01 de la auditoría 2026-08-09):
    #   full=true  -> la lista es estable entre páginas y `offset` ES el cursor.
    #   full=false -> `device_seen` YA es el cursor (cada página entregada se
    #                 marca como vista); honrar además el `offset` saltaba
    #                 `limit` items por página (5.000 paginados de 200 en 200
    #                 entregaban 2.600). Aquí el offset se IGNORA.
    #   confirmar=true -> lo que ve este aparato avanza cuando lo confirma, no
    #                 al servirlo: `offset` son los que ha dejado sin
    #                 confirmar a propósito, que siguen los primeros.
    # Se pide una fila de más para saber si quedan (`has_more`).
    effective_offset = offset if (full or confirmar) else 0
    if limit > 0:
        sql += " LIMIT ? OFFSET ?"
        params.extend([limit + 1, max(0, effective_offset)])
    rows = conn.execute(sql, params).fetchall()
    has_more = False
    if limit > 0 and len(rows) > limit:
        has_more = True
        rows = rows[:limit]

    changes = []
    for (key, data_type, item_key, payload_json, deleted, updated_at,
         device_type, item_hash, last_device_id) in rows:
        changes.append(({
            "data_type":   data_type,
            "item_key":    item_key,
            "deleted":     bool(deleted),
            "updated_at":  updated_at,
            "device_type": device_type,
            "last_device_id": last_device_id,
            "clave":       key,
            "hash":        item_hash,
        }, payload_json))

    # Un cliente que no confirma (hasta la 2.11.0): se le da por entregado.
    if not confirmar:
        for r in rows:
            _apuntar_servido(conn, device_id, r[0], r[7],
                             r[3] if _con_copia(r[1], r[2]) else None)
        conn.commit()
    elif bloques := [(device_id, r[0], r[7], r[3]) for r in rows
                     if _TIPO_DEL_BLOQUE.get(r[2]) == r[1] and not r[4]]:
        conn.executemany("INSERT OR REPLACE INTO bloques_servidos "
                         "(device_id, item_key, hash, payload) "
                         "VALUES (?, ?, ?, ?)", bloques)
        conn.commit()

    return {
        "changes":   changes,
        "total":     len(changes),
        "has_more":  has_more,
        "por_confirmar": confirmar,
        # Este servidor junta los bloques de dos aparatos: lo que baja ya trae
        # lo que este subió, venga de quien venga.
        "junta":     True,
        "alerts":    [],
        "timestamp": _now_iso(),
        "user_id":   user_id,
    }


class Visto(BaseModel):
    clave: str
    hash: str


class Recibido(BaseModel):
    device_id: str
    vistos: List[Visto] = Field(default_factory=list, max_length=5000)
    # «No quiero nada de lo que me espera» (rechazar los cambios del móvil
    # desde el escritorio): los temas pendientes se dan por vistos sin
    # aplicarse. Los bloques los resuelve su push con `sustituye`.
    rechaza_los_temas: bool = False


@sync_router.post("/recibido")
def sync_recibido(req: Recibido):
    """Un aparato confirma lo que ha aplicado de `/sync/pull?confirmar=true`.
    Desde aquí es su versión: la base de su próxima fusión, y lo que no se le
    vuelve a mandar."""
    return _recibido_de(req, _require_user_id(_get_conn(), req.device_id))


def _lo_servido(conn: sqlite3.Connection, device_id: str,
                v: Visto) -> Optional[str]:
    """La copia del bloque que [device_id] confirma, que deja de guardarse
    aparte."""
    clave = (device_id, v.clave, v.hash)
    donde = "WHERE device_id = ? AND item_key = ? AND hash = ?"
    fila = conn.execute(
        f"SELECT payload FROM bloques_servidos {donde}", clave).fetchone()
    conn.execute(f"DELETE FROM bloques_servidos {donde}", clave)
    return fila[0] if fila else None


def _recibido_de(req: Recibido, user_id: str) -> dict:
    conn = _conexion_para_un_hilo()
    propia = conn is not _get_conn()
    try:
        apuntados = 0
        for i in range(0, len(req.vistos), _PUSH_POR_TANDA):
            conn.execute("BEGIN IMMEDIATE")
            for v in req.vistos[i:i + _PUSH_POR_TANDA]:
                fila = conn.execute(
                    "SELECT hash, payload, data_type, item_key FROM sync_items "
                    "WHERE key = ? AND user_id = ?",
                    (v.clave, user_id)).fetchone()
                if fila is None:
                    continue
                copia = None
                if _con_copia(fila[2], fila[3]):
                    # La base es lo que se le mandó, no lo que haya ahora: la
                    # confirmación puede llegar mucho después (se cortó, y la
                    # app la repite) con el bloque cambiado por otro aparato.
                    copia = _lo_servido(conn, req.device_id, v)
                    if copia is None and fila[0] == v.hash:
                        copia = fila[1]
                    if copia is None:
                        # No se sabe qué es. Su base sigue siendo la de antes,
                        # pero lo que tiene ya no es aquello.
                        conn.execute(
                            "UPDATE device_seen SET hash = ? "
                            "WHERE device_id = ? AND item_key = ?",
                            (v.hash, req.device_id, v.clave))
                        continue
                _apuntar_seen(conn, req.device_id, v.clave, v.hash, copia)
                apuntados += 1
            conn.commit()
        if req.rechaza_los_temas:
            apuntados += conn.execute(
                "INSERT INTO device_seen (device_id, item_key, hash) "
                f"SELECT ?, si.key, si.hash {_LO_QUE_LE_ESPERA} "
                f"AND {_POR_TEMA} "
                "ON CONFLICT(device_id, item_key) "
                "DO UPDATE SET hash = excluded.hash",
                (req.device_id, req.device_id, user_id,
                 req.device_id)).rowcount
            conn.commit()
        return {"apuntados": apuntados}
    except BaseException:
        conn.rollback()
        raise
    finally:
        if propia:
            conn.close()


# ── PENDING ──────────────────────────────────────────────────

@sync_router.get("/pending/{device_id}")
def sync_pending(device_id: str, since: Optional[str] = None):
    """Desglose detallado: añadidos, eliminados, modificados por tipo.

    Multi-tenant: solo cuenta items del MISMO usuario.

    En un hilo y sin leer los análisis (desde el 2026-12-25): se pide cada vez
    que se abre la app, y traía la biblioteca entera de la cuenta DOS veces
    (la del servidor y la copia de `device_seen`) para decir cuántos temas
    habían cambiado, con el único proceso de Render parado mientras."""
    return _pendiente_de(device_id, _require_user_id(_get_conn(), device_id))


def _pendiente_de(device_id: str, user_id: str) -> dict:
    conn = _conexion_para_un_hilo()
    propia = conn is not _get_conn()
    try:
        _rescatar_lo_pisado(conn, device_id, user_id)
        return _pendiente_con(conn, device_id, user_id)
    finally:
        if propia:
            conn.close()


# Lo que le espera a un aparato: lo de su cuenta que escribió otro, o que juntó
# el servidor, y que no ha visto con ese contenido. El MISMO criterio que
# `/sync/pull` sin `full`.
_LO_QUE_LE_ESPERA = f"""
    FROM sync_items si
    LEFT JOIN device_seen ds ON ds.device_id = ? AND ds.item_key = si.key
    WHERE si.user_id = ?
      AND (si.last_device_id != ? OR si.fusion = 1)
      AND ds.hash IS NOT si.hash AND {_NO_LO_QUITO}"""

# Un análisis por tema; el blob `all_analysis` es de antes de la 2.9.3.
_POR_TEMA = "si.data_type = 'analysis' AND si.item_key != 'all_analysis'"


def _pendiente_con(conn: sqlite3.Connection, device_id: str,
                   user_id: str) -> dict:
    quien = (device_id, user_id, device_id)
    detail: dict[str, int] = {}

    def sumar(cambios: Dict[str, int]) -> None:
        for clave, n in cambios.items():
            if n > 0:
                detail[clave] = detail.get(clave, 0) + n

    # Los análisis por tema, contados en SQL. Uno borrado que este aparato
    # nunca tuvo no es una novedad para él.
    for borrado, lo_tenia, n in conn.execute(
            "SELECT si.deleted, ds.hash IS NOT NULL, COUNT(*) "
            f"{_LO_QUE_LE_ESPERA} AND {_POR_TEMA} GROUP BY 1, 2", quien):
        if borrado:
            sumar({"analysis_removed": n} if lo_tenia else {})
        else:
            sumar({"analysis_modified" if lo_tenia else "analysis_initial": n})

    # Los bloques, con su diferencia de verdad: son como mucho seis, y la copia
    # de `device_seen` dice qué tenía este aparato.
    for data_type, remoto, mio in conn.execute(
            "SELECT si.data_type, si.payload, ds.payload "
            f"{_LO_QUE_LE_ESPERA} AND NOT ({_POR_TEMA})", quien):
        try:
            remoto = json.loads(remoto)
        except (json.JSONDecodeError, TypeError):
            continue
        mi_payload = None
        try:
            mi_payload = json.loads(mio) if mio else None
        except (json.JSONDecodeError, TypeError):
            pass
        sumar(_compute_detail(data_type, mi_payload, remoto,
                              is_initial=mi_payload is None))

    total = sum(detail.values())
    return {
        "total":       total,
        "summary":     detail,
        "has_pending": total > 0,
        # Lo que la app mira antes de sincronizar: con un servidor que junta,
        # sube primero sus bloques; con uno de antes, baja primero, porque allí
        # subir es sustituir lo de los demás.
        "junta":       True,
        # Quién hay en la cuenta. La lista solo salía al registrarse, así que
        # el aparato que DABA el código no se enteraba nunca de que otro se
        # había unido (desde el 2026-12-30).
        "linked_devices": _get_all_devices_for_user(conn, user_id),
        "max_devices":    MAX_DEVICES_PER_USER,
    }


# ── COMPUTE DETAIL ───────────────────────────────────────────

# Dónde lleva cada bloque sus cosas.
_CAMPO_DEL_BLOQUE = {
    "analysis": "tracks",
    "session": "sessions",
    "favorite": "ids",
    "folder": "folders",
    "collection": "collections",
    "override": "overrides",
    "cue": "cues",
}


def _cosas_de(data_type: str, payload) -> Optional[Dict[Any, Any]]:
    """{id: cosa} de un bloque, o None si no tiene la forma que se espera."""
    campo = _CAMPO_DEL_BLOQUE.get(data_type)
    if campo is None or not isinstance(payload, dict):
        return None
    v = payload.get(campo) or []
    if isinstance(v, dict):
        cosas = dict(v)
    elif isinstance(v, list):
        cosas = {(x.get("id") or x.get("name") or i)
                 if isinstance(x, dict) else x: x for i, x in enumerate(v)}
    else:
        return None
    if data_type == "folder":
        # Mover un tema de carpeta también es cambiarla.
        temas: Dict[Any, List] = {}
        for tema, carpetas in (payload.get("track_folders") or {}).items():
            for c in carpetas or []:
                temas.setdefault(c, []).append(tema)
        cosas = {k: [c, sorted(temas.get(k, []))] for k, c in cosas.items()}
    return cosas


def _compute_detail(
    data_type: str,
    local_payload,
    remote_payload,
    is_initial: bool = False,
) -> dict[str, int]:
    """Calcula añadidos/eliminados/modificados entre local y remoto.

    Si is_initial=True, el dispositivo nunca subió este tipo, así que no se
    puede hacer un diff de verdad: va como `_initial`, para que el diálogo de
    la app diga «Sincronización inicial» en vez de «X añadidos».
    """
    if remote_payload is None:
        return {}
    remotas = _cosas_de(data_type, remote_payload)
    if is_initial:
        n = 1 if remotas is None else len(remotas)
        return {f"{data_type}_initial": n} if n else {}
    mias = _cosas_de(data_type, local_payload)
    if remotas is None or mias is None:
        return {f"{data_type}_modified": 1}
    cuentas = {
        "added": len(remotas.keys() - mias.keys()),
        "removed": len(mias.keys() - remotas.keys()),
        "modified": sum(
            1 for k in remotas.keys() & mias.keys()
            if remotas[k] != mias[k]
            and _payload_hash(remotas[k]) != _payload_hash(mias[k])),
    }
    return {f"{data_type}_{que}": n for que, n in cuentas.items() if n}


# ── STATUS ───────────────────────────────────────────────────

@sync_router.get("/status")
def sync_status(request: Request):
    """Totales de sync.db. SOLO para el administrador (desde el 2026-11-12):
    hasta ese día bastaba la firma del sync —el secreto va dentro de la app y
    se saca del binario— y devolvía el id de cada aparato de TODOS los
    usuarios, que es lo que pide `/sync/pull/{device_id}` para leer una
    biblioteca (a un aparato que aún no manda su token no se le exige). Ni la
    app ni los scripts lo llamaban. Y cuenta en SQL: antes traía a memoria
    una fila por cada item de la tabla."""
    _verify_admin(request)
    conn = _get_conn()
    by_type = {
        dt: n for dt, n in conn.execute(
            "SELECT data_type, COUNT(*) FROM sync_items GROUP BY data_type")
    }
    devices = [d for (d,) in conn.execute(
        "SELECT DISTINCT last_device_id FROM sync_items")]
    device_seen_counts = {
        row[0]: row[1]
        for row in conn.execute(
            "SELECT device_id, COUNT(*) FROM device_seen GROUP BY device_id"
        ).fetchall()
    }
    total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    total_registered_devices = conn.execute("SELECT COUNT(*) FROM user_devices").fetchone()[0]
    return {
        "total_items":    sum(by_type.values()),
        "by_type":        by_type,
        "devices":        devices,
        "device_seen":    device_seen_counts,
        "total_users":    total_users,
        "total_registered_devices": total_registered_devices,
        "version":        "6.0",
    }


# ── PUBLISH ───────────────────────────────────────────────────


class PublishLibraryRequest(BaseModel):
    device_id: str
    device_type: str = "unknown"
    track_ids: List[str]
    apply: bool = False


@sync_router.post("/publish")
def sync_publish(req: PublishLibraryRequest):
    """El escritorio declara su biblioteca COMPLETA; lo que no esté, se borra.

    Por qué hace falta un endpoint aparte del push: el push manda CAMBIOS
    ("añade esto", "borra aquello"), así que la nube solo se entera de un
    borrado si alguien se lo dice track a track. Cuando el usuario llega a su
    estado limpio por otro camino —formateo, reinstalación, disco nuevo— no hay
    nada que decir: el servidor conserva los miles de tracks viejos y los sigue
    sirviendo a los demás dispositivos. Este endpoint es la frase que faltaba:
    "mi biblioteca es exactamente esta".

    Dos fases a propósito. Con `apply=false` solo CUENTA lo que se perdería y
    no toca nada, para que el cliente pueda enseñar "esto marcará N tracks como
    borrados" ANTES de que el usuario decida. Es la operación más destructiva
    de la app: no puede ejecutarse sin que se vea antes el daño.

    Solo escritorio. Misma regla que el resto de borrados propagados: el móvil
    es el aparato que se reinstala y se queda sin espacio, y no puede imponerle
    su estado al resto.

    NO toca `all_analysis` (el blob de clientes < v2.9.3): ese item es la
    biblioteca entera en una sola fila, y darlo por borrado dejaría a un cliente
    legacy sin nada. Se ignora en la comparación.
    """
    # `is_desktop_platform`, NO una lista a mano. La lista literal que habia
    # aqui —("windows","macos","linux")— empezo a devolver 403 a TODOS los Mac
    # en cuanto `Analyzer#109` afino `platformHeader` a `macos-dmg`/`macos-mas`:
    # el cliente mandaba el valor nuevo y el guard solo conocia el viejo.
    # Publicar, la feature estrella de la 2.9.10, no funcionaba en ningun Mac.
    if not is_desktop_platform(req.device_type):
        raise HTTPException(
            status_code=403,
            detail=(
                "Publish requires a desktop device "
                f"(got {req.device_type!r})"
            ),
        )

    user_id = _require_user_id(_get_conn(), req.device_id)
    # En un hilo desde el 2026-12-25: con apply, cada tema que sobraba recorría
    # `device_seen` ENTERA (se borraba por `item_key`, que no tiene índice), y
    # Render no atendía a nadie mientras.
    return _publicar_de(req, user_id)


def _publicar_de(req: PublishLibraryRequest, user_id: str) -> dict:
    conn = _conexion_para_un_hilo()
    propia = conn is not _get_conn()
    try:
        return _publicar_con(conn, req, user_id)
    except BaseException:
        conn.rollback()
        raise
    finally:
        if propia:
            conn.close()


def _publicar_con(conn: sqlite3.Connection, req: PublishLibraryRequest,
                  user_id: str) -> dict:
    declarados = set(req.track_ids)

    # Candidatos: los análisis vivos de ESTE usuario. Los colectivos no entran
    # (no son suyos) y `all_analysis` tampoco (ver docstring).
    sobrantes = [
        (key, item_key) for key, item_key in conn.execute(
            "SELECT key, item_key FROM sync_items "
            " WHERE user_id = ? AND data_type = 'analysis' AND deleted = 0 "
            "   AND item_key != 'all_analysis'", (user_id,))
        if item_key not in declarados]

    if not req.apply:
        return {
            "would_delete": len(sobrantes),
            "declared": len(declarados),
            "sample": [t for _, t in sobrantes[:20]],
            "applied": False,
        }

    now = _now_iso()
    vacio, su_hash = json.dumps({}), _payload_hash({})
    for i in range(0, len(sobrantes), _PUSH_POR_TANDA):
        conn.execute("BEGIN IMMEDIATE")
        # Borrado y sellado con el aparato que publica, para que el filtro del
        # eco se lo entregue a TODOS los demás. Su `device_seen` se queda como
        # está: el hash ya no coincide (así les llega), y es lo que dice que
        # ese tema lo tenían (`/sync/pending`) y que no lo resuciten.
        conn.executemany(
            "UPDATE sync_items "
            "   SET deleted = 1, payload = ?, updated_at = ?, "
            "       last_device_id = ?, device_type = ?, hash = ? "
            " WHERE key = ?",
            [(vacio, now, req.device_id, req.device_type, su_hash, key)
             for key, _ in sobrantes[i:i + _PUSH_POR_TANDA]])
        conn.commit()

    # Y su organización, tal cual: publicar es «la buena es ESTA». La app sube
    # los seis bloques justo antes, y ese push los JUNTA con los de los demás.
    conn.execute("BEGIN IMMEDIATE")
    organizacion = 0
    for bloque, tipo in _TIPO_DEL_BLOQUE.items():
        key = f"{user_id}|{tipo}|{bloque}"
        lo_suyo = conn.execute(
            "SELECT payload, hash FROM device_seen WHERE device_id = ? "
            "AND item_key = ? AND payload IS NOT NULL AND antes IS NULL",
            (req.device_id, key)).fetchone()
        hay = conn.execute("SELECT hash, deleted FROM sync_items "
                           "WHERE key = ?", (key,)).fetchone()
        if lo_suyo is None or hay == (lo_suyo[1], 0):
            continue
        conn.execute(_UPSERT_ITEM, (
            key, tipo, bloque, lo_suyo[0], 0, now, req.device_id,
            req.device_type, lo_suyo[1], user_id, 2))
        organizacion += 1
    conn.commit()
    return {
        "would_delete": len(sobrantes),
        "declared": len(declarados),
        "applied": True,
        "organizacion": organizacion,
        "timestamp": now,
    }


# ── CLEAR ─────────────────────────────────────────────────────

@sync_router.delete("/clear")
@en_su_hilo
def sync_clear(request: Request, device_id: Optional[str] = None):
    """Vaciar sync.db, entera o lo de un aparato. SOLO admin, en los dos casos.

    Hasta el 2026-11-12 (auditoría, S1) el borrado de UN aparato no pedía la
    clave de admin: «still protected by sync HMAC auth», decía el comentario.
    Pero la firma de la app sale del binario, y el `device_id` viajaba por la
    QUERY, que es justo donde `_device_id_from_request` no mira (solo ruta y
    cuerpo): no se pedía el `X-Device-Token` ni a un aparato con el token ya
    exigido. Reproducido: `pull` sin token → 401, `clear?device_id=` sin token
    → 200 y sus filas borradas de verdad, sin lápida.

    Ningún cliente ha llamado nunca a esta ruta. El borrado que pide un
    usuario es `POST /sync/borrar-mis-datos`, con su token y con lápidas. Esto
    se queda como herramienta de mantenimiento del owner.
    """
    admin_key = request.headers.get("X-Admin-Key", "")

    # Constant-time comparison to prevent timing attacks on the admin key.
    admin_ok = mismo_secreto(admin_key, ADMIN_TOKEN)
    if not admin_ok:
        raise HTTPException(
            status_code=403,
            detail="Requires valid X-Admin-Key header."
        )

    conn = _get_conn()

    if device_id:
        conn.execute("DELETE FROM sync_items WHERE last_device_id = ?", (device_id,))
        conn.execute("DELETE FROM device_seen WHERE device_id = ?", (device_id,))
        conn.execute("DELETE FROM bloques_servidos WHERE device_id = ?",
                     (device_id,))
        conn.commit()
        return {"cleared": True, "scope": f"device:{device_id}"}

    conn.execute("DELETE FROM sync_items")
    conn.execute("DELETE FROM device_seen")
    conn.execute("DELETE FROM bloques_servidos")
    conn.commit()
    return {"cleared": True, "scope": "all"}


# ── DETECTED TRACKS (Shazam sync) ────────────────────────────

class DetectedTrackSync(BaseModel):
    device_id: str
    artist: str
    title: str
    payload: Any
    detected_at: str


# ── BORRAR MIS DATOS DE LA NUBE (2026-11-12) ────────────────
#
# La política de privacidad decía que «Borrar todo» de Ajustes borraba también
# lo del servidor, y no era verdad: ese borrado es solo del aparato (decisión
# del 2026-07-14) y no había ninguna forma de borrar del servidor la biblioteca
# de un usuario, tampoco desde el panel. Desde aquí, el usuario lo hace solo:
# Ajustes → Zona peligrosa → «Borrar mis datos de la nube».
#
# Se borra la CUENTA entera, todos sus aparatos: la biblioteca sincronizada,
# las detecciones y los sets (sync.db), y lo que esos aparatos aportaron a la
# memoria colectiva (analysis.db, `al_borrar_aparatos`, que pone main.py). Lo
# que NO es de nadie se queda: el análisis de cada tema, su preescucha y su
# portada son de la canción, por huella, sin aparato.
#
# Una tabla NUEVA de sync.db con `device_id`, `last_device_id` o `user_id` va
# en `_borrar_la_cuenta` (lo exige test_borrar_mis_datos_de_la_nube.py), como
# va en `_assign_orphan_data` y `_migrate_abandoned_account`.

# Lo de analysis.db (lo aportado a la memoria colectiva): lo cablea main.py a
# `AnalysisDB.borrar_lo_de_los_aparatos`. Sin él, solo se borra lo de sync.db.
al_borrar_aparatos: Optional[Callable[[List[str]], Dict[str, int]]] = None


def _aparato_borrado(device_id: str) -> bool:
    try:
        return _get_conn().execute(
            "SELECT 1 FROM aparatos_borrados WHERE device_id = ?",
            (device_id,)).fetchone() is not None
    except sqlite3.Error:
        return False  # mirar nunca tumba un sync


def aparatos_borrados(dias: Optional[int] = None) -> List[str]:
    """Los aparatos de las cuentas borradas; con [dias], solo los de ese
    tiempo para acá (main.py repasa al arrancar los de los últimos 30 días:
    un aparato de antes puede haber mandado algo de la comunidad con su id
    viejo después del borrado)."""
    # Sin los de una cuenta CADUCADA: su aportación a la memoria colectiva se
    # queda para siempre (`caducar_cuenta`), y main.py la borraría al arrancar.
    conn = _get_conn()
    no_caducada = "solicitud NOT LIKE 'caducada:%'"
    if dias is None:
        filas = conn.execute(
            f"SELECT device_id FROM aparatos_borrados WHERE {no_caducada}")
    else:
        desde = (datetime.now(timezone.utc) - timedelta(days=dias)).isoformat()
        filas = conn.execute(
            f"SELECT device_id FROM aparatos_borrados WHERE borrado_at >= ? "
            f"AND {no_caducada}", (desde,))
    return [f[0] for f in filas]


def resumen_de_borrados(dias: int = 30) -> Dict[str, int]:
    """Para el panel: cuántas cuentas pidieron borrar sus datos (una petición
    es una cuenta) y con cuántos aparatos, en [dias] y en total."""
    conn = _get_conn()
    desde = (datetime.now(timezone.utc) - timedelta(days=dias)).isoformat()
    pedidas = "solicitud NOT LIKE 'caducada:%'"
    cuentas, aparatos = conn.execute(
        "SELECT COUNT(DISTINCT solicitud), COUNT(*) FROM aparatos_borrados "
        f"WHERE borrado_at >= ? AND {pedidas}", (desde,)).fetchone()
    total = conn.execute(
        f"SELECT COUNT(DISTINCT solicitud) FROM aparatos_borrados WHERE {pedidas}"
    ).fetchone()[0]
    # Las cuentas caducadas (24 meses sin uso) van aparte: no las pidió nadie.
    caducadas = conn.execute(
        "SELECT COUNT(DISTINCT solicitud) FROM aparatos_borrados "
        "WHERE solicitud LIKE 'caducada:%' AND borrado_at >= ?",
        (desde,)).fetchone()[0]
    return {"cuentas_30d": int(cuentas or 0), "aparatos_30d": int(aparatos or 0),
            "cuentas_total": int(total or 0),
            "caducadas_30d": int(caducadas or 0)}


def _borrar_la_cuenta(user_id: str, aparatos: List[str],
                      solicitud: str) -> Dict[str, int]:
    """Borra de sync.db lo de [user_id] y sus [aparatos], y deja sus lápidas,
    en UNA transacción: o todo o nada. Con su propia conexión, que se cierra
    al acabar."""
    conn = sqlite3.connect(_DB_PATH, timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        marcas = ",".join("?" * len(aparatos))
        ahora = _now_iso()
        n: Dict[str, int] = {}
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO aparatos_borrados "
                "(device_id, borrado_at, solicitud) VALUES (?, ?, ?)",
                [(a, ahora, solicitud) for a in aparatos])
            # Lo de la cuenta; lo colectivo de antes (`__collective__`) que
            # escribieron estos aparatos; y lo suyo sin cuenta, de antes de
            # que existieran las cuentas.
            n["sync_items"] = conn.execute(
                "DELETE FROM sync_items WHERE user_id = ?", (user_id,)).rowcount
            n["sync_items"] += conn.execute(
                f"DELETE FROM sync_items WHERE (user_id = '__collective__' "
                f"OR user_id = '' OR user_id IS NULL) "
                f"AND last_device_id IN ({marcas})", aparatos).rowcount
            n["device_seen"] = conn.execute(
                f"DELETE FROM device_seen WHERE device_id IN ({marcas})",
                aparatos).rowcount
            conn.execute(f"DELETE FROM bloques_servidos "
                         f"WHERE device_id IN ({marcas})", aparatos)
            for tabla in ("detected_tracks_sync", "listen_sets_sync"):
                n[tabla] = conn.execute(
                    f"DELETE FROM {tabla} WHERE user_id = ? "
                    f"OR device_id IN ({marcas})", [user_id, *aparatos]).rowcount
            n["link_codes"] = conn.execute(
                "DELETE FROM link_codes WHERE user_id = ?", (user_id,)).rowcount
            # Las compras de Pro: la tienda las sigue teniendo, y «Restaurar
            # compras» las devuelve a la cuenta nueva (aviso TRANSFER).
            n["pro_compras"] = conn.execute(
                "DELETE FROM pro_compras WHERE user_id = ? OR app_user_id = ?",
                (user_id, user_id)).rowcount
            n["user_devices"] = conn.execute(
                f"DELETE FROM user_devices WHERE user_id = ? "
                f"OR device_id IN ({marcas})", [user_id, *aparatos]).rowcount
            n["users"] = conn.execute(
                "DELETE FROM users WHERE user_id = ?", (user_id,)).rowcount
        return n
    finally:
        conn.close()


class BorrarMisDatos(BaseModel):
    device_id: str
    confirmar: bool = False
    # El otro id con el que la app mandaba las rejillas hasta la 2.11.0, si
    # aún no se han pasado al de hoy (`AnalysisDB.mudar_el_id_de_antes`).
    id_de_antes: Optional[str] = None


def _su_id_de_antes(conn: sqlite3.Connection, viejo: Optional[str]) -> List[str]:
    """[viejo] si es de verdad un id de los de antes y no el de un aparato
    registrado, que se borra con SU token."""
    from database import ES_UN_ID_DE_ANTES
    if not viejo or not ES_UN_ID_DE_ANTES(viejo):
        return []
    return [] if _get_user_id_for_device(conn, viejo) else [viejo]


@sync_router.post("/borrar-mis-datos")
def sync_borrar_mis_datos(b: BorrarMisDatos, request: Request):
    """Borra del servidor los datos de la cuenta de este aparato, a petición
    de su dueño. Exige el `X-Device-Token` del aparato SIEMPRE (aunque aún no
    se le exija para sincronizar): el secreto de la app se saca del binario, y
    con él y un device_id cualquiera podría borrar la cuenta de otro.

    Repetirlo (el cliente no supo si llegó) da 410, que el cliente toma por
    hecho: la lápida ya está."""
    if not b.confirmar:
        raise HTTPException(status_code=400, detail="confirmar=true required")
    conn = _get_conn()
    fila = conn.execute(
        "SELECT user_id, device_token FROM user_devices WHERE device_id = ?",
        (b.device_id,)).fetchone()
    if not fila:
        raise HTTPException(
            status_code=403,
            detail=f"Device '{b.device_id}' not registered. "
                   "Call POST /sync/register first.")
    token = request.headers.get("X-Device-Token", "")
    guardado = fila[1]
    if not mismo_secreto(token, guardado):
        raise HTTPException(status_code=401, detail="Device token required")

    user_id = fila[0]
    aparatos = sorted(set(_get_all_device_ids_for_user(conn, user_id))
                      | {b.device_id})
    solicitud = uuid.uuid4().hex
    sync_n = _borrar_la_cuenta(user_id, aparatos, solicitud)

    memoria: Dict[str, int] = {}
    if al_borrar_aparatos is not None:
        try:
            memoria = al_borrar_aparatos(
                aparatos + _su_id_de_antes(conn, b.id_de_antes)) or {}
        except Exception as e:  # noqa: BLE001 - las lápidas ya están
            # Lo de sync.db y las lápidas ya están: lo que falte de la memoria
            # lo termina la pasada del arranque (main.py), que repasa los
            # aparatos borrados de los últimos 30 días.
            logger.warning(f"[Borrado] la memoria colectiva quedó a medias: {e}")
    logger.info(
        f"[Borrado] cuenta borrada a petición: {len(aparatos)} aparatos, "
        f"sync {sum(sync_n.values())} filas, memoria "
        f"{sum(memoria.values())} filas")
    return {"borrado": True, "aparatos": len(aparatos),
            "sync": sync_n, "memoria": memoria}


@sync_router.post("/detected-track")
@en_su_hilo
def sync_push_detected_track(track: DetectedTrackSync):
    """Sube un track detectado vía Shazam, etiquetado con user_id."""
    if not track.device_id or not track.artist or not track.title:
        return {"status": "error", "message": "device_id, artist y title requeridos"}

    conn = _get_conn()
    user_id = _require_user_id(conn, track.device_id)

    try:
        payload_str = json.dumps(track.payload, ensure_ascii=False)

        conn.execute("""
            INSERT INTO detected_tracks_sync
                (device_id, artist, title, payload, detected_at, user_id)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(device_id, artist, title)
            DO UPDATE SET
                payload = excluded.payload,
                detected_at = excluded.detected_at,
                user_id = excluded.user_id,
                borrado_at = NULL
        """, (
            track.device_id,
            track.artist,
            track.title,
            payload_str,
            track.detected_at,
            user_id,
        ))
        conn.commit()

        logger.info(f"Detected track saved: {track.artist} - {track.title} (user: {user_id[:8]})")
        return {"status": "ok", "user_id": user_id}

    except (sqlite3.Error, json.JSONDecodeError, TypeError) as e:
        logger.error(f"Detected track error: {e}")
        return {"status": "error", "message": "Error interno"}


@sync_router.get("/detected-tracks/{device_id}")
def sync_pull_detected_tracks(
    device_id: str,
    since: Optional[str] = None,
    limit: int = 200,
):
    """
    Descarga tracks detectados SOLO del mismo usuario.
    Útil para ver en el PC lo que escaneaste con el móvil.
    Solo muestra tracks de dispositivos vinculados al mismo user_id.

    `borrados` (desde el 2026-10-01): lo quitado en cualquier aparato de la
    cuenta, con cuándo. El cliente quita lo suyo que sea de ANTES de esa hora:
    sin esto, el pull volvía a bajar lo que el usuario acababa de quitar (el
    escritorio pide el historial al abrir *DETECCIONES*), y lo que se volvió a
    detectar después sí se queda.
    """
    conn = _get_conn()
    user_id = _require_user_id(conn, device_id)
    limit = max(1, min(int(limit), 1000))

    try:
        if since:
            rows = conn.execute("""
                SELECT artist, title, payload, detected_at, device_id
                FROM detected_tracks_sync
                WHERE user_id = ? AND detected_at > ? AND borrado_at IS NULL
                ORDER BY detected_at DESC LIMIT ?
            """, (user_id, since, limit)).fetchall()
        else:
            rows = conn.execute("""
                SELECT artist, title, payload, detected_at, device_id
                FROM detected_tracks_sync
                WHERE user_id = ? AND borrado_at IS NULL
                ORDER BY detected_at DESC LIMIT ?
            """, (user_id, limit)).fetchall()
        borrados = [
            {"artist": a, "title": t, "borrado_at": b}
            for a, t, b in conn.execute("""
                SELECT MIN(artist), MIN(title), MAX(borrado_at)
                FROM detected_tracks_sync
                WHERE user_id = ? AND borrado_at IS NOT NULL
                GROUP BY LOWER(artist), LOWER(title)
                ORDER BY MAX(borrado_at) DESC LIMIT 1000
            """, (user_id,))
        ]

        tracks = []
        for row in rows:
            try:
                payload = json.loads(row[2])
            except (json.JSONDecodeError, TypeError, KeyError):
                payload = {}

            tracks.append({
                "artist": row[0],
                "title": row[1],
                "payload": payload,
                "detected_at": row[3],
                "from_device": row[4][:8] + "...",
            })

        return {
            "tracks": tracks,
            "total": len(tracks),
            "borrados": borrados,
            "server_time": _now_iso(),
            "user_id": user_id,
        }

    except (sqlite3.Error, json.JSONDecodeError, TypeError) as e:
        logger.error(f"Pull detected tracks error: {e}")
        return {"tracks": [], "total": 0, "error": "Error interno"}


class DeteccionBorrada(BaseModel):
    device_id: str
    artist: str = ''
    title: str = ''
    todas: bool = False


@sync_router.post("/detected-track/borrar")
@en_su_hilo
def sync_borrar_deteccion(b: DeteccionBorrada):
    """Quita una deteccion (o todas, `todas=true`) para TODA la cuenta
    (2026-10-01). Se marca con `borrado_at`, no se borra: el pull se lo dice
    a los demas aparatos (`borrados`). Volver a subirla (DESHACER, o volver a
    detectarla) la recupera.

    Hasta ese dia quitar una deteccion solo la quitaba de la lista local, y el
    escritorio la volvia a bajar en cuanto abria *DETECCIONES*: no habia forma
    de quitar una. Con las detecciones guardandose solas, «No es este» la
    quita de aqui."""
    if not b.device_id or (not b.todas and (not b.artist or not b.title)):
        raise HTTPException(400, "device_id y artist+title (o todas) requeridos")
    conn = _get_conn()
    user_id = _require_user_id(conn, b.device_id)
    ahora = _now_iso()
    try:
        if b.todas:
            cur = conn.execute(
                "UPDATE detected_tracks_sync SET borrado_at = ? "
                "WHERE user_id = ? AND borrado_at IS NULL", (ahora, user_id))
        else:
            cur = conn.execute(
                "UPDATE detected_tracks_sync SET borrado_at = ? "
                "WHERE user_id = ? AND LOWER(artist) = LOWER(?) "
                "AND LOWER(title) = LOWER(?)",
                (ahora, user_id, b.artist.strip(), b.title.strip()))
        conn.commit()
        return {"status": "ok", "borradas": cur.rowcount, "borrado_at": ahora}
    except sqlite3.Error as e:
        logger.error(f"Borrar deteccion error: {e}")
        return {"status": "error", "borradas": 0, "message": "Error interno"}


@sync_router.delete("/detected-tracks/{device_id}")
@en_su_hilo
def sync_clear_detected_tracks(device_id: str):
    """
    Borra TODOS los detected tracks del usuario asociado a este device_id.
    Multi-tenant: afecta a todos los devices vinculados al mismo user_id.

    Lo invoca el cliente desde "BORRADO TOTAL" en Settings: sin esto, al
    re-abrir el History tab el pullFromCloud() repuebla el historial desde
    el backend porque los registros sobreviven al wipe local.

    Devuelve cuántas filas se borraron para feedback del cliente.
    """
    conn = _get_conn()
    user_id = _require_user_id(conn, device_id)

    try:
        cur = conn.execute(
            "DELETE FROM detected_tracks_sync WHERE user_id = ?",
            (user_id,),
        )
        deleted = cur.rowcount
        conn.commit()
        logger.info(
            f"Cleared {deleted} detected tracks for user_id={user_id[:8]}..."
        )
        return {
            "status": "ok",
            "deleted": deleted,
            "user_id": user_id,
            "server_time": _now_iso(),
        }
    except sqlite3.Error as e:
        logger.error(f"Clear detected tracks error: {e}")
        return {"status": "error", "deleted": 0, "message": "Error interno"}


# ── Sets del modo set de Escuchar (2026-09-30) ──────────────────────────

class ListenSetSync(BaseModel):
    device_id: str
    set_id: str
    nombre: str = ''
    empezado_en: str
    payload: Any


_MAX_SET_BYTES = 256 * 1024
"""Un set de 6 h con un tema cada 3 min son ~120 temas, ~40 KB de JSON."""


@sync_router.post("/listen-set")
@en_su_hilo
def sync_push_listen_set(s: ListenSetSync):
    """Sube (o sustituye) un set grabado con el modo set: nombre, hora de
    inicio y el tracklist con horas en `payload`. Por cuenta, como las
    detecciones: lo ve el escritorio del mismo usuario."""
    if not s.device_id or not s.set_id or not s.empezado_en:
        return {"status": "error",
                "message": "device_id, set_id y empezado_en requeridos"}
    payload_str = json.dumps(s.payload, ensure_ascii=False)
    if len(payload_str.encode('utf-8')) > _MAX_SET_BYTES:
        return {"status": "error", "message": "set demasiado grande"}
    conn = _get_conn()
    user_id = _require_user_id(conn, s.device_id)
    try:
        conn.execute("""
            INSERT INTO listen_sets_sync
                (device_id, set_id, nombre, empezado_en, payload,
                 actualizado_en, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(device_id, set_id) DO UPDATE SET
                nombre = excluded.nombre,
                empezado_en = excluded.empezado_en,
                payload = excluded.payload,
                actualizado_en = excluded.actualizado_en,
                user_id = excluded.user_id
        """, (s.device_id, s.set_id[:100], (s.nombre or '')[:200],
              s.empezado_en[:40], payload_str, _now_iso(), user_id))
        conn.commit()
        logger.info(f"Set guardado: {s.set_id[:12]} (user: {user_id[:8]})")
        return {"status": "ok", "user_id": user_id}
    except (sqlite3.Error, TypeError) as e:
        logger.error(f"Set error: {e}")
        return {"status": "error", "message": "Error interno"}


@sync_router.get("/listen-sets/{device_id}")
def sync_pull_listen_sets(device_id: str, limit: int = 50):
    """Los sets de la cuenta (de todos sus aparatos), el más nuevo primero."""
    conn = _get_conn()
    user_id = _require_user_id(conn, device_id)
    limit = max(1, min(int(limit), 200))
    try:
        rows = conn.execute("""
            SELECT set_id, nombre, empezado_en, payload, device_id
            FROM listen_sets_sync
            WHERE user_id = ?
            ORDER BY empezado_en DESC LIMIT ?
        """, (user_id, limit)).fetchall()
        sets = []
        for set_id, nombre, empezado_en, payload, dev in rows:
            try:
                p = json.loads(payload)
            except (json.JSONDecodeError, TypeError):
                p = {}
            sets.append({"set_id": set_id, "nombre": nombre,
                         "empezado_en": empezado_en, "payload": p,
                         "from_device": (dev or '')[:8] + "..."})
        return {"sets": sets, "total": len(sets), "server_time": _now_iso()}
    except sqlite3.Error as e:
        logger.error(f"Pull sets error: {e}")
        return {"sets": [], "total": 0, "error": "Error interno"}


@sync_router.delete("/listen-set/{device_id}/{set_id}")
@en_su_hilo
def sync_delete_listen_set(device_id: str, set_id: str):
    """Borra un set de la cuenta (lo haya subido el aparato que sea)."""
    conn = _get_conn()
    user_id = _require_user_id(conn, device_id)
    try:
        cur = conn.execute(
            "DELETE FROM listen_sets_sync WHERE user_id = ? AND set_id = ?",
            (user_id, set_id))
        conn.commit()
        return {"status": "ok", "deleted": cur.rowcount}
    except sqlite3.Error as e:
        logger.error(f"Delete set error: {e}")
        return {"status": "error", "deleted": 0, "message": "Error interno"}


# ════════════════════════════════════════════════════════════════
# ADMIN ENDPOINTS — Vista de red para el administrador
# ════════════════════════════════════════════════════════════════
# Protegidos por ADMIN_TOKEN (header Authorization: Bearer <token>)
# Proporcionan acceso a TODOS los datos de TODOS los usuarios.

def _verify_admin(request: Request):
    """Verifica ADMIN_TOKEN para endpoints admin de sync."""
    if not ADMIN_TOKEN:
        if os.getenv('RENDER') or os.getenv('RAILWAY_ENVIRONMENT'):
            raise HTTPException(status_code=500, detail="ADMIN_TOKEN required in production")
        return
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(401, "Admin token required")
    # Constant-time comparison to prevent timing attacks.
    if not mismo_secreto(auth[7:], ADMIN_TOKEN):
        raise HTTPException(401, "Admin token required")


admin_sync_router = APIRouter(
    prefix="/sync/admin",
    tags=["sync-admin"],
    dependencies=[Depends(_verify_sync_auth), Depends(_verify_admin)],
)


@admin_sync_router.get("/users")
def admin_list_users():
    """Lista todos los usuarios registrados con sus dispositivos y estadísticas."""
    conn = _get_conn()

    users = conn.execute(
        "SELECT user_id, created_at, label FROM users ORDER BY created_at DESC"
    ).fetchall()

    result = []
    for user_id, created_at, label in users:
        # `token_seen_at` viaja porque es LA senal que decide si un dispositivo
        # va a comerse un 401 «Device token required» — y no habia forma de
        # verla desde fuera. Dos consultas mas no: son columnas de la fila que
        # ya se estaba leyendo.
        devices = conn.execute(
            "SELECT device_id, device_type, device_name, linked_at, "
            "       device_token IS NOT NULL, token_seen_at "
            "FROM user_devices WHERE user_id = ?",
            (user_id,),
        ).fetchall()

        item_count = conn.execute(
            "SELECT COUNT(*) FROM sync_items WHERE user_id = ?", (user_id,)
        ).fetchone()[0]

        by_type = {}
        for row in conn.execute(
            "SELECT data_type, COUNT(*) FROM sync_items WHERE user_id = ? GROUP BY data_type",
            (user_id,),
        ).fetchall():
            by_type[row[0]] = row[1]

        result.append({
            "user_id": user_id,
            "created_at": created_at,
            "label": label,
            "devices": [
                {
                    "device_id": d[0],
                    "device_type": d[1],
                    "device_name": d[2],
                    "linked_at": d[3],
                    "has_token": bool(d[4]),
                    "token_seen_at": d[5],
                    "token_enforced": bool(d[5]),
                }
                for d in devices
            ],
            "total_items": item_count,
            "items_by_type": by_type,
        })

    # Datos colectivos
    collective_count = conn.execute(
        "SELECT COUNT(*) FROM sync_items WHERE user_id = '__collective__'"
    ).fetchone()[0]

    return {
        "total_users": len(result),
        "users": result,
        "collective_items": collective_count,
    }


@admin_sync_router.get("/users/{user_id}")
def admin_get_user_data(user_id: str, data_type: Optional[str] = None):
    """Obtiene TODOS los datos de un usuario específico. Vista detallada."""
    conn = _get_conn()

    # Verificar que el usuario existe
    user = conn.execute("SELECT created_at, label FROM users WHERE user_id = ?", (user_id,)).fetchone()
    if not user:
        raise HTTPException(404, "User not found")

    devices = conn.execute(
        "SELECT device_id, device_type, device_name, linked_at FROM user_devices WHERE user_id = ?",
        (user_id,),
    ).fetchall()

    # Items del usuario
    if data_type:
        items = conn.execute(
            "SELECT key, data_type, item_key, payload, deleted, updated_at, last_device_id, device_type FROM sync_items WHERE user_id = ? AND data_type = ?",
            (user_id, data_type),
        ).fetchall()
    else:
        items = conn.execute(
            "SELECT key, data_type, item_key, payload, deleted, updated_at, last_device_id, device_type FROM sync_items WHERE user_id = ?",
            (user_id,),
        ).fetchall()

    items_list = []
    for row in items:
        try:
            payload = json.loads(row[3])
        except (json.JSONDecodeError, TypeError):
            payload = row[3]
        items_list.append({
            "key": row[0],
            "data_type": row[1],
            "item_key": row[2],
            "payload": payload,
            "deleted": bool(row[4]),
            "updated_at": row[5],
            "last_device_id": row[6],
            "device_type": row[7],
        })

    # Detected tracks del usuario
    detected = []
    try:
        dt_rows = conn.execute(
            "SELECT artist, title, detected_at, device_id FROM detected_tracks_sync WHERE user_id = ? ORDER BY detected_at DESC LIMIT 100",
            (user_id,),
        ).fetchall()
        for r in dt_rows:
            detected.append({"artist": r[0], "title": r[1], "detected_at": r[2], "device_id": r[3][:8] + "..."})
    except sqlite3.OperationalError:
        pass

    return {
        "user_id": user_id,
        "created_at": user[0],
        "label": user[1],
        "devices": [
            {"device_id": d[0], "device_type": d[1], "device_name": d[2], "linked_at": d[3]}
            for d in devices
        ],
        "items": items_list,
        "total_items": len(items_list),
        "detected_tracks": detected,
    }


@admin_sync_router.get("/network")
def admin_network_overview():
    """Vista de red completa: todos los usuarios, dispositivos, items, colectivos.
    Diseñada para el panel de administrador.
    """
    conn = _get_conn()

    # Usuarios
    total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    total_devices = conn.execute("SELECT COUNT(*) FROM user_devices").fetchone()[0]
    total_items = conn.execute("SELECT COUNT(*) FROM sync_items").fetchone()[0]
    collective_items = conn.execute(
        "SELECT COUNT(*) FROM sync_items WHERE user_id = '__collective__'"
    ).fetchone()[0]

    # Items por tipo global
    by_type = {}
    for row in conn.execute("SELECT data_type, COUNT(*) FROM sync_items GROUP BY data_type").fetchall():
        by_type[row[0]] = row[1]

    # Top usuarios por cantidad de items
    top_users = conn.execute("""
        SELECT u.user_id, u.label, COUNT(si.key) as item_count,
               (SELECT COUNT(*) FROM user_devices ud WHERE ud.user_id = u.user_id) as device_count
        FROM users u
        LEFT JOIN sync_items si ON si.user_id = u.user_id
        GROUP BY u.user_id
        ORDER BY item_count DESC
        LIMIT 50
    """).fetchall()

    # Detected tracks global
    total_detected = 0
    try:
        total_detected = conn.execute("SELECT COUNT(*) FROM detected_tracks_sync").fetchone()[0]
    except sqlite3.OperationalError:
        pass

    # Link codes activos
    active_codes = conn.execute(
        "SELECT COUNT(*) FROM link_codes WHERE expires_at > ?", (_now_iso(),)
    ).fetchone()[0]

    return {
        "total_users": total_users,
        "total_devices": total_devices,
        "total_items": total_items,
        "collective_items": collective_items,
        "total_detected_tracks": total_detected,
        "active_link_codes": active_codes,
        "items_by_type": by_type,
        "top_users": [
            {
                "user_id": r[0],
                "label": r[1] or "",
                "items": r[2],
                "devices": r[3],
            }
            for r in top_users
        ],
    }


@admin_sync_router.get("/device/{device_id}")
def admin_device_diagnosis(device_id: str):
    """Por que ESTE aparato no esta sincronizando. Una llamada, una respuesta.

    «El sync con el movil ha dejado de funcionar» no se podia contestar desde
    ningun sitio. Las causas posibles piden acciones OPUESTAS y hasta ahora no
    habia forma de distinguirlas sin entrar a la BD a mano:

      | `verdict`            | Que pasa                                    |
      |----------------------|---------------------------------------------|
      | `not_registered`     | el device_id no existe -> todo da 403       |
      | `token_enforced`     | mando token alguna vez; si ahora llega sin  |
      |                      | el, 401 «Device token required» PARA SIEMPRE|
      | `alone`              | esta solo en su cuenta: no hay nada que     |
      |                      | sincronizar, se perdio la vinculacion       |
      | `nothing_pending`    | se lo bajo TODO: el problema no es el       |
      |                      | servidor ni el emisor, falla APLICARLO      |
      | `sender_quiet`       | no le espera nada porque NADIE le manda     |
      |                      | nada: el receptor esta bien, mirar el       |
      |                      | EMISOR (sync en pausa tras un formateo,     |
      |                      | app sin abrir, crash)                       |
      | `pending`            | tiene N items esperando y no viene a por    |
      |                      | ellos: mirar el cliente                     |

    `nothing_pending` y `sender_quiet` eran EL MISMO veredicto y mandaban a
    mirar el aparato equivocado la mitad de las veces. Ver el comentario donde
    se calculan.

    Y el dato que de verdad zanja la discusion: `siblings`, con lo que subio
    CADA aparato de la cuenta y cuando. Si el Mac tiene `last_push` de hace un
    minuto y el movil `pending: 0`, el que no habla es el movil aunque el
    usuario jure lo contrario. Es la misma leccion que ya costo un dia entero:
    los dos lados de la MISMA tanda, uno al lado del otro.

    Coste: consultas puntuales por device_id y un COUNT, nada de recorrer la
    biblioteca. Nunca devuelve el `device_token`.
    """
    conn = _get_conn()

    row = conn.execute(
        "SELECT user_id, device_type, device_name, linked_at, "
        "       device_token IS NOT NULL, token_seen_at "
        "FROM user_devices WHERE device_id = ?",
        (device_id,),
    ).fetchone()

    if row is None:
        return {
            "device_id": device_id,
            "registered": False,
            "verdict": "not_registered",
            "note": (
                "El device_id no existe en user_devices: /sync/push y /sync/pull "
                "devuelven 403. El cliente tiene que llamar a /sync/register."
            ),
        }

    user_id, device_type, device_name, linked_at, has_token, token_seen_at = row

    # Lo que ESTE aparato ha subido.
    pushed, last_push = conn.execute(
        "SELECT COUNT(*), MAX(updated_at) FROM sync_items WHERE last_device_id = ?",
        (device_id,),
    ).fetchone()

    # Lo que le espera, con el mismo criterio que /sync/pull, contado.
    pending = conn.execute(f"SELECT COUNT(*) {_LO_QUE_LE_ESPERA}",
                           (device_id, user_id, device_id)).fetchone()[0]

    siblings = []
    for d in conn.execute(
        "SELECT device_id, device_type, device_name, linked_at, "
        "       device_token IS NOT NULL, token_seen_at "
        "FROM user_devices WHERE user_id = ? AND device_id != ?",
        (user_id, device_id),
    ).fetchall():
        s_pushed, s_last = conn.execute(
            "SELECT COUNT(*), MAX(updated_at) FROM sync_items "
            "WHERE last_device_id = ?",
            (d[0],),
        ).fetchone()
        siblings.append({
            "device_id": d[0],
            "device_type": d[1],
            "device_name": d[2],
            "linked_at": d[3],
            "has_token": bool(d[4]),
            "token_enforced": bool(d[5]),
            "items_pushed": s_pushed,
            "last_push": s_last,
        })

    # `pending == 0` tiene DOS causas y piden mirar sitios OPUESTOS:
    #
    #   el aparato se lo bajo todo   -> el receptor esta al dia; si el usuario
    #                                   no ve los cambios, falla APLICARLOS.
    #   nadie le mando nada          -> el receptor esta perfecto; quien calla
    #                                   es el EMISOR (sync en pausa tras un
    #                                   formateo, app sin abrir, crash).
    #
    # Se llamaban las dos `nothing_pending` y el diagnostico salia «AL DÍA — el
    # servidor no le debe nada, mirar el cliente», o sea mandando a mirar el
    # movil cuando el que no habla es el escritorio. Medido el 2026-09-06 en la
    # cuenta del owner: Mac sin empujar desde el 31 de agosto y el Android con
    # `esperandole: 0` — leido como «al dia» cuando era «nadie te manda nada».
    #
    # Es el mismo fallo que esta herramienta existe para no cometer, un piso mas
    # abajo. El umbral no juzga si esta bien o mal: solo separa las dos causas.
    empujes = [s["last_push"] for s in siblings if s["last_push"]]
    ultimo_de_otros = max(empujes) if empujes else None
    dias_callado = None
    if ultimo_de_otros:
        try:
            # `_now_iso()` escribe con offset (`+00:00`) y por ahi hay filas
            # con `Z`. Las dos se normalizan a UTC consciente: comparar una
            # marca con tz contra `utcnow()`, que es ingenua, lanza TypeError
            # — y como esto va dentro de un `except`, el fallo salia como
            # `dias_callado = None`, o sea el veredicto cayendo a
            # `nothing_pending` justo en el caso que vengo a separar. Silencioso
            # y en la direccion de decir «todo bien».
            marca = datetime.fromisoformat(
                ultimo_de_otros.replace('Z', '+00:00'))
            if marca.tzinfo is None:
                marca = marca.replace(tzinfo=timezone.utc)
            dias_callado = max(
                (datetime.now(timezone.utc) - marca).days, 0)
        except (TypeError, ValueError):
            dias_callado = None

    if token_seen_at:
        verdict = "token_enforced"
    elif not siblings:
        verdict = "alone"
    elif pending > 0:
        verdict = "pending"
    elif not empujes:
        # Tiene compañeros y NINGUNO ha subido nada en su vida. No es que este
        # al dia: es que no hay biblioteca que mandarle.
        verdict = "sender_quiet"
    elif dias_callado is not None and dias_callado >= _DIAS_EMISOR_CALLADO:
        verdict = "sender_quiet"
    else:
        verdict = "nothing_pending"

    return {
        "device_id": device_id,
        "registered": True,
        "user_id": user_id,
        "device_type": device_type,
        "device_name": device_name,
        "linked_at": linked_at,
        "has_token": bool(has_token),
        "token_seen_at": token_seen_at,
        "token_enforced": bool(token_seen_at),
        "items_pushed": pushed,
        "last_push": last_push,
        "pending_for_this_device": pending,
        "siblings": siblings,
        # Cuando fue la ultima vez que ALGUIEN de la cuenta subio algo, y
        # cuantos dias hace. Sin esto, `pending: 0` no se puede interpretar.
        "last_sibling_push": ultimo_de_otros,
        "days_since_sibling_push": dias_callado,
        "verdict": verdict,
    }


@admin_sync_router.get("/all-items")
def admin_all_items(
    data_type: Optional[str] = None,
    user_id: Optional[str] = None,
    limit: int = 500,
    offset: int = 0,
):
    """Lista paginada de TODOS los items. Filtrable por data_type y/o user_id."""
    conn = _get_conn()

    where_parts = []
    params: list = []

    if data_type:
        where_parts.append("data_type = ?")
        params.append(data_type)
    if user_id:
        where_parts.append("user_id = ?")
        params.append(user_id)

    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

    total = conn.execute(
        f"SELECT COUNT(*) FROM sync_items {where_sql}", params
    ).fetchone()[0]

    rows = conn.execute(
        f"""SELECT key, data_type, item_key, payload, deleted, updated_at,
                   last_device_id, device_type, user_id, hash
            FROM sync_items {where_sql}
            ORDER BY updated_at DESC
            LIMIT ? OFFSET ?""",
        params + [limit, offset],
    ).fetchall()

    items = []
    for row in rows:
        try:
            payload = json.loads(row[3])
        except (json.JSONDecodeError, TypeError):
            payload = row[3]
        items.append({
            "key": row[0],
            "data_type": row[1],
            "item_key": row[2],
            "payload": payload,
            "deleted": bool(row[4]),
            "updated_at": row[5],
            "last_device_id": row[6],
            "device_type": row[7],
            "user_id": row[8],
            "hash": row[9],
        })

    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }

"""Quién tiene Pro, decidido en el SERVIDOR y POR CUENTA (2026-12-07).

`PAYWALL.md` → «2026-12-07»: Pro Fundador, 39 € de una vez, sin quitar nada.
Hasta hoy el servidor se creía el `is_pro` que mandaba la app (y la app manda
`true` siempre). Aquí vive la verdad:

- **`pro_compras`** (sync.db): una fila por compra. La cuenta es el `user_id`
  del sync, que es también el `app_user_id` de RevenueCat: así lo que se compra
  en el iPhone vale en el PC. `app_user_id` se guarda aparte porque la cuenta
  puede cambiar (vincular muda lo de una cuenta abandonada, ver
  `_migrate_abandoned_account`) y los avisos de RevenueCat siguen llegando con
  el id con el que se compró. Va en el borrado de la cuenta.
- **`pro_eventos`**: el id de cada aviso ya aplicado. RevenueCat reintenta si
  no le contestamos 200, y un aviso repetido no puede hacer nada dos veces.

Lo apuntan tres puertas:

- `POST /pro/revenuecat`: el webhook de RevenueCat (compra, renovación,
  devolución, traspaso). Lo autentica la cabecera `Authorization` que se
  configura en RevenueCat (`REVENUECAT_WEBHOOK_AUTH`); sin ella, 503.
- `POST /admin/pro/conceder` y `/retirar`: a mano (probadores, una
  devolución hecha fuera). `X-Admin-Secret`.

Y una la lee: `POST /pro/estado`, con el `X-Device-Token` del aparato; la
usa la app, sobre todo en Windows, donde el SDK de RevenueCat no llega. Dice
también si Fundador está a la venta (`PRO_A_LA_VENTA`) y el enlace de compra
web para los aparatos sin tienda (`PRO_ENLACE_WEB`, con `{cuenta}`), y los
cupos al día sin Pro y con Pro (`cupos`), que la tarjeta de la app enseña.

**`PRO_DECIDE_EL_SERVIDOR`** (apagado por defecto) decide si el cupo de
Escuchar mira esto o lo que dice la app. Apagado es como hasta hoy: todos con
el cupo Pro, porque todas las apps dicen `true`. Se enciende el día que se
venda Fundador; encenderlo antes bajaría a todo el mundo al cupo gratis sin
que nadie pueda comprar nada.
"""

import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

import sync_endpoints
from validation import mismo_secreto

logger = logging.getLogger(__name__)

# Los avisos que dan (o devuelven) Pro. CANCELLATION en una suscripción es
# «no renovará», y sigue siendo Pro hasta que caduque: solo quita Pro si es
# una devolución (`cancel_reason` CUSTOMER_SUPPORT). EXPIRATION lo quita.
_DAN_PRO = {"INITIAL_PURCHASE", "NON_RENEWING_PURCHASE", "RENEWAL",
            "UNCANCELLATION", "PRODUCT_CHANGE", "TEMPORARY_ENTITLEMENT_GRANT",
            "REFUND_REVERSED"}
_DEVOLUCION = {"CUSTOMER_SUPPORT"}
_ANONIMO = "$RCAnonymousID:"

# Avisos que se leyeron y no cambiaron nada, casi siempre por una variable de
# Render (la de sandbox, el nombre del derecho) o porque RevenueCat no
# contestó. Si el mismo aviso vuelve —RevenueCat lo reintenta, o el owner lo
# reenvía desde su panel tras arreglar la variable— se aplica. Hasta el
# 2026-12-26 contaba como «repetido» y la compra se quedaba sin apuntar.
_SIN_APLICAR = ("sandbox_ignorado", "otro_derecho", "sin_cuenta", "sin_compra",
                "traspaso_sin_ids", "traspaso:0")

# Un aviso cada vez: dos hilos con la misma compra la mirarían a la vez.
_cerrojo = threading.Lock()


def decide_el_servidor() -> bool:
    return os.getenv("PRO_DECIDE_EL_SERVIDOR", "") in ("1", "true", "yes")


def _entitlement() -> str:
    return os.getenv("PRO_ENTITLEMENT", "pro")


def _acepta_sandbox() -> bool:
    return os.getenv("PRO_ACEPTA_SANDBOX", "") in ("1", "true", "yes")


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat()


def _de_ms(ms: Any) -> Optional[str]:
    try:
        return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def init_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS pro_compras (
            compra_id       TEXT PRIMARY KEY,
            user_id         TEXT NOT NULL,
            app_user_id     TEXT NOT NULL,
            producto        TEXT,
            tienda          TEXT,
            entorno         TEXT,
            comprada_at     TEXT,
            caduca_at       TEXT,
            revocada_at     TEXT,
            nota            TEXT,
            actualizada_at  TEXT NOT NULL,
            evento_at       TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_pro_compras_user ON pro_compras(user_id);
        CREATE INDEX IF NOT EXISTS idx_pro_compras_app_user
            ON pro_compras(app_user_id);

        CREATE TABLE IF NOT EXISTS pro_eventos (
            evento_id    TEXT PRIMARY KEY,
            tipo         TEXT,
            resultado    TEXT,
            recibido_at  TEXT NOT NULL
        );
    """)
    columnas = {f[1] for f in conn.execute("PRAGMA table_info(pro_compras)")}
    if "evento_at" not in columnas:
        conn.execute("ALTER TABLE pro_compras ADD COLUMN evento_at TEXT")


# ── Leer ─────────────────────────────────────────────────────────────────────

_ACTIVA = ("revocada_at IS NULL AND (caduca_at IS NULL OR caduca_at > ?)")


def compra_activa(conn: sqlite3.Connection, user_id: str) -> Optional[Dict]:
    if not user_id:
        return None
    fila = conn.execute(
        "SELECT compra_id, producto, tienda, comprada_at, caduca_at "
        f"FROM pro_compras WHERE user_id = ? AND {_ACTIVA} "
        # De por vida primero; luego la que caduca más tarde.
        "ORDER BY caduca_at IS NOT NULL, caduca_at DESC LIMIT 1",
        (user_id, _ahora())).fetchone()
    if not fila:
        return None
    return {"compra_id": fila[0], "producto": fila[1], "tienda": fila[2],
            "desde": fila[3], "caduca": fila[4]}


def es_pro(device_id: Optional[str]) -> bool:
    """Lo que dice el servidor de este aparato: su cuenta tiene una compra
    activa. Sin aparato o sin cuenta, no. Un fallo leyendo, no (y se dice)."""
    if not device_id:
        return False
    try:
        conn = sync_endpoints._get_conn()
        user_id = sync_endpoints._get_user_id_for_device(conn, device_id)
        return compra_activa(conn, user_id or "") is not None
    except Exception as e:  # noqa: BLE001 - un cupo no tumba la petición
        logger.warning(f"[Pro] no se pudo leer si {device_id[:8]} es Pro: {e}")
        return False


def es_pro_para_escuchar(device_id: Optional[str], dice_la_app: bool) -> bool:
    """El `is_pro` con el que se aplica el cupo de Escuchar. Con
    `PRO_DECIDE_EL_SERVIDOR` apagado, el de la app (como hasta el
    2026-12-07); encendido, el del servidor."""
    if not decide_el_servidor():
        return dice_la_app
    return es_pro(device_id)


# ── Escribir ─────────────────────────────────────────────────────────────────

def _cuenta_de(conn: sqlite3.Connection, ids: List[str]) -> Optional[str]:
    """De los ids de un aviso, la cuenta del sync: la primera que exista;
    si ninguna existe todavía, el primer id que no sea anónimo."""
    reales = [i for i in ids if i and not i.startswith(_ANONIMO)]
    for i in reales:
        if conn.execute("SELECT 1 FROM users WHERE user_id = ?",
                        (i,)).fetchone():
            return i
    return reales[0] if reales else None


def aplicar_evento(conn: sqlite3.Connection, evento: Dict) -> str:
    """Aplica UN aviso de RevenueCat y dice qué hizo (va al log y a
    `pro_eventos`). Un aviso ya visto no hace nada."""
    evento_id = str(evento.get("id") or "")
    tipo = str(evento.get("type") or "")
    antes = conn.execute(
        "SELECT resultado FROM pro_eventos WHERE evento_id = ?",
        (evento_id,)).fetchone() if evento_id else None
    if antes and antes[0] not in _SIN_APLICAR:
        return "repetido"

    resultado = _aplicar(conn, evento, tipo)
    if evento_id:
        conn.execute(
            "INSERT OR REPLACE INTO pro_eventos "
            "(evento_id, tipo, resultado, recibido_at) VALUES (?, ?, ?, ?)",
            (evento_id, tipo, resultado, _ahora()))
    conn.commit()
    return resultado


def _aplicar(conn: sqlite3.Connection, ev: Dict, tipo: str) -> str:
    if tipo == "TEST":
        return "prueba"
    if ev.get("environment") == "SANDBOX" and not _acepta_sandbox():
        return "sandbox_ignorado"
    ahora = _ahora()

    if tipo == "TRANSFER":
        desde = [i for i in (ev.get("transferred_from") or []) if i]
        hacia = _cuenta_de(conn, list(ev.get("transferred_to") or []))
        if not desde or not hacia:
            return "traspaso_sin_ids"
        marcas = ",".join("?" * len(desde))
        n = conn.execute(
            f"UPDATE pro_compras SET app_user_id = ?, user_id = ?, "
            f"actualizada_at = ? WHERE app_user_id IN ({marcas}) "
            f"OR user_id IN ({marcas})",
            [hacia, hacia, ahora, *desde, *desde]).rowcount
        return f"traspaso:{n}"

    derechos = ev.get("entitlement_ids")
    if derechos is None and ev.get("entitlement_id"):
        derechos = [ev.get("entitlement_id")]
    if derechos is not None and _entitlement() not in derechos:
        return "otro_derecho"

    compra_id = str(ev.get("original_transaction_id")
                    or ev.get("transaction_id") or "")
    if not compra_id:
        return "sin_compra"
    if tipo == "CANCELLATION" and ev.get("cancel_reason") not in _DEVOLUCION:
        return "no_renovara"
    if tipo not in _DAN_PRO and tipo not in ("CANCELLATION", "EXPIRATION"):
        return "ignorado"

    # Los avisos no llegan siempre en orden: RevenueCat reintenta durante más
    # de una hora el que falló (un deploy), y el de la devolución puede llegar
    # antes que el de la compra. Manda CUÁNDO pasó cada cosa, no cuándo llega:
    # uno más viejo que el último aplicado a esa compra no la toca. Hasta el
    # 2026-12-26, una compra que llegaba tarde devolvía Pro a quien ya tenía su
    # dinero, y una devolución que llegaba antes se perdía.
    cuando = _de_ms(ev.get("event_timestamp_ms")) or ahora
    fila = conn.execute("SELECT evento_at FROM pro_compras WHERE compra_id = ?",
                        (compra_id,)).fetchone()
    if fila and fila[0] and cuando < fila[0]:
        return "llega_tarde"

    app_user = str(ev.get("app_user_id") or "")
    cuenta = _cuenta_de(conn, [app_user, str(ev.get("original_app_user_id")
                                             or ""),
                               *[str(a) for a in ev.get("aliases") or []]])
    if not fila and not cuenta:
        return "sin_cuenta"
    caduca = _de_ms(ev.get("expiration_at_ms"))
    if tipo == "EXPIRATION":
        caduca = caduca or ahora
    revocada = cuando if tipo == "CANCELLATION" else None
    conn.execute(
        "INSERT INTO pro_compras (compra_id, user_id, app_user_id, producto,"
        " tienda, entorno, comprada_at, caduca_at, revocada_at,"
        " actualizada_at, evento_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        # La cuenta no se toca: la compra pudo mudarse (TRANSFER, vincular).
        "ON CONFLICT(compra_id) DO UPDATE SET " + {
            "CANCELLATION": "revocada_at = excluded.revocada_at,",
            "EXPIRATION": "caduca_at = excluded.caduca_at,",
        }.get(tipo, "caduca_at = excluded.caduca_at, producto = "
                    "excluded.producto, revocada_at = NULL,") +
        " actualizada_at = excluded.actualizada_at,"
        " evento_at = excluded.evento_at",
        (compra_id, cuenta or "", app_user or cuenta or "",
         ev.get("product_id"), ev.get("store"), ev.get("environment"),
         _de_ms(ev.get("purchased_at_ms")) or ahora, caduca, revocada, ahora,
         cuando))
    return {"CANCELLATION": f"devuelto:{1 if fila else 0}",
            "EXPIRATION": f"caducado:{1 if fila else 0}"}.get(tipo, "concedido")


# ── Rutas ────────────────────────────────────────────────────────────────────

pro_router = APIRouter(tags=["pro"])


@pro_router.post("/pro/revenuecat")
async def pro_revenuecat(request: Request):
    """El webhook de RevenueCat. Contesta 200 a todo lo que se pudo leer
    (también a lo que no nos importa): un 4xx/5xx hace que RevenueCat lo
    reintente durante días."""
    esperado = os.getenv("REVENUECAT_WEBHOOK_AUTH", "")
    if not esperado:
        raise HTTPException(503, "webhook sin configurar")
    if not mismo_secreto(request.headers.get("Authorization", ""), esperado):
        raise HTTPException(401, "bad authorization")
    try:
        cuerpo = await request.json()
        evento = cuerpo["event"]
        assert isinstance(evento, dict)
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "cuerpo sin event")
    resultado = await run_in_threadpool(_tramitar, evento)
    logger.info(f"[Pro] aviso {evento.get('type')} "
                f"({evento.get('store')}): {resultado}")
    if resultado.endswith(":sin_revenuecat") and os.getenv("REVENUECAT_API_KEY"):
        # Quien pagó y restauró compras se quedaría sin Pro: que lo reintente.
        raise HTTPException(503, "RevenueCat no contesta: reintentar")
    return {"ok": True, "resultado": resultado}


@sync_endpoints.en_su_hilo
def _tramitar(evento: Dict) -> str:
    conn = sync_endpoints._get_conn()
    with _cerrojo:
        resultado = aplicar_evento(conn, evento)
    if resultado == "traspaso:0":
        # «Restaurar compras» en una cuenta cuya compra ya no está aquí
        # (la borró «Borrar mis datos de la nube»): la pide a RevenueCat.
        hacia = _cuenta_de(conn, list(evento.get("transferred_to") or []))
        if hacia:
            resultado += ":" + rehacer_desde_revenuecat(
                conn, hacia, _pedir_a_revenuecat(hacia))
    return resultado


def _pedir_a_revenuecat(cuenta: str) -> Optional[Dict]:
    """`GET /v1/subscribers/{cuenta}` con la clave SECRETA
    (`REVENUECAT_API_KEY`). `None` sin clave o si no contesta."""
    clave = os.getenv("REVENUECAT_API_KEY", "")
    if not clave:
        return None
    import requests
    from urllib.parse import quote
    try:
        r = requests.get(
            f"https://api.revenuecat.com/v1/subscribers/{quote(cuenta, safe='')}",
            headers={"Authorization": f"Bearer {clave}"}, timeout=15)
        if r.status_code != 200:
            logger.warning(f"[Pro] RevenueCat contestó {r.status_code}")
            return None
        return r.json().get("subscriber") or {}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[Pro] RevenueCat no contesta: {e}")
        return None


def rehacer_desde_revenuecat(conn: sqlite3.Connection, cuenta: str,
                             sub: Optional[Dict]) -> str:
    """Apunta la compra de `cuenta` según RevenueCat, si tiene el derecho
    activo. Es lo único que devuelve Pro a quien borró sus datos de la nube y
    restauró compras: el traspaso no encuentra filas que mudar. `sub` es lo
    que contestó `_pedir_a_revenuecat`."""
    if sub is None:
        return "sin_revenuecat"
    derecho = (sub.get("entitlements") or {}).get(_entitlement())
    if not derecho:
        return "sin_derecho"
    caduca = derecho.get("expires_date")
    if caduca and caduca < _ahora():
        return "caducado"
    producto = derecho.get("product_identifier")
    compras = (sub.get("non_subscriptions") or {}).get(producto) or []
    compra = compras[-1] if compras else {}
    compra_id = str(compra.get("store_transaction_id") or compra.get("id")
                    or f"rc:{cuenta}:{producto}")
    ahora = _ahora()
    conn.execute(
        "INSERT INTO pro_compras (compra_id, user_id, app_user_id, producto,"
        " tienda, entorno, comprada_at, caduca_at, revocada_at, nota,"
        " actualizada_at, evento_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?) "
        "ON CONFLICT(compra_id) DO UPDATE SET user_id = excluded.user_id,"
        " app_user_id = excluded.app_user_id, revocada_at = NULL,"
        " caduca_at = excluded.caduca_at,"
        " actualizada_at = excluded.actualizada_at,"
        " evento_at = excluded.evento_at",
        (compra_id, cuenta, cuenta, producto,
         str(compra.get("store") or "").upper() or None,
         "SANDBOX" if compra.get("is_sandbox") else "PRODUCTION",
         derecho.get("purchase_date") or ahora, caduca,
         "rehecha desde RevenueCat", ahora, ahora))
    conn.commit()
    return "rehecha"


class EstadoPro(BaseModel):
    device_id: str


@pro_router.post("/pro/estado")
def pro_estado(b: EstadoPro, request: Request):
    """Si la cuenta de este aparato tiene Pro. Pide su `X-Device-Token`
    siempre: contesta con la cuenta, que es el id con el que la app compra."""
    conn = sync_endpoints._get_conn()
    fila = conn.execute(
        "SELECT user_id, device_token FROM user_devices WHERE device_id = ?",
        (b.device_id,)).fetchone()
    if not fila:
        raise HTTPException(403, f"Device '{b.device_id}' not registered.")
    token = request.headers.get("X-Device-Token", "")
    if not mismo_secreto(token, fila[1]):
        raise HTTPException(401, "Device token required")
    compra = compra_activa(conn, fila[0])
    return {"cuenta": fila[0], "pro": compra is not None,
            "decide_el_servidor": decide_el_servidor(), "compra": compra,
            "a_la_venta": a_la_venta(), "enlace_web": enlace_web(fila[0]),
            "cupos": cupos()}


def cupos() -> Dict[str, Dict[str, int]]:
    """Lo que da Pro, con los números de verdad: los cupos al día sin Pro y con
    Pro, leídos de las mismas variables que los aplican. La tarjeta de la app
    los enseña; así un cupo que se cambia en Render no deja la app mintiendo."""
    import config
    return {
        "escuchar": {"gratis": config.RECOGNIZE_FREE_DAILY_CAP,
                     "pro": config.RECOGNIZE_PRO_DAILY_CAP},
        "identificar": {"gratis": config.LIMPIAR_AUDD_DIA,
                        "pro": config.LIMPIAR_AUDD_DIA_PRO},
        "portadas": {"gratis": config.PORTADA_AUDD_DIA,
                     "pro": config.PORTADA_AUDD_DIA_PRO},
    }


def a_la_venta() -> bool:
    """`PRO_A_LA_VENTA`: si la app enseña la pantalla de Pro Fundador. Va
    aparte de `PRO_DECIDE_EL_SERVIDOR` a propósito: primero se pone a la venta
    (y se comprueba que se puede comprar en cada tienda), después se aplica."""
    return os.getenv("PRO_A_LA_VENTA", "") in ("1", "true", "yes")


def enlace_web(cuenta: str) -> Optional[str]:
    """Dónde se compra fuera de las tiendas (el EXE de Windows y el DMG, que no
    tienen tienda): `PRO_ENLACE_WEB`, con `{cuenta}` donde va el id de la
    cuenta (el `app_user_id` de RevenueCat Web Billing). Sin ella, `None` y la
    app no ofrece comprar en esos aparatos."""
    plantilla = os.getenv("PRO_ENLACE_WEB", "").strip()
    if not plantilla.startswith("https://"):
        return None
    from urllib.parse import quote
    return plantilla.replace("{cuenta}", quote(cuenta, safe=""))


async def _admin(request: Request):
    from routes.admin_panel import _verify_admin_secret
    await _verify_admin_secret(request)


admin_pro_router = APIRouter(prefix="/admin/pro", tags=["admin"],
                             dependencies=[Depends(_admin)])


class Conceder(BaseModel):
    device_id: Optional[str] = None
    user_id: Optional[str] = None
    nota: str = ""
    dias: Optional[int] = None  # sin días, de por vida


@admin_pro_router.post("/conceder")
@sync_endpoints.en_su_hilo
def admin_conceder(b: Conceder):
    conn = sync_endpoints._get_conn()
    cuenta = b.user_id or (sync_endpoints._get_user_id_for_device(
        conn, b.device_id) if b.device_id else None)
    if not cuenta:
        raise HTTPException(404, "ni cuenta ni aparato registrado")
    ahora = datetime.now(timezone.utc)
    caduca = None
    if b.dias:
        from datetime import timedelta
        caduca = (ahora + timedelta(days=b.dias)).isoformat()
    compra_id = f"manual:{uuid.uuid4().hex}"
    conn.execute(
        "INSERT INTO pro_compras (compra_id, user_id, app_user_id, producto,"
        " tienda, entorno, comprada_at, caduca_at, nota, actualizada_at)"
        " VALUES (?, ?, ?, 'manual', 'manual', 'PRODUCTION', ?, ?, ?, ?)",
        (compra_id, cuenta, cuenta, ahora.isoformat(), caduca,
         b.nota[:200], ahora.isoformat()))
    conn.commit()
    logger.info(f"[Pro] concedido a mano a {cuenta[:8]} ({b.nota[:40]})")
    return {"compra_id": compra_id, "cuenta": cuenta, "caduca": caduca}


class Retirar(BaseModel):
    compra_id: str


@admin_pro_router.post("/retirar")
@sync_endpoints.en_su_hilo
def admin_retirar(b: Retirar):
    conn = sync_endpoints._get_conn()
    ahora = _ahora()
    n = conn.execute(
        "UPDATE pro_compras SET revocada_at = ?, actualizada_at = ?, "
        "evento_at = ? WHERE compra_id = ? AND revocada_at IS NULL",
        (ahora, ahora, ahora, b.compra_id)).rowcount
    conn.commit()
    if not n:
        raise HTTPException(404, "esa compra no está o ya estaba retirada")
    return {"retirada": b.compra_id}


@admin_pro_router.get("")
def admin_lista():
    """Cuántas cuentas tienen Pro, por tienda, y las últimas 50 compras."""
    conn = sync_endpoints._get_conn()
    ahora = _ahora()
    por_tienda = {t or "?": n for t, n in conn.execute(
        f"SELECT tienda, COUNT(DISTINCT user_id) FROM pro_compras "
        f"WHERE {_ACTIVA} GROUP BY tienda", (ahora,))}
    ultimas = [dict(zip(("compra_id", "cuenta", "producto", "tienda",
                         "entorno", "comprada_at", "caduca_at", "revocada_at",
                         "nota"), f)) for f in conn.execute(
        "SELECT compra_id, user_id, producto, tienda, entorno, comprada_at,"
        " caduca_at, revocada_at, nota FROM pro_compras"
        " ORDER BY actualizada_at DESC LIMIT 50")]
    cuentas = conn.execute(
        f"SELECT COUNT(DISTINCT user_id) FROM pro_compras WHERE {_ACTIVA}",
        (ahora,)).fetchone()[0]
    return {"cuentas_pro": cuentas, "por_tienda": por_tienda,
            "decide_el_servidor": decide_el_servidor(), "ultimas": ultimas}

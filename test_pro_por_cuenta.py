"""Pro se decide en el SERVIDOR y por CUENTA (2026-12-07, `pro.py`).

Hasta hoy `/recognize` se creía el `is_pro` de la app, y no había ningún sitio
donde apuntar quién ha pagado. Pro Fundador (39 €, una vez) se compra en una
tienda y tiene que valer en todos los aparatos de esa cuenta.

    pytest -q test_pro_por_cuenta.py
"""

import os
import tempfile
import uuid

import pytest
from fastapi.testclient import TestClient

_AUTH = "Bearer secreto-de-prueba"


@pytest.fixture(scope="module")
def client():
    os.environ.setdefault("SYNC_DB_PATH", tempfile.mktemp(suffix=".db"))
    os.environ.setdefault("DATABASE_PATH", tempfile.mktemp(suffix=".db"))
    os.environ.pop("RENDER", None)
    import main
    import sync_endpoints

    sync_endpoints.SYNC_AUTH_SECRET = ""  # dev mode: sin firma
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _entorno(monkeypatch):
    monkeypatch.setenv("REVENUECAT_WEBHOOK_AUTH", _AUTH)
    monkeypatch.delenv("PRO_DECIDE_EL_SERVIDOR", raising=False)
    monkeypatch.delenv("PRO_ACEPTA_SANDBOX", raising=False)
    monkeypatch.delenv("ADMIN_SECRET", raising=False)
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("PRO_A_LA_VENTA", raising=False)
    monkeypatch.delenv("PRO_ENLACE_WEB", raising=False)


def _uid(tag):
    return f"{tag}-{uuid.uuid4().hex[:12]}"


def _registrar(client, device, tipo="windows"):
    r = client.post("/sync/register", json={"device_id": device,
                                            "device_type": tipo})
    assert r.status_code == 200, r.text
    return r.json()["user_id"], r.json()["device_token"]


def _vincular(client, de, a):
    code = client.post("/sync/link/generate",
                       json={"device_id": de}).json()["code"]
    r = client.post("/sync/link/join", json={"device_id": a, "code": code,
                                             "device_type": "mobile"})
    assert r.status_code == 200, r.text
    return r.json()["user_id"]


def _aviso(client, tipo, cuenta, **extra):
    evento = {"id": uuid.uuid4().hex, "type": tipo, "app_user_id": cuenta,
              "original_app_user_id": cuenta, "aliases": [cuenta],
              "product_id": "fundador", "entitlement_ids": ["pro"],
              "store": "APP_STORE", "environment": "PRODUCTION",
              "transaction_id": "t1", "original_transaction_id": f"o-{cuenta}",
              "purchased_at_ms": 1765000000000, "expiration_at_ms": None}
    evento.update(extra)
    r = client.post("/pro/revenuecat", json={"api_version": "1.0",
                                             "event": evento},
                    headers={"Authorization": _AUTH})
    assert r.status_code == 200, r.text
    return r.json()["resultado"]


def _es_pro(device):
    import pro
    return pro.es_pro(device)


def test_el_webhook_pide_su_cabecera(client, monkeypatch):
    r = client.post("/pro/revenuecat", json={"event": {"type": "TEST"}},
                    headers={"Authorization": "otra"})
    assert r.status_code == 401
    monkeypatch.delenv("REVENUECAT_WEBHOOK_AUTH")
    r = client.post("/pro/revenuecat", json={"event": {"type": "TEST"}},
                    headers={"Authorization": _AUTH})
    assert r.status_code == 503, "sin configurar no acepta nada"


def test_comprar_en_un_aparato_vale_en_toda_la_cuenta(client):
    pc, movil = _uid("pc"), _uid("movil")
    _registrar(client, pc)
    _registrar(client, movil, "ios")
    cuenta = _vincular(client, pc, movil)
    assert not _es_pro(pc)

    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta) == "concedido"
    assert _es_pro(pc) and _es_pro(movil)
    assert not _es_pro(_uid("nadie"))


def test_un_aviso_repetido_no_hace_nada_dos_veces(client):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    evento_id = uuid.uuid4().hex
    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta,
                  id=evento_id) == "concedido"
    assert _aviso(client, "CANCELLATION", cuenta, id=evento_id,
                  cancel_reason="CUSTOMER_SUPPORT") == "repetido"
    assert _es_pro(pc)


def test_una_devolucion_lo_quita_y_no_renovar_no(client):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    _aviso(client, "INITIAL_PURCHASE", cuenta)
    assert _aviso(client, "CANCELLATION", cuenta,
                  cancel_reason="UNSUBSCRIBE") == "no_renovara"
    assert _es_pro(pc), "«no renovará» sigue siendo Pro hasta que caduque"
    assert _aviso(client, "CANCELLATION", cuenta,
                  cancel_reason="CUSTOMER_SUPPORT").startswith("devuelto")
    assert not _es_pro(pc)


def test_una_suscripcion_caducada_no_es_pro(client):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    _aviso(client, "INITIAL_PURCHASE", cuenta, expiration_at_ms=4102444800000)
    assert _es_pro(pc)
    _aviso(client, "EXPIRATION", cuenta, expiration_at_ms=1700000000000)
    assert not _es_pro(pc)


def test_restaurar_compras_en_otra_cuenta_la_traspasa(client):
    vieja, nueva = _uid("pc"), _uid("pc")
    c_vieja, _ = _registrar(client, vieja)
    c_nueva, _ = _registrar(client, nueva)
    _aviso(client, "NON_RENEWING_PURCHASE", c_vieja)
    assert _aviso(client, "TRANSFER", c_vieja, transferred_from=[c_vieja],
                  transferred_to=[c_nueva]) == "traspaso:1"
    assert _es_pro(nueva) and not _es_pro(vieja)


def test_sandbox_otro_derecho_y_anonimos_no_dan_pro(client, monkeypatch):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    assert _aviso(client, "INITIAL_PURCHASE", cuenta,
                  environment="SANDBOX") == "sandbox_ignorado"
    assert _aviso(client, "INITIAL_PURCHASE", cuenta,
                  entitlement_ids=["otra_cosa"]) == "otro_derecho"
    anon = "$RCAnonymousID:abc"
    assert _aviso(client, "INITIAL_PURCHASE", anon, aliases=[anon],
                  original_app_user_id=anon) == "sin_cuenta"
    assert not _es_pro(pc)
    monkeypatch.setenv("PRO_ACEPTA_SANDBOX", "1")
    assert _aviso(client, "INITIAL_PURCHASE", cuenta,
                  environment="SANDBOX") == "concedido"
    assert _es_pro(pc)


def test_el_estado_pide_el_token_del_aparato(client):
    pc = _uid("pc")
    cuenta, token = _registrar(client, pc)
    r = client.post("/pro/estado", json={"device_id": pc})
    assert r.status_code == 401
    r = client.post("/pro/estado", json={"device_id": pc},
                    headers={"X-Device-Token": token})
    assert r.status_code == 200 and r.json()["pro"] is False
    assert r.json()["cuenta"] == cuenta
    _aviso(client, "NON_RENEWING_PURCHASE", cuenta)
    r = client.post("/pro/estado", json={"device_id": pc},
                    headers={"X-Device-Token": token})
    assert r.json()["pro"] is True
    assert r.json()["compra"]["caduca"] is None, "Fundador es de por vida"


def test_escuchar_se_cree_a_la_app_hasta_que_se_enciende(client, monkeypatch):
    import pro
    pc = _uid("pc")
    _registrar(client, pc)
    assert pro.es_pro_para_escuchar(pc, True) is True, (
        "apagado: como hasta hoy, todas las apps dicen true")
    monkeypatch.setenv("PRO_DECIDE_EL_SERVIDOR", "1")
    assert pro.es_pro_para_escuchar(pc, True) is False
    r = client.post("/admin/pro/conceder", json={"device_id": pc,
                                                 "nota": "probador"})
    assert r.status_code == 200, r.text
    assert pro.es_pro_para_escuchar(pc, False) is True


def test_el_cupo_de_portadas_de_pro(client, monkeypatch):
    import main
    pc = _uid("pc")
    _registrar(client, pc)
    monkeypatch.setattr(main, "PORTADA_AUDD_DIA", 10)
    monkeypatch.setattr(main, "PORTADA_AUDD_DIA_PRO", 50)
    monkeypatch.setattr(main.db, "llamadas_de_portada_hoy", lambda _d: 20)
    lleno = main._cupo_de_portadas_agotado(pc, "portada")
    assert lleno and lleno["cap"] == 10 and lleno["is_pro"] is False
    compra = client.post("/admin/pro/conceder",
                         json={"device_id": pc}).json()["compra_id"]
    assert main._cupo_de_portadas_agotado(pc, "portada") is None
    client.post("/admin/pro/retirar", json={"compra_id": compra})
    assert main._cupo_de_portadas_agotado(pc, "portada")["cap"] == 10


def test_vincular_se_lleva_el_pro_de_la_cuenta_abandonada(client):
    movil, pc = _uid("movil"), _uid("pc")
    c_movil, _ = _registrar(client, movil, "ios")
    _registrar(client, pc)
    _aviso(client, "NON_RENEWING_PURCHASE", c_movil)
    _vincular(client, pc, movil)  # el móvil se va a la cuenta del pc
    assert _es_pro(movil) and _es_pro(pc)
    # Y un aviso posterior de la tienda (con el id de la compra) la encuentra.
    _aviso(client, "CANCELLATION", c_movil, cancel_reason="CUSTOMER_SUPPORT")
    assert not _es_pro(pc)


def test_el_panel_las_cuenta(client):
    pc = _uid("pc")
    client.post("/sync/register", json={"device_id": pc,
                                        "device_type": "windows"})
    antes = client.get("/admin/pro").json()["cuentas_pro"]
    client.post("/admin/pro/conceder", json={"device_id": pc, "dias": 30})
    r = client.get("/admin/pro").json()
    assert r["cuentas_pro"] == antes + 1
    assert r["por_tienda"].get("manual", 0) >= 1


def test_el_estado_dice_si_esta_a_la_venta_y_donde_comprar_en_la_web(
        client, monkeypatch):
    pc = _uid("pc")
    cuenta, token = _registrar(client, pc)
    pedir = lambda: client.post("/pro/estado", json={"device_id": pc},
                                headers={"X-Device-Token": token}).json()
    r = pedir()
    assert r["a_la_venta"] is False and r["enlace_web"] is None
    monkeypatch.setenv("PRO_A_LA_VENTA", "1")
    monkeypatch.setenv("PRO_ENLACE_WEB", "http://inseguro/{cuenta}")
    r = pedir()
    assert r["a_la_venta"] is True
    assert r["enlace_web"] is None, "solo https"
    monkeypatch.setenv("PRO_ENLACE_WEB",
                       "https://pagar.example/fundador?app_user_id={cuenta}")
    assert pedir()["enlace_web"] == (
        f"https://pagar.example/fundador?app_user_id={cuenta}")


def test_el_estado_dice_los_cupos_que_da_pro(client):
    """La tarjeta de la app enseña lo que da Pro con estos números: tienen
    que ser los mismos que aplican los cupos."""
    import config
    pc = _uid("pc")
    _, token = _registrar(client, pc)
    c = client.post("/pro/estado", json={"device_id": pc},
                    headers={"X-Device-Token": token}).json()["cupos"]
    assert c["escuchar"] == {"gratis": config.RECOGNIZE_FREE_DAILY_CAP,
                             "pro": config.RECOGNIZE_PRO_DAILY_CAP}
    assert c["identificar"] == {"gratis": config.LIMPIAR_AUDD_DIA,
                                "pro": config.LIMPIAR_AUDD_DIA_PRO}
    assert c["portadas"] == {"gratis": config.PORTADA_AUDD_DIA,
                             "pro": config.PORTADA_AUDD_DIA_PRO}
    for v in c.values():
        assert v["pro"] > v["gratis"]


def test_restaurar_tras_borrar_los_datos_lo_pide_a_revenuecat(
        client, monkeypatch):
    """«Borrar mis datos de la nube» borra la compra de aquí; «Restaurar
    compras» en la cuenta nueva llega como un TRANSFER que no muda nada."""
    import pro
    vieja, nueva = _uid("pc"), _uid("pc")
    c_vieja, _ = _registrar(client, vieja)
    c_nueva, _ = _registrar(client, nueva)
    pedidas = []

    def revenuecat(cuenta):
        pedidas.append(cuenta)
        return {"entitlements": {"pro": {
                    "expires_date": None, "product_identifier": "fundador",
                    "purchase_date": "2026-12-08T10:00:00Z"}},
                "non_subscriptions": {"fundador": [{
                    "id": "rc1", "store": "app_store",
                    "store_transaction_id": "o-restaurada",
                    "is_sandbox": False}]}}

    monkeypatch.setattr(pro, "_pedir_a_revenuecat", revenuecat)
    r = _aviso(client, "TRANSFER", c_vieja, transferred_from=[c_vieja],
               transferred_to=[c_nueva])
    assert r == "traspaso:0:rehecha"
    assert pedidas == [c_nueva]
    assert _es_pro(nueva)
    # Y una devolución posterior (con el id de la tienda) la encuentra.
    _aviso(client, "CANCELLATION", c_nueva, cancel_reason="CUSTOMER_SUPPORT",
           original_transaction_id="o-restaurada")
    assert not _es_pro(nueva)

    monkeypatch.setattr(pro, "_pedir_a_revenuecat", lambda c: None)
    otra = _uid("pc")
    c_otra, _ = _registrar(client, otra)
    assert _aviso(client, "TRANSFER", c_vieja, transferred_from=[c_vieja],
                  transferred_to=[c_otra]) == "traspaso:0:sin_revenuecat"
    assert not _es_pro(otra)


# ── Avisos que no llegan en orden, o que hay que repetir (2026-12-26) ────────

_T0 = 1766000000000  # cuándo compró


def _cuando(minutos):
    return _T0 + minutos * 60_000


def test_una_compra_que_llega_tarde_no_deshace_la_devolucion(client):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    _aviso(client, "NON_RENEWING_PURCHASE", cuenta,
           event_timestamp_ms=_cuando(0))
    assert _es_pro(pc)
    _aviso(client, "CANCELLATION", cuenta, cancel_reason="CUSTOMER_SUPPORT",
           event_timestamp_ms=_cuando(30))
    assert not _es_pro(pc)
    # El reintento de un aviso de la compra, con otro id.
    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta,
                  event_timestamp_ms=_cuando(1)) == "llega_tarde"
    assert not _es_pro(pc), "se le devolvió el dinero"
    # Apple anula la devolución (REFUND_REVERSED): vuelve a ser suyo.
    assert _aviso(client, "REFUND_REVERSED", cuenta,
                  event_timestamp_ms=_cuando(60)) == "concedido"
    assert _es_pro(pc)


def test_la_devolucion_puede_llegar_antes_que_la_compra(client):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    assert _aviso(client, "CANCELLATION", cuenta,
                  cancel_reason="CUSTOMER_SUPPORT",
                  event_timestamp_ms=_cuando(30)) == "devuelto:0"
    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta,
                  event_timestamp_ms=_cuando(0)) == "llega_tarde"
    assert not _es_pro(pc)


def test_una_renovacion_que_llega_tarde_no_acorta(client):
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    _aviso(client, "RENEWAL", cuenta, expiration_at_ms=4102444800000,
           event_timestamp_ms=_cuando(100))
    _aviso(client, "INITIAL_PURCHASE", cuenta, expiration_at_ms=1700000000000,
           event_timestamp_ms=_cuando(0))
    assert _es_pro(pc)


@pytest.mark.parametrize("variable,valor,antes,extra", [
    ("PRO_ACEPTA_SANDBOX", "1", "sandbox_ignorado", {"environment": "SANDBOX"}),
    ("PRO_ENTITLEMENT", "Pro Fundador", "otro_derecho",
     {"entitlement_ids": ["Pro Fundador"]}),
])
def test_un_aviso_ignorado_por_una_variable_se_puede_reenviar(
        client, monkeypatch, variable, valor, antes, extra):
    """El paso 6 de la lista de `PAYWALL.md`: probar en sandbox, ver que se
    ignora, encender la variable y reenviarlo desde RevenueCat."""
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    ev = {"id": uuid.uuid4().hex, **extra}
    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta, **ev) == antes
    monkeypatch.setenv(variable, valor)
    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta, **ev) == "concedido"
    assert _es_pro(pc)
    assert _aviso(client, "NON_RENEWING_PURCHASE", cuenta, **ev) == "repetido"


def test_un_traspaso_sin_respuesta_de_revenuecat_se_reintenta(
        client, monkeypatch):
    import pro
    pc = _uid("pc")
    cuenta, _ = _registrar(client, pc)
    monkeypatch.setenv("REVENUECAT_API_KEY", "sk_de_mentira")
    monkeypatch.setattr(pro, "_pedir_a_revenuecat", lambda c: None)
    evento = {"id": uuid.uuid4().hex, "type": "TRANSFER",
              "transferred_from": [_uid("vieja")], "transferred_to": [cuenta],
              "store": "APP_STORE", "environment": "PRODUCTION"}

    def manda():
        return client.post("/pro/revenuecat", json={"event": evento},
                           headers={"Authorization": _AUTH})
    assert manda().status_code == 503, "RevenueCat lo vuelve a mandar"
    assert not _es_pro(pc)
    monkeypatch.setattr(pro, "_pedir_a_revenuecat", lambda c: {
        "entitlements": {"pro": {"product_identifier": "fundador",
                                 "purchase_date": "2026-12-01T00:00:00Z"}},
        "non_subscriptions": {"fundador": [{"store_transaction_id":
                                            _uid("tx"), "store": "app_store"}]}})
    r = manda()
    assert r.status_code == 200 and r.json()["resultado"].endswith("rehecha")
    assert _es_pro(pc)


def test_la_tabla_de_antes_gana_su_columna():
    import sqlite3
    import pro
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE pro_compras (compra_id TEXT PRIMARY KEY,"
                 " user_id TEXT NOT NULL, app_user_id TEXT NOT NULL, producto"
                 " TEXT, tienda TEXT, entorno TEXT, comprada_at TEXT, caduca_at"
                 " TEXT, revocada_at TEXT, nota TEXT, actualizada_at TEXT NOT"
                 " NULL)")
    pro.init_tables(conn)
    pro.init_tables(conn)
    assert "evento_at" in {f[1] for f in conn.execute(
        "PRAGMA table_info(pro_compras)")}

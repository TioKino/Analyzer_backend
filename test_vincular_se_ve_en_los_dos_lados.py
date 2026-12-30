"""Vincular se ve en los DOS aparatos (2026-12-30).

El que da el código no preguntaba nada más: la lista de aparatos solo llegaba
al registrarse, así que un ordenador seguía diciendo «1 dispositivo» con el
móvil ya dentro, y un móvil que daba el código no se enteraba de que el
ordenador se había unido y se quedaba sin su biblioteca. Hoy
`/sync/pending`, que la app ya consulta, dice quién hay en la cuenta.

Y lo que el ordenador siga subiendo después de vincularse sale en esa misma
consulta: es lo que mira la app para acabar de traérselo.
"""
from test_dos_aparatos_no_se_pisan import App, client, vincula  # noqa: F401


def _en_la_cuenta(app):
    r = app.c.get(f"/sync/pending/{app.id}")
    assert r.status_code == 200
    return r.json()


def test_el_que_da_el_codigo_ve_quien_se_ha_unido(client):  # noqa: F811
    pc, movil = App(client, "windows"), App(client, "ios", vieja=False)
    antes = _en_la_cuenta(pc)
    assert [d["device_id"] for d in antes["linked_devices"]] == [pc.id]
    # Al dar el código también: uno más que estos, y es que lo han usado.
    dado = client.post("/sync/link/generate", json={"device_id": pc.id}).json()
    assert dado["linked_devices"] == antes["linked_devices"]

    vincula(pc, movil)

    for app in (pc, movil):
        d = _en_la_cuenta(app)
        assert {x["device_id"] for x in d["linked_devices"]} == {pc.id, movil.id}
        assert d["max_devices"] >= 2
    # Y nadie de otra cuenta.
    otro = App(client, "android")
    assert [x["device_id"] for x in _en_la_cuenta(otro)["linked_devices"]] == [
        otro.id]


def test_lo_que_sigue_subiendo_el_ordenador_le_espera_al_movil(client):  # noqa: F811
    pc, movil = App(client, "windows"), App(client, "ios", vieja=False)
    pc.analiza("a", "b").cierra()
    vincula(pc, movil)
    movil.baja_todo()
    assert set(movil.temas) == {"a", "b"}
    assert _en_la_cuenta(movil)["total"] == 0

    pc.analiza("c", "d", "e").cierra()  # el siguiente lote, ya vinculados
    assert _en_la_cuenta(movil)["total"] == 3
    movil.baja()
    assert set(movil.temas) == {"a", "b", "c", "d", "e"}
    assert _en_la_cuenta(movil)["total"] == 0


def test_y_si_el_codigo_lo_da_el_movil(client):  # noqa: F811
    pc, movil = App(client, "windows"), App(client, "ios", vieja=False)
    pc.analiza("a", "b").cierra()
    assert _en_la_cuenta(movil)["total"] == 0

    vincula(movil, pc)  # el ordenador teclea el código del móvil

    d = _en_la_cuenta(movil)
    assert len(d["linked_devices"]) == 2
    assert d["total"] == 2
    movil.baja()
    assert set(movil.temas) == {"a", "b"}

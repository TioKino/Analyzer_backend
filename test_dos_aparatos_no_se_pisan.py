"""Dos aparatos de una cuenta no se pisan la organización (2026-12-25).

Con el servidor de verdad y dos apps de mentira que hacen lo que hace la app:
la de hasta la 2.11.0 (`vieja`: baja, sustituye lo suyo y sube los seis
bloques) y la que sube primero y confirma lo que ha aplicado. Las dos tienen
que salir bien: los usuarios no actualizan todos a la vez.

Hasta ese día el servidor guardaba el último bloque que llegara. Un móvil que
no había sincronizado pisaba los cues del ordenador al pasar a segundo plano, y
vincular un móvil ya usado vaciaba los cues, favoritos y sesiones del PC.
"""
import copy
import json
import random
import sqlite3
import uuid

import pytest
from fastapi.testclient import TestClient

import main
import sync_endpoints as se
from test_la_fusion_de_los_bloques import (
    _se_ven_todas, carpeta, carpetas, cue, cues, ediciones, favs, ids, sesion,
    sesiones)

TIPOS = se._TIPO_DEL_BLOQUE


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(se, "SYNC_AUTH_SECRET", "")
    return TestClient(main.app)


class App:
    def __init__(self, client, tipo, vieja=True):
        self.c, self.tipo, self.vieja = client, tipo, vieja
        self.id = f"{tipo}-{uuid.uuid4().hex[:10]}"
        self.bloques = {}
        self.temas = {}
        self.sucios = set()
        self.borrados = set()
        r = client.post("/sync/register", json={
            "device_id": self.id, "device_type": tipo})
        assert r.status_code == 200
        self.cuenta = r.json()["user_id"]

    # ── Lo que hace el DJ ──
    def pon(self, **bloques):
        for k, v in bloques.items():
            self.bloques[f"all_{k}"] = copy.deepcopy(v)
        return self

    def analiza(self, *temas, bpm=128):
        for t in temas:
            self.temas[t] = {"track": {"id": t}, "bpm": bpm}
            self.sucios.add(t)
        return self

    def borra(self, *temas):
        for t in temas:
            del self.temas[t]
            self.sucios.discard(t)
            self.borrados.add(t)
        return self

    # ── Lo que hace la app ──
    def _push(self, cambios, **mas):
        r = self.c.post("/sync/push", json={
            "device_id": self.id, "device_type": self.tipo,
            "changes": [{"data_type": t, "item_key": k, "payload": p,
                         "deleted": b} for t, k, p, b in cambios], **mas})
        assert r.status_code == 200, r.text
        return r.json()

    def _los_bloques(self):
        return [(TIPOS[k], k, v, False) for k, v in self.bloques.items()]

    def _los_temas(self):
        cambios = ([("analysis", t, self.temas[t], False)
                    for t in sorted(self.sucios)]
                   + [("analysis", t, {}, True)
                      for t in sorted(self.borrados)])
        self.sucios.clear()
        self.borrados.clear()
        return cambios

    def cierra(self):
        """Al cerrar la app, o al pasar a segundo plano: solo sube."""
        return self._push(self._los_bloques() + self._los_temas())

    def _aplica(self, c):
        k = c["item_key"]
        if k in TIPOS:
            if c["last_device_id"] == self.id and k in self.bloques:
                return  # mi propio eco
            if (self.vieja and self.tipo not in ("ios", "android")
                    and k in ("all_folders", "all_collections")
                    and c["device_type"] in ("ios", "android")
                    and self.bloques.get(k, {}).get(k[4:])):
                return  # carpetas de un móvil, en un PC que ya tiene
            self.bloques[k] = c["payload"]
        elif c["deleted"]:
            if self.tipo in ("ios", "android") or \
                    c["device_type"] not in ("ios", "android"):
                self.temas.pop(k, None)
        else:
            self.temas[k] = c["payload"]

    def baja_todo(self):
        """«Restaurar desde la nube» en la app nueva: la cuenta entera, con
        `offset` de cursor, y lo suyo también se lo aplica (ya va junto con lo
        que acaba de subir)."""
        visto = 0
        while True:
            r = self.c.get(f"/sync/pull/{self.id}?confirmar=true&full=true"
                           f"&limit=3&offset={visto}").json()
            for c in r["changes"]:
                self._aplica({**c, "last_device_id": None})
            visto += len(r["changes"])
            self.c.post("/sync/recibido", json={
                "device_id": self.id, "vistos": [
                    {"clave": c["clave"], "hash": c["hash"]}
                    for c in r["changes"]]})
            if not r["has_more"]:
                return

    def baja(self, llega=True, query=""):
        if self.vieja:
            r = self.c.get(f"/sync/pull/{self.id}{query}").json()
            for c in r["changes"] if llega else []:
                self._aplica(c)
            return r["changes"]
        todos = []
        while True:
            r = self.c.get(f"/sync/pull/{self.id}?confirmar=true&limit=3"
                           + query.replace("?", "&")).json()
            if not llega:
                return r["changes"]
            for c in r["changes"]:
                self._aplica(c)
            todos += r["changes"]
            a = self.c.post("/sync/recibido", json={
                "device_id": self.id, "vistos": [
                    {"clave": c["clave"], "hash": c["hash"]}
                    for c in r["changes"]]})
            assert a.status_code == 200, a.text
            if not r["has_more"]:
                return todos

    def sincroniza(self):
        if self.vieja:
            self.baja()
            self.cierra()
        else:
            self._push(self._los_bloques())
            self.baja()
            self._push(self._los_temas())
        return self

    def pendiente(self):
        r = self.c.get(f"/sync/pending/{self.id}")
        assert r.status_code == 200, r.text
        return r.json()["summary"]


def vincula(pc, movil):
    codigo = pc.c.post("/sync/link/generate",
                       json={"device_id": pc.id}).json()["code"]
    r = pc.c.post("/sync/link/join", json={
        "device_id": movil.id, "code": codigo, "device_type": movil.tipo})
    assert r.status_code == 200, r.text
    movil.cuenta = pc.cuenta


@pytest.fixture(params=["vieja", "nueva", "pc_nuevo", "movil_nuevo"])
def dos(request, client):
    """Un PC y un móvil de la misma cuenta, con las dos versiones de la app."""
    pc = App(client, "windows", vieja=request.param in ("vieja", "movil_nuevo"))
    movil = App(client, "ios", vieja=request.param in ("vieja", "pc_nuevo"))
    vincula(pc, movil)
    return pc, movil


def filas(donde, *args):
    conn = sqlite3.connect(se._DB_PATH)
    try:
        return conn.execute(f"SELECT * FROM sync_items WHERE {donde}",
                            args).fetchall()
    finally:
        conn.close()


# ── C10: el que sube el último ya no lo pisa todo ────────────


def test_un_movil_sin_sincronizar_no_pisa_los_cues_del_pc(dos):
    pc, movil = dos
    pc.pon(cues=cues(cue("a", pad=0)), favorites=favs("t1")).cierra()
    movil.sincroniza()
    pc.pon(cues=cues(cue("a", pad=0), cue("b", pos=5000, pad=1))).cierra()

    movil.pon(favorites=favs("t1", "t2")).cierra()  # y sube también sus cues

    pc.sincroniza()
    assert ids(pc.bloques["all_cues"], "cues") == ["a", "b"]
    assert pc.bloques["all_favorites"] == favs("t1", "t2")
    movil.sincroniza()
    assert movil.bloques == pc.bloques


def test_los_dos_marcan_cues_y_los_dos_los_tienen_todos(dos):
    pc, movil = dos
    pc.pon(cues=cues(cue("a", pad=0))).cierra()
    movil.sincroniza()
    pc.pon(cues=cues(cue("a", pad=0), cue("pc", pos=5, pad=1))).cierra()
    movil.pon(cues=cues(cue("a", pad=0), cue("mv", pos=9, pad=2))).cierra()
    for x in (pc, movil, pc, movil):
        x.sincroniza()
    assert sorted(ids(pc.bloques["all_cues"], "cues")) == ["a", "mv", "pc"]
    assert movil.bloques == pc.bloques


def test_un_borrado_llega_y_no_vuelve(dos):
    """Borrar una sesión en el PC no la resucita el móvil con su lista vieja."""
    pc, movil = dos
    pc.pon(sessions=sesiones(sesion("s1"), sesion("s2"))).cierra()
    movil.sincroniza()
    pc.pon(sessions=sesiones(sesion("s1"))).cierra()
    movil.cierra()
    movil.sincroniza()
    pc.sincroniza()
    assert ids(pc.bloques["all_sessions"], "sessions") == ["s1"]
    assert ids(movil.bloques["all_sessions"], "sessions") == ["s1"]


def test_las_carpetas_del_movil_ya_no_se_pierden(dos):
    """Con la app de antes el PC no se las aplica (y no se le insiste), pero
    tampoco las borra; en cuanto toca sus carpetas las recibe juntas."""
    pc, movil = dos
    pc.pon(folders=carpetas(carpeta("p"))).cierra()
    movil.sincroniza()
    movil.pon(folders=carpetas(carpeta("p"), carpeta("m"))).cierra()
    for x in (pc, movil, pc):
        x.sincroniza()
    assert ids(movil.bloques["all_folders"], "folders") == ["p", "m"]
    assert pc.pendiente() == {}

    del_pc = pc.bloques["all_folders"]
    pc.pon(folders={**del_pc, "folders": del_pc["folders"]
                    + [carpeta("p2")]}).cierra()
    for x in (pc, movil, pc):
        x.sincroniza()
    assert set(ids(pc.bloques["all_folders"], "folders")) == {"p", "m", "p2"}
    assert movil.bloques == pc.bloques


# ── Una descarga que se queda por el camino ──────────────────


def test_una_descarga_que_no_llega_no_borra_lo_de_los_demas(dos):
    """La app agota su espera con una biblioteca grande: el servidor ya se la
    había dado por entregada. Lo siguiente que sube ese aparato no lleva lo
    que nunca recibió, y no es que lo haya borrado."""
    pc, movil = dos
    movil.pon(favorites=favs("m")).cierra()
    pc.pon(favorites=favs("m", "p1", "p2", "p3"),
           cues=cues(cue("a"))).cierra()
    movil.baja(llega=False)
    movil.pon(favorites=favs("m", "m2")).cierra()
    pc.sincroniza()
    assert pc.bloques["all_favorites"]["ids"] == ["m", "p1", "p2", "p3", "m2"]
    movil.sincroniza()
    assert movil.bloques == pc.bloques


def test_a_un_aparato_nuevo_tampoco(dos):
    pc, movil = dos
    pc.pon(favorites=favs(*(f"p{i}" for i in range(50)))).cierra()
    movil.baja(llega=False)
    movil.pon(favorites=favs("m")).cierra()
    pc.sincroniza()
    assert len(pc.bloques["all_favorites"]["ids"]) == 51


def test_una_biblioteca_que_no_llego_sale_otra_vez(client):
    """El segundo ordenador agota los 30 s de espera. Hasta ese día el servidor
    no volvía a mandarle nada y decía «sincronizado» con la biblioteca vacía."""
    pc, otro = App(client, "windows"), App(client, "macos-dmg")
    vincula(pc, otro)
    pc.analiza(*(f"t{i}" for i in range(30))).pon(favorites=favs("t1")).cierra()
    otro.baja(llega=False)
    assert otro.temas == {}
    otro.sincroniza()  # el DJ vuelve a pulsar
    assert len(otro.temas) == 30 and otro.bloques == pc.bloques
    assert otro.baja() == []

    # Con algo ya bajado, solo sale lo de la última vez.
    pc.analiza("t1", "t99", bpm=130).cierra()
    otro.baja(llega=False)
    assert sorted(c["item_key"] for c in otro.baja()) == ["t1", "t99"]


def test_y_si_lo_dice_un_bloque_tambien(client):
    """Entre la descarga perdida y la siguiente, la app se cierra y sube: lo
    que sube no lleva lo que se le mandó."""
    pc, otro = App(client, "windows"), App(client, "macos-dmg")
    vincula(pc, otro)
    otro.pon(favorites=favs("mio")).cierra()
    pc.analiza("t1", "t2").pon(favorites=favs("mio", "t1", "t2")).cierra()
    otro.baja(llega=False)
    otro.pon(favorites=favs("mio", "otro")).cierra()
    otro.sincroniza()
    assert set(otro.temas) == {"t1", "t2"}
    assert set(otro.bloques["all_favorites"]["ids"]) == {
        "mio", "otro", "t1", "t2"}


def test_no_se_insiste_mas_de_dos_veces(client):
    """Uno que se lo aplica y no tiene nada que subir no se baja la biblioteca
    en cada sincronización."""
    pc, otro = App(client, "windows"), App(client, "macos-dmg")
    vincula(pc, otro)
    pc.analiza("t1").cierra()
    assert [len(otro.baja()) for _ in range(5)] == [1, 1, 1, 0, 0]


def test_lo_que_aun_no_ha_subido_no_se_lo_pisa_una_repeticion(client):
    """La descarga llegó y lo que falló fue la subida: sus cues ya llevan un
    cambio más, y un cliente viejo se aplicaría encima el bloque repetido."""
    pc, otro = App(client, "windows"), App(client, "macos-dmg")
    vincula(pc, otro)
    otro.pon(cues=cues(cue("a"))).cierra()
    pc.pon(cues=cues(cue("a"), cue("b", pos=2))).cierra()
    otro.baja()
    otro.pon(cues=cues(cue("a"), cue("b", pos=2), cue("mio", pos=3)))
    otro.sincroniza()
    assert ids(otro.bloques["all_cues"], "cues") == ["a", "b", "mio"]


def test_con_confirmar_lo_que_no_se_confirma_se_vuelve_a_mandar(client):
    pc, movil = App(client, "windows"), App(client, "ios", vieja=False)
    vincula(pc, movil)
    pc.analiza(*(f"t{i}" for i in range(7))).pon(favorites=favs("t1")).cierra()
    assert len(movil.baja(llega=False)) == 3
    assert len(movil.baja()) == 8
    assert len(movil.temas) == 7
    assert movil.baja() == []


def test_lo_que_se_deja_sin_confirmar_no_para_las_paginas(client):
    """Un bloque que el DJ ha tocado mientras se bajaba no se aplica ni se
    confirma: `offset` lo salta y sigue por el siguiente."""
    pc, movil = App(client, "windows"), App(client, "ios", vieja=False)
    vincula(pc, movil)
    pc.pon(favorites=favs("t1")).analiza("t1", "t2", "t3").cierra()
    vistos, saltados = [], 0
    for _ in range(10):
        r = client.get(f"/sync/pull/{movil.id}?confirmar=true&limit=1"
                       f"&offset={saltados}").json()
        for c in r["changes"]:
            vistos.append(c["item_key"])
            if c["item_key"] == "all_favorites":
                saltados += 1
                continue
            client.post("/sync/recibido", json={
                "device_id": movil.id,
                "vistos": [{"clave": c["clave"], "hash": c["hash"]}]})
        if not r["has_more"]:
            break
    assert sorted(vistos) == ["all_favorites", "t1", "t2", "t3"]
    assert movil.pendiente() == {"favorite_initial": 1}


@pytest.mark.parametrize("cambia", [False, True])
def test_confirmar_tarde_dice_lo_que_tenia_entonces(client, cambia):
    """El «recibido» de un bloque se corta y la app lo repite antes de su
    siguiente subida. Si entretanto otro aparato ha quitado algo, no vuelve."""
    pc, movil = (App(client, "windows", vieja=False),
                 App(client, "ios", vieja=False))
    pc.pon(favorites=favs("a", "b"))
    pc.sincroniza()
    vincula(pc, movil)
    llega = client.get(f"/sync/pull/{movil.id}?confirmar=true").json()
    for c in llega["changes"]:
        movil._aplica(c)
    assert movil.bloques["all_favorites"] == {"ids": ["a", "b"]}
    if cambia:
        pc.pon(favorites=favs("a"))
        pc.sincroniza()

    recibido = {"device_id": movil.id, "vistos": [
        {"clave": c["clave"], "hash": c["hash"]} for c in llega["changes"]]}
    assert client.post("/sync/recibido", json=recibido).status_code == 200
    movil.pon(favorites=favs("a", "b", "c"))
    movil.sincroniza()
    pc.sincroniza()

    quedan = {"a", "c"} if cambia else {"a", "b", "c"}
    assert set(pc.bloques["all_favorites"]["ids"]) == quedan
    assert set(movil.bloques["all_favorites"]["ids"]) == quedan
    # Y repetirla otra vez, ya vieja, no echa nada atrás.
    client.post("/sync/recibido", json=recibido)
    movil.pon(favorites=favs("a"))
    movil.sincroniza()
    pc.sincroniza()
    assert pc.bloques["all_favorites"] == {"ids": ["a"]}
    assert se._get_conn().execute(
        "SELECT device_id, item_key FROM bloques_servidos "
        "WHERE device_id IN (?, ?)", (pc.id, movil.id)).fetchall() == []


def test_confirmar_lo_de_otra_cuenta_no_hace_nada(client):
    pc, otro = App(client, "windows"), App(client, "windows")
    pc.pon(favorites=favs("t1")).cierra()
    r = client.post("/sync/recibido", json={
        "device_id": otro.id, "vistos": [
            {"clave": f"{pc.cuenta}|favorite|all_favorites", "hash": "x"}]})
    assert r.json() == {"apuntados": 0}
    assert client.post("/sync/recibido", json={
        "device_id": "nadie", "vistos": []}).status_code == 403


# ── S1: vincular un móvil que ya se había usado ──────────────


@pytest.mark.parametrize("vieja", [True, False])
def test_vincular_un_movil_usado_no_vacia_el_pc(client, vieja):
    """El caso que se reprodujo: el móvil había sincronizado dos veces por su
    cuenta y tenía sus listas vacías en el servidor. Al vincularlo, el PC las
    recibía como novedades y sustituía con ellas las suyas."""
    pc, movil = App(client, "windows", vieja), App(client, "ios", vieja)
    pc.pon(cues=cues(cue("a")), favorites=favs("t1", "t2"),
           sessions=sesiones(sesion("s", "t1")),
           overrides=ediciones(t1={"energy": 8}),
           folders=carpetas(carpeta("p"), temas={"t1": ["p"]}))
    pc.analiza("t1", "t2").cierra()
    antes = copy.deepcopy(pc.bloques)
    movil.pon(cues=cues(), favorites=favs(), sessions=sesiones(),
              overrides=ediciones()).cierra()

    vincula(pc, movil)

    pc.sincroniza()
    assert pc.bloques == antes
    movil.sincroniza()
    assert movil.bloques == antes
    assert set(movil.temas) == {"t1", "t2"}


@pytest.mark.parametrize("vieja", [True, False])
def test_y_lo_que_tenia_el_movil_llega_al_pc(client, vieja):
    pc, movil = App(client, "windows", vieja), App(client, "ios", vieja)
    pc.pon(favorites=favs("t1"), cues=cues(cue("a"))).analiza("t1").cierra()
    movil.pon(favorites=favs("m1"), cues=cues(cue("b", tema="m1")))
    movil.analiza("m1").cierra()
    vincula(pc, movil)
    for x in (pc, movil, pc):
        x.sincroniza()
    assert set(pc.temas) == {"t1", "m1"}
    assert pc.bloques["all_favorites"] == favs("t1", "m1")
    assert ids(pc.bloques["all_cues"], "cues") == ["a", "b"]
    assert movil.bloques == pc.bloques and set(movil.temas) == set(pc.temas)


def test_vincular_no_deja_claves_de_la_cuenta_vieja(client):
    pc, movil = App(client, "windows"), App(client, "ios")
    movil.pon(favorites=favs("m1")).analiza("m1", "t1").cierra()
    pc.pon(favorites=favs("t1")).analiza("t1").cierra()
    vincula(pc, movil)
    claves = [f[0] for f in filas("user_id = ?", pc.cuenta)]
    assert sorted(claves) == sorted([
        f"{pc.cuenta}|favorite|all_favorites",
        f"{pc.cuenta}|analysis|m1", f"{pc.cuenta}|analysis|t1"])


def test_lo_que_trajo_el_movil_se_puede_borrar(client):
    """La clave vieja hacía de cada borrado una fila nueva: el tema seguía
    vivo en la otra, y ni publicar lo quitaba."""
    pc, movil = App(client, "windows"), App(client, "ios")
    movil.analiza("m1", "m2").cierra()
    vincula(pc, movil)
    pc.sincroniza()
    pc.borra("m1").cierra()
    assert [f[4] for f in filas("item_key = 'm1' AND user_id = ?",
                                pc.cuenta)] == [1]
    client.post("/sync/publish", json={
        "device_id": pc.id, "device_type": "windows", "track_ids": [],
        "apply": True})
    assert filas("user_id = ? AND data_type = 'analysis' AND deleted = 0",
                 pc.cuenta) == []
    movil.sincroniza()
    assert movil.temas == {}


def test_el_mismo_tema_en_los_dos_se_queda_el_del_pc(client):
    pc, movil = App(client, "windows"), App(client, "ios")
    movil.analiza("t1", bpm=64).cierra()
    pc.analiza("t1", bpm=128).cierra()
    vincula(pc, movil)
    pc.sincroniza()
    movil.sincroniza()
    assert pc.temas["t1"]["bpm"] == movil.temas["t1"]["bpm"] == 128


# ── La limpieza de la app de hasta la 2.11.0 ─────────────────


def test_un_movil_sin_los_temas_no_vacia_los_favoritos_del_pc(client):
    """Al arrancar, la app quitaba de favoritos y sesiones los temas que no
    tenía. Un móvil recién vinculado aún no los tiene."""
    pc, movil = App(client, "windows"), App(client, "ios")
    pc.pon(favorites=favs("t1", "t2"), sessions=sesiones(sesion("s", "t1")))
    pc.analiza("t1", "t2").cierra()
    vincula(pc, movil)
    movil.baja(query="?full=true&types=session,favorite")  # la reparación
    movil.pon(favorites=favs(), sessions=sesiones(sesion("s"))).cierra()
    pc.sincroniza()
    assert pc.bloques["all_favorites"] == favs("t1", "t2")
    assert pc.bloques["all_sessions"]["sessions"][0]["trackIds"] == ["t1"]


def test_pero_quitar_un_favorito_que_si_tiene_llega(dos):
    pc, movil = dos
    pc.pon(favorites=favs("t1", "t2")).analiza("t1", "t2").cierra()
    movil.sincroniza()
    movil.pon(favorites=favs("t2")).cierra()
    pc.sincroniza()
    assert pc.bloques["all_favorites"] == favs("t2")


def test_el_movil_no_resucita_lo_que_borro_el_pc(dos):
    """Lo que sube suele ser un retoque automático (el ISRC, la portada)."""
    pc, movil = dos
    pc.analiza("t1", "t2").cierra()
    movil.sincroniza()
    pc.borra("t1").cierra()
    movil.analiza("t1", bpm=127).cierra()
    pc.sincroniza()
    assert set(pc.temas) == {"t2"}
    movil.sincroniza()
    assert set(movil.temas) == {"t2"}
    # Volver a añadir el fichero en el móvil, sabiéndolo, sí.
    movil.analiza("t1").cierra()
    pc.sincroniza()
    assert set(pc.temas) == {"t1", "t2"}


# ── Borrar un tema en el móvil lo quita del móvil ────────────


@pytest.fixture
def con_un_tema(dos):
    """El tema `t1` en los dos, con todo lo que le puso el DJ en el PC."""
    pc, movil = dos
    pc.analiza("t1", "t2").pon(
        overrides=ediciones(t1={"title": "Mío"}, t2={"title": "Otro"}),
        cues=cues(cue("a", "t1")), favorites=favs("t1", "t2"),
        sessions=sesiones(sesion("s1", "t1", "t2"))).cierra()
    movil.sincroniza()
    assert set(movil.temas) == {"t1", "t2"}
    return pc, movil


def test_borrar_en_el_movil_no_toca_lo_del_ordenador(con_un_tema):
    """La app de hasta la 2.11.0 quitaba con él sus ediciones y el favorito, y
    al reiniciar, su sitio en las sesiones; un mes después, los cues."""
    pc, movil = con_un_tema
    antes = copy.deepcopy(pc.bloques)
    movil.borra("t1").pon(
        overrides=ediciones(t2={"title": "Otro"}), cues=cues(),
        favorites=favs("t2"), sessions=sesiones(sesion("s1", "t2"))).cierra()

    pc.sincroniza()
    assert set(pc.temas) == {"t1", "t2"}
    assert pc.bloques == antes
    movil.sincroniza()
    assert set(movil.temas) == {"t2"}
    # Un ordenador nuevo recibe el tema: en la cuenta sigue vivo.
    otro = App(pc.c, "macos-dmg", vieja=pc.vieja)
    vincula(pc, otro)
    otro.sincroniza()
    assert set(otro.temas) == {"t1", "t2"}


def test_y_no_vuelve_al_movil_porque_el_pc_lo_retoque(con_un_tema):
    pc, movil = con_un_tema
    movil.borra("t1").cierra()
    pc.analiza("t1", "t2", bpm=127).cierra()
    assert movil.pendiente() == {"analysis_modified": 1}
    movil.sincroniza()
    assert set(movil.temas) == {"t2"}
    assert filas("item_key = 't1' AND deleted = 0")


def test_recuperarlo_en_el_movil_le_da_lo_ultimo(con_un_tema):
    pc, movil = con_un_tema
    movil.borra("t1").cierra()
    pc.analiza("t1", bpm=127).cierra()
    movil.analiza("t1")  # sale de la papelera, como estaba
    movil.cierra()
    movil.sincroniza()
    assert movil.temas["t1"]["bpm"] == 127
    pc.sincroniza()
    assert pc.temas["t1"]["bpm"] == 127, "no pisa lo del PC con lo de antes"


def test_si_el_pc_lo_borro_despues_volver_a_anadirlo_lo_trae(con_un_tema):
    pc, movil = con_un_tema
    movil.borra("t1").cierra()
    pc.borra("t1").cierra()
    movil.analiza("t1").cierra()
    pc.sincroniza()
    assert set(pc.temas) == {"t1", "t2"}


def test_restaurar_desde_la_nube_lo_devuelve_al_movil(client):
    pc = App(client, "windows", vieja=False)
    movil = App(client, "ios", vieja=False)
    vincula(pc, movil)
    pc.analiza("t1").sincroniza()
    movil.sincroniza()
    movil.borra("t1").sincroniza()
    assert movil.pendiente() == {}
    movil.baja_todo()
    assert set(movil.temas) == {"t1"}
    # Y vuelve a recibir lo que cambie.
    pc.analiza("t1", bpm=127).sincroniza()
    movil.sincroniza()
    assert movil.temas["t1"]["bpm"] == 127


def test_lo_que_solo_tiene_el_movil_se_borra_de_verdad(dos):
    pc, movil = dos
    movil.analiza("t9").cierra()  # el PC no ha llegado a verlo
    movil.borra("t9").cierra()
    pc.sincroniza()
    assert pc.temas == {}


@pytest.mark.parametrize("vieja", [True, False])
def test_un_movil_solo_borra_para_siempre(client, vieja):
    movil = App(client, "android", vieja=vieja)
    movil.analiza("t1").pon(
        overrides=ediciones(t1={"title": "Mío"})).sincroniza()
    movil.borra("t1").pon(overrides=ediciones()).sincroniza()
    assert filas("item_key = 't1' AND deleted = 1")
    pc = App(client, "windows", vieja=vieja)
    vincula(movil, pc)
    pc.sincroniza()
    assert pc.temas == {}
    assert pc.bloques["all_overrides"] == ediciones()


# ── «La buena es esta» ───────────────────────────────────────


def test_publicar_sustituye_la_organizacion(dos):
    pc, movil = dos
    pc.pon(folders=carpetas(carpeta("p")), favorites=favs("t1")).cierra()
    movil.sincroniza()
    movil.pon(folders=carpetas(carpeta("p"), carpeta("fantasma")),
              favorites=favs("t1", "t9")).cierra()

    pc._push(pc._los_bloques())  # lo que hace la app justo antes
    r = client_publica(pc)
    assert r["organizacion"] == 2

    movil.sincroniza()
    pc.sincroniza()
    for x in (pc, movil):
        assert ids(x.bloques["all_folders"], "folders") == ["p"]
        assert x.bloques["all_favorites"] == favs("t1")


def client_publica(pc):
    return pc.c.post("/sync/publish", json={
        "device_id": pc.id, "device_type": pc.tipo,
        "track_ids": sorted(pc.temas), "apply": True}).json()


def test_publicar_avisa_a_los_demas_de_lo_que_quita(client):
    """`/sync/pending` no contaba lo que quitaba una publicación (se borraba la
    ficha de «visto»), y la nube del móvil no se ponía naranja."""
    pc, movil = App(client, "windows"), App(client, "ios")
    vincula(pc, movil)
    pc.analiza("t1", "t2", "t3").cierra()
    movil.sincroniza()
    pc.borra("t1", "t2")
    pc.borrados.clear()  # un PC formateado: no sabe qué había
    assert client_publica(pc)["would_delete"] == 2
    assert movil.pendiente() == {"analysis_removed": 2}
    movil.sincroniza()
    assert set(movil.temas) == {"t3"}


def test_rechazar_los_cambios_del_movil(client):
    pc, movil = (App(client, "windows", vieja=False),
                 App(client, "ios", vieja=False))
    vincula(pc, movil)
    pc.pon(favorites=favs("t1")).analiza("t1").cierra()
    movil.sincroniza()
    movil.pon(favorites=favs("t1", "no")).analiza("no").cierra()
    assert pc.pendiente() == {"favorite_added": 1, "analysis_initial": 1}

    pc._push(pc._los_bloques(), sustituye=True)
    client.post("/sync/recibido", json={
        "device_id": pc.id, "rechaza_los_temas": True})

    assert pc.pendiente() == {}
    assert pc.baja() == []
    movil.sincroniza()
    assert movil.bloques["all_favorites"] == favs("t1")


# ── Un aparato que perdió lo suyo y vuelve ───────────────────


def test_volver_de_un_borrado_total_no_borra_a_los_demas(client):
    """El borrado total es solo de ese aparato. Antes de recuperar lo de la
    nube, el DJ importa una carpeta: lo que sube no lleva nada de lo de antes,
    y el servidor sabe que ese aparato lo tuvo."""
    pc, movil = (App(client, "windows", vieja=False),
                 App(client, "ios", vieja=False))
    vincula(pc, movil)
    pc.pon(favorites=favs("t1", "t2"), cues=cues(cue("a")),
           folders=carpetas(carpeta("vieja"), temas={"t1": ["vieja"]}),
           sessions=sesiones(sesion("s", "t1")))
    pc.analiza("t1", "t2").cierra()
    movil.sincroniza()
    antes = copy.deepcopy(movil.bloques)

    pc.bloques, pc.temas = {}, {}
    pc.pon(folders=carpetas(carpeta("nueva")), favorites=favs())
    # Lo que hace la app al reanudar: sube lo que tenga ALGO, dice que lo que
    # falta no es un borrado, y se baja la cuenta entera.
    pc._push([b for b in pc._los_bloques() if b[1] != "all_favorites"],
             sin_base=True)
    pc.baja_todo()

    assert set(ids(pc.bloques["all_folders"], "folders")) == {"vieja", "nueva"}
    for k in ("all_favorites", "all_cues", "all_sessions"):
        assert pc.bloques[k] == antes[k]
    assert set(pc.temas) == {"t1", "t2"}

    # Y desde ahí es uno más: lo que quita, lo quita.
    pc.pon(favorites=favs("t2")).cierra()
    movil.sincroniza()
    assert movil.bloques == pc.bloques
    assert movil.bloques["all_favorites"] == favs("t2")


def test_sin_decirlo_si_que_se_toma_por_un_borrado(client):
    """Lo que evita `sin_base`: con la base de siempre, lo que falta es que se
    ha quitado, que es lo normal en un aparato que no ha perdido nada."""
    pc, movil = App(client, "windows"), App(client, "ios")
    vincula(pc, movil)
    pc.pon(folders=carpetas(carpeta("vieja"))).cierra()
    movil.sincroniza()
    pc.pon(folders=carpetas(carpeta("nueva"))).cierra()
    movil.sincroniza()
    assert ids(movil.bloques["all_folders"], "folders") == ["nueva"]


def test_el_servidor_dice_que_junta(client):
    """La app lo mira antes de sincronizar: con un servidor de antes no puede
    subir primero, porque allí subir es sustituir lo de los demás."""
    pc = App(client, "windows")
    assert client.get(f"/sync/pending/{pc.id}").json()["junta"] is True
    assert client.get(f"/sync/pull/{pc.id}").json()["junta"] is True
    assert pc.pon(favorites=favs("t1")).cierra()["junta"] is True


# ── Lo que ya estaba roto cuando llegó esto ──────────────────


def _como_antes(fusion=0):
    """Las filas que dejaba el servidor hasta el 2026-12-25."""
    conn = sqlite3.connect(se._DB_PATH)
    conn.execute("UPDATE sync_items SET fusion = ?", (fusion,))
    conn.commit()
    conn.close()


@pytest.mark.parametrize("vieja", [True, False])
def test_lo_que_un_movil_piso_antes_se_rescata(client, vieja):
    pc, movil = App(client, "windows", vieja), App(client, "ios", vieja)
    vincula(pc, movil)
    pc.pon(cues=cues(cue("a"), cue("b", pos=5))).cierra()
    # El móvil sube encima su lista de la semana pasada, con el código viejo.
    movil.pon(cues=cues(cue("a"), cue("m", pos=9)))
    movil._push(movil._los_bloques(), sustituye=True)
    _como_antes()

    pc.sincroniza()
    assert sorted(ids(pc.bloques["all_cues"], "cues")) == ["a", "b", "m"]
    movil.sincroniza()
    assert movil.bloques == pc.bloques


def _vincula_como_antes(pc, movil):
    """`_migrate_abandoned_account` hasta el 2026-12-25: cambiaba `user_id` y
    dejaba la clave."""
    conn = sqlite3.connect(se._DB_PATH)
    conn.execute("UPDATE user_devices SET user_id = ? WHERE device_id = ?",
                 (pc.cuenta, movil.id))
    conn.execute("UPDATE sync_items SET user_id = ? WHERE user_id = ?",
                 (pc.cuenta, movil.cuenta))
    conn.commit()
    conn.close()
    movil.cuenta = pc.cuenta


def test_las_claves_sueltas_se_arreglan(client):
    pc, movil = App(client, "windows"), App(client, "ios")
    pc.pon(favorites=favs("t1")).analiza("t1", "los_dos").cierra()
    movil.pon(favorites=favs("m1")).analiza("m1", "los_dos").cierra()
    _vincula_como_antes(pc, movil)

    assert se.arreglar_claves_sueltas() >= 3
    assert se.arreglar_claves_sueltas() == 0

    claves = [f[0] for f in filas("user_id = ?", pc.cuenta)]
    assert len(claves) == 4 and all(
        k.startswith(f"{pc.cuenta}|") for k in claves)
    for x in (pc, movil, pc):
        x.sincroniza()
    assert pc.bloques["all_favorites"] == favs("t1", "m1")
    assert set(pc.temas) == set(movil.temas) == {"t1", "m1", "los_dos"}


def test_un_bloque_suelto_que_el_pc_ya_se_bajo_no_vuelve(client):
    """El daño ya está hecho y el DJ puede haber limpiado después: juntarlo
    otra vez le devolvería lo que quitó."""
    pc, movil = App(client, "windows"), App(client, "ios")
    pc.pon(favorites=favs("t1")).cierra()
    movil.pon(favorites=favs("m1", "m2")).cierra()
    _vincula_como_antes(pc, movil)
    pc.baja()
    pc.pon(favorites=favs("m2")).cierra()
    assert se.arreglar_claves_sueltas() >= 1
    pc.sincroniza()
    assert pc.bloques["all_favorites"] == favs("m2")


# ── /sync/pending, y lo que ya no se guarda ──────────────────


def test_pendiente_cuenta_por_tipos(dos):
    pc, movil = dos
    pc.pon(cues=cues(cue("a"), cue("b", pos=2)),
           folders=carpetas(carpeta("p"), temas={"t1": ["p"]}),
           overrides=ediciones(t1={"energy": 1})).analiza("t1", "t2").cierra()
    assert movil.pendiente() == {
        "cue_initial": 2, "folder_initial": 1, "override_initial": 1,
        "analysis_initial": 2}
    movil.sincroniza()
    assert movil.pendiente() == {}

    pc.pon(cues=cues(cue("a", pos=7, tocado="2026-02-02"), cue("c", pos=3)),
           folders=carpetas(carpeta("p"), temas={"t2": ["p"]}),
           overrides=ediciones(t1={"energy": 2}))
    pc.analiza("t1", bpm=130).borra("t2").cierra()
    assert movil.pendiente() == {
        "cue_added": 1, "cue_removed": 1, "cue_modified": 1,
        "folder_modified": 1, "override_modified": 1,
        "analysis_modified": 1, "analysis_removed": 1}


def test_un_tema_que_nunca_tuvo_y_ya_esta_borrado_no_es_novedad(client):
    pc, movil = App(client, "windows"), App(client, "ios")
    pc.analiza("t1").cierra()
    pc.borra("t1").cierra()
    vincula(pc, movil)
    assert movil.pendiente() == {}


def test_de_un_analisis_no_se_guarda_otra_copia(client):
    pc, movil = App(client, "windows"), App(client, "ios")
    vincula(pc, movil)
    pc.analiza("t1").pon(favorites=favs("t1")).cierra()
    movil.sincroniza()
    conn = sqlite3.connect(se._DB_PATH)
    copias = dict(conn.execute(
        "SELECT item_key, payload FROM device_seen WHERE device_id = ?",
        (movil.id,)).fetchall())
    assert copias[f"{pc.cuenta}|analysis|t1"] is None
    assert json.loads(copias[f"{pc.cuenta}|favorite|all_favorites"]) == \
        favs("t1")

    # Las de antes se quitan solas, y solo esas.
    conn.execute("UPDATE device_seen SET payload = '{}' "
                 "WHERE item_key LIKE '%|analysis|%'")
    conn.commit()
    assert se.soltar_copias_de_analisis(pausa_s=0) >= 1
    assert conn.execute(
        "SELECT COUNT(*) FROM device_seen WHERE payload IS NOT NULL "
        "AND item_key LIKE '%|analysis|%' "
        "AND item_key NOT LIKE '%|all_analysis'").fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM device_seen WHERE payload IS NOT NULL "
        "AND device_id = ?", (movil.id,)).fetchone()[0] == 1
    conn.close()
    assert movil.pendiente() == {}


def test_los_tipos_compartidos_entre_todos_ya_no_viajan(client):
    """Lo que subía cualquiera con uno de estos tipos lo descargaban los
    aparatos de todas las cuentas."""
    uno, otro = App(client, "windows"), App(client, "windows")
    r = uno._push([(t, "x", {"basura": "x" * 100}, False)
                   for t in se.COLLECTIVE_DATA_TYPES])
    assert (r["synced"], r["skipped"]) == (0, 3)
    assert filas("data_type IN ('cue_memory', 'collective_notes', "
                 "'manual_edits')") == []
    assert otro.baja() == []


def test_un_bloque_que_revienta_al_juntarse_se_guarda_como_antes(client):
    pc = App(client, "windows")
    movil = App(client, "ios")
    vincula(pc, movil)
    pc._push([("favorite", "all_favorites", {"ids": [{"no": "es"}]}, False)])
    movil._push([("favorite", "all_favorites", {"ids": [["ni"]]}, False)])
    r = client.get(f"/sync/pull/{pc.id}").json()["changes"]
    assert [c["payload"] for c in r] == [{"ids": [["ni"]]}]


# ── Cualquier orden ──────────────────────────────────────────


@pytest.mark.parametrize("semilla", range(12))
def test_tres_aparatos_en_cualquier_orden_acaban_iguales(client, semilla):
    """Tres aparatos (mezcla de versiones) que ponen y quitan cosas y
    sincronizan cuando toca, con descargas que se pierden. Al final los tres
    tienen lo mismo, no falta nada que nadie quitara y no vuelve nada."""
    r = random.Random(semilla)
    aparatos = [App(client, "windows", vieja=r.random() < .5),
                App(client, "ios", vieja=r.random() < .5),
                App(client, "macos-dmg", vieja=r.random() < .5)]
    for otro in aparatos[1:]:
        vincula(aparatos[0], otro)
    for x in aparatos:
        x.pon(favorites=favs(), cues=cues(), sessions=sesiones())
        x.sincroniza()
    puestos, quitados = set(), set()
    n = 0
    for _ in range(60):
        x = r.choice(aparatos)
        for _ in range(r.randint(1, 3)):
            n += 1
            f, c, s = (x.bloques[k] for k in (
                "all_favorites", "all_cues", "all_sessions"))
            que = r.random()
            if que < .3:
                f["ids"].append(f"f{n}")
                puestos.add(f"f{n}")
            elif que < .4 and f["ids"]:
                quitados.add(f["ids"].pop(r.randrange(len(f["ids"]))))
            elif que < .6:
                c["cues"].append(cue(f"c{n}", f"t{r.randint(0, 9)}", n))
                puestos.add(f"c{n}")
            elif que < .7 and c["cues"]:
                quitados.add(c["cues"].pop(r.randrange(len(c["cues"])))["id"])
            elif que < .8:
                s["sessions"].append(sesion(f"s{n}"))
                puestos.add(f"s{n}")
            elif s["sessions"]:
                r.choice(s["sessions"])["trackIds"].append(f"f{n}x")
                puestos.add(f"f{n}x")
        x.cierra()
        que = r.random()
        if que < .5:
            x.sincroniza()
        elif que < .6:
            x.baja(llega=False)
            x.cierra()
    for _ in range(3):
        for x in aparatos:
            x.sincroniza()

    def todo(x):
        return set(x.bloques["all_favorites"]["ids"]) | {
            c["id"] for c in x.bloques["all_cues"]["cues"]} | {
            s["id"] for s in x.bloques["all_sessions"]["sessions"]} | {
            t for s in x.bloques["all_sessions"]["sessions"]
            for t in s["trackIds"]}

    final = todo(aparatos[0])
    assert aparatos[1].bloques == aparatos[0].bloques
    assert aparatos[2].bloques == aparatos[0].bloques
    assert puestos - quitados <= final, "se ha perdido algo"
    assert not (quitados & final), "ha vuelto algo que se quitó"


def test_dos_mac_con_las_carpetas_del_mismo_disco(client):
    uno = App(client, "macos-dmg", vieja=False)
    otro = App(client, "macos-dmg", vieja=False)
    vincula(uno, otro)
    uno.pon(folders=carpetas(carpeta("r1", "Música"), carpeta("t1", "Techno",
                                                              "r1"),
                             temas={"x": ["t1"]})).cierra()
    otro.pon(folders=carpetas(carpeta("r2", "Música"), carpeta(
        "t2", "Techno", "r2"), temas={"x": ["t2"]}))
    for x in (otro, uno, otro):
        x.sincroniza()
    assert uno.bloques == otro.bloques
    _se_ven_todas(uno.bloques["all_folders"])
    assert [c["name"] for c in uno.bloques["all_folders"]["folders"]] == \
        ["Música", "Techno"]

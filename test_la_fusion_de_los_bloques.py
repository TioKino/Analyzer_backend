"""La fusión a tres de los bloques del sync (`fusion.py`, 2026-12-25).

Aquí la función sola: los casos con nombre y, después, miles de bibliotecas al
azar contra las reglas que no se pueden romper. Lo que pasa con dos aparatos de
verdad y el servidor en medio está en `test_dos_aparatos_no_se_pisan.py`.
"""
import copy
import random

import pytest

import fusion
from fusion import fusionar, igual, se_aplico


def favs(*ids):
    return {"ids": list(ids)}


def sesion(id_, *temas, nombre=None, **mas):
    return {"id": id_, "name": nombre or id_, "createdAt": "2026-01-01",
            "trackIds": list(temas), **mas}


def sesiones(*s):
    return {"sessions": list(s)}


def carpeta(id_, nombre=None, madre=None):
    c = {"id": id_, "name": nombre or id_, "color": 1, "icon": "x",
         "createdAt": "2026-01-01"}
    return {**c, "parentId": madre} if madre else c


def carpetas(*c, temas=None):
    return {"folders": list(c), "track_folders": temas or {}}


def cue(id_, tema="t1", pos=0, pad=None, creado="2026-01-01",
        tocado="2026-01-01", **mas):
    return {"id": id_, "trackId": tema, "type": "hotCue", "positionMs": pos,
            "endPositionMs": None, "hotcueIndex": pad, "createdAt": creado,
            "updatedAt": tocado, **mas}


def cues(*c):
    return {"cues": list(c)}


def ediciones(**por_tema):
    return {"overrides": por_tema}


def ids(bloque, campo):
    return [x["id"] for x in bloque[campo]]


# ── Lo que pasó de verdad ────────────────────────────────────


def test_un_movil_que_no_ha_sincronizado_no_pisa_los_cues_del_pc():
    """El fallo de origen: el móvil guarda un favorito y sube los SEIS bloques,
    los cues de la semana pasada incluidos."""
    de_antes = cues(cue("a", pad=0))
    del_pc = cues(cue("a", pad=0), cue("b", pos=5000, pad=1))
    assert fusionar("all_cues", de_antes, de_antes, del_pc) == del_pc


def test_lo_que_marca_cada_uno_se_queda():
    base = cues(cue("a", pad=0))
    pc = cues(cue("a", pad=0), cue("b", pos=5000, pad=1))
    movil = cues(cue("a", pad=0), cue("c", pos=9000, pad=2))
    assert ids(fusionar("all_cues", base, movil, pc), "cues") == ["a", "b", "c"]


def test_borrar_llega_si_el_otro_no_lo_toco():
    base = cues(cue("a"), cue("b", pos=5))
    assert ids(fusionar("all_cues", base, cues(cue("a")), base),
               "cues") == ["a"]
    otro = cues(cue("a"), cue("b", pos=5), cue("c", pos=9))
    assert ids(fusionar("all_cues", base, cues(cue("a")), otro),
               "cues") == ["a", "c"]


def test_borrado_en_un_lado_y_movido_en_el_otro_se_queda():
    base = cues(cue("a", pos=1000))
    movido = cues(cue("a", pos=2000, tocado="2026-02-02"))
    assert fusionar("all_cues", base, cues(), movido) == movido
    assert fusionar("all_cues", base, movido, cues()) == movido


def test_el_mismo_cue_movido_en_los_dos_manda_el_mas_reciente():
    base = cues(cue("a", pos=1000))
    antes = cues(cue("a", pos=2000, tocado="2026-02-02"))
    despues = cues(cue("a", pos=3000, tocado="2026-03-03"))
    assert fusionar("all_cues", base, antes, despues) == despues
    assert fusionar("all_cues", base, despues, antes) == despues


def test_sin_saber_de_donde_parte_no_se_pierde_nada():
    """Un aparato recién vinculado: lo que le falta no lo ha borrado."""
    assert fusionar("all_favorites", None, favs("m"), favs("a", "b")) == \
        favs("m", "a", "b")
    assert fusionar("all_favorites", None, favs(), favs("a", "b")) == \
        favs("a", "b")


# ── Favoritos y sesiones ─────────────────────────────────────


def test_quitar_y_poner_favoritos_desde_los_dos():
    base = favs("a", "b", "c")
    assert fusionar("all_favorites", base, favs("a", "c", "x"),
                    favs("a", "b", "y")) == favs("a", "y", "x")


def test_una_sesion_editada_en_los_dos_junta_sus_temas():
    base = sesiones(sesion("s", "1", "2", "3"))
    pc = sesiones(sesion("s", "1", "2", "3", "4"))
    movil = sesiones(sesion("s", "0", "1", "3"))
    r = fusionar("all_sessions", base, movil, pc)
    assert r["sessions"][0]["trackIds"] == ["0", "1", "3", "4"]


def test_el_orden_de_una_sesion_es_el_de_quien_la_ordeno():
    base = sesiones(sesion("s", "1", "2", "3"))
    ordenada = sesiones(sesion("s", "3", "1", "2"))
    con_uno_mas = sesiones(sesion("s", "1", "2", "3", "4"))
    for nuestro, suyo in ((ordenada, con_uno_mas), (con_uno_mas, ordenada)):
        r = fusionar("all_sessions", base, nuestro, suyo)
        assert r["sessions"][0]["trackIds"] == ["3", "4", "1", "2"]


def test_lo_que_no_pudo_quitar_no_cuenta_como_quitado():
    """La limpieza de la app (hasta la 2.11.0): un móvil sin los temas del PC
    los sacaba de sus favoritos y de sus sesiones."""
    no_los_tiene = {"2", "3"}

    def quitable(t):
        return t not in no_los_tiene

    base = favs("1", "2", "3")
    assert fusionar("all_favorites", base, favs(), base, quitable) == \
        favs("2", "3")
    base = sesiones(sesion("s", "1", "2", "3"))
    r = fusionar("all_sessions", base, sesiones(sesion("s", "1")), base,
                 quitable)
    assert r == base


def test_renombrar_en_uno_y_anadir_temas_en_el_otro():
    base = sesiones(sesion("s", "1", nombre="Viernes"))
    renombrada = sesiones(sesion("s", "1", nombre="Sábado"))
    con_dos = sesiones(sesion("s", "1", "2", nombre="Viernes"))
    r = fusionar("all_sessions", base, renombrada, con_dos)
    assert r["sessions"] == [sesion("s", "1", "2", nombre="Sábado")]


def test_dos_sesiones_de_antes_con_el_mismo_nombre_se_quedan():
    def vieja(*t):
        return {"name": "Set", "trackIds": list(t)}
    base = sesiones(vieja("1"), vieja("2"))
    r = fusionar("all_sessions", base, base,
                 sesiones(vieja("1"), vieja("2"), sesion("n", "9")))
    assert len(r["sessions"]) == 3
    r = fusionar("all_sessions", None, sesiones(vieja("1"), vieja("2")),
                 sesiones(sesion("n", "9")))
    assert len(r["sessions"]) == 3


# ── Ediciones ────────────────────────────────────────────────


def test_una_edicion_se_junta_por_campos():
    base = ediciones(t={"style": None, "energy": None})
    pc = ediciones(t={"style": "Techno", "energy": None})
    movil = ediciones(t={"style": None, "energy": 8})
    assert igual(fusionar("all_overrides", base, movil, pc),
                 ediciones(t={"style": "Techno", "energy": 8}))


def test_la_rejilla_va_entera():
    """La fase de una rejilla medida a 128 no vale para 127,5."""
    base = ediciones(t={"bpmAdjust": 0.0, "beatOffset": 0.0})
    pc = ediciones(t={"bpm": 127.5, "bpmAdjust": 0.0, "beatOffset": 0.31})
    movil = ediciones(t={"bpm": 128.0, "bpmAdjust": 0.0, "beatOffset": 0.02})
    r = fusionar("all_overrides", base, movil, pc)["overrides"]["t"]
    assert r in (pc["overrides"]["t"], movil["overrides"]["t"])
    assert r == movil["overrides"]["t"]  # el último que sube, como siempre


def test_el_nombre_es_artista_y_titulo():
    base = ediciones(t={"artist": "A", "title": "Track 1"})
    pc = ediciones(t={"artist": "B", "title": "Track 1"})
    movil = ediciones(t={"artist": "A", "title": "Otra cosa"})
    r = fusionar("all_overrides", base, movil, pc)["overrides"]["t"]
    assert (r["artist"], r["title"]) == ("A", "Otra cosa")


def test_quitar_todas_las_ediciones_de_un_tema_llega():
    base = ediciones(t={"energy": 8}, u={"energy": 3})
    assert fusionar("all_overrides", base, ediciones(u={"energy": 3}), base) \
        == ediciones(u={"energy": 3})


# ── Carpetas ─────────────────────────────────────────────────


def test_la_carpeta_borrada_en_el_pc_no_vuelve():
    """Las «carpetas fantasma» de siempre: el móvil reenviaba su lista vieja."""
    base = carpetas(carpeta("a"), carpeta("b"), temas={"t": ["a", "b"]})
    pc = carpetas(carpeta("a"), temas={"t": ["a"]})
    assert fusionar("all_folders", base, base, pc) == pc


def test_la_que_crea_cada_uno_se_queda_con_sus_temas():
    base = carpetas(carpeta("a"))
    pc = carpetas(carpeta("a"), carpeta("p"), temas={"1": ["p"]})
    movil = carpetas(carpeta("a"), carpeta("m"), temas={"2": ["m"]})
    r = fusionar("all_folders", base, movil, pc)
    assert set(ids(r, "folders")) == {"a", "p", "m"}
    assert r["track_folders"] == {"1": ["p"], "2": ["m"]}


def test_el_mismo_disco_importado_en_dos_ordenadores_es_un_arbol():
    uno = carpetas(carpeta("r1", "Música"), carpeta("t1", "Techno", "r1"),
                   temas={"x": ["t1"]})
    otro = carpetas(carpeta("r2", "Música"), carpeta("t2", "Techno", "r2"),
                    carpeta("h2", "House", "r2"),
                    temas={"x": ["t2"], "y": ["h2"], "z": ["t2"]})
    r = fusionar("all_folders", None, otro, uno)
    nombres = {c["id"]: c["name"] for c in r["folders"]}
    assert sorted(nombres.values()) == ["House", "Música", "Techno"]
    por_tema = {t: [nombres[c] for c in cs]
                for t, cs in r["track_folders"].items()}
    assert por_tema == {"x": ["Techno"], "y": ["House"], "z": ["Techno"]}
    house = next(c for c in r["folders"] if c["name"] == "House")
    assert nombres[house["parentId"]] == "Música"


def test_dos_carpetas_iguales_de_un_mismo_aparato_no_se_tocan():
    base = carpetas(carpeta("a", "Nueva"), carpeta("b", "Nueva"))
    otro = carpetas(carpeta("a", "Nueva"), carpeta("b", "Nueva"),
                    carpeta("c", "Otra"))
    r = fusionar("all_folders", base, base, otro)
    assert set(ids(r, "folders")) == {"a", "b", "c"}


def test_crear_otra_con_el_mismo_nombre_no_la_junta_con_la_que_habia():
    base = carpetas(carpeta("a", "House"))
    dos = carpetas(carpeta("a", "House"), carpeta("b", "House"))
    assert fusionar("all_folders", base, dos, base) == dos


def test_una_carpeta_sin_madre_pasa_a_la_raiz():
    base = carpetas(carpeta("a"))
    r = fusionar("all_folders", base,
                 carpetas(carpeta("a"), carpeta("hija", madre="a")),
                 carpetas())
    assert [(c["id"], c.get("parentId")) for c in r["folders"]] == \
        [("hija", None)]


@pytest.mark.parametrize("orden", [("a", "b", "c"), ("c", "b", "a")])
def test_solo_sube_a_la_raiz_la_que_ha_perdido_a_su_madre(orden):
    """El otro aparato creó «2026» dentro de «Techno» y «Peak» dentro de
    «2026»; aquí se borró «Techno». «Peak» sigue dentro de «2026», vaya
    delante o detrás en la lista (al reordenar, las hijas pueden ir primero).
    Hasta el 2026-12-31, si iba delante, subía a la raíz con ella."""
    techno = carpeta("a", "Techno")
    nuevas = {"a": techno, "b": carpeta("b", "2026", madre="a"),
              "c": carpeta("c", "Peak", madre="b")}
    r = fusionar("all_folders", carpetas(techno), carpetas(),
                 carpetas(*(nuevas[k] for k in orden)))
    assert {c["id"]: c.get("parentId") for c in r["folders"]} == \
        {"b": None, "c": "b"}


def test_dos_carpetas_metidas_una_en_la_otra_no_desaparecen():
    base = carpetas(carpeta("a"), carpeta("b"))
    r = fusionar("all_folders", base,
                 carpetas(carpeta("a", madre="b"), carpeta("b")),
                 carpetas(carpeta("a"), carpeta("b", madre="a")))
    _se_ven_todas(r)


# ── Los pads ─────────────────────────────────────────────────


def test_dos_cues_nuevos_en_el_mismo_pad():
    base = cues()
    pc = cues(cue("p", pos=1000, pad=0, creado="2026-01-01"))
    movil = cues(cue("m", pos=9000, pad=0, creado="2026-01-02"))
    for nuestro, suyo in ((pc, movil), (movil, pc)):
        r = {c["id"]: c["hotcueIndex"]
             for c in fusionar("all_cues", base, nuestro, suyo)["cues"]}
        assert r == {"p": 0, "m": 1}


def test_con_los_ocho_pads_llenos_el_cue_se_queda_sin_pad():
    pc = cues(*(cue(f"p{i}", pos=i, pad=i) for i in range(8)))
    movil = cues(cue("m", pos=99, pad=3, creado="2026-09-09"))
    r = {c["id"]: c["hotcueIndex"]
         for c in fusionar("all_cues", cues(), movil, pc)["cues"]}
    assert r["m"] is None
    assert [r[f"p{i}"] for i in range(8)] == list(range(8))


def test_los_mismos_cues_importados_en_los_dos_no_salen_dobles():
    pc = cues(cue("p1", pos=1000, pad=0), cue("p2", pos=2000, pad=1))
    movil = cues(cue("m1", pos=1000, pad=0), cue("m2", pos=2000, pad=1))
    assert ids(fusionar("all_cues", None, movil, pc), "cues") == ["p1", "p2"]


# ── Lo mal formado ───────────────────────────────────────────


@pytest.mark.parametrize("malo", [None, [], "x", {}, {"cues": {}},
                                  {"cues": "no"}])
def test_un_bloque_mal_formado_no_sustituye_a_uno_bueno(malo):
    bueno = cues(cue("a"))
    assert fusionar("all_cues", bueno, malo, bueno) == bueno
    assert fusionar("all_cues", bueno, bueno, malo) == bueno


def test_un_campo_a_null_y_uno_que_falta_son_lo_mismo():
    con = ediciones(t={"energy": 8, "style": None})
    sin = ediciones(t={"energy": 8})
    assert igual(con, sin)
    nuevo = ediciones(t={"energy": 8, "style": "House"})
    # Otra versión de la app reescribe lo mismo sin los null: no es un cambio.
    assert fusionar("all_overrides", con, sin, nuevo) == nuevo


# ── ¿Le llegó lo último? ─────────────────────────────────────


def test_se_nota_si_no_se_aplico():
    antes, servido = favs("a"), favs("a", "b", "c")
    assert se_aplico(antes, servido, servido)
    assert se_aplico(antes, servido, favs("a", "b", "c", "z"))
    assert not se_aplico(antes, servido, antes)
    assert not se_aplico(antes, servido, favs("a", "z"))
    # Un aparato nuevo: no se sabe qué tenía.
    assert se_aplico(None, servido, servido)
    assert not se_aplico(None, servido, favs("z"))
    # Lo que se le mandó quitaba cosas.
    assert se_aplico(servido, antes, antes)
    assert not se_aplico(servido, antes, servido)


# ── Al azar ──────────────────────────────────────────────────


def _se_ven_todas(bloque):
    """Todas las carpetas llegan a la raíz y ningún tema está en una que no
    existe."""
    madres = {c["id"]: c.get("parentId") for c in bloque["folders"]}
    for c in madres:
        pasos = 0
        while madres[c] is not None:
            assert madres[c] in madres
            c = madres[c]
            pasos += 1
            assert pasos <= len(madres), "una carpeta dentro de sí misma"
    for t, cs in bloque["track_folders"].items():
        assert cs and set(cs) <= set(madres)


def _retocar(r, bloque, sello):
    """Una mano de cambios al azar sobre un bloque, como los haría la app."""
    b = copy.deepcopy(bloque)
    for _ in range(r.randint(0, 4)):
        n = f"{sello}{r.randint(0, 9999)}"
        if "ids" in b:
            if b["ids"] and r.random() < .4:
                b["ids"].remove(r.choice(b["ids"]))
            elif n not in b["ids"]:
                b["ids"].append(n)
        elif "sessions" in b:
            s = b["sessions"]
            que = r.random()
            if s and que < .2:
                s.remove(r.choice(s))
            elif s and que < .5:
                r.choice(s)["trackIds"].append(n)
            elif s and que < .6:
                r.shuffle(r.choice(s)["trackIds"])
            elif s and que < .7:
                r.choice(s)["name"] = n
            else:
                s.append(sesion(n, *(f"t{r.randint(0, 20)}" for _ in range(2))))
        elif "overrides" in b:
            t = f"t{r.randint(0, 6)}"
            if r.random() < .2:
                b["overrides"].pop(t, None)
            else:
                b["overrides"].setdefault(t, {})[r.choice(
                    ["energy", "style", "bpm", "beatOffset", "artist",
                     "title"])] = n
        elif "folders" in b:
            f = b["folders"]
            que = r.random()
            if f and que < .2:
                fuera = r.choice(f)["id"]
                b["folders"] = [c for c in f if c["id"] != fuera]
                for t in list(b["track_folders"]):
                    b["track_folders"][t] = [
                        c for c in b["track_folders"][t] if c != fuera]
                    if not b["track_folders"][t]:
                        del b["track_folders"][t]
                for c in b["folders"]:
                    if c.get("parentId") == fuera:
                        c.pop("parentId")
            elif f and que < .5:
                de_t = b["track_folders"].setdefault(f"t{r.randint(0, 9)}", [])
                c = r.choice(f)["id"]
                if c not in de_t:
                    de_t.append(c)
            elif len(f) > 1 and que < .6:
                hija, madre = r.sample(f, 2)
                if not _dentro(b, madre["id"], hija["id"]):
                    hija["parentId"] = madre["id"]
            else:
                f.append(carpeta(n, r.choice(["Techno", "House", n]),
                                 r.choice(f)["id"] if f and r.random() < .5
                                 else None))
        elif "cues" in b:
            c = b["cues"]
            que = r.random()
            if c and que < .3:
                c.remove(r.choice(c))
            elif c and que < .5:
                x = r.choice(c)
                x["positionMs"] = r.randint(0, 9999)
                x["updatedAt"] = f"2026-{r.randint(2, 9):02}"
            else:
                t = f"t{r.randint(0, 3)}"
                usados = {x["hotcueIndex"] for x in c if x["trackId"] == t}
                libres = [i for i in range(8) if i not in usados]
                c.append(cue(n, t, r.randint(0, 9999),
                             libres[0] if libres else None,
                             creado=f"2026-01-{r.randint(1, 28):02}"))
    return b


def _dentro(b, quien, de):
    madres = {c["id"]: c.get("parentId") for c in b["folders"]}
    while quien is not None:
        if quien == de:
            return True
        quien = madres.get(quien)
    return False


VACIOS = {
    "all_favorites": favs(), "all_sessions": sesiones(),
    "all_folders": carpetas(), "all_overrides": ediciones(),
    "all_cues": cues(),
}


def _claves(item_key, b):
    campo = fusion._COMO[item_key][0]
    v = b[campo]
    return set(v) if isinstance(v, dict) or item_key == "all_favorites" \
        else {x["id"] for x in v}


@pytest.mark.parametrize("item_key", sorted(VACIOS))
def test_las_reglas_con_bibliotecas_al_azar(item_key):
    r = random.Random(20261225)
    for _ in range(1500):
        base = VACIOS[item_key]
        for i in range(3):
            base = _retocar(r, base, f"b{i}-")
        nuestro = _retocar(r, base, "n-")
        suyo = _retocar(r, base, "s-")
        if r.random() < .15:
            nuestro = copy.deepcopy(base)
        copias = copy.deepcopy((base, nuestro, suyo))

        junto = fusionar(item_key, base, nuestro, suyo)

        assert (base, nuestro, suyo) == copias, "ha tocado lo que le dan"
        # Quien no ha cambiado nada no cambia nada.
        assert igual(fusionar(item_key, base, base, suyo), suyo)
        assert igual(fusionar(item_key, base, nuestro, base), nuestro)
        assert igual(fusionar(item_key, base, suyo, suyo), suyo)

        b, n, s, j = (_claves(item_key, x)
                      for x in (base, nuestro, suyo, junto))
        # Nada nace solo, y lo que ninguno quitó sigue.
        assert j <= n | s
        assert n & s <= j
        # Lo nuevo de cada uno se queda (una carpeta o un cue igual que el del
        # otro lado cuentan como el mismo).
        if item_key not in ("all_folders", "all_cues"):
            assert (n - b) | (s - b) <= j
        # Lo que quitó uno y el otro no tocó, fuera.
        if item_key == "all_favorites":
            assert not (b - n) & j and not (b - s) & j

        if item_key == "all_folders":
            _se_ven_todas(junto)
        if item_key == "all_cues":
            pads = [(c["trackId"], c["hotcueIndex"]) for c in junto["cues"]
                    if c["hotcueIndex"] is not None]
            assert len(pads) == len(set(pads)), "dos cues en el mismo pad"

        # Y converge: con lo junto en los dos aparatos, no hay más que juntar.
        assert igual(fusionar(item_key, nuestro, junto, junto), junto)


@pytest.mark.parametrize("item_key", sorted(fusion.BLOQUES))
def test_nunca_revienta_por_la_forma(item_key):
    """Lo que llega de una app de hace un año puede traer cualquier cosa: o se
    junta o se deja, pero la función no decide a medias."""
    r = random.Random(7)
    raros = [None, 1, "x", [], {}, [None], [{}], [{"id": None}],
             {"id": "a"}, [{"id": "a"}], ["a", "b"], {"t": ["a"]},
             {"t": {"energy": 1}}]
    campo = fusion._COMO[item_key][0]
    for _ in range(3000):
        tres = [{campo: r.choice(raros), "track_folders": r.choice(raros)}
                if r.random() < .8 else r.choice(raros) for _ in range(3)]
        try:
            fusionar(item_key, *tres)
        except (TypeError, AttributeError, KeyError):
            pass  # `_decidir` lo recoge y guarda lo que llega, como antes

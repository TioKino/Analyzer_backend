"""Fusión a tres de los bloques de organización del sync (2026-12-25).

La organización de un DJ (favoritos, sesiones, carpetas, colecciones, ediciones
y cues) viaja en SEIS bloques enteros, y cada aparato los aplica sustituyendo
los suyos. Hasta ese día el servidor guardaba el último que llegara, así que
dos aparatos se pisaban sin que nadie borrara nada:

  * El PC marca cues en casa y los sube. El móvil, que no ha sincronizado,
    guarda un favorito y al pasar a segundo plano sube SUS seis bloques, los
    cues viejos incluidos. En la siguiente sincronización el PC se aplica los
    cues del móvil y pierde los suyos.
  * Al vincular un móvil ya usado, sus listas (a menudo vacías) llegaban al PC
    como novedades y sustituían a las de verdad.

Aquí se juntan. Hacen falta tres versiones, y el servidor las tiene todas:

  base     lo último que ese aparato vio o subió (`device_seen.payload`)
  nuestro  lo que sube ahora
  suyo     lo que hay en el servidor, de otro aparato

Lo que solo cambió un lado, gana. Lo que cambiaron los dos se junta por partes
(una sesión, por sus temas; una edición, por sus campos) y, si es lo mismo,
manda el más reciente. **Borrar gana solo si el otro lado no lo tocó.** Sin
base —un aparato nuevo en la cuenta— no se puede saber qué es un borrado, y se
queda todo lo de los dos.

Son funciones puras, sin base de datos: las llama `sync_endpoints` al subir
(`_guardar_bloque`) y al vincular (`_llevar_a_la_cuenta`). Lo atan
`test_la_fusion_de_los_bloques.py` y `test_dos_aparatos_no_se_pisan.py`.
"""
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

BLOQUES = frozenset({
    "all_favorites",
    "all_sessions",
    "all_folders",
    "all_collections",
    "all_overrides",
    "all_cues",
})

# «No está». Un campo a null y uno que falta son lo mismo: los clientes
# escriben los dos (`'style': null` siempre; `'bpm'` solo si lo hay).
_NADA = object()

# Los campos de una edición que no tienen sentido por separado: la fase de una
# rejilla medida a 128 no vale para 127,5, y el nombre es artista Y título.
# Van juntos: o los de un lado o los del otro.
_GRUPOS_DE_LA_EDICION: Tuple[Tuple[str, ...], ...] = (
    ("bpm", "bpmAdjust", "beatOffset", "unoDelDj",
     "rejillaDeLaComunidad", "rejillaRechazada"),
    ("artist", "title", "nombreDeShazam", "nombreDelPrograma"),
)

# Los pads de un tema (A–H). Dos cues en el mismo pad: uno no se puede tocar.
_PADS = 8

# Lo que no dice nada de si dos cosas creadas en dos aparatos son la misma.
_NO_CUENTA = frozenset({"id", "createdAt", "updatedAt"})


def _limpio(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _limpio(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_limpio(x) for x in v]
    return v


def igual(a: Any, b: Any) -> bool:
    a = None if a is _NADA else a
    b = None if b is _NADA else b
    if a is None or b is None:
        return a is b
    # Casi todo es idéntico: sin esto, cada comparación rehacía los dos.
    if a == b:
        return True
    if not isinstance(a, (dict, list)) or type(a) is not type(b):
        return False
    return _limpio(a) == _limpio(b)


def _a_tres(base: Any, nuestro: Any, suyo: Any,
            los_dos: Optional[Callable[[Any, Any, Any], Any]] = None) -> Any:
    """El valor que queda, o `_NADA`. [los_dos] decide si lo cambiaron ambos;
    sin él, lo que llega ahora (el último que escribe, como siempre)."""
    if igual(nuestro, suyo):
        return suyo
    if igual(nuestro, base):
        return suyo
    if igual(suyo, base):
        return nuestro
    if nuestro is _NADA or nuestro is None:
        return suyo  # borrado aquí y cambiado allí: se queda
    if suyo is _NADA or suyo is None:
        return nuestro
    return los_dos(base, nuestro, suyo) if los_dos else nuestro


def _orden(principal: Iterable, otro: Iterable, vivos: set) -> List:
    """Los [vivos], en el orden de [principal]; cada uno que solo está en
    [otro] va detrás del que lo precede allí, o al principio si allí iba antes
    que los comunes. Sin nada en común, van todos al final."""
    principal = list(principal)
    aqui = {x for x in principal if x in vivos}
    detras: Dict[Any, List] = {}
    puestos = set()
    ancla: Any = _NADA
    for x in otro:
        if x in aqui:
            ancla = x
        elif x in vivos and x not in puestos:
            detras.setdefault(ancla, []).append(x)
            puestos.add(x)
    sin_ancla = detras.pop(_NADA, [])
    salida = [] if ancla is _NADA else list(sin_ancla)
    for x in principal:
        if x in vivos:
            salida.append(x)
            salida.extend(detras.pop(x, ()))
    return salida + sin_ancla if ancla is _NADA else salida


def _mantiene_el_orden(base: List, otra: List) -> bool:
    comunes = set(base) & set(otra)
    return ([x for x in base if x in comunes]
            == [x for x in otra if x in comunes])


def _lista(base: List, nuestro: List, suyo: List,
           quitable: Optional[Callable[[Any], bool]] = None) -> List:
    """Una lista de ids (favoritos, los temas de una sesión, las carpetas de un
    tema). Lo que añade cualquiera de los dos se queda y lo que quita
    cualquiera de los dos se va, salvo lo que [quitable] dice que ese aparato
    no pudo quitar a propósito (ver `sync_endpoints._quitable_por`)."""
    b, n, s = set(base), set(nuestro), set(suyo)
    faltan_aqui = b - n
    podados = ({x for x in faltan_aqui if not quitable(x)}
               if quitable and faltan_aqui else set())
    if not podados:
        if list(nuestro) == list(base):
            return list(suyo)
        if list(suyo) == list(base):
            return list(nuestro)
    vivos = (n & s) | (n - b) | (s - b) | (podados & s)
    # El orden es de quien lo cambió (el de una sesión lo elige el DJ).
    if _mantiene_el_orden(base, nuestro) and not _mantiene_el_orden(base, suyo):
        return _orden(suyo, nuestro, vivos)
    return _orden(nuestro, suyo, vivos)


def _campos(base: Any, nuestro: Dict, suyo: Dict,
            grupos: Tuple[Tuple[str, ...], ...] = (),
            listas: Optional[Dict[str, Callable]] = None) -> Dict:
    """Junta dos versiones de una misma cosa campo a campo."""
    base = base if isinstance(base, dict) else {}
    listas = listas or {}
    agrupados = {c for g in grupos for c in g}
    salida: Dict[str, Any] = {}

    def poner(clave: str, valor: Any) -> None:
        if valor is not _NADA:
            salida[clave] = valor

    for clave in dict.fromkeys([*suyo, *nuestro]):
        if clave in agrupados:
            continue
        b, n, s = (d.get(clave, _NADA) for d in (base, nuestro, suyo))
        juntar = listas.get(clave)
        if juntar and isinstance(n, list) and isinstance(s, list):
            poner(clave, juntar(b if isinstance(b, list) else [], n, s))
        else:
            poner(clave, _a_tres(b, n, s))
    for grupo in grupos:
        b, n, s = ({c: d[c] for c in grupo if d.get(c) is not None} or _NADA
                   for d in (base, nuestro, suyo))
        elegido = _a_tres(b, n, s)
        if elegido is not _NADA:
            salida.update(elegido)
    return salida


def _por_clave(cosas: Any, clave: Callable[[Dict], Any]) -> Optional[Dict]:
    """{clave: cosa}, o None si no se pueden identificar todas. Dos con la
    misma clave (dos sesiones de antes de tener id, con el mismo nombre) se
    quedan las dos."""
    salida: Dict[Any, Dict] = {}
    veces: Dict[Any, int] = {}
    for c in cosas:
        if not isinstance(c, dict):
            return None
        k = clave(c)
        if k is None or k == "":
            return None
        veces[k] = veces.get(k, 0) + 1
        salida[k if veces[k] == 1 else (k, veces[k])] = c
    return salida


def _de_la_lista(payload: Any, campo: str) -> List:
    v = payload.get(campo) if isinstance(payload, dict) else None
    return v if isinstance(v, list) else []


def _del_mapa(payload: Any, campo: str) -> Dict:
    v = payload.get(campo) if isinstance(payload, dict) else None
    return v if isinstance(v, dict) else {}


def _el_mas_nuevo(_base: Any, nuestro: Dict, suyo: Dict) -> Dict:
    """Los dos editaron lo mismo: manda el `updatedAt` más reciente. Uno que
    solo se volvió a escribir (otra versión de la app) conserva su fecha."""
    a, b = nuestro.get("updatedAt"), suyo.get("updatedAt")
    if isinstance(a, str) and isinstance(b, str) and b > a:
        return suyo
    return nuestro


def _sin_repetidos(vivos: Dict, base: Dict, nuestros: Dict, suyos: Dict,
                   huella: Callable[[Dict], Any]) -> Dict[Any, Any]:
    """Lo mismo creado en los dos aparatos con ids distintos (importar el mismo
    XML en los dos, adoptar los mismos cues). Quita de [vivos] el de aquí y
    devuelve {id quitado: id que se queda}."""
    de_alli = {huella(suyos[k]): k for k in suyos
               if k not in base and k not in nuestros and k in vivos}
    quitados: Dict[Any, Any] = {}
    if not de_alli:
        return quitados
    for k in list(vivos):
        if k in base or k in suyos:
            continue
        otro = de_alli.get(huella(vivos[k]))
        if otro is not None:
            quitados[k] = otro
            del vivos[k]
    return quitados


def _contenido(c: Dict) -> str:
    return repr(sorted((k, repr(_limpio(v))) for k, v in c.items()
                       if k not in _NO_CUENTA and v is not None))


# ── Un bloque cada una ───────────────────────────────────────


def _favoritos(base, nuestro, suyo, quitable):
    return {**nuestro, "ids": _lista(
        _de_la_lista(base, "ids"), nuestro["ids"], suyo["ids"], quitable)}


def _sesiones(base, nuestro, suyo, quitable):
    def clave(s):
        return s.get("id") or s.get("name")

    b = _por_clave(_de_la_lista(base, "sessions"), clave) or {}
    n = _por_clave(nuestro["sessions"], clave)
    s = _por_clave(suyo["sessions"], clave)
    if n is None or s is None:
        return None

    def temas(bb, nn, ss):
        return _lista(bb, nn, ss, quitable)

    def juntar(bb, nn, ss):
        return _campos(bb, nn, ss, listas={"trackIds": temas})

    vivos: Dict[Any, Dict] = {}
    for k in dict.fromkeys([*s, *n]):
        bb, nn, ss = b.get(k, _NADA), n.get(k, _NADA), s.get(k, _NADA)
        # Con sesión en los dos lados se mira siempre por dentro: un aparato
        # al que le faltan temas la sube recortada sin que nadie los quite.
        if nn is not _NADA and ss is not _NADA:
            v = juntar(bb if bb is not _NADA else {}, nn, ss)
        else:
            v = _a_tres(bb, nn, ss)
        if v is not _NADA:
            vivos[k] = v
    _sin_repetidos(vivos, b, n, s, _contenido)
    return {**nuestro,
            "sessions": [vivos[k] for k in _orden(n, s, set(vivos))]}


def _colecciones(base, nuestro, suyo, _quitable):
    def clave(c):
        return c.get("id") or c.get("name")

    b = _por_clave(_de_la_lista(base, "collections"), clave) or {}
    n = _por_clave(nuestro["collections"], clave)
    s = _por_clave(suyo["collections"], clave)
    if n is None or s is None:
        return None
    vivos = {}
    for k in dict.fromkeys([*s, *n]):
        v = _a_tres(b.get(k, _NADA), n.get(k, _NADA), s.get(k, _NADA),
                    _el_mas_nuevo)
        if v is not _NADA:
            vivos[k] = v
    _sin_repetidos(vivos, b, n, s, _contenido)
    return {**nuestro,
            "collections": [vivos[k] for k in _orden(n, s, set(vivos))]}


def _sin_lo_que_no_tiene(b: Dict, n: Dict, quitable,
                         tema: Callable[[Any], Any]) -> Dict:
    """[n] con lo que le falta y no pudo quitar a propósito (ver
    `sync_endpoints._quitable_por`): lo que no tiene no lo ha tocado."""
    if quitable is None:
        return n
    faltan = {k: v for k, v in b.items()
              if k not in n and not quitable(tema(k))}
    return {**n, **faltan} if faltan else n


def _ediciones(base, nuestro, suyo, quitable):
    b, n, s = (_del_mapa(x, "overrides") for x in (base, nuestro, suyo))
    n = _sin_lo_que_no_tiene(b, n, quitable, lambda k: k)

    def juntar(bb, nn, ss):
        if not isinstance(nn, dict) or not isinstance(ss, dict):
            return nn
        return _campos(bb, nn, ss, grupos=_GRUPOS_DE_LA_EDICION,
                       listas={"tags": _lista})

    salida = {}
    for k in dict.fromkeys([*s, *n]):
        v = _a_tres(b.get(k, _NADA), n.get(k, _NADA), s.get(k, _NADA), juntar)
        if v is not _NADA:
            salida[k] = v
    return {**nuestro, "overrides": salida}


def _pads_sin_repetir(vivos: Dict[Any, Dict], tocados: set) -> None:
    """Un cue de cada aparato en el mismo pad: el más antiguo se queda el pad y
    el otro pasa al primero libre (o se queda sin pad, con los ocho ocupados).
    Solo mira los temas con cues distintos en los dos lados."""
    por_tema: Dict[Any, List[Tuple[Any, Dict]]] = {}
    for k, c in vivos.items():
        if c.get("trackId") in tocados and c.get("hotcueIndex") is not None:
            por_tema.setdefault(c.get("trackId"), []).append((k, c))
    for cues in por_tema.values():
        cues.sort(key=lambda kc: str(kc[1].get("createdAt") or ""))
        ocupados: Dict[Any, Any] = {}
        for k, c in cues:
            ocupados.setdefault(c["hotcueIndex"], k)
        for k, c in cues:
            if ocupados[c["hotcueIndex"]] == k:
                continue
            libre = next((i for i in range(_PADS) if i not in ocupados), None)
            if libre is not None:
                ocupados[libre] = k
            vivos[k] = {**c, "hotcueIndex": libre}


def _cues(base, nuestro, suyo, quitable):
    def clave(c):
        return c.get("id")

    b = _por_clave(_de_la_lista(base, "cues"), clave) or {}
    n = _por_clave(nuestro["cues"], clave)
    s = _por_clave(suyo["cues"], clave)
    if n is None or s is None:
        return None
    n = _sin_lo_que_no_tiene(b, n, quitable, lambda k: b[k].get("trackId"))
    vivos = {}
    for k in dict.fromkeys([*s, *n]):
        v = _a_tres(b.get(k, _NADA), n.get(k, _NADA), s.get(k, _NADA),
                    _el_mas_nuevo)
        if v is not _NADA:
            vivos[k] = v
    _sin_repetidos(vivos, b, n, s, lambda c: (
        c.get("trackId"), c.get("type"), c.get("positionMs"),
        c.get("endPositionMs")))
    _pads_sin_repetir(vivos, {
        c.get("trackId") for k, c in vivos.items()
        if not igual(n.get(k), s.get(k))})
    return {**nuestro, "cues": [vivos[k] for k in _orden(n, s, set(vivos))]}


def _carpetas(base, nuestro, suyo, quitable):
    def clave(f):
        return f.get("id")

    b = _por_clave(_de_la_lista(base, "folders"), clave) or {}
    n = _por_clave(nuestro["folders"], clave)
    s = _por_clave(suyo["folders"], clave)
    if n is None or s is None:
        return None
    vivos = {}
    for k in dict.fromkeys([*s, *n]):
        v = _a_tres(b.get(k, _NADA), n.get(k, _NADA), s.get(k, _NADA), _campos)
        if v is not _NADA:
            vivos[k] = v

    # La misma carpeta creada en los dos (importar el mismo disco en dos
    # ordenadores): por RUTA, como `espejarArbolDeCarpetas` en la app. De
    # arriba abajo, porque al juntar una carpeta cambian de madre las suyas.
    # Dos con el mismo nombre en un mismo aparato son dos: las hizo el DJ.
    otra: Dict[Any, Any] = {}
    por_ruta = {(vivos[k].get("parentId"), vivos[k].get("name")): k
                for k in s if k in vivos and k not in n and k not in b}
    pendientes = [k for k in vivos if k not in s and k not in b]
    while pendientes:
        quedan = []
        juntada = False
        for k in pendientes:
            madre = vivos[k].get("parentId")
            if madre in otra:
                vivos[k] = {**vivos[k], "parentId": otra[madre]}
                madre = otra[madre]
            misma = por_ruta.get((madre, vivos[k].get("name")))
            if misma is not None and misma != k:
                otra[k] = misma
                del vivos[k]
                juntada = True
            else:
                quedan.append(k)
        if not juntada:
            break
        pendientes = quedan

    # Una carpeta que no llega a la raíz no se ve en ningún sitio: la nueva
    # dentro de otra que el otro aparato borró, o dos metidas cada una dentro
    # de la otra (una en cada aparato). Pasa a la raíz la de ARRIBA, la que ha
    # perdido a su madre: lo que cuelga de ella sigue colgando.
    for k in list(vivos):
        paso, vistas = k, set()
        while vivos[paso].get("parentId") is not None:
            vistas.add(paso)
            madre = vivos[paso]["parentId"]
            if madre not in vivos or madre in vistas:
                vivos[paso] = {c: v for c, v in vivos[paso].items()
                               if c != "parentId"}
                break
            paso = madre

    bt, nt, st = (_del_mapa(x, "track_folders") for x in (base, nuestro, suyo))
    temas = {}
    for t in dict.fromkeys([*st, *nt]):
        puede = None if quitable is None else (lambda _f, _t=t: quitable(_t))
        nn = [otra.get(x, x) for x in nt.get(t) or []]
        juntas = _lista(bt.get(t) or [], nn, st.get(t) or [], puede)
        juntas = [x for x in dict.fromkeys(juntas) if x in vivos]
        if juntas:
            temas[t] = juntas
    return {**nuestro,
            "folders": [vivos[k] for k in _orden(n, s, set(vivos))],
            "track_folders": temas}


# Cada bloque: el campo que lo define, su tipo y quién lo junta.
_COMO = {
    "all_favorites": ("ids", list, _favoritos),
    "all_sessions": ("sessions", list, _sesiones),
    "all_folders": ("folders", list, _carpetas),
    "all_collections": ("collections", list, _colecciones),
    "all_overrides": ("overrides", dict, _ediciones),
    "all_cues": ("cues", list, _cues),
}


def bien_formado(item_key: str, payload: Any) -> bool:
    campo, tipo, _ = _COMO[item_key]
    return isinstance(payload, dict) and isinstance(payload.get(campo), tipo)


def fusionar(item_key: str, base: Any, nuestro: Any, suyo: Any,
             quitable: Optional[Callable[[Any], bool]] = None) -> Any:
    """El bloque que queda al juntar [nuestro] (lo que sube un aparato) con
    [suyo] (lo que hay en el servidor), sabiendo que ese aparato partía de
    [base] (None = no se sabe).

    [quitable] dice de un id de tema si ese aparato pudo quitarlo a propósito
    de un favorito, una sesión o una carpeta, o sus ediciones o sus cues. Un
    aparato que no tiene el tema no puede: lo que hizo fue limpiar lo que no
    reconocía.

    Un bloque mal formado (un `{}` donde va una lista) no se junta: se queda
    el que esté bien."""
    if not bien_formado(item_key, nuestro):
        return suyo if bien_formado(item_key, suyo) else nuestro
    if not bien_formado(item_key, suyo):
        return nuestro
    junto = _COMO[item_key][2](base, nuestro, suyo, quitable)
    return nuestro if junto is None else junto


# ── ¿Se aplicó lo que se le mandó? ───────────────────────────


def _atomos(v: Any, camino: Tuple = ()) -> Iterable[Tuple]:
    """Lo que dice un bloque, en piezas comparables: (dónde, qué)."""
    if isinstance(v, dict):
        for k, x in v.items():
            if x is not None:
                yield from _atomos(x, camino + (k,))
    elif isinstance(v, list):
        for x in v:
            quien = (x.get("id") or x.get("name")) if isinstance(x, dict) else None
            if quien:
                yield from _atomos(x, camino + (quien,))
            else:
                yield camino + (repr(x),)
    else:
        yield camino + (repr(v),)


def se_aplico(antes: Any, servido: Any, nuestro: Any) -> bool:
    """¿Se aplicó [servido] el aparato que ahora sube [nuestro], o sigue con lo
    que tenía ([antes]; None = no se sabe qué tenía)?

    Hasta la 2.11.0 la app no dice si una descarga le llegó entera, y con una
    biblioteca grande puede agotar su tiempo: el servidor ya la había dado por
    entregada. Tomarla de base haría pasar por BORRADO todo lo que ese aparato
    nunca recibió. Se mira en su primera subida tras la descarga, que la app
    hace a continuación: si lo que cambiaba no está, es que no llegó."""
    a, s, n = (set(_atomos(x)) for x in (antes, servido, nuestro))
    entraban, salian = s - a, a - s
    a_favor = len(entraban & n) + len(salian - n)
    en_contra = len(entraban - n) + len(salian & n)
    return a_favor >= en_contra

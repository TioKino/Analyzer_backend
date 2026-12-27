"""Ninguna petición para a las demás (2026-12-27).

Render corre UN proceso de uvicorn: lo que hace una corrutina sin `await` para
a todos los DJs a la vez. SQLite espera hasta 30 s si otro está escribiendo,
una búsqueda de portada son segundos de red y leer un disco lleno también, así
que nada de eso puede ir en el cuerpo de una `async def`: o la ruta es `def`
(FastAPI la corre en un hilo) o el trabajo va por `run_in_threadpool`.

El primer test recorre el código entero siguiendo a los ayudantes; los otros lo
prueban de verdad, con la base ocupada.

    pytest -q test_nada_para_el_event_loop.py
"""

import ast
import asyncio
import glob
import os
import sqlite3
import threading
import time
import uuid

import pytest

AQUI = os.path.dirname(os.path.abspath(__file__))

# Lo que para el bucle: abrir la base, el disco, un subproceso o la red.
_SUELTAS = {'_get_db', '_get_conn', '_conexion_para_un_hilo', 'open',
            'os.listdir', 'os.scandir', 'os.walk', 'os.replace', 'os.remove',
            'os.path.getsize', 'time.sleep'}
_DE_MODULO = ('db.', '_db.', 'conn.', 'requests.', 'subprocess.', 'sqlite3.',
              'shutil.', 'librosa.', 'sf.')
# Los módulos nuestros cuyas funciones se llaman con el nombre delante.
_NUESTROS = {'_sync_endpoints', '_pro', 'audd_helper', 'catalogo', 'embudo',
             'fusion', 'limpieza', 'mantenimiento', 'portadas', 'pro',
             'puesta_al_dia', 'resumen_diario', 'shazam_token',
             'sync_endpoints'}
# (fichero, corrutina): por qué puede.
_PUEDEN = {}


def _nombre(f):
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f'{_nombre(f.value)}.{f.attr}'
    return '()'


class _Llamadas(ast.NodeVisitor):
    """Las llamadas de un cuerpo, sin las de las funciones y lambdas de dentro
    (esas corren donde las llamen)."""

    def __init__(self):
        self.vistas = []

    def visit_FunctionDef(self, nodo):
        pass

    visit_AsyncFunctionDef = visit_Lambda = visit_FunctionDef

    def visit_Call(self, nodo):
        self.vistas.append((nodo.lineno, _nombre(nodo.func)))
        self.generic_visit(nodo)


def _llamadas(funcion):
    v = _Llamadas()
    for sentencia in funcion.body:
        v.visit(sentencia)
    return v.vistas


def _para(nombre):
    return nombre in _SUELTAS or nombre.startswith(_DE_MODULO)


def _es_nuestra(nombre):
    return '.' not in nombre or nombre.split('.')[0] in _NUESTROS


def _corrutinas_que_paran(ficheros):
    normales, corrutinas = {}, []
    for ruta in ficheros:
        with open(ruta, encoding='utf-8') as fh:
            arbol = ast.parse(fh.read())
        for nodo in ast.walk(arbol):
            if isinstance(nodo, ast.FunctionDef):
                normales.setdefault(nodo.name, []).append(_llamadas(nodo))
            elif isinstance(nodo, ast.AsyncFunctionDef):
                corrutinas.append((os.path.relpath(ruta, AQUI), nodo.name,
                                   nodo.lineno, _llamadas(nodo)))
    # Las normales que paran, ellas o a quien llamen.
    paran = {n for n, defs in normales.items()
             if any(_para(c) for ll in defs for _, c in ll)}
    while True:
        nuevas = {n for n, defs in normales.items() if n not in paran
                  and any(_es_nuestra(c) and c.split('.')[-1] in paran
                          for ll in defs for _, c in ll)}
        if not nuevas:
            break
        paran |= nuevas
    malas = []
    for fichero, nombre, _, llamadas in corrutinas:
        if (fichero, nombre) in _PUEDEN:
            continue
        for linea, c in llamadas:
            if _para(c) or (_es_nuestra(c) and c.split('.')[-1] in paran):
                malas.append(f'{fichero}:{linea} {nombre} llama a {c}')
    return malas, len(corrutinas)


def _del_servidor():
    fuera = ('conftest.py', 'push_existing_previews.py')
    return sorted(
        r for r in glob.glob(os.path.join(AQUI, '*.py'))
        + glob.glob(os.path.join(AQUI, 'routes', '*.py'))
        if not os.path.basename(r).startswith('test_')
        and os.path.basename(r) not in fuera)


def test_ninguna_corrutina_toca_la_base_el_disco_ni_la_red():
    malas, cuantas = _corrutinas_que_paran(_del_servidor())
    assert cuantas > 40, 'no se ha leído el servidor'
    assert malas == [], (
        'eso va en un hilo: ruta `def`, o `await run_in_threadpool(...)`')


def test_el_buscador_sigue_a_los_ayudantes(tmp_path):
    """La prueba de la prueba: caza lo directo y lo que va tres pasos dentro,
    y no se queja de lo que se manda a un hilo."""
    f = tmp_path / 'x.py'
    f.write_text(
        'async def directa():\n    db.save_track({})\n\n'
        'def abajo():\n    return sqlite3.connect("x")\n\n'
        'def medio():\n    return abajo()\n\n'
        'async def escondida():\n    return medio()\n\n'
        'async def bien():\n    return await run_in_threadpool(medio)\n\n'
        'async def tambien():\n    return await en_hilo(lambda: medio())\n',
        encoding='utf-8')
    malas, _ = _corrutinas_que_paran([str(f)])
    assert [m.split(' ', 1)[1] for m in malas] == [
        'directa llama a db.save_track', 'escondida llama a medio']


# ── De verdad, con la base ocupada ──────────────────────────────────────────

class _BaseOcupada:
    """Otro proceso escribiendo: las escrituras esperan hasta que suelte."""

    def __init__(self, ruta):
        self._conn = sqlite3.connect(ruta, timeout=30,
                                     check_same_thread=False)

    def __enter__(self):
        self._conn.execute('BEGIN IMMEDIATE')
        return self

    def __exit__(self, *_):
        self._conn.rollback()
        self._conn.close()


async def _a_la_vez(app, lenta, rapidas):
    """Lanza [lenta], espera a que esté dentro y mide las [rapidas]."""
    import httpx

    async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url='http://t') as c:
        pendiente = asyncio.create_task(lenta(c))
        await asyncio.sleep(0.4)
        tardan = []
        for pedir in rapidas:
            t0 = time.perf_counter()
            r = await asyncio.wait_for(pedir(c), 5)
            tardan.append((r.status_code, time.perf_counter() - t0))
        lenta_sigue = not pendiente.done()
        return pendiente, tardan, lenta_sigue


@pytest.mark.parametrize('ruta,cuerpo', [
    ('/client-event', {'event_name': 'app_opened'}),
    ('/cache-analysis', {'fingerprint': 'ab' * 16, 'bpm': 128, 'key': 'Am',
                         'duration': 300}),
    ('/community/rate', {'fingerprint': 'cd' * 16, 'rating': 5,
                         'device_id': 'd-ocupada'}),
])
def test_una_escritura_que_espera_no_para_a_nadie(ruta, cuerpo):
    import main

    async def _prueba():
        with _BaseOcupada(main.DATABASE_PATH):
            tarea, tardan, sigue = await _a_la_vez(
                main.app, lambda c: c.post(ruta, json=cuerpo),
                [lambda c: c.get('/health'),
                 lambda c: c.get('/escuchar/ajustes'),
                 lambda c: c.get('/health')])
        await asyncio.wait_for(tarea, 30)
        return tardan, sigue

    tardan, sigue = asyncio.run(_prueba())
    assert sigue, 'la escritura no llegó a esperar: la prueba no prueba nada'
    assert all(codigo == 200 for codigo, _ in tardan), tardan
    assert max(t for _, t in tardan) < 1.0, tardan


def test_el_sync_que_espera_no_para_a_nadie():
    import main
    import sync_endpoints as s

    s._get_conn()

    async def _prueba():
        with _BaseOcupada(s._DB_PATH):
            tarea, tardan, sigue = await _a_la_vez(
                main.app,
                lambda c: c.post('/sync/register', json={
                    'device_id': f'd-{uuid.uuid4().hex}',
                    'device_type': 'macos-dmg'}),
                [lambda c: c.get('/health'),
                 lambda c: c.get('/escuchar/ajustes')])
        r = await asyncio.wait_for(tarea, 30)
        return tardan, sigue, r.status_code

    tardan, sigue, codigo = asyncio.run(_prueba())
    assert sigue and codigo == 200
    assert max(t for _, t in tardan) < 1.0, tardan


def test_registrar_dos_veces_a_la_vez_da_una_cuenta():
    """Con cada ruta en su hilo, dos registros del mismo aparato corren de
    verdad a la vez: una cuenta y un token, no dos."""
    import main
    import sync_endpoints as s

    aparato = f'd-{uuid.uuid4().hex}'

    async def _prueba():
        import httpx

        async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app),
                base_url='http://t') as c:
            return await asyncio.gather(*(
                c.post('/sync/register', json={
                    'device_id': aparato, 'device_type': 'macos-dmg'})
                for _ in range(8)))

    respuestas = asyncio.run(_prueba())
    assert {r.status_code for r in respuestas} == {200}
    assert len({r.json()['user_id'] for r in respuestas}) == 1
    assert len({r.json().get('device_token') for r in respuestas}) == 1
    filas = s._get_conn().execute(
        'SELECT COUNT(*) FROM user_devices WHERE device_id = ?',
        (aparato,)).fetchone()[0]
    assert filas == 1


def test_health_no_espera_turno_en_los_hilos_de_todos():
    """Con todos los hilos ocupados, /health contesta igual: si no, Render da
    el servicio por muerto y lo reinicia con todo a medias."""
    import main
    from anyio import to_thread

    soltar = threading.Event()

    async def _prueba():
        import httpx

        limite = to_thread.current_default_thread_limiter()
        antes = limite.total_tokens
        limite.total_tokens = 2
        ocupados = [asyncio.create_task(to_thread.run_sync(soltar.wait, 10))
                    for _ in range(2)]
        await asyncio.sleep(0.2)
        try:
            async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=main.app),
                    base_url='http://t') as c:
                r = await asyncio.wait_for(c.get('/health'), 3)
            return r.status_code
        finally:
            soltar.set()
            await asyncio.gather(*ocupados)
            limite.total_tokens = antes

    assert asyncio.run(_prueba()) == 200

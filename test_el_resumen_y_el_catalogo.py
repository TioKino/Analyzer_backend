"""El Resumen y el catálogo del panel admin (2026-10-24).

Owner: «el panel admin es un caos» y «un catálogo global de todos los tracks
analizados». Lo que se ata aquí:

  - El Resumen se calcula una vez al día y se LEE de una tabla; una medida que
    falla deja SUS números en `None` («falló») y no tumba el resto.
  - El catálogo sale de `tracks` (la memoria colectiva), sin nombre de fichero
    ni aparato, paginado, y cada consulta entra por un índice: la tabla tiene
    más de 120.000 filas con su `analysis_json` dentro.
  - `/admin/all-tracks`, que leía las bibliotecas personales de `sync.db` con
    nombres de fichero y aparatos, ya no existe.

    pytest test_el_resumen_y_el_catalogo.py -v
"""

import json
import os
import sqlite3
import tempfile

import pytest
from fastapi.testclient import TestClient

import catalogo
import resumen_diario


# ── El Resumen ────────────────────────────────────────────────────────────


def test_una_medida_rota_deja_sus_numeros_en_none_y_sigue():
    def rota():
        raise RuntimeError('sync.db no responde')

    datos = resumen_diario.calcular({
        'uso': lambda: {'activos_30d': 312},
        'biblioteca': rota,
        'audd': lambda: {'audd_30d_render': 1147, 'audd_30d_motor_local': 316},
        'basura': lambda: {'no_es_una_metrica': 1},
    })
    assert datos['activos_30d'] == 312
    assert datos['mediana_temas_cuenta'] is None, 'falló: None, no 0'
    assert datos['audd_30d_total'] == 1463, 'el gasto real es la SUMA'
    assert 'no_es_una_metrica' not in datos
    assert any('biblioteca' in f for f in datos['_fallos'])
    assert set(resumen_diario.METRICAS) <= set(datos)


def test_la_adopcion_cuenta_tambien_lo_mas_nuevo():
    por_version = {'2.10.3': 2, '2.10.2': 6, '2.10.1': 1, '2.9.11': 1}
    # 2.10.3 son builds de prueba del owner: están al día, no atrasadas.
    assert resumen_diario.adopcion_pct(por_version, '2.10.2') == 80.0
    # 2.9.9 < 2.9.11 aunque como texto salga al revés.
    assert resumen_diario.adopcion_pct({'2.9.9': 1, '2.9.11': 1}, '2.9.11') == 50.0
    assert resumen_diario.adopcion_pct({}, '2.10.2') is None


def test_las_fotos_se_guardan_una_por_dia_y_salen_de_la_mas_nueva():
    conn = sqlite3.connect(':memory:')
    resumen_diario.guardar(conn, '2026-10-22', {'activos_30d': 300})
    resumen_diario.guardar(conn, '2026-10-24', {'activos_30d': 320})
    resumen_diario.guardar(conn, '2026-10-23', {'activos_30d': 310})
    resumen_diario.guardar(conn, '2026-10-24', {'activos_30d': 321})  # rehecha
    fotos = resumen_diario.ultimas(conn, 14)
    assert [f['dia'] for f in fotos] == ['2026-10-24', '2026-10-23', '2026-10-22']
    assert fotos[0]['datos']['activos_30d'] == 321


def test_el_panel_calcula_todas_las_medidas_sin_reventar():
    import main  # noqa: F401  (monta `main.db`)
    import routes.admin_panel as panel
    import sync_endpoints
    sync_endpoints._get_conn()  # las tablas de sync.db, como en Render
    datos = resumen_diario.calcular(panel._medidas_del_resumen())
    # En una BD de test vacía puede haber números a 0, pero ningún fallo: un
    # fallo aquí es un NameError o una columna que no existe.
    assert datos['_fallos'] == [], datos['_fallos']
    assert datos['version_actual'] == main.API_VERSION


def test_el_endpoint_del_resumen_lee_y_recalcula():
    import main
    import sync_endpoints
    sync_endpoints._get_conn()
    cliente = TestClient(main.app)
    r = cliente.post('/admin/resumen/recalcular')
    assert r.status_code == 200, r.text
    cuerpo = r.json()
    assert cuerpo['hoy']['dia'] == resumen_diario.hoy()
    assert cuerpo['calculando'] is False
    assert cuerpo['metricas'] == list(resumen_diario.METRICAS)
    r2 = cliente.get('/admin/resumen')
    assert r2.status_code == 200
    assert r2.json()['hoy']['dia'] == resumen_diario.hoy()
    assert r2.json()['calculando'] is False, 'la de hoy ya está: no se rehace'


# ── El catálogo ───────────────────────────────────────────────────────────


@pytest.fixture()
def bd():
    """Una `analysis.db` con el esquema y los índices de verdad."""
    from database import AnalysisDB
    ruta = os.path.join(tempfile.mkdtemp(prefix='catalogo-'), 'analysis.db')
    AnalysisDB(ruta)
    conn = sqlite3.connect(ruta)
    filas = [
        # id/fp, artista, título, bpm, camelot, género, fecha, cluster, huella
        ('f1', 'Oxia', 'Domino', 125.0, '8A', 'Techno', '2026-10-01', 'c1', 'x'),
        ('f2', 'Oxia', 'Domino (Radio Edit)', 125.0, '8A', 'Techno', '2026-10-03', 'c1', 'x'),
        ('f3', 'Jam & Spoon', 'Age of Love', 132.5, '4A', 'Trance', '2026-10-02', None, None),
        ('f4', 'Nadie', 'Escuchado', 0.0, None, None, '2026-10-05', None, None),
        ('f5', 'Julian Jeweil', 'Air Conditionné', 126.0, '9A', 'Minimal', '2026-10-04', None, 'x'),
        ('f6', '100%_raro', 'Tema_con_guion', 128.0, '8A', 'Techno', '2026-09-30', None, None),
    ]
    for fp, a, t, bpm, cam, gen, fecha, cluster, huella in filas:
        conn.execute(
            "INSERT INTO tracks (id, filename, artist, title, bpm, camelot, genre, "
            "analyzed_at, fingerprint, acoustic_id, chromaprint, platform, "
            "analysis_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (fp, f'/Users/alguien/{t}.mp3', a, t, bpm, cam, gen, fecha, fp,
             cluster, huella, 'windows',
             json.dumps({'bpm_source': 'rekordbox' if fp == 'f1' else 'analysis'})))
    conn.execute("INSERT INTO track_popularity (fingerprint, dj_count, last_analyzed) "
                 "VALUES ('c1', 7, '2026-10-03')")
    conn.execute("INSERT INTO track_popularity (fingerprint, dj_count, last_analyzed) "
                 "VALUES ('f3', 3, '2026-10-02')")
    conn.execute("INSERT INTO track_popularity (fingerprint, dj_count, last_analyzed) "
                 "VALUES ('f5', 1, '2026-10-04')")
    conn.commit()
    yield conn
    conn.close()


def test_solo_lo_analizado_y_lo_mas_nuevo_primero(bd):
    p = catalogo.pagina_del_catalogo(bd)
    assert [t['fingerprint'] for t in p['temas']] == ['f5', 'f2', 'f3', 'f1', 'f6']
    assert p['total'] == 5, 'la fila a BPM 0 (lo que siembra Escuchar) no cuenta'
    assert p['hay_mas'] is False


def test_sin_nombre_de_fichero_ni_aparato(bd):
    tema = catalogo.pagina_del_catalogo(bd)['temas'][0]
    texto = json.dumps(tema)
    assert 'filename' not in tema and 'file_name' not in tema
    assert '/Users/alguien' not in texto
    assert not any('device' in k for k in tema)


def test_cada_tema_dice_de_donde_salio_su_bpm_sus_djs_y_sus_versiones(bd):
    temas = {t['fingerprint']: t for t in catalogo.pagina_del_catalogo(
        bd, base_url='https://render', con_preview=lambda fp: fp == 'f1')['temas']}
    assert temas['f1']['bpm_source'] == 'rekordbox'
    assert temas['f1']['djs'] == 7, 'la popularidad va por el cluster'
    assert temas['f1']['versiones'] == 2
    assert temas['f3']['djs'] == 3 and temas['f3']['versiones'] == 1
    assert temas['f1']['con_huella'] is True and temas['f3']['con_huella'] is False
    assert temas['f1']['preview_url'] == 'https://render/preview/f1'
    assert temas['f3']['preview_url'] == ''
    assert temas['f1']['artwork_url'] == 'https://render/artwork/f1?online=0'


def test_paginado(bd):
    p0 = catalogo.pagina_del_catalogo(bd, por_pagina=2)
    p1 = catalogo.pagina_del_catalogo(bd, por_pagina=2, pagina=1)
    p2 = catalogo.pagina_del_catalogo(bd, por_pagina=2, pagina=2)
    assert [len(p0['temas']), len(p1['temas']), len(p2['temas'])] == [2, 2, 1]
    assert p0['hay_mas'] and p1['hay_mas'] and not p2['hay_mas']


def test_buscar_por_artista_o_titulo_y_un_comodin_es_texto(bd):
    p = catalogo.pagina_del_catalogo(bd, q='oxia')
    assert {t['fingerprint'] for t in p['temas']} == {'f1', 'f2'}
    assert p['total'] == 2
    assert {t['fingerprint'] for t in catalogo.pagina_del_catalogo(bd, q='age of')['temas']} == {'f3'}
    # «%» y «_» son letras, no comodines de LIKE.
    assert [t['fingerprint'] for t in catalogo.pagina_del_catalogo(bd, q='100%_')['temas']] == ['f6']
    # Como comodín, «o%o» casaría con Domino, Oxia… Como texto, con nada.
    assert catalogo.pagina_del_catalogo(bd, q='o%o')['temas'] == []
    assert catalogo.pagina_del_catalogo(bd, q='a_e')['temas'] == []


def test_filtros(bd):
    def fps(**kw):
        return [t['fingerprint'] for t in catalogo.pagina_del_catalogo(bd, **kw)['temas']]
    assert fps(genero='techno') == ['f2', 'f1', 'f6']
    assert fps(camelot='8a') == ['f2', 'f1', 'f6']
    assert fps(bpm_min=126, bpm_max=130) == ['f5', 'f6']
    assert catalogo.pagina_del_catalogo(bd, genero='techno')['total'] == 3, \
        'con filtros el total también sale de los índices'


def _mas_datos(bd):
    """Lo que la fixture no rellena: energía, tipo, motor, plataforma, ISRC."""
    for fp, energia, tipo, motor, plataforma, isrc in (
            ('f1', 8, 'peak_time', 'render', 'windows', 'GBAAA0000001'),
            ('f2', 8, 'peak_time', 'local_engine', 'macos-dmg', ''),
            ('f3', 5, 'anthem', None, 'ios', 'DEBBB0000002'),
            ('f5', 3, 'warmup', 'render', 'android', None),
            ('f6', 9, 'closing', 'render', 'windows', None)):
        bd.execute("UPDATE tracks SET energy_dj=?, track_type=?, engine_source=?, "
                   "platform=?, isrc=? WHERE id=?",
                   (energia, tipo, motor, plataforma, isrc, fp))
    bd.commit()


def test_los_filtros_de_la_biblioteca_y_los_del_panel(bd):
    """Owner, 2026-10-27: «los mismos filtros que tiene la biblioteca. Tipo,
    bpm, estilo, tonalidad…». Y los del panel: plataforma, motor, huella,
    ISRC y fecha."""
    _mas_datos(bd)

    def fps(**kw):
        return [t['fingerprint'] for t in catalogo.pagina_del_catalogo(bd, **kw)['temas']]
    assert fps(energia_min=8, energia_max=10) == ['f2', 'f1', 'f6']
    assert fps(energia_max=5) == ['f5', 'f3']
    assert fps(tipo='Peak Time') == ['f2', 'f1'], 'el nombre de la app vale'
    assert fps(plataforma='windows') == ['f1', 'f6']
    assert fps(motor='render') == ['f5', 'f1', 'f6']
    assert fps(motor='sin_sellar') == ['f3']
    assert fps(motor='lo_que_sea') == fps(), 'un motor desconocido no filtra'
    assert fps(huella='con') == ['f5', 'f2', 'f1']
    assert fps(huella='sin') == ['f3', 'f6']
    assert fps(isrc='con') == ['f3', 'f1']
    assert fps(isrc='sin') == ['f5', 'f2', 'f6'], 'un ISRC vacío no es un ISRC'
    assert fps(desde='2026-10-02', hasta='2026-10-03') == ['f2', 'f3'], \
        '«hasta» incluye ese día entero'
    assert fps(desde='mal') == fps(), 'una fecha que no lo es no filtra'
    # Cruzados, con la búsqueda y con el total.
    p = catalogo.pagina_del_catalogo(bd, q='oxia', energia_min=8, huella='con',
                                     plataforma='macos-dmg')
    assert [t['fingerprint'] for t in p['temas']] == ['f2']
    assert p['total'] == 1 and p['al_tope'] is False
    # La fila a BPM 0 no sale por ningún filtro.
    bd.execute("UPDATE tracks SET energy_dj=8, platform='windows' WHERE id='f4'")
    assert 'f4' not in fps(energia_min=8) and 'f4' not in fps(plataforma='windows')


def test_ordenar_por_columna_como_la_biblioteca(bd):
    """Owner, 2026-10-28: «al ordenar por columnas ya hace función de filtro».
    Cada columna, en los dos sentidos, y lo que no tiene valor al final."""
    _mas_datos(bd)
    bd.execute("UPDATE tracks SET duration = 300 WHERE id IN ('f1', 'f2')")
    bd.execute("UPDATE tracks SET duration = 200 WHERE id = 'f3'")
    bd.commit()

    def fps(orden, dir):
        return [t['fingerprint'] for t in catalogo.pagina_del_catalogo(
            bd, orden=orden, dir=dir)['temas']]
    assert fps('bpm', 'asc') == ['f1', 'f2', 'f5', 'f6', 'f3']
    # Empate a 125: desempatan artista y título, en ascendente (no el rowid).
    assert fps('bpm', 'desc') == ['f3', 'f6', 'f5', 'f1', 'f2']
    assert fps('titulo', 'asc') == ['f3', 'f5', 'f1', 'f2', 'f6'], 'Age, Air, Domino…'
    assert fps('artista', 'asc')[:2] == ['f6', 'f3'], '«100%_raro», «Jam & Spoon»…'
    assert fps('artista', 'asc')[-2:] == ['f1', 'f2'], 'Oxia, y dentro, por título'
    generos = [t['genre'] for t in catalogo.pagina_del_catalogo(
        bd, orden='genero', dir='asc')['temas']]
    assert generos == sorted(generos)
    assert fps('energia', 'desc')[0] == 'f6' and fps('energia', 'asc')[0] == 'f5'
    assert fps('tipo', 'asc')[0] == 'f3', 'anthem'
    # La tonalidad por su número: 4A, 8A, 8A, 8A, 9A (no «10A» antes que «1A»).
    camelots = [t['camelot'] for t in catalogo.pagina_del_catalogo(
        bd, orden='tonalidad', dir='asc')['temas']]
    assert camelots == ['4A', '8A', '8A', '8A', '9A']
    # Lo que no tiene valor, al final en los dos sentidos.
    assert fps('duracion', 'asc')[:3] == ['f3', 'f1', 'f2']
    assert fps('duracion', 'desc')[:3] == ['f1', 'f2', 'f3'], 'empate: por título'
    assert set(fps('duracion', 'desc')[3:]) == {'f5', 'f6'}
    # Paginado sin perder ni repetir: los de valor y los de sin valor.
    vistos = []
    for pag in range(3):
        vistos += [t['fingerprint'] for t in catalogo.pagina_del_catalogo(
            bd, orden='duracion', dir='asc', pagina=pag, por_pagina=2)['temas']]
    assert sorted(vistos) == ['f1', 'f2', 'f3', 'f5', 'f6']
    assert catalogo.pagina_del_catalogo(bd, orden='bpm', dir='asc')['total'] == 5
    # Buscando, también.
    assert [t['fingerprint'] for t in catalogo.pagina_del_catalogo(
        bd, q='oxia', orden='titulo', dir='desc')['temas']] == ['f2', 'f1']


def test_el_anio_sale_del_analisis(bd):
    bd.execute("UPDATE tracks SET analysis_json = ? WHERE id = 'f3'",
               (json.dumps({'year': 1992}),))
    bd.commit()
    temas = {t['fingerprint']: t for t in catalogo.pagina_del_catalogo(bd)['temas']}
    assert temas['f3']['year'] == '1992'
    assert temas['f1']['year'] is None


def test_buscando_se_mira_todo_lo_que_casa(bd, monkeypatch):
    """Hasta el 2026-12-04 se miraban como mucho 2.000, las primeras POR
    ARTISTA: ordenando por fecha no salían las más nuevas."""
    monkeypatch.setattr(catalogo, 'MAX_COINCIDENCIAS', 2)
    p = catalogo.pagina_del_catalogo(bd, q='o', orden='fecha', dir='desc')
    assert p['al_tope'] is False
    assert p['total'] == 5  # todos menos «Nadie», el de BPM 0
    assert p['temas'][0]['fingerprint'] == 'f5', 'la más nueva primero'


def test_las_opciones_de_los_filtros(bd):
    _mas_datos(bd)
    o = catalogo.opciones_del_catalogo(bd)
    assert o['generos'][0] == {'valor': 'Techno', 'temas': 3}
    assert {g['valor'] for g in o['generos']} == {'Techno', 'Trance', 'Minimal'}
    assert o['plataformas'][0] == {'valor': 'windows', 'temas': 3}
    assert 'peak_time' in o['tipos'] and 'sin_sellar' in o['motores']


def test_las_versiones_del_mismo_audio_juntas(bd):
    p = catalogo.pagina_del_catalogo(bd, cluster='c1')
    assert [t['fingerprint'] for t in p['temas']] == ['f2', 'f1']
    assert p['total'] == 2


def test_por_numero_de_djs_una_fila_por_tema(bd):
    p = catalogo.pagina_del_catalogo(bd, orden='djs')
    fps = [t['fingerprint'] for t in p['temas']]
    # El cluster c1 (7 DJs) sale UNA vez, con su versión más nueva.
    assert fps == ['f2', 'f3', 'f5']
    assert p['total'] == 3
    # Buscando, también por DJs.
    assert [t['fingerprint'] for t in catalogo.pagina_del_catalogo(
        bd, orden='djs', q='a')['temas']][:2] in (['f2', 'f1'], ['f1', 'f2'])


def test_cada_consulta_entra_por_un_indice(bd):
    """Un «SCAN» de `tracks` sin «USING» es leer la tabla entera, con su
    `analysis_json`: segundos en caliente y 35 s en frío en Render."""
    planes = []

    class Espia:
        row_factory = None

        def execute(self, sql, params=()):
            if sql.lstrip().upper().startswith('SELECT') and 'FROM tracks' in sql:
                plan = bd.execute('EXPLAIN QUERY PLAN ' + sql, params).fetchall()
                planes.append((sql, [str(r[-1]) for r in plan]))
            bd.row_factory = self.row_factory
            return bd.execute(sql, params)

    for kw in ({}, {'q': 'oxia'}, {'cluster': 'c1'}, {'orden': 'djs'},
               {'orden': 'djs', 'q': 'oxia'}, {'genero': 'techno'},
               {'genero': 'techno', 'bpm_min': 120, 'camelot': '8A',
                'energia_min': 6, 'energia_max': 9, 'tipo': 'peak_time',
                'plataforma': 'windows', 'motor': 'sin_sellar', 'huella': 'con',
                'isrc': 'sin', 'desde': '2026-01-01', 'hasta': '2026-12-31'},
               {'huella': 'sin', 'isrc': 'con', 'motor': 'render'},
               *({'orden': o, 'dir': d} for o in catalogo.COLUMNAS
                 for d in ('asc', 'desc')),
               {'orden': 'genero', 'dir': 'asc', 'q': 'oxia'},
               {'orden': 'genero', 'dir': 'asc', 'luego': 'tonalidad:desc,bpm:asc'}):
        catalogo.pagina_del_catalogo(Espia(), **kw)
    catalogo.opciones_del_catalogo(Espia())
    assert len(planes) >= 12
    for sql, pasos in planes:
        for paso in pasos:
            if paso.startswith('SCAN') and 'subquery' not in paso:
                assert 'USING' in paso, (sql, pasos)


def test_el_endpoint_del_catalogo(bd):
    import main
    cliente = TestClient(main.app)
    r = cliente.get('/admin/catalogo', params={'q': 'x', 'orden': 'djs', 'por_pagina': 10})
    assert r.status_code == 200, r.text
    assert {'temas', 'pagina', 'por_pagina', 'total', 'hay_mas', 'orden'} <= set(r.json())
    assert cliente.get('/admin/catalogo', params={'orden': 'nombre'}).status_code == 422
    assert cliente.get('/admin/catalogo', params={'por_pagina': 1000}).status_code == 422
    r = cliente.get('/admin/catalogo', params={
        'energia_min': 6, 'energia_max': 9, 'tipo': 'peak_time', 'plataforma': 'ios',
        'motor': 'render', 'huella': 'con', 'isrc': 'sin',
        'desde': '2026-01-01', 'hasta': '2026-12-31'})
    assert r.status_code == 200, r.text
    assert cliente.get('/admin/catalogo', params={'huella': 'quizas'}).status_code == 422
    assert cliente.get('/admin/catalogo', params={'desde': 'ayer'}).status_code == 422
    r = cliente.get('/admin/catalogo', params={'orden': 'tonalidad', 'dir': 'asc'})
    assert r.status_code == 200 and r.json()['dir'] == 'asc'
    assert cliente.get('/admin/catalogo', params={'dir': 'arriba'}).status_code == 422
    r = cliente.get('/admin/catalogo/opciones')
    assert r.status_code == 200, r.text
    assert {'generos', 'plataformas', 'tipos', 'motores'} <= set(r.json())


def test_all_tracks_ya_no_existe():
    import main
    from rutas_montadas import paths_montados

    rutas = paths_montados(main.app)
    assert '/admin/all-tracks' not in rutas
    assert '/admin/catalogo' in rutas and '/admin/resumen' in rutas


# ── La biblioteca de un usuario (2026-10-28) ─────────────────────────────


def test_la_biblioteca_de_un_usuario_con_los_nombres_que_ve(tmp_path, monkeypatch):
    """Owner: «sustitúyeles carpetas por usuarios». Al elegir uno, SU
    biblioteca (de `sync.db`), con sus overrides y sin la ruta del fichero."""
    import routes.admin_panel as ap
    ruta = str(tmp_path / 'sync.db')
    conn = sqlite3.connect(ruta)
    conn.execute(
        "CREATE TABLE sync_items (key TEXT PRIMARY KEY, data_type TEXT NOT NULL, "
        "item_key TEXT NOT NULL, payload TEXT NOT NULL, deleted INTEGER DEFAULT 0, "
        "updated_at TEXT NOT NULL, last_device_id TEXT NOT NULL, "
        "device_type TEXT DEFAULT 'unknown', hash TEXT NOT NULL)")

    def fila(item_key, payload, data_type='analysis', device='mac', deleted=0):
        conn.execute(
            "INSERT INTO sync_items VALUES (?,?,?,?,?,?,?,?,?)",
            (f'{device}|{data_type}|{item_key}', data_type, item_key,
             json.dumps(payload), deleted, '2026-10-28', device, 'macos-dmg', 'h'))

    fila('t1', {'track': {'title': 'Domino', 'artist': 'Oxia',
                          'filePath': '/Users/dj/Music/domino.mp3', 'duration': 412.0},
                'tempo': {'bpm': 125.0}, 'key': {'key': 'Am', 'camelot': '8A'},
                'energy': {'energyDJ': 7}, 'genre': 'Techno', 'trackType': 'peak_time',
                'year': '2004', 'fingerprint': 'fp1', 'analyzedAt': '2026-10-01T10:00:00'})
    fila('t2', {'track': {'title': 'feo_01', 'artist': ''}, 'tempo': {'bpm': 128.0},
                'analyzerVersion': 'imported'})
    fila('t3', {'track': {'title': 'Borrado'}}, deleted=1)
    fila('t9', {'track': {'title': 'De otro'}}, device='pc')
    fila('all_overrides', {'overrides': {'t2': {'title': 'Bonito', 'artist': 'DJ X',
                                                 'style': 'House', 'bpmAdjust': 0.0}}},
         data_type='override')
    conn.commit()
    conn.close()
    monkeypatch.setattr(ap, '_SYNC_DB_PATH', ruta)

    r = ap._biblioteca_de('mac')
    temas = {t['id']: t for t in r['temas']}
    assert set(temas) == {'t1', 't2'}, 'ni lo borrado ni lo de otro aparato'
    t1 = temas['t1']
    assert (t1['title'], t1['artist'], t1['bpm'], t1['camelot'], t1['energy_dj'],
            t1['genre'], t1['track_type'], t1['year'], t1['duration']) == \
        ('Domino', 'Oxia', 125.0, '8A', 7, 'Techno', 'peak_time', '2004', 412.0)
    assert '/Users/dj' not in json.dumps(r), 'sin la ruta del fichero'
    t2 = temas['t2']
    assert (t2['title'], t2['artist'], t2['genre']) == ('Bonito', 'DJ X', 'House')
    assert t2['sin_audio'] is True and t1['sin_audio'] is False

    import main
    cliente = TestClient(main.app)
    r = cliente.get('/admin/catalogo/usuario/mac')
    assert r.status_code == 200, r.text
    assert len(r.json()['temas']) == 2


# ── El orden encadenado y la foto (auditoría del 2026-12-04) ─────────────


def _ins(bd, i, **kw):
    v = dict(artist='A', title=f'T{i:03d}', bpm=128.0, camelot=None, genre=None,
             energy_dj=None, track_type=None, duration=None,
             analyzed_at=f'2026-10-01T10:00:{i % 60:02d}', year=None)
    v.update(kw)
    bd.execute(
        "INSERT OR REPLACE INTO tracks (id, filename, artist, title, bpm, camelot, genre, "
        "energy_dj, track_type, duration, analyzed_at, year, fingerprint, analysis_json) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f'x{i}', 'f', v['artist'], v['title'], v['bpm'], v['camelot'], v['genre'],
         v['energy_dj'], v['track_type'], v['duration'], v['analyzed_at'], v['year'],
         f'x{i}', '{}'))


def _todo(bd, **kw):
    """Todas las páginas, de 3 en 3, con la foto de la primera."""
    vistos, pag, foto = [], 0, None
    while True:
        p = catalogo.pagina_del_catalogo(bd, pagina=pag, por_pagina=3, foto=foto, **kw)
        vistos += p['temas']
        foto = p['foto']
        if not p['hay_mas']:
            return vistos
        pag += 1


def test_por_tonalidad_y_despues_por_genero(bd):
    """Owner: «si ordeno por tonalidad y después por género deberían salirme
    todos los del mismo género ordenados por tonalidad». El último clic manda
    (`orden`) y el anterior desempata (`luego`)."""
    bd.execute("DELETE FROM tracks")
    datos = [('House', '9A'), ('Techno', '2B'), ('techno', '1A'), ('House', '1A'),
             ('Techno', '12A'), (None, '3A'), ('Trance', None), ('House', None)]
    for i, (g, k) in enumerate(datos):
        _ins(bd, i, genre=g, camelot=k)
    bd.commit()
    temas = _todo(bd, orden='genero', dir='asc', luego='tonalidad:asc')
    assert [(t['genre'], t['camelot']) for t in temas] == [
        ('House', '1A'), ('House', '9A'), ('House', None),
        ('techno', '1A'), ('Techno', '12A'), ('Techno', '2B'),
        ('Trance', None), (None, '3A')]
    # Y al revés: la tonalidad manda y el género desempata.
    temas = _todo(bd, orden='tonalidad', dir='asc', luego='genero:asc')
    assert [(t['camelot'], t['genre']) for t in temas][:4] == [
        ('1A', 'House'), ('1A', 'techno'), ('3A', None), ('9A', 'House')]


def test_el_texto_sin_mayusculas_ni_acentos_y_lo_vacio_al_final(bd):
    bd.execute("DELETE FROM tracks")
    for i, t in enumerate(['Zeta', 'ábaco', 'Abeto', '¡Hola!', ' espacio', '', None, 'Être']):
        _ins(bd, i, title=t)
    bd.commit()
    asc = [t['title'] for t in _todo(bd, orden='titulo', dir='asc')]
    assert asc[:6] == ['ábaco', 'Abeto', ' espacio', 'Être', '¡Hola!', 'Zeta']
    desc = [t['title'] for t in _todo(bd, orden='titulo', dir='desc')]
    assert desc[:6] == ['Zeta', '¡Hola!', 'Être', ' espacio', 'Abeto', 'ábaco']
    assert set(asc[6:]) == set(desc[6:]) == {''}, 'sin título, al final en los dos'


def test_la_tonalidad_como_la_biblioteca(bd):
    """1A…12A y después 1B…12B, como `TrackSorter`; lo que no es un Camelot,
    al final."""
    bd.execute("DELETE FROM tracks")
    for i, k in enumerate(['1B', '12A', 'Am', '10A', '2A', '1A', '08a', '']):
        _ins(bd, i, camelot=k)
    bd.commit()
    assert [t['camelot'] for t in _todo(bd, orden='tonalidad', dir='asc')][:6] == [
        '1A', '2A', '08a', '10A', '12A', '1B']


def test_el_anio_tiene_columna_y_se_rellena(bd):
    from database import AnalysisDB, anio_de
    assert [anio_de(v) for v in (1992, '2019-05-03', 'x', None, '12345')] == [
        '1992', '2019', '', '', '']
    bd.execute("DELETE FROM tracks")
    for i, a in enumerate([2001, None, '1985', '2019-05-03']):
        bd.execute(
            "INSERT INTO tracks (id, filename, artist, title, bpm, analyzed_at, "
            "fingerprint, analysis_json) VALUES (?,?,?,?,?,?,?,?)",
            (f'y{i}', 'f', 'A', f'T{i}', 128.0, '2026-10-01', f'y{i}',
             json.dumps({'year': a} if a else {})))
    bd.commit()
    ruta = bd.execute("PRAGMA database_list").fetchone()[2]
    assert AnalysisDB(ruta).rellenar_el_anio() == 4
    assert AnalysisDB(ruta).rellenar_el_anio() == 0, 'no se vuelve a mirar'
    temas = _todo(bd, orden='anio', dir='desc')
    assert [t['year'] for t in temas] == ['2019', '2001', '1985', None]


def test_save_track_escribe_el_anio(bd):
    from database import AnalysisDB
    ruta = bd.execute("PRAGMA database_list").fetchone()[2]
    AnalysisDB(ruta).save_track({
        'id': 'n1', 'filename': 'n.mp3', 'duration': 200.0, 'bpm': 128.0,
        'energy_dj': 5, 'genre': 'Techno', 'track_type': 'peak_time',
        'year': '1999'})
    assert bd.execute("SELECT year FROM tracks WHERE id = 'n1'").fetchone()[0] == '1999'


def test_la_foto_no_repite_ni_pierde_aunque_render_guarde_mientras(bd):
    """Hasta el 2026-12-04 cada página era un OFFSET sobre la tabla viva: un
    análisis nuevo repetía el último de la página anterior, y volver a guardar
    un tema (`INSERT OR REPLACE` le cambia el `rowid`) lo repetía y se comía
    otro."""
    bd.execute("DELETE FROM tracks")
    for i in range(20):
        _ins(bd, i, genre='Techno')
    bd.commit()
    p0 = catalogo.pagina_del_catalogo(bd, orden='genero', dir='asc', por_pagina=5)
    vistos = [t['fingerprint'] for t in p0['temas']]
    _ins(bd, 99, genre='Techno', analyzed_at='2026-12-04')  # entra uno nuevo
    _ins(bd, 0, genre='Techno')                              # se re-guarda uno
    bd.commit()
    pag = 1
    while True:
        p = catalogo.pagina_del_catalogo(bd, orden='genero', dir='asc', por_pagina=5,
                                         pagina=pag, foto=p0['foto'])
        vistos += [t['fingerprint'] for t in p['temas']]
        if not p['hay_mas']:
            break
        pag += 1
    assert sorted(vistos) == sorted(f'x{i}' for i in range(20)), 'ni repetidos ni perdidos'
    # Sin foto (o con otro orden) se hace una nueva, con lo de ahora.
    assert catalogo.pagina_del_catalogo(bd, orden='genero', dir='asc')['total'] == 21


def test_leer_ordenes_no_repite_columnas_ni_admite_otras():
    assert catalogo.leer_ordenes('genero', 'asc', 'tonalidad:desc,genero:desc,x:asc,bpm') == [
        ('genero', 'asc'), ('tonalidad', 'desc'), ('bpm', 'asc')]
    assert catalogo.leer_ordenes('nada', 'asc') == [('fecha', 'desc')]

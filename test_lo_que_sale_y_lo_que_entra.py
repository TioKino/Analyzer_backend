"""Lo que el servidor da a cualquiera y lo que acepta de cualquiera (auditoría
del 2026-12-27).

    pytest -q test_lo_que_sale_y_lo_que_entra.py
"""

import io
import os
import re
import shutil
import sqlite3
import subprocess
import uuid

import pytest

AQUI = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture()
def m():
    import main

    return main


@pytest.fixture()
def client(m):
    from fastapi.testclient import TestClient

    return TestClient(m.app)


# ── El nombre del fichero de otro DJ ────────────────────────────────────────

def test_el_nombre_del_fichero_no_sale(client, m):
    """La ficha de un tema es de todos; cómo llama un DJ a sus ficheros, no.
    Se daba a cualquiera que preguntara por la huella o por artista y título."""
    fp, artista = uuid.uuid4().hex, f'Artista {uuid.uuid4().hex[:6]}'
    m.db.save_track({
        'id': fp, 'fingerprint': fp, 'filename': 'PROMO de Juan no pasar.mp3',
        'artist': artista, 'title': 'Tema', 'duration': 300, 'bpm': 128.0,
        'bpm_source': 'analysis', 'key': 'Am', 'camelot': '8A',
        'energy_dj': 6, 'genre': 'Techno', 'track_type': 'peak_time'})
    respuestas = [
        client.get('/search-analyzed', params={'artist': artista,
                                               'title': 'Tema'}),
        client.post('/search-analyzed/batch', json={
            'temas': [{'artist': artista, 'title': 'Tema'}]}),
        client.get(f'/analysis/by-fingerprint/{fp}'),
        client.post('/analysis/by-fingerprint/batch',
                    json={'fingerprints': [fp]})]
    for r in respuestas:
        assert r.status_code == 200 and '128' in r.text
        assert 'Juan' not in r.text and 'filename' not in r.text


# ── El borrado total de la base ─────────────────────────────────────────────

def _con_filas(ruta):
    conn = sqlite3.connect(ruta)
    try:
        return {t for (t,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'")
            if conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]}
    finally:
        conn.close()


def test_el_reset_vacia_todo_menos_lo_que_dice(client, m, monkeypatch):
    """La lista de tablas estaba escrita a mano: diez de las que llegaron
    después (los votos de la comunidad entre ellas) sobrevivían al reset."""
    import sync_endpoints as s

    monkeypatch.setattr(m, 'ADMIN_TOKEN', 'clave')
    aparato = f'd-{uuid.uuid4().hex}'
    fp = uuid.uuid4().hex
    client.post('/sync/register', json={'device_id': aparato,
                                        'device_type': 'macos-dmg'})
    for ruta, cuerpo in [
            ('/community/override', {'fingerprint': fp, 'field': 'genre',
                                     'value': 'Trance', 'device_id': aparato}),
            ('/community/rate', {'fingerprint': fp, 'rating': 5,
                                 'device_id': aparato}),
            ('/community/notes', {'fingerprint': fp, 'note_text': 'hola',
                                  'device_id': aparato})]:
        assert client.post(ruta, json=cuerpo).status_code == 200
    client.post('/client-event', json={'event_name': 'app_opened'})
    conn = s._get_conn()
    conn.execute('INSERT OR REPLACE INTO aparatos_borrados (device_id, '
                 "borrado_at, solicitud) VALUES ('muerto', '2026-12-01', 's')")
    conn.commit()
    antes = _con_filas(m.db.db_path) | _con_filas(s._DB_PATH)
    assert {'community_overrides', 'community_vote_sources',
            'users'} <= antes, antes
    r = client.delete('/admin/reset-database', params={'confirm': 'CONFIRMAR'},
                      headers={'Authorization': 'Bearer clave'})
    assert r.status_code == 200, r.text
    quedan = _con_filas(m.db.db_path) | _con_filas(s._DB_PATH)
    assert quedan <= m._NO_SE_RESETEA, quedan
    assert 'aparatos_borrados' in quedan and 'events' in quedan


# ── Lo que no cabe ──────────────────────────────────────────────────────────

def _tope(maximo=100, maximo_json=50):
    """Una app de mentira detrás del tope, que apunta lo que le llega."""
    from fastapi import FastAPI, Request

    from validation import TopeDelCuerpo

    app, leido = FastAPI(), []

    @app.post('/x')
    async def x(req: Request):
        leido.append(len(await req.body()))
        return {'ok': True}

    app.add_middleware(TopeDelCuerpo, maximo=maximo, maximo_json=maximo_json)
    from fastapi.testclient import TestClient

    return TestClient(app, raise_server_exceptions=False), leido


def test_un_cuerpo_que_no_cabe_ni_se_lee():
    c, leido = _tope()
    assert c.post('/x', content=b'a' * 100).status_code == 200
    assert c.post('/x', content=b'a' * 101).status_code == 413
    json_ = {'Content-Type': 'application/json'}
    assert c.post('/x', content=b'1' * 51, headers=json_).status_code == 413
    assert c.post('/x', content=b'1' * 50, headers=json_).status_code == 200
    assert leido == [100, 50]


def test_a_trozos_y_sin_decir_cuanto_tampoco():
    c, leido = _tope()
    r = c.post('/x', content=(b'a' * 40 for _ in range(10)))
    assert r.status_code >= 400 and leido == []
    assert c.post('/x', content=(b'a' * 40 for _ in range(2))).status_code == 200


def test_el_servidor_lo_lleva_puesto(client, m):
    r = client.post('/check-analyzed-by-fingerprint', content=b'{}', headers={
        'Content-Type': 'application/json',
        'Content-Length': str(m.MAX_UPLOAD_BYTES + 1)})
    assert r.status_code == 413


# ── La rejilla que manda un DJ ──────────────────────────────────────────────

@pytest.mark.parametrize('malo', [
    '"bpm_adjust": NaN', '"beat_offset": Infinity', '"original_bpm": -1',
    '"bpm_adjust": 9000'])
def test_una_rejilla_imposible_no_se_guarda(client, malo):
    r = client.post(
        '/community/beat-grid', headers={'Content-Type': 'application/json'},
        content='{"fingerprint": "ab", "device_id": "d1", %s}' % malo)
    assert r.status_code == 400


# ── ffmpeg, el que lleva la app ─────────────────────────────────────────────

def test_nadie_llama_a_ffmpeg_por_su_nombre():
    malos = []
    ficheros = [f for f in os.listdir(AQUI) if f.endswith('.py')]
    ficheros += [f'routes/{f}' for f in os.listdir(os.path.join(AQUI, 'routes'))
                 if f.endswith('.py')]
    for f in ficheros:
        if os.path.basename(f).startswith('test_'):
            continue
        with open(os.path.join(AQUI, f), encoding='utf-8') as fh:
            for i, linea in enumerate(fh, 1):
                if re.search(r"""(?<!\w)\[\s*['"]ff(mpeg|probe)['"]\s*,""",
                             linea.split('#')[0]):
                    malos.append(f'{f}:{i}')
    assert malos == [], 'usa audio_helpers.ffmpeg_bin()'


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='sin ffmpeg')
def test_un_m4a_se_analiza_sin_ffmpeg_en_el_path(m, monkeypatch, tmp_path):
    """En Windows nadie más sabe abrir un .m4a, y el ffmpeg de la app no está
    en el PATH: no se analizaba ninguno con el motor local."""
    f = str(tmp_path / 't.m4a')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                    'sine=frequency=220:duration=8', '-c:a', 'aac', f],
                   check=True)
    monkeypatch.setenv('FFMPEG_BIN', shutil.which('ffmpeg'))
    monkeypatch.setenv('PATH', '/no-hay-nada')
    y, sr = m.robust_audio_load(f)
    assert 7.5 < len(y) / sr < 8.5
    assert 7.5 < m.duracion_del_audio(f) < 8.5


# ── Artista y título según el nombre del fichero ────────────────────────────

@pytest.mark.parametrize('nombre,artista,titulo', [
    ('808 State - Pacific.mp3', '808 State', 'Pacific'),
    ('2 Unlimited - No Limit.flac', '2 Unlimited', 'No Limit'),
    ('50 Cent - In Da Club.mp3', '50 Cent', 'In Da Club'),
    ('01 - 808 State - Cubik.aiff', '808 State', 'Cubik'),
    ('01 Daft Punk - Da Funk.mp3', 'Daft Punk', 'Da Funk'),
    ('12 Daft Punk - Da Funk.mp3', 'Daft Punk', 'Da Funk'),
    ('03. Bicep - Glue.wav', 'Bicep', 'Glue'),
    ('1-05 Bicep - Glue.m4a', 'Bicep', 'Glue'),
    ('8A - 126 - Bicep - Glue.mp3', 'Bicep', 'Glue'),
    ('128 - Bicep - Glue.mp3', 'Bicep', 'Glue'),
    ('Bicep - Glue (VIP).mp3', 'Bicep', 'Glue (VIP)'),
    ('Bicep - Glue [ABC123].mp3', 'Bicep', 'Glue'),
    ('Jay-Z - 99 Problems.mp3', 'Jay-Z', '99 Problems'),
    ('bicep_-_glue_(remix).mp3', 'bicep', 'glue (remix)'),
    ('Bicep – Glue.aif', 'Bicep', 'Glue'),
    ('Bicep-Glue.mp3', 'Bicep', 'Glue'),
    ('01-bicep-glue.mp3', 'bicep', 'glue'),
    ('Bicep - Glue (Original Mix).mp3', 'Bicep', 'Glue'),
    ('Glue.mp3', None, 'Glue'), ('Untitled 01.mp3', None, 'Untitled 01'),
    ('01.mp3', None, '01'), ('St. Germain - Rose Rouge', 'St. Germain',
                              'Rose Rouge')])
def test_el_nombre_del_fichero(m, nombre, artista, titulo):
    assert m.parse_filename(nombre) == {'artist': artista, 'title': titulo}


# ── Una portada enorme ──────────────────────────────────────────────────────

def test_una_imagen_gigante_no_se_abre():
    """Colores planos: unos KB en disco, cientos de MB al abrirla."""
    from PIL import Image

    import portadas

    img = Image.new('RGB', (9000, 9000), (1, 2, 3))
    b = io.BytesIO()
    img.save(b, 'PNG')
    assert portadas.reducir(b.getvalue()) is None
    b = io.BytesIO()
    img.save(b, 'JPEG', quality=95)
    pequena = portadas.reducir(b.getvalue())
    assert max(Image.open(io.BytesIO(pequena)).size) == 600

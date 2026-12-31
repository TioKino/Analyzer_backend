"""
MEMORIA COLECTIVA — "que gano MI biblioteca" (FASE 4 retencion).

Cubre get_community_updates_for_library: conteo de tracks propios que
recibieron aportaciones de OTROS DJs, exclusion del propio device, filtro
temporal `since` y agregacion por CLUSTER acustico (mismo audio, otro codec).
"""

import os
import tempfile
from datetime import datetime, timedelta

from database import AnalysisDB


def _db():
    return AnalysisDB(os.path.join(tempfile.mkdtemp(), 'libupd.db'))


def _iso(days_ago=0):
    return (datetime.utcnow() - timedelta(days=days_ago)).isoformat()


def _add_cue(db, fingerprint, device_id, when, pos=1000):
    conn = db._open_conn()
    conn.execute(
        'INSERT OR REPLACE INTO community_cues '
        '(fingerprint, device_id, cue_type, position_ms, note, created_at) '
        'VALUES (?,?,?,?,?,?)',
        (fingerprint, device_id, 'hot', pos, 'x', when))
    conn.commit()
    conn.close()


def _add_rating(db, fingerprint, device_id, when, rating=5):
    conn = db._open_conn()
    conn.execute(
        'INSERT OR REPLACE INTO track_ratings '
        '(fingerprint, device_id, rating, rated_at) VALUES (?,?,?,?)',
        (fingerprint, device_id, rating, when))
    conn.commit()
    conn.close()


def _dos_djs(db, fingerprint, when, pos=1000):
    """Dos DJs marcan lo mismo: hay zona, que es lo que se ve de los cues."""
    _add_cue(db, fingerprint, 'otroDJ', when, pos)
    _add_cue(db, fingerprint, 'otraDJ', when, pos + 200)


def _add_grid(db, fingerprint, device_id, when, off=0.01, primer=1.0):
    conn = db._open_conn()
    conn.execute(
        'INSERT OR REPLACE INTO beat_grid_corrections (fingerprint, device_id, '
        'bpm_adjust, beat_offset, original_bpm, first_beat, created_at, '
        'updated_at) VALUES (?,?,0,?,128,?,?,?)',
        (fingerprint, device_id, off, primer, when, when))
    conn.commit()
    conn.close()


def test_biblioteca_vacia_devuelve_cero():
    db = _db()
    out = db.get_community_updates_for_library([])
    assert out['tracks_updated'] == 0
    assert out['examples'] == []


def test_cuenta_aportacion_de_otros_djs():
    db = _db()
    _dos_djs(db, 'fpA', _iso(1))
    out = db.get_community_updates_for_library(['fpA'])
    assert out['tracks_updated'] == 1
    assert out['by_type'].get('cues') == 1


def test_solo_cuenta_lo_que_el_dj_puede_ver():
    """El cue de UN DJ no forma zona y la rejilla de uno o dos no llega a
    nadie: decir «ha mejorado» mandaba a un tema en el que no hay nada."""
    db = _db()
    _add_cue(db, 'fpA', 'otroDJ', _iso(1))
    _add_grid(db, 'fpB', 'otroDJ', _iso(1))
    _add_grid(db, 'fpB', 'otraDJ', _iso(1))
    for d in ('otroDJ', 'otraDJ'):
        db.submit_community_override('fpC', d, 'genre', 'Techno')
    out = db.get_community_updates_for_library(['fpA', 'fpB', 'fpC'])
    assert out == {'tracks_updated': 0, 'by_type': {}, 'examples': []}

    _add_cue(db, 'fpA', 'otraDJ', _iso(1), pos=1500)
    _add_grid(db, 'fpB', 'tercero', _iso(1))
    db.submit_community_override('fpC', 'tercero', 'genre', 'Techno')
    out = db.get_community_updates_for_library(['fpA', 'fpB', 'fpC'])
    assert out['tracks_updated'] == 3
    assert out['by_type'] == {'cues': 1, 'beat_grid': 1, 'corrections': 1}


def test_una_nota_oculta_no_cuenta():
    db = _db()
    conn = db._open_conn()
    conn.execute("INSERT INTO community_notes (id, fingerprint, device_id, "
                 "note_text, created_at) VALUES (1,'fpA','otroDJ','x',?)",
                 (_iso(1),))
    conn.commit()
    assert db.get_community_updates_for_library(
        ['fpA'])['by_type'] == {'notes': 1}
    for v in ('a', 'b', 'c'):
        conn.execute('INSERT INTO community_note_denuncias (note_id, voter, '
                     'created_at) VALUES (1,?,?)', (v, _iso(1)))
    conn.commit()
    conn.close()
    assert db.get_community_updates_for_library(
        ['fpA'])['tracks_updated'] == 0


def test_excluye_mis_propias_aportaciones():
    """Contar lo que aporto YO como 'mejora de la comunidad' seria mentira."""
    db = _db()
    _add_cue(db, 'fpA', 'otroDJ', _iso(10))
    _add_cue(db, 'fpA', 'yo', _iso(1))
    out = db.get_community_updates_for_library(
        ['fpA'], since=_iso(5), exclude_device_id='yo')
    assert out['tracks_updated'] == 0
    # Pero si lo aporta otro, SI cuenta.
    _add_cue(db, 'fpA', 'otroDJ', _iso(1), pos=2000)
    out = db.get_community_updates_for_library(
        ['fpA'], since=_iso(5), exclude_device_id='yo')
    assert out['tracks_updated'] == 1


def test_excluye_las_de_todos_mis_aparatos():
    """Los cues que puse ayer en el ordenador no son trabajo de otro DJ cuando
    abro el móvil."""
    db = _db()
    db.aparatos_de = lambda d: (['mi_pc', 'mi_movil']
                                if d in ('mi_pc', 'mi_movil') else [d])
    db.cuentas_de = lambda ids: {i: 'yo' for i in ids if i.startswith('mi_')}
    _add_rating(db, 'fpA', 'mi_pc', _iso(1))
    out = db.get_community_updates_for_library(
        ['fpA'], exclude_device_id='mi_movil')
    assert out['tracks_updated'] == 0
    _add_rating(db, 'fpA', 'otroDJ', _iso(1))
    out = db.get_community_updates_for_library(
        ['fpA'], exclude_device_id='mi_movil')
    assert out['by_type'] == {'ratings': 1}


def test_filtro_since_ignora_lo_viejo():
    db = _db()
    _dos_djs(db, 'fpA', _iso(10))       # viejo
    out = db.get_community_updates_for_library(['fpA'], since=_iso(5))
    assert out['tracks_updated'] == 0
    _add_cue(db, 'fpA', 'otroDJ', _iso(1), pos=2000)  # reciente
    out = db.get_community_updates_for_library(['fpA'], since=_iso(5))
    assert out['tracks_updated'] == 1


def test_solo_cuenta_mis_tracks():
    db = _db()
    _dos_djs(db, 'fpMio', _iso(1))
    _dos_djs(db, 'fpAjeno', _iso(1))
    out = db.get_community_updates_for_library(['fpMio'])
    assert out['tracks_updated'] == 1


def test_varias_fuentes_no_duplican_el_track():
    """Un mismo track con cue + rating cuenta UNA vez en tracks_updated,
    pero aparece en los dos by_type."""
    db = _db()
    _dos_djs(db, 'fpA', _iso(1))
    _add_rating(db, 'fpA', 'otroDJ2', _iso(1))
    out = db.get_community_updates_for_library(['fpA'])
    assert out['tracks_updated'] == 1
    assert out['by_type'].get('cues') == 1
    assert out['by_type'].get('ratings') == 1


def test_agrega_por_cluster_acustico():
    """Otro DJ pone cues en SU copia (otro codec -> otro fingerprint). Como
    comparten cluster acustico, debe contar para MI copia."""
    db = _db()
    conn = db._open_conn()
    conn.execute(
        "INSERT INTO tracks (id, fingerprint, filename, acoustic_id) "
        "VALUES (?,?,?,?)", ('id1', 'fpMio', 'a.mp3', 'CLUSTER1'))
    conn.execute(
        "INSERT INTO tracks (id, fingerprint, filename, acoustic_id) "
        "VALUES (?,?,?,?)", ('id2', 'fpOtraCopia', 'a.flac', 'CLUSTER1'))
    conn.commit()
    conn.close()
    _add_cue(db, 'fpOtraCopia', 'otroDJ', _iso(1))
    _add_cue(db, 'fpMio', 'otraDJ', _iso(1), pos=1500)
    out = db.get_community_updates_for_library(['fpMio'])
    assert out['tracks_updated'] == 1, 'el cluster debe agregar la otra copia'


def test_examples_traen_artista_y_titulo():
    db = _db()
    conn = db._open_conn()
    conn.execute(
        "INSERT INTO tracks (id, fingerprint, filename, artist, title) "
        "VALUES (?,?,?,?,?)", ('id1', 'fpA', 'a.mp3', 'Oxia', 'Domino'))
    conn.commit()
    conn.close()
    _dos_djs(db, 'fpA', _iso(1))
    out = db.get_community_updates_for_library(['fpA'])
    assert out['tracks_updated'] == 1
    assert out['examples'] and out['examples'][0]['artist'] == 'Oxia'
    assert out['examples'][0]['title'] == 'Domino'


def test_una_biblioteca_grande_no_se_pasa_de_variables():
    db = _db()
    fps = [f'{i:032x}' for i in range(40_000)]
    _dos_djs(db, fps[-1], _iso(1))
    out = db.get_community_updates_for_library(fps, since=_iso(5),
                                               exclude_device_id='yo')
    assert out['tracks_updated'] == 1


# ── Integracion HTTP: el endpoint debe estar MONTADO ─────────────────────
# En este proyecto los bugs de WIRING (router no registrado -> 404 silencioso)
# han sido los mas graves historicamente. Este test lo cubre.

def test_endpoint_montado_y_shape_correcto():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    r = client.post('/community/library-updates',
                    json={'fingerprints': ['fpQueNoExiste'],
                          'device_id': 'devX'})
    assert r.status_code == 200, 'router no registrado (404) o error'
    body = r.json()
    assert 'tracks_updated' in body
    assert body['tracks_updated'] == 0


def test_endpoint_acepta_lista_vacia():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    r = client.post('/community/library-updates', json={'fingerprints': []})
    assert r.status_code == 200
    assert r.json()['tracks_updated'] == 0

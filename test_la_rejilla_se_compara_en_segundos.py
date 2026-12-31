"""La rejilla que un DJ corrige a mano se compara con la de otro por el
SEGUNDO en el que cae el beat, no por lo que cada uno la movió.

`beat_offset` cuenta desde el ancla del análisis de cada DJ, y el mismo audio
puede tener anclas distintas (la de Render, la que mide la onda del escritorio,
0 en lo de antes): tres DJs con la misma rejilla no coincidían nunca, y si
coincidían, su desfase se ponía sobre el ancla de otro.
"""
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.community as rc
from database import AnalysisDB

FP = 'a' * 32
BEAT = 60 / 128.0


@pytest.fixture
def db(tmp_path):
    d = AnalysisDB(db_path=str(tmp_path / 'analysis.db'))
    d.cuentas_de = lambda ids: {}
    return d


def _corrige(db, quien, ancla, donde, original=128.0, final=128.0):
    """Un DJ cuyo análisis tiene el beat en `ancla` y lo lleva a `donde`."""
    db.submit_beat_grid_correction(
        FP, quien, final - original, donde - ancla, original, first_beat=donde)


def test_tres_djs_con_anclas_distintas_dicen_la_misma_rejilla(db):
    _corrige(db, 'a', ancla=0.0, donde=0.250)
    _corrige(db, 'b', ancla=0.467, donde=0.252)
    _corrige(db, 'c', ancla=0.019, donde=0.251, original=129.2)
    r = db.get_community_beat_grid(FP)
    assert r['validated'] is True and r['contributors'] == 3
    assert r['bpm'] == pytest.approx(128.0)
    assert r['first_beat'] == pytest.approx(0.251, abs=1e-6)
    # Lo que leen las apps de antes: la media de tres desfases que cuentan
    # desde sitios distintos no es la rejilla de nadie.
    assert r['bpm_adjust'] == 0.0 and r['beat_offset'] == 0.0


def test_a_un_numero_entero_de_beats_es_la_misma(db):
    _corrige(db, 'a', ancla=0.0, donde=0.001)
    _corrige(db, 'b', ancla=0.0, donde=0.001 + 3 * BEAT)
    # Y por el otro lado del beat: 2 ms antes del 0 no son «casi un beat».
    _corrige(db, 'c', ancla=0.0, donde=-0.002)
    r = db.get_community_beat_grid(FP)
    assert r['validated'] is True
    assert r['first_beat'] == pytest.approx(0.0, abs=1e-6)


def test_medio_beat_no_es_la_misma(db):
    _corrige(db, 'a', ancla=0.0, donde=0.250)
    _corrige(db, 'b', ancla=0.0, donde=0.250)
    _corrige(db, 'c', ancla=0.250, donde=0.250 + BEAT / 2)
    assert db.get_community_beat_grid(FP)['validated'] is False


def test_el_mismo_desfase_desde_anclas_distintas_no_es_la_misma(db):
    """Lo que antes pasaba por bueno: los tres la movieron +10 ms, pero desde
    sitios distintos."""
    for quien, ancla in (('a', 0.0), ('b', 0.1), ('c', 0.2)):
        _corrige(db, quien, ancla=ancla, donde=ancla + 0.010)
    r = db.get_community_beat_grid(FP)
    assert r['validated'] is False
    assert r['beat_offset'] == 0.0


def test_las_apps_de_antes_siguen_entre_ellas(db):
    for quien in 'abc':
        db.submit_beat_grid_correction(FP, quien, 0.1, 0.01, 128.0)
    r = db.get_community_beat_grid(FP)
    assert r['validated'] is True
    assert r['beat_offset'] == pytest.approx(0.01)
    assert 'first_beat' not in r and 'bpm' not in r


def test_una_de_antes_no_completa_a_dos_de_ahora(db):
    _corrige(db, 'a', ancla=0.0, donde=0.010)
    _corrige(db, 'b', ancla=0.0, donde=0.010)
    db.submit_beat_grid_correction(FP, 'c', 0.0, 0.010, 128.0)
    assert db.get_community_beat_grid(FP)['validated'] is False


def test_mismo_desde_y_mismo_hasta_sirve_tambien_a_las_de_antes(db):
    for quien in 'abc':
        _corrige(db, quien, ancla=0.02, donde=0.262)
    r = db.get_community_beat_grid(FP)
    assert r['beat_offset'] == pytest.approx(0.242)
    assert r['first_beat'] == pytest.approx(0.262)


def test_dejarla_a_cero_es_retirarla(db):
    """Tres «reset» no son tres DJs diciendo que el beat cae en el segundo 0."""
    for quien in 'abc':
        _corrige(db, quien, ancla=0.0, donde=0.0)
    r = db.get_community_beat_grid(FP)
    assert r['validated'] is False and r['contributors'] == 0

    for quien in 'abc':
        _corrige(db, quien, ancla=0.0, donde=0.250)
    assert db.get_community_beat_grid(FP)['validated'] is True
    _corrige(db, 'c', ancla=0.0, donde=0.0)
    assert db.get_community_beat_grid(FP)['validated'] is False


def test_el_lote_la_lleva(db):
    for quien in 'abc':
        _corrige(db, quien, ancla=0.02, donde=0.262)
    assert db.get_community_beat_grids([FP])[FP]['first_beat'] == \
        pytest.approx(0.262)


def test_una_base_de_antes_gana_la_columna(tmp_path):
    ruta = str(tmp_path / 'vieja.db')
    AnalysisDB(db_path=ruta)
    con = sqlite3.connect(ruta)
    con.execute('DROP TABLE beat_grid_corrections')
    con.execute('CREATE TABLE beat_grid_corrections (id INTEGER PRIMARY KEY '
                'AUTOINCREMENT, fingerprint TEXT NOT NULL, device_id TEXT NOT '
                'NULL, bpm_adjust REAL, beat_offset REAL, original_bpm REAL)')
    con.execute("INSERT INTO beat_grid_corrections (fingerprint, device_id, "
                "bpm_adjust, beat_offset, original_bpm) "
                f"VALUES ('{FP}', 'z', 0.1, 0.01, 128)")
    con.commit()
    con.close()
    d = AnalysisDB(db_path=ruta)
    d.cuentas_de = lambda ids: {}
    _corrige(d, 'a', ancla=0.0, donde=0.010)
    assert d.get_community_beat_grid(FP)['contributors'] == 1


@pytest.mark.parametrize('cuerpo,estado', [
    ({'first_beat': 0.25}, 200),
    ({}, 200),
    ({'first_beat': 1e9}, 400),
    ({'bpm_adjust': -128.0}, 400),
])
def test_la_ruta(db, monkeypatch, cuerpo, estado):
    monkeypatch.setattr(rc, 'db', db)
    monkeypatch.setattr(rc, '_guard_vote_source', lambda *a, **k: None)
    app = FastAPI()
    app.include_router(rc.community_router)
    r = TestClient(app).post('/community/beat-grid', json={
        'fingerprint': FP, 'device_id': 'a', 'bpm_adjust': 0.0,
        'beat_offset': 0.0, 'original_bpm': 128.0, **cuerpo})
    assert r.status_code == estado, r.text

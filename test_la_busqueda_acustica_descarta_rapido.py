"""Buscar «el mismo sonido» descarta con una muestra (2026-12-27).

Cada análisis comparaba su huella entera con las de todos los temas de su misma
duración: con la base de producción, más de un segundo de CPU por tema. Lo que
no puede pasar es que el descarte rápido se deje un parecido por el camino.

    pytest -q test_la_busqueda_acustica_descarta_rapido.py
"""

import time

import numpy as np
import pytest

import acoustic_fingerprint as af


def _huella(rng, n=3000):
    return np.repeat(rng.integers(0, 2**32, size=n // 3 + 1, dtype=np.uint32),
                     3)[:n]


def _con_ruido(rng, h, parte, desde=0.0, hasta=1.0):
    """[h] con una [parte] de sus bits cambiada, entre [desde] y [hasta]."""
    bits = np.unpackbits(h.astype('>u4').view(np.uint8))
    a, b = int(len(bits) * desde), int(len(bits) * hasta)
    donde = a + rng.choice(b - a, size=int(len(bits) * parte), replace=False)
    bits[donde] ^= 1
    return np.packbits(bits).view('>u4').astype(np.uint32)


@pytest.mark.parametrize('semilla', range(6))
def test_no_se_deja_ninguna_que_case(semilla):
    rng = np.random.default_rng(semilla)
    h = _huella(rng)
    copias = [h.copy(), h[2:], np.concatenate([_huella(rng, 3), h]),
              h[:int(len(h) * 0.95)], h[:int(len(h) * 0.5)]]
    # Ruido repartido, y todo junto en un trozo (otra intro, un corte).
    copias += [_con_ruido(rng, h, p) for p in (0.03, 0.08, 0.12, 0.145)]
    copias += [_con_ruido(rng, h, 0.13, 0.0, 0.3),
               _con_ruido(rng, h, 0.14, 0.6, 1.0)]
    otras = [_huella(rng, int(rng.integers(2950, 3050))) for _ in range(200)]
    todas = copias + otras
    quedan = set(af.las_que_pueden_ser(h, todas))
    casan = {i for i, c in enumerate(todas)
             if af.hamming_distance(h, c) < af.MATCH_THRESHOLD}
    assert len(casan) >= 8, 'la prueba no tiene copias'
    assert casan <= quedan
    assert len(quedan) < 20, 'no descarta nada'


def test_el_grupo_sale_el_mismo_y_sin_esperar(tmp_path):
    from database import AnalysisDB

    rng = np.random.default_rng(9)
    db = AnalysisDB(str(tmp_path / 'x.db'))
    h = _huella(rng)
    conn = db._open_conn()
    filas = [(f'{i:032x}', 'f', 300.0 + rng.uniform(-2, 2), 128.0, 6, 'T', 'p',
              '{}', f'{i:032x}', af.encode_raw(_huella(rng).tolist()), f'c{i}')
             for i in range(1500)]
    filas.append(('m' * 32, 'f', 300.0, 128.0, 6, 'T', 'p', '{}', 'm' * 32,
                  af.encode_raw(_con_ruido(rng, h, 0.1).tolist()), 'el-suyo'))
    conn.executemany(
        'INSERT INTO tracks (id, filename, duration, bpm, energy_dj, genre, '
        'track_type, analysis_json, fingerprint, chromaprint, acoustic_id) '
        'VALUES (?,?,?,?,?,?,?,?,?,?,?)', filas)
    conn.commit()
    conn.close()
    t0 = time.perf_counter()
    assert db.find_acoustic_cluster(h.tolist(), 300.0) == 'el-suyo'
    assert db.find_acoustic_cluster(_huella(rng).tolist(), 300.0) is None
    # Antes, ~0,35 s cada una; holgado para una máquina cargada.
    assert time.perf_counter() - t0 < 1.5

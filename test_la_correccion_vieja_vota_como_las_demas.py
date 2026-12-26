"""`/correction` es un voto y pasa por lo mismo que los demás (2026-12-26).

Lo llaman los móviles de hasta la 2.10.x. No tenía ni guard ni validación, y
sin `device_id` cada petición contaba como un DJ distinto: tres `curl` dictaban
el BPM de un tema a todos, y cinco pasaban por encima de Rekordbox.

    pytest -q test_la_correccion_vieja_vota_como_las_demas.py
"""

import uuid

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope='module')
def main_mod():
    import main
    return main


@pytest.fixture
def client(main_mod):
    return TestClient(main_mod.app)


def _corrige(client, fp, campo, valor, device=None, ip='203.0.113.7'):
    return client.post('/correction', json={
        'track_id': fp, 'field': campo, 'old_value': '', 'new_value': valor,
        'fingerprint': fp, 'device_id': device},
        headers={'X-Forwarded-For': ip})


def test_sin_aparato_una_ip_es_un_voto(client, main_mod):
    fp = uuid.uuid4().hex
    for _ in range(6):
        r = _corrige(client, fp, 'bpm', '174')
        assert r.status_code == 200, r.text
        assert r.json()['votes'] == 1
    assert main_mod.db.get_consensus(fp, 'bpm') == ('174', 1)
    # Tres sitios distintos sí son tres opiniones.
    for ip in ('198.51.100.1', '198.51.100.2'):
        r = _corrige(client, fp, 'bpm', '174', ip=ip)
    assert r.json()['votes'] == 3


def test_inventar_aparatos_desde_una_ip_se_corta(client):
    fp = uuid.uuid4().hex
    estados = [_corrige(client, fp, 'bpm', '174', device=f'inventado-{i}')
               .status_code for i in range(6)]
    assert estados[:3] == [200] * 3
    assert set(estados[3:]) == {429}


@pytest.mark.parametrize('campo,valor', [
    ('bpm', 'nan'), ('bpm', 'inf'), ('bpm', '0'), ('bpm', 'rápido'),
    ('energy', 'inf'), ('energy', '11'), ('energy', 'mucha'),
    ('key', 'H'), ('camelot', '13A'), ('track_type', 'loquesea'),
])
def test_un_valor_que_no_puede_ser_no_se_guarda(client, main_mod, campo, valor):
    fp = uuid.uuid4().hex
    assert _corrige(client, fp, campo, valor, device='d1').status_code == 400
    assert main_mod.db.get_consensus(fp, campo) == (None, 0)


def test_la_tonalidad_se_guarda_en_la_escritura_de_la_casa(client, main_mod):
    fp = uuid.uuid4().hex
    assert _corrige(client, fp, 'key', 'Bbm', device='d1').status_code == 200
    assert main_mod.db.get_consensus(fp, 'key')[0] == 'A#m'
    assert _corrige(client, fp, 'track_type', 'cooldown', device='d1').status_code == 200


# ── Lo votado, sobre el análisis ────────────────────────────────────────────

class _Analisis:
    def __init__(self, **k):
        self.bpm, self.bpm_source = 128.0, 'analysis'
        self.key, self.camelot, self.key_source = 'C', '8B', 'analysis'
        self.energy_dj = 5
        self.__dict__.update(k)


def _con(main_mod, votos, **k):
    a = _Analisis(**k)
    main_mod._aplicar_el_consenso(a, votos)
    return a


def test_la_tonalidad_votada_lleva_su_camelot(main_mod):
    a = _con(main_mod, {'key': ('Am', 3)})
    assert (a.key, a.camelot, a.key_source) == ('Am', '8A', 'consensus_3')
    # En bemoles, y votada en Camelot: la misma cosa.
    a = _con(main_mod, {'key': ('Bbm', 3)})
    assert (a.key, a.camelot) == ('A#m', '3A')
    a = _con(main_mod, {'camelot': ('8A', 4)})
    assert (a.key, a.camelot, a.key_source) == ('Am', '8A', 'consensus_4')


def test_menos_de_tres_o_un_valor_que_no_se_entiende_no_se_aplica(main_mod):
    for votos in ({'key': ('Am', 2), 'bpm': ('140', 2), 'energy': ('9', 2)},
                  {'key': ('H', 7), 'bpm': ('nan', 7), 'energy': ('inf', 7)},
                  {'bpm': ('0', 7), 'energy': ('0', 7)}, {}):
        a = _con(main_mod, votos)
        assert (a.bpm, a.key, a.camelot, a.energy_dj) == (128.0, 'C', '8B', 5)
        assert (a.bpm_source, a.key_source) == ('analysis', 'analysis')


def test_sobre_un_programa_de_dj_hacen_falta_cinco(main_mod):
    suyo = dict(bpm_source='rekordbox', key_source='traktor')
    a = _con(main_mod, {'bpm': ('140', 4), 'key': ('Am', 4)}, **suyo)
    assert (a.bpm, a.key) == (128.0, 'C')
    a = _con(main_mod, {'bpm': ('140', 5), 'key': ('Am', 5)}, **suyo)
    assert (a.bpm, a.key, a.camelot) == (140.0, 'Am', '8A')


def test_la_energia_se_aplica_en_el_resultado_de_verdad(main_mod):
    """`AnalysisResult` no tiene `energy_source`: asignarlo reventaba, dentro
    de un `except`, con la energía ya puesta."""
    a = _con(main_mod, {'energy': ('8', 3)})
    assert a.energy_dj == 8
    assert not hasattr(a, 'energy_source')

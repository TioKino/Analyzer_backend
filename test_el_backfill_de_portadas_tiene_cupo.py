"""El backfill de portadas tiene su cupo diario EN RENDER (2026-12-07).

Lectura 65: de 1.152 llamadas de `recognize` a AudD en 30 días, 1.036 eran del
backfill de portadas del escritorio (origen=portada), con 367 «no lo conoce».
En Windows no hay Shazam delante y la app se daba 40 al día. Hoy Render corta
a `PORTADA_AUDD_DIA` llamadas por aparato y día, también a las versiones ya
publicadas, sin tocar Escuchar ni el «Identificar» de Editar.

    pytest -q test_el_backfill_de_portadas_tiene_cupo.py
"""

import uuid

import main
from database import AnalysisDB
from test_escuchar_se_mide_de_verdad import _post, audd, client  # noqa: F401


def _llamada(db, dev, origen):
    db.log_audd_call(fingerprint='x', success=False, source='recognize',
                     device_id=dev, reason='no_match', origen=origen)


def test_cuenta_solo_las_llamadas_de_portada_de_hoy(tmp_path):
    db = AnalysisDB(str(tmp_path / 'a.db'))
    for _ in range(3):
        _llamada(db, 'pc', 'portada')
    _llamada(db, 'pc', 'escuchar')
    _llamada(db, 'pc', 'editar')
    _llamada(db, 'otro', 'portada')
    db.log_audd_call(fingerprint='recognize_session', success=False,
                     source='recognize_session', device_id='pc',
                     origen='portada')
    assert db.llamadas_de_portada_hoy('pc') == 3
    assert db.llamadas_de_portada_hoy('nadie') == 0
    assert db.llamadas_de_portada_hoy('') == 0


def test_con_el_cupo_lleno_no_se_llama_a_audd(client, audd, monkeypatch):
    monkeypatch.setattr(main, 'PORTADA_AUDD_DIA', 2)
    dev = f'pc-{uuid.uuid4().hex[:8]}'
    audd.respuestas = [(None, False)] * 12
    # Una petición puede hacer varias llamadas (las estrategias de /recognize):
    # el cupo cuenta llamadas, así que se llena en una o dos.
    assert _post(client, device_id=dev, origen='portada').json()[
        'status'] != 'cap_reached'
    if main.db.llamadas_de_portada_hoy(dev) < 2:
        _post(client, device_id=dev, origen='portada')
    assert main.db.llamadas_de_portada_hoy(dev) >= 2
    antes = audd.llamadas
    r = _post(client, device_id=dev, origen='portada').json()
    assert r['status'] == 'cap_reached'
    assert r['origen'] == 'portada' and r['cap'] == 2
    assert audd.llamadas == antes, 'con el cupo lleno no se paga AudD'


def test_escuchar_y_editar_no_entran_en_el_cupo(client, audd, monkeypatch):
    monkeypatch.setattr(main, 'PORTADA_AUDD_DIA', 0)
    dev = f'pc-{uuid.uuid4().hex[:8]}'
    audd.respuestas = [(None, False)] * 12
    assert _post(client, device_id=dev, origen='editar').json()[
        'status'] != 'cap_reached'
    assert _post(client, device_id=dev, origen='escuchar',
                 sesion_id='s1').json()['status'] != 'cap_reached'
    assert main._cupo_de_portadas_agotado(None, 'portada') is None
    assert main._cupo_de_portadas_agotado(dev, 'escuchar') is None

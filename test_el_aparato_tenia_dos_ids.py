"""La app tuvo DOS ids de aparato hasta la 2.11.0 (2026-12-31).

El de siempre (`community_device_id`: el sync, la cuenta, los cues, los votos)
y otro (`device_id`, 32 cifras hexadecimales) que solo usaban la rejilla movida
a mano y «Tu biblioteca ha mejorado». El segundo no está en ninguna cuenta:

- el PC y el Mac de un DJ valían por dos de las TRES cuentas que hacen falta
  para que una rejilla llegue a todo el mundo;
- «Borrar mis datos de la nube» no llegaba a esas filas;
- y el aviso no quitaba lo del propio DJ, porque lo aportado va con el otro.

La app manda ya uno solo, y dice cuál era el otro hasta que el servidor le
confirma que ha pasado sus filas.

    pytest test_el_aparato_tenia_dos_ids.py -v
"""
import os
import tempfile
import uuid

import pytest
from fastapi.testclient import TestClient

FP = 'a' * 32


@pytest.fixture(scope='module')
def client():
    os.environ.setdefault('SYNC_DB_PATH', tempfile.mktemp(suffix='.db'))
    os.environ.setdefault('DATABASE_PATH', tempfile.mktemp(suffix='.db'))
    os.environ.pop('RENDER', None)
    import main
    import sync_endpoints

    sync_endpoints.SYNC_AUTH_SECRET = ''
    return TestClient(main.app)


def _db(client):
    import main
    return main.db


def _registrar(client, device, cuenta_de=None):
    r = client.post('/sync/register', json={
        'device_id': device, 'device_type': 'windows', 'device_name': device})
    assert r.status_code == 200, r.text
    if cuenta_de:
        c = client.post('/sync/link/generate', json={'device_id': cuenta_de})
        u = client.post('/sync/link/join', json={
            'device_id': device, 'code': c.json()['code'],
            'device_type': 'windows', 'device_name': device})
        assert u.status_code == 200, u.text
    return r.json()['device_token']


def _rejilla(client, fp, device, primer=1.0):
    r = client.post('/community/beat-grid', json={
        'fingerprint': fp, 'device_id': device, 'bpm_adjust': 0.0,
        'beat_offset': 0.02, 'original_bpm': 128.0, 'first_beat': primer})
    assert r.status_code == 200, r.text


def _de_quien(client, fp):
    conn = _db(client)._open_conn()
    try:
        return sorted(r[0] for r in conn.execute(
            'SELECT device_id FROM beat_grid_corrections WHERE fingerprint = ?',
            (_db(client).canonical_community_key(fp),)))
    finally:
        conn.close()


def _mudar(client, de_antes, device, fps=()):
    r = client.post('/community/library-updates', json={
        'fingerprints': list(fps), 'device_id': device, 'id_de_antes': de_antes})
    assert r.status_code == 200, r.text
    return r.json()


def _nuevo(tag):
    return f'dja_{tag}{uuid.uuid4().hex[:10]}'


def test_los_aparatos_de_un_dj_son_un_voto_no_tres(client, monkeypatch):
    import routes.community as rc
    monkeypatch.setattr(rc, 'MAX_VOTE_IDENTITIES_PER_IP', 99)
    fp = uuid.uuid4().hex
    pc, mac, portatil = _nuevo('pc'), _nuevo('mac'), _nuevo('por')
    _registrar(client, pc)
    _registrar(client, mac, pc)
    _registrar(client, portatil, pc)
    antes = {d: uuid.uuid4().hex for d in (pc, mac, portatil)}
    for d in antes.values():
        _rejilla(client, fp, d)
    assert _db(client).get_community_beat_grid(fp)['validated'], \
        'así estaba: un DJ con tres ordenadores se la ponía a todos'

    for d, a in antes.items():
        assert _mudar(client, a, d)['mudado'] is True
    assert _de_quien(client, fp) == sorted([pc, mac, portatil])
    r = _db(client).get_community_beat_grid(fp)
    assert not r['validated'], 'son tres aparatos de UNA cuenta'


def test_si_ya_hay_una_con_el_id_de_hoy_se_queda_esa(client):
    fp = uuid.uuid4().hex
    pc, antes = _nuevo('pc'), uuid.uuid4().hex
    _registrar(client, pc)
    _rejilla(client, fp, antes, primer=1.0)
    _rejilla(client, fp, pc, primer=2.0)
    _mudar(client, antes, pc)
    _mudar(client, antes, pc)  # repetirlo no hace nada
    assert _de_quien(client, fp) == [pc]
    conn = _db(client)._open_conn()
    try:
        assert conn.execute(
            'SELECT first_beat FROM beat_grid_corrections WHERE device_id = ?',
            (pc,)).fetchone()[0] == 2.0
    finally:
        conn.close()


def test_no_se_lleva_lo_de_un_aparato_registrado(client):
    """El campo no pide credencial: solo vale para un id de los de antes, que
    no está en ninguna cuenta."""
    fp = uuid.uuid4().hex
    otro_dj, yo = _nuevo('otro'), _nuevo('yo')
    _registrar(client, otro_dj)
    _registrar(client, yo)
    _rejilla(client, fp, otro_dj)
    _mudar(client, otro_dj, yo)
    assert _de_quien(client, fp) == [otro_dj]

    # Con la forma de los de antes, pero registrado.
    raro = uuid.uuid4().hex
    _registrar(client, raro)
    fp2 = uuid.uuid4().hex
    _rejilla(client, fp2, raro)
    assert 'mudado' not in _mudar(client, raro, yo)
    assert _de_quien(client, fp2) == [raro]


def test_borrar_mis_datos_llega_a_las_rejillas_de_antes(client):
    fp, fp2 = uuid.uuid4().hex, uuid.uuid4().hex
    pc, antes, ajeno = _nuevo('pc'), uuid.uuid4().hex, _nuevo('aj')
    token = _registrar(client, pc)
    _registrar(client, ajeno)
    _rejilla(client, fp, antes)
    _rejilla(client, fp2, ajeno)
    for de_antes in (ajeno, antes):
        r = client.post('/sync/borrar-mis-datos',
                        json={'device_id': pc, 'confirmar': True,
                              'id_de_antes': de_antes},
                        headers={'X-Device-Token': token})
        if de_antes == ajeno:
            assert _de_quien(client, fp2) == [ajeno], 'ni borrarle lo suyo'
            # La cuenta ya no está: con otra se prueba el id bueno.
            pc = _nuevo('pc')
            token = _registrar(client, pc)
        assert r.status_code == 200, r.text
    assert _de_quien(client, fp) == []

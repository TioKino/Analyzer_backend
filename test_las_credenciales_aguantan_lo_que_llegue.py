"""Una credencial con una «ñ» es un 401, no un 500 (2026-12-26).

`hmac.compare_digest` con dos `str` lanza `TypeError` si alguno lleva algo que
no sea ASCII, y una cabecera puede traerlo. Toda comparación de una credencial
va por `validation.mismo_secreto`.

    pytest -q test_las_credenciales_aguantan_lo_que_llegue.py
"""

import glob
import hashlib
import hmac
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from validation import mismo_secreto

_AQUI = os.path.dirname(os.path.abspath(__file__))
_RARA = 'contraseña'.encode('latin-1')


def test_compara_lo_que_venga():
    assert mismo_secreto('abc', 'abc')
    assert mismo_secreto('contraseña', 'contraseña')
    assert not mismo_secreto('contraseña', 'abc')
    assert not mismo_secreto('abd', 'abc')
    # Una credencial vacía no abre nada, tampoco contra otra vacía.
    for a, b in (('', ''), (None, None), ('', 'abc'), ('abc', ''), (None, 'abc')):
        assert not mismo_secreto(a, b)


def test_nadie_compara_por_su_cuenta():
    sueltas = []
    for ruta in glob.glob(os.path.join(_AQUI, '*.py')) + glob.glob(
            os.path.join(_AQUI, 'routes', '*.py')):
        nombre = os.path.basename(ruta)
        if nombre.startswith('test_') or nombre == 'validation.py':
            continue
        for n, linea in enumerate(open(ruta, encoding='utf-8'), 1):
            if re.search(r'compare_digest\(', linea.split('#')[0]):
                sueltas.append(f'{nombre}:{n}')
    assert not sueltas, f'van por validation.mismo_secreto: {sueltas}'


@pytest.fixture
def client(monkeypatch):
    import main
    import sync_endpoints
    monkeypatch.setenv('ADMIN_SECRET', 'clave')
    monkeypatch.setenv('ADMIN_TOKEN', 'clave')
    monkeypatch.setenv('REVENUECAT_WEBHOOK_AUTH', 'Bearer clave')
    monkeypatch.setattr(main, 'ADMIN_TOKEN', 'clave')
    monkeypatch.setattr(main, '_WRITE_AUTH_SECRET', 'firma')
    monkeypatch.setattr(sync_endpoints, 'ADMIN_TOKEN', 'clave')
    monkeypatch.setattr(sync_endpoints, 'SYNC_AUTH_SECRET', '')
    # `raise_server_exceptions=False`: un TypeError sale como 500, que es lo
    # que veía quien llamaba.
    return TestClient(main.app, raise_server_exceptions=False)


def test_en_las_puertas_de_verdad_es_un_401(client, monkeypatch):
    import sync_endpoints
    casos = [
        ('GET', '/admin/errors', {'X-Admin-Secret': _RARA}),
        ('GET', '/library/all', {'Authorization': b'Bearer ' + _RARA}),
        ('DELETE', '/admin/clear-artwork-cache',
         {'Authorization': b'Bearer ' + _RARA}),
        ('POST', '/pro/revenuecat', {'Authorization': _RARA}),
        ('POST', '/cache-analysis', {'X-Signature': _RARA}),
    ]
    for metodo, ruta, cab in casos:
        r = client.request(metodo, ruta, headers=cab, content=b'{}')
        assert r.status_code == 401, (ruta, r.status_code, r.text[:120])

    device = f'cred-{uuid.uuid4().hex[:10]}'
    alta = client.post('/sync/register', json={'device_id': device,
                                               'device_type': 'windows'})
    assert alta.status_code == 200
    r = client.post('/pro/estado', json={'device_id': device},
                    headers={'X-Device-Token': _RARA})
    assert r.status_code == 401
    r = client.post('/sync/borrar-mis-datos',
                    json={'device_id': device, 'confirmar': True},
                    headers={'X-Device-Token': _RARA})
    assert r.status_code == 401, r.text
    # Y en el sync, con el secreto puesto: la firma y el token del aparato.
    monkeypatch.setattr(sync_endpoints, 'SYNC_AUTH_SECRET', 'firma')
    r = client.get(f'/sync/pull/{device}', headers={'X-Signature': _RARA})
    assert r.status_code == 401
    buena = hmac.new(b'firma', b'', hashlib.sha256).hexdigest()
    for ruta in (f'/sync/pull/{device}', f'/sync/pending/{device}'):
        r = client.get(ruta, headers={'X-Signature': buena,
                                      'X-Device-Token': _RARA})
        assert r.status_code == 401, (ruta, r.status_code)
        assert client.get(ruta, headers={
            'X-Signature': buena,
            'X-Device-Token': alta.json()['device_token'],
        }).status_code == 200, ruta

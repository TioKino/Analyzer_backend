"""El motor local atiende solo al ordenador en el que corre (2026-12-26).

Escuchaba en 0.0.0.0: cualquiera en la misma wifi hablaba con él, y sus rutas
de admin contestaban sin clave (en el ordenador de un DJ no hay
`ADMIN_TOKEN`). Una página web abierta allí llegaba también.

    pytest -q test_el_motor_local_solo_atiende_a_su_ordenador.py
"""

import json
import os
import re
import subprocess
import sys
import tempfile

import pytest

from motor_local_cerrado import host_de_escucha, motivo_para_no_atender

_AQUI = os.path.dirname(os.path.abspath(__file__))


def test_la_app_pasa_y_los_demas_no():
    m = motivo_para_no_atender
    # La app: sin Origin, contra 127.0.0.1 (o localhost, o ::1).
    for host in ('127.0.0.1:8000', 'localhost:8000', '[::1]:8000', '127.0.0.1'):
        assert m('/analyze', host) is None, host
    # Otro aparato de la red y un dominio que apunta a 127.0.0.1.
    assert m('/health', '192.168.1.136:8000')
    assert m('/health', 'malo.example:8000')
    assert m('/health', '')
    # Una página web, con Origin o sin él (una imagen, un enlace).
    assert m('/health', '127.0.0.1:8000', 'https://malo.example')
    assert m('/health', '127.0.0.1:8000', 'null')
    assert m('/health', '127.0.0.1:8000', None, 'cross-site')
    assert m('/health', '127.0.0.1:8000', None, 'same-site')
    # `/docs` abierto en ese ordenador: es del mismo sitio.
    assert m('/health', '127.0.0.1:8000', 'http://127.0.0.1:8000') is None
    assert m('/docs', '127.0.0.1:8000', None, 'none') is None


def test_sin_token_las_rutas_de_admin_no_existen():
    m = motivo_para_no_atender
    for ruta in ('/admin/reset-database', '/admin/users', '/sync/admin/users',
                 '/admin'):
        assert m(ruta, '127.0.0.1:8000'), ruta
        assert m(ruta, '127.0.0.1:8000', hay_token=True) is None, ruta
    # Lo que solo se le parece, no.
    assert m('/administrar', '127.0.0.1:8000') is None


def test_abierto_a_proposito_se_salta_el_host_y_nada_mas(monkeypatch):
    m = motivo_para_no_atender
    assert m('/analyze', '192.168.1.136:8000', abierto=True) is None
    assert m('/admin/users', '192.168.1.136:8000', abierto=True)
    assert m('/analyze', '192.168.1.136:8000', 'https://malo.example', abierto=True)
    monkeypatch.delenv('DJA_MOTOR_HOST', raising=False)
    assert host_de_escucha() == '127.0.0.1'
    monkeypatch.setenv('DJA_MOTOR_HOST', '0.0.0.0')
    assert host_de_escucha() == '0.0.0.0'


def test_el_motor_no_escucha_en_toda_la_red():
    fuente = open(os.path.join(_AQUI, 'local_engine.py'), encoding='utf-8').read()
    codigo = re.sub(r'#.*', '', fuente)
    assert '0.0.0.0' not in codigo
    assert "host=os.environ['HOST']" in codigo


_SONDA = r'''
import json, os, sys
from fastapi.testclient import TestClient
import main
c = TestClient(main.app, base_url="http://127.0.0.1:8000")
def pide(metodo, ruta, **cab):
    return c.request(metodo, ruta, headers=cab).status_code
print("RESULTADO" + json.dumps({
    "app": pide("GET", "/health"),
    "otro_host": pide("GET", "/health", host="192.168.1.136:8000"),
    "web": pide("GET", "/health", origin="https://malo.example"),
    "preflight": pide("OPTIONS", "/admin/reset-database",
                      origin="https://malo.example",
                      **{"access-control-request-method": "DELETE"}),
    "reset": pide("DELETE", "/admin/reset-database?confirm=CONFIRMAR"),
    "sync_admin": pide("GET", "/sync/admin/users"),
}))
'''


@pytest.mark.parametrize('modo', ['true', 'false'])
def test_el_motor_de_verdad_lo_aplica_y_render_no(modo, tmp_path):
    env = {**os.environ, 'LOCAL_ENGINE': modo,
           'DATABASE_PATH': str(tmp_path / 'a.db'),
           'SYNC_DB_PATH': str(tmp_path / 's.db'),
           'PREVIEWS_DIR': str(tmp_path / 'p'),
           'ARTWORK_CACHE_DIR': str(tmp_path / 'art'),
           'RENDER_SYNC_URL': '', 'PYTHONPATH': _AQUI}
    for k in ('ADMIN_TOKEN', 'ADMIN_SECRET', 'RENDER', 'DJA_MOTOR_HOST'):
        env.pop(k, None)
    r = subprocess.run([sys.executable, '-c', _SONDA], env=env, cwd=_AQUI,
                       capture_output=True, text=True, timeout=120)
    linea = [l for l in r.stdout.splitlines() if l.startswith('RESULTADO')]
    assert linea, r.stderr[-2000:]
    d = json.loads(linea[0][len('RESULTADO'):])
    if modo == 'true':
        assert d == {'app': 200, 'otro_host': 403, 'web': 403,
                     'preflight': 403, 'reset': 403, 'sync_admin': 403}
    else:
        assert d['app'] == d['otro_host'] == d['web'] == 200

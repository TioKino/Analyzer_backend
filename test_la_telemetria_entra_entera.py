"""Lo que mandan las apps a `/client-event` y `/client-error` entra legible y
con un tope (2026-12-27).

    pytest -q test_la_telemetria_entra_entera.py
"""

import json
import uuid

import pytest


@pytest.fixture()
def m():
    import main

    return main


@pytest.fixture()
def client(m):
    from fastapi.testclient import TestClient

    return TestClient(m.app)


def _props(m, nombre):
    conn = m.db._open_conn()
    try:
        fila = conn.execute('SELECT props FROM events WHERE event_name = ?',
                            (nombre,)).fetchone()
    finally:
        conn.close()
    return json.loads(fila[0]) if fila and fila[0] else None


def test_un_evento_grande_sigue_siendo_json(client, m):
    """Cortar el texto a 2.000 caracteres dejaba un JSON a medias, que el panel
    no puede leer: el evento contaba, y sus números no."""
    nombre = f'import_completed_{uuid.uuid4().hex[:6]}'
    r = client.post('/client-event', headers={'X-Device-Id': 'd1'}, json={
        'event_name': nombre, 'losses': {'sin_red': 3},
        'props': {'ok': 12, 'largo': 'x' * 5000,
                  **{f'k{i}': 'y' * 100 for i in range(40)}, 'total': 14}})
    assert r.status_code == 202 and r.json()['logged'] is True
    props = _props(m, nombre)
    assert props['ok'] == 12 and props['_losses'] == {'sin_red': 3}
    assert len(json.dumps(props, ensure_ascii=False)) <= 2000
    assert len(props['largo']) == 300


def test_uno_normal_entra_tal_cual(client, m):
    nombre = f'session_start_{uuid.uuid4().hex[:6]}'
    client.post('/client-event', json={
        'event_name': nombre, 'props': {'ok': 1, 'origen': 'qr', 'x': None}})
    assert _props(m, nombre) == {'ok': 1, 'origen': 'qr', 'x': None}


@pytest.mark.parametrize('ruta,cuerpo', [
    ('/client-event', {'event_name': 'en_bucle'}),
    ('/client-error', {'error_class': 'EnBucle', 'context': 'sync'})])
def test_un_bucle_deja_de_guardarse(client, m, monkeypatch, ruta, cuerpo):
    import validation

    monkeypatch.setattr(validation, 'telemetria_limiter',
                        validation.RateLimiter(max_requests=3,
                                               window_seconds=60))
    dicho = [client.post(ruta, json=cuerpo).json()['logged'] for _ in range(5)]
    assert dicho == [True, True, True, False, False]


def test_un_error_con_campos_enormes_se_recorta(client, m):
    clase = f'Grande{uuid.uuid4().hex[:6]}'
    client.post('/client-error', headers={'X-Device-Id': 'z' * 5000}, json={
        'error_class': clase, 'context': 'c' * 500, 'fingerprint': 'f' * 9000,
        'error_msg': 'm' * 9000, 'stack': 's' * 9000})
    conn = m.db._open_conn()
    try:
        fila = conn.execute(
            'SELECT device_id, fingerprint, error_msg FROM analysis_errors '
            'WHERE error_class = ?', (clase,)).fetchone()
    finally:
        conn.close()
    assert len(fila['fingerprint']) <= 128 and len(fila['device_id']) <= 128
    assert len(fila['error_msg']) <= 600

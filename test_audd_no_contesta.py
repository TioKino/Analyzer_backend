"""«AudD no contesta» no es «no lo conoce» ni «el audio está mal» (2026-12-27).

Con AudD caído o la cuenta sin saldo, hasta ese día:
  - Escuchar hacía tres intentos seguidos, decía «acerca el micro» y gastaba
    una pulsación del cupo del DJ;
  - un análisis lo apuntaba como llamada fallida y no volvía a preguntar por
    ese tema en siete días (en un motor local con el cupo de Render lleno, con
    cada tema de la tanda), y además se contaba como gasto.

    pytest -q test_audd_no_contesta.py
"""

import uuid

import pytest
import requests

import audd_helper
from audd_helper import AuddNoContesta, lo_que_dijo_audd

AUDIO = b'\x00' * 4096


class _R:
    def __init__(self, status, cuerpo):
        self.status_code, self._cuerpo = status, cuerpo
        self.headers, self.text = {}, ''

    def json(self):
        if self._cuerpo is None:
            raise ValueError('sin json')
        return self._cuerpo


def _error(codigo, texto='algo'):
    return {'status': 'error',
            'error': {'error_code': codigo, 'error_message': texto}}


@pytest.mark.parametrize('status,cuerpo', [
    (500, {}), (429, {}), (200, None), (200, ['x']),
    (200, _error(901)), (200, _error(902)), (200, _error('900')),
    (200, _error(19))])
def test_no_ha_mirado_el_audio(status, cuerpo):
    with pytest.raises(AuddNoContesta):
        lo_que_dijo_audd(_R(status, cuerpo))


@pytest.mark.parametrize('cuerpo,sale', [
    ({'status': 'success', 'result': {'title': 'X'}}, ({'title': 'X'}, True)),
    ({'status': 'success', 'result': None}, (None, True)),
    (_error(300), (None, False)), (_error(500), (None, False)),
    ({'status': 'error', 'error': 'texto suelto'}, (None, False))])
def test_si_lo_ha_mirado(cuerpo, sale):
    assert lo_que_dijo_audd(_R(200, cuerpo)) == sale


# ── Escuchar ────────────────────────────────────────────────────────────────

@pytest.fixture()
def m(monkeypatch):
    import main

    monkeypatch.setattr(main, 'AUDD_API_TOKEN', 'token-de-prueba')
    monkeypatch.setattr(main, '_preprocess_audio_for_recognition',
                        lambda entra, sale, modo: bool(
                            open(sale, 'wb').write(AUDIO)))
    return main


@pytest.fixture()
def client(m):
    from fastapi.testclient import TestClient

    return TestClient(m.app)


def _escuchar(client, aparato, **campos):
    return client.post('/recognize', files={
        'file': ('clip.m4a', AUDIO, 'audio/mp4')},
        data={'device_id': aparato, 'origen': 'escuchar', **campos})


@pytest.mark.parametrize('falla', [
    lambda *a, **k: _R(502, {}),
    lambda *a, **k: _R(200, _error(902, 'limit reached')),
    lambda *a, **k: (_ for _ in ()).throw(requests.Timeout())])
def test_escuchar_lo_dice_y_no_gasta_la_pulsacion(client, m, monkeypatch, falla):
    llamadas = []

    def post(*a, **k):
        llamadas.append(1)
        return falla()
    monkeypatch.setattr(audd_helper.requests, 'post', post)
    apuntados = []
    monkeypatch.setattr(m.db, 'log_analysis_error',
                        lambda **k: apuntados.append(k))
    aparato = f'movil-{uuid.uuid4().hex[:8]}'
    r = _escuchar(client, aparato)
    # Un 5xx: la app guarda la captura y prueba luego, sin decir «acerca el
    # micro».
    assert r.status_code == 503
    assert len(llamadas) == 1, 'otro preprocesado no arregla que no conteste'
    assert m.db.count_recognition_sessions_today(aparato) == 0
    # Si se acaba el saldo de la cuenta, se ve en el panel.
    assert [a['endpoint'] for a in apuntados] == ['/recognize']


def test_un_audio_malo_sigue_probando_otros_preprocesados(client, m, monkeypatch):
    llamadas = []

    def post(*a, **k):
        llamadas.append(1)
        return _R(200, _error(300))
    monkeypatch.setattr(audd_helper.requests, 'post', post)
    aparato = f'movil-{uuid.uuid4().hex[:8]}'
    d = _escuchar(client, aparato).json()
    assert (d['status'], d['reason']) == ('not_found', 'audio_unusable')
    assert len(llamadas) == 3
    assert m.db.count_recognition_sessions_today(aparato) == 1


def test_un_motor_local_con_el_cupo_de_render_lleno_lo_dice(client, m, monkeypatch):
    """Era un «no encontrado» para el «Identificar» del ordenador, y el
    backfill de portadas daba el tema por desconocido 60 días."""
    monkeypatch.setattr(m, 'AUDD_API_TOKEN', '')
    monkeypatch.setattr(m, 'IS_LOCAL_ENGINE', True)
    monkeypatch.setattr(m, 'hay_audd', lambda t: True)
    monkeypatch.setattr(m, 'cupo_de_render_lleno', lambda: True)
    monkeypatch.setattr(m, '_send_to_audd', lambda *a, **k: pytest.fail(
        'con el cupo lleno no se pregunta'))
    d = _escuchar(client, 'pc-1', origen='portada').json()
    assert d['status'] == 'cap_reached'


# ── El análisis ─────────────────────────────────────────────────────────────

class _Db:
    def __init__(self):
        self.apuntadas = []

    def get_last_audd_call(self, fp):
        return None

    def count_audd_calls_today(self):
        return 0

    def llamadas_de_limpiar_total_hoy(self):
        return 0

    def log_audd_call(self, *a, **k):
        self.apuntadas.append((a, k))


def _enriquecer(db, **mas):
    return audd_helper.enrich_with_audd_if_needed(
        '/tmp/x.mp3', 'f' * 32, 300.0, None, None, 'token', db, **mas)


def test_sin_respuesta_no_se_apunta_la_llamada(monkeypatch):
    def no(*a, **k):
        raise AuddNoContesta('HTTP 503')
    monkeypatch.setattr(audd_helper, 'call_audd', no)
    db = _Db()
    with pytest.raises(AuddNoContesta):
        _enriquecer(db)
    assert db.apuntadas == [], 'el tema quedaría una semana sin preguntarse'
    monkeypatch.setattr(audd_helper, 'call_audd', lambda *a, **k: None)
    assert _enriquecer(db) is None
    assert len(db.apuntadas) == 1, '«no lo conoce» sí se apunta'


def test_limpiar_dice_que_es_para_otro_dia(m, monkeypatch):
    """Las apps publicadas leen un motivo que empieza por «cooldown» como
    temporal; sin motivo daban el tema por revisado para siempre."""
    def no(*a, **k):
        raise AuddNoContesta('HTTP 503')
    monkeypatch.setattr(m, 'AUDD_AUTO_ENABLED', True)
    monkeypatch.setattr(m, 'GENRE_DETECTOR_ENABLED', False)
    monkeypatch.setattr(audd_helper, 'enrich_with_audd_if_needed', no)
    monkeypatch.setattr(m, '_verificada_del_sonido', lambda *a: None)
    ident = m._identidad_y_genero('/tmp/x.mp3', 'e' * 32, 300.0,
                                  {'artist': 'A', 'title': 'Tema'}, 'x.mp3',
                                  force_audd=True, device_id=None)
    assert (ident['artist'], ident['title']) == ('A', 'Tema')
    motivo = m._lo_del_cupo_de_limpiar(ident)['audd_skipped_reason']
    assert motivo.startswith('cooldown')


# ── /cache-analysis: lo que manda un motor local ────────────────────────────

@pytest.mark.parametrize('cuerpo', [
    [1, 2], 'texto', {'bpm': 128}, {'fingerprint': 42},
    {'fingerprint': 'x' * 500}])
def test_un_cuerpo_que_no_es_un_analisis_es_un_400(client, cuerpo):
    assert client.post('/cache-analysis', json=cuerpo).status_code == 400


def test_los_numeros_imposibles_no_entran(client, m):
    fp = uuid.uuid4().hex
    r = client.post('/cache-analysis', headers={
        'Content-Type': 'application/json'}, content=(
        '{"fingerprint": "%s", "bpm": 126.5, "duration": NaN, "key": ["Am"], '
        '"title": {"a": 1}, "energy_dj": 900}' % fp))
    assert r.status_code == 200, r.text
    fila = m.db.get_track_by_fingerprint(fp)
    assert (fila['bpm'], fila['duration'], fila['energy_dj']) == (126.5, 0, 5)
    assert not fila['key'] and not fila['title']


def test_un_motor_viejo_no_saca_el_tema_de_su_grupo(client, m):
    """Un motor que no manda la huella acústica sustituía la fila sin ella: el
    tema dejaba de compartir cues, rejilla y notas con sus otras copias."""
    fp = uuid.uuid4().hex
    m.db.save_track({
        'id': fp, 'fingerprint': fp, 'filename': 'a.mp3', 'bpm': 125.0,
        'bpm_source': 'analysis', 'duration': 300, 'chromaprint': 'AAAA',
        'acoustic_id': 'cl-7', 'isrc': 'GBAYE0601498', 'energy_dj': 6,
        'genre': 'Techno', 'track_type': 'peak_time'})
    r = client.post('/cache-analysis', json={
        'fingerprint': fp, 'bpm': 126.0, 'bpm_source': 'local_engine',
        'duration': 300})
    assert r.json()['status'] == 'cached'
    fila = m.db.get_track_by_fingerprint(fp)
    assert (fila['bpm'], fila['chromaprint'], fila['acoustic_id'],
            fila['isrc']) == (126.0, 'AAAA', 'cl-7', 'GBAYE0601498')

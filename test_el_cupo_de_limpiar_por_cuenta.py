"""«Limpiar metadata» tiene su cupo POR CUENTA (2026-12-07, `PAYWALL.md`).

Hasta ese día `/analyze?force_audd=true` gastaba del cupo GLOBAL de
`AUDD_DAILY_CAP`, el mismo que el automático: un DJ limpiando 2.000 temas se lo
comía a todos, y Pro no tenía nada que ampliar. Hoy cada cuenta (sus aparatos
juntos) tiene `LIMPIAR_AUDD_DIA` al día, Pro `LIMPIAR_AUDD_DIA_PRO`, y todo
«Limpiar» un techo (`LIMPIAR_AUDD_TOTAL_DIA`) que no toca al automático.

    pytest -q test_el_cupo_de_limpiar_por_cuenta.py
"""

import audd_helper
import main
from database import AnalysisDB


def _llamada(db, dev, origen=None):
    db.log_audd_call(fingerprint='x', success=False, source='analyze',
                     device_id=dev, origen=origen)


def test_las_de_limpiar_se_cuentan_aparte(tmp_path):
    db = AnalysisDB(str(tmp_path / 'a.db'))
    for _ in range(3):
        _llamada(db, 'mac', 'limpiar')
    _llamada(db, 'pc', 'limpiar')
    _llamada(db, 'otro', 'limpiar')
    _llamada(db, 'mac')  # el automático de /analyze
    db.log_audd_call(fingerprint='x', success=False, source='recognize',
                     device_id='mac', origen='limpiar')
    assert db.llamadas_de_limpiar_hoy(['mac', 'pc']) == 4
    assert db.llamadas_de_limpiar_hoy([]) == 0
    assert db.llamadas_de_limpiar_total_hoy() == 5
    assert db.count_audd_calls_today() == 1, \
        'limpiar no puede dejar sin AudD al automático'


class _Db:
    def __init__(self, usadas):
        self.usadas = usadas
        self.pedidos = None

    def llamadas_de_limpiar_hoy(self, ids):
        self.pedidos = ids
        return self.usadas


def _con(monkeypatch, usadas, decide=False, pro=False):
    falso = _Db(usadas)
    monkeypatch.setattr(main, 'db', falso)
    monkeypatch.setattr(main, 'IS_LOCAL_ENGINE', False)
    monkeypatch.setattr(main, 'aparatos_de_la_misma_cuenta',
                        lambda d: [d, 'su-movil'])
    monkeypatch.setattr(main._pro, 'decide_el_servidor', lambda: decide)
    monkeypatch.setattr(main._pro, 'es_pro', lambda d: pro)
    monkeypatch.setattr(main, 'LIMPIAR_AUDD_DIA', 30)
    monkeypatch.setattr(main, 'LIMPIAR_AUDD_DIA_PRO', 200)
    return falso


def test_la_cuenta_suma_sus_aparatos_y_pro_amplia(monkeypatch):
    falso = _con(monkeypatch, 30, decide=True)
    c = main._cupo_de_limpiar('mac')
    assert falso.pedidos == ['mac', 'su-movil']
    assert c == {'usadas': 30, 'cupo': 30, 'pro': False, 'lleno': True}

    _con(monkeypatch, 30, decide=True, pro=True)
    assert main._cupo_de_limpiar('mac')['lleno'] is False

    # Sin que decida el servidor, todos con el de Pro (como Escuchar).
    _con(monkeypatch, 30, decide=False)
    c = main._cupo_de_limpiar('mac')
    assert c['pro'] is True and c['cupo'] == 200


def test_sin_aparato_o_en_un_motor_local_no_se_capa_por_cuenta(monkeypatch):
    _con(monkeypatch, 999, decide=True)
    assert main._cupo_de_limpiar(None) is None
    monkeypatch.setattr(main, 'IS_LOCAL_ENGINE', True)
    assert main._cupo_de_limpiar('mac') is None


def test_la_respuesta_dice_el_cupo_y_el_motivo_de_siempre():
    assert main._lo_del_cupo_de_limpiar({'cupo_de_limpiar': None}) == {}
    lleno = main._lo_del_cupo_de_limpiar({'cupo_de_limpiar': {
        'usadas': 30, 'cupo': 30, 'pro': False, 'lleno': True}})
    assert lleno['cupo_de_limpiar'] == {'usadas': 30, 'cupo': 30, 'pro': False}
    assert lleno['audd_daily_cap_reached'] is True
    # Los clientes publicados reconocen el cupo por este prefijo.
    assert lleno['audd_skipped_reason'].startswith('daily cap')
    con_sitio = main._lo_del_cupo_de_limpiar({'cupo_de_limpiar': {
        'usadas': 3, 'cupo': 30, 'pro': False, 'lleno': False}})
    assert 'audd_daily_cap_reached' not in con_sitio
    r = main.AnalysisResult.model_fields
    assert 'cupo_de_limpiar' in r


def _identificar(monkeypatch, usadas, force=True):
    _con(monkeypatch, usadas, decide=True)
    llamadas = []

    def enrich(**kw):
        llamadas.append(kw)
        return None

    monkeypatch.setattr(audd_helper, 'enrich_with_audd_if_needed', enrich)
    monkeypatch.setattr(main, 'AUDD_AUTO_ENABLED', True)
    monkeypatch.setattr(main, 'hay_audd', lambda t: True)
    monkeypatch.setattr(main, '_verificada_del_sonido', lambda *a: None)
    monkeypatch.setattr(main, '_genero_por_identidad', lambda *a: None)
    monkeypatch.setattr(main, '_audd_no_hizo_falta', lambda *a: None)
    ident = main._identidad_y_genero(
        '/no/existe.mp3', None, 240.0,
        {'artist': 'Unknown', 'title': 'Track 01'}, 'track01.mp3',
        force_audd=force, device_id='mac')
    return ident, llamadas


def test_con_el_cupo_lleno_no_se_llama_a_audd(monkeypatch):
    ident, llamadas = _identificar(monkeypatch, 30)
    assert llamadas == [], 'con el cupo lleno no se paga AudD'
    assert ident['cupo_de_limpiar']['lleno'] is True


def test_con_sitio_se_llama_y_se_apunta_como_limpiar(monkeypatch):
    ident, llamadas = _identificar(monkeypatch, 3)
    assert len(llamadas) == 1
    assert llamadas[0]['origen'] == 'limpiar'
    assert llamadas[0]['daily_cap'] == main.LIMPIAR_AUDD_TOTAL_DIA
    assert ident['cupo_de_limpiar']['lleno'] is False


def test_el_automatico_no_mira_el_cupo_de_la_cuenta(monkeypatch):
    ident, llamadas = _identificar(monkeypatch, 999, force=False)
    assert len(llamadas) == 1
    assert llamadas[0]['origen'] is None
    assert llamadas[0]['daily_cap'] == main.AUDD_DAILY_CAP
    assert ident['cupo_de_limpiar'] is None


def test_el_techo_de_limpiar_cuenta_solo_limpiar():
    class Db:
        def get_last_audd_call(self, fp):
            return None

        def count_audd_calls_today(self):
            return 500  # el automático, lleno

        def llamadas_de_limpiar_total_hoy(self):
            return 10

    ok, _ = audd_helper.should_trigger_audd(
        'Unknown', 'Track 01', 240.0, 'fp', Db(), daily_cap=300, force=True)
    assert ok is True
    ok, motivo = audd_helper.should_trigger_audd(
        'Unknown', 'Track 01', 240.0, 'fp', Db(), daily_cap=100)
    assert ok is False and motivo.startswith('daily cap')

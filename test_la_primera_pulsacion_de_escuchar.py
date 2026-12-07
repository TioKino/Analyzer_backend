"""La primera pulsacion de Escuchar en el movil (2026-12-07, lectura 65).

De 131 altas del movil que pulsaron Escuchar identificaron 39, y el 30 % de
las pulsaciones acababa cancelada sin saber si habia musica. Desde ese dia el
movil manda en `listen_result` si el micro oyo algo (`sonido`), su pico, si se
le aviso de que no se oia nada y si es alguien que nunca identifico un tema
(`nuevo`). El panel separa las canceladas por eso (`cancelados`) y da la
primera experiencia aparte (`nuevos`).

    pytest test_la_primera_pulsacion_de_escuchar.py -v
"""

import json
import uuid

import main
import routes.admin_panel as panel


def _log(dev, props):
    main.db.log_event(device_id=dev, event_name='listen_result',
                      props=json.dumps(props), platform='android')


def test_las_canceladas_se_separan_por_lo_que_oyo_el_micro():
    antes = panel._escuchar_segun_el_movil()['cancelados']
    dev = f'movil-{uuid.uuid4().hex[:8]}'
    _log(dev, {'outcome': 'cancelado', 'ms': 6000, 'sonido': False,
               'aviso_silencio': True})
    _log(dev, {'outcome': 'cancelado', 'ms': 20000, 'sonido': True,
               'pico_db': -40})
    _log(dev, {'outcome': 'cancelado', 'ms': 9000})  # una version anterior
    _log(dev, {'outcome': 'found', 'ms': 8000, 'sonido': True})
    c = panel._escuchar_segun_el_movil()['cancelados']
    for k, n in (('n', 3), ('sin_sonido', 1), ('con_sonido', 1),
                 ('sin_dato', 1), ('con_aviso', 1)):
        assert c[k] - antes[k] == n, k
    assert c['ms']['n'] - antes['ms']['n'] == 3


def test_la_primera_experiencia_va_aparte():
    antes = panel._escuchar_segun_el_movil()['nuevos']
    dev = f'movil-{uuid.uuid4().hex[:8]}'
    _log(dev, {'outcome': 'cancelado', 'nuevo': True, 'sonido': False})
    _log(dev, {'outcome': 'found', 'nuevo': True, 'sonido': True})
    _log(dev, {'outcome': 'found', 'sonido': True})  # ya habia identificado
    n = panel._escuchar_segun_el_movil()['nuevos']
    assert n['pulsaciones'] - antes['pulsaciones'] == 2
    assert n['aparatos'] - antes['aparatos'] == 1
    assert (n['por_desenlace'].get('found', 0)
            - antes['por_desenlace'].get('found', 0)) == 1

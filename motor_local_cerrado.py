"""El motor local atiende SOLO al ordenador en el que corre.

Hasta la auditoría del 2026-12-26 escuchaba en `0.0.0.0:8000`: cualquiera en la
misma wifi (la de un club, un hotel) hablaba con él, y como en el ordenador de
un DJ no hay `ADMIN_TOKEN`, sus rutas de admin contestaban sin clave
(`DELETE /admin/reset-database?confirm=CONFIRMAR` vaciaba su base de análisis).
Lo mismo desde una PÁGINA WEB abierta en ese ordenador: el CORS por defecto es
`*` y el navegador llega a `127.0.0.1` aunque el puerto no esté en la red.

La app solo lo llama por `http://127.0.0.1:8000` y sin navegador, así que se
cierran las tres puertas:

  - `local_engine.py` escucha en `127.0.0.1` (`DJA_MOTOR_HOST` para abrirlo a
    propósito: un móvil de desarrollo contra el PC). De paso, Windows y macOS
    dejan de preguntar por el cortafuegos la primera vez.
  - Una petición que viene de una página de OTRO sitio (`Origin`, o
    `Sec-Fetch-Site` si el navegador no manda `Origin`) no se atiende, ni una
    con un `Host` que no sea este ordenador (una web que hace que su dominio
    apunte a 127.0.0.1).
  - Sin `ADMIN_TOKEN`, las rutas de admin no existen aquí. El panel de la app
    habla siempre con Render.

`/docs` abierto en el navegador del propio ordenador sigue funcionando: es del
mismo sitio.
"""

import json
import os
from typing import Optional
from urllib.parse import urlsplit

HOST_PROPIO = '127.0.0.1'
_ESTE_ORDENADOR = frozenset({'127.0.0.1', 'localhost', '::1', '[::1]'})
_DE_ADMIN = ('/admin', '/sync/admin')


def host_de_escucha() -> str:
    """Dónde escucha el motor: este ordenador, o lo que diga
    `DJA_MOTOR_HOST`."""
    return (os.environ.get('DJA_MOTOR_HOST') or '').strip() or HOST_PROPIO


def _sin_puerto(host: str) -> str:
    host = (host or '').strip().lower()
    if host.startswith('['):               # [::1]:8000
        return host.split(']')[0] + ']'
    return host.rsplit(':', 1)[0] if host.count(':') == 1 else host


def motivo_para_no_atender(ruta: str, host: str = '', origen: Optional[str] = None,
                           sitio: Optional[str] = None, *,
                           abierto: bool = False,
                           hay_token: bool = False) -> Optional[str]:
    """Por qué el motor local no atiende esta petición, o `None` si la
    atiende. Pura: `test_el_motor_local_solo_atiende_a_su_ordenador.py`."""
    if origen:
        if urlsplit(origen).netloc.lower() != (host or '').strip().lower():
            return 'viene de una página web'
    elif sitio and sitio.lower() not in ('none', 'same-origin'):
        return 'viene de una página web'
    if not abierto and _sin_puerto(host) not in _ESTE_ORDENADOR:
        return 'no es para este ordenador'
    if not hay_token and any(ruta == r or ruta.startswith(r + '/')
                             for r in _DE_ADMIN):
        return 'las rutas de admin van en Render'
    return None


class SoloEsteOrdenador:
    """Middleware ASGI: va el primero de todos, antes que el CORS."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        cab = {k.decode('latin-1').lower(): v.decode('latin-1')
               for k, v in scope.get('headers') or []}
        motivo = motivo_para_no_atender(
            scope.get('path') or '/', cab.get('host', ''), cab.get('origin'),
            cab.get('sec-fetch-site'),
            abierto=host_de_escucha() != HOST_PROPIO,
            hay_token=bool(os.environ.get('ADMIN_TOKEN')
                           or os.environ.get('ADMIN_SECRET')))
        if motivo is None:
            await self.app(scope, receive, send)
            return
        cuerpo = json.dumps({'detail': f'Motor local: {motivo}'},
                            ensure_ascii=False).encode('utf-8')
        await send({'type': 'http.response.start', 'status': 403,
                    'headers': [(b'content-type',
                                 b'application/json; charset=utf-8'),
                                (b'content-length',
                                 str(len(cuerpo)).encode())]})
        await send({'type': 'http.response.body', 'body': cuerpo})

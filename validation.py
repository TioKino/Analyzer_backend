"""
DJ ANALYZER - Módulo de Validación
======================================
Validación de entrada para todos los endpoints.

Uso:
    from validation import (
        validate_bpm_range,
        validate_energy_range,
        sanitize_string,
        ValidationError
    )
"""

# `Request` lo usa get_client_ip() como anotacion, que Python evalua al definir
# la funcion: si falta, el modulo no importa y se cae TODA la suite. Vivia en el
# bloque del decorador de validacion y se fue con el al borrarlo (2026-08-20).
from fastapi import HTTPException, Request
from typing import Optional, Tuple
import hmac
import re
import os
import shutil

# ============================================================================
# CREDENCIALES
# ============================================================================

# Una ruta del ordenador o del móvil de un DJ dentro de un mensaje de error.
# Llega hasta el FINAL de lo que puede ser ruta: un título lleva comillas,
# paréntesis y dos puntos, y cortar antes dejaría medio título a la vista.
_RUTA = re.compile(
    r"(?<![\w.:/])(?:file://)?"
    r"(?:(?<=path = ')"
    r"|content://"
    r"|/(?:Users|home|root|Volumes|storage|sdcard|data|var|private|mnt|media|run|tmp)/"
    r"|[A-Za-z]:[\\/]"
    r"|\\\\(?=[^\\\s]))"
    r"(?:.*(?='? \(OS Error)|.*(?=: [A-Z])|.+)")


def sin_rutas(texto: str) -> str:
    """[texto] sin las rutas de los ficheros de nadie (`<ruta>.mp3`).

    La app limpia las suyas desde el 2026-12-27; las de antes mandaban la
    excepción tal cual, con la carpeta del usuario y el nombre del tema, y la
    política de privacidad dice que eso no se guarda nunca."""
    def tapada(m) -> str:
        ext = re.search(r"\.([A-Za-z0-9]{2,4})(['\"]?)$", m.group(0))
        return "<ruta>" + (f".{ext.group(1).lower()}{ext.group(2)}" if ext else "")
    return _RUTA.sub(tapada, texto)


def mismo_secreto(recibido: Optional[str], esperado: Optional[str]) -> bool:
    """¿Es [recibido] la credencial [esperado]? En tiempo constante, y con lo
    que venga en la cabecera.

    `hmac.compare_digest` con dos `str` lanza `TypeError` si alguno lleva algo
    que no sea ASCII, y una cabecera puede traerlo (Starlette la decodifica en
    latin-1): hasta el 2026-12-26, una «ñ» en `X-Admin-Secret`, en la firma del
    sync o en el `Authorization` del aviso de RevenueCat era un 500 en vez de
    un 401, y un 500 sale en el panel de errores como un fallo nuestro. Sin
    ninguna de las dos, `False`: una credencial vacía no abre nada.

    Toda comparación de una credencial va por aquí
    (`test_las_credenciales_aguantan_lo_que_llegue.py`)."""
    if not recibido or not esperado:
        return False
    return hmac.compare_digest(str(recibido).encode('utf-8', 'surrogatepass'),
                               str(esperado).encode('utf-8', 'surrogatepass'))


# ============================================================================
# CONSTANTES DE VALIDACIÓN
# ============================================================================

# Límites de strings
MAX_STRING_LENGTH = 500

# Límites de búsqueda
MAX_SEARCH_LIMIT = 1000

# Caracteres peligrosos (allow single quotes for names like "Guns N' Roses")
DANGEROUS_CHARS = re.compile(r'[<>"`\\]')
# Only detect multi-keyword SQL injection patterns, not standalone words
# like "DROP" (artist "Drop The Mic") or "ALTER" (song "Alter Ego")
SQL_INJECTION_PATTERNS = re.compile(
    r'(\b(SELECT\s+.+\s+FROM|INSERT\s+INTO|UPDATE\s+.+\s+SET|DELETE\s+FROM|DROP\s+(TABLE|DATABASE)|UNION\s+SELECT|ALTER\s+TABLE|CREATE\s+TABLE|EXEC\s*\()\b)',
    re.IGNORECASE
)


# ============================================================================
# EXCEPCIONES
# ============================================================================

class ValidationError(HTTPException):
    """Error de validación personalizado"""
    def __init__(self, detail: str, field: str = None):
        super().__init__(status_code=400, detail=detail)
        self.field = field


# ============================================================================
# VALIDACIÓN DE ARCHIVOS
# ============================================================================

# ============================================================================
# VALIDACIÓN DE RANGOS
# ============================================================================

def validate_limit(limit: int, max_limit: int = MAX_SEARCH_LIMIT) -> int:
    """Valida límite de búsqueda"""
    if limit < 1:
        return 1
    if limit > max_limit:
        return max_limit
    return limit


# ============================================================================
# VALIDACIÓN DE STRINGS
# ============================================================================

def sanitize_string(
    value: str,
    max_length: int = MAX_STRING_LENGTH,
    allow_empty: bool = True,
    field_name: str = "value"
) -> str:
    """
    Sanitiza un string de entrada.
    
    Args:
        value: String a sanitizar
        max_length: Longitud máxima permitida
        allow_empty: Si se permite string vacío
        field_name: Nombre del campo para errores
    
    Returns:
        String sanitizado
    
    Raises:
        ValidationError: Si el string no es válido
    """
    if value is None:
        if allow_empty:
            return ""
        raise ValidationError(f"{field_name} es requerido", field_name)
    
    if not isinstance(value, str):
        value = str(value)
    
    # Eliminar espacios extra
    value = ' '.join(value.split())
    
    # Validar longitud
    if len(value) > max_length:
        value = value[:max_length]
    
    if not value and not allow_empty:
        raise ValidationError(f"{field_name} no puede estar vacío", field_name)
    
    # Eliminar caracteres peligrosos
    value = DANGEROUS_CHARS.sub('', value)
    
    # Detectar posible SQL injection
    if SQL_INJECTION_PATTERNS.search(value):
        raise ValidationError(
            f"Caracteres no permitidos en {field_name}",
            field_name
        )
    
    return value


# ============================================================================
# VALIDACIÓN DE IDs
# ============================================================================

def validate_track_id(track_id: str) -> str:
    """Valida un ID de track (fingerprint MD5)"""
    if not track_id:
        raise ValidationError("track_id requerido", "track_id")
    
    track_id = track_id.strip().lower()
    
    # MD5 tiene 32 caracteres hexadecimales
    if not re.match(r'^[a-f0-9]{32}$', track_id):
        # También permitir otros formatos de ID
        if not re.match(r'^[a-zA-Z0-9_-]{8,64}$', track_id):
            raise ValidationError(
                "ID de track no válido",
                "track_id"
            )
    
    return track_id


# ============================================================================
# MIDDLEWARE DE RATE LIMITING
# ============================================================================

import time
import threading


class MemoryRateLimiterBackend:
    """In-memory rate limiter (single worker only).

    Las claves (una por IP) se EVICTAN cuando su ventana queda vacia. Antes se
    podaban los timestamps dentro de cada clave pero la clave nunca se borraba,
    asi que el dict crecia con cada IP vista en la vida del proceso — y
    `count_recent` sobre un defaultdict CREABA la clave al consultarla, con lo
    que hasta las peticiones que solo leian el contador dejaban residuo. En un
    proceso de larga vida expuesto a escaneo desde muchas IPs, eso es una fuga
    de memoria lenta pero sin techo.
    """

    # Barrido periodico de claves muertas: sin el, una IP que hace UNA peticion
    # y no vuelve deja su entrada hasta el proximo acceso con esa misma clave
    # (que no llegara nunca).
    _SWEEP_EVERY_SEC = 300

    def __init__(self):
        self._requests = {}
        self._lock = threading.Lock()
        self._last_sweep = time.time()

    def _sweep(self, now: float, window: int) -> None:
        """Borra claves cuya ventana esta vacia. Con el lock ya tomado."""
        if now - self._last_sweep < self._SWEEP_EVERY_SEC:
            return
        self._last_sweep = now
        for key in [k for k, v in self._requests.items()
                    if not v or now - v[-1] >= window]:
            del self._requests[key]

    def check_and_increment(self, key: str, max_requests: int, window: int) -> bool:
        now = time.time()
        with self._lock:
            self._sweep(now, window)
            recent = [t for t in self._requests.get(key, ()) if now - t < window]
            if len(recent) >= max_requests:
                self._requests[key] = recent
                return False
            recent.append(now)
            self._requests[key] = recent
            return True

    def count_recent(self, key: str, window: int) -> int:
        now = time.time()
        with self._lock:
            # `.get` y no `[key]`: consultar NO debe materializar la clave.
            return len([t for t in self._requests.get(key, ()) if now - t < window])


class RedisRateLimiterBackend:
    """Redis-backed rate limiter (multi-worker safe)."""

    def __init__(self, redis_url: str, default_window: int = 60):
        import redis as _redis
        self._redis = _redis.from_url(redis_url)
        self._default_window = default_window

    def check_and_increment(self, key: str, max_requests: int, window: int) -> bool:
        redis_key = f"ratelimit:{key}"
        pipe = self._redis.pipeline()
        now = time.time()
        pipe.zremrangebyscore(redis_key, 0, now - window)
        pipe.zcard(redis_key)
        pipe.zadd(redis_key, {str(now): now})
        pipe.expire(redis_key, window)
        results = pipe.execute()
        current_count = results[1]
        return current_count < max_requests

    def count_recent(self, key: str, window: int) -> int:
        redis_key = f"ratelimit:{key}"
        now = time.time()
        self._redis.zremrangebyscore(redis_key, 0, now - window)
        return self._redis.zcard(redis_key)


class RateLimiter:
    """Rate limiter with pluggable backend (memory or Redis)."""

    def __init__(self, max_requests: int = 10, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._backend = self._create_backend()

    def _create_backend(self):
        redis_url = os.getenv('REDIS_URL')
        if redis_url:
            try:
                return RedisRateLimiterBackend(redis_url, self.window_seconds)
            except (ImportError, Exception):
                pass
        return MemoryRateLimiterBackend()

    def is_allowed(self, client_id: str) -> bool:
        """Verifica si el cliente puede hacer request"""
        return self._backend.check_and_increment(
            client_id, self.max_requests, self.window_seconds
        )

    def get_remaining(self, client_id: str) -> int:
        """Obtiene requests restantes"""
        used = self._backend.count_recent(client_id, self.window_seconds)
        return max(0, self.max_requests - used)


# Instancia global del rate limiter
rate_limiter = RateLimiter(max_requests=60, window_seconds=60)

# Cupo APARTE para el fallback ONLINE de /artwork (SEC-13).
#
# No se capa el endpoint entero a proposito: servir una caratula ya cacheada es
# leer un fichero local, y la app pide decenas o cientos de golpe al pintar la
# biblioteca. Capar eso romperia el uso normal.
#
# Lo que hay que acotar es el CAMINO CARO: cuando no hay cache, el handler sale
# a internet (iTunes + Deezer + Last.fm, hasta 8 peticiones con timeouts de
# 5-8 s). Ya no congela el event loop —corre en threadpool— pero sigue siendo
# anonimo, quema hilos y, sobre todo, genera trafico saliente desde la IP de
# Render: un bucle sobre fingerprints sin caratula puede acabar con esas APIs
# limitando o baneando al servidor, que afecta a TODOS los usuarios.
#
# 12/min por IP es holgado para un usuario real (la inmensa mayoria de sus
# caratulas salen de cache) y mata el bucle de scraping.
ARTWORK_ONLINE_MAX_PER_MIN = int(os.getenv('ARTWORK_ONLINE_MAX_PER_MIN', '12'))
artwork_online_limiter = RateLimiter(
    max_requests=ARTWORK_ONLINE_MAX_PER_MIN, window_seconds=60,
)


def artwork_online_allowed(client_ip: str) -> bool:
    """¿Puede esta IP disparar OTRA busqueda online de caratula?

    Devuelve bool en vez de lanzar 429 a proposito: el llamador degrada a 404
    (que es la respuesta normal de "no hay caratula" y que los clientes ya
    saben pintar como placeholder) en lugar de introducir un estado de error
    nuevo que la UI no maneja. El limite protege el trafico saliente; no tiene
    por que ser visible para quien solo esta mirando su biblioteca.
    """
    return artwork_online_limiter.is_allowed(client_ip)


class TopeDelCuerpo:
    """Corta una petición demasiado grande ANTES de leerla (ASGI).

    Cada ruta mira el tamaño de lo que recibe, pero cuando su código empieza
    la petición ya está leída entera: un fichero de 2 GB pasaba por el disco
    del servidor (o por la memoria, si era JSON) antes del «demasiado grande»."""

    def __init__(self, app, maximo: int, maximo_json: int):
        self.app, self.maximo, self.maximo_json = app, maximo, maximo_json

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        cabeceras = dict(scope.get('headers') or [])
        es_json = b'json' in (cabeceras.get(b'content-type') or b'').lower()
        tope = self.maximo_json if es_json else self.maximo
        try:
            largo = int(cabeceras.get(b'content-length') or 0)
        except ValueError:
            largo = 0
        if largo > tope:
            await send({'type': 'http.response.start', 'status': 413,
                        'headers': [(b'content-type', b'application/json'),
                                    (b'connection', b'close')]})
            await send({'type': 'http.response.body',
                        'body': b'{"detail": "Demasiado grande"}'})
            return
        leido = 0

        async def recibir():
            # Sin Content-Length (a trozos) se cuenta según llega.
            nonlocal leido
            mensaje = await receive()
            if mensaje['type'] == 'http.request':
                leido += len(mensaje.get('body') or b'')
                if leido > tope:
                    return {'type': 'http.disconnect'}
            return mensaje

        await self.app(scope, recibir, send)


# Los errores y los eventos que manda la app (`/client-error`,
# `/client-event`): sin credencial, y cada uno es una fila en `analysis.db`. Un
# aparato manda unas decenas por sesión; esto solo para un bucle.
TELEMETRIA_MAX_POR_MIN = int(os.getenv('TELEMETRIA_MAX_POR_MIN', '240'))
telemetria_limiter = RateLimiter(
    max_requests=TELEMETRIA_MAX_POR_MIN, window_seconds=60)


# ── El margen de disco de lo que se sube sin credencial ──────────────────
#
# Previews (`/preview/upload`) y portadas (`/artwork/upload`) se guardan con un
# id que es cualquier cadena hexadecimal, sin acreditar a nadie: se pueden
# subir sin fin (500 KB y 5 MB cada uno). Y van a `/data`, el MISMO disco donde
# viven `sync.db` y `analysis.db`: lleno, deja de escribir todo el mundo
# (auditoría 2026-11-12, S4). Por debajo de este margen no se guarda ninguno
# NUEVO; lo que ya está se sigue sirviendo y las bases de datos tienen su aire.
MIN_FREE_DISK_MB = int(os.getenv('MIN_FREE_DISK_MB', '500'))


def hay_sitio_en_disco(directorio: str) -> bool:
    """¿Le queda al disco de [directorio] más del margen? Si no se puede saber
    (el directorio aún no existe, un sistema de ficheros raro), se deja pasar:
    esto protege de un abuso, no puede tumbar las subidas normales."""
    try:
        libre = shutil.disk_usage(directorio).free
    except OSError:
        return True
    return libre >= MIN_FREE_DISK_MB * 1024 * 1024


def check_rate_limit(client_ip: str) -> None:
    """
    Verifica rate limit para un cliente.
    
    Raises:
        HTTPException: Si se excede el límite
    """
    if not rate_limiter.is_allowed(client_ip):
        remaining = rate_limiter.get_remaining(client_ip)
        raise HTTPException(
            status_code=429,
            detail="Demasiadas solicitudes. Intenta de nuevo en un minuto.",
            headers={"Retry-After": "60", "X-RateLimit-Remaining": str(remaining)}
        )


# ============================================================================
# NOTA — aqui vivian validate_audio_file() y el decorador validate_audio_upload
# ============================================================================
#
# Borrados 2026-08-20. Ningun endpoint los llamaba (el decorador no tenia ni un
# uso, y la funcion solo la usaba el decorador), pero eran una trampa esperando
# a que alguien los cableara: `validate_audio_file` hacia
# `content = await file.read()` ANTES de comprobar el tamaño, o sea que
# bufferizaba el fichero entero en RAM para luego rechazarlo por grande — en
# los 512 MB de Render eso es un OOM servido en bandeja.
#
# Los tres endpoints de subida reales —/analyze, /identify y /recognize— hacen
# streaming a disco en bloques de 1 MB con corte temprano por tamaño. Si hace
# falta validar una subida nueva, cópialos a ellos, no resucites esto.
#
# Los magic bytes siguen vivos en _is_valid_audio_content, que sí se usa.

# ============================================================================
# FUNCIONES DE UTILIDAD
# ============================================================================

# Numero de proxies DE CONFIANZA delante de la app. En Render (un unico load
# balancer) es 1. Si pones algo mas delante (p.ej. Cloudflare -> Render), serian
# 2. Configurable por env para no hardcodear la topologia.
TRUSTED_PROXY_HOPS = max(1, int(os.getenv('TRUSTED_PROXY_HOPS', '1')))


def _pick_client_ip(xff: Optional[str], client_host: Optional[str],
                    trusted_hops: int = 1) -> str:
    """Extrae la IP real del cliente de la cadena X-Forwarded-For.

    SEGURIDAD: X-Forwarded-For es "ip_cliente, proxy1, proxy2, ...". Cada proxy
    de confianza ANEXA por la derecha la IP que vio. La parte IZQUIERDA la pone
    el cliente y es FALSEABLE: si mandas `X-Forwarded-For: 9.9.9.9`, Render lo
    convierte en `9.9.9.9, <tu_ip_real>`. Tomar la primera entrada (lo que hacia
    antes) dejaba que cualquiera se inventara su IP -> un bucket de rate-limit
    nuevo por request -> rate-limit saltado con una cabecera.

    La entrada FIABLE es la que añadio nuestro proxy mas cercano: la
    `trusted_hops`-esima desde la DERECHA. Con trusted_hops=1 (Render estandar)
    es la ultima, que es la IP real del cliente vista por el LB y NO falseable.
    """
    if xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            idx = len(parts) - trusted_hops
            if idx < 0:
                # Llegaron menos hops de los configurados (cadena mas corta de lo
                # esperado): caemos a la entrada mas a la izquierda disponible.
                idx = 0
            return parts[idx]
    return client_host or "unknown"


def get_client_ip(request: Request) -> str:
    """Obtiene la IP real del cliente resistiendo el spoof de X-Forwarded-For."""
    client_host = request.client.host if request.client else None
    return _pick_client_ip(
        request.headers.get("X-Forwarded-For"),
        client_host,
        TRUSTED_PROXY_HOPS,
    )


# Plataformas que el cliente declara en `X-Platform`. Lista CERRADA a
# proposito: la cabecera la manda el cliente y va derecha a una columna que
# luego se agrupa, asi que un valor libre seria a la vez basura en el panel y
# una via de inyeccion de cardinalidad.
#
# `macos-mas` y `macos-dmg` son la misma plataforma con una diferencia que
# decide el producto: la build del Mac App Store NO puede generar huella
# acustica (el sandbox impide que el subproceso fpcalc abra ficheros) y la del
# DMG si. Juntarlas en `macos` borraria justo la particion que se quiere medir.
ALLOWED_PLATFORMS = frozenset({
    'android', 'ios', 'windows', 'macos', 'macos-mas', 'macos-dmg', 'linux',
})

# ── Familias de plataforma ───────────────────────────────────────────────
#
# ESTA ES LA UNICA LISTA. Cualquier sitio que pregunte «esto es escritorio?»
# tiene que venir aqui, y el motivo es un bug real:
#
# `PlatformUtils.platformHeader` devolvia `macos` a secas hasta que
# `Analyzer#109` lo afino a `macos-dmg` / `macos-mas` para poder separar el
# Mac App Store del DMG (son los dos sitios donde la huella acustica se
# comporta distinto). Ese cambio rompio EN SILENCIO a todos los consumidores
# que comparaban contra la lista vieja:
#
#   - `/sync/publish` exigia `device_type in ("windows","macos","linux")` y
#     empezo a devolver 403 a TODOS los Mac. «Publicar esta biblioteca», la
#     feature estrella de la 2.9.10, no funcionaba en ningun Mac.
#   - `/admin/stats` dejo de contar los Mac como `desktop_users`, sin caer
#     tampoco en `mobile_users`: desaparecian del reparto.
#
# Los valores `desktop` y `mobile` a pelo son de clientes ANTIGUOS que
# mandaban la familia en vez de la plataforma. No los quites.
DESKTOP_PLATFORMS = frozenset({
    'desktop', 'windows', 'linux', 'macos', 'macos-mas', 'macos-dmg',
})
MOBILE_PLATFORMS = frozenset({'mobile', 'android', 'ios'})


def is_desktop_platform(value: Optional[str]) -> bool:
    """True si `value` es cualquier variante de escritorio."""
    return (value or '').strip().lower() in DESKTOP_PLATFORMS


def is_mobile_platform(value: Optional[str]) -> bool:
    return (value or '').strip().lower() in MOBILE_PLATFORMS


def platform_family(value: Optional[str]) -> Optional[str]:
    """`'desktop'`, `'mobile'` o None. None es «no lo se», no una tercera
    familia: un valor desconocido no debe caer en ningun cubo por defecto."""
    if is_desktop_platform(value):
        return 'desktop'
    if is_mobile_platform(value):
        return 'mobile'
    return None


def client_platform(request: Request) -> Optional[str]:
    """La plataforma declarada en `X-Platform`, o None si no viene o no vale.

    None significa «no lo se», que es distinto de cualquier valor concreto.
    Escribir aqui un `'unknown'` inventado convertiria un hueco en un dato —
    el mismo fallo que la ficha de Info del cliente tenia con `bpm_source`.
    """
    raw = (request.headers.get('X-Platform') or '').strip().lower()
    return raw if raw in ALLOWED_PLATFORMS else None

"""
DJ ANALYZER - Configuración del Backend
============================================

Gestiona configuración usando variables de entorno para seguridad.

SETUP LOCAL:
    1. cp .env.example .env
    2. Edita .env con tus tokens
    3. python main.py

PRODUCCIÓN (Render):
    Configura las variables en el dashboard del hosting.
"""

import os
from pathlib import Path
from typing import Optional

# Intentar cargar python-dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
    _DOTENV_LOADED = True
except ImportError:
    _DOTENV_LOADED = False


# ==================== API TOKENS ====================

# AudD API - Identificación de canciones
# https://dashboard.audd.io/
AUDD_API_TOKEN: str = os.getenv('AUDD_API_TOKEN', '')

# Discogs API - Metadata de géneros
# https://www.discogs.com/settings/developers
DISCOGS_TOKEN: str = os.getenv('DISCOGS_TOKEN', '')
LASTFM_API_KEY: str = os.getenv('LASTFM_API_KEY', '')

# MusicBrainz User Agent (no requiere token)
MUSICBRAINZ_USER_AGENT: str = os.getenv(
    'MUSICBRAINZ_USER_AGENT',
    'DJAnalyzerPro/2.3.0 (https://github.com/tu-usuario/dj-analyzer-pro)'
)


# ==================== AUDD AUTO-TRIGGER ====================
# Disparo automatico de AudD durante /analyze cuando ID3 + filename no
# permiten arrancar la cascada externa (Beatport/Discogs/iTunes...).
# Ver audd_helper.py para la logica de decision.

AUDD_AUTO_ENABLED: bool = os.getenv('AUDD_AUTO_ENABLED', 'true').lower() in ('true', '1', 'yes')
# Cap diario del auto-trigger. Subido 50->100 (2026-06-09): absorbe dias con
# import grande sin throttlear. El cooldown de 7d por fingerprint evita
# re-cobrar el mismo track, asi que el gasto mensual real queda cerca del nº de
# tracks unicos nuevos con metadata basura, no de 100*30. Override por env si el
# plan AudD lo requiere. (Backfill de portadas tiene su propio presupuesto
# cliente: ver ArtworkBackfillNotifier._dailyAuddBudget.)
AUDD_DAILY_CAP: int = int(os.getenv('AUDD_DAILY_CAP', '100'))
AUDD_COOLDOWN_DAYS: int = int(os.getenv('AUDD_COOLDOWN_DAYS', '7'))
AUDD_MIN_DURATION: float = float(os.getenv('AUDD_MIN_DURATION', '30'))
AUDD_MAX_DURATION: float = float(os.getenv('AUDD_MAX_DURATION', '720'))

# ==================== ESCUCHAR (/recognize) — cap por DISPOSITIVO/dia ====================
# El auto-AudD de /analyze tiene su propio cap GLOBAL (AUDD_DAILY_CAP). Escuchar
# (/recognize, feature tipo Shazam) va por otra via: es la herramienta estrella,
# GRATIS como gancho pero con tope para acotar coste/abuso. Dos niveles cableados
# para el paywall: free (bajo) y Pro (mucho mas amplio; NO ilimitado, protege
# tambien de abuso Pro). Se cuenta por SESION (cada pulsacion de Escuchar), no
# por llamada AudD — una sesion puede gastar hasta 3 llamadas y para el usuario
# es UN uso. Base: audd_call_log source='recognize_session' por device_id/dia.
# OJO: hasta el 2026-09-29 eso NO era «cada pulsacion» sino cada PETICION, y el
# movil manda hasta cuatro por pulsacion cuando el audio no vale. Desde ese dia
# el movil manda un `sesion_id` por pulsacion y se cuentan pulsaciones
# (`count_recognition_sessions_today`); las filas sin `sesion` (clientes
# viejos, escritorio) siguen contando una a una.
# El coste real se mide aparte (source='recognize', una fila por llamada).
# Quién es Pro lo decide el servidor (`pro.py`) cuando PRO_DECIDE_EL_SERVIDOR
# está encendido; apagado, vale el is_pro que manda la app (todas: true).
RECOGNIZE_FREE_DAILY_CAP: int = int(os.getenv('RECOGNIZE_FREE_DAILY_CAP', '30'))
RECOGNIZE_PRO_DAILY_CAP: int = int(os.getenv('RECOGNIZE_PRO_DAILY_CAP', '500'))

# Llamadas a AudD por aparato y día del backfill de PORTADAS del escritorio
# (`/recognize` con origen=portada), desde el 2026-12-07. En la lectura 65 eran
# 1.036 de las 1.152 llamadas de `recognize` en 30 días, y 367 «no lo conoce»:
# en Windows no hay Shazam delante y el cliente se daba 40 al día. Va en Render
# para que cuente ya en las versiones publicadas; la app (2.11.1) se da el
# mismo número y no sube el fichero de balde.
PORTADA_AUDD_DIA: int = int(os.getenv('PORTADA_AUDD_DIA', '10'))
# El mismo cupo para una cuenta con Pro (`pro.py`, 2026-12-07: Pro Fundador).
# Lo decide el servidor siempre, no la app.
PORTADA_AUDD_DIA_PRO: int = int(os.getenv('PORTADA_AUDD_DIA_PRO', '50'))

# «Limpiar metadata» (`/analyze?force_audd=true`), por CUENTA y día UTC (los
# aparatos vinculados suman juntos), desde el 2026-12-07. Hasta ese día era el
# cupo GLOBAL de `AUDD_DAILY_CAP`: un DJ limpiando 2.000 temas se lo comía a
# todos. Pro lo amplía; con `PRO_DECIDE_EL_SERVIDOR` apagado, todos tienen el
# de Pro (como Escuchar). El TOTAL es el techo del gasto de «Limpiar» en todo
# Render; el automático de /analyze sigue con `AUDD_DAILY_CAP`.
LIMPIAR_AUDD_DIA: int = int(os.getenv('LIMPIAR_AUDD_DIA', '30'))
LIMPIAR_AUDD_DIA_PRO: int = int(os.getenv('LIMPIAR_AUDD_DIA_PRO', '200'))
LIMPIAR_AUDD_TOTAL_DIA: int = int(os.getenv('LIMPIAR_AUDD_TOTAL_DIA', '300'))


# ==================== BASE DE DATOS ====================

# En Render el default DEBE apuntar al disco persistente, igual que artwork y
# previews justo debajo. Con el default relativo ('analysis.db'), si algun dia
# falta la env var la memoria colectiva ENTERA cae en el filesystem efimero y
# se pierde en el siguiente deploy, sin ningun error visible. Es el mismo bug
# que ya se sufrio con el cache de artwork; aqui faltaba cerrarlo.
_default_db = '/data/analysis.db' if os.getenv('RENDER') else 'analysis.db'
DATABASE_PATH: str = os.getenv('DATABASE_PATH', _default_db)
# On Render, use persistent disk to survive redeploys. Artwork tenia el
# mismo problema que tuvieron los previews antes: default relativo que
# se borraba en cada deploy, por eso el panel admin reportaba ratios
# bajisimos (~17%) sin que el bug fuera evidente.
_default_artwork = '/data/artwork_cache' if os.getenv('RENDER') else 'artwork_cache'
ARTWORK_CACHE_DIR: str = os.getenv('ARTWORK_CACHE_DIR', _default_artwork)
_default_previews = '/data/previews' if os.getenv('RENDER') else 'previews_cache'
PREVIEWS_DIR: str = os.getenv('PREVIEWS_DIR', _default_previews)


# ==================== SERVIDOR ====================

# Host - 0.0.0.0 para aceptar conexiones externas
HOST: str = os.getenv('HOST', '0.0.0.0')

# Puerto - Render lo configura automaticamente
PORT: int = int(os.getenv('PORT', '8000'))

# Modo debug
DEBUG: bool = os.getenv('DEBUG', 'false').lower() in ('true', '1', 'yes')

# URL base para generar enlaces de artwork
def _get_base_url() -> str:
    """Determina la URL base del servidor."""
    # 1. Variable de entorno explícita
    env_url = os.getenv('BASE_URL')
    if env_url:
        return env_url.rstrip('/')

    # 2. Render proporciona RENDER_EXTERNAL_URL
    render_url = os.getenv('RENDER_EXTERNAL_URL')
    if render_url:
        return render_url.rstrip('/')

    # 3. Fallback a localhost
    return f'http://localhost:{PORT}'

BASE_URL: str = _get_base_url()


# ==================== RATE LIMITING ====================

RATE_LIMIT_ENABLED: bool = os.getenv('RATE_LIMIT_ENABLED', 'true').lower() in ('true', '1')
RATE_LIMIT_REQUESTS: int = int(os.getenv('RATE_LIMIT_REQUESTS', '100'))
RATE_LIMIT_WINDOW: int = int(os.getenv('RATE_LIMIT_WINDOW', '60'))  # segundos


# ==================== ANÁLISIS ====================

MAX_FILE_SIZE_MB: int = int(os.getenv('MAX_FILE_SIZE_MB', '100'))
ANALYSIS_TIMEOUT_SECONDS: int = int(os.getenv('ANALYSIS_TIMEOUT_SECONDS', '180'))
SUPPORTED_FORMATS: tuple = (
    '.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg',
    '.aiff', '.aif', '.opus', '.wma',
)


# ==================== SEGURIDAD ====================

# Secret compartido para HMAC-SHA256 en sync endpoints
# En producción: configurar en variables de entorno del hosting
SYNC_AUTH_SECRET: str = os.getenv('SYNC_AUTH_SECRET', '')

# Token para endpoints admin (reset-database, clear-cache)
ADMIN_TOKEN: str = os.getenv('ADMIN_TOKEN', '')


# ==================== CORS ====================

# Orígenes permitidos para CORS (separados por coma)
# En producción se recomienda configurar explícitamente
_cors_env = os.getenv('CORS_ORIGINS', '')
CORS_ORIGINS: list = _cors_env.split(',') if _cors_env else ['*']


# ==================== FUNCIONES DE UTILIDAD ====================

def validate_config() -> tuple[bool, list[str], list[str]]:
    """
    Valida la configuración.

    Returns:
        tuple: (is_valid, errors, warnings)
    """
    errors = []
    warnings = []

    # Tokens
    if not AUDD_API_TOKEN:
        warnings.append("AUDD_API_TOKEN no configurado - identificación deshabilitada")

    if not DISCOGS_TOKEN:
        warnings.append("DISCOGS_TOKEN no configurado - detección de género limitada")

    if AUDD_AUTO_ENABLED and not AUDD_API_TOKEN:
        warnings.append("AUDD_AUTO_ENABLED=true pero sin AUDD_API_TOKEN - auto-trigger sin efecto")

    # Directorios
    try:
        Path(ARTWORK_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        errors.append(f"No se pudo crear {ARTWORK_CACHE_DIR}: {e}")

    try:
        Path(PREVIEWS_DIR).mkdir(parents=True, exist_ok=True)
    except OSError as e:
        errors.append(f"No se pudo crear {PREVIEWS_DIR}: {e}")

    # Seguridad en produccion
    is_production = bool(os.getenv('RENDER'))

    if not DEBUG and BASE_URL.startswith('http://localhost'):
        warnings.append("BASE_URL apunta a localhost en modo producción")

    if is_production and not SYNC_AUTH_SECRET:
        warnings.append("SYNC_AUTH_SECRET no configurado - sync sin autenticación")

    if is_production and not ADMIN_TOKEN:
        # Esto se duplica con _check_admin_token_in_production() que hace
        # fail-hard al import. Lo dejamos aqui por completitud del reporte.
        warnings.append("ADMIN_TOKEN no configurado - endpoints admin sin protección")

    if is_production and CORS_ORIGINS == ['*']:
        warnings.append("CORS_ORIGINS es wildcard (*) en producción - configurar orígenes explícitos")

    is_valid = len(errors) == 0
    return is_valid, errors, warnings


def print_config():
    """Imprime la configuración actual (para debugging)."""
    is_valid, errors, warnings = validate_config()

    print("\n" + "=" * 55)
    print("  🎧 DJ ANALYZER - CONFIGURACIÓN")
    print("=" * 55)
    print(f"  📍 Modo:       {'DEBUG' if DEBUG else 'PRODUCCIÓN'}")
    print(f"  🌐 Base URL:   {BASE_URL}")
    print(f"  🔍 Host:Port:  {HOST}:{PORT}")
    print(f"  💾 Database:   {DATABASE_PATH}")
    print(f"  🖼️  Artwork:    {ARTWORK_CACHE_DIR}")
    print(f"  🔊 Previews:   {PREVIEWS_DIR}")
    print("-" * 55)
    print(f"  🔑 AudD:       {'✓ Configurado' if AUDD_API_TOKEN else '✗ No configurado'}")
    print(f"  🤖 AudD auto:  {'✓ ON' if AUDD_AUTO_ENABLED else '○ OFF'} "
          f"(cap={AUDD_DAILY_CAP}/dia, cooldown={AUDD_COOLDOWN_DAYS}d)")
    print(f"  🔑 Discogs:    {'✓ Configurado' if DISCOGS_TOKEN else '✗ No configurado'}")
    print(f"  📦 dotenv:     {'✓ Cargado' if _DOTENV_LOADED else '○ No disponible'}")

    if warnings:
        print("-" * 55)
        print("  ⚠️  ADVERTENCIAS:")
        for w in warnings:
            print(f"     • {w}")

    if errors:
        print("-" * 55)
        print("  ❌ ERRORES:")
        for e in errors:
            print(f"     • {e}")

    print("=" * 55 + "\n")
    return is_valid


def get_config_dict() -> dict:
    """Retorna configuración como diccionario (sin tokens)."""
    return {
        'version': '2.3.0',
        'debug': DEBUG,
        'base_url': BASE_URL,
        'database': DATABASE_PATH,
        'artwork_cache': ARTWORK_CACHE_DIR,
        'previews_cache': PREVIEWS_DIR,
        'audd_configured': bool(AUDD_API_TOKEN),
        'audd_auto_enabled': AUDD_AUTO_ENABLED,
        'audd_daily_cap': AUDD_DAILY_CAP,
        'audd_cooldown_days': AUDD_COOLDOWN_DAYS,
        'discogs_configured': bool(DISCOGS_TOKEN),
        'max_file_size_mb': MAX_FILE_SIZE_MB,
        'rate_limit_enabled': RATE_LIMIT_ENABLED,
    }


# ==================== INICIALIZACIÓN ====================

# Crear directorios necesarios al importar
Path(ARTWORK_CACHE_DIR).mkdir(parents=True, exist_ok=True)
Path(PREVIEWS_DIR).mkdir(parents=True, exist_ok=True)


# B-L2: fail-hard en produccion si ADMIN_TOKEN esta vacio.
#
# Sin ADMIN_TOKEN, los endpoints `/admin/*` (sync_endpoints, admin_panel,
# routes/admin) tiran 500 opaco al primer request, dificultando
# diagnosticar por que el panel no funciona en Render. Mejor fallar al
# arrancar el worker con un mensaje claro.
#
# Escape-hatch: definir `ADMIN_TOKEN_OPTIONAL=true` permite arrancar sin
# token (util si te quedas bloqueado en un deploy y necesitas investigar
# - los endpoints admin seguiran rotos pero el resto funciona).
def _check_admin_token_in_production() -> None:
    is_render = bool(os.getenv('RENDER'))
    if not is_render:
        return
    if ADMIN_TOKEN:
        return
    if os.getenv('ADMIN_TOKEN_OPTIONAL', '').lower() in ('true', '1', 'yes'):
        # Escape-hatch activo: solo logueamos.
        import logging
        logging.getLogger(__name__).error(
            "ADMIN_TOKEN vacio en Render pero ADMIN_TOKEN_OPTIONAL=true. "
            "Los endpoints /admin/* devolveran 500 opaco hasta que se "
            "configure el token. Define ADMIN_TOKEN en el dashboard."
        )
        return
    # Sin token y sin escape-hatch: fail-hard.
    import sys as _sys
    print("=" * 60, file=_sys.stderr)
    print("FATAL: ADMIN_TOKEN no configurado en Render.", file=_sys.stderr)
    print("", file=_sys.stderr)
    print("Configura la env var ADMIN_TOKEN en el dashboard de Render", file=_sys.stderr)
    print("para que los endpoints /admin/* funcionen. Si quieres", file=_sys.stderr)
    print("arrancar el backend SIN proteccion admin (no recomendado),", file=_sys.stderr)
    print("define ADMIN_TOKEN_OPTIONAL=true.", file=_sys.stderr)
    print("=" * 60, file=_sys.stderr)
    _sys.exit(1)


_check_admin_token_in_production()

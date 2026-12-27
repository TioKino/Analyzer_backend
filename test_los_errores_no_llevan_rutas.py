"""Un error no guarda la ruta ni el nombre del fichero de nadie (2026-12-27).

La política de privacidad lo prometía y no era verdad: la app limpiaba la traza
de la pila y mandaba el MENSAJE de la excepción tal cual, y el de Dart lleva la
ruta entera («Cannot open file, path = '/Users/…/Artista - Tema.mp3'»).
"""
import pytest

from validation import sin_rutas

# La misma tabla que `test/unit/error_reporter_test.dart` del cliente.
CASOS = [
    ("PathAccessException: Cannot open file, path = "
     "'/Users/ana/Music/Don't Stop (Original Mix).mp3' "
     "(OS Error: Operation not permitted, errno = 1)",
     "PathAccessException: Cannot open file, path = "
     "'<ruta>.mp3' (OS Error: Operation not permitted, errno = 1)"),
    ("FileSystemException: Cannot rename file to '/Volumes/HDD/a, b.mp3', "
     "path = '/private/var/x/a, b.mp3' (OS Error: No space left, errno = 28)",
     "FileSystemException: Cannot rename file to "
     "'<ruta>.mp3' (OS Error: No space left, errno = 28)"),
    (r"PathNotFoundException: Cannot open file, path = 'E:\Música\Bicep - Glue.wav' "
     "(OS Error: El sistema no puede encontrar la ruta especificada.",
     "PathNotFoundException: Cannot open file, path = '<ruta>.wav' "
     "(OS Error: El sistema no puede encontrar la ruta especificada."),
    ("FileSystemException: read failed, path = 'Bicep - Glue.mp3' "
     "(OS Error: Input/output error, errno = 5)",
     "FileSystemException: read failed, path = '<ruta>.mp3' "
     "(OS Error: Input/output error, errno = 5)"),
    ("(-11828) Cannot Open, file:///Users/ana/Music/Bicep%20-%20Glue.m4a",
     "(-11828) Cannot Open, <ruta>.m4a"),
    ("/storage/emulated/0/Music/Uno: Dos.flac: No such file or directory",
     "<ruta>.flac: No such file or directory"),
    ("Source error: content://com.android.providers/document/audio%3A12",
     "Source error: <ruta>"),
    (r"no se pudo leer \\NAS\musica\tema.aiff", "no se pudo leer <ruta>.aiff"),
    # Lo que no es una ruta de nadie se queda como está.
    ("ClientException: 502, uri=https://dj-analyzer-api.onrender.com/data/x",
     "ClientException: 502, uri=https://dj-analyzer-api.onrender.com/data/x"),
    ("#0 main (package:dj_analyzer/main.dart:23:3)",
     "#0 main (package:dj_analyzer/main.dart:23:3)"),
    ("Bad state: Cannot use \"ref\" after the widget was disposed.",
     "Bad state: Cannot use \"ref\" after the widget was disposed."),
]


@pytest.mark.parametrize("antes, despues", CASOS)
def test_la_ruta_no_sale(antes, despues):
    assert sin_rutas(antes) == despues
    assert sin_rutas(despues) == despues, "limpiar dos veces no cambia nada"


def test_ni_lo_que_llega_ni_lo_que_ya_estaba():
    from fastapi.testclient import TestClient

    import main

    def guardados():
        conn = main.db._open_conn()
        try:
            return [m for (m,) in conn.execute(
                "SELECT error_msg FROM analysis_errors "
                "WHERE endpoint = 'client:rutas' ORDER BY id")]
        finally:
            conn.close()

    r = TestClient(main.app).post("/client-error", json={
        "error_class": "PathAccessException", "error_msg": CASOS[0][0],
        "context": "rutas", "platform": "macos-mas", "app_version": "2.11.0"})
    assert r.json()["logged"] is True
    assert guardados() == ["[macos-mas 2.11.0] " + CASOS[0][1]]

    # Lo que mandó una app de antes, y un error que no lleva ninguna.
    for msg in (CASOS[1][0], "sin ruta"):
        main.db.log_analysis_error(
            device_id=None, filename=None, fingerprint=None,
            error_class="X", error_msg=msg, endpoint="client:rutas")
    assert main.db.quitar_rutas_de_los_errores() == 1
    assert guardados()[1:] == [CASOS[1][1], "sin ruta"]
    assert main.db.quitar_rutas_de_los_errores() == 0

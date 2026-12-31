"""«Identificar» (POST /identify, la biblioteca del móvil) dice quién es un
fichero y no toca lo que se midió de él (2026-12-27).

Hasta ese día analizaba el tema entero otra vez en el event loop —Render no
atendía a nadie mientras—, sin cupo, y guardaba lo que salía (sin estructura ni
cues, energía cruda a 0) ENCIMA del análisis bueno que tenían todos los DJs con
ese audio. Y su propio 400 de «fichero demasiado grande» salía como un 500.

    pytest -q test_identificar_no_toca_lo_medido.py
"""

import hashlib
import json
import uuid

import pytest


@pytest.fixture()
def m(monkeypatch):
    import main

    monkeypatch.setattr(main, "GENRE_DETECTOR_ENABLED", False)
    monkeypatch.setattr(main, "ARTWORK_ENABLED", False)
    monkeypatch.setattr(main, "AUDD_AUTO_ENABLED", True)
    monkeypatch.setattr(main, "AUDD_API_TOKEN", "token-de-prueba")
    monkeypatch.setattr(main, "duracion_del_audio", lambda ruta: 240.0)
    monkeypatch.setattr(main, "_verificada_del_sonido", lambda *a: None)

    def no_se_mide(*a, **k):
        raise AssertionError("identificar no analiza nada")
    monkeypatch.setattr(main, "analyze_audio", no_se_mide)
    monkeypatch.setattr(main.librosa, "load", no_se_mide)
    return main


@pytest.fixture()
def client(m):
    from fastapi.testclient import TestClient

    return TestClient(m.app)


@pytest.fixture()
def audd(monkeypatch):
    """Lo que contesta AudD, y cuántas veces se le ha llamado."""
    import audd_helper

    class _Audd:
        respuesta = {"artist": "Adam Beyer", "title": "Your Mind",
                     "album": "Drumcode", "label": "Drumcode",
                     "release_date": "2018-03-01",
                     "apple_music": {"isrc": "SEYOK1812345"}}
        veces = 0

        def __call__(self, *a, **k):
            _Audd.veces += 1
            return self.respuesta
    _Audd.veces = 0
    falsa = _Audd()
    monkeypatch.setattr(audd_helper, "call_audd", falsa)
    return falsa


@pytest.fixture()
def tema():
    audio = b"ID3" + uuid.uuid4().bytes * 200
    return audio, hashlib.md5(audio).hexdigest()


def _analizado(m, fp, **extra):
    m.db.save_track({
        "id": fp, "fingerprint": fp, "filename": "audio_0042.mp3",
        "artist": "Artista Desconocido", "title": "audio_0042",
        "duration": 240.0, "bpm": 128.0, "bpm_source": "analysis",
        "key": "Am", "camelot": "8A", "key_source": "analysis",
        "energy_dj": 8, "energy_raw": 0.21, "genre": "Techno",
        "genre_source": "spectral_analysis", "track_type": "peak_time",
        "cue_points": [{"t": 32.0}], "structure_sections": [{"type": "drop"}],
        "first_beat": 0.42, "beat_interval": 0.46875,
        "chromaprint": "AAAA", "acoustic_id": f"cl-{fp[:6]}",
        "engine_source": "render", **extra})


def _identificar(client, audio, nombre="audio_0042.mp3", **cabeceras):
    return client.post("/identify", files={
        "file": (nombre, audio, "audio/mpeg")}, headers=cabeceras)


def test_pone_el_nombre_y_deja_lo_medido(client, m, audd, tema):
    audio, fp = tema
    _analizado(m, fp)
    antes = m.db.get_track_by_fingerprint(fp)
    r = _identificar(client, audio)
    assert r.status_code == 200, r.text
    d = r.json()
    assert (d["status"], d["artist"], d["title"]) == (
        "found", "Adam Beyer", "Your Mind")
    assert (d["bpm"], d["key"], d["album"], d["year"]) == (
        128.0, "Am", "Drumcode", "2018")
    # La app de hasta la 2.11.0 guardaba la energía como puesta por el DJ.
    assert d["energy_dj"] is None

    fila = m.db.get_track_by_fingerprint(fp)
    assert (fila["artist"], fila["title"], fila["isrc"], fila["label"]) == (
        "Adam Beyer", "Your Mind", "SEYOK1812345", "Drumcode")
    for campo in ("bpm", "key", "camelot", "energy_dj", "chromaprint",
                  "acoustic_id", "engine_source", "analyzed_at", "genre",
                  "track_type", "filename", "duration"):
        assert fila[campo] == antes[campo], campo
    guardado = json.loads(fila["analysis_json"])
    assert guardado["cue_points"] == [{"t": 32.0}]
    assert guardado["structure_sections"] == [{"type": "drop"}]
    assert (guardado["first_beat"], guardado["energy_raw"]) == (0.42, 0.21)
    assert guardado["artist"] == "Adam Beyer"


def test_sin_analizar_no_deja_una_fila_a_medias(client, m, audd, tema):
    audio, fp = tema
    d = _identificar(client, audio).json()
    assert d["status"] == "found" and d["bpm"] is None
    assert m.db.get_track_by_fingerprint(fp) is None


def test_si_nadie_lo_reconoce_no_cambia_nada(client, m, audd, tema):
    audio, fp = tema
    _analizado(m, fp)
    audd.respuesta = None
    assert _identificar(client, audio).json()["status"] == "not_found"
    assert m.db.get_track_by_fingerprint(fp)["title"] == "audio_0042"


@pytest.mark.parametrize("fuente,gana", [
    ("rekordbox", False), ("consensus_3", False), ("itunes", False),
    ("spectral_analysis", True), ("local_engine", True), ("id3", True)])
def test_el_genero_que_puso_alguien_se_queda(client, m, audd, tema, monkeypatch,
                                             fuente, gana):
    """Como en /analyze: el que se busca con el nombre bueno sustituye al del
    análisis y al de la etiqueta, nunca al de un programa de DJ, iTunes o la
    comunidad."""
    audio, fp = tema
    _analizado(m, fp, genre_source=fuente)
    monkeypatch.setattr(m, "_genero_por_identidad", lambda a, t: {
        "genre": "Hard Techno", "source": "discogs"})
    _identificar(client, audio)
    genero = m.db.get_track_by_fingerprint(fp)["genre"]
    assert genero == ("Hard Techno" if gana else "Techno")


def test_lo_que_ya_verifico_shazam_no_se_paga(client, m, audd, tema, monkeypatch):
    audio, fp = tema
    monkeypatch.setattr(m.db, "identidad_verificada_de", lambda f: {
        "artist": "Len Faki", "title": "BX 3", "exacta": True, "isrc": None})
    d = _identificar(client, audio).json()
    assert (d["status"], d["artist"]) == ("found", "Len Faki")
    assert audd.veces == 0


def test_tiene_el_cupo_de_limpiar_y_se_dice(client, m, audd, tema, monkeypatch):
    """Es la misma acción que «Limpiar metadata», y la tarjeta de Pro enseña
    un solo cupo para las dos."""
    audio, _ = tema
    aparato = f"movil-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(m._pro, "decide_el_servidor", lambda: True)
    monkeypatch.setattr(m, "LIMPIAR_AUDD_DIA", 2)
    for _ in range(2):
        assert _identificar(client, audio, **{"X-Device-Id": aparato}
                            ).status_code == 200
    r = _identificar(client, audio, **{"X-Device-Id": aparato})
    assert r.status_code == 429
    assert r.json()["detail"]["code"] == "CUPO_DE_IDENTIFICAR"
    assert r.json()["detail"]["cupo_de_limpiar"] == {
        "usadas": 2, "cupo": 2, "pro": False}
    assert audd.veces == 2


def test_lo_que_no_es_audio_es_un_400(client, m, audd, tema, monkeypatch):
    audio, _ = tema
    assert _identificar(client, audio, "nota.txt").status_code == 400
    monkeypatch.setattr(m, "MAX_UPLOAD_BYTES", 1500)
    assert _identificar(client, audio).status_code == 400
    assert audd.veces == 0


def test_un_fallo_nuestro_no_cuenta_sus_tripas(client, m, audd, tema, monkeypatch):
    audio, _ = tema
    apuntados = []
    monkeypatch.setattr(m.db, "log_analysis_error",
                        lambda **k: apuntados.append(k))

    def revienta(*a, **k):
        raise RuntimeError("/data/analysis.db no abre")
    monkeypatch.setattr(m, "_identidad_y_genero", revienta)
    r = _identificar(client, audio)
    assert r.status_code == 500 and "/data" not in r.text
    assert [a["endpoint"] for a in apuntados] == ["/identify"]

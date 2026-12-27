"""/analyze de principio a fin, con un fichero de verdad (2026-12-27).

Hasta ese día «Reanalizar» BORRABA la fila del tema antes de analizarlo: si el
análisis fallaba, un tema que tenían todos se quedaba sin BPM ni tonalidad en
la memoria colectiva, y encima se guardaba el fallo en su lugar. Y casi todo lo
que /analyze promete (curar la huella, sellar la plataforma, no tocar lo de
otro) se comprobaba leyendo el código fuente, no subiendo un tema.

    pytest -q test_analyze_de_principio_a_fin.py
"""

import glob
import hashlib
import io
import json
import os
import tempfile
import uuid

import pytest


def _wav(freq, secs=6.0, sr=22050):
    import numpy as np
    import soundfile as sf

    t = np.arange(int(sr * secs)) / sr
    y = (0.5 * np.sin(2 * np.pi * freq * t)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture()
def m(monkeypatch):
    import main

    for bandera in ("GENRE_DETECTOR_ENABLED", "ARTWORK_ENABLED",
                    "AUDD_AUTO_ENABLED"):
        monkeypatch.setattr(main, bandera, False)
    return main


@pytest.fixture()
def client(m):
    from fastapi.testclient import TestClient

    return TestClient(m.app)


@pytest.fixture()
def tema():
    """Un audio distinto en cada test, con su huella."""
    audio = _wav(300 + uuid.uuid4().int % 4000)
    return audio, hashlib.md5(audio).hexdigest()


class _Dsp:
    """Un `analyze_audio` de mentira que cuenta las veces."""

    def __init__(self, m, error=None, **campos):
        self.m, self.error, self.veces = m, error, 0
        self.campos = {"bpm": 128.0, "duration": 200.0, "key": "Am",
                       "camelot": "8A", "artist": "Uno", "title": "Dos",
                       "bpm_source": "analysis", "key_source": "analysis",
                       **campos}

    def __call__(self, *a, **k):
        self.veces += 1
        if self.error:
            raise self.error
        return self.m.AnalysisResult(**self.campos)


def _subir(client, audio, nombre="tema.wav", params=None, **cabeceras):
    r = client.post("/analyze", files={"file": (nombre, audio, "audio/wav")},
                    params=params or {}, headers=cabeceras)
    assert r.status_code == 200, r.text
    return r.json()


def _huella_acustica(monkeypatch, valor):
    """`compute_raw_chromaprint` de mentira: devuelve `valor` y cuenta."""
    import acoustic_fingerprint
    llamadas = []

    def calcula(ruta, etiqueta=None):
        llamadas.append(ruta)
        return valor

    monkeypatch.setattr(acoustic_fingerprint, "compute_raw_chromaprint", calcula)
    return llamadas


_CRUDA = [((i * 2654435761) & 0xFFFFFFFF) for i in range(300)]


# ── Lo ya analizado ──────────────────────────────────────────────────────────

def test_el_mismo_audio_con_otro_nombre_no_se_analiza_otra_vez(
        client, m, monkeypatch, tema):
    audio, fp = tema
    dsp = _Dsp(m)
    monkeypatch.setattr(m, "analyze_audio", dsp)
    _huella_acustica(monkeypatch, None)
    assert _subir(client, audio, "uno.wav")["bpm"] == 128.0
    otra = _subir(client, audio, "dos.wav")
    assert (otra["bpm"], otra["key"], otra["fingerprint"]) == (128.0, "Am", fp)
    assert dsp.veces == 1


def test_un_tema_sin_huella_acustica_se_cura_al_volver_a_subirlo(
        client, m, monkeypatch, tema):
    """El audio de un tema legado solo vuelve a estar a mano aquí."""
    audio, fp = tema
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m))
    _huella_acustica(monkeypatch, None)
    _subir(client, audio)
    assert not m.db.get_track_by_fingerprint(fp)["chromaprint"]
    analizado = m.db.get_track_by_fingerprint(fp)["analyzed_at"]

    llamadas = _huella_acustica(monkeypatch, _CRUDA)
    _subir(client, audio)
    fila = m.db.get_track_by_fingerprint(fp)
    assert fila["chromaprint"] and fila["acoustic_id"]
    assert fila["analyzed_at"] == analizado, "curar no es analizar"
    # Y ya con ella, no se paga otra vez fpcalc (~2 s) en cada subida.
    antes = len(llamadas)
    _subir(client, audio)
    assert len(llamadas) == antes


def test_un_fallo_al_curar_no_rompe_la_respuesta(client, m, monkeypatch, tema):
    audio, _ = tema
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m))
    _huella_acustica(monkeypatch, None)
    _subir(client, audio)

    def revienta(*a, **k):
        raise OSError("disco lleno")
    monkeypatch.setattr(m, "_attach_acoustic", revienta)
    assert _subir(client, audio)["bpm"] == 128.0


def test_una_fila_rota_se_analiza_de_nuevo_y_queda_curada(
        client, m, monkeypatch, tema):
    audio, fp = tema
    dsp = _Dsp(m)
    monkeypatch.setattr(m, "analyze_audio", dsp)
    _huella_acustica(monkeypatch, None)
    _subir(client, audio)
    conn = m.db._open_conn()
    conn.execute("UPDATE tracks SET analysis_json = '{}' WHERE id = ?", (fp,))
    conn.commit()
    conn.close()
    assert _subir(client, audio)["key"] == "Am"
    assert dsp.veces == 2
    assert json.loads(m.db.get_track_by_fingerprint(fp)["analysis_json"])["bpm"] == 128.0


def test_el_preview_que_falta_se_hace_con_el_fichero_delante(
        client, m, monkeypatch, tema):
    audio, fp = tema
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m, duration=6.0))
    _huella_acustica(monkeypatch, None)
    ruta = os.path.join(m.PREVIEWS_DIR, f"{fp}.mp3")
    assert _subir(client, audio)["preview_url"].endswith(fp)
    assert os.path.exists(ruta)
    os.unlink(ruta)
    assert _subir(client, audio)["preview_url"].endswith(fp)
    assert os.path.exists(ruta)
    assert not glob.glob(ruta + ".*"), "sin temporales a medias"


def test_un_preview_a_medias_no_se_queda_para_siempre(m, monkeypatch, tmp_path):
    """ffmpeg cortado: el fichero definitivo no llega a existir."""
    fp = uuid.uuid4().hex

    def corta(cmd, **k):
        with open(cmd[-1], "wb") as f:
            f.write(b"ID3" + b"x" * 40)
        raise m.subprocess.TimeoutExpired(cmd, 15)
    monkeypatch.setattr(m.subprocess, "run", corta)
    assert m.generate_preview_snippet("x.wav", fp, 30.0, 200.0) is None
    assert not glob.glob(os.path.join(m.PREVIEWS_DIR, f"{fp}*"))


# ── Reanalizar ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("params", [{"force": "true"}, {"force_audd": "true"}])
def test_un_reanalisis_que_falla_no_se_lleva_el_que_habia(
        client, m, monkeypatch, tema, params):
    audio, fp = tema
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m))
    _huella_acustica(monkeypatch, _CRUDA)
    _subir(client, audio)

    monkeypatch.setattr(m, "analyze_audio", _Dsp(m, error=RuntimeError("un bug")))
    r = _subir(client, audio, params=params)
    assert (r["bpm"], r["fallo"]) == (0, "error"), "la app tiene que saberlo"
    fila = m.db.get_track_by_fingerprint(fp)
    assert (fila["bpm"], fila["key"]) == (128.0, "Am")
    assert fila["chromaprint"], "y sigue en su grupo"
    # A quien lo suba después no le llega el fallo.
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m, error=RuntimeError("no")))
    assert _subir(client, audio)["bpm"] == 128.0


def test_reanalizar_sustituye_y_no_pierde_lo_que_no_se_vuelve_a_calcular(
        client, m, monkeypatch, tema):
    audio, fp = tema
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m, isrc="ESA012600001"))
    _huella_acustica(monkeypatch, _CRUDA)
    _subir(client, audio)
    grupo = m.db.get_track_by_fingerprint(fp)["acoustic_id"]
    assert grupo

    # Esta vez fpcalc no puede y AudD no se llama.
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m, bpm=140.0))
    _huella_acustica(monkeypatch, None)
    r = _subir(client, audio, params={"force": "true"})
    fila = m.db.get_track_by_fingerprint(fp)
    assert r["bpm"] == fila["bpm"] == 140.0
    assert r["isrc"] == fila["isrc"] == "ESA012600001"
    assert fila["acoustic_id"] == grupo


def test_una_fila_antigua_con_otro_id_se_sustituye(client, m, monkeypatch, tema):
    audio, fp = tema
    viejo = f"viejo-{uuid.uuid4().hex[:8]}"
    m.db.save_track({"id": viejo, "fingerprint": fp, "filename": "v.mp3",
                     "duration": 200.0, "bpm": 120.0, "energy_dj": 5,
                     "genre": "Techno", "track_type": "peak"})
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m))
    _huella_acustica(monkeypatch, None)
    _subir(client, audio, params={"force": "true"})
    assert m.db.get_track_by_id(viejo) is None
    assert m.db.get_track_by_fingerprint(fp)["bpm"] == 128.0


# ── Lo que se sella, y lo que se borra ───────────────────────────────────────

@pytest.mark.parametrize("error", [None, RuntimeError("un bug")])
def test_la_plataforma_se_sella_tambien_en_un_fallo(
        client, m, monkeypatch, tema, error):
    audio, fp = tema
    monkeypatch.setattr(m, "analyze_audio", _Dsp(m, error=error))
    _huella_acustica(monkeypatch, None)
    _subir(client, audio, **{"X-Platform": "macos-mas"})
    fila = m.db.get_track_by_fingerprint(fp)
    assert fila["platform"] == "macos-mas"
    # El motor solo se sella en un análisis de verdad (decisión consciente).
    assert (fila["engine_source"] is None) == (error is not None)


@pytest.mark.parametrize("error", [None, RuntimeError("un bug")])
def test_el_temporal_no_se_queda_en_el_disco(client, m, monkeypatch, tema, error):
    audio, _ = tema
    vistos = []
    dsp = _Dsp(m, error=error)

    def analiza(ruta, *a, **k):
        vistos.append(ruta)
        return dsp(ruta)
    monkeypatch.setattr(m, "analyze_audio", analiza)
    _huella_acustica(monkeypatch, None)
    _subir(client, audio)
    assert vistos and vistos[0].startswith(tempfile.gettempdir())
    assert not os.path.exists(vistos[0])


# ── El motor local, con lo que tiene Render ──────────────────────────────────

def test_lo_que_trae_render_no_nace_sin_huella(client, m, monkeypatch, tema):
    """Render manda su análisis pero no el chromaprint (un blob que no viaja)."""
    audio, fp = tema
    dsp = _Dsp(m)
    monkeypatch.setattr(m, "analyze_audio", dsp)
    monkeypatch.setattr(m, "IS_LOCAL_ENGINE", True)
    monkeypatch.setattr(m, "_mejorar_con_la_comunidad", lambda *a, **k: None)
    monkeypatch.setattr(m, "_fetch_render_cache", lambda f: {
        **dsp.campos, "bpm": 126.0, "energy_dj": 6, "genre": "House",
        "track_type": "peak", "fingerprint": f})
    _huella_acustica(monkeypatch, _CRUDA)
    assert _subir(client, audio)["bpm"] == 126.0
    fila = m.db.get_track_by_fingerprint(fp)
    assert fila["bpm"] == 126.0 and fila["chromaprint"]
    assert dsp.veces == 0

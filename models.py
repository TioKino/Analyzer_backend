# ==========================================================================
# MODULO MUERTO Y DIVERGENTE (auditoria 2026-08-09). Solo lo importa
# test_full_audit.py. Su `AnalysisResult` es una copia ANTIGUA del real
# (main.py:821): declara 19 campos como obligatorios que en produccion llevan
# default, y le faltan track_type_confidence y track_type_alternatives. O sea:
# el mayor fichero de tests valida un modelo que produccion no usa.
# Al borrarlo hay que apuntar test_full_audit.py a `main.AnalysisResult`.
# ==========================================================================

"""
Pydantic models and key mappings for DJ Analyzer Pro API.
"""
from typing import Dict, List, Optional
from pydantic import BaseModel


class AnalysisResult(BaseModel):
    model_config = {"extra": "ignore"}

    title: Optional[str] = None
    artist: Optional[str] = None
    album: Optional[str] = None
    label: Optional[str] = None
    year: Optional[str] = None
    isrc: Optional[str] = None
    duration: float
    bpm: float
    bpm_confidence: float
    bpm_source: str = "analysis"
    key: Optional[str] = None
    camelot: Optional[str] = None
    key_confidence: float
    key_source: str = "analysis"
    # El croma medio del tema (12 números que suman 1, de Do a Si): lo que la
    # tonalidad mira. Se guarda para medir otros perfiles contra lo importado
    # sin volver a tener el audio (`tonalidad.py`, #4 de PENDING, 2026-10-07).
    croma: Optional[List[float]] = None
    # Cómo se sacó la tonalidad y su croma (`tonalidad.METODO`, 'log+braw' desde
    # el 2026-11-10; vacío = el croma lineal con Krumhansl de antes). La sombra
    # y la puesta al día no pueden mezclar los dos cromas: son otra medida.
    tonalidad_metodo: Optional[str] = None
    energy_raw: float
    energy_normalized: float
    energy_dj: int
    groove_score: float
    swing_factor: float
    has_intro: bool
    has_buildup: bool
    has_drop: bool
    has_breakdown: bool
    has_outro: bool
    structure_sections: List[Dict]
    track_type: str
    track_type_source: str = "waveform"
    genre: str = "unknown"
    subgenre: Optional[str] = None
    genre_source: str = "spectral_analysis"
    has_vocals: bool
    has_heavy_bass: bool
    has_pads: bool
    percussion_density: float
    mix_energy_start: float
    mix_energy_end: float
    drop_timestamp: float
    cue_points: List[Dict] = []
    first_beat: float = 0.0
    beat_interval: float = 0.5
    # De qué programa de DJ es `first_beat` cuando no es nuestro (lo trajo el
    # XML de alguien, ver `lo_importado_de`). None = lo midió el análisis.
    grid_source: Optional[str] = None
    artwork_embedded: bool = False
    artwork_url: Optional[str] = None
    preview_url: Optional[str] = None
    fingerprint: Optional[str] = None
    # Por qué falló, solo en el relleno de un análisis fallido
    # (`analisis_fallido`): 'ilegible' o 'error'.
    fallo: Optional[str] = None


class CorrectionRequest(BaseModel):
    track_id: str
    field: str
    old_value: str
    new_value: str
    fingerprint: Optional[str] = None


KEY_TO_CAMELOT = {
    'C': '8B', 'C#': '3B', 'D': '10B', 'D#': '5B',
    'E': '12B', 'F': '7B', 'F#': '2B', 'G': '9B',
    'G#': '4B', 'A': '11B', 'A#': '6B', 'B': '1B',
    'Cm': '5A', 'C#m': '12A', 'Dm': '7A', 'D#m': '2A',
    'Em': '9A', 'Fm': '4A', 'F#m': '11A', 'Gm': '6A',
    'G#m': '1A', 'Am': '8A', 'A#m': '3A', 'Bm': '10A'
}


def get_camelot(key: str) -> str:
    """Convierte key musical a notacion Camelot"""
    return KEY_TO_CAMELOT.get(key, '?')

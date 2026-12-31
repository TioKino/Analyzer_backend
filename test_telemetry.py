"""Tests para los helpers de telemetria nuevos (Fase C admin panel):
get_fingerprint_stats y count_client_errors_by_context.

Aislados en BD temporal para no contaminar analysis.db real.
"""

import os
import tempfile

import pytest

from database import AnalysisDB


@pytest.fixture
def db():
    """BD temporal por test. tmp_path -> AnalysisDB."""
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    try:
        yield AnalysisDB(db_path=path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _insert_track(db: AnalysisDB, *, track_id: str, fingerprint=None):
    """Insert minimo en la tabla tracks (solo lo que get_fingerprint_stats lee)."""
    conn = db._open_conn()
    try:
        conn.execute(
            'INSERT INTO tracks (id, filename, fingerprint) VALUES (?, ?, ?)',
            (track_id, f'{track_id}.mp3', fingerprint),
        )
        conn.commit()
    finally:
        conn.close()


class TestClientErrorsByContext:
    """count_client_errors_by_context: counts por context en ventana
    reciente. Separa errores 'client:*' de 'unhandled:*' bajo la clave
    especial '_unhandled'."""

    def test_empty_db_returns_empty(self, db):
        assert db.count_client_errors_by_context(since_hours=24) == {}

    def test_counts_by_client_context(self, db):
        db.log_analysis_error(
            device_id='dev1', filename=None, fingerprint=None,
            error_class='ChromaprintError', error_msg='fpcalc not found',
            endpoint='client:chromaprint',
        )
        db.log_analysis_error(
            device_id='dev1', filename=None, fingerprint=None,
            error_class='ChromaprintError', error_msg='other',
            endpoint='client:chromaprint',
        )
        db.log_analysis_error(
            device_id='dev2', filename=None, fingerprint=None,
            error_class='SocketException', error_msg='timeout',
            endpoint='client:sync',
        )
        counts = db.count_client_errors_by_context(since_hours=24)
        assert counts.get('chromaprint') == 2
        assert counts.get('sync') == 1

    def test_unhandled_aggregated_under_special_key(self, db):
        db.log_analysis_error(
            device_id=None, filename=None, fingerprint=None,
            error_class='KeyError', error_msg='boom',
            endpoint='unhandled:/sync/push',
        )
        db.log_analysis_error(
            device_id=None, filename=None, fingerprint=None,
            error_class='ValueError', error_msg='boom2',
            endpoint='unhandled:/analyze',
        )
        counts = db.count_client_errors_by_context(since_hours=24)
        assert counts.get('_unhandled') == 2

    def test_ignores_non_client_endpoints(self, db):
        # Errores legacy de /analyze sin prefijo deben quedar fuera del
        # contador de "cliente / no manejados".
        db.log_analysis_error(
            device_id=None, filename=None, fingerprint=None,
            error_class='LibsndfileError', error_msg='',
            endpoint='/analyze',
        )
        assert db.count_client_errors_by_context(since_hours=24) == {}


def _insert_track_with_analysis(db: AnalysisDB, *, track_id: str, sources):
    """Inserta un track con analysis_json conteniendo los sources dados.
    sources es dict {bpm_source, key_source, genre_source, track_type_source}.
    """
    import json as _json
    payload = _json.dumps(sources)
    conn = db._open_conn()
    try:
        conn.execute(
            'INSERT INTO tracks (id, filename, analysis_json) VALUES (?, ?, ?)',
            (track_id, f'{track_id}.mp3', payload),
        )
        conn.commit()
    finally:
        conn.close()

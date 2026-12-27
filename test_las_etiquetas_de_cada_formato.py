"""Las etiquetas se leen en TODOS los formatos que se aceptan.

Hasta el 2026-12-27 solo en MP3, FLAC y M4A: el AIFF o el WAV de una tienda, con
su ID3 dentro, entraba con el nombre del fichero y la tonalidad del DSP.
"""
import subprocess
import xml.dom.minidom

import pytest

from audio_helpers import ffmpeg_bin
from config import SUPPORTED_FORMATS
from etiquetas import extract_id3_metadata


def _suena(ruta, *mas):
    subprocess.run([ffmpeg_bin(), '-y', '-loglevel', 'error', '-f', 'lavfi',
                    '-i', 'sine=frequency=440:duration=1', *mas, str(ruta)],
                   check=True, timeout=60)
    return str(ruta)


def _poner(ruta, datos):
    """Las etiquetas como las escribe un programa de verdad en ese formato."""
    from mutagen import File, id3
    from mutagen.mp4 import MP4FreeForm
    ext = ruta.rsplit('.', 1)[1]
    if ext in ('mp3', 'aac', 'wav', 'aiff', 'aif'):
        if ext in ('mp3', 'aac'):
            t = id3.ID3()
        else:
            audio = File(ruta)
            if audio.tags is None:
                audio.add_tags()
            t = audio.tags
        for marco, campo in (('TPE1', 'artist'), ('TIT2', 'title'),
                             ('TPUB', 'label'), ('TCON', 'genre'),
                             ('TDRC', 'year'), ('TBPM', 'bpm'),
                             ('TSRC', 'isrc')):
            t.add(getattr(id3, marco)(encoding=3, text=datos[campo]))
        t.add(id3.TXXX(encoding=3, desc='initialkey', text=datos['key']))
        t.save(ruta)
        return
    audio = File(ruta)
    if ext in ('m4a', 'mp4'):
        audio['\xa9ART'], audio['\xa9nam'] = datos['artist'], datos['title']
        audio['\xa9gen'], audio['\xa9day'] = datos['genre'], datos['year']
        audio['tmpo'] = [int(datos['bpm'][0].split('.')[0])]
        for nombre, campo in (('Label', 'label'), ('ISRC', 'isrc'),
                              ('initialkey', 'key')):
            audio['----:com.apple.iTunes:' + nombre] = [
                MP4FreeForm(v.encode()) for v in datos[campo]]
    elif ext == 'wma':
        for nombre, campo in (('Author', 'artist'), ('Title', 'title'),
                              ('WM/Publisher', 'label'), ('WM/Genre', 'genre'),
                              ('WM/Year', 'year'), ('WM/InitialKey', 'key'),
                              ('WM/BeatsPerMinute', 'bpm'),
                              ('WM/ISRC', 'isrc')):
            audio[nombre] = datos[campo]
    else:
        for nombre, campo in (('artist', 'artist'), ('title', 'title'),
                              ('LABEL', 'label'), ('genre', 'genre'),
                              ('date', 'year'), ('BPM', 'bpm'),
                              ('INITIALKEY', 'key'), ('isrc', 'isrc')):
            audio[nombre] = datos[campo]
    audio.save()


DATOS = {
    'artist': ['Bicep', 'Hammer'], 'title': ['Dahlia'], 'label': ['Aus Music'],
    'genre': ['House', 'Techno'], 'year': ['2017-05-12'], 'bpm': ['126.00'],
    'key': ['Bbm'], 'isrc': ['GB-KPL-17-00012'],
}


@pytest.mark.parametrize('ext', SUPPORTED_FORMATS)
def test_se_leen_en_todos_los_formatos(tmp_path, ext):
    ruta = _suena(tmp_path / f'tema{ext}')
    _poner(ruta, DATOS)
    leido = extract_id3_metadata(ruta)
    assert leido['artist'] == 'Bicep, Hammer'
    assert (leido['title'], leido['label']) == ('Dahlia', 'Aus Music')
    assert (leido['genre'], leido['year']) == ('House', '2017')
    assert (leido['bpm'], leido['key']) == (126.0, 'Bbm')
    assert leido['isrc'] == 'GBKPL1700012'


def test_varios_valores_no_dejan_un_nul_que_rompa_el_xml(tmp_path):
    """mutagen los da con un NUL en medio, y un XML con un NUL no se abre: un
    solo tema así dejaba sin entrar en Rekordbox el export entero."""
    ruta = _suena(tmp_path / 'tema.mp3')
    _poner(ruta, {**DATOS, 'title': ['Dahlia\x0b(Original\tMix)']})
    leido = extract_id3_metadata(ruta)
    assert leido['title'] == 'Dahlia (Original Mix)'
    xml.dom.minidom.parseString(
        f'<T a="{leido["artist"]}" b="{leido["title"]}" g="{leido["genre"]}"/>')


def test_el_list_info_de_un_wav(tmp_path):
    ruta = _suena(tmp_path / 'tema.wav', '-metadata', 'artist=Señor Coconut',
                  '-metadata', 'title=Smoke', '-metadata', 'genre=Latin')
    leido = extract_id3_metadata(ruta)
    assert (leido['artist'], leido['title'], leido['genre']) == (
        'Señor Coconut', 'Smoke', 'Latin')


def test_una_etiqueta_rota_no_se_lleva_las_demas(tmp_path):
    """Un «128 BPM» en el BPM de un FLAC tiraba la tonalidad y el ISRC."""
    ruta = _suena(tmp_path / 'tema.flac')
    for escrito, vale in (('128,5 BPM', 128.5), ('rápido', None)):
        _poner(ruta, {**DATOS, 'bpm': [escrito]})
        leido = extract_id3_metadata(ruta)
        assert leido['bpm'] == vale
        assert (leido['key'], leido['isrc']) == ('Bbm', 'GBKPL1700012')


def test_sin_etiquetas_todo_a_none(tmp_path):
    for ext in ('.wav', '.aiff', '.aac', '.ogg'):
        leido = extract_id3_metadata(
            _suena(tmp_path / f'nada{ext}', '-map_metadata', '-1'))
        assert set(leido.values()) == {None}, ext

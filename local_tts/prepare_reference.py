"""Create an original Korean formant reference, not a recording of a person.

Read-only MSI database extraction: does NOT invoke/install an MSI, register SAPI,
change system PATH, or use MBROLA/human speech recordings. Downloads ~12.8 MB.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
import wave

ROOT = Path(__file__).resolve().parent
URL = 'https://github.com/espeak-ng/espeak-ng/releases/download/1.52.0/espeak-ng.msi'
TEXT = '오늘은 조용한 방에서 책을 읽고 음악을 들었어.'
SOURCES = [
    'https://github.com/espeak-ng/espeak-ng/tree/1.52.0',
    'https://github.com/espeak-ng/espeak-ng/blob/1.52.0/COPYING',
    'https://www.gnu.org/licenses/gpl-faq.html#GPLOutput',
]


def synthesize_library(engine, text, audio_file):
    """Use the documented synchronous DLL API, not the crashing Windows CLI."""
    library = C.CDLL(str(engine / 'libespeak-ng.dll'))
    library.espeak_Info.argtypes = [C.POINTER(C.c_char_p)]
    library.espeak_Info.restype = C.c_char_p
    library.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
    library.espeak_Initialize.restype = C.c_int
    library.espeak_SetVoiceByName.argtypes = [C.c_char_p]
    library.espeak_SetParameter.argtypes = [C.c_int, C.c_int, C.c_int]
    callback_type = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)
    library.espeak_SetSynthCallback.argtypes = [callback_type]
    library.espeak_SetSynthCallback.restype = None
    library.espeak_Synth.argtypes = [C.c_void_p, C.c_size_t, C.c_uint, C.c_int,
                                    C.c_uint, C.c_uint, C.POINTER(C.c_uint), C.c_void_p]
    chunks = []

    @callback_type
    def receive(samples, count, events):
        if samples and count:
            chunks.append(C.string_at(samples, count * 2))
        return 0

    previous = Path.cwd()
    try:
        os.chdir(engine)
        sample_rate = library.espeak_Initialize(2, 0, b'.', 0)  # synchronous, local data
        if sample_rate <= 0:
            raise RuntimeError('eSpeak synchronous initialization failed')
        data_path = C.c_char_p()
        version = library.espeak_Info(C.byref(data_path)).decode('ascii')
        if library.espeak_SetVoiceByName(b'ko'):
            raise RuntimeError('Korean formant voice unavailable')
        library.espeak_SetParameter(1, 155, 0)  # espeakRATE
        library.espeak_SetSynthCallback(receive)
        buffer = C.create_string_buffer(text.encode('utf-8'))
        if library.espeak_Synth(buffer, len(buffer), 0, 1, 0, 1, None, None):
            raise RuntimeError('Formant synthesis failed')
        library.espeak_Synchronize()
        if not chunks:
            raise RuntimeError('No synthesized reference samples')
        with wave.open(str(audio_file), 'wb') as file:
            file.setparams((1, 2, sample_rate, 0, 'NONE', 'not compressed'))
            file.writeframes(b''.join(chunks))
        return version
    finally:
        library.espeak_Terminate()
        os.chdir(previous)


def extract_msi(package, destination):
    """Extract cabinet streams and file layout via msi.dll's read-only API."""
    msi = C.WinDLL('msi')
    msi.MsiOpenDatabaseW.argtypes = [C.c_wchar_p, C.c_void_p, C.POINTER(C.c_uint)]
    msi.MsiDatabaseOpenViewW.argtypes = [C.c_uint, C.c_wchar_p, C.POINTER(C.c_uint)]
    msi.MsiViewExecute.argtypes = [C.c_uint, C.c_uint]
    msi.MsiViewFetch.argtypes = [C.c_uint, C.POINTER(C.c_uint)]
    msi.MsiRecordGetStringW.argtypes = [C.c_uint, C.c_uint, C.c_wchar_p, C.POINTER(C.c_uint)]
    msi.MsiRecordReadStream.argtypes = [C.c_uint, C.c_uint, C.c_void_p, C.POINTER(C.c_uint)]
    database = C.c_uint()
    if msi.MsiOpenDatabaseW(str(package), None, C.byref(database)):
        raise RuntimeError('Cannot open read-only MSI database')

    def string(record, field):
        buffer, length = C.create_unicode_buffer(4096), C.c_uint(4096)
        if msi.MsiRecordGetStringW(record, field, buffer, C.byref(length)):
            raise RuntimeError('MSI string read failed')
        return buffer.value

    def rows(sql, fields):
        view = C.c_uint()
        if msi.MsiDatabaseOpenViewW(database, sql, C.byref(view)) or msi.MsiViewExecute(view, 0):
            raise RuntimeError('MSI query failed')
        try:
            while True:
                record = C.c_uint()
                status = msi.MsiViewFetch(view, C.byref(record))
                if status == 259:
                    break
                if status:
                    raise RuntimeError(f'MSI fetch error {status}')
                try:
                    yield record.value, [string(record, i) for i in range(1, fields + 1)]
                finally:
                    msi.MsiCloseHandle(record)
        finally:
            msi.MsiCloseHandle(view)

    flat = destination / '_cab_files'
    flat.mkdir(parents=True, exist_ok=True)
    try:
        for record, names in rows('SELECT `Name`, `Data` FROM `_Streams`', 1):
            if not names[0].lower().endswith('.cab'):
                continue
            cabinet = destination / Path(names[0]).name
            with cabinet.open('wb') as file:
                while True:
                    buffer, length = C.create_string_buffer(65536), C.c_uint(65536)
                    status = msi.MsiRecordReadStream(record, 2, buffer, C.byref(length))
                    if status:
                        raise RuntimeError(f'MSI stream error {status}')
                    if not length.value:
                        break
                    file.write(buffer.raw[:length.value])
            subprocess.run(['expand.exe', str(cabinet), '-F:*', str(flat)], check=True,
                           capture_output=True)
        directories = {v[0]: (v[1], v[2]) for _, v in rows(
            'SELECT `Directory`, `Directory_Parent`, `DefaultDir` FROM `Directory`', 3)}
        components = {v[0]: v[1] for _, v in rows(
            'SELECT `Component`, `Directory_` FROM `Component`', 2)}

        def folder(key):
            parent, name = directories[key]
            if not parent:
                return destination
            name = name.split(':')[0].split('|')[-1]
            result = folder(parent) / ('' if name == '.' else name)
            if not result.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError('Unsafe MSI directory')
            return result

        for _, values in rows('SELECT `File`, `Component_`, `FileName` FROM `File`', 3):
            key, component, name = values
            target = folder(components[component]) / name.split('|')[-1]
            if not target.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError('Unsafe MSI file')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(flat / key, target)
    finally:
        msi.MsiCloseHandle(database)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create', action='store_true', help='Explicit download/extraction/synthesis opt-in')
    args = parser.parse_args()
    if not args.create:
        parser.print_help()
        return
    if os.name != 'nt':
        raise RuntimeError('This portable extraction is Windows-only')
    tools, references = ROOT / 'tools' / 'espeak-ng-1.52.0', ROOT / 'references'
    tools.mkdir(parents=True, exist_ok=True)
    references.mkdir(parents=True, exist_ok=True)
    package = tools / 'espeak-ng.msi'
    if not package.exists():
        urllib.request.urlretrieve(URL, package)
    if package.stat().st_size != 12765862:
        raise RuntimeError('Unexpected official MSI size')
    executable = next(tools.glob('**/espeak-ng.exe'), None)
    if executable is None:
        extract_msi(package, tools / 'payload')
        executable = next(tools.glob('**/espeak-ng.exe'))
    text_file, audio_file = references / 'synthetic_ko.txt', references / 'synthetic_ko.wav'
    text_file.write_text(TEXT, encoding='utf-8')
    version = synthesize_library(executable.parent, TEXT, audio_file)
    with wave.open(str(audio_file), 'rb') as file:
        info = {'sample_rate': file.getframerate(), 'channels': file.getnchannels(),
                'frames': file.getnframes(), 'duration_s': file.getnframes() / file.getframerate()}
    record = {
        'reference_id': 'synthetic-espeak-ko-001', 'kind': 'synthetic_formant',
        'audio': audio_file.name, 'transcript': TEXT,
        'sha256': hashlib.sha256(audio_file.read_bytes()).hexdigest(),
        'source': URL, 'engine': version, 'engine_api': 'synchronous DLL, Korean built-in formant voice',
        'engine_msi_sha256': hashlib.sha256(package.read_bytes()).hexdigest(),
        'license': 'eSpeak NG GPL-3.0-or-later; locally synthesized original input text',
        'permission_verified': True, 'voice_cloning_allowed': True,
        'permission_basis': 'GPLv3 section 2 permits unrestricted running. Original project-authored text '
                            'is rendered through built-in formant synthesis, not human recordings or MBROLA. '
                            'Output is locally created synthetic test data for resynthesis; no human voice '
                            'identity or third-party sample is being cloned. See GPL output FAQ. '
                            'This is not a general permission for third-party voices.',
        'permission_sources': SOURCES, 'review_date': '2026-12-05',
        'publication_approved': False, 'human_voice': False,
        'quality_limitation': 'Robotic formant voice; pipeline test only, not natural-person cloning quality.',
        'audio_info': info,
    }
    manifest = references / 'synthetic_ko.json'
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'manifest': str(manifest), **info}, ensure_ascii=True))


if __name__ == '__main__':
    main()

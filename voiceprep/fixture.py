"""Owned-text formant conversation; never reads personal voice data."""
import ctypes as C
import json
from pathlib import Path
import os
import uuid
import wave

from .common import ROOT, PROJECT, quiet, write_json, require, digest

TEXTS = [
    ('A', '안녕, 오늘은 집에서 책을 읽고 음악을 들었어.'),
    ('B', '정말? 나는 오늘 친구와 공원에서 산책을 했어.'),
    ('A', '내일은 날씨가 좋으면 같이 밖에 나가서 걸어 보자.'),
    ('B', '좋아, 점심을 먹고 천천히 만나면 좋을 것 같아.'),
    ('A', '요즘 새로운 한국어 음성 실험을 준비하고 있어.'),
    ('B', '재미있겠다. 준비한 실험이 잘 되면 정말 좋겠어.')]


def formant(engine, text, voice, pitch):
    import numpy as np
    dll = C.CDLL(str(engine / 'libespeak-ng.dll'))
    dll.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
    dll.espeak_Initialize.restype = C.c_int
    dll.espeak_SetVoiceByName.argtypes = [C.c_char_p]
    dll.espeak_SetParameter.argtypes = [C.c_int, C.c_int, C.c_int]
    callback = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)
    dll.espeak_SetSynthCallback.argtypes = [callback]
    dll.espeak_Synth.argtypes = [C.c_void_p, C.c_size_t, C.c_uint, C.c_int,
        C.c_uint, C.c_uint, C.POINTER(C.c_uint), C.c_void_p]
    chunks = []
    @callback
    def collect(samples, count, events):
        if samples and count:
            chunks.append(C.string_at(samples, count * 2))
        return 0
    previous = Path.cwd()
    try:
        os.chdir(engine)
        rate = dll.espeak_Initialize(2, 0, b'.', 0)
        require(rate > 0 and dll.espeak_SetVoiceByName(voice.encode()) == 0, 'FORMANT_UNAVAILABLE')
        dll.espeak_SetParameter(1, 150, 0)
        dll.espeak_SetParameter(3, pitch, 0)
        dll.espeak_SetSynthCallback(collect)
        buffer = C.create_string_buffer(text.encode('utf-8'))
        require(dll.espeak_Synth(buffer, len(buffer), 0, 1, 0, 1, None, None) == 0, 'FORMANT_FAILED')
        dll.espeak_Synchronize()
        return np.frombuffer(b''.join(chunks), dtype='<i2').astype('float32') / 32768, rate
    finally:
        dll.espeak_Terminate()
        os.chdir(previous)


def create_fixture():
    import numpy as np
    import soundfile as sf
    from .audio import run_tool
    folder = ROOT / 'outputs' / 'fixtures' / uuid.uuid4().hex
    raw = folder / 'raw' / 'calls'
    raw.mkdir(parents=True)
    engine = next((PROJECT / 'local_tts' / 'tools' / 'espeak-ng-1.52.0').glob('**/libespeak-ng.dll')).parent
    with quiet():
        clips = []
        timeline = []
        cursor = 0
        for speaker, text in TEXTS:
            audio, rate = formant(engine, text, 'ko+m3' if speaker == 'A' else 'ko+f3',
                                  28 if speaker == 'A' else 78)
            timeline.append({'speaker': speaker, 'start': cursor / rate,
                'end': (cursor + len(audio)) / rate, 'text': text})
            stereo = np.zeros((len(audio), 2), dtype='float32')
            stereo[:, 0 if speaker == 'A' else 1] = audio * 0.7
            clips += [stereo, np.zeros((int(rate * 0.8), 2), dtype='float32')]
            cursor += len(audio) + int(rate * 0.8)
        # One explicit overlapping turn to test regular-diarization overlap rejection.
        first, _ = formant(engine, TEXTS[0][1], 'ko+m3', 28)
        second, _ = formant(engine, TEXTS[1][1], 'ko+f3', 78)
        overlap = np.zeros((max(len(first), len(second)), 2), dtype='float32')
        overlap[:len(first), 0] = first * 0.7
        overlap[:len(second), 1] = second * 0.7
        timeline += [{'speaker': 'A', 'start': cursor / rate, 'end': (cursor + len(first)) / rate,
                      'text': TEXTS[0][1]},
                     {'speaker': 'B', 'start': cursor / rate, 'end': (cursor + len(second)) / rate,
                      'text': TEXTS[1][1]}]
        clips.append(overlap)
        stereo = np.concatenate(clips)
        sf.write(raw / 'mono.wav', stereo.sum(axis=1), rate, subtype='PCM_16')
        formats = folder / 'formats'
        formats.mkdir()
        sf.write(formats / 'stereo.wav', stereo, rate, subtype='PCM_16')
        ffmpeg = 'C:/ffmpeg/bin/ffmpeg.exe'
        for extension, codec in (('m4a', 'aac'), ('mp3', 'libmp3lame'), ('flac', 'flac')):
            run_tool(ffmpeg, ['-nostdin', '-v', 'quiet', '-n', '-protocol_whitelist', 'file',
                '-i', raw / 'mono.wav', '-map_metadata', '-1', '-c:a', codec, formats / ('test.' + extension)])
    config = json.loads((ROOT / 'config.example.json').read_text(encoding='utf-8'))
    config.update(workspace='.', synthetic_formant_fixture=True)
    for key in config['consent']:
        if isinstance(config['consent'][key], bool):
            config['consent'][key] = key != 'publication_allowed'
    config['consent']['evidence_note'] = 'Owned text, eSpeak NG 1.52 built-in formant synthesis; no human voice; local synthetic integration test only.'
    write_json(folder / 'config.private.json', config)
    write_json(folder / 'synthetic_manifest.json', {'kind': 'synthetic_formant', 'engine': 'eSpeak NG 1.52',
        'sources': ['https://github.com/espeak-ng/espeak-ng/tree/1.52.0',
                    'https://www.gnu.org/licenses/gpl-faq.html#GPLOutput'],
        'permission_basis': config['consent']['evidence_note'], 'timeline': timeline,
        'sha256': digest(raw / 'mono.wav'), 'sample_rate': rate,
        'publication_allowed': False, 'human_voice': False})
    print(json.dumps({'fixture_id': folder.name, 'duration_s': len(stereo) / rate}), flush=True)
    return folder


if __name__ == '__main__':
    create_fixture()

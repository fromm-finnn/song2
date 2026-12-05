"""Local-only bounded media IO and explicitly heuristic quality indicators."""
import json
import io
import math
from pathlib import Path
import subprocess
import sys
from .common import FORMATS, PrepError, require, local_path


def run_tool(executable, args, timeout=300):
    executable = local_path(str(executable), Path.cwd())
    require(executable.name.lower() in {'ffmpeg.exe', 'ffprobe.exe', 'ffplay.exe'}
            and executable.is_file(), 'MEDIA_TOOL_REQUIRED')
    result = subprocess.run([str(executable), *map(str, args)], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
    require(result.returncode == 0, 'MEDIA_OPERATION_FAILED')
    return result.stdout


def probe(path, config):
    require(path.suffix.lower() in FORMATS and path.is_file(), 'AUDIO_FORMAT_INVALID')
    raw = run_tool(config['ffprobe'], ['-v', 'quiet', '-protocol_whitelist', 'file',
        '-format_whitelist', 'wav,mov,mp3,flac',
        '-select_streams', 'a:0', '-show_entries',
        'stream=sample_rate,channels,codec_name:format=duration', '-of', 'json', path], timeout=30)
    value = json.loads(raw)
    stream = value['streams'][0]
    result = {'sample_rate': int(stream['sample_rate']), 'channels': int(stream['channels']),
        'codec': stream['codec_name'], 'duration_s': float(value['format']['duration'])}
    require(0 < result['duration_s'] <= float(config.get('max_call_minutes', 120)) * 60
        and 8000 <= result['sample_rate'] <= 192000 and 1 <= result['channels'] <= 2
        and math.isfinite(result['duration_s']), 'AUDIO_LIMIT_EXCEEDED')
    return result


def play_windows_wav(path):
    """Explicit local WinMM playback, bypassing FFplay/SDL without changing audio.

    Synchronous; never substitute the Windows notification sound on failure.
    A successful API return is not a human listening-quality measurement.
    """
    require(sys.platform == 'win32', 'WINDOWS_PLAYBACK_REQUIRED')
    path = local_path(str(path), Path.cwd())
    require(path.is_file() and path.suffix.lower() == '.wav', 'PLAYBACK_WAV_REQUIRED')
    import soundfile as sf
    header = sf.info(path)
    require(header.format == 'WAV' and header.subtype == 'PCM_16'
            and header.channels in (1, 2) and header.frames > 0, 'PLAYBACK_PCM16_REQUIRED')
    import winsound
    try:
        # Python 3.11: synchronous playback is flag 0 (no SND_ASYNC), and
        # winsound.SND_SYNC is not exported on this supported runtime.
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
    except RuntimeError:
        raise PrepError('WINDOWS_PLAYBACK_FAILED') from None


def decode(path, config, *, start=None, end=None, channel=None, sample_rate=None):
    import numpy as np
    args = ['-nostdin', '-v', 'quiet', '-protocol_whitelist', 'file',
            '-format_whitelist', 'wav,mov,mp3,flac', '-i', path,
            '-map', '0:a:0', '-vn', '-sn', '-dn']
    if start is not None:
        require(math.isfinite(start) and start >= 0, 'TIME_INVALID')
        args += ['-ss', format(start, '.6f')]
    if end is not None:
        require(start is not None and math.isfinite(end) and end > start, 'TIME_INVALID')
        args += ['-t', format(end - start, '.6f')]
    if channel is not None:
        require(type(channel) is int and channel in (0, 1), 'CHANNEL_INVALID')
        args += ['-af', 'pan=mono|c0=c' + str(channel)]
    args += ['-ac', '1']
    if sample_rate is not None:
        args += ['-ar', str(sample_rate)]
    args += ['-map_metadata', '-1', '-f', 'f32le', '-acodec', 'pcm_f32le', 'pipe:1']
    audio = np.frombuffer(run_tool(config['ffmpeg'], args), dtype='<f4').copy()
    require(audio.size and np.isfinite(audio).all(), 'AUDIO_INVALID')
    return audio


def save_wav(path, audio, rate):
    """Write mono normalized FLOAT samples, never unscaled integer PCM counts.

    Only overrange inputs receive one recorded constant gain. No peak-wise clipping,
    per-frame normalization, denoising, concatenation or sample-rate relabeling.
    """
    import numpy as np
    import soundfile as sf
    audio = np.asarray(audio)
    require(audio.ndim == 1 and audio.size > 0 and audio.dtype.kind == 'f'
        and np.isfinite(audio).all(), 'NORMALIZED_FLOAT_AUDIO_REQUIRED')
    require(type(rate) is int and 8000 <= rate <= 192000, 'SAMPLE_RATE_INVALID')
    peak = float(np.max(np.abs(audio.astype('float64'))))
    limit = 32767 / 32768
    gain = min(1.0, limit / peak) if peak else 1.0
    safe_audio = (audio.astype('float64') * gain).astype('float32')
    path = local_path(str(path), Path.cwd())
    require(not path.exists(), 'OUTPUT_EXISTS')
    path.parent.mkdir(parents=True, exist_ok=True)
    path = local_path(str(path), Path.cwd())
    sf.write(path, safe_audio, rate, subtype='PCM_16', format='WAV')
    header = sf.info(path)
    require(header.samplerate == rate and header.channels == 1 and header.frames == len(audio)
        and header.subtype == 'PCM_16', 'WAV_HEADER_INVALID')
    return {'input_peak': peak, 'applied_gain': gain, 'gain_db': 20 * math.log10(gain),
            'sample_rate': rate, 'frames': len(audio), 'subtype': 'PCM_16'}


def analysis_audio(path, config, *, channel=None):
    """Diarization-only waveform. Never used to create a voice reference."""
    return decode(path, config, channel=channel, sample_rate=16000)


def reference_audio(path, config, *, start, end, channel=None, max_rate=None):
    """Decode a contiguous original-media interval with a real float-WAV header.

    Native rate by default; a Qwen reference may explicitly cap rates above 96kHz.
    Return the rate actually decoded rather than guessing the header from metadata.
    """
    import numpy as np
    import soundfile as sf
    require(math.isfinite(start) and math.isfinite(end) and 0 <= start < end
        and end - start <= 31, 'REFERENCE_INTERVAL_INVALID')
    args = ['-nostdin', '-v', 'quiet', '-protocol_whitelist', 'file',
        '-format_whitelist', 'wav,mov,mp3,flac', '-i', path,
        '-map', '0:a:0', '-vn', '-sn', '-dn', '-ss', format(start, '.6f'),
        '-t', format(end - start, '.6f')]
    if channel is not None:
        require(type(channel) is int and channel in (0, 1), 'CHANNEL_INVALID')
        args += ['-af', 'pan=mono|c0=c' + str(channel)]
    args += ['-ac', '1']
    if max_rate is not None:
        require(type(max_rate) is int and 8000 <= max_rate <= 192000, 'SAMPLE_RATE_INVALID')
        source_rate = probe(path, config)['sample_rate']
        if source_rate > max_rate:
            args += ['-ar', str(max_rate)]
    args += ['-map_metadata', '-1', '-f', 'wav', '-c:a', 'pcm_f32le', 'pipe:1']
    audio, rate = sf.read(io.BytesIO(run_tool(config['ffmpeg'], args)), dtype='float32', always_2d=False)
    require(audio.ndim == 1 and audio.size and np.isfinite(audio).all()
        and 8000 <= rate <= 192000, 'REFERENCE_AUDIO_INVALID')
    return audio, rate


def quality(audio, rate, settings):
    import numpy as np
    duration = len(audio) / rate
    rms = float(np.sqrt(np.mean(audio.astype('float64') ** 2)))
    clipping = float(np.mean(np.abs(audio) >= 0.999))
    frame = max(1, int(rate * 0.02))
    values = [float(np.sqrt(np.mean(audio[n:n + frame].astype('float64') ** 2)))
              for n in range(0, len(audio), frame)]
    silence = float(np.mean(np.asarray(values) < 10 ** (settings.get('silence_dbfs', -42) / 20)))
    dbfs = 20 * math.log10(max(rms, 1e-12))
    metrics = {'duration_s': duration, 'sample_peak': float(np.max(np.abs(audio))),
        'clipping_fraction': clipping, 'rms_dbfs': dbfs, 'silence_frame_fraction': silence}
    flatness = []
    for offset in range(0, len(audio) - frame + 1, frame):
        piece = audio[offset:offset + frame]
        if np.sqrt(np.mean(piece.astype('float64') ** 2)) > 10 ** (settings.get('silence_dbfs', -42) / 20):
            power = np.abs(np.fft.rfft(piece * np.hanning(frame))) ** 2 + 1e-16
            flatness.append(float(np.exp(np.mean(np.log(power))) / np.mean(power)))
    metrics['noise_flatness_heuristic'] = float(np.median(flatness)) if flatness else 0.0
    reasons = []
    if not settings.get('min_seconds', 3) <= duration <= settings.get('max_seconds', 10):
        reasons.append('DURATION')
    if clipping > settings.get('max_clipping_fraction', 0.001):
        reasons.append('CLIPPING')
    if silence > settings.get('max_silence_fraction', 0.35):
        reasons.append('SILENCE')
    if dbfs < settings.get('min_rms_dbfs', -38):
        reasons.append('LOW_LEVEL')
    if metrics['noise_flatness_heuristic'] > settings.get('max_noise_flatness_heuristic', 0.6):
        reasons.append('NOISE_HEURISTIC')
    # Ranking proxy only: not SNR, perceptual quality, purity or sentence completeness.
    metrics['ranking_heuristic'] = float((1 - silence) * (1 - min(1, clipping * 100)))
    return metrics, reasons


def clean_turns(turns, speaker, settings):
    """Conservative: reject an entire turn with any different-speaker overlap."""
    accepted = []
    for turn in turns:
        start, end = float(turn['start']), float(turn['end'])
        if turn['speaker'] != speaker:
            continue
        if any(other['speaker'] != speaker and
            min(end, other['end']) > max(start, other['start']) for other in turns):
            continue
        if settings.get('min_seconds', 3) <= end - start <= settings.get('max_seconds', 10):
            # Padding may not cross an adjacent speaker boundary.
            pad = settings.get('boundary_padding_seconds', 0.12)
            left = max([0.0] + [x['end'] for x in turns if x['speaker'] != speaker and x['end'] <= start])
            right = min([end + pad] + [x['start'] for x in turns if x['speaker'] != speaker and x['start'] >= end])
            accepted.append((max(left, start - pad), min(right, end + pad)))
    return sorted(set(accepted))


def bounded_turns(turns, duration):
    """Diarization frame padding can extend beyond EOF. Never extract padding."""
    result = []
    clipped = 0
    for turn in turns:
        start, end = turn['start'], turn['end']
        require(math.isfinite(start) and math.isfinite(end) and start < end, 'DIARIZATION_INVALID')
        left, right = max(0.0, start), min(duration, end)
        if left != start or right != end:
            clipped += 1
        if left < right:
            result.append({**turn, 'start': left, 'end': right})
    return result, clipped

"""Bounded presentation-only audio history. Never trust media sent by a client.

Uses generated/cached WAVs only. No references, private configuration, providers,
consent decisions, or LLM history are read/modified by this module.
"""
from pathlib import Path
import re

import gradio as gr

from .tts import validate_wav
from voiceprep.common import local_path

MAX_CLIPS = 20
MAX_WAV = 30 * 1024 * 1024


def plain_history(history):
    return [{'role': item['role'], 'content': item['content']} for item in (history or [])
            if isinstance(item, dict) and item.get('role') in ('user', 'assistant')
            and isinstance(item.get('content'), str)]


def _audio_path(value, roots):
    try:
        if not isinstance(value, str):
            return None
        path = local_path(value, Path.cwd())
        allowed = [local_path(str(root), Path.cwd()) for root in roots]
        if not any(path.is_relative_to(root) for root in allowed):
            return None
        if path.suffix.lower() != '.wav' or not path.is_file() or not 0 < path.stat().st_size <= MAX_WAV:
            return None
        return path
    except Exception:
        return None


def remember_clip(state, history, record, roots):
    """Register a successful server-owned record, never a browser media tuple."""
    history = plain_history(history)
    audio = record.get('proposed') or {}
    turn = record.get('turn_id')
    if (not history or history[-1]['role'] != 'assistant' or audio.get('error')
            or not isinstance(turn, str) or not re.fullmatch('[a-f0-9]{32}', turn)):
        return
    path = _audio_path(audio.get('path'), roots)
    if path is None:
        return
    try:
        with path.open('rb') as stream:
            validate_wav(stream.read(MAX_WAV + 1))
    except Exception:
        return
    clips = [clip for clip in state.get('ui_clips', [])
             if isinstance(clip, dict) and clip.get('turn_id') != turn]
    clips.append({'position': len(history) - 1, 'turn_id': turn, 'path': str(path)})
    state['ui_clips'] = clips[-MAX_CLIPS:]


def render_history(history, state, roots):
    history = plain_history(history)
    clips = {item['position']: item for item in state.get('ui_clips', [])[-MAX_CLIPS:]
             if isinstance(item, dict) and type(item.get('position')) is int
             and isinstance(item.get('turn_id'), str)
             and re.fullmatch('[a-f0-9]{32}', item['turn_id'])}
    result = []
    for position, message in enumerate(history):
        result.append(message)
        clip = clips.get(position)
        path = _audio_path(clip.get('path'), roots) if clip and message['role'] == 'assistant' else None
        if path:
            # Native media controls expose real progress/duration in a compact
            # player. Autoplay is owned only by the existing newest-turn player.
            player = gr.Audio(value=str(path), type='filepath', interactive=False,
                autoplay=False, show_label=False, show_download_button=False,
                show_share_button=False, container=False,
                waveform_options={'show_recording_waveform': False},
                elem_classes=['message-audio'], key='clip-' + clip['turn_id'])
            result.append({'role': 'assistant', 'content': player})
    return result

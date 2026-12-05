"""Check and inventory the static handoff only; never stages or publishes files."""
import hashlib
import json
from pathlib import Path
import re

from evaluation.release_audit import findings

ROOT = Path(__file__).resolve().parent.parent / 'portfolio_release'
ALLOWED = {'.md', '.json', '.csv', '.mmd', '.png'}
MANIFEST = 'RELEASE_MANIFEST.json'


def package():
    project_file=ROOT/'project.json'
    if project_file.is_file() and json.loads(project_file.read_text(encoding='utf-8')).get('release_phase')==7:
        raise ValueError('USE_PHASE7_RELEASE_BUNDLE')
    for name in ('PUBLIC_PROJECT_SUMMARY.md','THIRD_PARTY_NOTICES.md'):
        text=(ROOT.parent/name).read_text(encoding='utf-8')
        (ROOT/name).write_text(text.replace('(portfolio_release/','('),encoding='utf-8')
    from PIL import Image, ExifTags
    asset_rows = []
    for path in sorted((ROOT.parent/'characters/original/assets').glob('*.webp')):
        with Image.open(path) as image:
            exif = image.getexif()
            tags = {ExifTags.TAGS.get(key, str(key)) for key in exif}
            for key in (34665, 34853):
                try:
                    tags.update(ExifTags.TAGS.get(item, str(item)) for item in exif.get_ifd(key))
                except (KeyError, TypeError, ValueError):
                    pass
            asset_rows.append({'asset': path.name, 'size_px': list(image.size),
                               'exif_present': bool(image.info.get('exif')),
                               'tag_names_only': sorted(tags)})
    asset_report = {
        'schema': 'song2-asset-metadata-audit-v1', 'assets': asset_rows,
        'values_exported': False, 'source_assets_modified': False,
        'metadata_content_public_safety_verified': False,
        'screenshot_pngs_have_exif': any(
            bool(Image.open(path).info.get('exif')) for path in (ROOT/'screenshots').glob('*.png')),
        'original_assets_bundled': False,
        'action_before_source_asset_publication':
            'Owner review metadata locally or prepare verified metadata-free public copies; preserve originals.',
    }
    (ROOT/'data/asset_metadata_audit.json').write_text(json.dumps(asset_report, indent=2)+'\n', encoding='utf-8')
    validation = {
        'schema': 'song2-phase6-validation-v1', 'date': '2026-12-06',
        'app_pytest': {'passed': 188, 'warnings': 58, 'elapsed_s': 15.92},
        'voiceprep_unittest': {'passed': 174, 'http_smoke_enabled': True,
                              'elapsed_s': 146.477},
        'comparison_branding_followup': {'passed': 14, 'http_smoke_enabled': True,
                                         'elapsed_s': 0.572},
        'private_preservation': {'files': 53, 'unchanged': 53, 'changed': 0},
        'local_tts_unittest': {'passed': 83, 'elapsed_s': 5.497,
                              'scope': 'five_explicit_modules_fake_backend_no_synthesis'},
        'mock_browser': {'checks_passed': 44, 'owned_fixture': True,
                         'private_pages_opened': False},
        'screenshots': {'count': 14, 'desktop_width_px': 1920,
                        'mobile_emulation_px': [390, 844],
                        'synthetic_review_comparison': True,
                        'personal_speech_included': False},
        'real_services': {'chat_7860_health_status': 200,
                          'review_7862_health_status': 200,
                          'comparison_7863_health_status': 200,
                          'private_review_comparison_health_only': True},
        'new_live_calls_this_phase': {'gemini_llm': 0, 'gemini_tts': 0,
                                      'qwen_synthesis': 0},
        'historical_phase51_functional_calls_not_repeated': {
            'gemini_llm': 1, 'qwen_synthesis': 1, 'gemini_tts': 0},
        'not_verified_this_phase': [
            'new_live_inference_or_voice_quality', 'physical_speaker_output',
            'OS_mobile_keyboard', 'Safari', 'independent_objective_speaker_metric',
            'emotion_alignment_gain', 'long_run_memory_stability',
            'artwork_redistribution_permission', 'project_source_license_choice',
            'original_asset_exif_content_public_safety'],
        'publication_authorized': False,
    }
    (ROOT/'data/validation.json').write_text(json.dumps(validation, indent=2)+'\n', encoding='utf-8')
    files = sorted(path for path in ROOT.rglob('*') if path.is_file())
    entries = []
    for path in files:
        if path.is_symlink() or path.suffix not in ALLOWED:
            raise ValueError('UNEXPECTED_RELEASE_FILE')
        relative = path.relative_to(ROOT).as_posix()
        if relative == MANIFEST:
            continue
        data = path.read_bytes()
        if path.suffix != '.png' and findings(data):
            raise ValueError('RELEASE_TEXT_REVIEW_REQUIRED')
        if path.suffix == '.json':
            json.loads(data)
        if path.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', data.decode('utf-8')):
                link = link.strip('<>').split('#', 1)[0]
                if not link or link.startswith(('https://', 'http://', 'mailto:')):
                    continue
                destination = (path.parent/link).resolve()
                if not destination.is_relative_to(ROOT.resolve()):
                    raise ValueError('RELEASE_LINK_ESCAPES_BUNDLE')
                if destination.name != MANIFEST and not destination.exists():
                    raise ValueError('BROKEN_RELEASE_LINK')
        entries.append({'path': relative, 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest()})
    manifest = {
        'schema': 'song2-static-handoff-v1', 'date': '2026-12-06',
        'publication_authorized': False, 'is_deployment': False,
        'source_license_selected': False, 'artwork_rights_confirmed': False,
        'private_or_speech_audio_included': False,
        'self_hash_excluded': True, 'entries': entries,
    }
    (ROOT/MANIFEST).write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return {'status': 'STATIC_HANDOFF_VERIFIED', 'files_without_manifest': len(entries),
            'screenshots': sum(e['path'].endswith('.png') for e in entries),
            'publication_authorized': False}


if __name__ == '__main__':
    try:
        print(json.dumps(package()), flush=True)
    except Exception:
        print('{"status":"STATIC_HANDOFF_CHECK_FAILED"}', flush=True)
        raise SystemExit(1)

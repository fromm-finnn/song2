import json
from evaluation.release_audit import candidate,findings,ROOT
from evaluation.portfolio_data import numeric_tree,distribution


def test_secret_findings_are_codes_not_matched_values():
    fabricated=('hf_'+'Z'*30).encode()
    result=findings(fabricated)
    assert result==['huggingface_token']
    assert fabricated.decode() not in json.dumps(result)


def test_internal_and_private_files_are_never_release_candidates():
    for name in ('.env','AGENTS.md','LOCAL_TTS_PROGRESS.md','demo/old.png',
                 'evaluation/results/raw.json','local_tts/private/token.txt',
                 'local_tts/models/weights.bin','voiceprep/cache/auth.json',
                 'any.private.json','outputs/logs/log.txt','.env.local','.env.json',
                 'SONGI_PRIVATE_VOICE/metadata/anything.json'):
        assert not candidate(ROOT/name),name
    assert candidate(ROOT/'.env.example')
    assert candidate(ROOT/'core/llm.py')
    assert candidate(ROOT/'PUBLIC_PROJECT_SUMMARY.md')


def test_public_numeric_export_never_copies_free_text_or_vectors():
    value={'synthesis_s':1.2,'wav':'private/audio.wav','transcript':'private text',
           'vector':[1,2,3],'naturalness':None,'phone_number':123456789}
    output=numeric_tree(value)
    assert output=={'synthesis_s':1.2,'naturalness':None}
    assert distribution([1,2,3])=={'n':3,'mean':2,'median':2,'min':1,'max':3}

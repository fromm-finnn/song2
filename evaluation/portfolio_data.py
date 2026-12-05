"""Read-only numeric portfolio export. Never export private media/text/identifiers.

No config files, raw calls, embeddings or models are opened. Known metadata JSON
is parsed locally; transcript/notes/identity values are NEVER exported. Output is whitelist
aggregates, never a copy/redaction of a private record. No inference/network.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import csv

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = ROOT.parent / 'SONGI_PRIVATE_VOICE'
DEST = ROOT / 'portfolio_release' / 'data'
NUMERIC_FIELDS=set('''count n mean median min max warm_count exact_target_all
llm_latency_ms end_to_end_latency_ms provider_latency_ms synthesis_s rtf
reference_selection_s reference_validation_before_s reference_validation_after_s wav_save_s
warm_pipeline_s warm_synthesis_s warm_rtf warm_cache_hits same_reference_all warm_under_10_s
model_load_count prompt_build_count peak_allocated_mib peak_reserved_mib emotion_alignment
naturalness synthesis_calls completed_pairs fallback_calls cache_hit_rate speaker_similarity
baseline_neutral_human_verified same_reference_pairs candidates eligible human pseudo quality_pass
human_reviewed emotion_counts human_emotion_counts pseudo_emotion_counts neutral happy shy angry
worried surprised unclassified exact_target handler_stages_ms audio_stages_ms metrics error
handler_text_image_yield_ms handler_audio_ready_ms handler_pre_persist_ms handler_final_yield_ms
record_persist_ms local_provider_init_ms broker_generate_ms gradio_wav_validate_copy_ms model_load_s
prompt_build_s backend_initialization_s reference_validation_s prompt_cache_lookup_s cache_cleanup_s
memory_snapshot_s reference_recheck_s request_index preload_count prompt_cache_size prompt_cache_capacity
prompt_cache_evictions audio_duration_s sample_rate frames request_total_s worker_initialization_s
bank_build_s worker_job_total_s cache_hit initial_memory synthesis_memory steady_memory allocated_mib
reserved_mib quality listening_verified eligible_turns filter_statistics extraction_s target_turns
overlap_rejected_turns duration_rejected_turns nonoverlap_duration_eligible_turns unique_intervals_examined
quality_rejected_intervals quality_rejection_reasons quality_pass_intervals ranked_limit_dropped
silence clipping noise duration nonfinite peak rms silence_ratio spectral_flatness
summary cold warm index text_paint_ms image_paint_ms audio_play_attempt_ms audio_playing_ms
audio_ended_ms browser_complete_ms playback_error unmuted target_warm_n warm_under_10s
cold_without_preload physical_acoustic_start_measured
'''.split()) | {'DURATION','CLIPPING','SILENCE','LOW_LEVEL','NOISE_HEURISTIC','cold_final','cold_run'}


def read(path):
    if path.stat().st_size > 32*1024*1024: raise ValueError('BOUNDED_JSON_REQUIRED')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def numeric_tree(value):
    if value is None or type(value) in (bool,int): return value
    if type(value) is float and math.isfinite(value): return value
    if isinstance(value,dict):
        return {k:numeric_tree(v) for k,v in value.items() if k in NUMERIC_FIELDS
                and (type(v) in (bool,int,float) or isinstance(v,dict) or v is None)}
    return None


def distribution(values):
    return {'n':len(values),'mean':statistics.mean(values),'median':statistics.median(values),
            'min':min(values),'max':max(values)} if values else None


def sources():
    groups={
        'app_latency': [PRIVATE/'metadata/latency-app-summary.private.json'],
        'provider_latency': list((PRIVATE/'processed/latency').glob('*/results.private.json')),
        'reference_comparison':list((PRIVATE/'processed/local_evaluation').glob('*/results.private.json')),
        'human_ratings':list((PRIVATE/'metadata/validation').glob('*/jobs/*.private.json')),
    }
    return {key:[p for p in paths if p.is_file()] for key,paths in groups.items()}


def inventory():
    result={}
    for group,paths in sources().items():
        result[group]=[]
        for path in paths:
            data=read(path)
            item={'keys':list(data) if isinstance(data,dict) else [],'type':type(data).__name__}
            if isinstance(data,dict):
                item['nested']={k:list(v)[:40] for k,v in data.items() if isinstance(v,dict)}
                item['lists']={k:len(v) for k,v in data.items() if isinstance(v,list)}
                for key in ('rows','items'):
                    rows=data.get(key,[])
                    if rows and isinstance(rows[0],dict):
                        item[key+'_keys']=list(rows[0])
                        item[key+'_nested']={k:list(v)[:50] for k,v in rows[0].items() if isinstance(v,dict)}
            result[group].append(item)
    return result


def export():
    groups=sources()
    app=read(groups['app_latency'][0])
    # This is a previously sanitized operator summary; remove even enum/text
    # payloads here. Rows were selected by a fixed PUBLIC input in the producer.
    app_out={'scope':'server_handler_to_audio_ready_not_browser',
             'summary':numeric_tree(app['summary']),
            'rows':[dict(numeric_tree(row),state='warm' if row['metrics'].get('cache_hit') is True else 'cold',
                         observation_index=index) for index,row in enumerate(app['rows'])]}
    provider=[]
    for path in groups['provider_latency']:
        item=read(path)
        if item.get('schema')!='songi-latency-v1' or item.get('status')!='completed':
            raise ValueError('COMPLETED_LATENCY_REQUIRED')
        provider.append({'scope':'provider_dispatch_to_validated_wav_no_llm_or_browser',
                         'summary':numeric_tree(item['summary']),
                         'rows':[{'state':row['state'] if row.get('state') in ('cold','warm') else None,
                                  'pipeline_s':row['pipeline_s'],'metrics':numeric_tree(row['metrics'])}
                                 for row in item['rows']]})
    # Known chronological experimental files, not sorted by UUID or latency.
    ordered=sorted(groups['provider_latency'],key=lambda path:path.stat().st_mtime_ns)
    provider=[provider[groups['provider_latency'].index(path)] for path in ordered]
    for index,item in enumerate(provider):item['version']='before' if index==0 else 'after'
    comparison=read(groups['reference_comparison'][0])
    comparison_out={'scope':'same_reference_control_not_emotion_effect',
                    'summary':numeric_tree(comparison['summary']),
                    'bank':numeric_tree(comparison['bank_summary']),
                    'rows':[{key:row.get(key) for key in
                             ('condition','intended_emotion','fallback','baseline_neutral_verified',
                              'synthesis_s','provider_latency_ms','audio_duration_s','rtf','cache_hit',
                              'peak_allocated_mib','peak_reserved_mib','same_reference_control')}
                            for row in comparison['rows']]}
    # Never publish per-reference IDs, ranking/selected identity, notes or vectors.
    ratings=[]
    for path in groups['human_ratings']:
        job=read(path)
        if job.get('status')!='completed':continue
        for item in job.get('items',[]):
            rating=item.get('rating') or {}
            if rating.get('listened') is True and all(type(rating.get(k)) is int and 1<=rating[k]<=5
                         for k in ('speaker_similarity','pronunciation','naturalness')):
                ratings.append(rating)
    listening={'scope':'historical_operator_listening_not_independent_MOS',
               'rated_outputs':len(ratings),'listener_count_verified':None,
               'scale':{'min':1,'max':5},
               'scores':{k:distribution([row[k] for row in ratings]) for k in
                         ('speaker_similarity','pronunciation','naturalness')},
               'emotion_alignment':None,'independent_objective_speaker_metric':None,
               'notes_exported':False,'audio_publication_authorized':False}
    reports=list((PRIVATE/'metadata').glob('*.extraction.private.json'))
    filtering=[numeric_tree(read(path)) for path in reports]
    durations=[]
    for path in (PRIVATE/'metadata').glob('*.candidates.private.json'):
        entries=read(path)
        for entry in entries:
            duration=(entry.get('quality') or {}).get('duration_s')
            if type(duration) in (int,float) and math.isfinite(duration) and duration>0:
                durations.append(duration)
    asr=[]
    for path in (PRIVATE/'processed/transcripts').glob('*.asr.private.json'):
        metrics=read(path).get('metrics',{})
        asr.append({k:metrics[k] for k in ('model_loading_s','inference_s')
                    if type(metrics.get(k)) in (int,float)})
    browser=read(ROOT/'evaluation/results/browser_latency_cold_warm_public.json')
    browser_out=numeric_tree(browser)
    cold=browser.get('cold_without_preload',{})
    if isinstance(cold,dict):
        browser_out['cold_without_preload']={'runs':[numeric_tree(row) for row in cold.get('runs',[])
                                                      if isinstance(row,dict)]}
    # numeric_tree intentionally drops lists. Export just numeric observations
    # with anonymous sequential index, never image filename/mutable labels.
    for key,value in browser.items():
        if key=='warm_runs' and isinstance(value,list):browser_out[key]=[numeric_tree(row) for row in value if isinstance(row,dict)]
    browser_out['warm_audio_playing_ms']=distribution([row['audio_playing_ms'] for row in browser.get('warm_runs',[])])
    app_out['final_cold_observation_index']=len(app_out['rows'])-1
    app_out['cold_warm_label_definition']='Recorded reference cache hit; not a claim of empty OS disk cache.'
    output={'schema':'song2-public-measurements-v1','historical_measurements':True,
            'new_inference_calls':0,'server_app':app_out,'provider_control':provider,
            'fixed_vs_emotion_control':comparison_out,'browser':browser_out}
    DEST.mkdir(parents=True,exist_ok=True)
    import importlib.metadata as metadata
    names={'gradio','google-genai','pydantic','httpx','python-dotenv','torch','torchaudio',
           'torchcodec','qwen-tts','transformers','accelerate','pyannote.audio',
           'faster-whisper','ctranslate2','soundfile','huggingface-hub','websockets'}
    names={name.replace('.','-').replace('_','-') for name in names}
    environments={}
    for label,folder in [('app','.venv311'),('local_tts','.venv-zstts'),('voiceprep','.venv-voiceprep')]:
        environments[label]={}
        for dist in metadata.distributions(path=[str(ROOT/folder/'Lib/site-packages')]):
            name=dist.metadata.get('Name','').lower().replace('.','-').replace('_','-')
            if name in names:environments[label][name]=dist.version
    inventory={'scope':'tested_direct_components_not_complete_license_SBOM',
               'environment_versions':environments,'python_tested':'3.11.7',
               'hardware':'NVIDIA RTX 3060 Ti 8 GB','dtype':'bfloat16','attention_backend':'sdpa',
               'qwen':{'id':'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
                 'revision':'5d83992436eae1d760afd27aff78a71d676296fc','license':'Apache-2.0'},
               'diarization':{'id':'pyannote/speaker-diarization-community-1',
                 'revision':'3533c8cf8e369892e6b79ff1bf80f7b0286a54ee','license':'CC-BY-4.0','gated':True},
               'asr':{'id':'Systran/faster-whisper-small',
                 'revision':'536b0662742c02347bc0e980a01041f333bce120','license':'MIT'},
               'weights_bundled':False,'project_source_license':'MIT (project-authored code only)',
               'artwork_rights_confirmed':False}
    for name,value in [('measurements.json',output),('listening_evaluation.json',listening),
                       ('models_libraries.json',inventory),
                       ('voice_filtering.json',{'scope':'existing_local_extraction','reports':filtering,
                        'duration_definition':'saved_waveform_frame_duration_not_rounded_turn_interval',
                        'candidate_duration_s':distribution(durations),'total_candidate_duration_s':sum(durations),
                        'asr_measurements':asr})]:
        (DEST/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    fields=['condition','intended_emotion','fallback','baseline_neutral_verified','synthesis_s',
            'provider_latency_ms','audio_duration_s','rtf','cache_hit','peak_allocated_mib',
            'peak_reserved_mib','same_reference_control']
    with (DEST/'reference_comparison.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(comparison_out['rows'])
    return {'status':'NUMERIC_EXPORT_COMPLETE','app':app_out['summary'],
            'provider':[x['summary'] for x in provider],'comparison':comparison_out['summary'],
            'listening':listening,'filtering_reports':len(filtering)}


if __name__=='__main__':
    try:
        parser=argparse.ArgumentParser()
        parser.add_argument('--inventory',action='store_true')
        parser.add_argument('--export',action='store_true')
        args=parser.parse_args()
        print(json.dumps(inventory() if args.inventory else export() if args.export else {'dispatch':False}),flush=True)
    except Exception:
        print('{"status":"PORTFOLIO_DATA_READ_FAILED"}',flush=True)
        raise SystemExit(1)

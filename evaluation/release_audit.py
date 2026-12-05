"""Read-only release audit. NEVER prints a matched secret or private path.

Scans release-candidate text and every Git blob (including unreachable objects).
Inventory prunes private/runtime trees; no audio/model/credential file contents
are opened. This is a heuristic check, not a guarantee or legal clearance.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parent.parent
PUBLIC=ROOT/'portfolio_release'
TEXT={'.py','.js','.css','.html','.md','.txt','.json','.csv','.ps1','.mmd','.toml','.yml','.yaml'}
PRIVATE_DIRS={'.git','.venv','.venv311','.venv-zstts','.venv-voiceprep','venv',
              '__pycache__','.pytest_cache','outputs','results','cache','.cache','.gradio',
              'models','private','references','tools','SONGI_PRIVATE_VOICE'}
INTERNAL={'AGENTS.md','LOCAL_TTS_PROGRESS.md','LOCAL_TTS_SPEC.md','PROJECT_SPEC.md'}
SECRETS={
    'google_api_key': re.compile(rb'AIza[0-9A-Za-z_-]{35}'),
    'huggingface_token':re.compile(rb'hf_[A-Za-z0-9]{20,}'),
    'github_token':re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,})'),
    'private_key':re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'openai_style_key':re.compile(rb'sk-(?:proj-)?[A-Za-z0-9_-]{35,}'),
    'personal_absolute_path':re.compile(rb'(?:[A-Za-z]:[\\/]+Users[\\/]+|/'+rb'home/|/'+rb'Users/)'),
}
SENSITIVE_SUFFIXES={'.wav','.mp3','.m4a','.flac','.pt','.pth','.bin','.safetensors','.npz','.pkl','.pickle'}


def git(*args, binary=False):
    result=subprocess.run(['git',*args],cwd=ROOT,capture_output=True,check=True)
    return result.stdout if binary else result.stdout.decode('utf-8',errors='replace')


def findings(data):
    return [name for name,pattern in SECRETS.items() if pattern.search(data)]


def candidate(path):
    rel=path.relative_to(ROOT)
    if path.name in INTERNAL or '.private.' in path.name:return False
    if path.name.startswith('.env') and path.name!='.env.example':return False
    if rel.as_posix() in ('voiceprep/README.md','voiceprep/AUDIO_DEBUGGING.md'):return False
    if rel.parts[0]=='demo':return False
    if any(part in PRIVATE_DIRS or part.startswith('.venv') for part in rel.parts):return False
    if path.suffix in SENSITIVE_SUFFIXES:return False
    return path.suffix in TEXT or path.name in {'.env.example','.gitignore','LICENSE'}


def walk():
    import os
    excluded=Counter(); files=[]
    for base,dirs,names in os.walk(ROOT,followlinks=False):
        for name in list(dirs):
            path=Path(base)/name
            if (name in PRIVATE_DIRS or name.startswith('.venv') or path.is_symlink()
                    or getattr(path.lstat(),'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT):
                dirs.remove(name);excluded['pruned_runtime_private_trees']+=1
        for name in names:
            path=Path(base)/name
            if (path.is_symlink() or
                    getattr(path.lstat(),'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT):
                excluded['excluded_link_files']+=1;continue
            if candidate(path):files.append(path)
            else:excluded['excluded_non_candidate_files']+=1
    return files,dict(excluded)


def audit():
    files,excluded=walk();issues=[]
    for path in files:
        if path.stat().st_size>4*1024*1024:
            issues.append({'path':path.relative_to(ROOT).as_posix(),'codes':['text_size_review_required']});continue
        codes=findings(path.read_bytes())
        if codes:issues.append({'path':path.relative_to(ROOT).as_posix(),'codes':codes})
    tracked=git('ls-files','-z').split('\0');tracked=[x for x in tracked if x]
    remote_result=subprocess.run(['git','config','--get-regexp',r'remote\..*\.url'],
                                 cwd=ROOT,capture_output=True,check=False)
    if remote_result.returncode not in (0,1):raise ValueError('REMOTE_CONFIG_CHECK_FAILED')
    remote_rows=remote_result.stdout.decode('utf-8',errors='replace').splitlines()
    remote_credentials=0
    for row in remote_rows:
        url=row.split(None,1)[1] if len(row.split(None,1))==2 else ''
        remote_credentials+=bool(findings(url.encode()) or
                                 ('://' in url and urlsplit(url).username is not None))
    unsafe_tracked=sum(not candidate(ROOT/name) and not name.startswith('portfolio_release/screenshots/')
                       and not name.startswith('characters/original/assets/') for name in tracked)
    objects=git('cat-file','--batch-all-objects','--batch-check=%(objectname) %(objecttype) %(objectsize)').splitlines()
    blob_findings=Counter();blob_count=0;commit_objects=0
    for line in objects:
        object_id,kind,size=line.split()
        if kind=='commit':commit_objects+=1
        if kind!='blob':continue
        blob_count+=1
        if int(size)>16*1024*1024:
            blob_findings['large_blob_manual_review_required']+=1;continue
        blob_findings.update(findings(git('cat-file','blob',object_id,binary=True)))
    return {'schema':'song2-release-audit-v1','scope':'candidate_text_and_all_git_blobs',
            'candidate_text_files_scanned':len(files),'excluded_inventory':excluded,
            'git':{'tracked_files':len(tracked),'unsafe_tracked_files':unsafe_tracked,
                   'reachable_commits':int(git('rev-list','--all','--count').strip() or 0),
                   'commit_objects_including_unreachable':commit_objects,
                   'all_blob_objects_scanned':blob_count,'blob_issue_counts':dict(blob_findings)},
            'remote_config':{'url_count':len(remote_rows),
                             'embedded_credential_findings':remote_credentials,
                             'urls_exported':False},
            'candidate_findings':issues,
            'raw_private_media_scanned':False,'guarantee_of_no_secrets':False,
            'publication_authorized':False,
            'release_ready':False,
            'source_code_license_prepared':'MIT; see LICENSE_SCOPE.md',
            'raw_asset_metadata_handling':'Use verified metadata-free copies in source release, not originals.',
            'release_blockers':['character_art_redistribution_rights_confirmation',
                                'confirm_copyright_credit','final_human_public_bundle_review'],
            'personal_audio_in_public_bundle':False}


if __name__=='__main__':
    try:
        parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true')
        args=parser.parse_args();report=audit()
        if args.write:
            (PUBLIC/'data').mkdir(parents=True,exist_ok=True)
            (PUBLIC/'data/security_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report),flush=True)
    except Exception:
        print('{"status":"RELEASE_AUDIT_FAILED"}',flush=True);raise SystemExit(1)

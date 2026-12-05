"""Phase7 static release packaging. No inference, credential/private input or Git writes.

Strip metadata in publication COPIES only. For the six lossless WebP sources keep
the original VP8L bitstream; PNGs keep original rendering chunks. Never re-encode.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import xml.etree.ElementTree as ET
import zipfile
import zlib

from PIL import Image
from evaluation.release_audit import candidate, findings, audit

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT/'portfolio_release'
WORK = ROOT/'outputs/releases'
STAGE = WORK/'song2'
ARCHIVE = ROOT/'SONG2_PORTFOLIO_ASSETS.zip'
EMOTIONS = ('neutral','happy','shy','angry','worried','surprised')
SHOTS = ('landing','conversation','message-audio','voice','research','mobile',
         'reference-review','reference-comparison',*(f'emotion-{x}' for x in EMOTIONS))
IMAGE_KEEP = {b'IHDR',b'PLTE',b'tRNS',b'IDAT',b'IEND',b'sRGB',b'gAMA',b'cHRM'}
TEXT_SUFFIXES = {'.md','.json','.csv','.mmd'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def safe_name(name):
    p=PurePosixPath(name)
    if not name or '\x00' in name or '\\' in name or ':' in name or p.is_absolute() or any(x in ('','..','.') for x in name.split('/')):
        raise ValueError('UNSAFE_RELEASE_NAME')
    return p


def no_links(path, boundary):
    if not path.resolve().is_relative_to(boundary.resolve()):raise ValueError('RELEASE_PATH_ESCAPE')
    for part in (path,*path.parents):
        if part.exists() and (part.is_symlink() or getattr(part.lstat(),'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400)):
            raise ValueError('RELEASE_LINK_REJECTED')
        if part==boundary:break


def strip_webp(data):
    if len(data)<12 or data[:4]!=b'RIFF' or data[8:12]!=b'WEBP' or struct.unpack_from('<I',data,4)[0]+8!=len(data):
        raise ValueError('WEBP_HEADER_INVALID')
    offset=12; payloads=[]; removed=[]
    while offset<len(data):
        if offset+8>len(data):raise ValueError('WEBP_CHUNK_INVALID')
        kind=data[offset:offset+4];size=struct.unpack_from('<I',data,offset+4)[0]
        end=offset+8+size+(size%2)
        if end>len(data):raise ValueError('WEBP_CHUNK_INVALID')
        if kind==b'VP8L':payloads.append(data[offset:end])
        elif kind in (b'EXIF',b'XMP '):removed.append(kind.decode('ascii').strip())
        elif kind==b'VP8X':
            if size!=10 or data[offset+8]&2:raise ValueError('STATIC_WEBP_REQUIRED')
        else:raise ValueError('LOSSLESS_WEBP_WITHOUT_COLOR_PROFILE_REQUIRED')
        offset=end
    if len(payloads)!=1:raise ValueError('ONE_LOSSLESS_IMAGE_REQUIRED')
    # VP8L stores its own dimensions/alpha; extended metadata-only VP8X is unnecessary.
    body=b'WEBP'+payloads[0]
    return b'RIFF'+struct.pack('<I',len(body))+body,removed


def strip_png(data):
    if data[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('PNG_HEADER_INVALID')
    offset=8; kept=[];removed=[];ended=False
    while offset<len(data):
        if offset+12>len(data):raise ValueError('PNG_CHUNK_INVALID')
        size=struct.unpack_from('>I',data,offset)[0];kind=data[offset+4:offset+8];end=offset+12+size
        if end>len(data) or zlib.crc32(data[offset+4:end-4])&0xffffffff!=struct.unpack_from('>I',data,end-4)[0]:
            raise ValueError('PNG_CRC_INVALID')
        if kind in IMAGE_KEEP:kept.append(data[offset:end])
        elif kind==b'iCCP' or not kind[0]&32:raise ValueError('PNG_COLOR_OR_CRITICAL_CHUNK_REVIEW_REQUIRED')
        else:removed.append(kind.decode('ascii'))
        offset=end
        if kind==b'IEND':ended=True;break
    if not ended or offset!=len(data):raise ValueError('PNG_END_INVALID')
    return data[:8]+b''.join(kept),removed


def clean_copy(source, target):
    no_links(source,ROOT);no_links(target,ROOT)
    original=source.read_bytes()
    cleaned,removed=(strip_webp(original) if source.suffix=='.webp' else strip_png(original))
    with Image.open(io.BytesIO(original)) as before,Image.open(io.BytesIO(cleaned)) as after:
        before.load();after.load()
        if before.size!=after.size or before.convert('RGBA').tobytes()!=after.convert('RGBA').tobytes():
            raise ValueError('IMAGE_PIXELS_CHANGED')
        if any(key in after.info for key in ('exif','xmp','XML:com.adobe.xmp','icc_profile')):
            raise ValueError('IMAGE_METADATA_REMAINS')
        size=list(after.size)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(cleaned)
    if source.read_bytes()!=original:raise ValueError('ORIGINAL_IMAGE_CHANGED')
    return {'file':target.relative_to(PUBLIC).as_posix(),'dimensions_px':size,
            'removed_chunk_types':removed,'pixels_identical':True,
            'compressed_image_payload_preserved':True,'source_unchanged':True,
            'output_sha256':digest(cleaned),'metadata_values_exported':False}


def render_readme(text):
    text=text.replace('(portfolio_release/','(')
    for source in ('characters/original/profile.json','characters/original/system_prompt.txt',
                   'start-local.ps1','local_tts/README.md','local_tts/PERSISTENT_USAGE.md',
                   'voiceprep/RUN_PIPELINE.md','voiceprep/REVIEW_UI.md'):
        text=text.replace('('+source+')','(REPRODUCIBILITY.md#source-layout)')
    note='> Static portfolio ZIP: installation commands describe the future **song2** source checkout, not this assets-only package. Start with [INDEX](INDEX.md).\n\n'
    return text.replace('## 1. Introduction',note+'## 1. Introduction')


def source_bytes(name,clean_image):
    source=PUBLIC/'character_assets'/Path(name).name if clean_image else ROOT/name
    data=source.read_bytes()
    if name=='.gitignore':
        # Only the generated source tree may track its verified clean replacements.
        data=data.replace(b'/characters/original/assets/*.webp\r\n',b'').replace(b'/characters/original/assets/*.webp\n',b'')
    return data


def validate_public():
    entries=[]
    image_names={f'screenshots/{x}.png' for x in SHOTS}|{f'character_assets/{x}.webp' for x in EMOTIONS}
    for path in sorted(PUBLIC.rglob('*')):
        no_links(path,PUBLIC)
        if not path.is_file():continue
        relative=path.relative_to(PUBLIC).as_posix();safe_name(relative)
        if relative=='RELEASE_MANIFEST.json':continue
        if path.suffix not in {'.png','.webp',*TEXT_SUFFIXES} and path.name!='LICENSE':
            raise ValueError('UNEXPECTED_RELEASE_FILE')
        data=path.read_bytes()
        if path.suffix in ('.png','.webp'):
            if relative not in image_names:raise ValueError('UNEXPECTED_RELEASE_IMAGE')
            expected,_=(strip_webp(data) if path.suffix=='.webp' else strip_png(data))
            if expected!=data:raise ValueError('UNSANITIZED_RELEASE_IMAGE')
        else:
            if path.suffix not in TEXT_SUFFIXES and path.name!='LICENSE':raise ValueError('UNEXPECTED_RELEASE_FILE')
            if len(data)>4*1024*1024 or findings(data):raise ValueError('PUBLIC_TEXT_REVIEW_REQUIRED')
            if path.suffix=='.json':json.loads(data)
            if path.suffix=='.md':
                for link in re.findall(r'\]\(([^)]+)\)',data.decode('utf-8')):
                    link=link.strip('<>').split('#',1)[0]
                    if not link or link.startswith(('http://','https://','mailto:')):continue
                    destination=(path.parent/link).resolve()
                    if not destination.is_relative_to(PUBLIC.resolve()):raise ValueError('BUNDLE_LINK_ESCAPE')
                    if destination.name!='RELEASE_MANIFEST.json' and not destination.exists():raise ValueError('BROKEN_BUNDLE_LINK')
        entries.append({'path':relative,'bytes':len(data),'sha256':digest(data)})
    if image_names!={e['path'] for e in entries if Path(e['path']).suffix in ('.png','.webp')}:
        raise ValueError('RELEASE_IMAGE_COUNT_INVALID')
    return entries


def source_plan():
    result=subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT,capture_output=True,check=True)
    names=sorted(set(x for x in result.stdout.decode('utf-8').split('\0') if x)|
                 {f'characters/original/assets/{x}.webp' for x in EMOTIONS})
    rows=[]
    for name in names:
        safe_name(name)
        if name.startswith('portfolio_release/'):continue # bundled as a separately hashed unit
        path=ROOT/name;no_links(path,ROOT)
        clean_image=name in {f'characters/original/assets/{x}.webp' for x in EMOTIONS}
        if not clean_image and not candidate(path):raise ValueError('UNCLASSIFIED_GIT_CANDIDATE')
        data=source_bytes(name,clean_image)
        if not clean_image and (len(data)>4*1024*1024 or findings(data)):
            raise ValueError('SOURCE_CANDIDATE_REVIEW_REQUIRED')
        rows.append({'path':name,'bytes':len(data),'sha256':digest(data),
                     'image_replaced_with_clean_copy':clean_image,
                     'gitignore_allows_clean_replacements':name=='.gitignore'})
    return rows


def junit_summary(path):
    if not path.is_file():return None
    root=ET.parse(path).getroot();suites=list(root.iter('testsuite'))
    return {key:sum(int(s.get(key,'0')) for s in suites) for key in ('tests','failures','errors','skipped')}


def stage_source(rows,entries):
    state_path=WORK/'source-stage-state.json'
    if STAGE.exists():
        if not state_path.is_file():raise ValueError('SOURCE_STAGE_NOT_OWNED')
        for row in json.loads(state_path.read_text(encoding='utf-8')):
            safe_name(row['path']);target=STAGE/row['path'];no_links(target,STAGE)
            if not target.is_file() or digest(target.read_bytes())!=row['sha256']:
                raise ValueError('SOURCE_STAGE_EDITED_EXTERNALLY')
    STAGE.mkdir(parents=True,exist_ok=True)
    for row in rows:
        dest=STAGE/row['path'];no_links(dest,STAGE)
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source_bytes(row['path'],row['image_replaced_with_clean_copy']))
        if digest(dest.read_bytes())!=row['sha256']:raise ValueError('SOURCE_STAGE_HASH_MISMATCH')
    for row in [*entries,{'path':'RELEASE_MANIFEST.json'}]:
        dest=STAGE/'portfolio_release'/row['path'];no_links(dest,STAGE)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PUBLIC/row['path'],dest)
    if (STAGE/'.git').exists() or (STAGE/'.env').exists():raise ValueError('PRIVATE_OR_GIT_STAGE_INVALID')
    staged=[{'path':row['path'],'sha256':row['sha256']} for row in rows]
    staged += [{'path':'portfolio_release/'+row['path'],'sha256':digest((PUBLIC/row['path']).read_bytes())}
               for row in [*entries,{'path':'RELEASE_MANIFEST.json'}]]
    json_write(state_path,staged)


def verify_archive():
    manifest=json.loads((PUBLIC/'RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    if validate_public()!=manifest['entries']:raise ValueError('PUBLIC_FILES_CHANGED_SINCE_ARCHIVING')
    expected={e['path']:e for e in manifest['entries']}
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:raise ValueError('ZIP_CRC_FAILED')
        if archive.comment:raise ValueError('ZIP_COMMENT_REJECTED')
        names=archive.namelist()
        if len(names)!=len(set(names)):raise ValueError('ZIP_DUPLICATE_NAME')
        relative=[]
        for info in archive.infolist():
            safe_name(info.filename)
            prefix='SONG2_PORTFOLIO_ASSETS/'
            if not info.filename.startswith(prefix) or info.extra:raise ValueError('ZIP_ENTRY_INVALID')
            name=info.filename[len(prefix):];relative.append(name);data=archive.read(info)
            if name!='RELEASE_MANIFEST.json' and (name not in expected or digest(data)!=expected[name]['sha256']):
                raise ValueError('ZIP_CONTENT_HASH_MISMATCH')
        if set(relative)!=set(expected)|{'RELEASE_MANIFEST.json'}:raise ValueError('ZIP_CONTENT_SET_MISMATCH')
        if archive.read(prefix+'RELEASE_MANIFEST.json')!=(PUBLIC/'RELEASE_MANIFEST.json').read_bytes():
            raise ValueError('ZIP_MANIFEST_MISMATCH')
    return {'status':'ZIP_VERIFIED','files':len(names),'screenshots':14,'character_copies':6,
            'bytes':ARCHIVE.stat().st_size,'sha256':digest(ARCHIVE.read_bytes()),
            'publication_authorized':False}


def build():
    WORK.mkdir(parents=True,exist_ok=True)
    if ARCHIVE.exists():
        state=WORK/'archive_checksum.json'
        if not state.is_file() or json.loads(state.read_text(encoding='utf-8')).get('sha256')!=digest(ARCHIVE.read_bytes()):
            raise ValueError('ARCHIVE_OVERWRITE_NOT_OWNED')
    image_checks=[clean_copy(ROOT/f'characters/original/assets/{e}.webp',PUBLIC/f'character_assets/{e}.webp') for e in EMOTIONS]
    # Copy from the preserved Phase6 originals on every rerun, never strip app sources.
    baseline=ROOT/'outputs/checkpoints/phase7-before-20261206/portfolio_release/screenshots'
    image_checks += [clean_copy(baseline/(name+'.png'),PUBLIC/'screenshots'/(name+'.png')) for name in SHOTS]
    json_write(PUBLIC/'data/image_sanitization.json',{'phase':7,'images':image_checks,
               'all_20_pixel_identical':True,'originals_modified':False,'rights_confirmed':False})
    for name in ('PUBLIC_PROJECT_SUMMARY.md','THIRD_PARTY_NOTICES.md','LICENSE','LICENSE_SCOPE.md'):
        text=(ROOT/name).read_text(encoding='utf-8').replace('(portfolio_release/','(')
        (PUBLIC/name).write_text(text,encoding='utf-8')
    (PUBLIC/'README.md').write_text(render_readme((ROOT/'README.md').read_text(encoding='utf-8')),encoding='utf-8')
    project=json.loads((PUBLIC/'project.json').read_text(encoding='utf-8'))
    project.update(release_phase=7,repository_name='song2',source_license='MIT (project-authored code only)',
                   character_candidate_copies=6,artwork_redistribution_rights_confirmed=False)
    json_write(PUBLIC/'project.json',project)
    models=json.loads((PUBLIC/'data/models_libraries.json').read_text(encoding='utf-8'))
    models['project_source_license']='MIT (project-authored code only)';json_write(PUBLIC/'data/models_libraries.json',models)
    security=audit()
    if security['candidate_findings'] or security['git']['blob_issue_counts'] or security['git']['unsafe_tracked_files'] or security['remote_config']['embedded_credential_findings']:
        raise ValueError('SECURITY_REVIEW_REQUIRED')
    json_write(PUBLIC/'data/security_audit.json',security)
    rows=source_plan()
    json_write(PUBLIC/'data/source_release_manifest.json',{'repository_name':'song2','git_mutated':False,
         'root_files':rows,'portfolio_unit':'RELEASE_MANIFEST.json',
         'raw_source_images_excluded':6,'metadata_free_replacements':6,
         'scope':'All current Git-visible candidate files; portfolio unit is separately hashed.',
         'rights_pending':True})
    validation={'phase':7,'new_inference_calls':0,'new_installations':0,'ui_modified':False,
        'product_source_modified':False,'all_20_images_pixel_identical':True,
        'app_tests_existing_environment':junit_summary(WORK/'phase7-tests.xml'),
        'source_candidate_tests_existing_environment':junit_summary(WORK/'source-tests.xml'),
        'fresh_dependency_install_tested':False,'new_browser_or_gpu_test':False,
        'private_speech_included':False,'art_rights_pending':True,'source_license':'MIT code only',
        'repository_created_or_pushed':False,'pages_modified':False}
    json_write(PUBLIC/'data/phase7_validation.json',validation)
    entries=validate_public()
    json_write(PUBLIC/'RELEASE_MANIFEST.json',{'schema':'song2-portfolio-phase7-v1',
         'date':'2026-12-06','entries':entries,'self_hash_excluded':True,
         'publication_authorized':False,'source_license':'MIT code only',
         'character_assets_license':None,'artwork_rights_confirmed':False,'audio_included':False})
    stage_source(rows,entries)
    with zipfile.ZipFile(ARCHIVE,'w') as archive:
        for row in [*entries,{'path':'RELEASE_MANIFEST.json'}]:
            info=zipfile.ZipInfo('SONG2_PORTFOLIO_ASSETS/'+row['path'],date_time=(2026,12,6,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.create_system=3;info.external_attr=0o100644<<16
            archive.writestr(info,(PUBLIC/row['path']).read_bytes())
    result=verify_archive();result['source_files']=len(rows)+len(entries)+1
    json_write(WORK/'archive_checksum.json',result)
    return result


if __name__=='__main__':
    try:
        parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true')
        parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
        print(json.dumps(build() if args.build else verify_archive() if args.verify_only else {'dispatch':False}),flush=True)
    except Exception as error:
        allowed=str(error) if isinstance(error,ValueError) and re.fullmatch('[A-Z_]+',str(error)) else type(error).__name__
        print(json.dumps({'status':'RELEASE_PACKAGING_FAILED','reason':allowed}),flush=True)
        raise SystemExit(1)

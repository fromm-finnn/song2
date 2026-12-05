"""User-operated loopback review only; no processing, export or synthesis."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import secrets
import sys
import threading
import wave
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import TCPServer

from .common import PrepError, offline, require

FLAGS = ('listened', 'transcript_verified', 'single_speaker_verified',
         'complete_sentence_verified', 'noise_acceptable', 'no_private_information')
CLONING = ('speaker_permission', 'rights_holder_permission', 'voice_cloning_allowed',
           'local_processing_allowed', 'reviewed_by_user')
MEASURED = ('duration_s', 'sample_peak', 'clipping_fraction', 'rms_dbfs',
            'silence_frame_fraction')
HEURISTICS = ('noise_flatness_heuristic', 'ranking_heuristic')
MAX_BODY = 32768
MAX_AUDIO = 16 * 1024 * 1024
MESSAGES = {
    'ANALYSIS_CONSENT_REQUIRED': '로컬 분석 동의가 필요합니다. 설정을 직접 확인하세요.',
    'CLONING_CONSENT_REQUIRED': '음성 복제 동의가 없어 승인할 수 없습니다. 설정을 직접 확인하세요.',
    'HUMAN_REVIEW_REQUIRED': '직접 듣고 여섯 검토 항목을 모두 확인해야 승인할 수 있습니다.',
    'REVIEW_REQUIRED': '기존 ASR 검토 파일이 필요합니다. 이 UI는 ASR을 실행하지 않습니다.',
    'REVIEW_STALE': '다른 곳에서 검토가 변경되었습니다. 새로 불러온 뒤 다시 검토하세요.',
    'REVIEW_INVALID': '검토 파일의 후보 또는 음성 바인딩을 확인하세요.',
    'TRANSCRIPT_INVALID': '전사문은 공백을 제외한 내용이 있는 2000자 이하여야 합니다.',
    'CANDIDATES_STALE': '후보의 선택 또는 설정이 변경되었습니다. 파이프라인을 직접 확인하세요.',
    'CANDIDATE_CHANGED': '후보 음성이 변경되어 요청을 중단했습니다.',
    'SOURCE_CHANGED': '원본 음성이 변경되어 요청을 중단했습니다.',
    'SPEAKER_SELECTION_REQUIRED': '기존 파이프라인에서 화자 선택을 먼저 확인하세요.',
    'DIARIZATION_CHANGED': '화자 분리 정보가 변경되어 요청을 중단했습니다.',
    'CANDIDATE_UNKNOWN': '유효한 후보를 선택하세요.',
    'AUDIO_INVALID': '검증된 길이 제한 내 PCM16 WAV만 재생할 수 있습니다.',
    'REQUEST_INVALID': '유효하지 않은 로컬 요청입니다.',
    'HOST_REJECTED': '접속 주소가 일치하지 않습니다. 안내된 127.0.0.1 주소를 사용하세요.',
    'FETCH_SITE_REJECTED': '외부 페이지의 데이터 요청 또는 프레임 접근은 허용하지 않습니다. 검수 화면을 직접 여세요.',
    'ORIGIN_REJECTED': '요청 출처가 검수 서버와 다릅니다. 검수 화면을 직접 여세요.',
    'HEADER_INVALID': '필수 HTTP 헤더가 누락되었거나 중복되었습니다.',
    'TRANSFER_ENCODING_REJECTED': '이 검수 서버는 청크 전송 요청을 받지 않습니다.',
    'CSRF_INVALID': '화면의 보안 토큰이 현재 서버와 다릅니다. 미저장 내용을 보관한 뒤 브라우저를 새로고침하세요.',
    'CONTENT_TYPE_INVALID': '저장 요청은 UTF-8 application/json 형식이어야 합니다.',
    'CONTENT_LENGTH_INVALID': '요청 본문 길이 헤더가 누락되었거나 올바르지 않습니다.',
    'BODY_TRUNCATED': '요청 본문이 지정된 길이만큼 도착하지 않았습니다.',
    'JSON_INVALID': '요청 본문이 올바른 UTF-8 JSON이 아닙니다.',
    'PAYLOAD_FIELDS_INVALID': '저장 요청에는 action, candidate_id, revision, transcript, flags만 필요합니다.',
    'ACTION_INVALID': '지원하는 작업은 draft, exclude, approve입니다.',
    'CANDIDATE_ID_INVALID': '후보 ID 형식이 올바르지 않습니다. 목록을 새로 불러오세요.',
    'RECORDING_ID_INVALID': '서버 실행에 지정한 녹음 ID 형식이 올바르지 않습니다.',
    'REVISION_INVALID': '검수 파일 버전 값이 누락되었거나 올바르지 않습니다.',
    'REVIEW_FLAGS_INVALID': '여섯 검토 항목을 모두 true 또는 false로 전달해야 합니다.',
    'REQUEST_PATH_INVALID': '지원하지 않는 경로 또는 쿼리입니다. 안내된 검수 주소를 사용하세요.',
    'SESSION_REQUIRED': '이 주소의 첫 화면을 다시 열어 주세요.',
    'BODY_TOO_LARGE': '요청 크기 제한을 초과했습니다.',
    'RANGE_INVALID': '요청한 음성 범위가 유효하지 않습니다.',
    'NOT_FOUND': '요청한 페이지가 없습니다.',
    'METHOD_NOT_ALLOWED': '허용되지 않은 요청 방식입니다.',
    'ARGUMENT_INVALID': '실행 인수를 확인하세요.',
    'ID_INVALID': '32자리 소문자 16진수 ID가 필요합니다.',
    'NETWORK_DISABLED': '외부 네트워크는 차단되어 있습니다.',
    'REVIEW_FAILED': '로컬 검토 요청을 완료하지 못했습니다. 파일과 설정을 직접 확인하세요.',
    'INTERRUPTED': '종료했습니다.',
}


def safe_code(error):
    # Never forward an arbitrary exception string, including a PrepError payload.
    code = str(error) if isinstance(error, PrepError) else ''
    return code if code in MESSAGES else 'REVIEW_FAILED'


def load_pipeline():
    offline()  # Before pipeline imports/config reads; no model/library imports here.
    from . import pipeline
    return pipeline


def checked_id(value, code):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{32}', value), code)
    return value


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise PrepError('ARGUMENT_INVALID')


class Controller:
    """Serialized optimistic edits. All data stays in memory or existing review files."""

    def __init__(self, config_path, recording, synthetic=False):
        self.pipeline = load_pipeline()
        self.recording = checked_id(recording, 'RECORDING_ID_INVALID')
        self.config_path = Path(config_path)
        self.synthetic = synthetic
        self.lock = threading.RLock()

    def _load(self):
        p = self.pipeline
        config = p.configuration(self.config_path, self.synthetic)
        entries = p.candidates(config, self.recording)
        ids = [p.identifier(x['candidate_id']) for x in entries]
        require(len(ids) == len(set(ids)), 'REVIEW_INVALID')
        path = p.local_path(str(p.review_path(config, self.recording)), Path.cwd())
        require(path.is_file(), 'REVIEW_REQUIRED')
        require(path.stat().st_size < 16 * 1024 * 1024, 'REVIEW_INVALID')
        raw = path.read_bytes()
        require(len(raw) < 16 * 1024 * 1024, 'REVIEW_INVALID')
        revision = hashlib.sha256(raw).hexdigest()
        review = json.loads(raw.decode('utf-8-sig'))
        require(review.get('record_id') == self.recording, 'REVIEW_INVALID')
        items = review['candidates']
        require(isinstance(items, list) and len(items) == len(ids), 'REVIEW_INVALID')
        by_id = {p.identifier(x['candidate_id']): x for x in items}
        require(len(by_id) == len(ids) and set(by_id) == set(ids), 'REVIEW_INVALID')
        for entry in entries:
            item = by_id[entry['candidate_id']]
            require(entry.get('record_id') == self.recording
                    and item['audio_sha256'] == entry['audio_sha256']
                    and isinstance(item.get('asr_transcript'), str)
                    and isinstance(item.get('transcript'), str)
                    and all(type(item.get(key)) is bool for key in (*FLAGS, 'exclude')),
                    'REVIEW_INVALID')
        return config, entries, path, review, revision

    @staticmethod
    def _view(config, entries, review, revision):
        reviews = {x['candidate_id']: x for x in review['candidates']}
        items = []
        for entry in entries:
            item = reviews[entry['candidate_id']]
            quality = {}
            for key in (*MEASURED, *HEURISTICS):
                number = entry['quality'][key]
                require(type(number) in (int, float) and math.isfinite(number), 'REVIEW_INVALID')
                quality[key] = number
            items.append({'candidate_id': entry['candidate_id'], 'quality': quality,
                          'transcript': item['transcript'], 'asr_transcript': item['asr_transcript'],
                          'flags': {key: item[key] for key in FLAGS}, 'exclude': item['exclude']})
        return {'revision': revision, 'candidates': items,
                'cloning_consent': all(config['consent'].get(key) is True for key in CLONING)}

    def state(self):
        with self.lock:
            config, entries, _, review, revision = self._load()
            return self._view(config, entries, review, revision)

    def mutate(self, value):
        with self.lock:
            require(isinstance(value, dict) and set(value) ==
                    {'action', 'candidate_id', 'revision', 'transcript', 'flags'}, 'PAYLOAD_FIELDS_INVALID')
            action = value['action']
            require(action in ('draft', 'exclude', 'approve'), 'ACTION_INVALID')
            cid = checked_id(value['candidate_id'], 'CANDIDATE_ID_INVALID')
            require(isinstance(value['revision'], str) and
                    re.fullmatch('[0-9a-f]{64}', value['revision']), 'REVISION_INVALID')
            flags = value['flags']
            require(isinstance(flags, dict) and set(flags) == set(FLAGS)
                    and all(type(x) is bool for x in flags.values()), 'REVIEW_FLAGS_INVALID')
            text = value['transcript']
            require(isinstance(text, str) and len(text) <= 2000
                    and (action != 'approve' or text.strip()), 'TRANSCRIPT_INVALID')
            config, entries, path, review, revision = self._load()
            require(secrets.compare_digest(revision, value['revision']), 'REVIEW_STALE')
            matches = [x for x in review['candidates'] if x['candidate_id'] == cid]
            require(len(matches) == 1, 'CANDIDATE_UNKNOWN')
            item = matches[0]
            if action == 'approve':
                require(all(flags.values()) and item['exclude'] is False, 'HUMAN_REVIEW_REQUIRED')
                require(all(config['consent'].get(key) is True for key in CLONING),
                        'CLONING_CONSENT_REQUIRED')
            # Only these human-editable fields change. IDs, hashes and ASR remain verbatim.
            item.update(flags)
            item['transcript'] = text
            if action == 'exclude':
                item['exclude'] = True
            # Revalidate consent/source/selection/audio immediately before the write too.
            fresh = self._load()
            require(fresh[2] == path and fresh[4] == revision, 'REVIEW_STALE')
            require(self.pipeline.binding(config['consent']) ==
                    self.pipeline.binding(fresh[0]['consent']), 'REVIEW_STALE')
            require(self.pipeline.digest(path) == revision, 'REVIEW_STALE')
            saved_revision = hashlib.sha256(json.dumps(
                review, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')).hexdigest()
            self.pipeline.write_json(path, review)
            require(self.pipeline.digest(path) == saved_revision, 'REVIEW_STALE')
            if action == 'approve':
                current = self._load()
                require(current[2] == path and current[4] == saved_revision, 'REVIEW_STALE')
                self.pipeline.approve(current[0], self.recording, cid)
            return {'saved': True, 'approved': action == 'approve', 'state': self.state()}

    def audio(self, candidate_id):
        with self.lock:
            cid = checked_id(candidate_id, 'CANDIDATE_ID_INVALID')
            _, entries, _, _, _ = self._load()
            matches = [x for x in entries if x['candidate_id'] == cid]
            require(len(matches) == 1, 'CANDIDATE_UNKNOWN')
            item = matches[0]
            path = item['_audio']
            require(path.suffix.lower() == '.wav' and path.stat().st_size <= MAX_AUDIO, 'AUDIO_INVALID')
            with path.open('rb') as stream:
                data = stream.read(MAX_AUDIO + 1)
            require(len(data) <= MAX_AUDIO and hashlib.sha256(data).hexdigest() ==
                    item['audio_sha256'], 'CANDIDATE_CHANGED')
            try:
                with wave.open(io.BytesIO(data), 'rb') as wav:
                    frames = wav.getnframes()
                    require(wav.getcomptype() == 'NONE' and wav.getsampwidth() == 2
                            and wav.getnchannels() in (1, 2) and 8000 <= wav.getframerate() <= 192000
                            and 0 < frames <= wav.getframerate() * 31, 'AUDIO_INVALID')
                    require(len(wav.readframes(frames)) == frames * wav.getnchannels() * 2,
                            'AUDIO_INVALID')
            except (wave.Error, EOFError):
                raise PrepError('AUDIO_INVALID') from None
            return data


HTML = r'''<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>로컬 음성 후보 검토</title>
<style nonce="__NONCE__">
body{font:16px system-ui;max-width:900px;margin:32px auto;padding:0 18px;color:#172033;background:#f6f7fa}
section{background:white;padding:20px;border-radius:12px;margin:14px 0}textarea,select{width:100%;box-sizing:border-box;font:inherit}
textarea{min-height:120px}label{display:block;margin:12px 0}audio{width:100%}button{padding:10px;margin:8px 8px 8px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere}#status{white-space:pre-wrap}button:disabled{opacity:.5}
</style>
<h1>로컬 음성 후보 검토</h1>
<p>원본 ASR은 보존됩니다. 이 화면은 동의나 검토 항목을 자동으로 설정하지 않습니다.</p>
<p>화면과 음성은 이 브라우저로만 전송됩니다. 공용 화면·화면 공유에 주의하세요.</p>
<button id="reload">다시 불러오기 (미저장 수정 취소)</button><p id="status" role="status"></p>
<section><label>후보 목록<select id="candidates" aria-label="후보 목록"></select></label>
<p id="excluded"></p><audio id="player" controls preload="none"></audio>
<h2>측정값</h2><pre id="measured"></pre><h2>휴리스틱 지표</h2><pre id="heuristics"></pre>
<p>무음은 임계값 기준 측정입니다. 휴리스틱은 SNR·청감 품질·화자 순도·문장 완결성 점수가 아닙니다.</p></section>
<section><h2>원본 ASR (읽기 전용)</h2><pre id="asr"></pre>
<label>수정 전사문<textarea id="transcript" maxlength="2000"></textarea></label>
<div id="flags"></div><p id="consent"></p>
<button id="draft">초안 저장</button><button id="exclude">이 후보 제외</button>
<button id="approve">명시적으로 승인</button></section>
<script nonce="__NONCE__">
'use strict';
const csrf='__CSRF__', $=id=>document.getElementById(id);
const labels={listened:'음성을 직접 들었습니다',transcript_verified:'수정 전사문이 음성과 일치함을 확인했습니다',
single_speaker_verified:'선택한 한 화자만 말함을 확인했습니다',complete_sentence_verified:'완결된 문장임을 확인했습니다',
noise_acceptable:'잡음이 허용 가능한 수준임을 확인했습니다',no_private_information:'개인정보가 없음을 확인했습니다'};
let state=null, current=null, busy=false;
for(const [key,label] of Object.entries(labels)){
 const line=document.createElement('label'),box=document.createElement('input');box.type='checkbox';box.id=key;
 box.addEventListener('change',gate);line.append(box,document.createTextNode(' '+label));$('flags').append(line);
}
function gate(){
 const ready=current&&!busy;
 for(const id of ['draft','exclude','candidates','transcript',...Object.keys(labels)]) $(id).disabled=!ready;
 $('reload').disabled=busy;
 $('approve').disabled=!ready||!state.cloning_consent||current.exclude||!$('transcript').value.trim()||
   !Object.keys(labels).every(key=>$(key).checked);
}
function render(){
 const id=$('candidates').value;current=state.candidates.find(x=>x.candidate_id===id)||null;
 $('player').pause();$('player').removeAttribute('src');$('player').load();
 if(!current){$('asr').textContent='';$('transcript').value='';gate();return;}
 $('player').src='/audio/'+current.candidate_id+'.wav';
 $('asr').textContent=current.asr_transcript;$('transcript').value=current.transcript;
 for(const key of Object.keys(labels)) $(key).checked=current.flags[key]===true;
 $('excluded').textContent=current.exclude?'제외된 후보입니다. 승인할 수 없습니다.':'검토 대상 후보';
 const q=current.quality;
 $('measured').textContent='길이(초): '+q.duration_s+'\n피크: '+q.sample_peak+'\n클리핑 비율: '+q.clipping_fraction+
 '\nRMS(dBFS): '+q.rms_dbfs+'\n무음 프레임 비율(임계값 기준): '+q.silence_frame_fraction;
 $('heuristics').textContent='잡음 평탄도 휴리스틱: '+q.noise_flatness_heuristic+'\n순위 휴리스틱: '+q.ranking_heuristic;
 $('consent').textContent=state.cloning_consent?'기존 복제 동의 확인됨. 승인은 아래 버튼으로만 수행됩니다.':
 'CLONING_CONSENT_REQUIRED: 기존 음성 복제 동의가 없어 승인할 수 없습니다.';gate();
}
function install(value,selected){
 state=value;$('candidates').replaceChildren();
 for(const [i,item] of state.candidates.entries()){
  const option=document.createElement('option');option.value=item.candidate_id;
  option.textContent=(i+1)+'. '+item.candidate_id+' ('+item.quality.duration_s+'초)'+(item.exclude?' [제외]':'');
  $('candidates').append(option);
 }
 if(state.candidates.some(x=>x.candidate_id===selected)) $('candidates').value=selected;render();
}
async function request(url,options){
 const response=await fetch(url,{credentials:'same-origin',cache:'no-store',...options});const value=await response.json();
 if(!response.ok) throw new Error(value.code+': '+value.message);return value;
}
async function reload(){
 busy=true;gate();$('status').textContent='불러오는 중…';
 try{install(await request('/api/state'),current?.candidate_id);$('status').textContent='불러왔습니다. 항목은 직접 검토하세요.';}
 catch(error){state=null;current=null;$('player').pause();$('player').removeAttribute('src');$('player').load();
  $('candidates').replaceChildren();$('asr').textContent='';$('transcript').value='';$('status').textContent=error.message;}
 finally{busy=false;gate();}
}
async function save(action){
 if(!current||busy)return;
 const id=current.candidate_id,flags=Object.fromEntries(Object.keys(labels).map(key=>[key,$(key).checked]));
 const body=JSON.stringify({action,candidate_id:id,revision:state.revision,transcript:$('transcript').value,flags});
 busy=true;gate();
 try{const value=await request('/api/review',{method:'POST',headers:{'Content-Type':'application/json','X-Review-CSRF':csrf},body});
 install(value.state,id);$('status').textContent=value.approved?'명시적 승인을 저장했습니다. 내보내기는 수행하지 않았습니다.':
 (action==='exclude'?'후보를 제외했습니다.':'초안을 저장했습니다. 승인하지 않았습니다.');}
 catch(error){$('status').textContent=error.message;}
 finally{busy=false;gate();}
}
$('candidates').addEventListener('change',render);$('reload').addEventListener('click',reload);
$('transcript').addEventListener('input',gate);
for(const action of ['draft','exclude','approve']) $(action).addEventListener('click',()=>save(action));
reload();
</script></html>'''


class ReviewServer(HTTPServer):
    def __init__(self, controller, port=7862, page_html=None):
        self.controller = controller
        self.page_html = HTML if page_html is None else page_html
        self.session = secrets.token_urlsafe(32)
        self.csrf = secrets.token_urlsafe(32)
        super().__init__(('127.0.0.1', port), Handler)
        self.host = '127.0.0.1:' + str(self.server_port)
        self.origin = 'http://' + self.host
        self.cookie_name = 'voiceprep_review_' + str(self.server_port)

    def server_bind(self):
        # HTTPServer.server_bind calls getfqdn(); avoid even reverse-DNS lookup.
        TCPServer.server_bind(self)
        self.server_name = '127.0.0.1'
        self.server_port = self.server_address[1]

    def handle_error(self, request, client_address):
        # BaseServer normally prints a traceback, possibly containing private values.
        pass


class Handler(BaseHTTPRequestHandler):
    server_version = 'LocalReview'
    sys_version = ''

    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def log_message(self, format, *args):
        pass

    def send_error(self, code, message=None, explain=None):
        self._error('METHOD_NOT_ALLOWED' if code == 501 else 'REQUEST_INVALID', 405 if code == 501 else code)

    def _one(self, key, code='HEADER_INVALID'):
        values = self.headers.get_all(key, [])
        require(len(values) == 1, code)
        return values[0]

    def _guard(self, session=True, mutate=False, entry=False):
        require(self._one('Host', 'HOST_REJECTED') == self.server.host, 'HOST_REJECTED')
        sites = self.headers.get_all('Sec-Fetch-Site', [])
        modes = self.headers.get_all('Sec-Fetch-Mode', [])
        destinations = self.headers.get_all('Sec-Fetch-Dest', [])
        # Opening a link is not a cross-origin API call. Only top-level GET/HEAD
        # navigation may enter the static shell; data endpoints stay same-origin.
        linked_navigation = (entry and not mutate and self.command in ('GET', 'HEAD')
                             and self.path == '/' and sites in (['same-site'], ['cross-site'])
                             and modes == ['navigate'] and destinations == ['document'])
        require(len(sites) <= 1 and (not sites or sites[0] in ('none', 'same-origin')
                                    or linked_navigation), 'FETCH_SITE_REJECTED')
        origins = self.headers.get_all('Origin', [])
        require(len(origins) <= 1 and (not origins or origins[0] == self.server.origin), 'ORIGIN_REJECTED')
        require(not self.headers.get_all('Transfer-Encoding'), 'TRANSFER_ENCODING_REJECTED')
        if session:
            cookie = SimpleCookie()
            cookie.load(self._one('Cookie', 'SESSION_REQUIRED'))
            token = cookie.get(self.server.cookie_name)
            require(token is not None and secrets.compare_digest(token.value, self.server.session),
                    'SESSION_REQUIRED')
        if mutate:
            require(origins == [self.server.origin], 'ORIGIN_REJECTED')
            require(secrets.compare_digest(self._one('X-Review-CSRF', 'CSRF_INVALID'), self.server.csrf), 'CSRF_INVALID')
            self._one('Content-Type', 'CONTENT_TYPE_INVALID')
            require(self.headers.get_content_type() == 'application/json'
                    and self.headers.get_content_charset() in (None, 'utf-8'), 'CONTENT_TYPE_INVALID')

    def _send(self, status, data, content_type='application/json; charset=utf-8', extra=()):
        self.close_connection = True
        self.send_response(status)
        csp = "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        if content_type.startswith('text/html'):
            csp += "; script-src 'nonce-" + self.server.csrf + "'; style-src 'nonce-" + self.server.csrf
            csp += "'; connect-src 'self'; media-src 'self'"
        for name, value in (
            ('Content-Type', content_type), ('Content-Length', str(len(data))),
            ('Cache-Control', 'no-store'), ('Pragma', 'no-cache'), ('Connection', 'close'),
            ('X-Content-Type-Options', 'nosniff'), ('X-Frame-Options', 'DENY'),
            ('Referrer-Policy', 'no-referrer'), ('Cross-Origin-Resource-Policy', 'same-origin'),
            ('Content-Security-Policy', csp),
            *extra,
        ):
            self.send_header(name, value)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def _json(self, status, value):
        self._send(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8'))

    def _error(self, code, status=400):
        self._json(status, {'code': code, 'message': MESSAGES[code]})

    def _run(self, mutate=False):
        try:
            require(len(self.path) <= 256 and '%' not in self.path
                    and '?' not in self.path and '#' not in self.path, 'REQUEST_PATH_INVALID')
            if mutate:
                self._guard(mutate=True)
                require(self.path == '/api/review', 'METHOD_NOT_ALLOWED' if self.path in
                        ('/', '/api/state', '/health') or self.path.startswith('/audio/') else 'NOT_FOUND')
                length = self._one('Content-Length', 'CONTENT_LENGTH_INVALID')
                require(re.fullmatch('[0-9]{1,6}', length), 'CONTENT_LENGTH_INVALID')
                require(0 < int(length) <= MAX_BODY, 'BODY_TOO_LARGE')
                body = self.rfile.read(int(length))
                require(len(body) == int(length), 'BODY_TRUNCATED')
                try:
                    value = json.loads(body.decode('utf-8'))
                except (ValueError, UnicodeError):
                    raise PrepError('JSON_INVALID') from None
                self._json(200, self.server.controller.mutate(value))
            elif self.path == '/health':
                self._guard(session=False)
                # Liveness only: no config/media/review reads, no session details.
                self._json(200, {'status': 'ok'})
            elif self.path == '/':
                self._guard(session=False, entry=True)
                # Even the entry page checks current consent/source/hash/selection.
                self.server.controller.state()
                page = self.server.page_html.replace('__NONCE__', self.server.csrf).replace('__CSRF__', self.server.csrf)
                self._send(200, page.encode('utf-8'), 'text/html; charset=utf-8',
                           [('Set-Cookie', self.server.cookie_name + '=' + self.server.session +
                             '; HttpOnly; SameSite=Strict; Path=/')])
            elif self.path == '/api/state':
                self._guard()
                self._json(200, self.server.controller.state())
            elif self.path == '/api/review':
                self._guard()
                raise PrepError('METHOD_NOT_ALLOWED')
            else:
                self._guard()
                match = re.fullmatch('/audio/([0-9a-f]{32})[.]wav', self.path)
                require(match is not None, 'NOT_FOUND')
                data = self.server.controller.audio(match[1])
                ranges = self.headers.get_all('Range', [])
                require(len(ranges) <= 1, 'RANGE_INVALID')
                if not ranges:
                    self._send(200, data, 'audio/wav', [('Accept-Ranges', 'bytes')])
                else:
                    match = re.fullmatch(r'bytes=([0-9]{0,9})-([0-9]{0,9})', ranges[0])
                    require(match is not None and any(match.groups()), 'RANGE_INVALID')
                    first, last = match.groups()
                    start = int(first) if first else max(0, len(data) - int(last))
                    end = min(int(last), len(data) - 1) if first and last else len(data) - 1
                    require(0 <= start <= end < len(data), 'RANGE_INVALID')
                    self._send(206, data[start:end + 1], 'audio/wav',
                               [('Accept-Ranges', 'bytes'),
                                ('Content-Range', f'bytes {start}-{end}/{len(data)}')])
        except Exception as error:
            code = safe_code(error)
            status = {'REVIEW_STALE': 409, 'NOT_FOUND': 404, 'SESSION_REQUIRED': 403,
                      'CSRF_INVALID': 403, 'METHOD_NOT_ALLOWED': 405,
                      'BODY_TOO_LARGE': 413, 'RANGE_INVALID': 416}.get(code, 400)
            self._error(code, status)

    def do_GET(self):
        self._run()

    def do_HEAD(self):
        self._run()

    def do_POST(self):
        self._run(mutate=True)


def main(argv=None):
    try:
        offline()
        parser = SafeParser(description=__doc__, allow_abbrev=False, add_help=False)
        parser.add_argument('--config', type=Path, required=True)
        parser.add_argument('--recording', required=True)
        parser.add_argument('--port', type=int, default=7862)
        parser.add_argument('--synthetic', action='store_true', help='Owned fixtures only')
        args = parser.parse_args(argv)
        require(1 <= args.port <= 65535, 'ARGUMENT_INVALID')
        controller = Controller(args.config, args.recording, args.synthetic)
        controller.state()  # Validate only; NEVER approve, export, ASR or synthesize.
        with ReviewServer(controller, args.port) as server:
            print(server.origin + '/', flush=True)
            server.serve_forever(poll_interval=0.25)
        return 0
    except KeyboardInterrupt:
        print('INTERRUPTED', flush=True)
        return 0
    except Exception as error:
        print(safe_code(error), flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())

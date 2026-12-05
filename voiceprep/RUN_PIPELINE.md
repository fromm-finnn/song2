# Phase 4.6-B · 오프라인 통화 → 검수된 참조 음성

대표 음성이 찢어지거나 지지직거리면 **[Audio Debugging](./RUN_PIPELINE.md#audio-playback-diagnostics)**을 먼저 따른다.
기존 diarization을 다시 돌리지 않고 같은 구간의 기존 WAV/수정 WAV/FFmpeg 직접 WAV를 비교하고,
확인 뒤 `refresh-previews`로 대표 WAV만 새로 만들 수 있다. 기존 결과/원본은 보존한다.

현재 Windows의 `play`는 **Windows WinMM 재생이 기본**이다. 같은 WAV의 FFplay만
찢어지고 WinMM은 정상이라는 사용자 청취 확인에 따라 변경했다. 기존 명령에 옵션을 추가하거나
비공개 설정을 수정할 필요 없다. 다른 OS는 FFplay 기본을 유지한다. 진단 목적으로만
`--player ffplay`를 지정할 수 있으며 실패 시 자동 재시도/재생기 fallback은 없다.
확인된 SPEAKER_01은 기존 WAV와 정상 청취된 WAV가 같아 재추출/refresh가 필요 없다.
SPEAKER_00까지 정상이라는 뜻은 아니므로 각 화자의 음질과 신원은 별도로 들어서 확인한다.

## 구현 범위와 확인된 한계

### 후보 추출/ASR 이후: 한 화면 검수

[로컬 검수 화면](./REVIEW_UI.md)에서 후보 재생, 원본 ASR 확인, 전사 수정, 초안 저장,
제외 및 명시적 승인이 가능하다. 현재 사용자 SPEAKER_01 후보 20개는 추출/ASR이 끝났고
http://127.0.0.1:7862/ 에 서버를 실행해 두었다. 추출/ASR을 다시 실행할 필요 없다.
실제 음성과 전사는 이 화면에서 사용자만 확인하며 에이전트는 실제 화면을 열지 않는다.
다음 후보 선택 전 초안을 저장한다. 복제 동의 확인 전에는 승인하지 않으며 자동 승인/export/TTS는 없다.

- 기존 SONGI 앱/Gemini TTS와 `.venv311`, Qwen `.venv-zstts`는 변경하지 않았다.
- 전용 `.venv-voiceprep`: Python 3.11.7, pyannote.audio 4.0.3,
  torch/torchaudio 2.8.0+cu128, TorchCodec 0.7.0, faster-whisper 1.2.1,
  CTranslate2 4.6.0. [실제 설치 버전](./requirements-lock.txt).
- Community-1 CUDA float32, segmentation batch=2 / embedding batch=4.
  ASR은 **명시적 CPU INT8 설정**, 실제 CTranslate2 compute type은 `int8_float32`.
  둘 모두 실제 모델 추론을 합성 데이터로 검증했다. CPU는 GPU 실패 fallback이 아니다.
- 모델 다운로드와 private 처리 명령은 별개다. 개인 처리 명령에서 HF 토큰을 읽지 않는다.
- 화자 분리는 음원 분리/신원 인식이 아니다. 겹침은 복원하지 않고 후보에서 제외한다.
  SPEAKER 번호는 녹음마다 다시 확인해야 한다. 한국어 통화 DER/WER/CER은 미측정이다.
- 실제 발음/화자 순도/문장 완결/심한 잡음/개인정보/전사 정확성은 **직접 청취와 수정 필수**.
  합성 음성에서 ASR 첫 후보가 정답 대본과 불일치했다. confidence는 정답 보장이 아니다.
- SER, 감정별 Reference Bank, 앱 UI/provider 통합, 새 Qwen 합성은 이번 단계에서 하지 않았다.

## 재현 설치 (이미 설치했으면 건너뛰기)

아래는 승인된 설치의 재현 명령이다. 기존 환경에 설치하거나 무조건 upgrade하지 않는다.
전용 환경이 없다면 기존 3.11 인터프리터로 새 venv를 생성한다. 설치 직전 여유 공간
25–30GiB 이상을 다시 확인한다. 공식 wheel을 쓰며 시스템 CUDA/드라이버/FFmpeg는 바꾸지 않는다.

```powershell
# character-voice-agent 프로젝트 루트에서. 환경 생성은 없을 때만 수행.
.\.venv311\Scripts\python.exe -m venv .venv-voiceprep
.\.venv-voiceprep\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv-voiceprep\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: -r voiceprep/requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv-voiceprep\Scripts\python.exe -m pip check
```

모델은 [인증 안내](../local_tts/VOICE_PREPARATION.md#user-preparation-gating-and-credentials)대로 사용자가 로컬 인증한 후 별도 online 명령으로 받는다.
이미 검증된 모델이 있으면 재다운로드가 불필요하다.

```powershell
.\.venv-voiceprep\Scripts\python.exe -m voiceprep.download all
```

승인된 고정 snapshot만 받으며 크기/대형 LFS SHA-256을 확인하고 전 파일 SHA-256
manifest를 남긴다. 토큰은 다운로드 프로세스 내부에서만 복호화, stdout에는 고정 상태만 출력.
모델/caches/인증은 Git ignored. [download.py](./download.py)에서 고정 repo/revision 확인.

기존 FFmpeg는 static이므로 TorchCodec shared-DLL 파일 디코더를 사용하지 않는다.
FFmpeg가 로컬 파일을 decode한 waveform을 **공식 pyannote 메모리 입력 API**로 전달한다.
추가 shared FFmpeg/WSL/Conda/시스템 DLL 설치는 하지 않았다.

## 1. 비공개 폴더와 설정 준비 — 사용자 직접 실행

**통화 파일/전사/실제 설정을 채팅에 보내거나 에이전트에게 열도록 요청하지 않는다.**
모든 실제 데이터 처리는 사용자가 자기 PowerShell에서 실행한다. 아래 기본 경로는 프로젝트
바로 옆이며 설정에서 바꿀 수 있다. 네트워크 드라이브/UNC/심볼릭 링크/junction은 거부한다.

```text
2026-12/
  character-voice-agent/
  SONGI_PRIVATE_VOICE/
    raw/calls/                     # 원본, 여기에 직접 보관
    processed/diarization/
    processed/segments/
    processed/transcripts/
    references/
    metadata/config.private.json
```

프로젝트 루트의 **사용자 직접 터미널**에서:

```powershell
$privateRoot = [IO.Path]::GetFullPath((Join-Path (Get-Location) '..\SONGI_PRIVATE_VOICE'))
foreach ($subdirectory in @('raw/calls','processed/diarization','processed/segments','processed/transcripts','references','metadata')) {
    New-Item -ItemType Directory -Path (Join-Path $privateRoot $subdirectory) -Force | Out-Null
}
$prepConfig = Join-Path $privateRoot 'metadata\config.private.json'
if (-not (Test-Path -LiteralPath $prepConfig)) {
    Copy-Item -LiteralPath '.\voiceprep\config.example.json' -Destination $prepConfig
}
notepad $prepConfig
$prepPython = (Resolve-Path '.\.venv-voiceprep\Scripts\python.exe').Path
```

설정의 `workspace: ".."`는 metadata 폴더의 상위 비공개 폴더를 뜻한다.
다른 위치라면 사용자 직접 절대 로컬 경로로 수정한다. 원본은 raw/calls의 바로 아래에
두며 하위 폴더를 재귀 검색하지 않는다. 설정/원본/파생 데이터는 프로젝트 밖이어야 한다.

분석 전에 `all_parties_analysis_permission`, `local_processing_allowed`를 실제 확인하여
true로 바꾸고 local_research scope 및 evidence_note를 로컬에 작성한다.
소프트웨어는 동의의 진위를 판정할 수 없다. 녹음/분석 동의와 복제/공개 동의는 다르다.
클로닝 관련 flags는 **선택한 대상 화자의 권한이 확인될 때만** true로 한다.
한 설정을 여러 녹음에 쓴다면 각 녹음의 모든 참가자 분석 권한과 선택 대상의 복제 권한이
동일하게 확보됐는지 별도로 확인해야 한다. 증거가 다르면 설정/작업 폴더를 나눈다.

## 2. 포맷·채널 확인

```powershell
& $prepPython -m voiceprep.pipeline inspect --config $prepConfig
```

콘솔에는 익명 recording UUID, 개수·길이·채널 수만 나온다. 실제 파일명/codec/sample rate/
원본 경로·해시는 metadata의 비공개 JSON에만 기록한다. 원본은 변경/삭제하지 않는다.
지원 형식 WAV/M4A/MP3/FLAC, 기본 최대 120분/2채널. 원본 해시가 바뀌면 기존 결과는 거부한다.
재실행 inspect는 같은 원본을 중복 등록하지 않는다.

```powershell
# inspect 출력의 32자리 UUID로 직접 교체
$recordingId = 'REPLACE_WITH_RECORDING_UUID'
& $prepPython -m voiceprep.pipeline play --config $prepConfig --recording $recordingId --channel 0
# stereo일 때만:
& $prepPython -m voiceprep.pipeline play --config $prepConfig --recording $recordingId --channel 1
```

두 채널이 있다고 두 화자가 분리된 것은 아니다. 샘플은 첫 10초라 통화 전체의 채널 순도를
보증하지 않는다. 두 사람이 섞이거나 확신할 수 없으면 기본 mono diarization을 사용한다.

## 3. 화자 분리와 대상 선택

**기존 Qwen persistent session은 메뉴 0으로 종료한 뒤 실행한다.** 이 도구는 다른
프로세스를 자동 종료하지 않는다. 분석과 ASR은 각각 명령 프로세스가 끝나야 다음으로 넘어간다.

```powershell
& $prepPython -m voiceprep.pipeline diarize --config $prepConfig --recording $recordingId
```

16kHz mono 분석 사본만 사용한다. CUDA가 없거나 오류가 나면 실패하며 CPU로 바꾸지 않는다.
출력된 화자 ID마다 대표 음성을 들어 선택한다. 가능한 비중첩 연속 구간으로 대표 샘플을
만들지만 이것도 전체 화자 순도의 증거가 아니다.

```powershell
& $prepPython -m voiceprep.pipeline play --config $prepConfig --recording $recordingId --speaker SPEAKER_00
& $prepPython -m voiceprep.pipeline play --config $prepConfig --recording $recordingId --speaker SPEAKER_01
$targetSpeaker = 'SPEAKER_00' # 직접 듣고 선택; 사람의 이름이 아님
& $prepPython -m voiceprep.pipeline select --config $prepConfig --recording $recordingId --speaker $targetSpeaker --listened
```

사용자가 한 채널에 대상 화자만 분리됐음을 직접 확인한 경우에만 다음 대안이 가능하다.
선택한 채널에 대해 1화자 diarization을 수행한다. 자동 채널 신원 확정이 아니다.

```powershell
& $prepPython -m voiceprep.pipeline diarize --config $prepConfig --recording $recordingId --channel 0 --isolated-channel-confirmed
# 이후 play/select는 위와 동일. 채널 0이 누구인지는 반드시 다시 확인.
```

## 4. 추출·ASR·로컬 검수

```powershell
& $prepPython -m voiceprep.pipeline extract --config $prepConfig --recording $recordingId
& $prepPython -m voiceprep.pipeline asr --config $prepConfig --recording $recordingId
& $prepPython -m voiceprep.pipeline review --config $prepConfig --recording $recordingId
```

기본 3–10초, 연속 발화, 다른 화자와 조금이라도 겹치는 **turn 전체 제외**, 경계 padding은
다른 화자에게 넘어가지 않는다. 긴 발화를 강제로 자르거나 떨어진 발화를 합치지 않는다.
원본 sample rate를 유지하며 Qwen 허용 범위를 넘는 96kHz 초과만 참조 사본을 96kHz로 바꾼다.
리샘플링이 전화 대역폭/음질을 복구하는 것은 아니다. 기본 최대 20개를 휴리스틱 순위로 선정.

실제 수치: 길이, sample peak, |sample|>=0.999 clipping fraction, RMS dBFS,
20ms 프레임 RMS 기반 무음 비율. `noise_flatness_heuristic`는 비무음 프레임의
spectral flatness 중앙값이며 잡음 추정 proxy일 뿐 실제 SNR이 아니다.
`ranking_heuristic` 역시 음질/화자 순도/자연스러움 점수가 아니다.
음악·기침·코덱 손상·다른 화자 오염·문장 중간 잘림은 완벽 자동 검출하지 못하므로 직접 제외한다.
설정 quality 항목을 바꾸면 후보를 다시 추출하고 다시 검수해야 한다.

ASR은 통화 전체가 아니라 필터 통과한 선택 대상의 후보만, language=ko,
CPU INT8 요청/실제 int8_float32로 전사한다. 콘솔에 전사를 출력하지 않는다.
전사는 다음 로컬 파일에서 직접 편집한다.

```powershell
$reviewFile = Join-Path $privateRoot "processed\transcripts\$recordingId.review.private.json"
notepad $reviewFile
$candidateId = 'REPLACE_WITH_CANDIDATE_UUID' # review 출력에서 선택
& $prepPython -m voiceprep.pipeline play --config $prepConfig --recording $recordingId --candidate $candidateId
```

해당 candidate의 transcript를 정확히 수정하고 직접 확인한 항목만 true로 설정한다:
`listened`, `transcript_verified`, `single_speaker_verified`, `complete_sentence_verified`,
`noise_acceptable`, `no_private_information`. 불명확/개인정보/부자연스러운 잘림/오염이면
`exclude=true`로 유지한다. 후보 ID/audio hash는 수정하지 않는다.
ASR confidence/no-speech 값은 참고이며 인간 승인 없이 자동 승인하지 않는다.

```powershell
# 제외:
& $prepPython -m voiceprep.pipeline reject --config $prepConfig --recording $recordingId --candidate $candidateId
# 또는 모든 청취·대본·권한 검토 후 승인:
& $prepPython -m voiceprep.pipeline approve --config $prepConfig --recording $recordingId --candidate $candidateId
```

같은 후보의 기존 검수 파일을 ASR로 덮어쓰지 않는다. 재추출하면 이전 후보 목록/검수 파일은
metadata/archive의 새 UUID 폴더로 이동해 보존하고 새 검수 집합을 만든다. 기존 WAV와 원본은
그대로 남는다. 다시 select/diarize/설정 변경하면 기존 후보/승인은 더 이상 유효하지 않다.

## 5. 승인된 참조만 Qwen에 연결

설정의 기존 Qwen consent 5개 flags, local_research scope 및 근거가 모두 확인돼야 한다.
공개 허용은 별개이며 exporter는 기본 publication_allowed=false로 고정한다.

```powershell
& $prepPython -m voiceprep.pipeline export --config $prepConfig --recording $recordingId --candidate $candidateId
$referenceId = 'REPLACE_WITH_EXPORTED_REFERENCE_UUID'
$sessionConfig = Join-Path $privateRoot "references\$referenceId\session.private.json"
.\.venv-zstts\Scripts\python.exe -u -m local_tts.launch_session --config $sessionConfig
```

새 UUID 폴더에 승인된 mono WAV, 정확한 transcript를 포함한 기존 형식 session.private.json,
비공개 provenance를 저장한다. 원본/기존 export를 덮어쓰지 않는다. 승인 시점의 음성·전사·
화자 선택·품질 설정·동의 binding이 달라지면 export를 거부한다.
Qwen은 기존 모델/캐시/실행 코드 그대로 사용하며 이 단계에서 자동 시작하지 않는다.

**이미 export한 설정은 승인 당시의 독립 스냅샷이다.** 이후 동의 철회가 과거 export나 실행 중
Qwen 세션에 자동 전파되지는 않는다. 철회하면 Qwen 세션을 종료하고 export된 설정의 consent를
false로 바꾸거나 해당 파생 자료를 직접 폐기해야 한다. 이미 생성된 음성도 비공개로 관리한다.
공개/배포 권한은 이 연구용 승인과 별도로 확보한다.

## 개인정보와 오류 처리

- 실제 음성/전사/화자 embedding/reference prompt를 Git/채팅/외부 API로 보내지 않는다.
- 개인 처리 명령은 imports 전 HF offline/telemetry off/pyannote metrics off/OTEL off,
  Python socket connect/DNS/sendto 차단을 적용한다. FFmpeg는 local file protocol과 허용
  컨테이너만 받는다. 모델 누락 시 네트워크 자동 다운로드나 다른 모델 fallback이 없다.
- 모델과 인증 저장소는 공개 코드 아래이지만 Git ignored. 실제 개인 작업 폴더는 **Git 밖**.
  상위 폴더를 새 Git 저장소/클라우드 동기화 대상으로 만들면 사용자 직접 제외해야 한다.
- 원시 라이브러리 출력/FFmpeg stderr/traceback을 버린다. CLI는 익명 UUID·통계·고정 오류 코드만
  출력한다. review 파일은 사용자의 로컬 편집기에서만 본다. 화면/클립보드/OS 기록은 사용자가 관리한다.
- Python socket 차단은 OS sandbox/방화벽/악성 native dependency 방어가 아니다. 더 강한 격리가
  필요하면 다운로드 완료 후 네트워크를 직접 끊고 실행한다. 경로검사는 UNC/원격 드라이브/
  junction/symlink를 거부하지만 악성 동시 파일 교체까지 원자적으로 방어하는 OS sandbox는 아니다.
- 오류가 나면 raw 예외나 비공개 JSON을 보내지 말고 **고정 오류 코드만** 전달한다.
  `SOURCE_CHANGED`, `CANDIDATES_STALE`, `APPROVAL_STALE`: 재분석/선택/검수/승인 필요.
  `NO_CANDIDATES`: quality 지표를 로컬에서 확인; 오염/중첩/긴 발화는 억지 통과시키지 않는다.

## 테스트 재현

```powershell
.\.venv-voiceprep\Scripts\python.exe -m unittest voiceprep.test_auth voiceprep.test_pipeline -q
# 실제 모델·GPU를 사용하지만 허가된 합성 데이터만 생성/처리. 개인 입력 인자 없음.
.\.venv-voiceprep\Scripts\python.exe -m voiceprep.smoke
.\.venv311\Scripts\python.exe -m pytest -q --disable-warnings tests
.\.venv-zstts\Scripts\python.exe -m unittest local_tts.test_smoke local_tts.test_persistent -q
```

smoke는 기존 eSpeak NG DLL로 직접 작성한 한국어/두 formant voice 대화를 생성한다.
mono/stereo/overlap과 4형식을 확인하고 실제 두 모델, 선택/추출/ASR, 미승인 export 거부,
**합성 데이터 전용 모의 인간 승인**, 기존 Qwen loader 호환성을 검사한다.
모의 승인을 인간 청취/화자 복제 품질 검증으로 기록하지 않는다.
개인 파일은 이 smoke에 넣지 않는다. 결과는 매번 새 outputs/fixtures UUID 폴더의
smoke_metrics.json, 원래 ASR/전사와 수정된 검수 내용은 해당 합성 폴더에만 저장된다.

## 공식 근거

- [Community-1: gated terms, local GPU, waveform input, regular/exclusive diarization](https://huggingface.co/pyannote/speaker-diarization-community-1)
- [Faster-Whisper CPU INT8 and lazy transcribe](https://github.com/SYSTRAN/faster-whisper)
- [공식 pyannote 4.0.3 IO: TorchCodec 실패 시 waveform 대안](https://github.com/pyannote/pyannote-audio/blob/4.0.3/src/pyannote/audio/core/io.py)
- [eSpeak NG formant engine](https://github.com/espeak-ng/espeak-ng/tree/1.52.0), [프로그램 출력 라이선스 설명](https://www.gnu.org/licenses/gpl-faq.html#GPLOutput)

## Audio playback diagnostics

Use `python -m voiceprep.pipeline --help` in the dedicated voice-preparation
environment. Existing diarization can be reused;
comparison extractions and quality reports stay local. Review headers/sample rate,
listen to the source and extracted WAV with an OS player, and do not publish private
calls, transcripts or diagnostic logs. See [audio implementation](audio.py) and
[diagnostic helper](diagnose.py). The original chronological debugging notes are private.


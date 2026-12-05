# Phase 4.7 · Emotion-aware personalized local TTS

기존 Gemini 경로를 기본값으로 보존하고 별도 `.venv-zstts` persistent worker를 연결한다.
새 모델, 패키지, 학습, SER checkpoint는 설치하지 않는다. Qwen Base에 존재하지 않는
`emotion/instruct` 인자를 전달하지 않으며, 감정 참조 선택을 통한 **간접 조건부 생성**만 구현한다.

## 사용자 화면

SONGI `http://127.0.0.1:7860/` 대화 화면의 음성 모드:

- **Gemini TTS**: 기존 고정 Gemini Voice와 조건부 TTS, 기본값 유지.
- **Local ZS-TTS — Fixed Reference**: 사용자가 선택한 승인 기본 참조를 항상 사용.
- **Local ZS-TTS — Emotion-Aware Reference**: 현재 LLM 감정에 적합한 승인 참조를 찾고,
  없으면 같은 대상 화자의 기본 참조로 fallback.

메시지를 보내면 LLM 대사/이미지를 먼저 표시하고, 로컬 WAV가 완성되면 플레이어를 갱신한다.
자동 재생은 기존 ON/OFF 설정과 브라우저 정책을 따른다. 새로운 대화/초기화는 이전 음성을
즉시 비우고 늦은 응답의 재생을 막는다. 로컬 오류는 대사/이미지를 보존하며 Gemini/CPU로
몰래 전환하지 않는다. Research의 캐시 비우기/모델 언로드는 저장 WAV를 삭제하지 않는다.

## Reference Bank와 승인

[reference_bank.py](../voiceprep/reference_bank.py)는 기존 후보/ASR/검수/승인/청취 평가를 재사용한다.
원본, 후보 WAV, ASR 또는 사람 검수 내용을 다시 생성하거나 덮어쓰지 않는다.

- 기존 음질 규칙의 duration/clipping/RMS/silence/noise-flatness를 재측정한다. flatness/ranking은
  휴리스틱이며 SNR·지각적 음질 점수가 아니다.
- ASR avg_logprob/no_speech_prob는 decoder 지표다. 정확한 전사/개인정보 제외는 기존 사람 검수를
  따른다. 자동 확인이 사람의 검수 플래그를 true로 바꾸지 않는다.
- 화자 source/selection/중첩 제외 provenance를 재검증한다. Qwen 내장 speaker encoder의 별도
  cosine audit도 가능하지만, 한국어 독립 검증/사람 신원 확인/임계값 calibration은 아니다.
- 전사 단서와 같은 후보 집단 내 상대 pitch/RMS를 보수적으로 결합한다. 이 규칙은 학습된 SER가
  아니며 confidence는 보정된 확률이 아니다. 불충분/모호한 감정은 `unclassified`로 유지한다.
- 자동 품질 통과, 사람의 TTS 참조 승인, pseudo emotion, 사람의 emotion 검증은 별개 필드다.
  **승인되지 않은 후보는 bank에 분석 기록만 남기고 TTS 선택에서 제외한다.**

라벨은 neutral/happy/shy/angry/worried/surprised 또는 unclassified다. 감정별 목록에 여러 참조를
둘 수 있지만 없는 감정을 채우기 위해 라벨을 꾸미지 않는다. 같은 감정에서는 사람 라벨/품질과
측정된 음향 호환도 휴리스틱/기존 청취 평가/결정적 tie-break로 선택한다. intensity/style은
지원되는 참조 ranking 정보이며 Qwen의 감정 instruction이나 발화 제어 보장이 아니다.

기존 승인 binding, 현재 동의, source/후보/export 해시를 합성 전후에 검증한다. 동의 변경 시
실패하며 RAM prompt를 비운다. 이미 사용자의 브라우저에 전달/다운로드된 파일을 소급 회수하는
기능이나 OS 전체 보안 격리는 제공하지 않는다.

## 파일과 환경

공개 소스만 Git에 둔다. 기본 비공개 workspace는 프로젝트의 sibling `SONGI_PRIVATE_VOICE`다.
선택 환경변수는 [.env.example](../.env.example)을 참고한다. 기존 동의 설정은 자동 변경하지 않는다.
`LOCAL_TTS_RECORDING_ID`가 비어 있고 후보 녹음이 하나면 파일명 UUID만으로 자동 탐색한다.
복수 녹음이면 임의 선택하지 않는다.

```text
metadata/validation/<recordingUUID>/reference_bank.private.json
metadata/validation/<recordingUUID>/speaker_audit.private.json
metadata/local_jobs/<jobUUID>.private.json       # private input/full internal result
metadata/local_jobs/<jobUUID>.result.json        # allowlisted anonymous result
metadata/songi_records/                         # local chat measurement records
processed/local_tts/<jobUUID>.wav
processed/local_evaluation/<runUUID>/{results.private.json,results.private.csv}
processed/gradio/                              # private derived media cache
```

Gradio/App 환경에는 PyTorch를 설치하지 않는다. parent는 개인 참조 전사/embedding을 읽지 않으며
bounded control pipe는 작업 UUID/명령/고정 코드만 전달한다. worker만 기존 비공개 설정을 읽고
offline/telemetry off/socket 차단 하에서 처리한다. prompt/embedding은 RAM에만 보관한다.
동일 프로세스에서 모델 1회, 최대 4개 reference prompt를 재사용한다. 생성 모델/seed/options는
고정하며 자동 다운로드/재시도/다른 모델 전환은 없다.

## 재현과 비교

앱은 기존 실행 방법을 유지한다:

```powershell
.\.venv311\Scripts\python.exe app.py
```

전체 로컬 비교(승인된 범위에서만, 최대 **12회 local synthesis / 외부 API 0회**):

```powershell
.\.venv311\Scripts\python.exe -m evaluation.local_personalized --recording '<기존 녹음 UUID>' --run
```

`--run`이 없으면 실제 합성을 하지 않는다. 같은 대사·모델·동일 대상 화자·seed·generation
parameter에서 Fixed Default와 Emotion Reference를 비교한다. **기본 참조가 사람에게 neutral로
검증되지 않았다면 Fixed Neutral 실험이라고 주장하지 않는다.** 두 조건이 같은 참조를 선택한
경우 `same_reference_control=true`이며 감정 조건 효과의 비교로 해석하지 않는다.

Synthesis latency/음성 길이/RTF/CUDA allocated·reserved peak/cache hit는 실제 측정한다.
Provider latency는 dispatch부터 WAV 검증까지이며 LLM/브라우저/재생은 제외한다. 실제 채팅의
전체 서버 E2E latency는 SONGI의 대화 기록에 따로 저장한다. RTF는 synthesis_s / WAV 길이다.
최초 로딩과 warm 결과를 섞어 최적화의 인과적 효과나 장기 안정성을 주장하지 않는다.

사람의 Emotion Alignment/Naturalness/지각적 Speaker Similarity는 새 실험에 대해 null로 둔다.
과거 다른 WAV의 청취 점수를 새 WAV에 복사하지 않는다. 내장 speaker encoder cosine은 생성
모델 자체의 진단값이므로 독립 평가가 아니며, 원시 embedding을 저장/출력하지 않는다.

## SER 모델 검토 (2026-12-05, 미설치)

| 후보 | 공식 정보 | 이번 판단 |
| --- | --- | --- |
| emotion2vec+ base | 약 90M, HF model.pt 약 1.12GB, 9-label, 16kHz; FunASR/ModelScope 추가 의존성, 별도 model-license | 공개 카드에서 한국어 검증 성능과 shy/worried 직접 지원을 확인하지 못함. 현재 환경과 Windows 조합도 미검증. 자동 다운로드하지 않음. |
| SpeechBrain wav2vec2-IEMOCAP | English 표기, 저장소 약 378MB, SpeechBrain/외부 predictor 의존성, Apache-2.0 | 한국어 통화에 정확한 감정 평가 모델이라고 가정하지 않음. 현재 설치/성능 검증 없음. |

출처: [emotion2vec+ model card](https://huggingface.co/emotion2vec/emotion2vec_plus_base),
[files](https://huggingface.co/emotion2vec/emotion2vec_plus_base/tree/main),
[SpeechBrain model card](https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP),
[files](https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP/tree/main).
다운로드 파일 크기는 전체 설치 크기/메모리 비용이 아니다. 새로운 모델 도입은 한국어 타당성,
라이선스, disk/dependency 충돌을 확인한 뒤 별도로 결정한다. 현재 규칙 기반 pseudo-label의
감정 미분류를 감추려고 검증되지 않은 SER 수치를 만들어 넣지 않는다.

# SONG2 — Reproduction and source-release handoff

This ZIP is **static portfolio material**, not a backend distribution and not an
installation environment. The source repository provides the application separately from the static project page. GitHub Pages cannot run
the Python/GPU inference service. Existing app/private environments remain intact.

## Source layout

```text
song2/
  README.md  LICENSE  LICENSE_SCOPE.md  THIRD_PARTY_NOTICES.md
  app.py  config.py  requirements.txt  requirements-live.txt
  .env.example  .gitignore  start-local.ps1
  core/  ui/  tests/  evaluation/
  characters/original/            persona + six CLEAN candidate images
  local_tts/                     wrapper / worker / tests / pinned requirements
  voiceprep/                     local preparation / review / tests / requirements
  portfolio_release/             this curated material
```

No `.env`, private workspace, models, virtualenvs, logs or raw experimental outputs.
The `docs/` directory contains the static project page and selected demo media.
Character artwork remains outside the code license.
Local originals are ignored in the working project. The generated source candidate
allows only the clean replacements to occupy those application asset paths.

## Application commands — fresh source checkout

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
.\.venv311\Scripts\python.exe app.py
```

Visit http://127.0.0.1:7860/ . Example defaults are Mock/no paid request. Never
overwrite an existing key/config. Live uses locally supplied `GEMINI_API_KEY` and
`MOCK_MODE=false`; provider availability, terms/quota/billing must be rechecked.
The historical model IDs are preserved, not guaranteed to remain available forever.

## Independent audio environments

Keep app `.venv311`, local `.venv-zstts`, prep `.venv-voiceprep` separate. Tested
Python3.11.7, RTX3060 Ti8GB, torch/torchaudio2.8.0+cu128, BF16/SDPA for Qwen.
Use the source guides and pinned requirements to obtain official wheels/models;
no weights or binaries are present in this package. No fresh dependency install
was performed in Phase7, so this is not a clean-machine installation certification.

Private preparation uses a separately configured local workspace. Download models
before private processing. Community-1 requires the operator's gated-model agreement
and local token authentication. Never place keys or private data into the repository.
Only explicit human-approved, currently consented references can reach cloning.

## Offline regression commands

```powershell
.\.venv311\Scripts\python.exe -m pytest tests -q
.\.venv311\Scripts\python.exe -m pip check
$env:VOICEPREP_REVIEW_HTTP_SMOKE = '1'
.\.venv-voiceprep\Scripts\python.exe -m unittest discover -s voiceprep -t . -q
.\.venv-zstts\Scripts\python.exe -m unittest local_tts.test_validation_worker local_tts.test_smoke local_tts.test_persistent local_tts.test_integration_worker local_tts.test_embedding_audit -q
```

Historical Phase6 results:188 app /174 prep /83 local /44 Mock browser checks.
Phase7 packaging/source-candidate checks are recorded separately, not reported as
new GPU/Live inference or repeated browser measurements. Do not run unconstrained
root test discovery through environments/checkpoints.

Actual Phase7 checks:204 passed in the working tree and204 in the separate source
candidate;58 dependency/deprecation warnings in each. Both used the already installed
app interpreter. No new environment/package/model was installed to produce this result.

## Website media

The example screenshots are labeled in [captions](screenshots.json). The selected videos contain authorized speech excerpts; no standalone private audio, transcripts or embeddings are provided. See [media notice](MEDIA_NOTICE.md). The static site does not run the Python backend.

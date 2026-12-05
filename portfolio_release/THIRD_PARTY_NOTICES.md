# SONG2 — Third-party models, software and asset review

Checked2026-12-06 against official model cards/repositories and installed version
metadata. This is an attribution/release checklist, not legal advice or a complete
transitive/binary-distribution legal audit. No weights, executables or environments
are included. Install dependencies from upstream and preserve their notices.

## Models and cloud services

| Component | Tested revision / use | Upstream terms and release treatment |
|---|---|---|
| Qwen3-TTS-12Hz-0.6B-Base | `5d83992436eae1d760afd27aff78a71d676296fc`; Korean reference cloning, no fine-tuning | [Model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), Apache-2.0; [code license](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE). Weights/tokenizer not bundled. |
| pyannote speaker-diarization-community-1 | `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`; offline diarization | [Model card](https://huggingface.co/pyannote/speaker-diarization-community-1), CC BY4.0; gated access/user conditions must be accepted by each user. No token/weights bundled. |
| Systran/faster-whisper-small | `536b0662742c02347bc0e980a01041f333bce120`; Korean candidate ASR | [Model card](https://huggingface.co/Systran/faster-whisper-small), MIT; conversion of Whisper-small. Weights not bundled. |
| Gemini LLM/TTS | configurable cloud APIs; historically validated source defaults3.5-flash-lite /3.8-flash-lite-tts | [Gemini API terms](https://ai.google.dev/gemini-api/terms), not an open-weight redistribution license. Account/region/data-use/quota/billing conditions require review. |

Community-1 attribution: pyannote, *speaker-diarization-community-1*, linked above;
model files are used locally and are not modified/redistributed in this package.
[CC BY4.0](https://creativecommons.org/licenses/by/4.0/) requires appropriate credit,
license link and change indication when applicable; it does not grant voice/privacy/
publicity rights. Attribution here does not imply upstream endorsement.

Qwen Base reference cloning is not a license to imitate an arbitrary person. Korean
support and clone API behavior are described in its model card; SONG2 does not
generalize family-level instruction control to this Base integration.

## Main software dependencies

| Software | Tested version | Official license/source |
|---|---|---|
| Gradio |5.50.0 app; separate dependency set in speech env | [Apache-2.0](https://github.com/gradio-app/gradio/blob/main/LICENSE) |
| Google Gen AI Python SDK |2.8.0 | [Apache-2.0](https://github.com/googleapis/python-genai/blob/main/LICENSE); SDK license does not replace service terms |
| Pydantic |2.12.3 app | [MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE) |
| HTTPX |0.29.0 app | [BSD-3-Clause](https://github.com/encode/httpx/blob/master/LICENSE.md) |
| python-dotenv | installed version in exported inventory | [BSD-3-Clause](https://github.com/theskumar/python-dotenv/blob/main/LICENSE) |
| PyTorch / torchaudio |2.8.0+cu128 | [PyTorch notices/BSD-style](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE), [torchaudio](https://github.com/pytorch/audio/blob/v2.8.0/LICENSE); CUDA components have additional terms |
| qwen-tts |0.1.1 | [Apache-2.0](https://github.com/QwenLM/Qwen3-TTS/blob/main/LICENSE) |
| Transformers / Accelerate |4.57.3 /1.12.0 | [Transformers Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE), [Accelerate Apache-2.0](https://github.com/huggingface/accelerate/blob/main/LICENSE) |
| pyannote.audio |4.0.3 | [MIT code license](https://github.com/pyannote/pyannote-audio/blob/4.0.3/LICENSE), distinct from model CC BY4.0 |
| Faster-Whisper / CTranslate2 |1.2.1 /4.6.0 | [MIT](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE), [MIT](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE) |
| SoundFile |0.14.0 voiceprep | [BSD-3-Clause](https://github.com/bastibe/python-soundfile/blob/master/LICENSE); bundled libsndfile has its own LGPL terms |

Full tested dependency snapshots remain in each environment's requirements files;
they are version snapshots, not hashes-based supply-chain or complete license audits.
The public dependency inventory does not include
installation locations, author identities, credentials or binary files.

## External tools and fonts

- [FFmpeg legal guidance](https://ffmpeg.org/legal.html): LGPL2.1-or-later baseline;
  GPL-enabled builds have additional obligations. Inspect the exact build before
  any binary distribution. SONG2 does not redistribute FFmpeg/FFplay.
- [eSpeak NG1.52](https://github.com/espeak-ng/espeak-ng/blob/1.52.0/COPYING): GPLv3.
  Its locally authored formant test reference was used for feasibility, not a human
  identity. The stored asset is not marked publication-approved and is not bundled.
  [GNU output guidance](https://www.gnu.org/licenses/gpl-faq.html#GPLOutput) is not
  blanket approval for third-party recordings or binaries.
- UI uses locally installed fonts/system fallbacks. No Pretendard/font files are
  redistributed; adding webfont binaries would require a separate license review.
- Owned Edge is used for local testing only; no browser binary is redistributed.

## Project material

Project-authored code is subject to the repository LICENSE and [scope](LICENSE_SCOPE.md). Character artwork, screenshots and audiovisual media are excluded from MIT. The owner confirmed selected presentation rights. Underlying private data and model weights are not distributed. See [media notice](MEDIA_NOTICE.md).

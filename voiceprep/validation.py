"""User-operated local comparison UI; generation requires an explicit UI action."""
from pathlib import Path
import sys

from . import review
from .common import require


HTML = Path(__file__).with_name('validation_ui.html').read_text(encoding='utf-8')

# Install only in this executable's process, never as an import side effect.
# Neither service exception text nor a configuration value may become a message.
MESSAGES = {
    'VALIDATION_FAILED': '로컬 평가 요청을 완료하지 못했습니다. 설정을 직접 확인하세요.',
    'VALIDATION_BUSY': '비교 생성 중입니다. 완료 후 다시 시도하세요.',
    'WORKER_BUSY': '작업 중입니다. 완료 후 다시 시도하세요.',
    'WORKER_FAILED': '로컬 생성 작업이 실패했습니다. 자동으로 재시도하지 않습니다.',
    'WORKER_TIMEOUT': '로컬 생성 작업의 제한 시간이 지났습니다. 자동으로 재시도하지 않습니다.',
    'WORKER_NOT_READY': '로컬 작업자가 준비되지 않았습니다. 설정을 직접 확인하세요.',
    'WORKER_INTERRUPTED': '서버 재시작으로 이전 대기 또는 실행 작업이 중단되었습니다. 자동으로 재개하지 않습니다.',
    'WORKER_START_FAILED': '로컬 작업자를 시작하지 못했습니다. 기존 실행 환경을 확인하세요.',
    'WORKER_EXITED': '로컬 작업자가 종료되었습니다. 작업 상태를 확인하세요. 자동으로 재시도하지 않습니다.',
    'WORKER_IO_FAILED': '로컬 작업자와의 입출력 통신에 실패했습니다. 작업 상태를 확인하세요.',
    'WORKER_PROTOCOL_INVALID': '로컬 작업자 응답 형식 검증에 실패했습니다. 기존 실행 환경을 확인하세요.',
    'INFERENCE_FAILED': '로컬 음성 생성에 실패했습니다. 자동으로 재시도하지 않습니다.',
    'CUDA_OOM': 'GPU 메모리가 부족하여 생성에 실패했습니다. 다른 GPU 작업을 확인하세요. 자동으로 재시도하지 않습니다.',
    'REFERENCE_CHANGED': '참조 음성 또는 참조 정보가 변경되어 요청을 중단했습니다. 참조 검토 상태를 확인하세요.',
    'JOB_FAILED': '비교 작업에 실패했습니다. 작업 상태를 확인하세요. 자동으로 재시도하지 않습니다.',
    'ENVIRONMENT_VERSION_CHANGED': '검증된 실행 환경의 버전이 변경되었습니다. 기존 환경 구성을 확인하세요.',
    'CUDA_BF16_REQUIRED': '이 생성 경로에는 CUDA BF16 지원이 필요합니다. 기존 GPU와 실행 환경을 확인하세요.',
    'MODEL_SNAPSHOT_INVALID': '고정된 로컬 모델 파일 검증에 실패했습니다. 기존 모델 구성을 확인하세요.',
    'REFERENCE_FORMAT_INVALID': '참조 WAV 형식 검증에 실패했습니다. 기존 참조 음성을 직접 확인하세요.',
    'ZSTTS_ENVIRONMENT_REQUIRED': '기존 ZSTTS 실행 환경으로 평가 서버를 실행하세요.',
    'WORKER_UNAVAILABLE': '로컬 작업자를 사용할 수 없습니다.',
    'CONFIG_INVALID': '평가 설정을 직접 확인하세요.',
    'REFERENCE_REQUIRED': '승인된 참조를 1~4개 직접 선택하세요.',
    'REFERENCES_INVALID': '승인된 참조를 중복 없이 1~4개 선택하세요.',
    'REFERENCE_UNKNOWN': '참조 목록을 새로 불러와 다시 선택하세요.',
    'REFERENCE_STALE': '참조 승인이 변경되었습니다. 목록을 새로 불러오세요.',
    'REFERENCE_INVALID': '참조의 승인 또는 파일 검증에 실패했습니다.',
    'APPROVED_REFERENCE_REQUIRED': '기존 검토 화면에서 승인한 참조가 필요합니다.',
    'APPROVAL_STALE': '참조 승인이 변경되었습니다. 기존 검토 상태를 직접 확인하세요.',
    'REFERENCE_EXPORT_REQUIRED': '승인 참조의 내보내기를 기다린 뒤 목록을 새로 불러오세요.',
    'EXPORTED_REFERENCE_CHANGED': '내보낸 참조가 변경되어 요청을 중단했습니다.',
    'EXPORT_REGISTRY_INVALID': '참조 내보내기 목록의 검증에 실패했습니다.',
    'REFERENCE_VALIDATION_FAILED': '승인 참조의 검증에 실패했습니다. 기존 검토 상태를 확인하세요.',
    'REFERENCE_SELECTION_INVALID': '현재 승인된 참조를 중복 없이 1~4개 선택하세요.',
    'EXPORT_FAILED': '승인된 참조의 로컬 내보내기에 실패했습니다.',
    'TARGET_SLOT_INVALID': '공개된 네 비교 문장 중 하나를 선택하세요.',
    'JOB_UNKNOWN': '비교 작업을 찾을 수 없습니다. 새로 불러오세요.',
    'JOB_ID_INVALID': '비교 작업 식별자를 확인하세요.',
    'VALIDATION_JOB_INVALID': '유효한 비교 작업을 찾을 수 없습니다. 새로 불러오세요.',
    'COMPARISON_SETTINGS_CHANGED': '고정 비교 설정이 변경되었습니다. 새로 불러온 뒤 다시 비교하세요.',
    'VALIDATION_RESULT_UNAVAILABLE': '사용할 수 있는 비교 결과가 없습니다. 작업 상태를 확인하세요.',
    'GENERATED_AUDIO_CHANGED': '생성 음성이 변경되어 요청을 중단했습니다.',
    'VALIDATION_AUDIO_INVALID': '검증된 비교 결과 WAV만 재생할 수 있습니다.',
    'AUDIO_UNKNOWN': '검증된 결과 음성을 찾을 수 없습니다.',
    'AUDIO_ID_INVALID': '음성 식별자를 확인하세요.',
    'RATING_INVALID': '직접 청취를 확인하고 세 점수를 1~5로 입력하세요.',
    'RATING_REQUIRED': '직접 청취 후 평가를 저장해야 최적 참조를 선택할 수 있습니다.',
    'LISTENING_REQUIRED': '음성을 직접 들은 뒤 청취 확인란을 선택하세요.',
    'LISTENING_RATING_REQUIRED': '직접 청취를 확인하고 세 점수를 저장한 뒤 최적 참조를 선택하세요.',
    'NOTES_INVALID': '평가 메모는 1000자 이하여야 합니다.',
    'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED': '실제 비공개 파일은 프로젝트 밖에 두어야 합니다.',
    'SYNTHETIC_ONLY': '합성 테스트 모드는 소유한 테스트 자료에만 사용할 수 있습니다.',
    'VALIDATION_ACTION_INVALID': '지원되는 평가 작업을 선택하세요.',
    'VALIDATION_PAYLOAD_INVALID': '평가 요청 형식을 확인하세요.',
}


def install_messages():
    """Allow fixed service codes through the inherited safe error boundary."""
    review.MESSAGES.update(MESSAGES)


def main(argv=None):
    install_messages()
    service = None
    exit_code = 0
    try:
        parser = review.SafeParser(description=__doc__, allow_abbrev=False, add_help=False)
        parser.add_argument('--config', type=Path, required=True)
        parser.add_argument('--recording', required=True)
        parser.add_argument('--port', type=int, default=7863)
        parser.add_argument('--synthetic', action='store_true', help='Owned fixtures only')
        args = parser.parse_args(argv)
        require(1 <= args.port <= 65535, 'ARGUMENT_INVALID')
        review.checked_id(args.recording, 'RECORDING_ID_INVALID')
        review.offline()  # Runtime process only, before service imports/config reads.
        from .validation_service import ValidationService
        service = ValidationService(args.config, args.recording, synthetic=args.synthetic)
        # start() owns a background export watch; it MUST NOT generate or approve.
        service.start()
        with review.ReviewServer(service, args.port, page_html=HTML) as server:
            print(server.origin + '/', flush=True)
            server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print('INTERRUPTED', flush=True)
    except Exception as error:
        code = review.safe_code(error)
        print('VALIDATION_FAILED' if code == 'REVIEW_FAILED' else code, flush=True)
        exit_code = 1
    finally:
        if service is not None:
            try:
                service.close()
            except Exception:
                # Cleanup failure must not leak private library/config details.
                print('VALIDATION_FAILED', flush=True)
                exit_code = 1
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

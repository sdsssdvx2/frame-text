# AGENTS.md — frame-text

이 문서는 2026-12-12 기준 코드·워크플로·설정을 읽고 적었다. 확인하지 못한 것은 '확인 못 함'으로 표시했다.

## 1. 이 저장소가 하는 일

영상 화면에 박힌 자막(하드자막)을 무료 로컬 OCR(PP-OCRv5, RapidOCR/ONNX Runtime, 선택 시 OpenVINO)로 읽어 SRT/ASS 파일로 만드는 Windows용 파이썬 도구 "Hard Subtitle Extractor"의 **공개 소스 트리**다(`pyproject.toml` 패키지 이름 `hard-subtitle-extractor`, 진입점 `hard-sub-extract`·`hard-sub-extractor-gui`·`hard-sub-selftest`). 내장 자막·옆 자막 파일·공개 웹 자막(yt-dlp)을 먼저 쓰고 없을 때만 OCR을 한다(`packaging/windows/README-KO.md`). 특정 사이트 전용 어댑터는 들어 있지 않으며, 없으면 "사이트 회차" 모드가 숨겨진다(`src/hardsub_extractor/site_adapter.py`). 저장소는 공개이고 커밋은 `Initial commit` 하나뿐이다(GitHub 저장소 설정, `git log`). 라이선스는 부여하지 않는다(`NOTICE`: "All rights reserved").

## 2. 운영 브랜치와 배포 방식

- 기본 브랜치이자 유일한 브랜치: `main` (GitHub 저장소 설정). 브랜치 보호 없음(branches API `protected: false`).
- **자동 배포·GitHub Release 없음.** 태그·릴리스·Pages 설정이 없다.
- 워크플로 69개(`.github/workflows/`). 대부분 `on: push`(모든 브랜치)지만 **모든 push 잡에 `if:` 조건이 있어 커밋 메시지에 `[hse-...]` 꼬리표가 있을 때만 실제로 돈다**. 꼬리표가 없으면 `skipped`. `pull_request` 트리거는 없다(포크 PR로는 워크플로가 돌지 않음).
- 빌드: `Windows build`(`.github/workflows/windows-build.yml`)는 수동 실행 또는 커밋 메시지 `[hse-full-ci]`/`[hse-windows-build-only]`일 때 `windows-2025`에서 테스트 → PyInstaller EXE(`HardSubtitleExtractor.spec`) → 자체검사 후 Actions 아티팩트 `HardSubtitleExtractor-Windows`로 올린다(보관 5일, 같은 파일 602–605행). 산출물은 이것뿐이다(`README.md`: "Windows build workflow (manual run)").
- 사용자 설치: `packaging/windows/Install-HSE.cmd` → `install.ps1`가 `%LOCALAPPDATA%\Programs\HardSubtitleExtractor`에 고정 버전 런타임과 함께 설치한다(`packaging/windows/README-KO.md`). 이 ZIP을 만드는 워크플로는 없다.
- 워크플로 묶음(파일 이름 기준):
  - 빌드·기본 검증: `windows-build.yml`, `ocr-acceptance.yml`(수동 실행만).
  - Windows 로컬 회귀: `windows-local-embedded-soft.yml`, `hse-real-gui-*.yml`.
  - 연구·비교 실험 `hse-*.yml` 66개. 이 중 29개는 `push.branches`가 이 저장소에 없는 연구 브랜치 하나로 묶여 있어 사실상 돌지 않는다.
- PR 대상: `main`. 병합해도 자동 배포는 없고, 병합 커밋 메시지(=PR 제목 포함)에 `[hse-...]` 꼬리표가 없으면 잡은 모두 건너뛴다.
- **이 저장소는 비공개 원본의 내보내기 결과다(2026-12-12 확인).** 원본의 내보내기 스크립트가 제외 목록에 없는 파일을 새 단일 커밋 저장소로 만든다 — 이 저장소의 `Initial commit` 하나가 그것이다. 다시 내보내면 새 단일 커밋이 되어 이 저장소 이력과 이어지지 않으므로, 덮어쓰려면 사람이 결정해야 하고 그때 이 `AGENTS.md`는 따로 다시 넣어야 한다(원본 쪽 `AGENTS.md`는 비공개 운영 정보라 내보내기에서 뺐다).
- **실제 사용자 설치는 이 저장소에서 오지 않는다.** 주인 PC의 설치본은 비공개 원본에서 손으로 묶은 설치 ZIP(2026-11-15 판)이다. 이 저장소 병합은 아무 데도 배포되지 않는다.

## 3. 로컬에서 시험 돌리는 명령

```sh
# 설치·단위 테스트 — README.md
python -m pip install -e ".[ocr]"           # OpenVINO까지: ".[ocr,accelerated]" (windows-build.yml)
PYTHONPATH=src:tools python -m unittest discover -s tests

# CI와 같은 순서(windows-build.yml / ocr-acceptance.yml)
python tools/make_synthetic_fixture.py
python tools/make_stress_fixture.py
python tools/run_unittest_suite.py
python tools/prepare_models.py              # 주의: OCR 모델을 인터넷에서 내려받음(models/manifest.json)
python tools/rapidocr_acceptance.py --assert-quality

# EXE 빌드(Windows) — windows-build.yml
pip install pyinstaller
pyinstaller --noconfirm --clean HardSubtitleExtractor.spec

# 설치 계획만 보기(Windows, 변경 없음) — packaging/windows/README-KO.md
powershell -ExecutionPolicy Bypass -File packaging/windows/install.ps1 -DryRun
```

확인 못 함: 이 공개 트리에서 테스트가 모두 통과하는지(이번에 실행하지 않았고, 이 저장소의 Actions에서 실제로 돈 실행도 없다).

## 4. 건드리면 안 되는 것

- **공개 저장소**: 커밋하는 모든 것이 공개된다. 비공개 사이트 주소·계정 이름·개인 경로·비밀값을 넣지 말 것. self-hosted 러너를 등록하거나 `pull_request_target` 트리거를 넣지 말 것(포크 PR이 러너에서 코드를 실행할 수 있게 됨).
- **사용자 PC 설치 폴더**: `install.ps1`은 기존 설치를 `<InstallDir>.backup-<시각>`으로 옮긴 뒤 교체하고, `uninstall.ps1`은 앱 폴더를, `-RemoveRuntime`이면 런타임 폴더까지 강제 삭제한다(`packaging/windows/install.ps1` 64·283–290행, `packaging/windows/uninstall.ps1` 61·67행). 사용자 데이터 `%LOCALAPPDATA%\HardSubtitleExtractor`와 영상·자막은 지우지 않도록 되어 있다(`packaging/windows/README-KO.md`).
- **실제 외부 사이트 접속**: `[hse-frozen-public-live]` 꼬리표는 실제 YouTube·WeTV에 접속하는 단계를 켠다(`windows-build.yml` "Verify frozen EXE public YouTube and WeTV subtitle acquisition"). 반복 실행하지 말 것.
- **`GITHUB_TOKEN` 쓰기 권한**: `hse-geeklink-bottom-two-qa.yml`, `hse-avl-independent-natural-qa.yml`은 `statuses: write`로 커밋 상태를 쓴다.
- 고정 SHA-256 값(`models/manifest.json`, `windows-build.yml`, `packaging/windows/install.ps1`)은 비밀값이 아니지만 바꾸면 설치·빌드 검증이 약해지거나 실패한다.
- 과금: 공개 저장소라 추정: GitHub 호스팅 표준 러너 사용은 무료다. 유료 API 호출 코드는 확인되지 않았다(OCR은 로컬).
- 비밀값: 저장소에 커밋된 비밀값은 찾지 못했다(토큰 형태 문자열 검색 결과 없음).

## 5. 되돌리는 방법

- 코드: 운영 배포가 없으므로 `git revert <커밋>` 후 `main`에 push하면 된다. 자동 재배포는 없다.
- 사용자 PC 설치: `packaging/windows/Restore-Previous-HSE.cmd`(= `uninstall.ps1 -Restore`)가 가장 최근 백업으로 되돌린다(`packaging/windows/uninstall.ps1` 5·34행 부근).
- 이전 EXE: `Windows build` 아티팩트는 5일 뒤 사라지고 릴리스가 없다. 확인 못 함: 오래된 EXE를 다시 받을 곳.

## 6. 환경 변수·시크릿 이름

GitHub 시크릿(`secrets.*`)은 쓰지 않는다(워크플로 검색 결과).

| 이름 | 어디서 쓰는지 |
|---|---|
| `HSE_SITE_ACCEPTANCE_URL` (저장소 변수 `vars.*`) | `windows-build.yml` 491–495행. 비어 있으면 해당 단계 건너뜀(같은 파일 주석: 공개 빌드는 건너뜀) |
| `github.token` → `HSE_GITHUB_STATUS_TOKEN` | `hse-geeklink-bottom-two-qa.yml`, `hse-avl-independent-natural-qa.yml` (자동 발급 토큰) |
| `HSE_FFMPEG`, `HSE_FFPROBE` | `src/hardsub_extractor/runtime_paths.py` `resolve_binary()` (`HSE_<이름>`으로 경로 덮어쓰기) |
| `HSE_SECONV`, `HSE_TESSERACT`, `HSE_TESSDATA`, `HSE_NOCR_DB` | `src/hardsub_extractor/local_image_subtitles.py` |
| `LOCALAPPDATA`, `XDG_CACHE_HOME` | 캐시 경로(`managed_seconv.py`, `managed_caption_downloader.py`, `native_vsf_assets.py`) |
| 그 밖의 `HSE_*` 다수 | 워크플로 안에서만 쓰는 작업용 변수·로그 표지. 비밀값 아님 |

## 7. 지금 실패 중인 워크플로·눈에 띄는 문제

- Actions API(2026-12-12 조회): 등록된 워크플로 69개 중 39개는 마지막 실행(2026-11-15, `main` push)이 `skipped`, 30개는 실행 기록이 없다(`ocr-acceptance.yml`과 연구 브랜치 전용 29개). **실패 중인 워크플로 없음.** 다만 이 저장소에서 실제로 테스트·빌드가 돈 적은 한 번도 없다(전체 39건 모두 `skipped`).
- 연구 브랜치 전용 워크플로 29개(예 `hse-avl-cjk.yml`, `hse-wp25-*.yml`, `hse-seconv54-*.yml`)는 이 저장소에 없는 브랜치에만 걸려 있어 죽은 설정이다(각 파일 `on.push.branches`).
- `packaging/windows/README-KO.md`는 "사이트 회차 주소" 모드와 그 사이트용 브라우저 OCR을 설명하지만, 이 공개 트리에는 사이트 어댑터가 없어 그 모드가 숨겨진다(`src/hardsub_extractor/site_adapter.py`).
- `windows-build.yml`의 `accept-preserved-frozen` 잡(626행 이후)은 러너의 `%USERPROFILE%\HSE-Runner-Outputs\...`에 예전 EXE가 있어야 하는데 GitHub 호스팅 러너에는 없으므로, 꼬리표로 실행하면 실패할 것으로 보인다(추정).
- `pyproject.toml`에 라이선스 항목이 없고 `NOTICE`는 "All rights reserved"다. 공개 저장소지만 재사용 허락은 없다.

## 8. 사람 손이 남는 곳

- **공개본 갱신**: 원본이 바뀌어도 이 저장소는 저절로 따라가지 않는다. 다시 내보내 올릴지(이력이 끊김)는 사람이 정한다.
- **라이선스**: 공개 저장소지만 재사용 허락이 없다("All rights reserved"). 라이선스를 붙일지는 주인이 정한다.
- **CI**: 꼬리표 없는 커밋은 잡이 모두 건너뛴다. 실제로 빌드·시험을 돌리려면 사람이 수동 실행하거나 꼬리표를 넣는다.
- **포크 PR**: `pull_request` 트리거가 없어 외부 PR은 검사 없이 들어온다 — 병합 전 사람이 직접 읽는다.

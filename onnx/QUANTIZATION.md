# ONNX Quantization Guide

이 문서는 ONNX 모델을 uint4 또는 int8 등으로 양자화하는 도구 사용법을 설명합니다.

## 1. 환경 설정

양자화 도구 실행을 위해 가상 환경을 생성하고 필요한 패키지를 설치해야 합니다.

```bash
# 가상 환경 생성
python3 -m venv venv

# 가상 환경 활성화
source venv/bin/activate

# 필수 패키지 설치
pip install -r requirements.txt
```

## 2. 양자화 도구 사용법 (`quantize_onnx.py`)

`quantize_onnx.py` 스크립트를 사용하여 모델을 양자화할 수 있습니다.

### 주요 옵션
- `--input`: 원본 ONNX 모델 경로 (필수)
- `--output`: 양자화된 모델을 저장할 경로 (필수)
- `--bits`: 양자화 비트 수 (4 또는 8, 기본값: 4)
- `--block-size`: 양자화 블록 크기 (기본값: 32)
- `--verify`: 양자화 후 원본 모델과 유사도 비교 테스트 수행

### 실행 예시

#### uint4 양자화 및 검증 실행
```bash
python3 quantize_onnx.py \
    --input models/ko-sroberta-multitask.onnx \
    --output models/ko-sroberta-multitask-uint4.onnx \
    --bits 4 \
    --verify
```

#### 8-bit 양자화 실행
```bash
python3 quantize_onnx.py \
    --input models/ko-sroberta-multitask.onnx \
    --output models/ko-sroberta-multitask-int8.onnx \
    --bits 8
```

## 3. 결과 해석

양자화가 완료되면 다음과 같은 정보가 출력됩니다.

1. **Size Reduction**: 모델 파일 크기가 얼마나 줄어들었는지 표시됩니다 (예: 424MB -> 150MB).
2. **Accuracy Verification**: `--verify` 옵션 사용 시, 원본 모델과 양자화 모델 간의 코사인 유사도 차이를 계산합니다.
   - `Max score difference`: 두 모델 결과값의 최대 차이.
   - `Avg score difference`: 평균 차이.
   - 일반적으로 차이가 **0.05 미만**이면 성공적으로 양자화된 것으로 간주합니다.

# Design Spec: Creating requirements.txt for ONNX Quantization

This spec outlines the creation of a `requirements.txt` file to standardize the environment for ONNX export and quantization scripts, and updates the documentation to reflect its usage.

## 1. Goal
- Provide a reproducible Python environment by pinning exact package versions from the current working `venv`.
- Simplify the installation instructions in `QUANTIZATION.md`.

## 2. Requirements
- `requirements.txt` must contain pinned versions of:
  - `torch`
  - `onnx`
  - `onnxruntime`
  - `onnxscript`
  - `onnx_ir`
  - `transformers`
  - `sentence-transformers`
  - `numpy`
- `QUANTIZATION.md` should be updated to use `pip install -r requirements.txt`.

## 3. Implementation Details

### 3.1. File: `requirements.txt`
Content (based on current `venv`):
```text
torch==2.12.0
onnx==1.21.0
onnxruntime==1.26.0
onnxscript==0.7.0
onnx_ir==0.2.1
transformers==5.11.0
sentence-transformers==5.5.1
numpy==2.4.6
```

### 3.2. File: `QUANTIZATION.md`
Update the installation command:
- From: `pip install torch onnx onnxruntime onnxscript onnx_ir transformers sentence-transformers numpy`
- To: `pip install -r requirements.txt`

## 4. Verification Plan
- Verify `requirements.txt` exists and has correct content.
- Verify `QUANTIZATION.md` contains the updated command.

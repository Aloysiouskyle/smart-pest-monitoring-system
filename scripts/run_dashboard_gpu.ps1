param(
    [string]$PythonPath
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $PythonPath) {
    $PythonPath = Join-Path $projectRoot '..\Pest_detection_project\venv_gpu\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw "GPU Python was not found at '$PythonPath'. Pass -PythonPath with the path to an existing CUDA environment."
}
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path

& $PythonPath -B -c 'import torch, streamlit, ultralytics; assert torch.cuda.is_available(), "CUDA is unavailable in this Python environment"; print("Using GPU:", torch.cuda.get_device_name(0))'
if ($LASTEXITCODE -ne 0) {
    throw 'GPU dashboard preflight failed. Check the selected Python environment.'
}

Push-Location $projectRoot
try {
    & $PythonPath -B -m streamlit run app.py
    if ($LASTEXITCODE -ne 0) {
        throw "Streamlit exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}

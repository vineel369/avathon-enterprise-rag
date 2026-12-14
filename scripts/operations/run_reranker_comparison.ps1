Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Set-Location -LiteralPath (Join-Path $PSScriptRoot '../..')
$env:HF_HUB_OFFLINE = '1'
$results = 'results/phase4/5048e25fc593545dcbf1/rerank'

foreach ($model in 'gte', 'bge') {
    $summary = Join-Path $results "$model/summary.json"
    $complete = (Test-Path -LiteralPath $summary) -and
        ((Get-Content -Raw -LiteralPath $summary | ConvertFrom-Json).state -eq 'complete')
    if (!$complete) {
        & .venv/Scripts/python.exe -u -m scripts.evaluation.evaluate_reranker --reranker $model --resume
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & .venv/Scripts/python.exe -m scripts.evaluation.summarize_rerankers
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

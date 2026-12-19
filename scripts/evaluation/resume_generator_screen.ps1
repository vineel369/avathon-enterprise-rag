param([switch]$WaitForPreviousRun, [ValidateSet(2, 4, 5)][int]$MaxRetries = 2)

$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class GeneratorPower {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
'@
$powerState = [GeneratorPower]::SetThreadExecutionState([uint32]2147483649)
if ($powerState) { Write-Output 'Windows automatic idle sleep is inhibited while this runner is active.' }
else { Write-Warning 'Windows did not grant the idle-sleep prevention request.' }
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$output = Join-Path (Get-Location) 'results/generation-screen'
New-Item -ItemType Directory -Path $output -Force | Out-Null
if ($WaitForPreviousRun) { Write-Output 'Waiting for the current evaluation runner to finish before resuming pending and failed cases.' }
do {
    try {
        $lock = [IO.File]::Open((Join-Path $output 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    } catch [IO.IOException] {
        if (-not $WaitForPreviousRun) { throw }
        Start-Sleep -Seconds 15
    }
} until ($lock)
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
$aliases = @('support-primary', 'evaluation-groq-20b', 'evaluation-groq-120b', 'evaluation-groq-qwen-27b')
$config = @{}
Get-Content .env | ForEach-Object {
    if ($_ -match '^([^#][^=]*)=(.*)$') { $config[$Matches[1]] = $Matches[2] }
}

function Set-PrivateEnv([string]$name, [string]$value) {
    $lines = @(Get-Content .env | Where-Object { $_ -notmatch ('^' + [regex]::Escape($name) + '=') })
    Set-Content -LiteralPath .env -Value ($lines + "$name=$value") -Encoding utf8
}

function Start-Gateway {
    # The service image is pinned. Skip repeat migrations only for a database with a completed history.
    $sql = 'select count(*) filter (where finished_at is not null), count(*) filter (where finished_at is null and rolled_back_at is null) from _prisma_migrations'
    $migrations = docker compose exec -T postgres psql -U $config['POSTGRES_USER'] -d $config['POSTGRES_DB'] -At -c $sql
    if ($LASTEXITCODE -eq 0 -and "$migrations" -match '^[1-9][0-9]*\|0$') {
        $env:LITELLM_DISABLE_SCHEMA_UPDATE = 'true'
        Write-Host 'Database migration history is complete; starting the pinned gateway against the existing schema.'
    } else {
        $env:LITELLM_DISABLE_SCHEMA_UPDATE = 'false'
        Write-Host 'Database migration history needs verification; retaining startup migrations.'
    }
    docker compose up -d --no-deps llm-gateway | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Unable to start LiteLLM' }
    $headers = @{ Authorization = ('Bearer ' + $config['LITELLM_MASTER_KEY']) }
    $deadline = (Get-Date).AddMinutes(20)
    do {
        try {
            $models = Invoke-RestMethod -Uri 'http://127.0.0.1:4000/v1/models' -Headers $headers -TimeoutSec 15
            if (@($aliases | Where-Object { $_ -notin $models.data.id }).Count -eq 0) {
                if ($env:LITELLM_DISABLE_SCHEMA_UPDATE -eq 'true') { Set-PrivateEnv 'LITELLM_DISABLE_SCHEMA_UPDATE' 'true' }
                return $headers
            }
        } catch { }
        Start-Sleep -Seconds 15
    } while ((Get-Date) -lt $deadline)
    throw 'LiteLLM startup deadline expired without all four model routes.'
}

try {
    if (-not $config['GROQ_API_KEY']) { throw 'Configure GROQ_API_KEY in .env' }
    if (-not (Test-Path (Join-Path $output 'manifest.json'))) {
        Write-Output 'Preparing the frozen development contexts.'
        docker compose stop llm-gateway | Out-Host
        docker compose up -d qdrant | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'Unable to start Qdrant' }
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            & $python -u -m scripts.evaluation.compare_generators --prepare
            if ($LASTEXITCODE -eq 0) { break }
            Start-Sleep -Seconds 30
        }
        if (-not (Test-Path (Join-Path $output 'manifest.json'))) { throw 'Context preparation failed; saved progress is preserved.' }
    }
    # Generation reads only the frozen passages. Release Qdrant's RAM during gateway startup and screening.
    docker compose stop qdrant | Out-Host
    $headers = Start-Gateway
    if (-not $config['GENERATION_EVAL_API_KEY']) {
        $body = @{ models = $aliases; key_alias = 'generator-development-screen' } | ConvertTo-Json
        $key = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:4000/key/generate' -Headers $headers -ContentType 'application/json' -Body $body -TimeoutSec 60
        if (-not $key.key) { throw 'LiteLLM did not return an evaluation key' }
        Set-PrivateEnv 'GENERATION_EVAL_API_KEY' $key.key
    }
    Write-Output 'Starting or resuming the four model runs.'
    & $python -u -m scripts.evaluation.compare_generators --all --max-retries $MaxRetries
    if ($LASTEXITCODE -ne 0) { throw 'Generator comparison interrupted; saved progress is preserved.' }
} finally {
    docker compose up -d qdrant | Out-Host
    # Also restore the gateway when preparation fails before gateway startup.
    docker compose up -d --no-deps llm-gateway | Out-Host
    $lock.Dispose()
    [void][GeneratorPower]::SetThreadExecutionState([uint32]2147483648)
}

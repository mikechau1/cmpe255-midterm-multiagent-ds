param(
    [switch]$RebuildCanonical
)

$ErrorActionPreference = "Stop"
$env:PYTHONHASHSEED = "0"

function Invoke-Checked {
    param(
        [Parameter(Mandatory=$true)][string]$Label,
        [Parameter(Mandatory=$true)][scriptblock]$Command
    )
    Write-Host "==> $Label"
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($Label) with exit code $LASTEXITCODE"
    }
}

Invoke-Checked "1/7 Installing dependencies & editable package" {
    python -m pip install -r requirements.txt -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python -m pip install -e . --no-build-isolation --no-deps -q
}

Invoke-Checked "2/7 Validating project-local SKILL.md library" {
    python -m dsagent skills validate
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python -m dsagent skills index
}

Invoke-Checked "3/7 Running full pytest suite (unit + 12 adversarial + e2e smoke & determinism)" {
    python -m pytest -q
}

if ($RebuildCanonical) {
    Write-Host "==> Resetting artifacts/ and memory/case_bank.jsonl for clean canonical rebuild"
    if (Test-Path "artifacts") { Remove-Item -Recurse -Force "artifacts" }
    if (Test-Path "memory/case_bank.jsonl") { Remove-Item -Force "memory/case_bank.jsonl" }

    Invoke-Checked "4/7 Running adversarial red-team verification suite (pre-report)" {
        python -m dsagent redteam
    }

    Invoke-Checked "5/7 Running canonical end-to-end pipeline on UCI Adult Income" {
        python -m dsagent run --config configs/experiment.yaml
    }
} else {
    Invoke-Checked "4/7 Running adversarial red-team verification suite" {
        python -m dsagent redteam
    }
    Write-Host "==> 5/7 Skipping canonical re-run to preserve single-read ledger (pass -RebuildCanonical to rebuild from scratch)"
}

Invoke-Checked "6/7 Verifying cryptographic & anti-reward-hacking invariants" {
    python -m dsagent verify --artifacts artifacts --reports reports --config configs/experiment.yaml
}

Invoke-Checked "7/7 Building architecture diagram & running submission hygiene check" {
    python scripts/draw_architecture.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python scripts/verify_submission.py
}

Write-Host "ALL CHECKS PASSED."

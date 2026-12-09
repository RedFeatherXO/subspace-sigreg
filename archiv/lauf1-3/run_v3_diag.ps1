# Diagnosis night (Lauf 3): three jitter strengths, run one after another.
# Each run writes results_v3_jsXXX/ plus results_v3_jsXXX_stdout.log / _stderr.log.
# Re-running this script resumes: run_all skips finished runs.
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$jobs = @(
    @{ js = "0.05"; out = "results_v3_js005" },
    @{ js = "0.15"; out = "results_v3_js015" },
    @{ js = "0.30"; out = "results_v3_js030" }
)

foreach ($j in $jobs) {
    $argList = "-m jepa_subspace.run_all --preset v3 --amp --steps 5600 --seeds 0 1 --conditions baseline split_uniform --jitter-step $($j.js) --out $($j.out)"
    Add-Content -Path "run_v3_diag.log" -Value "$(Get-Date -Format s) start $($j.out): $argList"
    $p = Start-Process -FilePath $py -ArgumentList $argList -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$($j.out)_stdout.log" -RedirectStandardError "$($j.out)_stderr.log"
    Add-Content -Path "run_v3_diag.log" -Value "$(Get-Date -Format s) end $($j.out): exit $($p.ExitCode)"
}
Add-Content -Path "run_v3_diag.log" -Value "$(Get-Date -Format s) all done"

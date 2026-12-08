# One-click reproduction of the whole prototype.
#   pwsh -File run_all.ps1            # everything
#   pwsh -File run_all.ps1 -SkipLong  # tests + phase 0 + phase 1 only
param(
    [switch]$SkipLong
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "virtualenv not found at $py - see README (python -m venv .venv; pip install -e .)"
}

function Invoke-Step($name, $arguments) {
    Write-Host "=== $name ===" -ForegroundColor Cyan
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $py @arguments
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
    Write-Host ("=== {0} done in {1:N1}s ===" -f $name, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
}

Invoke-Step "unit tests"        @("-m", "pytest", "-q", "tests")
Invoke-Step "phase 0 checks"    @("-m", "experiments.exp00_phase0_tests")
Invoke-Step "phase 1 (1D)"      @("-m", "experiments.exp01_1d_overlap", "--config", "configs/exp01.yaml")
Invoke-Step "phase 7 (factors)" @("-m", "experiments.exp07_factor_isolation", "--config", "configs/exp07.yaml")
Invoke-Step "phase 8 (routing)" @("-m", "experiments.exp08_budget_routing", "--config", "configs/exp08.yaml")
Invoke-Step "phase 11 (timing)" @("-m", "experiments.exp11_timing_breakdown", "--config", "configs/exp11.yaml")
Invoke-Step "phase 12 (replay)" @("-m", "experiments.exp12_phase4_replay", "--config", "configs/exp12.yaml")
if (-not $SkipLong) {
    Invoke-Step "phase 2 (2D)"      @("-m", "experiments.exp02_2d_synthetic", "--config", "configs/exp02.yaml")
    Invoke-Step "popping study"     @("-m", "experiments.exp03_camera_path", "--config", "configs/exp03.yaml")
    Invoke-Step "phase 3 (optim)"   @("-m", "experiments.exp04_tiny_optimization", "--config", "configs/exp04.yaml")
    Invoke-Step "budget sweep"      @("-m", "experiments.exp05_budget_sweep", "--config", "configs/exp05.yaml")
    Invoke-Step "phase 9 (scale)"   @("-m", "experiments.exp09_scale_sweep", "--config", "configs/exp09.yaml")
    Invoke-Step "phase 10 (equal budget)" @("-m", "experiments.exp10_equal_budget_optimization", "--config", "configs/exp10.yaml")
    Invoke-Step "analysis"          @("-m", "experiments.exp06_analysis")
    Invoke-Step "analysis v0.2"     @("-m", "experiments.exp13_analysis")
    Invoke-Step "phase 16 baseline"   @("-m", "experiments.exp16_selective_training", "--config", "configs/exp16.yaml")
    Invoke-Step "phase 17 scale"      @("-m", "experiments.exp17_long_training", "--config", "configs/exp17.yaml")
    Invoke-Step "phase 18 refresh"    @("-m", "experiments.exp18_risk_refresh", "--config", "configs/exp18.yaml")
    Invoke-Step "phase 19 eq-sample"  @("-m", "experiments.exp19_equal_sample_training", "--config", "configs/exp19.yaml")
    Invoke-Step "phase 20 eq-wallclock" @("-m", "experiments.exp20_equal_wallclock_training", "--config", "configs/exp20.yaml")
    Invoke-Step "phase 21 gradient"   @("-m", "experiments.exp21_gradient_alignment", "--config", "configs/exp21.yaml")
    Invoke-Step "phase 22 replay"     @("-m", "experiments.exp22_replay_training", "--config", "configs/exp22.yaml")
    Invoke-Step "phase 31 consistency" @("-m", "experiments.exp31_renderer_consistency", "--config", "configs/exp31.yaml")
    Invoke-Step "phase 32 renderer ablation" @("-m", "experiments.exp32_fast_renderer_ablation", "--config", "configs/exp32.yaml")
    Invoke-Step "phase 33 appearance" @("-m", "experiments.exp33_appearance_branch", "--config", "configs/exp33.yaml")
    Invoke-Step "phase 34 trade-off" @("-m", "experiments.exp34_geometry_appearance_tradeoff", "--config", "configs/exp34.yaml")
    Invoke-Step "phase 35 scale" @("-m", "experiments.exp35_long_scale_validation", "--config", "configs/exp35.yaml")
    Invoke-Step "phase 36 replay" @("-m", "experiments.exp36_standard_replay", "--config", "configs/exp36.yaml")
    Invoke-Step "phase 23 continuity" @("-m", "experiments.exp23_continuity_sweep", "--config", "configs/exp23.yaml")
    Invoke-Step "phase 24 surface limit" @("-m", "experiments.exp24_surface_limit", "--config", "configs/exp24.yaml")
    Invoke-Step "phase 25 gradient"   @("-m", "experiments.exp25_gradient_continuity", "--config", "configs/exp25.yaml")
    Invoke-Step "phase 26 transition" @("-m", "experiments.exp26_transition_stability", "--config", "configs/exp26.yaml")
    Invoke-Step "phase 27 continuous optim" @("-m", "experiments.exp27_continuous_optimization", "--config", "configs/exp27.yaml")
    Invoke-Step "phase 28 scale"      @("-m", "experiments.exp28_scale_sweep", "--config", "configs/exp28.yaml")
    Invoke-Step "phase 29 replay"     @("-m", "experiments.exp29_real_replay", "--config", "configs/exp29.yaml")
}
Write-Host "all selected experiments finished" -ForegroundColor Green

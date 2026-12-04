# Sequential full-400 evals: ablation=cd then prefix_cd, then compare.
$ErrorActionPreference = "Stop"
Set-Location E:\Essay\source_code\evidence_prefix

$seed = 20261126
$common = @(
  "--split", "object_relation",
  "--num-questions", "400",
  "--seed", "$seed",
  "--action-backend", "xclip",
  "--detect-conf", "0.25",
  "--cd-alpha", "1.0",
  "--cd-beta", "0.1"
)

Write-Host "=== START ablation=cd ==="
python -u run_evidence_prefix_eval.py @common `
  --ablation cd `
  --out-dir E:\Essay\result\video_hallucer\object_relation\cd_s2a_full_s20261126
if ($LASTEXITCODE -ne 0) { throw "cd eval failed: $LASTEXITCODE" }

Write-Host "=== START ablation=prefix_cd ==="
python -u run_evidence_prefix_eval.py @common `
  --ablation prefix_cd `
  --out-dir E:\Essay\result\video_hallucer\object_relation\prefix_cd_s2a_full_s20261126
if ($LASTEXITCODE -ne 0) { throw "prefix_cd eval failed: $LASTEXITCODE" }

Write-Host "=== COMPARE ==="
python -u compare_ablation_full400.py `
  --cd-json E:\Essay\result\video_hallucer\object_relation\cd_s2a_full_s20261126\results.json `
  --prefix-cd-json E:\Essay\result\video_hallucer\object_relation\prefix_cd_s2a_full_s20261126\results.json `
  --out E:\Essay\result\video_hallucer\object_relation\ablation_compare_s2a_full_s20261126.json

Write-Host "=== ALL DONE ==="

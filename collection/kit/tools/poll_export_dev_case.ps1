param(
    [Parameter(Mandatory=$true)][string]$HostName,
    [Parameter(Mandatory=$true)][int]$Port,
    [Parameter(Mandatory=$true)][string]$UserName,
    [Parameter(Mandatory=$true)][string]$KeyPath,
    [Parameter(Mandatory=$true)][string]$RemoteDevDir,
    [Parameter(Mandatory=$true)][string]$CaseId,
    [Parameter(Mandatory=$true)][string]$LocalDevDir,
    [Parameter(Mandatory=$true)][int]$VastInstanceId,
    [string]$VastCliPath = 'vastai'
)
$ErrorActionPreference = 'Stop'
$sshArgs = @('-i', $KeyPath, '-p', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
$scpArgs = @('-i', $KeyPath, '-P', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
$target = "$UserName@$HostName"
$stateRemote = "$RemoteDevDir/fault-smoke/case-status/state.json"
$failureSince = $null
while ($true) {
    try {
        $raw = & ssh @sshArgs $target "cat '$stateRemote'" 2>&1
        if ($LASTEXITCODE -ne 0) { throw 'SSH poll failed' }
    } catch {
        if ($null -eq $failureSince) { $failureSince = Get-Date }
        if (((Get-Date) - $failureSince).TotalMinutes -ge 45) {
            & $VastCliPath stop instance $VastInstanceId | Out-Null
            throw 'SSH unavailable for 45 minutes; instance stop requested.'
        }
        Start-Sleep -Seconds 10
        continue
    }
    $failureSince = $null
    $state = ($raw -join "`n") | ConvertFrom-Json
    $caseState = $state.$CaseId
    if ($null -eq $caseState) { Start-Sleep -Seconds 10; continue }
    if ($caseState.status -eq 'done') { break }
    if ($caseState.status -ne 'running') { throw "DEV case has state '$($caseState.status)'; inspect, do not repeat." }
    Start-Sleep -Seconds 10
}
$remoteCase = "$RemoteDevDir/fault-smoke/$CaseId"
$localCase = Join-Path $LocalDevDir "fault-smoke\$CaseId"
New-Item -ItemType Directory -Force -Path (Split-Path $localCase) | Out-Null
& scp @scpArgs -r "${target}:$remoteCase" $localCase
if ($LASTEXITCODE -ne 0) { throw 'DEV data transfer failed; keep VM and retry.' }
$resultPath = Join-Path $localCase 'dev-result.json'
$localHash = (Get-FileHash -LiteralPath $resultPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne [string]$caseState.result_sha256) { throw 'DEV result SHA-256 mismatch.' }
Write-Output "dev-export-verified:${CaseId}:${localHash}:injection_reverted=$($caseState.injection_reverted):gate_valid=$($caseState.gate_valid)"

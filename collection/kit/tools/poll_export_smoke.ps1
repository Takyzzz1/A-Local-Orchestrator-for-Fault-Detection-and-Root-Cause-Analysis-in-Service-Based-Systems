param(
    [Parameter(Mandatory=$true)][string]$HostName,
    [Parameter(Mandatory=$true)][int]$Port,
    [Parameter(Mandatory=$true)][string]$UserName,
    [Parameter(Mandatory=$true)][string]$KeyPath,
    [Parameter(Mandatory=$true)][string]$RemoteDevDir,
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
$remoteOut = "$RemoteDevDir/smoke-current"
$failureSince = $null
while ($true) {
    try {
        $raw = & ssh @sshArgs $target "cat '$remoteOut/state.json'" 2>&1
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
    if ($state.status -eq 'done') { break }
    if ($state.status -eq 'fail-stop') { throw 'Detached smoke failed; inspect runner.log and do not rerun blindly.' }
    Start-Sleep -Seconds 10
}
$localOut = Join-Path $LocalDevDir 'smoke-current'
New-Item -ItemType Directory -Force -Path $LocalDevDir | Out-Null
& scp @scpArgs -r "${target}:$remoteOut" $LocalDevDir
if ($LASTEXITCODE -ne 0) { throw 'Smoke export failed; keep VM and retry.' }
$localHash = (Get-FileHash -LiteralPath (Join-Path $localOut 'result.json') -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne [string]$state.result_sha256) { throw 'Smoke result SHA-256 mismatch.' }
Write-Output "smoke-export-verified:${localHash}"

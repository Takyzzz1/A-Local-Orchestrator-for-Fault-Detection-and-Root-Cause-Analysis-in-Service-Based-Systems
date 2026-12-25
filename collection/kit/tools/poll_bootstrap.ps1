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
$stateRemote = "$RemoteDevDir/bootstrap-state.json"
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
    if ($state.status -eq 'done') { break }
    if ($state.status -eq 'fail-stop') { throw "Bootstrap failed with exit $($state.exit_code); inspect log before retry." }
    Start-Sleep -Seconds 10
}
New-Item -ItemType Directory -Force -Path $LocalDevDir | Out-Null
& scp @scpArgs "${target}:$RemoteDevDir/bootstrap-state.json" (Join-Path $LocalDevDir 'bootstrap-state.json')
if ($LASTEXITCODE -ne 0) { throw 'Bootstrap state transfer failed.' }
& scp @scpArgs "${target}:$RemoteDevDir/bootstrap-run.log" (Join-Path $LocalDevDir 'bootstrap-run.log')
if ($LASTEXITCODE -ne 0) { throw 'Bootstrap log transfer failed.' }
Write-Output 'bootstrap-complete-and-logs-fetched'

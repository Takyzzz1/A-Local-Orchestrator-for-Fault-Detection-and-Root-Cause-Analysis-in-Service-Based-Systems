param(
    [Parameter(Mandatory=$true)][string]$HostName,
    [Parameter(Mandatory=$true)][int]$Port,
    [Parameter(Mandatory=$true)][string]$UserName,
    [Parameter(Mandatory=$true)][string]$KeyPath,
    [Parameter(Mandatory=$true)][string]$RemoteRoot,
    [Parameter(Mandatory=$true)][string]$RemoteDevDir,
    [Parameter(Mandatory=$true)][string]$LocalDevDir,
    [Parameter(Mandatory=$true)][string]$CaseId,
    [Parameter(Mandatory=$true)][ValidateSet('CPU','MEM','DELAY','LOSS')][string]$Fault,
    [ValidateSet('frontend','search','geo','rate','profile','reservation','user')][string]$Service = 'geo',
    [Parameter(Mandatory=$true)][int]$VastInstanceId,
    [string]$VastCliPath = 'vastai'
)
$ErrorActionPreference = 'Stop'
if ($CaseId -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid case ID.' }
$vastUser = & $VastCliPath show user --raw | ConvertFrom-Json
if ([double]$vastUser.credit -lt 0.20) { throw 'Credit is below USD 0.20; refusing to start a DEV case.' }
$sshArgs = @('-i', $KeyPath, '-p', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
$target = "$UserName@$HostName"
$launcher = "$RemoteRoot/collection/kit/tools/detached_dev_runner.sh"
$command = "bash '$launcher' '$CaseId' '$Fault' '$RemoteDevDir' '$Service'"
& ssh @sshArgs $target $command
if ($LASTEXITCODE -ne 0) { throw 'Detached DEV runner refused or failed to launch.' }
$poller = Join-Path $PSScriptRoot 'poll_export_dev_case.ps1'
& $poller -HostName $HostName -Port $Port -UserName $UserName -KeyPath $KeyPath `
    -RemoteDevDir $RemoteDevDir -CaseId $CaseId -LocalDevDir $LocalDevDir `
    -VastInstanceId $VastInstanceId -VastCliPath $VastCliPath

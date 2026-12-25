param(
    [Parameter(Mandatory=$true)][string]$HostName,
    [Parameter(Mandatory=$true)][int]$Port,
    [Parameter(Mandatory=$true)][string]$UserName,
    [Parameter(Mandatory=$true)][string]$KeyPath,
    [Parameter(Mandatory=$true)][string]$RemoteRoot,
    [Parameter(Mandatory=$true)][string]$RemoteCampaign,
    [Parameter(Mandatory=$true)][string]$LocalCampaign,
    [Parameter(Mandatory=$true)][string]$CaseId,
    [Parameter(Mandatory=$true)][string]$PlanJson,
    [Parameter(Mandatory=$true)][string]$RecipientPubFile,
    [Parameter(Mandatory=$true)][int]$VastInstanceId,
    [string]$VastCliPath = 'vastai'
)
$ErrorActionPreference = 'Stop'
if ($CaseId -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Invalid case ID.' }
$vastUser = & $VastCliPath show user --raw | ConvertFrom-Json
$credit = [double]$vastUser.credit
if ($credit -lt 0.20) { throw "Credit is below USD 0.20; refusing to start $CaseId." }

$sshArgs = @('-i', $KeyPath, '-p', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
$scpArgs = @('-i', $KeyPath, '-P', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
$target = "$UserName@$HostName"
$remotePlanDir = "$RemoteRoot/official-plans"
$remotePlan = "$remotePlanDir/$CaseId.json"
$remoteRecipient = "$RemoteRoot/age-recipient.pub"
& ssh @sshArgs $target "mkdir -p '$remotePlanDir' '$RemoteCampaign'"
if ($LASTEXITCODE -ne 0) { throw 'Cannot create remote pilot directories.' }
& scp @scpArgs $PlanJson "${target}:$remotePlan"
if ($LASTEXITCODE -ne 0) { throw 'Plan upload failed.' }
& scp @scpArgs $RecipientPubFile "${target}:$remoteRecipient"
if ($LASTEXITCODE -ne 0) { throw 'Public recipient upload failed.' }
$launcher = "$RemoteRoot/collection/kit/tools/detached_runner.sh"
$command = "bash '$launcher' '$remotePlan' '$RemoteCampaign' '$remoteRecipient'"
& ssh @sshArgs $target $command
if ($LASTEXITCODE -ne 0) { throw 'Detached runner did not launch; inspect state before retrying.' }

$poller = Join-Path $PSScriptRoot 'poll_export_case.ps1'
& $poller -HostName $HostName -Port $Port -UserName $UserName -KeyPath $KeyPath `
    -RemoteCampaign $RemoteCampaign -CaseId $CaseId -LocalCampaign $LocalCampaign `
    -VastInstanceId $VastInstanceId -VastCliPath $VastCliPath
if ($LASTEXITCODE -ne 0) { throw 'Case poll/export did not complete cleanly.' }

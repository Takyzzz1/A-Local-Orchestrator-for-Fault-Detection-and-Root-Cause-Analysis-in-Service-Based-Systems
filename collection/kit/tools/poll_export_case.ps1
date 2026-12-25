param(
    [Parameter(Mandatory=$true)][string]$HostName,
    [Parameter(Mandatory=$true)][int]$Port,
    [Parameter(Mandatory=$true)][string]$UserName,
    [Parameter(Mandatory=$true)][string]$KeyPath,
    [Parameter(Mandatory=$true)][string]$RemoteCampaign,
    [Parameter(Mandatory=$true)][string]$CaseId,
    [Parameter(Mandatory=$true)][string]$LocalCampaign,
    [Parameter(Mandatory=$true)][int]$VastInstanceId,
    [string]$VastCliPath = 'vastai'
)
$ErrorActionPreference = 'Stop'
$sshArgs = @('-i', $KeyPath, '-p', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
$target = "$UserName@$HostName"
$statusRemote = "$RemoteCampaign/case-status/state.json"
$failureSince = $null
$caseState = $null
while ($true) {
    try {
        $raw = & ssh @sshArgs $target "cat '$statusRemote'" 2>&1
        if ($LASTEXITCODE -ne 0) { throw 'SSH poll failed' }
    } catch {
        if ($null -eq $failureSince) { $failureSince = Get-Date }
        if (((Get-Date) - $failureSince).TotalMinutes -ge 45) {
            & $VastCliPath stop instance $VastInstanceId | Out-Null
            throw 'SSH unavailable for 45 minutes; instance stop requested per amendment.'
        }
        Start-Sleep -Seconds 10
        continue
    }
    $failureSince = $null
    $state = ($raw -join "`n") | ConvertFrom-Json
    $caseState = $state.$CaseId
    if ($null -eq $caseState) { Start-Sleep -Seconds 10; continue }
    if ($caseState.status -in @('done-valid', 'done-invalid')) { break }
    if ($caseState.status -notin @('running')) {
        throw "Case stopped with state '$($caseState.status)'; inspect remote logs, do not relaunch."
    }
    Start-Sleep -Seconds 10
}

New-Item -ItemType Directory -Force -Path $LocalCampaign | Out-Null
$remoteArchive = "$RemoteCampaign/archives/$CaseId.zip"
$localArchive = Join-Path $LocalCampaign "archives\$CaseId.zip"
New-Item -ItemType Directory -Force -Path (Split-Path $localArchive) | Out-Null
$remoteManifest = "$RemoteCampaign/cases/$CaseId/case_manifest.json"
$localCase = Join-Path $LocalCampaign "cases\$CaseId"
New-Item -ItemType Directory -Force -Path $localCase | Out-Null
$remoteChain = "$RemoteCampaign/manifest_chain.jsonl"
$chainTemp = Join-Path $LocalCampaign 'manifest_chain.jsonl.incoming'
$scpArgs = @('-i', $KeyPath, '-P', "$Port", '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
    '-o', 'ServerAliveCountMax=6')
& scp @scpArgs "${target}:$remoteArchive" $localArchive
if ($LASTEXITCODE -ne 0) { throw 'Archive transfer failed; keep VM and retry transfer.' }
$localHash = (Get-FileHash -LiteralPath $localArchive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($localHash -ne [string]$caseState.archive_sha256) { throw 'Local archive SHA-256 differs from remote case state.' }
$remoteHashLine = & ssh @sshArgs $target "sha256sum '$remoteArchive'" 2>&1
if ($LASTEXITCODE -ne 0) { throw 'Could not read remote archive hash; keep VM and retry.' }
$remoteHash = ([string]$remoteHashLine -split '\s+')[0].ToLowerInvariant()
if ($localHash -ne $remoteHash) { throw 'Local archive SHA-256 differs from direct remote sha256sum.' }
& scp @scpArgs "${target}:$remoteManifest" (Join-Path $localCase 'case_manifest.json')
if ($LASTEXITCODE -ne 0) { throw 'Manifest transfer failed; keep VM and retry transfer.' }
Expand-Archive -LiteralPath $localArchive -DestinationPath $localCase -Force
& scp @scpArgs "${target}:$remoteChain" $chainTemp
if ($LASTEXITCODE -ne 0) { throw 'Chain transfer failed; keep VM and retry transfer.' }
Move-Item -LiteralPath $chainTemp -Destination (Join-Path $LocalCampaign 'manifest_chain.jsonl') -Force
python -m collection.kit.verify_chain $LocalCampaign
if ($LASTEXITCODE -ne 0) { throw 'Local manifest chain verification failed; keep VM.' }
Write-Output "export-verified:${CaseId}:${localHash}:$($caseState.status)"

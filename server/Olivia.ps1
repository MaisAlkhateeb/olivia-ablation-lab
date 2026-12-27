#Requires -Version 5.1
<#
.SYNOPSIS
Manage Olivia on a Linux GPU server from Windows PowerShell.
.EXAMPLE
.\Olivia.ps1 Check
.\Olivia.ps1 Start
.\Olivia.ps1 Status
.\Olivia.ps1 Finish
.\Olivia.ps1 Download
#>
[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [ValidateSet('Check','Start','Status','Log','Finish','Download','Smoke','Plan')]
    [string]$Action = 'Check',
    [ValidatePattern('^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$')]
    [string]$Server = 'server2',
    [ValidatePattern('^(auto|[0-9]+)$')]
    [string]$Gpu = 'auto',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')]
    [string]$Study = 'pilot192',
    [string[]]$Variants = @('baseline','lambda_010'),
    [string[]]$Datasets = @('ETTh2'),
    [int[]]$Horizons = @(192),
    [string[]]$Settings = @('full'),
    [int[]]$Seeds = @(2021),
    [ValidateRange(1,65536)][int]$Batch = 2048,
    [ValidateRange(1,65536)][int]$EvalBatch = 512,
    [ValidateRange(1,1000)][int]$Attempt = 1,
    [switch]$UseExisting,
    [ValidateSet('original','grouped')][string]$Model = 'original',
    [string]$OutDir = (Get-Location).Path
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Action = $Action.ToLowerInvariant()
$Model = $Model.ToLowerInvariant()
$Gpu = $Gpu.ToLowerInvariant()
$Remote = 'Mais/Olivia_Server'
function Invoke-OliviaSsh([string]$Command) {
    & ssh -T $Server $Command
    if ($LASTEXITCODE -ne 0) { throw "SSH or Olivia failed (exit $LASTEXITCODE). See the message above." }
}
function Copy-OliviaFile([string]$From, [string]$To) {
    & scp $From $To
    if ($LASTEXITCODE -ne 0) { throw "File transfer failed (exit $LASTEXITCODE)." }
}
function Join-OliviaValues([string[]]$Values) {
    $value = $Values -join ','
    if ($value -cnotmatch '^[a-zA-Z0-9_]+(,[a-zA-Z0-9_]+)*$') { throw 'Use comma-separated names or numbers without spaces.' }
    return $value
}
foreach ($tool in @('ssh','scp')) {
    if (-not (Get-Command $tool -CommandType Application -ErrorAction SilentlyContinue)) { throw "Windows OpenSSH client required for $tool." }
}
$Extra = ''
if ($Action -in @('start','plan','smoke')) {
    $Extra = " --variants $(Join-OliviaValues $Variants) --datasets $(Join-OliviaValues $Datasets) --horizons $(Join-OliviaValues $Horizons) --settings $(Join-OliviaValues $Settings) --seeds $(Join-OliviaValues $Seeds) --attempt $Attempt --batch $Batch --eval-batch $EvalBatch"
    if ($UseExisting) { $Extra += ' --existing' }
}
if ($Action -in @('check','start','plan','smoke')) {
    $bundle = Join-Path $PSScriptRoot 'olivia-server.tar.gz'
    $temporary = $false
    if (-not (Test-Path -LiteralPath $bundle -PathType Leaf)) {
        # Running directly from the project's server/ folder.
        $project = Split-Path -Parent $PSScriptRoot
        if (-not (Test-Path (Join-Path $project 'olivia_lab/bootstrap.py'))) { throw 'Extract the complete release or run from the GitHub project.' }
        $bundle = Join-Path ([IO.Path]::GetTempPath()) ("olivia-" + [guid]::NewGuid().ToString('N') + ".tar.gz")
        $temporary = $true
        $files = @(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'files.txt'))
        foreach ($name in $files) {
            if ($name -notmatch '^(requirements\.txt|(?:upstream|olivia_lab|tests|references|server)/[a-zA-Z0-9_./-]+)$' -or $name.Contains('..')) { throw 'Unexpected package file.' }
        }
        & tar -czf $bundle -C $project @files
        if ($LASTEXITCODE -ne 0) { throw 'Could not package the source. Use the portable archive.' }
    }
    try {
        $sha = (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash.ToLowerInvariant()
        $incoming = "olivia-" + [guid]::NewGuid().ToString('N') + ".tar.gz"
        Copy-OliviaFile $bundle ("${Server}:" + $incoming)
        $install = 'set -eu; umask 077; src=$HOME/{0}; trap ''rm -f $src'' EXIT; printf ''%s  %s\n'' {1} $src | sha256sum -c -; mkdir -p Mais/Olivia_Server/releases; cd Mais/Olivia_Server; if [ ! -f releases/{1}/.complete ]; then tmp=$(mktemp -d releases/incoming.XXXXXXXX); tar -xzf "$src" --no-same-owner -C "$tmp"; test -f "$tmp/server/driver.py"; touch "$tmp/.complete"; mv -T "$tmp" releases/{1}; fi' -f $incoming,$sha
        Invoke-OliviaSsh $install
        $code = "releases/$sha"
    } finally {
        if ($temporary) { Remove-Item -LiteralPath $bundle -ErrorAction SilentlyContinue }
    }
} else {
    # The worker records the exact installed release. Monitoring and evaluation use it.
    $code = "jobs/$Model/$Study/code"
}
$cmd = "cd $Remote && python3 -u $code/server/driver.py $Action --study $Study --model $Model --gpu $Gpu$Extra"
Invoke-OliviaSsh $cmd
if ($Action -eq 'download') {
    [void][IO.Directory]::CreateDirectory($OutDir)
    $tag = [guid]::NewGuid().ToString('N').Substring(0,8)
    $local = Join-Path $OutDir ("Olivia_" + $Model + "_" + $Study + "_" + $tag + ".zip")
    Copy-OliviaFile ("${Server}:$Remote/jobs/$Model/$Study/results.zip") $local
    Write-Output "Saved $local"
}

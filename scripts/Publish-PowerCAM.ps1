#Requires -Version 5.1
<#
Build a PowerCAM overlay without modifying the installed application.
No arguments needed for the standard workspace. Only the default release is replaced.
#>
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()][string]$PowerCAMProject,
    [ValidateNotNullOrEmpty()][string]$Tools,
    [ValidateNotNullOrEmpty()][string]$Output,
    [string]$MSBuild = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\MSBuild.exe",
    [ValidateRange(1,8)][int]$Jobs = 2
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$workspace = Split-Path -Parent (Split-Path -Parent $root)
$work = Join-Path $workspace 'gu\1201\_fp_embed_work'
$defaultOutput = Join-Path $work 'PowerCAM-FeatProp-x64'
if (-not $PowerCAMProject) {
    $PowerCAMProject = Join-Path $workspace 'agent_design\PowerCAM 2019.3.1.0F\PowerCAM 2019.3.1.0F\PowerCAM\PowerCAM.vbproj'
}
if (-not $Tools) { $Tools = Join-Path $work 'tools' }
if (-not $Output) { $Output = $defaultOutput }
$project = (Resolve-Path -LiteralPath $PowerCAMProject).Path
$folder = Split-Path -Parent $project
$Tools = (Resolve-Path -LiteralPath $Tools).Path
$Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output).TrimEnd('\')
if ((Split-Path -Leaf $project) -ne 'PowerCAM.vbproj') { throw 'Expected PowerCAM.vbproj' }
if (-not (Test-Path -LiteralPath $MSBuild -PathType Leaf)) { throw 'Specify the full path to MSBuild.exe.' }
$stage = "$Output.staging"
$compiled = "$Output.msbuild"
$previous = "$Output.previous"
if (Test-Path -LiteralPath $previous) { throw "Check the interrupted release before continuing: $previous" }
if (Test-Path -LiteralPath $Output) {
    if ($Output -ne $defaultOutput) { throw 'Custom output must be a new folder.' }
    $allowed = 'FeatProp','PowerCAM.exe','PowerCAM.pdb','PowerCAM.xml','Python.Runtime.dll'
    if ((Get-ChildItem -LiteralPath $Output -Force | Where-Object { $_.Name -notin $allowed }) -or
        -not (Test-Path -LiteralPath "$Output\FeatProp\manifest.json" -PathType Leaf) -or
        -not (Test-Path -LiteralPath "$Output\PowerCAM.exe" -PathType Leaf)) {
        throw "Expected only the generated PowerCAM overlay in $Output"
    }
}
if (Test-Path -LiteralPath $compiled) {
    if ($Output -ne $defaultOutput -or ((Get-Item -LiteralPath $compiled).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Check the build directory: $compiled"
    }
}

# Never recurse into a link or a path outside the two transient build folders.
function Remove-OverlayScratch([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force
    if ($item.FullName -notin @($stage, $previous) -or -not $item.PSIsContainer -or
        ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $item.FullName -Force -Recurse -Attributes ReparsePoint)) {
        throw "Unsafe scratch directory: $Path"
    }
    Remove-Item -LiteralPath $item.FullName -Recurse -Force
}

Write-Host "Project: $project"
Write-Host "Tools:   $Tools"
Write-Host "Output:  $Output"
# Create atomically. A second build must not share the staging directory.
New-Item -ItemType Directory -Path $stage | Out-Null
$published = $false
try {
    & (Join-Path $root 'python\python.exe') -B (Join-Path $PSScriptRoot 'build_powercam.py') --tools $Tools --out $stage --jobs $Jobs
    if ($LASTEXITCODE) { throw 'PYD build or import verification failed.' }

    $refs = Join-Path (Split-Path -Parent $folder) 'packages\pythonnet.3.2.1\lib\netstandard2.0'
    New-Item -ItemType Directory -Path $refs -Force | Out-Null
    $managed = Join-Path $refs 'Python.Runtime.dll'
    if (-not (Test-Path -LiteralPath $managed)) {
        Copy-Item -LiteralPath (Join-Path $stage 'Python.Runtime.dll') -Destination $managed
    }
    if (([Reflection.AssemblyName]::GetAssemblyName($managed)).Version -ne
        ([Reflection.AssemblyName]::GetAssemblyName((Join-Path $stage 'Python.Runtime.dll'))).Version) {
        throw 'Python.Runtime version mismatch.'
    }
    & $MSBuild $project /t:Build /p:Configuration=Release /p:Platform=AnyCPU "/p:OutputPath=$compiled\" /v:q /nologo
    if ($LASTEXITCODE) { throw 'PowerCAM build failed.' }
    foreach ($name in 'PowerCAM.exe','PowerCAM.pdb','PowerCAM.xml','Python.Runtime.dll') {
        Copy-Item -LiteralPath (Join-Path $compiled $name) -Destination $stage -Force
    }

    $replacing = Test-Path -LiteralPath $Output
    if ($replacing) {
        if ($Output -ne $defaultOutput -or ((Get-Item -LiteralPath $Output).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Cannot replace $Output"
        }
        Rename-Item -LiteralPath $Output -NewName (Split-Path -Leaf $previous)
    }
    try {
        Rename-Item -LiteralPath $stage -NewName (Split-Path -Leaf $Output)
        $published = $true
    } catch {
        if ($replacing -and -not (Test-Path -LiteralPath $Output)) {
            Rename-Item -LiteralPath $previous -NewName (Split-Path -Leaf $Output)
        }
        throw
    }
    if ($replacing) { Remove-OverlayScratch $previous }
} finally {
    if (-not $published -and (Test-Path -LiteralPath $stage)) { Remove-OverlayScratch $stage }
}
Write-Output "PowerCAM overlay ready: $Output"

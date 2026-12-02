<#
.SYNOPSIS
    Downloads the real demo clips (Safe and Unsafe Behaviours dataset) and builds forklift_train.mp4.

.DESCRIPTION
    Source: Safe and Unsafe Behaviours dataset, O. Onal and E. Dandil, CC BY 4.0,
    https://doi.org/10.17632/xjmtb22pff.1 (mirrored on Hugging Face by Voxel51).

    1. Downloads 10 clips into -OutDir (files that already exist are skipped).
    2. Concatenates the 6 training clips, in a fixed order, into <OutDir>\forklift_train.mp4
       (1920x1080, constant 25 fps, H.264 yuv420p, no audio; 1381 frames, 55.24 s;
       clip boundaries at 13.00, 23.12, 34.12, 41.20, 51.20 s).
    The test clips (*_te1.mp4) are downloaded only and never enter the training video.

    Works from any current directory; relative -OutDir is resolved against the repository root.
    Requires Windows PowerShell 5.1+ and ffmpeg on PATH.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\fetch_demo_data.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\fetch_demo_data.ps1 -OutDir C:\temp\clips -Force
#>
[CmdletBinding()]
param(
    # Target folder. Relative paths are resolved against the repository root.
    [string]$OutDir = 'data/external/safety-clips',
    # Rebuild forklift_train.mp4 even if it already exists (downloaded clips are still reused).
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# Invoke-WebRequest is many times slower in PS 5.1 when it draws a progress bar.
$ProgressPreference = 'SilentlyContinue'

$BaseUrl = 'https://huggingface.co/datasets/Voxel51/Safe_and_Unsafe_Behaviours/resolve/main/data'
# Order matters: this is the order of segments inside forklift_train.mp4.
$TrainClips = @('3_tr1', '7_tr1', '3_tr6', '7_tr6', '3_tr12', '7_tr12')
$TestClips = @('3_te1', '7_te1', '0_te1', '4_te1')
$TrainVideoName = 'forklift_train.mp4'

function Fail([string]$Message) {
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

function Resolve-OutDir([string]$Path) {
    $repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
    if ([IO.Path]::IsPathRooted($Path)) { return [IO.Path]::GetFullPath($Path) }
    return [IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function Get-HttpStatus($ErrorRecord) {
    $response = $ErrorRecord.Exception.Response
    if ($null -ne $response -and $null -ne $response.StatusCode) {
        return "HTTP $([int]$response.StatusCode) $($response.StatusCode)"
    }
    return $ErrorRecord.Exception.Message
}

function Save-Clip([string]$Name, [string]$Dir) {
    $target = Join-Path $Dir "$Name.mp4"
    if (Test-Path -LiteralPath $target) {
        Write-Host "  skip      $Name.mp4 (already exists)"
        return
    }
    $url = "$BaseUrl/$Name.mp4"
    # Download to a .part file first so an interrupted run never leaves a truncated clip that would be "skipped".
    $partial = "$target.part"
    try {
        Invoke-WebRequest -Uri $url -OutFile $partial -UseBasicParsing
    } catch {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
        Fail "download of $url failed: $(Get-HttpStatus $_). Check the internet connection and that the URL opens in a browser, then rerun (finished clips are kept)."
    }
    Move-Item -LiteralPath $partial -Destination $target -Force
    $sizeMb = (Get-Item -LiteralPath $target).Length / 1MB
    Write-Host ("  download  {0}.mp4 ({1:N1} MB)" -f $Name, $sizeMb)
}

function Build-TrainVideo([string]$Dir) {
    $output = Join-Path $Dir $TrainVideoName
    if ((Test-Path -LiteralPath $output) -and -not $Force) {
        Write-Host "  skip      $TrainVideoName (already exists; use -Force to rebuild)"
        return $output
    }
    $tmpOutput = Join-Path $Dir ("{0}.tmp.mp4" -f [IO.Path]::GetFileNameWithoutExtension($TrainVideoName))
    # Why the concat FILTER and not the concat demuxer (both were tried): the 3_* clips are yuv420p at a
    # constant 25 fps, the 7_* clips are yuvj420p (full range) with a slightly variable frame rate and other
    # time bases. Through the concat demuxer, "-r 25" gave a 69 s file full of duplicated frames, and the
    # demuxer re-initialises the filter graph at every format change. The concat filter keeps each clip's
    # real timing, converts all clips to one format, and fps=25 resamples to a constant 25 fps:
    # 1381 frames, 55.24 s, clip boundaries at 13.00, 23.12, 34.12, 41.20, 51.20 s.
    $ffArgs = @('-hide_banner', '-loglevel', 'error', '-y')
    $inputs = ''
    for ($i = 0; $i -lt $TrainClips.Count; $i++) {
        $ffArgs += @('-i', (Join-Path $Dir "$($TrainClips[$i]).mp4"))
        $inputs += "[${i}:v]"
    }
    $graph = "${inputs}concat=n=$($TrainClips.Count):v=1:a=0,fps=25,format=yuv420p[v]"
    $ffArgs += @('-filter_complex', $graph, '-map', '[v]',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-an', '-movflags', '+faststart', $tmpOutput)
    try {
        & ffmpeg @ffArgs
        if ($LASTEXITCODE -ne 0) { Fail "ffmpeg exited with code $LASTEXITCODE while building $TrainVideoName." }
        Move-Item -LiteralPath $tmpOutput -Destination $output -Force
    } finally {
        if (Test-Path -LiteralPath $tmpOutput) { Remove-Item -LiteralPath $tmpOutput -Force }
    }
    Write-Host "  built     $TrainVideoName"
    return $output
}

# --- main ---------------------------------------------------------------------------------------
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Fail ("ffmpeg was not found on PATH. Install it, open a NEW terminal and rerun:`n" +
        "         winget install Gyan.FFmpeg")
}

# Older .NET defaults on Windows PowerShell 5.1 may not offer TLS 1.2, which huggingface.co requires.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$dir = Resolve-OutDir $OutDir
New-Item -ItemType Directory -Path $dir -Force | Out-Null
Write-Host "Clips folder: $dir"

Write-Host 'Downloading clips (Safe and Unsafe Behaviours, CC BY 4.0):'
foreach ($name in ($TrainClips + $TestClips)) { Save-Clip $name $dir }

Write-Host "Building training video ($($TrainClips -join ' + ')):"
$video = Build-TrainVideo $dir

$duration = & ffprobe -v error -show_entries format=duration -of csv=p=0 $video
if ($LASTEXITCODE -eq 0 -and $duration) {
    Write-Host ("Done. {0} - {1:N2} s (expected 55.24 s; clip boundaries at 13.0, 23.1, 34.1, 41.2, 51.2 s)" -f $video, [double]$duration)
} else {
    Write-Host "Done. $video (ffprobe could not read the duration)"
}
Write-Host ('Test-only clips (not in the training video): ' + ($TestClips -join ', '))

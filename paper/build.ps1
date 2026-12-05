# Build main.tex with xelatex + biber, then verify the result.
# Usage: .\build.ps1
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

foreach ($tool in @("xelatex", "biber")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "$tool not found. Install MiKTeX or TeX Live and add its bin to PATH." -ForegroundColor Red
        exit 1
    }
}

function Run-Xe([string]$label) {
    Write-Host ("[{0}] xelatex ..." -f $label) -ForegroundColor Cyan
    xelatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null
    return $LASTEXITCODE
}

function Run-Biber {
    Write-Host "[2/4] biber ..." -ForegroundColor Cyan
    $out = Join-Path $PWD "biber.out"
    $err = Join-Path $PWD "biber.err"
    $p = Start-Process -FilePath "biber" -ArgumentList "main" -NoNewWindow -Wait -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    if ((Test-Path $err) -and (Get-Content $err -Raw)) {
        Write-Host (Get-Content $err -Raw) -ForegroundColor Yellow
    }
    return $p.ExitCode
}

function Show-LogTail {
    if (Test-Path main.log) {
        Write-Host "---- last 25 lines of main.log ----" -ForegroundColor DarkGray
        Get-Content main.log -Tail 25 | ForEach-Object { Write-Host $_ -ForegroundColor DarkGray }
        Write-Host "-----------------------------------" -ForegroundColor DarkGray
    }
}

$code = Run-Xe "1/4"
if ($code -ne 0) { Write-Host "pass 1 failed." -ForegroundColor Red; Show-LogTail; exit 1 }

$bibcode = Run-Biber

# biblatex reads main.bbl at the end, so two more passes are needed
# before in-text citations resolve.
$code = Run-Xe "3/4"
if ($code -ne 0) { Write-Host "pass 3 failed." -ForegroundColor Red; Show-LogTail; exit 1 }

$code = Run-Xe "4/4"
if ($code -ne 0) { Write-Host "pass 4 failed." -ForegroundColor Red; Show-LogTail; exit 1 }

if (Select-String -Path main.log -Pattern 'Label\(s\) may have changed' -Quiet) {
    Write-Host "[5] labels changed, one more pass ..." -ForegroundColor Yellow
    xelatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null
}

$failed = $false
$log = Get-Content main.log -Raw

# 1) unresolved citations -> shows the raw key / [?] in the PDF
$uc = Select-String -Path main.log -Pattern 'Citation .* undefined|There were undefined citations'
if ($uc) {
    $failed = $true
    Write-Host "ERROR: undefined citations:" -ForegroundColor Red
    $uc | Select-Object -First 20 | ForEach-Object { Write-Host ("  " + $_.Line.Trim()) -ForegroundColor Red }
}

# 2) unresolved cross-references -> "??" in the PDF
$ur = Select-String -Path main.log -Pattern 'Reference .* undefined|There were undefined references'
if ($ur) {
    $failed = $true
    Write-Host "ERROR: unresolved cross-references (they show as ?? in the PDF):" -ForegroundColor Red
    $ur | Select-Object -First 20 | ForEach-Object { Write-Host ("  " + $_.Line.Trim()) -ForegroundColor Red }
}

# 3) missing glyphs -> characters silently dropped
$mg = Select-String -Path main.log -Pattern 'Missing character: There is no'
if ($mg) {
    Write-Host "WARNING: missing glyphs, these characters were dropped:" -ForegroundColor Yellow
    $mg | ForEach-Object { $_.Line.Trim() } | Select-Object -Unique -First 10 |
        ForEach-Object { Write-Host ("  " + $_) -ForegroundColor Yellow }
}

# 4) bibliography data problems
if (Test-Path biber.err) {
    $be = Get-Content biber.err -Raw
    if ($be -and ($be -match "ERROR")) {
        $failed = $true
        Write-Host "ERROR: biber reported:" -ForegroundColor Red
        Write-Host $be -ForegroundColor Red
    }
}
if (Test-Path main.blg) {
    $blg = Select-String -Path main.blg -Pattern 'WARN - I didn.t find a database entry'
    if ($blg) {
        $failed = $true
        Write-Host "ERROR: missing bibliography entries:" -ForegroundColor Red
        $blg | Select-Object -First 10 | ForEach-Object { Write-Host ("  " + $_.Line.Trim()) -ForegroundColor Red }
    }
}
if ($bibcode -ne 0) {
    Write-Host "WARNING: biber returned $bibcode" -ForegroundColor Yellow
}

if ($failed) {
    Write-Host "BUILD FAILED: fix the issues above, then run again." -ForegroundColor Red
    exit 1
}

$pages = 0
$m = Select-String -Path main.log -Pattern 'Output written on main.pdf \((\d+) pages'
if ($m) { $pages = [int]$m.Matches[0].Groups[1].Value }

$pdf = Get-Item main.pdf
Write-Host ("OK: {0} pages, {1} KB, citations and cross-references resolved." -f $pages, [int]($pdf.Length / 1KB)) -ForegroundColor Green

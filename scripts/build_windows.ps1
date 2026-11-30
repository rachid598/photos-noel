# Compilation Windows x64 : version portable (.zip) + installateur (Inno Setup 6)
#   powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$version = (python -c "import photostudio; print(photostudio.__version__)").Trim()
python scripts\fetch_models.py
python scripts\make_icons.py
pyinstaller packaging\photostudio.spec --noconfirm --clean
$env:QT_QPA_PLATFORM = "offscreen"
& dist\PhotoStudioEcole\PhotoStudioEcole.exe --self-test
if ($LASTEXITCODE -ne 0) { throw "Auto-test de la version compilée en échec" }
Remove-Item Env:QT_QPA_PLATFORM
$zip = "dist\PhotoStudioEcole-$version-Windows-x64-Portable.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path dist\PhotoStudioEcole -DestinationPath $zip
$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (Test-Path $iscc) {
  & $iscc "/DAppVersion=$version" "/DSourceDir=..\dist\PhotoStudioEcole" packaging\installer.iss
} else {
  Write-Warning "Inno Setup 6 introuvable : installateur non généré (choco install innosetup)"
}
Get-ChildItem dist

# Makes "Pantry Home" shortcuts with the pantry logo icon:
# one in this folder and one on the Desktop. Safe to run again.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonw = Join-Path $here ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) { $pythonw = Join-Path $env:USERPROFILE ".venv\Scripts\pythonw.exe" }
$icon = Join-Path $here "assets\pantry_icon.ico"
$desktop = [Environment]::GetFolderPath("Desktop")
$shell = New-Object -ComObject WScript.Shell

foreach ($dir in @($here, $desktop)) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "Pantry Home.lnk"))
    $lnk.TargetPath = $pythonw
    $lnk.Arguments = '"' + (Join-Path $here "home_menu.py") + '"'
    $lnk.WorkingDirectory = $here
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "Food Pantry Quick Classifier - Aggie Source Rack & Food Pantry"
    $lnk.Save()
    Write-Output "Made $(Join-Path $dir 'Pantry Home.lnk')"
}

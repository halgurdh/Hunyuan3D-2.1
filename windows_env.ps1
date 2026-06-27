$gitBin = "C:\Program Files\Git\bin"
$gitUsrBin = "C:\Program Files\Git\usr\bin"

$pathsToAdd = @($gitBin, $gitUsrBin) | Where-Object { Test-Path $_ }

foreach ($pathToAdd in $pathsToAdd) {
    if (($env:PATH -split ';') -notcontains $pathToAdd) {
        $env:PATH = "$pathToAdd;$env:PATH"
    }
}

Write-Host "PATH updated for this PowerShell session."
Write-Host $env:PATH

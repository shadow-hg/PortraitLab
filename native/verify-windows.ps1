# Run from a clean Windows desktop with a working DX12 or Vulkan adapter.
[CmdletBinding()]
param(
    [switch] $CheckBeta,
    [switch] $TestStartup
)
$ErrorActionPreference = "Stop"
function Invoke-CheckedCargo {
    param([string[]] $Arguments)
    & cargo @Arguments
    if ($LASTEXITCODE -ne 0) { throw "cargo $Arguments failed ($LASTEXITCODE)" }
}
function Test-WindowsCompiler {
    param([string[]] $Toolchain = @())
    $arguments = $Toolchain + @("check","--locked","--tests","--message-format=json")
    $results = & cargo @arguments
    if ($LASTEXITCODE -ne 0) { $results | Write-Output; throw "Windows compiler check failed" }
    foreach ($line in $results) {
        $result = $line | ConvertFrom-Json
        if ($result.reason -eq "compiler-message" -and $result.message.level -eq "warning" -and
            $result.target.name -eq "PortraitLab") {
            throw $result.message.rendered
        }
    }
}

Push-Location $PSScriptRoot
try {
    Test-WindowsCompiler
    if ($CheckBeta) { Test-WindowsCompiler -Toolchain @("+beta") }
    Invoke-CheckedCargo -Arguments @("test","--release","--locked","--no-fail-fast","--","--test-threads=2")
    Invoke-CheckedCargo -Arguments @("build","--release","--locked")
    $metadata = & cargo metadata --no-deps --format-version 1 --locked | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed" }
    $exe = Join-Path $metadata.target_directory "release\PortraitLab.exe"
    if ($TestStartup) {
        $app = Start-Process -FilePath $exe -PassThru
        try {
            $deadline = (Get-Date).AddSeconds(45)
            do {
                Start-Sleep -Milliseconds 400
                $app.Refresh()
                if ($app.HasExited) { throw "PortraitLab exited before its window was ready" }
            } until (($app.MainWindowTitle -eq "PortraitLab" -and $app.Responding) -or (Get-Date) -gt $deadline)
            if ($app.MainWindowTitle -ne "PortraitLab" -or -not $app.Responding) {
                throw "PortraitLab did not open a responsive main window"
            }
        } finally {
            if (-not $app.HasExited) {
                [void] $app.CloseMainWindow()
                if (-not $app.WaitForExit(10000)) { throw "The test instance did not close" }
            }
        }
    }
    Get-FileHash -Algorithm SHA256 -Path $exe
} finally {
    Pop-Location
}

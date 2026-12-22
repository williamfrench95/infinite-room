<#
.SYNOPSIS
    Launch the Infinite Room standalone, wait for it to settle, capture its
    window to a PNG, and close it.

.DESCRIPTION
    Unlike the render tool's --ui-snapshot (which paints the editor with the
    software renderer and cannot capture OpenGL-rendered parts), this script
    screen-grabs the real, on-screen window, so OpenGL content is included.

    Requires Windows PowerShell 5.1. Uses System.Drawing + a small user32 /
    dwmapi P/Invoke surface.

.PARAMETER Exe
    Path to the standalone executable.

.PARAMETER Out
    Path to write the PNG.

.PARAMETER Wait
    Seconds to wait after the window appears before capturing (lets timers,
    the neural IR, and OpenGL settle).

.PARAMETER Keep
    Leave the app running after capture instead of closing it.

.PARAMETER Autoplay
    Path to a WAV. When given, sets INFINITE_ROOM_AUTOPLAY for the launched
    process so the standalone loads and loops it.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\screenshot_standalone.ps1 -Wait 5

.EXAMPLE
    .\screenshot_standalone.ps1 -Out C:\tmp\ir.png -Autoplay C:\tmp\loop.wav -Keep
#>
[CmdletBinding()]
param(
    [string] $Exe      = "$env:USERPROFILE\Desktop\Infinite Room\Infinite Room.exe",
    [string] $Out      = "$env:TEMP\infinite_room_screenshot.png",
    [int]    $Wait     = 6,
    [switch] $Keep,
    [string] $Autoplay
)

$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Drawing

# user32 / dwmapi P/Invoke. SetProcessDPIAware() so captured pixels match the
# physical screen on high-DPI displays. DwmGetWindowAttribute with
# DWMWA_EXTENDED_FRAME_BOUNDS (9) gives the true frame rectangle (GetWindowRect
# on Win10+ includes the invisible resize border); GetWindowRect is the fallback.
if (-not ('IRNative.Win' -as [type])) {
    Add-Type -Namespace IRNative -Name Win -MemberDefinition @'
    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    public static extern bool SetProcessDPIAware();

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    public static extern bool SetForegroundWindow(System.IntPtr hWnd);

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    public static extern bool ShowWindow(System.IntPtr hWnd, int nCmdShow);

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    public static extern bool GetWindowRect(System.IntPtr hWnd, out RECT lpRect);

    [System.Runtime.InteropServices.DllImport("dwmapi.dll")]
    public static extern int DwmGetWindowAttribute(System.IntPtr hWnd, int dwAttribute, out RECT pvAttribute, int cbAttribute);
'@
}

# Make this process DPI-aware before any measuring or capture.
[void][IRNative.Win]::SetProcessDPIAware()

if (-not (Test-Path -LiteralPath $Exe)) {
    Write-Error "Standalone executable not found: $Exe"
    exit 1
}

$exeItem = Get-Item -LiteralPath $Exe
$workDir = $exeItem.DirectoryName

# Pass the autoplay WAV to the child via the environment (children inherit it).
$restoreAutoplay = $false
$savedAutoplay   = $null
if ($Autoplay) {
    if (-not (Test-Path -LiteralPath $Autoplay)) {
        Write-Error "Autoplay WAV not found: $Autoplay"
        exit 1
    }
    $savedAutoplay   = $env:INFINITE_ROOM_AUTOPLAY
    $restoreAutoplay = $true
    $env:INFINITE_ROOM_AUTOPLAY = (Get-Item -LiteralPath $Autoplay).FullName
    Write-Host "Autoplay: $($env:INFINITE_ROOM_AUTOPLAY)"
}

$proc = $null
try {
    Write-Host "Launching: $($exeItem.FullName)"
    $proc = Start-Process -FilePath $exeItem.FullName -WorkingDirectory $workDir -PassThru
}
finally {
    if ($restoreAutoplay) { $env:INFINITE_ROOM_AUTOPLAY = $savedAutoplay }
}

# Poll for the main window handle (timeout 20 s).
$hwnd    = [System.IntPtr]::Zero
$deadline = (Get-Date).AddSeconds(20)
while ((Get-Date) -lt $deadline) {
    $proc.Refresh()
    if ($proc.HasExited) {
        Write-Error "Process exited before a window appeared (exit code $($proc.ExitCode))."
        exit 1
    }
    if ($proc.MainWindowHandle -ne [System.IntPtr]::Zero) {
        $hwnd = $proc.MainWindowHandle
        break
    }
    Start-Sleep -Milliseconds 200
}

if ($hwnd -eq [System.IntPtr]::Zero) {
    Write-Error "Timed out (20 s) waiting for the standalone window to appear."
    if (-not $Keep -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    exit 1
}

# Bring it to the foreground.
[void][IRNative.Win]::ShowWindow($hwnd, 5)   # SW_SHOW
[void][IRNative.Win]::SetForegroundWindow($hwnd)

Write-Host "Window ready; waiting $Wait s to settle..."
Start-Sleep -Seconds $Wait

# Prefer the DWM extended frame bounds; fall back to GetWindowRect.
$DWMWA_EXTENDED_FRAME_BOUNDS = 9
$rect = New-Object IRNative.Win+RECT
$rectSize = [System.Runtime.InteropServices.Marshal]::SizeOf([type]([IRNative.Win+RECT]))
$hr = [IRNative.Win]::DwmGetWindowAttribute($hwnd, $DWMWA_EXTENDED_FRAME_BOUNDS, [ref]$rect, $rectSize)
if ($hr -ne 0 -or ($rect.Right - $rect.Left) -le 0 -or ($rect.Bottom - $rect.Top) -le 0) {
    if (-not [IRNative.Win]::GetWindowRect($hwnd, [ref]$rect)) {
        Write-Error "GetWindowRect failed."
        if (-not $Keep -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
        exit 1
    }
}

$width  = $rect.Right  - $rect.Left
$height = $rect.Bottom - $rect.Top
if ($width -le 0 -or $height -le 0) {
    Write-Error "Window rectangle is empty ($width x $height)."
    if (-not $Keep -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    exit 1
}

# Capture the rectangle from the screen.
$bmp = New-Object System.Drawing.Bitmap($width, $height)
$gfx = [System.Drawing.Graphics]::FromImage($bmp)
try {
    $gfx.CopyFromScreen($rect.Left, $rect.Top, 0, 0, (New-Object System.Drawing.Size($width, $height)))
}
finally {
    $gfx.Dispose()
}

$outDir = Split-Path -Parent $Out
if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()

$outItem = Get-Item -LiteralPath $Out
Write-Host ("Saved {0}x{1} PNG ({2:N0} bytes) -> {3}" -f $width, $height, $outItem.Length, $outItem.FullName)

if ($Keep) {
    Write-Host "Leaving the app running (-Keep). PID $($proc.Id)."
}
else {
    $proc.Refresh()
    if (-not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force
        Write-Host "Closed the standalone (PID $($proc.Id))."
    }
}

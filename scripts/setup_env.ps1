param(
    [switch]$All,
    [switch]$LLVM,
    [switch]$CUDA,
    [switch]$Vulkan,
    [switch]$BLAS
)

$ErrorActionPreference = "Stop"

function Write-Success { Write-Host "✓ $args" -ForegroundColor Green }
function Write-Error-Custom { Write-Host "✗ $args" -ForegroundColor Red }
function Write-Info { Write-Host "ℹ $args" -ForegroundColor Blue }
function Write-Warning-Custom { Write-Host "⚠ $args" -ForegroundColor Yellow }
function Write-Header { Write-Host "`n=== $args ===" -ForegroundColor Cyan }

function Test-Administrator {
    $currentUser = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($currentUser)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Detect-GPU {
    Write-Header "Detecting GPU"

    try {
        $gpu = Get-WmiObject Win32_VideoController | Where-Object { $_.Name -like "*NVIDIA*" }
        if ($gpu) {
            Write-Success "NVIDIA GPU detected: $($gpu.Name)"
            return "nvidia"
        }

        $gpu = Get-WmiObject Win32_VideoController | Where-Object { $_.Name -like "*AMD*" -or $_.Name -like "*Radeon*" }
        if ($gpu) {
            Write-Success "AMD GPU detected: $($gpu.Name)"
            return "amd"
        }

        Write-Info "No dedicated GPU detected or detection failed"
        return "none"
    } catch {
        Write-Warning-Custom "GPU detection failed: $_"
        return "none"
    }
}

function Install-Chocolatey {
    if (Get-Command choco -ErrorAction SilentlyContinue) {
        Write-Success "Chocolatey already installed"
        return
    }

    Write-Info "Installing Chocolatey package manager..."
    if (-not (Test-Administrator)) {
        Write-Error-Custom "Administrator privileges required to install Chocolatey"
        Write-Info "Run PowerShell as Administrator and try again"
        exit 1
    }

    Set-ExecutionPolicy Bypass -Scope Process -Force
    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072
    iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))

    Write-Success "Chocolatey installed"
}

function Install-LLVM {
    Write-Header "Installing LLVM"

    if (Get-Command clang -ErrorAction SilentlyContinue) {
        $version = clang --version | Select-String "version" | ForEach-Object { $_.Line }
        Write-Success "LLVM/Clang already installed: $version"
        return
    }

    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
        Install-Chocolatey
    }

    Write-Info "Installing LLVM via Chocolatey..."
    choco install llvm -y

    $llvmPath = "C:\Program Files\LLVM"
    if (Test-Path $llvmPath) {
        $env:Path = "$llvmPath\bin;$env:Path"
        $env:LLVM_DIR = "$llvmPath\lib\cmake\llvm"

        Write-Success "LLVM installed"
        Write-Info "Add to your environment variables:"
        Write-Host "  LLVM_DIR=$llvmPath\lib\cmake\llvm"
        Write-Host "  Add $llvmPath\bin to PATH"
    } else {
        Write-Warning-Custom "LLVM installation path not found. Manual installation may be required."
        Write-Info "Download from: https://github.com/llvm/llvm-project/releases"
    }
}

function Install-CUDA {
    $gpuType = Detect-GPU
    if ($gpuType -ne "nvidia") {
        Write-Info "Skipping CUDA (no NVIDIA GPU detected)"
        return
    }

    Write-Header "Installing CUDA Toolkit"

    if (Get-Command nvcc -ErrorAction SilentlyContinue) {
        $version = nvcc --version | Select-String "release" | ForEach-Object { $_.Matches[0].Value }
        Write-Success "CUDA already installed: $version"
        return
    }

    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
        Install-Chocolatey
    }

    Write-Info "Installing CUDA Toolkit via Chocolatey..."
    Write-Warning-Custom "This will install CUDA 12.x. For other versions, visit: https://developer.nvidia.com/cuda-downloads"

    choco install cuda -y

    Write-Success "CUDA installed"
    Write-Info "Add to your environment variables:"
    Write-Host "  Add C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin to PATH"
    Write-Host "  Add C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\lib\x64 to PATH"
}

function Install-Vulkan {
    Write-Header "Installing Vulkan SDK"

    if (Get-Command vulkaninfo -ErrorAction SilentlyContinue) {
        Write-Success "Vulkan SDK already installed"
        return
    }

    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
        Install-Chocolatey
    }

    Write-Info "Installing Vulkan SDK via Chocolatey..."
    choco install vulkan-sdk -y

    Write-Success "Vulkan SDK installed"
    Write-Info "Vulkan SDK is typically installed to: C:\VulkanSDK\<version>"
    Write-Info "Add to your environment variables:"
    Write-Host "  VULKAN_SDK=C:\VulkanSDK\<version>"
    Write-Host "  Add %VULKAN_SDK%\Bin to PATH"
}

function Install-BLAS {
    Write-Header "Installing BLAS Libraries"

    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
        Install-Chocolatey
    }

    Write-Info "Installing OpenBLAS via Chocolatey..."
    choco install openblas -y

    Write-Success "OpenBLAS installed"
}

function Install-BuildTools {
    Write-Header "Installing Build Tools"

    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
        Install-Chocolatey
    }

    $tools = @("cmake", "git", "python3", "ninja")
    foreach ($tool in $tools) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            Write-Info "Installing $tool..."
            choco install $tool -y
        } else {
            Write-Success "$tool already installed"
        }
    }

    $vsPath = "C:\Program Files\Microsoft Visual Studio"
    if (Test-Path $vsPath) {
        Write-Success "Visual Studio found"
    } else {
        Write-Warning-Custom "Visual Studio not found. Install Visual Studio 2019 or later with C++ tools"
        Write-Info "Download from: https://visualstudio.microsoft.com/"
    }
}

function Generate-EnvScript {
    Write-Header "Generating Environment Setup Script"

    $envScript = "$env:USERPROFILE\.cml_env.ps1"
    @"
if (Test-Path "C:\Program Files\LLVM") {
    `$env:LLVM_DIR = "C:\Program Files\LLVM\lib\cmake\llvm"
    `$env:Path = "C:\Program Files\LLVM\bin;" + `$env:Path
}

if (Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") {
    `$cudaPath = (Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" | Sort-Object Name -Descending | Select-Object -First 1).FullName
    `$env:Path = "`$cudaPath\bin;" + `$env:Path
    `$env:Path = "`$cudaPath\lib\x64;" + `$env:Path
}

if (Test-Path "C:\VulkanSDK") {
    `$vulkanPath = (Get-ChildItem "C:\VulkanSDK" | Sort-Object Name -Descending | Select-Object -First 1).FullName
    `$env:VULKAN_SDK = `$vulkanPath
    `$env:Path = "`$vulkanPath\Bin;" + `$env:Path
}
"@ | Out-File -FilePath $envScript -Encoding UTF8

    Write-Success "Environment script created: $envScript"
    Write-Info "Add to your PowerShell profile:"
    Write-Host "  . $envScript"
}

function Main {
    Write-Header "C-ML Development Environment Setup (Windows)"

    $gpuType = Detect-GPU

    if ($All) {
        Install-BuildTools
        Install-LLVM
        Install-CUDA
        Install-Vulkan
        Install-BLAS
    } elseif ($LLVM) {
        Install-BuildTools
        Install-LLVM
    } elseif ($CUDA) {
        Install-BuildTools
        Install-LLVM
        Install-CUDA
    } elseif ($Vulkan) {
        Install-BuildTools
        Install-LLVM
        Install-Vulkan
    } else {
        Write-Info "What would you like to install?"
        Write-Host "Usage: .\setup_env.ps1 [-All] [-LLVM] [-CUDA] [-Vulkan] [-BLAS]"
        Write-Host ""
        Write-Host "Examples:"
        Write-Host "  .\setup_env.ps1 -All          # Install everything"
        Write-Host "  .\setup_env.ps1 -LLVM          # Install LLVM only"
        Write-Host "  .\setup_env.ps1 -LLVM -CUDA    # Install LLVM + CUDA"
        exit 0
    }

    Generate-EnvScript

    Write-Header "Installation Complete!"
    Write-Success "C-ML development environment is ready"
    Write-Info "Next steps:"
    Write-Host "  1. Source the environment: . ~\.cml_env.ps1"
    Write-Host "  2. Build C-ML: cd C-ML && mkdir build && cd build"
    Write-Host "  3. Configure: cmake .."
    Write-Host "  4. Build: cmake --build . --config Release"
}

Main

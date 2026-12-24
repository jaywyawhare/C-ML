#!/bin/bash
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if [ -f /etc/debian_version ]; then
            OS="ubuntu"
            OS_FAMILY="debian"
        elif [ -f /etc/arch-release ]; then
            OS="arch"
            OS_FAMILY="arch"
        elif [ -f /etc/fedora-release ] || [ -f /etc/redhat-release ]; then
            OS="fedora"
            OS_FAMILY="rhel"
        else
            OS="linux"
            OS_FAMILY="linux"
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
        OS_FAMILY="macos"
    elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
        OS="windows"
        OS_FAMILY="windows"
    else
        OS="unknown"
        OS_FAMILY="unknown"
    fi
}

print_success() { echo -e "${GREEN}✓${NC} $1"; }
print_error() { echo -e "${RED}✗${NC} $1"; }
print_info() { echo -e "${BLUE}ℹ${NC} $1"; }
print_warning() { echo -e "${YELLOW}⚠${NC} $1"; }
print_header() { echo -e "\n${CYAN}=== $1 ===${NC}\n"; }

command_exists() {
    command -v "$1" >/dev/null 2>&1
}

package_installed() {
    if [ "$OS_FAMILY" = "debian" ]; then
        dpkg -l | grep -q "^ii.*$1" 2>/dev/null
    elif [ "$OS_FAMILY" = "arch" ]; then
        pacman -Qi "$1" >/dev/null 2>&1
    elif [ "$OS_FAMILY" = "rhel" ]; then
        rpm -q "$1" >/dev/null 2>&1
    else
        return 1
    fi
}

detect_gpu() {
    GPU_TYPE="none"
    if command_exists nvidia-smi; then
        GPU_TYPE="nvidia"
        print_success "NVIDIA GPU detected"
    elif [ -f /sys/class/drm/card0/device/vendor ] && \
         grep -q "0x1002" /sys/class/drm/card0/device/vendor 2>/dev/null; then
        GPU_TYPE="amd"
        print_success "AMD GPU detected"
    elif [ "$OS" = "macos" ]; then
        GPU_TYPE="apple"
        print_success "Apple GPU detected (Metal support available)"
    else
        print_info "No GPU detected or GPU detection failed"
    fi
}

install_llvm() {
    print_header "Installing LLVM"

    if [ "$OS" = "ubuntu" ]; then
        if ! package_installed "llvm-18-dev"; then
            print_info "Adding LLVM repository..."
            wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | sudo tee /etc/apt/trusted.gpg.d/apt.llvm.org.asc
            echo "deb http://apt.llvm.org/$(lsb_release -cs)/ llvm-toolchain-$(lsb_release -cs)-18 main" | sudo tee /etc/apt/sources.list.d/llvm.list
            sudo apt-get update
            sudo apt-get install -y llvm-18-dev llvm-18-tools clang-18
        fi

    elif [ "$OS" = "arch" ]; then
        package_installed "llvm" || sudo pacman -S --noconfirm llvm clang

    elif [ "$OS" = "fedora" ]; then
        package_installed "llvm-devel" || sudo dnf install -y llvm-devel llvm-tools clang-devel

    elif [ "$OS" = "macos" ]; then
        if ! command_exists brew; then
            print_error "Homebrew not found. Install from https://brew.sh"
            return 1
        fi

        brew list llvm@18 >/dev/null 2>&1 || brew install llvm@18
        print_info "Configure with: cmake .. -DLLVM_DIR=$(brew --prefix llvm@18)/lib/cmake/llvm"

    else
        print_warning "OS not supported for automatic LLVM installation"
        return 1
    fi

    print_success "LLVM installed"
}

install_cuda() {
    if [ "$GPU_TYPE" != "nvidia" ]; then
        print_info "Skipping CUDA (no NVIDIA GPU detected)"
        return 0
    fi

    print_header "Installing CUDA Toolkit"

    if command_exists nvcc; then
        CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/')
        print_success "CUDA already installed: $CUDA_VERSION"
        return 0
    fi

    if [ "$OS" = "ubuntu" ]; then
        print_info "Installing CUDA Toolkit..."
        print_warning "This will install CUDA 12.x. For other versions, visit: https://developer.nvidia.com/cuda-downloads"

        wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu$(lsb_release -rs | tr -d '.')/x86_64/cuda-keyring_1.1-1_all.deb
        sudo dpkg -i cuda-keyring_1.1-1_all.deb
        sudo apt-get update
        sudo apt-get install -y cuda-toolkit-12-4
        rm -f cuda-keyring_1.1-1_all.deb

        print_success "CUDA installed"
        print_info "Add to your ~/.bashrc:"
        echo "export PATH=/usr/local/cuda/bin:\$PATH"
        echo "export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\$LD_LIBRARY_PATH"

    elif [ "$OS" = "arch" ]; then
        print_info "Installing CUDA via pacman..."
        sudo pacman -S --noconfirm cuda cudnn
        print_success "CUDA installed"

    elif [ "$OS" = "fedora" ]; then
        print_info "Installing CUDA..."
        sudo dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/fedora$(rpm -E %fedora)/x86_64/cuda-fedora$(rpm -E %fedora).repo
        sudo dnf install -y cuda-toolkit
        print_success "CUDA installed"

    elif [ "$OS" = "macos" ]; then
        print_warning "CUDA is not supported on macOS. Use Metal instead."
        return 0

    else
        print_warning "Automatic CUDA installation not supported for this OS"
        print_info "Download from: https://developer.nvidia.com/cuda-downloads"
        return 1
    fi
}

install_vulkan() {
    print_header "Installing Vulkan SDK"

    if command_exists vulkaninfo; then
        VULKAN_VERSION=$(vulkaninfo --summary 2>/dev/null | grep "Vulkan Instance Version" | awk '{print $4}' || echo "unknown")
        print_success "Vulkan SDK already installed: $VULKAN_VERSION"
        return 0
    fi

    if [ "$OS" = "ubuntu" ]; then
        print_info "Installing Vulkan SDK..."
        sudo apt-get install -y vulkan-tools libvulkan-dev vulkan-validationlayers-dev

        VULKAN_VERSION="1.3.280.0"
        VULKAN_SDK_URL="https://packages.lunarg.com/sdk/${VULKAN_VERSION}/linux/vulkan-sdk-${VULKAN_VERSION}-x86_64.tar.gz"

        print_info "Downloading LunarG Vulkan SDK..."
        cd /tmp
        wget -q "$VULKAN_SDK_URL" -O vulkan-sdk.tar.gz
        tar -xzf vulkan-sdk.tar.gz
        sudo mkdir -p /opt/vulkan
        sudo mv vulkan-sdk-${VULKAN_VERSION}/* /opt/vulkan/
        rm -rf vulkan-sdk-${VULKAN_VERSION} vulkan-sdk.tar.gz

        export VULKAN_SDK="/opt/vulkan"
        export PATH="$VULKAN_SDK/bin:$PATH"
        export LD_LIBRARY_PATH="$VULKAN_SDK/lib:$LD_LIBRARY_PATH"
        export VK_LAYER_PATH="$VULKAN_SDK/etc/vulkan/explicit_layer.d"

        print_success "Vulkan SDK installed"
        print_info "Add to your ~/.bashrc:"
        echo "export VULKAN_SDK=/opt/vulkan"
        echo "export PATH=\$VULKAN_SDK/bin:\$PATH"
        echo "export LD_LIBRARY_PATH=\$VULKAN_SDK/lib:\$LD_LIBRARY_PATH"

    elif [ "$OS" = "arch" ]; then
        sudo pacman -S --noconfirm vulkan-devel vulkan-tools vulkan-validation-layers
        print_success "Vulkan SDK installed"

    elif [ "$OS" = "fedora" ]; then
        sudo dnf install -y vulkan-devel vulkan-tools vulkan-validation-layers
        print_success "Vulkan SDK installed"

    elif [ "$OS" = "macos" ]; then
        if ! command_exists brew; then
            print_error "Homebrew required for Vulkan on macOS"
            return 1
        fi

        print_info "Installing Vulkan SDK via Homebrew..."
        brew install vulkan-headers vulkan-loader vulkan-tools
        print_success "Vulkan SDK installed"

    else
        print_warning "Automatic Vulkan installation not supported"
        print_info "Download from: https://vulkan.lunarg.com/sdk/home"
        return 1
    fi
}

install_blas() {
    print_header "Installing BLAS Libraries"

    if [ "$OS" = "ubuntu" ]; then
        if ! package_installed "libopenblas-dev"; then
            print_info "Installing OpenBLAS..."
            sudo apt-get install -y libopenblas-dev
            print_success "OpenBLAS installed"
        else
            print_success "OpenBLAS already installed"
        fi

    elif [ "$OS" = "arch" ]; then
        if ! package_installed "openblas"; then
            sudo pacman -S --noconfirm openblas
            print_success "OpenBLAS installed"
        else
            print_success "OpenBLAS already installed"
        fi

    elif [ "$OS" = "fedora" ]; then
        if ! package_installed "openblas-devel"; then
            sudo dnf install -y openblas-devel
            print_success "OpenBLAS installed"
        else
            print_success "OpenBLAS already installed"
        fi

    elif [ "$OS" = "macos" ]; then
        if ! brew list openblas >/dev/null 2>&1; then
            brew install openblas
            print_success "OpenBLAS installed"
        else
            print_success "OpenBLAS already installed"
        fi

    else
        print_warning "Automatic BLAS installation not supported"
    fi
}

install_rocm() {
    if [ "$GPU_TYPE" != "amd" ] || [ "$OS" != "ubuntu" ]; then
        print_info "Skipping ROCm (AMD GPU on Ubuntu required)"
        return 0
    fi

    print_header "Installing ROCm"

    if command_exists rocminfo; then
        print_success "ROCm already installed"
        return 0
    fi

    print_info "Installing ROCm (this may take a while)..."
    print_warning "ROCm installation requires specific kernel versions. See: https://rocm.docs.amd.com/"

    wget -qO - https://repo.radeon.com/rocm/rocm.gpg.key | sudo apt-key add -
    echo 'deb [arch=amd64] https://repo.radeon.com/rocm/apt/6.0/ ubuntu main' | sudo tee /etc/apt/sources.list.d/rocm.list
    sudo apt-get update
    sudo apt-get install -y rocm-dev

    print_success "ROCm installed"
    print_info "Add to your ~/.bashrc:"
    echo "export PATH=/opt/rocm/bin:\$PATH"
    echo "export LD_LIBRARY_PATH=/opt/rocm/lib:\$LD_LIBRARY_PATH"
}

install_build_tools() {
    print_header "Installing Build Tools"

    if [ "$OS" = "ubuntu" ]; then
        sudo apt-get update
        sudo apt-get install -y build-essential cmake ninja-build git pkg-config python3 python3-pip
        print_success "Build tools installed (gcc, make, cmake, python3)"

    elif [ "$OS" = "arch" ]; then
        sudo pacman -S --noconfirm base-devel cmake ninja git pkg-config python python-pip
        print_success "Build tools installed (gcc, make, cmake, python)"

    elif [ "$OS" = "fedora" ]; then
        sudo dnf install -y gcc gcc-c++ make cmake ninja-build git pkgconfig python3 python3-pip
        print_success "Build tools installed (gcc, make, cmake, python3)"

    elif [ "$OS" = "macos" ]; then
        if ! command_exists xcode-select; then
            print_error "Xcode Command Line Tools not found"
            print_info "Run: xcode-select --install"
            return 1
        fi

        if ! command_exists brew; then
            print_error "Homebrew not found. Install from https://brew.sh"
            return 1
        fi

        brew install cmake ninja git pkg-config python3
        print_success "Build tools installed (gcc/clang, make, cmake, python3)"

    else
        print_warning "Automatic build tools installation not supported"
    fi

    print_info "Verifying build tools..."
    if command_exists gcc; then
        GCC_VERSION=$(gcc --version | head -n1)
        print_success "gcc found: $GCC_VERSION"
    elif command_exists clang; then
        CLANG_VERSION=$(clang --version | head -n1)
        print_success "clang found: $CLANG_VERSION (using as C compiler)"
    else
        print_warning "No C compiler found (gcc or clang)"
    fi

    if command_exists make; then
        MAKE_VERSION=$(make --version | head -n1)
        print_success "make found: $MAKE_VERSION"
    else
        print_warning "make not found"
    fi

    if command_exists cmake; then
        CMAKE_VERSION=$(cmake --version | head -n1)
        print_success "cmake found: $CMAKE_VERSION"
    else
        print_warning "cmake not found"
    fi

    if command_exists python3; then
        PYTHON_VERSION=$(python3 --version)
        print_success "python3 found: $PYTHON_VERSION"
    elif command_exists python; then
        PYTHON_VERSION=$(python --version)
        print_success "python found: $PYTHON_VERSION"
    else
        print_warning "python not found"
    fi
}

generate_env_script() {
    print_header "Generating Environment Setup Script"

    ENV_SCRIPT="$HOME/.cml_env.sh"
    cat > "$ENV_SCRIPT" << 'EOF'
#!/bin/bash

if [ -d "/usr/local/cuda" ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
fi

if [ -d "/opt/vulkan" ]; then
    export VULKAN_SDK="/opt/vulkan"
    export PATH="$VULKAN_SDK/bin:$PATH"
    export LD_LIBRARY_PATH="$VULKAN_SDK/lib:$LD_LIBRARY_PATH"
    export VK_LAYER_PATH="$VULKAN_SDK/etc/vulkan/explicit_layer.d"
fi

if [ -d "/opt/rocm" ]; then
    export PATH="/opt/rocm/bin:$PATH"
    export LD_LIBRARY_PATH="/opt/rocm/lib:$LD_LIBRARY_PATH"
fi
EOF

    chmod +x "$ENV_SCRIPT"
    print_success "Environment script created: $ENV_SCRIPT"
    print_info "Add to your ~/.bashrc or ~/.zshrc:"
    echo "source ~/.cml_env.sh"
}

main() {
    print_header "C-ML Development Environment Setup"

    detect_os
    print_info "Detected OS: $OS ($OS_FAMILY)"

    if [ "$OS" = "unknown" ]; then
        print_error "Unsupported operating system: $OSTYPE"
        exit 1
    fi

    detect_gpu
    print_info "GPU Type: $GPU_TYPE"

    echo ""
    print_info "What would you like to install?"
    echo "1) Everything (recommended)"
    echo "2) LLVM only"
    echo "3) LLVM + CUDA"
    echo "4) LLVM + Vulkan"
    echo "5) Custom selection"
    echo ""
    read -p "Enter choice [1-5]: " choice

    case $choice in
        1)
            install_build_tools
            install_llvm
            install_cuda
            install_vulkan
            install_blas
            install_rocm
            ;;
        2)
            install_build_tools
            install_llvm
            ;;
        3)
            install_build_tools
            install_llvm
            install_cuda
            ;;
        4)
            install_build_tools
            install_llvm
            install_vulkan
            ;;
        5)
            install_build_tools
            for tool in llvm cuda vulkan blas rocm; do
                read -p "Install $tool? [y/N]: " ans
                if [ "$ans" = "y" ]; then
                    "install_$tool"
                fi
            done
            ;;
        *)
            print_error "Invalid choice"
            exit 1
            ;;
    esac

    generate_env_script

    print_header "Installation Complete!"
    print_info "Next steps:"
    echo "  source ~/.cml_env.sh"
    echo "  cmake -B build -DCMAKE_BUILD_TYPE=Release"
    echo "  cmake --build build -j"
}

main "$@"

if git rev-parse --show-toplevel >/dev/null 2>&1; then
    "$(git rev-parse --show-toplevel)/scripts/setup-hooks.sh" || true
fi

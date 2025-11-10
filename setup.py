"""
Setup script for Research Paper QA System
Automated installation and configuration
"""

import subprocess
import sys
import os
from pathlib import Path


def print_header(message):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(message)
    print("=" * 70 + "\n")


def run_command(command, description):
    """Run a shell command and handle errors."""
    print(f"📦 {description}...")
    try:
        subprocess.check_call(command, shell=True)
        print(f"✅ {description} - Success\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - Failed: {e}\n")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✅ Python version is compatible (3.8+)\n")
        return True
    else:
        print("❌ Python 3.8 or higher is required\n")
        print("Please install Python 3.8+ from https://www.python.org/downloads/")
        return False


def create_virtual_environment():
    """Create a virtual environment if it doesn't exist."""
    print_header("Setting Up Virtual Environment")
    
    venv_path = Path("venv")
    
    if venv_path.exists():
        print("ℹ️ Virtual environment already exists\n")
        return True
    
    print("Creating virtual environment...")
    return run_command(f"{sys.executable} -m venv venv", "Virtual environment creation")


def activate_instructions():
    """Print instructions for activating virtual environment."""
    print_header("Virtual Environment Activation")
    
    if sys.platform == "win32":
        print("To activate the virtual environment, run:")
        print("  venv\\Scripts\\activate\n")
    else:
        print("To activate the virtual environment, run:")
        print("  source venv/bin/activate\n")


def install_dependencies():
    """Install required dependencies."""
    print_header("Installing Dependencies")
    
    print("⚠️ This will download ~2GB of packages and may take 5-10 minutes")
    print("Please ensure you have a stable internet connection\n")
    
    # Determine pip command
    if sys.platform == "win32":
        pip_cmd = "venv\\Scripts\\pip"
    else:
        pip_cmd = "venv/bin/pip"
    
    # Upgrade pip
    if not run_command(f"{pip_cmd} install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{pip_cmd} install -r requirements.txt", "Installing requirements"):
        return False
    
    return True


def download_nltk_data():
    """Download required NLTK data."""
    print_header("Downloading NLTK Data")
    
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        print("✅ NLTK data downloaded\n")
        return True
    except Exception as e:
        print(f"⚠️ Could not download NLTK data: {e}")
        print("This is optional and won't prevent the system from working\n")
        return True


def create_directories():
    """Create necessary directories."""
    print_header("Creating Project Directories")
    
    directories = ['data', 'models', '.cache']
    
    for directory in directories:
        path = Path(directory)
        if not path.exists():
            path.mkdir()
            print(f"✅ Created directory: {directory}")
    
    print()
    return True


def run_tests():
    """Run system tests."""
    print_header("Running System Tests")
    
    print("Would you like to run system tests? (y/n): ", end='')
    response = input().strip().lower()
    
    if response == 'y':
        if sys.platform == "win32":
            python_cmd = "venv\\Scripts\\python"
        else:
            python_cmd = "venv/bin/python"
        
        return run_command(f"{python_cmd} test_system.py", "System tests")
    else:
        print("Skipping tests\n")
        return True


def print_success_message():
    """Print final success message with instructions."""
    print_header("🎉 Installation Complete!")
    
    print("The Research Paper QA System is now ready to use!\n")
    
    print("To start the application:\n")
    
    if sys.platform == "win32":
        print("  1. Activate virtual environment:")
        print("     venv\\Scripts\\activate\n")
        print("  2. Run the application:")
        print("     streamlit run app.py\n")
    else:
        print("  1. Activate virtual environment:")
        print("     source venv/bin/activate\n")
        print("  2. Run the application:")
        print("     streamlit run app.py\n")
    
    print("Quick tips:")
    print("  - First run will download models (~2GB) and may take a few minutes")
    print("  - Upload a research paper (PDF/DOCX/TXT)")
    print("  - Ask questions and get answers with citations")
    print("  - Check QUICKSTART.md for detailed usage instructions\n")
    
    print("For help and documentation:")
    print("  - Quick Start: QUICKSTART.md")
    print("  - Full Documentation: README.md")
    print("  - Test System: python test_system.py\n")
    
    print("=" * 70)


def main():
    """Main setup function."""
    print_header("Research Paper QA System - Automated Setup")
    
    print("This script will:")
    print("  1. Check Python version")
    print("  2. Create virtual environment")
    print("  3. Install dependencies (~2GB download)")
    print("  4. Configure the system")
    print("  5. Run tests (optional)\n")
    
    print("Estimated time: 10-15 minutes")
    print("Press Enter to continue or Ctrl+C to cancel...")
    input()
    
    # Run setup steps
    steps = [
        (check_python_version, "Python version check"),
        (create_virtual_environment, "Virtual environment creation"),
        (install_dependencies, "Dependencies installation"),
        (create_directories, "Directory creation"),
        (download_nltk_data, "NLTK data download"),
    ]
    
    for step_func, step_name in steps:
        if not step_func():
            print(f"\n❌ Setup failed at: {step_name}")
            print("Please check the error messages above and try again.")
            sys.exit(1)
    
    # Optional tests
    run_tests()
    
    # Success
    print_success_message()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error during setup: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)




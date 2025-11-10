#!/bin/bash
# run_biometric_system.sh

echo "Starting Biometric Authentication System..."
echo "========================================"

# Check Python version
python_version=$(python --version 2>&1)
echo "Python version: $python_version"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Run setup if needed
if [ ! -f "biometric_system.db" ]; then
    echo "Running initial setup..."
    python setup.py
fi

# Start the application
echo "Starting Flask application..."
python app.py

#!/bin/bash
# Script to serve the documentation locally

# Check if the build directory exists
if [ ! -d "build/html" ]; then
    echo "Documentation not found. Building it first..."
    ./generate_docs.sh
fi

echo "Starting local server at http://localhost:8000"
echo "Press Ctrl+C to stop the server"

# Change to the build/html directory and start a simple HTTP server
cd build/html && python -m http.server 8000 
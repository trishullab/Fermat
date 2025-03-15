#!/bin/bash
# Script to regenerate the documentation

# Parse command line arguments
SERVE=false
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --serve) SERVE=true ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

# Remove the build directory to force a complete rebuild
rm -rf build

# Generate API documentation
sphinx-apidoc -o source/api ../frame -f

# Build HTML documentation
make html

echo "Documentation built in build/html/"
echo "Open build/html/index.html in your web browser to view it."

# Serve the documentation if requested
if [ "$SERVE" = true ]; then
    echo "Starting local server at http://localhost:8000"
    echo "Press Ctrl+C to stop the server"
    cd build/html && python -m http.server 8000
fi 
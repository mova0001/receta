#!/bin/bash
# Chef Cam — API Server Startup Script
# =====================================
# Run this script to start the recipe API server with image support enabled.
#
# Usage:
#   cd ~/Documents/FIT5120/receta
#   bash start_server.sh

export PEXELS_API_KEY="pC0v7ZA9zltsdAFn8vOhCK87ynA19RgOY43tr0vBRUL2phPkHV4HxTzD"

echo "Starting Chef Cam API with Pexels image support..."
echo "Open http://localhost:8000/docs to test the API."
echo ""

uvicorn api:app --reload --port 8080

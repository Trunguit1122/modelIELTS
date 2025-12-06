#!/bin/bash
# IELTS Scoring API Server Launcher
# ==================================

echo "🚀 Starting IELTS Scoring API Server..."
echo ""
echo "📖 API Documentation will be available at:"
echo "   http://localhost:8000/docs"
echo ""
echo "🔧 Endpoints:"
echo "   POST /api/writing/score"
echo "   POST /api/speaking/score-text"
echo ""
echo "Press Ctrl+C to stop the server"
echo "================================"
echo ""

# Check if running in development or production mode
if [ "$1" == "prod" ]; then
    echo "🏭 Running in PRODUCTION mode..."
    uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4
else
    echo "🔧 Running in DEVELOPMENT mode..."
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
fi

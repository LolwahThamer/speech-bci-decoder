#!/bin/bash
# Double-click to open the dashboard. Keep this window open while you use it.
cd "$(dirname "$0")"
(sleep 1; open "http://localhost:8000/index.html") &
echo "Dashboard running at http://localhost:8000 - close this window to stop it."
python3 -m http.server 8000

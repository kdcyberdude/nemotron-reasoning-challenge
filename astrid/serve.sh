#!/usr/bin/env bash
cd "$(dirname "$0")"
PORT=8742
# Free the port if already in use
fuser -k ${PORT}/tcp 2>/dev/null && sleep 0.5
python3 server.py

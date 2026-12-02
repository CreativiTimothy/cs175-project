#!/usr/bin/env bash
# Mac/Linux version of run_quick.cmd (run: bash scripts/run_quick.sh)
set -e
cd "$(dirname "$0")/.."
python -m stockai all --config config/quick.yaml
echo "Finished. Start the dashboard with: streamlit run app/streamlit_app.py"

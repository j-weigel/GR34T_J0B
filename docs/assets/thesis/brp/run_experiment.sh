#!/bin/zsh
# Run the BRP_Aphantasia experiment with PsychoPy's bundled Python.
# Usage:  ./run_experiment.sh          (real run, fullscreen)
#         ./run_experiment.sh --pilot  (pilot mode: windowed, participant = "pilot")
export PYTHONHOME=/Applications/PsychoPy.app/Contents/Resources
cd "$(dirname "$0")"
exec /Applications/PsychoPy.app/Contents/MacOS/python BRP_Aphantasia.py "$@"

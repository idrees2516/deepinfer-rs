#!/bin/bash
# InstaBox deployment: downloads the LookAtMyQuant pack next to this script.
set -u
REPO="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB"
DEST="$(dirname "$0")/../models/lamq"
mkdir -p "$DEST"
cd "$DEST" || exit 1
if [ ! -f files.txt ]; then
  curl -s "https://huggingface.co/api/models/$REPO" | python3 -c "
import json, sys
d = json.load(sys.stdin)
for s in d.get('siblings', []):
    print(s['rfilename'])
" > files.txt
fi
while read -r f; do
  case "$f" in
    *.bin|*.safetensors)
      if [ ! -f "$f.done" ]; then
        echo "[$(date +%H:%M:%S)] fetch $f"
        curl -sL -C - --retry 5 -o "$f" "https://huggingface.co/$REPO/resolve/main/$f" && touch "$f.done" || echo "FAIL $f"
      fi
      ;;
    *)
      [ -s "$f" ] || curl -sL -o "$f" "https://huggingface.co/$REPO/resolve/main/$f" || echo "FAIL $f"
      ;;
  esac
done < files.txt
echo "ALL DONE $(du -sh . | cut -f1)"

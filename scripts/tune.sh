#!/usr/bin/env bash
# Submit config/tune.json to the running robot server (POST /tune): the
# integral term settings and the feedforward force, without a restart.
#
#   ./scripts/tune.sh                 # submit config/tune.json
#   ./scripts/tune.sh --show          # print the server's current values only
#   ./scripts/tune.sh --reset         # submit, and zero the integral offset
#   ./scripts/tune.sh --port 7001     # server on another port
#   ./scripts/tune.sh other.json      # submit another file
#
# Remove a key from the file to leave that setting as it is on the server.
# Not saved by the server: a restart goes back to its own defaults and flags.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILE="$REPO_ROOT/config/tune.json"
PORT=7000
SHOW=0
RESET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)  PORT="$2"; shift 2 ;;
    --show)  SHOW=1; shift ;;
    --reset) RESET=1; shift ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)       FILE="$1"; shift ;;
  esac
done
URL="http://localhost:${PORT}/tune"

show() {   # pretty-print a /tune reply; exit 1 when the server refused it
  python3 -c '
import json, sys
raw = sys.stdin.read()
try:
    d = json.loads(raw)
except ValueError:
    sys.exit("no usable reply from the server: " + (raw[:200] or "(empty)"))
if not d.get("ok"):
    sys.exit("REFUSED, nothing applied: " + str(d.get("error")))
i = d.get("integral")
print("feedforward force [N]:", d.get("feedforward_force"))
if i is None:
    print("integral term: off")
else:
    print("integral term: axes %s  gain %g  max_force %g  settle_s %g  max_speed %g  max_error %g"
          % (i["axes"], i["gain"], i["max_force"], i["settle_s"], i["max_speed"], i["max_error"]))
    print("  offset now [mm]: %s   limit [mm]: %s   integrating: %s   at limit: %s"
          % (i["offset_mm"], i["max_offset_mm"], i["integrating"], i["at_limit"]))
'
}

if [[ $SHOW -eq 1 ]]; then
  curl -sS --max-time 5 "$URL" | show
  exit
fi

[[ -f "$FILE" ]] || { echo "no such file: $FILE" >&2; exit 1; }
BODY="$(python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
if sys.argv[2] == "1":
    d["reset"] = True
print(json.dumps(d))' "$FILE" "$RESET")" || { echo "$FILE is not valid JSON" >&2; exit 1; }

echo "submitting $FILE -> $URL"
curl -sS --max-time 5 -X POST "$URL" -H 'Content-Type: application/json' -d "$BODY" | show

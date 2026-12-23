#!/usr/bin/env bash
# bash tests/release/speak_e2e.sh build/dromos
# Exercise the CLI with a fake Python. No network, weights or Python packages required.
set -euo pipefail
bin=${1:-build/dromos}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export HOME="$tmp/home" PATH="$tmp:$PATH" LOG="$tmp/log"
unset DROMOS_AURA_PYTHON
cat > "$tmp/python3" <<'EOF'
#!/usr/bin/env bash
set -eu
test "$1" = -I && test "$2" = -m || exit 20
echo "$3" >> "$LOG"
case "$3" in
  venv) mkdir -p "$4/bin"; cp "$0" "$4/bin/python"; touch "$4/pyvenv.cfg" ;;
  pip) [[ "$*" == *"https://huggingface.co/Lernex/Aura-1.0-Teacher/resolve/main/"*".whl#sha256="* ]] ;;
  aura.cli)
    if [ "$4" = --text ]; then test "$5" = "Hello"; exit; fi
    if [ "$4" = --voice ]; then test "$5" = "julian"; exit; fi
    test "$4" = --ref && test "$5" = "my voice.wav" && test "$6" = --text && test "$7" = "$PROMPT" || exit 22
    exit "${EXIT_CODE:-0}" ;;
  *) exit 21 ;;
esac
EOF
chmod +x "$tmp/python3"
export PROMPT='[calm] Say "$HOME" & $(echo test) literally.'
speak=("$bin" speak --ref "my voice.wav" --text "$PROMPT")
"$bin" speak --help | grep -q 'Aura 1.0 Teacher'
test "$("$bin" speak --list-voices | wc -l)" -eq 12
"$bin" speak --list-voices | grep -q "^cole .*claire"
if "${speak[@]}" --offline; then exit 1; fi
test ! -e "$LOG"
"${speak[@]}"
"${speak[@]}" --offline
test "$(cat "$LOG")" = "$(printf '%s\n' venv pip aura.cli aura.cli)"
"$bin" speak --text Hello --offline
"$bin" speak --voice julian --text Hello --offline
status=0
DROMOS_AURA_PYTHON="$tmp/python3" EXIT_CODE=12 "${speak[@]}" || status=$?
test "$status" = 12
echo "dromos speak passed"

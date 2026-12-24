#!/data/data/com.termux/files/usr/bin/bash
# Home-screen button for the phone. Needs the Termux:Widget app from the same place Termux came from (F-Droid or GitHub).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/.shortcuts" && chmod 700 "$HOME/.shortcuts"
cat > "$HOME/.shortcuts/Nirikshak" <<EOF
#!/data/data/com.termux/files/usr/bin/bash
cd "$repo"
termux-wake-lock || true
nirikshak --config configs/phone.toml station
termux-wake-unlock || true
EOF
chmod +x "$HOME/.shortcuts/Nirikshak"
echo "ok: add the Termux:Widget widget to the home screen and tap Nirikshak"

#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
if [[ $(id -u) == 0 || $(dpkg --print-architecture) != amd64 ]]; then
    echo '请以普通用户身份在 amd64 Ubuntu 上运行。' >&2
    exit 1
fi
runtime="$HOME/.local/share/qqbot-runtime"
if [[ -e "$runtime" || -L "$runtime" ]]; then
    echo "目录已存在，首次安装程序已退出。已有运行目录：$runtime" >&2
    exit 1
fi

sha256sum -c SHA256SUMS
mkdir -p -- "$(dirname -- "$runtime")"
stage=$(mktemp -d -- "$(dirname -- "$runtime")/.qqbot-install.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
dpkg-deb -x QQ_3.2.34_260924_amd64_01.deb "$stage"
app="$stage/opt/QQ/resources/app"
jq -e '.version == "3.2.34-53644"' "$app/package.json" >/dev/null
unzip -q NapCat.Shell.zip -d "$app/napcat"
test -f "$app/napcat/napcat.mjs"
cp -- "$app/package.json" "$app/package.qq-original.json"
cat > "$app/loadNapCat.cjs" <<'JS'
const path = require('node:path');
const { pathToFileURL } = require('node:url');
import(pathToFileURL(path.join(__dirname, 'napcat', 'napcat.mjs')).href);
JS
jq '.main = "./loadNapCat.cjs"' "$app/package.qq-original.json" > "$app/package.json"
mv -nT -- "$stage" "$runtime"
if [[ -d "$stage" ]]; then
    echo '另一进程已创建运行目录，请检查已安装版本。' >&2
    exit 1
fi
printf 'QQ 和 NapCat 已准备好。运行目录 %s\n' "$runtime"

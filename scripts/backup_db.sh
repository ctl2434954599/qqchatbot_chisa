#!/usr/bin/env bash
# 备份机器人数据库（SQLite 在线一致备份），默认保留最近 7 份。
# 用法: bash scripts/backup_db.sh [项目目录]
set -euo pipefail

DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="$DIR/data"
DB="$DATA/memory_nexus.db"
BACKUP_DIR="$DATA/backups"
KEEP="${QQBOT_BACKUP_KEEP:-7}"

if [ ! -f "$DB" ]; then
  echo "未找到数据库: $DB" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
TARGET="$BACKUP_DIR/memory_nexus-$STAMP.db"

python3 - "$DB" "$TARGET" <<'PY'
import sqlite3
import sys

source = sqlite3.connect("file:%s?mode=ro" % sys.argv[1], uri=True)
target = sqlite3.connect(sys.argv[2])
with target:
    source.backup(target)
target.close()
source.close()
print(sys.argv[2])
PY

# 只保留最近 KEEP 份
ls -1t "$BACKUP_DIR"/memory_nexus-*.db 2>/dev/null | tail -n "+$((KEEP + 1))" | while read -r old; do
  rm -f -- "$old"
done

echo "备份完成: $TARGET"

#!/usr/bin/env bash
# =============================================================================
# 账号文件同步脚本（rsync 备选方案）
# -----------------------------------------------------------------------------
# 仅当不能用 NFS 共享目录时使用。思路：指定一台机器为账号“主副本”，
# 另一台定时把文件拉过来。
#
# 注意（重要）：两个服务都在内存里缓存账号，且会写文件，双向 rsync 容易
# 互相覆盖、产生冲突。因此强烈建议用 NFS 让两台机器读写“同一份文件”，
# 而不是各自存一份再同步。本脚本仅作降级备用，且只做单向拉取。
#
# 用法：
#   ./sync-users.sh pull-from-ai       # 从 AI 服务器拉账号文件到本机
#   */5 * * * * /path/sync-users.sh pull-from-ai   # crontab 每 5 分钟
# =============================================================================
set -euo pipefail

AI_HOST="${SINAI_AI_HOST:-<AI服务器IP>}"     # AI 服务器地址（用环境变量 SINAI_AI_HOST 覆盖）
AI_USER="${SINAI_AI_USER:-root}"              # SSH 用户
AI_USERS_PATH="${SINAI_USERS_PATH:-/opt/sinai/data/api_users.json}"
LOCAL_USERS_PATH="${LOCAL_USERS_PATH:-./data/api_users.json}"

mode="${1:-pull-from-ai}"
case "$mode" in
  pull-from-ai)
    mkdir -p "$(dirname "$LOCAL_USERS_PATH")"
    rsync -avz --partial \
      "${AI_USER}@${AI_HOST}:${AI_USERS_PATH}" \
      "${LOCAL_USERS_PATH}"
    echo "已从 ${AI_HOST} 拉取账号文件到 ${LOCAL_USERS_PATH}"
    ;;
  *)
    echo "用法: $0 pull-from-ai" >&2
    exit 2
    ;;
esac

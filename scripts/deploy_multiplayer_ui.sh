#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
SERVICE_NAME="liars-multiplayer.service"
SERVICE_SRC="${REPO_DIR}/deploy/${SERVICE_NAME}"
SERVICE_DST="/etc/systemd/system/${SERVICE_NAME}"
ENV_DIR="/etc/liars-agent"
ENV_FILE="${ENV_DIR}/multiplayer.env"
ENV_EXAMPLE="${REPO_DIR}/deploy/multiplayer.env.example"
PORT=7860

usage() {
  cat <<EOF
用法: bash scripts/deploy_multiplayer_ui.sh <命令>

命令:
  --install      安装 systemd 服务单元并初始化 ${ENV_FILE}（自动生成口令、自动继承/同步 TINKER_API_KEY）
  --cutover      自动补齐并预检 ${ENV_FILE} -> 停旧 :${PORT} 进程 -> 启动并验活 ${SERVICE_NAME}
  --stop-legacy  仅安全停止当前占用 :${PORT} 的旧 liars_agent.ui 进程（完整保留对局数据）
  --status       查看服务状态与 /api/health
  --logs         跟踪查看 systemd 日志
  --stop         停止 ${SERVICE_NAME}
  --help         显示此帮助信息
EOF
}

prepare_env_file() {
  mkdir -p "${ENV_DIR}"
  chmod 700 "${ENV_DIR}"
  if [[ ! -f "${ENV_FILE}" ]]; then
    cp "${ENV_EXAMPLE}" "${ENV_FILE}"
  fi
  chmod 600 "${ENV_FILE}"

  "${PYTHON_BIN}" - "${ENV_FILE}" <<'PY'
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys

env_path = Path(sys.argv[1])
AUTH_ALPHABET = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def parse_kv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        out[k] = v
    return out


def systemd_global_env() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        text = subprocess.check_output(
            ["systemctl", "show-environment"], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return out
    for raw in text.splitlines():
        if "=" in raw:
            k, v = raw.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_shell_export(path: Path, var_name: str) -> str | None:
    """Safely extract `export VAR=...` or `VAR=...` without executing any shell code."""
    if not path.is_file():
        return None
    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(var_name)}\s*=\s*(.+?)\s*$")
    found: str | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = pattern.match(raw)
        if not m:
            continue
        val = m.group(1).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            # Strip trailing unquoted inline comment.
            val = val.split("#", 1)[0].strip()
        if val:
            found = val
    return found


def upsert_env_lines(lines: list[str], key: str, value: str | None) -> list[str]:
    """Update key=value in place, or comment it out when value is None."""
    key_re = re.compile(rf"^\s*{re.escape(key)}\s*=")
    replaced = False
    result: list[str] = []
    for line in lines:
        if key_re.match(line):
            if not replaced:
                if value is not None:
                    result.append(f"{key}={value}")
                else:
                    result.append(f"# {key}=")
                replaced = True
            # Drop duplicate active definitions of the same key.
            continue
        result.append(line)
    if not replaced and value is not None:
        result.append(f"{key}={value}")
    return result


lines = env_path.read_text(encoding="utf-8").splitlines()
current = parse_kv_file(env_path)
changed = False

# 1. Auto-generate LIARS_UI_AUTH if missing or still placeholder.
raw_auth = current.get("LIARS_UI_AUTH", "").strip()
if not raw_auth or "change_me_strong_password" in raw_auth:
    gen_pw = "".join(secrets.choice(AUTH_ALPHABET) for _ in range(16))
    lines = upsert_env_lines(lines, "LIARS_UI_AUTH", f"liars:{gen_pw}")
    changed = True
    print(
        f"Auto-generated strong LIARS_UI_AUTH (username: liars) in {env_path}. "
        f"Inspect with: grep '^LIARS_UI_AUTH=' {env_path}"
    )

# 2. Inherit or sync TINKER_API_KEY when LIARS_MODEL_CONFIG is enabled.
model_cfg = current.get("LIARS_MODEL_CONFIG", "").strip()
existing_key = current.get("TINKER_API_KEY", "").strip()
if model_cfg and not existing_key:
    sys_env = systemd_global_env()
    etc_env = parse_kv_file(Path("/etc/environment"))
    if sys_env.get("TINKER_API_KEY") or etc_env.get("TINKER_API_KEY"):
        # Remove any empty `TINKER_API_KEY=` line so systemd inherits global env cleanly.
        if "TINKER_API_KEY" in current:
            lines = upsert_env_lines(lines, "TINKER_API_KEY", None)
            changed = True
        src = "systemd global environment" if sys_env.get("TINKER_API_KEY") else "/etc/environment"
        print(f"TINKER_API_KEY will be inherited automatically from {src}.")
    else:
        synced_val: str | None = None
        synced_src: str | None = None
        if os.environ.get("TINKER_API_KEY", "").strip():
            synced_val = os.environ["TINKER_API_KEY"].strip()
            synced_src = "current shell environment"
        else:
            for candidate in (Path.home() / ".bashrc", Path.home() / ".profile", Path("/etc/profile")):
                val = parse_shell_export(candidate, "TINKER_API_KEY")
                if val:
                    synced_val = val
                    synced_src = str(candidate)
                    break
        if synced_val:
            lines = upsert_env_lines(lines, "TINKER_API_KEY", synced_val)
            changed = True
            print(f"Synced TINKER_API_KEY from {synced_src} into {env_path} (value redacted).")

if changed:
    tmp_path = env_path.with_suffix(".env.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp_path, env_path)
    os.chmod(env_path, 0o600)
PY
}

validate_env_file() {
  "${PYTHON_BIN}" - "${ENV_FILE}" "${REPO_DIR}" <<'PY'
import math
from pathlib import Path
import stat
import subprocess
import sys

env_path = Path(sys.argv[1])
repo_root = Path(sys.argv[2])
sys.path.insert(0, str(repo_root / "src"))

from liars_agent.ui.common import parse_auth_credentials, validate_multiplayer_log_path

if not env_path.is_file():
    sys.exit(f"ERROR: Environment file missing: {env_path}. Run --install first.")

mode = stat.S_IMODE(env_path.stat().st_mode)
if mode not in (0o600, 0o400):
    sys.exit(f"ERROR: {env_path} permissions must be 600 (currently {oct(mode)}). Run: chmod 600 {env_path}")


def parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if "=" not in line:
            if path == env_path:
                sys.exit(f"ERROR: Invalid syntax at {env_path}:{lineno}")
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


parsed = parse_kv(env_path)
etc_env = parse_kv(Path("/etc/environment"))
sys_env: dict[str, str] = {}
try:
    for raw in subprocess.check_output(
        ["systemctl", "show-environment"], text=True, stderr=subprocess.DEVNULL
    ).splitlines():
        if "=" in raw:
            k, v = raw.split("=", 1)
            sys_env[k.strip()] = v.strip()
except Exception:
    pass

# Compute effective service environment matching systemd precedence:
# systemd manager env < /etc/environment < multiplayer.env
effective = {**sys_env, **etc_env, **parsed}

raw_auth = parsed.get("LIARS_UI_AUTH", "").strip()
if not raw_auth:
    sys.exit("ERROR: LIARS_UI_AUTH must be set in multiplayer.env before public 0.0.0.0 cutover.")
try:
    pairs = parse_auth_credentials(raw_auth)
except ValueError as exc:
    sys.exit(f"ERROR: Invalid LIARS_UI_AUTH: {exc}")
if any(pw == "change_me_strong_password" for _, pw in (pairs or [])):
    sys.exit("ERROR: Please replace the placeholder password in LIARS_UI_AUTH before cutover.")

model_cfg = parsed.get("LIARS_MODEL_CONFIG", "").strip()
if model_cfg:
    cfg_path = Path(model_cfg)
    if not cfg_path.is_file():
        sys.exit(f"ERROR: LIARS_MODEL_CONFIG does not exist: {cfg_path}")
    tinker_key = effective.get("TINKER_API_KEY", "").strip()
    tinker_cmd = effective.get("TINKER_CREDENTIAL_CMD", "").strip()
    tinker_home = Path.home() / ".tinker"
    if not tinker_key and not tinker_cmd and not tinker_home.exists():
        sys.exit(
            "ERROR: LIARS_MODEL_CONFIG is set, but TINKER_API_KEY is missing from "
            "multiplayer.env, /etc/environment, systemd environment, and ~/.tinker."
        )

log_path = parsed.get("LIARS_LOG_PATH", "").strip()
if log_path:
    try:
        validate_multiplayer_log_path(log_path, repo_root=repo_root)
    except ValueError as exc:
        sys.exit(f"ERROR: Invalid LIARS_LOG_PATH: {exc}")

for key, max_val in (("LIARS_BUDGET_LIMIT_USD", 5000.0), ("LIARS_SESSION_BUDGET_USD", None)):
    raw_num = parsed.get(key, "").strip()
    if not raw_num:
        continue
    try:
        num = float(raw_num)
    except ValueError:
        sys.exit(f"ERROR: {key} must be a valid number, got {raw_num!r}")
    if not math.isfinite(num) or num <= 0.0 or (max_val is not None and num > max_val):
        sys.exit(f"ERROR: {key} out of valid range: {num}")

print(f"OK: Environment file {env_path} validated (model_config={'enabled' if model_cfg else 'rule_only'}).")
PY
}

stop_legacy_port_processes() {
  "${PYTHON_BIN}" - "${PORT}" <<'PY'
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

port = int(sys.argv[1])

def listening_pids() -> list[int]:
    out = subprocess.check_output(
        ["ss", "-tlnp", f"sport = :{port}"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    pids = sorted({int(m.group(1)) for m in re.finditer(r"pid=(\d+)", out)})
    return pids

def read_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return ""

pids = listening_pids()
if not pids:
    print(f"OK: Port {port} is already free.")
    sys.exit(0)

targets: list[int] = []
for pid in pids:
    cmd = read_cmdline(pid)
    if "liars_agent.ui" not in cmd:
        sys.exit(
            f"ERROR: Port {port} is occupied by unrelated process PID {pid}: {cmd!r}. Aborting."
        )
    targets.append(pid)

for pid in targets:
    print(f"Stopping legacy Liar's Agent UI process PID {pid} on port {port} (game logs untouched)...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

deadline = time.monotonic() + 10.0
while time.monotonic() < deadline:
    alive_pids = []
    for pid in targets:
        try:
            os.kill(pid, 0)
            alive_pids.append(pid)
        except ProcessLookupError:
            pass
    if not alive_pids and not listening_pids():
        print(f"OK: Port {port} released cleanly.")
        sys.exit(0)
    time.sleep(0.25)

sys.exit(f"ERROR: Timed out waiting for port {port} to be released (remaining PIDs: {listening_pids()}).")
PY
}

cmd_install() {
  prepare_env_file
  cp "${SERVICE_SRC}" "${SERVICE_DST}"
  chmod 644 "${SERVICE_DST}"
  systemctl daemon-reload
  echo "Installed ${SERVICE_DST} and reloaded systemd."
}

cmd_cutover() {
  prepare_env_file
  validate_env_file
  cp "${SERVICE_SRC}" "${SERVICE_DST}"
  chmod 644 "${SERVICE_DST}"
  systemctl daemon-reload
  if systemctl is-active --quiet "${SERVICE_NAME}"; then
    echo "Stopping existing ${SERVICE_NAME}..."
    systemctl stop "${SERVICE_NAME}"
  fi
  stop_legacy_port_processes
  echo "Starting ${SERVICE_NAME}..."
  systemctl enable --now "${SERVICE_NAME}"

  echo "Waiting for http://127.0.0.1:${PORT}/api/health (up to 30s)..."
  for _ in $(seq 1 60); do
    if resp="$(curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/api/health" 2>/dev/null)"; then
      echo "READY: ${resp}"
      return 0
    fi
    if ! systemctl is-active --quiet "${SERVICE_NAME}"; then
      echo "ERROR: ${SERVICE_NAME} exited unexpectedly. Recent logs:" >&2
      journalctl -u "${SERVICE_NAME}" -n 40 --no-pager >&2 || true
      return 1
    fi
    sleep 0.5
  done
  echo "ERROR: Health check timed out after 30s." >&2
  journalctl -u "${SERVICE_NAME}" -n 40 --no-pager >&2 || true
  return 1
}

cmd_status() {
  systemctl status "${SERVICE_NAME}" --no-pager || true
  echo "--- /api/health ---"
  curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/api/health" || echo "(unreachable)"
  echo ""
}

case "${1:-}" in
  --install)
    cmd_install
    ;;
  --cutover)
    cmd_cutover
    ;;
  --stop-legacy)
    stop_legacy_port_processes
    ;;
  --status)
    cmd_status
    ;;
  --logs)
    journalctl -u "${SERVICE_NAME}" -f
    ;;
  --stop)
    systemctl stop "${SERVICE_NAME}"
    echo "Stopped ${SERVICE_NAME}."
    ;;
  --help|-h|"")
    usage
    ;;
  *)
    echo "未知参数: $1" >&2
    usage >&2
    exit 2
    ;;
esac

#!/usr/bin/env bash
set -euo pipefail

# schwab-radar PR Review Context Collector (Read-Only)
# Usage: bash .agents/skills/pr-review/scripts/collect-pr-context.sh [target_ref_or_path]

TARGET="${1:-}"
MODE=""
DIFF_CMD=()
CHANGED_FILES=""
UNTRACKED_FILES=""
IN_GIT_REPO=0
HAS_HEAD=0
HAS_PARENT=0

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  IN_GIT_REPO=1
  if git rev-parse --verify HEAD >/dev/null 2>&1; then
    HAS_HEAD=1
    if git rev-parse --verify HEAD~1 >/dev/null 2>&1; then
      HAS_PARENT=1
    fi
  fi
fi

detect_scope() {
  if [[ "$IN_GIT_REPO" -eq 0 ]]; then
    MODE="non_git_workspace"
    return
  fi

  if [[ -n "$TARGET" ]]; then
    MODE="custom_target ($TARGET)"
    if [[ -e "$TARGET" ]]; then
      CHANGED_FILES="$(git status --porcelain -- "$TARGET" 2>/dev/null | awk '{print $NF}' || true)"
      if [[ -z "$CHANGED_FILES" && "$HAS_HEAD" -eq 1 && "$HAS_PARENT" -eq 1 ]]; then
        CHANGED_FILES="$(git diff --name-only HEAD~1..HEAD -- "$TARGET" 2>/dev/null || true)"
        DIFF_CMD=(git diff --stat HEAD~1..HEAD -- "$TARGET")
      elif [[ -n "$CHANGED_FILES" && "$HAS_HEAD" -eq 1 ]]; then
        DIFF_CMD=(git diff --stat HEAD -- "$TARGET")
      fi
    else
      CHANGED_FILES="$(git diff --name-only "$TARGET" 2>/dev/null || true)"
      DIFF_CMD=(git diff --stat "$TARGET")
    fi
    return
  fi

  local porcelain
  porcelain="$(git status --porcelain 2>/dev/null || true)"

  if [[ -n "$porcelain" ]]; then
    MODE="uncommitted (staged + unstaged + untracked)"
    local tracked_changes=""
    if [[ "$HAS_HEAD" -eq 1 ]]; then
      tracked_changes="$( { git diff --name-only; git diff --staged --name-only; } | sort -u )"
      DIFF_CMD=(git diff --stat HEAD)
    else
      tracked_changes="$(git diff --staged --name-only 2>/dev/null | sort -u || true)"
    fi
    UNTRACKED_FILES="$(git ls-files --others --exclude-standard 2>/dev/null || true)"
    CHANGED_FILES="$(printf "%s\n%s\n" "$tracked_changes" "$UNTRACKED_FILES" | sed '/^$/d' | sort -u)"
    return
  fi

  if [[ "$HAS_HEAD" -eq 0 ]]; then
    MODE="empty_git_repo (no commits yet)"
    return
  fi

  local current_branch
  current_branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "HEAD")"
  local default_branch=""
  if git show-ref --verify --quiet refs/heads/main; then
    default_branch="main"
  elif git show-ref --verify --quiet refs/heads/master; then
    default_branch="master"
  fi

  if [[ -n "$default_branch" && "$current_branch" != "$default_branch" ]]; then
    MODE="branch_diff (${default_branch}...${current_branch})"
    CHANGED_FILES="$(git diff --name-only "${default_branch}...HEAD" 2>/dev/null || true)"
    DIFF_CMD=(git diff --stat "${default_branch}...HEAD")
  elif [[ "$HAS_PARENT" -eq 1 ]]; then
    MODE="last_commit (HEAD~1..HEAD)"
    CHANGED_FILES="$(git diff --name-only HEAD~1..HEAD 2>/dev/null || true)"
    DIFF_CMD=(git diff --stat HEAD~1..HEAD)
  else
    MODE="initial_commit (HEAD)"
    CHANGED_FILES="$(git diff-tree --no-commit-id --name-only -r HEAD 2>/dev/null || true)"
    DIFF_CMD=(git show --stat --oneline HEAD)
  fi
}

detect_scope

DATA_LOADER_CHANGED=0
BACKTEST_CHANGED=0
SCANNER_CHANGED=0
DISCORD_BOT_CHANGED=0
PAPER_TRADER_CHANGED=0
I18N_CHANGED=0
LOGGING_CHANGED=0
TESTS_CHANGED=0
INFRA_CHANGED=0
SHARED_TEST_CONFIG_CHANGED=0
OTHER_PY_CHANGED=0
CHANGED_PY_FILES=""
RELATED_TESTS=""

add_related_test() {
  local test_path="$1"
  if [[ -f "$test_path" ]]; then
    RELATED_TESTS+="$test_path"$'\n'
  fi
}

while IFS= read -r file; do
  [[ -z "$file" ]] && continue
  if [[ "$file" == *.py && -f "$file" ]]; then
    CHANGED_PY_FILES+="$file"$'\n'
  fi
  case "$file" in
    src/radar/data/cli.py)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_data_loader.py"
      add_related_test "tests/test_cli.py"
      ;;
    src/radar/data/regime_map.py)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_regime_map.py"
      ;;
    src/radar/data/symbol_params.py)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_symbol_params.py"
      ;;
    src/radar/data/earnings.py|src/radar/data/news.py)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_event_guards.py"
      ;;
    src/radar/data/holdings.py)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_data_loader.py"
      add_related_test "tests/test_signal_scanner.py"
      add_related_test "tests/test_discord_bot.py"
      ;;
    src/radar/data/__init__.py)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_data_loader.py"
      add_related_test "tests/test_regime_map.py"
      add_related_test "tests/test_symbol_params.py"
      add_related_test "tests/test_event_guards.py"
      ;;
    src/radar/data/*)
      DATA_LOADER_CHANGED=1
      add_related_test "tests/test_data_loader.py"
      ;;
    src/radar/quant/crash_guard.py)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_crash_guard.py"
      add_related_test "tests/test_backtest_engine.py"
      add_related_test "tests/test_signal_scanner.py"
      ;;
    src/radar/quant/__init__.py)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_backtest_engine.py"
      add_related_test "tests/test_signal_scanner.py"
      add_related_test "tests/test_crash_guard.py"
      ;;
    src/radar/quant/*)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_backtest_engine.py"
      add_related_test "tests/test_signal_scanner.py"
      ;;
    src/radar/backtest/optimizer.py)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_auto_tuner.py"
      ;;
    src/radar/backtest/tune_cli.py)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_auto_tuner.py"
      add_related_test "tests/test_cli.py"
      ;;
    src/radar/backtest/cli.py)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_backtest_engine.py"
      add_related_test "tests/test_cli.py"
      ;;
    src/radar/backtest/__init__.py|src/radar/backtest/engine.py|src/radar/backtest/models.py)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_backtest_engine.py"
      add_related_test "tests/test_auto_tuner.py"
      ;;
    src/radar/backtest/*)
      BACKTEST_CHANGED=1
      add_related_test "tests/test_backtest_engine.py"
      ;;
    src/radar/i18n/*)
      I18N_CHANGED=1
      add_related_test "tests/test_i18n.py"
      ;;
    src/radar/scanner/cli.py)
      SCANNER_CHANGED=1
      add_related_test "tests/test_signal_scanner.py"
      add_related_test "tests/test_i18n.py"
      add_related_test "tests/test_cli.py"
      ;;
    src/radar/scanner/*)
      SCANNER_CHANGED=1
      add_related_test "tests/test_signal_scanner.py"
      add_related_test "tests/test_i18n.py"
      ;;
    src/radar/bot/cli.py)
      DISCORD_BOT_CHANGED=1
      add_related_test "tests/test_discord_bot.py"
      add_related_test "tests/test_i18n.py"
      add_related_test "tests/test_cli.py"
      ;;
    src/radar/bot/*)
      DISCORD_BOT_CHANGED=1
      add_related_test "tests/test_discord_bot.py"
      add_related_test "tests/test_i18n.py"
      ;;
    src/radar/execution/*)
      PAPER_TRADER_CHANGED=1
      add_related_test "tests/test_paper_trader.py"
      ;;
    src/radar/telemetry/cli.py)
      LOGGING_CHANGED=1
      add_related_test "tests/test_scanner_logging.py"
      add_related_test "tests/test_analyze_logs.py"
      add_related_test "tests/test_cli.py"
      ;;
    src/radar/telemetry/*)
      LOGGING_CHANGED=1
      add_related_test "tests/test_scanner_logging.py"
      add_related_test "tests/test_analyze_logs.py"
      ;;
    main.py|src/radar/*.py)
      OTHER_PY_CHANGED=1
      add_related_test "tests/test_cli.py"
      ;;
    tests/test_*.py)
      TESTS_CHANGED=1
      add_related_test "$file"
      ;;
    tests/conftest.py)
      TESTS_CHANGED=1
      SHARED_TEST_CONFIG_CHANGED=1
      ;;
    tests/*)
      TESTS_CHANGED=1
      ;;
    requirements.txt|pyproject.toml|pytest.ini)
      INFRA_CHANGED=1
      SHARED_TEST_CONFIG_CHANGED=1
      ;;
    .env.example|.gitignore|.agents/*|AGENTS.md|README.md|deploy/*)
      INFRA_CHANGED=1
      ;;
    *.py)
      OTHER_PY_CHANGED=1
      ;;
  esac
done <<< "$CHANGED_FILES"

AFFECTED=()
[[ "$DATA_LOADER_CHANGED" -eq 1 ]] && AFFECTED+=("data_loader")
[[ "$BACKTEST_CHANGED" -eq 1 ]] && AFFECTED+=("backtest")
[[ "$SCANNER_CHANGED" -eq 1 ]] && AFFECTED+=("scanner")
[[ "$DISCORD_BOT_CHANGED" -eq 1 ]] && AFFECTED+=("discord_bot")
[[ "$PAPER_TRADER_CHANGED" -eq 1 ]] && AFFECTED+=("paper_trader")
[[ "$I18N_CHANGED" -eq 1 ]] && AFFECTED+=("i18n")
[[ "$LOGGING_CHANGED" -eq 1 ]] && AFFECTED+=("logging")
[[ "$TESTS_CHANGED" -eq 1 ]] && AFFECTED+=("tests")
[[ "$INFRA_CHANGED" -eq 1 ]] && AFFECTED+=("infra")
[[ "$OTHER_PY_CHANGED" -eq 1 ]] && AFFECTED+=("python")
[[ "${#AFFECTED[@]}" -eq 0 ]] && AFFECTED+=("none")

CHANGED_PY_LIST="$(printf "%s" "$CHANGED_PY_FILES" | sed '/^$/d' | tr '\n' ' ' | sed 's/ *$//')"
if [[ "$SHARED_TEST_CONFIG_CHANGED" -eq 1 && -d "tests" ]]; then
  RELATED_TEST_LIST="tests/"
else
  RELATED_TEST_LIST="$(printf "%s" "$RELATED_TESTS" | sed '/^$/d' | sort -u | tr '\n' ' ' | sed 's/ *$//')"
fi

echo "=== SCHWAB-RADAR PR REVIEW CONTEXT ==="
if [[ "$IN_GIT_REPO" -eq 1 ]]; then
  echo "BRANCH: $(git symbolic-ref --short HEAD 2>/dev/null || git rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'unknown')"
  if [[ "$HAS_HEAD" -eq 1 ]]; then
    echo "LAST_COMMIT: $(git log -1 --oneline 2>/dev/null || echo 'none')"
  else
    echo "LAST_COMMIT: none"
  fi
else
  echo "BRANCH: non-git"
  echo "LAST_COMMIT: none"
fi
echo "MODE: $MODE"
echo "AFFECTED_COMPONENTS: ${AFFECTED[*]}"
echo "CHANGED_PY_FILES: ${CHANGED_PY_LIST:-none}"
echo "RELATED_TEST_FILES: ${RELATED_TEST_LIST:-none}"
echo ""
echo "--- CHANGED FILES ---"
if [[ -n "$CHANGED_FILES" ]]; then
  echo "$CHANGED_FILES"
else
  echo "(no changed files detected)"
fi

if [[ -n "$UNTRACKED_FILES" ]]; then
  echo ""
  echo "--- NEW UNTRACKED FILES ---"
  echo "$UNTRACKED_FILES"
fi

echo ""
echo "--- DIFF STAT ---"
if [[ "${#DIFF_CMD[@]}" -gt 0 ]]; then
  "${DIFF_CMD[@]}" 2>/dev/null || true
else
  echo "(no diff available)"
fi
echo "======================================"

#!/usr/bin/env bash
set -euo pipefail

# schwab-radar Commit Context Preparer
# Checks git working tree, guards against sensitive/generated files, stages all changes (-A),
# and prints structured staged context for commit message generation.

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "STATUS=not_a_git_repo"
  exit 1
fi

if [[ -z "$(git status --porcelain)" ]]; then
  echo "STATUS=clean"
  exit 0
fi

SENSITIVE_FILES=""
while IFS= read -r -d '' entry; do
  [[ -z "$entry" ]] && continue
  status="${entry:0:2}"
  path="${entry:3}"

  if [[ "${status:0:1}" == "R" || "${status:0:1}" == "C" ]]; then
    IFS= read -r -d '' _old_path || true
  fi

  base="$(basename "$path")"
  base_lower="${base,,}"

  case "$base_lower" in
    .env|.env.*)
      if [[ "$base_lower" != ".env.example" && "$base_lower" != ".env.template" && "$base_lower" != ".env.sample" ]]; then
        SENSITIVE_FILES+="$path"$'\n'
      fi
      ;;
    tokens.json|*.db|*.db-journal|*.db-wal|*.sqlite|*.sqlite3)
      SENSITIVE_FILES+="$path"$'\n'
      ;;
    *.pem|*.key|*.p12|*.pfx|*.jks|id_rsa*|id_ed25519*|.npmrc|.netrc)
      SENSITIVE_FILES+="$path"$'\n'
      ;;
    *credentials*.json|*secret*.json|*secrets*.yaml|*secrets*.yml)
      SENSITIVE_FILES+="$path"$'\n'
      ;;
  esac

  case "$path" in
    data/*|outputs/*)
      SENSITIVE_FILES+="$path"$'\n'
      ;;
  esac
done < <(git status --porcelain -z -uall)

if [[ -n "$SENSITIVE_FILES" ]]; then
  echo "STATUS=sensitive_detected"
  echo "--- SENSITIVE FILES ---"
  printf "%s" "$SENSITIVE_FILES"
  exit 0
fi

git add -A

if git diff --staged --quiet; then
  echo "STATUS=clean"
  exit 0
fi

NEEDS_TEST=0
while IFS= read -r -d '' staged_path; do
  case "$staged_path" in
    *.py|tests/*|requirements.txt|pyproject.toml|pytest.ini|setup.cfg)
      NEEDS_TEST=1
      break
      ;;
  esac
done < <(git diff --staged --name-only -z)

echo "STATUS=staged"
echo "BRANCH=$(git symbolic-ref --short HEAD 2>/dev/null || git rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'HEAD')"
echo "NEEDS_TEST=$NEEDS_TEST"
echo ""
echo "--- RECENT COMMITS ---"
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  git log -n 5 --oneline
else
  echo "(no commits yet)"
fi
echo ""
echo "--- STAGED FILES ---"
git diff --staged --name-status
echo ""
echo "--- STAGED STAT ---"
git diff --staged --stat

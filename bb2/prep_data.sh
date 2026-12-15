#!/usr/bin/env bash
# bb2-data 브랜치(결과 전용, 코드 브랜치와 분리)를 ./data 로 준비한다.
set -e
URL="https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
if git ls-remote --exit-code --heads "$URL" bb2-data >/dev/null 2>&1; then
  git clone -q --depth 30 --branch bb2-data --single-branch "$URL" data
else
  mkdir -p data
  cd data
  git init -q -b bb2-data
  git remote add origin "$URL"
  printf '# bb2 결과 데이터\n\n볼린저 더블돌파 v2 검색기(bb2/)가 자동으로 쓰는 결과입니다. 사람이 고치지 않습니다.\n' > README.md
  cd ..
fi
cd data
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

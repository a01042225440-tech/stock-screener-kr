#!/usr/bin/env bash
# ./data 변경분을 bb2-data 브랜치로 올린다(다른 실행과 겹치면 다시 받아 붙인 뒤 재시도).
cd data || exit 0
git add -A
if git diff --cached --quiet; then echo "변경 없음"; exit 0; fi
git commit -q -m "${1:-bb2 data}"
for i in 1 2 3 4 5; do
  if git push -q origin HEAD:bb2-data; then echo "올림"; exit 0; fi
  git pull -q --rebase origin bb2-data || true
  sleep $((i * 5))
done
echo "올리기 실패"; exit 1

#!/usr/bin/env bash
# Exits non-zero if any assertion fails.
cd "$(dirname "$0")/../.." || exit 2
python3 -m unittest discover -s course-labs/r42-t042 -p "test_*.py" 2>&1 | tee work/R42-T042/test_output.log
rc=${PIPESTATUS[0]}
python3 course-labs/r42-t042/split_manifest.py > work/R42-T042/actual_splits.json || rc=1
diff <(python3 -c "import json;print(json.dumps({'train':['t1','t2','t3','t6'],'validation':['t5'],'test':['t4']}))") work/R42-T042/actual_splits.json \
  > work/R42-T042/expected_vs_actual.diff && echo "expected == actual" || rc=1
{ python3 --version; echo "unittest stdlib; seed=42"; } > work/R42-T042/versions.txt 2>&1
echo "exit code: $rc" | tee work/R42-T042/exit_code.log
exit $rc

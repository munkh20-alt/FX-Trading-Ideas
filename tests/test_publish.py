"""Сайтыг хэзээ шинэчлэх шийдвэр (.github/scripts/pages_action.sh) ба кодын Python 3.11 нийцтэй байдал."""
import ast
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A, B = "2026-12-25T03:00:00+00:00", "2026-12-25T02:00:00+00:00"
PC, BOT = "fxbot-publisher", "github-actions[bot]"


@pytest.mark.skipif(not shutil.which("bash"), reason="bash алга")
@pytest.mark.parametrize("env,want", [
    (dict(EVENT="schedule", AUTHOR=BOT, AGE=4000, BRANCH_AT=A, LIVE_AT=A), "build"),        # цаг өнгөрсөн
    (dict(EVENT="schedule", AUTHOR=BOT, AGE=600, BRANCH_AT=A, LIVE_AT=A), "skip"),          # саяхан
    (dict(EVENT="schedule", AUTHOR=BOT, AGE=600, BRANCH_AT=A, LIVE_AT=B), "redeploy"),      # сайт хоцорсон
    (dict(EVENT="schedule", AUTHOR=BOT, AGE=600, BRANCH_AT=A, LIVE_AT=""), "redeploy"),     # сайт уншигдсангүй
    (dict(EVENT="schedule", AUTHOR=PC, AGE=4000, BRANCH_AT=A, LIVE_AT=A), "skip"),          # MT5 үнэ давуу
    (dict(EVENT="schedule", AUTHOR=PC, AGE=4000, BRANCH_AT=A, LIVE_AT=B), "redeploy"),
    (dict(EVENT="schedule", AUTHOR=PC, AGE=8000, BRANCH_AT=A, LIVE_AT=A), "build"),         # компьютер унтарсан
    (dict(EVENT="schedule", AUTHOR="none", AGE=999999, BRANCH_AT="", LIVE_AT=""), "build"), # gh-pages алга
    (dict(EVENT="workflow_dispatch", AUTHOR=BOT, AGE=600, BRANCH_AT=A, LIVE_AT=A), "build"),
    (dict(EVENT="workflow_dispatch", AUTHOR=PC, AGE=600, BRANCH_AT=A, LIVE_AT=A), "redeploy"),
    (dict(EVENT="workflow_dispatch", FORCE="true", AUTHOR=PC, AGE=600, BRANCH_AT=A, LIVE_AT=A), "build"),
])
def test_pages_action(env, want):
    r = subprocess.run(["bash", os.path.join(ROOT, ".github", "scripts", "pages_action.sh")], capture_output=True, text=True,
                       env={"PATH": os.environ["PATH"], **{k: str(v) for k, v in env.items()}}, check=True)
    assert r.stdout.strip() == want


def test_no_nested_quotes_in_fstrings():
    """Python 3.11-д f-string дотор ижил хашилт давхцвал бүх модуль ачаалагдахгүй (3.12-д л зөвшөөрсөн)."""
    py = shutil.which("python3.11")
    files = [os.path.join(ROOT, "fivers_bot", f) for f in os.listdir(os.path.join(ROOT, "fivers_bot")) if f.endswith(".py")]
    if not py:
        for f in files:
            with open(f, encoding="utf-8") as fh:
                ast.parse(fh.read(), f)
        pytest.skip("python3.11 алга — зөвхөн энэ хувилбараар шалгав")
    code = "import ast,sys\nfor f in sys.argv[1:]: ast.parse(open(f,encoding='utf-8').read(), f)"
    r = subprocess.run([py, "-c", code, *files], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

from pathlib import Path


def test_runtime_code_never_imports_pspf_audit_tree():
    root = Path(__file__).resolve().parents[1] / "grn_baselines"
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "from grn_audit" in text or "import grn_audit" in text:
            offenders.append(str(path))
    assert offenders == []

"""Gate 1-3 binary hygiene & repository privacy tests for synthdid-silicon."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "dist" / "synthdid_arm64"
C_BIN_PATH = ROOT / "dist" / "synthdid_c"
C_SIMD_BIN_PATH = ROOT / "dist" / "synthdid_c_simd"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")


def test_binaries_exist_and_arm64_under_64kib() -> None:
    assert BIN_PATH.exists(), f"Missing ARM64 binary: {BIN_PATH}"
    assert C_BIN_PATH.exists(), f"Missing strict C binary: {C_BIN_PATH}"
    assert C_SIMD_BIN_PATH.exists(), f"Missing NEON-SIMD C binary: {C_SIMD_BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 <= size <= 65536, f"Binary size {size} B outside [4096, 65536]"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(
        ["nm", "-u", str(BIN_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"nm -u failed (rc={proc.returncode}): {proc.stderr}"
    # Standalone syscall-only Mach-O has no imported symbols -> stdout must be empty
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols: {proc.stdout}"


def test_valid_codesign() -> None:
    proc = subprocess.run(
        ["codesign", "-vvv", str(BIN_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"codesign failed: {proc.stderr}"
    assert "valid on disk" in proc.stderr


def test_neon_opcodes_and_clean_prologues() -> None:
    proc = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )
    disasm = proc.stdout
    assert ".long" not in disasm, "Found undecodable .long instruction word in __text"
    # Reject both literal `mov xN, sp` and misencoded reg-31 SP moves (`mov xN, xzr`)
    assert re.search(r"mov\s+x\d+,\s*sp\b", disasm) is None, "Found prohibited mov x*, sp in binary"
    assert re.search(r"mov\s+x\d+,\s*xzr\b", disasm) is None, (
        "Found suspicious mov x*, xzr (possible reg-31 SP encoding bug)"
    )

    neon_alu = re.findall(r"\t(?:fmla|fadd|fsub|fmul|dup|eor)\.(?:2d|16b)|\tfaddp\t", disasm)
    neon_mem = re.findall(r"\t(?:ldp|stp|ldr|str)\tq\d+", disasm)
    assert len(neon_alu) >= 20 and len(neon_mem) >= 15, (
        f"Insufficient NEON density: alu={len(neon_alu)}, mem={len(neon_mem)}"
    )


def test_no_private_paths_or_github_workflows() -> None:
    workflows = ROOT / ".github" / "workflows"
    assert not workflows.exists(), "Hosted .github/workflows prohibited under local-CI policy"

    scan_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml"}
    offenders: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or "dist" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix in scan_exts:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if PRIVATE_PATH_RE.search(text):
                offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"Found hardcoded private local paths in: {offenders}"

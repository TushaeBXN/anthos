"""Checkpoint signing: valid files verify; any change to the file, the manifest or the key is caught."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import checkpoint_signing as S


@pytest.fixture
def key():
    return bytes(range(32))


@pytest.fixture
def ckpt(tmp_path):
    path = tmp_path / "step_000100.pt"
    torch.manual_seed(0)
    torch.save({"model": {"w": torch.randn(64, 64, dtype=torch.bfloat16)}, "step": 100}, path)
    return path


def test_signed_checkpoint_verifies(ckpt, key):
    m = S.sign_checkpoint(ckpt, key)
    assert m == S.manifest_path(ckpt) and m.name == "step_000100.pt.sig.json"
    assert S.verify_checkpoint(ckpt, key) == (True, "valid")


def test_changed_weights_are_caught(ckpt, key):
    S.sign_checkpoint(ckpt, key)
    state = torch.load(ckpt, weights_only=False)
    state["model"]["w"] += 1
    torch.save(state, ckpt)
    ok, reason = S.verify_checkpoint(ckpt, key)
    assert not ok and "changed" in reason


def test_single_flipped_byte_is_caught(ckpt, key):
    S.sign_checkpoint(ckpt, key)
    data = bytearray(ckpt.read_bytes())
    data[len(data) // 2] ^= 0x01                       # same size, one bit different
    ckpt.write_bytes(bytes(data))
    ok, reason = S.verify_checkpoint(ckpt, key)
    assert not ok and "hash" in reason


def test_manifest_rewritten_without_the_key_is_caught(ckpt, key):
    """An attacker who replaces the file and updates size and hash in the manifest still lacks the key."""
    S.sign_checkpoint(ckpt, key)
    torch.save({"model": {"w": torch.zeros(64, 64)}, "step": 100}, ckpt)
    m = S.manifest_path(ckpt)
    manifest = json.loads(m.read_text())
    manifest.update(size=ckpt.stat().st_size, sha256=S.file_sha256(ckpt))
    m.write_text(json.dumps(manifest))
    ok, reason = S.verify_checkpoint(ckpt, key)
    assert not ok and "forged" in reason


def test_swapped_file_is_caught(ckpt, key, tmp_path):
    """A validly signed file renamed over another checkpoint, together with its manifest."""
    other = tmp_path / "step_000200.pt"
    torch.save({"step": 200}, other)
    S.sign_checkpoint(ckpt, key)
    os.replace(ckpt, other)
    os.replace(S.manifest_path(ckpt), S.manifest_path(other))
    ok, reason = S.verify_checkpoint(other, key)
    assert not ok and "swapped" in reason


def test_wrong_key_and_missing_manifest_fail(ckpt, key):
    assert S.verify_checkpoint(ckpt, key) == (False, "no signature manifest (step_000100.pt.sig.json)")
    S.sign_checkpoint(ckpt, key)
    ok, reason = S.verify_checkpoint(ckpt, bytes(32))
    assert not ok and "different key" in reason


def test_garbled_manifest_fails_cleanly(ckpt, key):
    S.sign_checkpoint(ckpt, key)
    S.manifest_path(ckpt).write_text("not json")
    assert S.verify_checkpoint(ckpt, key) == (False, "signature manifest is unreadable")


def test_verified_torch_load_refuses_before_loading(ckpt, key, monkeypatch):
    S.sign_checkpoint(ckpt, key)
    assert S.verified_torch_load(ckpt, key, weights_only=False)["step"] == 100

    ckpt.write_bytes(ckpt.read_bytes() + b"x")
    loaded = []
    monkeypatch.setattr(torch, "load", lambda *a, **k: loaded.append(1))
    with pytest.raises(S.CheckpointVerificationError):
        S.verified_torch_load(ckpt, key, weights_only=False)
    assert loaded == []                                  # torch.load (which can run pickled code) never ran


def test_keygen_is_private_and_refuses_to_overwrite(tmp_path):
    path = S.generate_key(tmp_path / "keys" / "k.key")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(S.load_key(path)) == 32
    with pytest.raises(FileExistsError):
        S.generate_key(path)
    assert S.key_id(S.load_key(path)) != S.load_key(path).hex()[:16]   # the id does not leak the key


def test_cli_sign_and_verify_exit_codes(ckpt, tmp_path):
    keyfile = tmp_path / "cli.key"
    run = lambda *args: subprocess.run([sys.executable, str(ROOT / "checkpoint_signing.py"), "--key", str(keyfile), *args],
                                       capture_output=True, text=True)
    assert run("verify", str(ckpt)).returncode == 1                 # no key yet
    assert run("keygen").returncode == 0
    assert run("keygen").returncode == 1                            # refuses to overwrite
    assert run("sign", str(ckpt)).returncode == 0
    assert run("verify", str(ckpt)).returncode == 0
    ckpt.write_bytes(ckpt.read_bytes() + b"x")
    r = run("verify", str(ckpt))
    assert r.returncode == 1 and "FAIL" in r.stdout


def test_checked_load_policy(ckpt, key):
    """Training loader: verify when it can, warn on legacy/keyless loads, refuse tampering and strict-mode gaps."""
    warnings = []
    assert S.checked_torch_load(ckpt, key, log=warnings.append, weights_only=False)["step"] == 100
    assert len(warnings) == 1 and "unsigned" in warnings[0]                       # legacy checkpoint: warn, load
    with pytest.raises(S.CheckpointVerificationError):
        S.checked_torch_load(ckpt, key, require_signed=True, weights_only=False)  # strict: refuse unsigned

    S.sign_checkpoint(ckpt, key)
    warnings.clear()
    assert S.checked_torch_load(ckpt, key, log=warnings.append, weights_only=False)["step"] == 100
    assert warnings == []                                                          # signed and valid: silent
    with pytest.raises(S.CheckpointVerificationError):
        S.checked_torch_load(ckpt, None, require_signed=True, weights_only=False)  # strict: refuse without key

    ckpt.write_bytes(ckpt.read_bytes() + b"x")
    with pytest.raises(S.CheckpointVerificationError):
        S.checked_torch_load(ckpt, key, weights_only=False)                        # tampered: always refused


def test_try_load_key_returns_none_without_a_key(tmp_path):
    assert S.try_load_key(tmp_path / "missing.key") is None

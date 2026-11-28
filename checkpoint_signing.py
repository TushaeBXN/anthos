"""
checkpoint_signing.py: detect tampered or swapped checkpoints before loading them.

Each checkpoint gets a manifest next to it, `<file>.sig.json`, holding the file's
size, its SHA-256 and an HMAC-SHA256 signature over those fields made with a
secret key that never leaves your machines. Verification re-hashes the file and
re-checks the signature, so changing the weights, swapping in another file or
editing the manifest without the key all fail.

Why sign the file bytes (not the loaded weights): it covers everything in the
file, it streams (no memory spike for big checkpoints), and it can run BEFORE
torch.load. That matters because torch.load(..., weights_only=False) executes
any code pickled inside the file: verify first, then load.

Standard library only. The key is shared-secret (HMAC): every machine that
verifies needs a copy of it, so treat it like a password. Never commit it.

Usage:
    python checkpoint_signing.py keygen                  # once, creates ~/.anthos/keys/checkpoint_hmac.key
    python checkpoint_signing.py sign   checkpoints/run/step_010000.pt
    python checkpoint_signing.py verify checkpoints/run/step_010000.pt

    from checkpoint_signing import verified_torch_load
    state = verified_torch_load(path, map_location="cpu", weights_only=False)

The key path can be changed with --key or the ANTHOS_SIGNING_KEY environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

FORMAT = "anthos-ckpt-sig/1"
ALGORITHM = "hmac-sha256"
MANIFEST_SUFFIX = ".sig.json"
DEFAULT_KEY_PATH = Path.home() / ".anthos" / "keys" / "checkpoint_hmac.key"
_CHUNK = 8 * 1024 * 1024


class CheckpointVerificationError(Exception):
    """The checkpoint is missing a valid signature, or does not match it."""


# ── Keys ─────────────────────────────────────────────────────────────────────

def default_key_path() -> Path:
    env = os.environ.get("ANTHOS_SIGNING_KEY")
    return Path(env).expanduser() if env else DEFAULT_KEY_PATH


def generate_key(path: str | Path | None = None, overwrite: bool = False) -> Path:
    """Create a new 256-bit key file readable only by you. Refuses to replace an existing key."""
    path = Path(path).expanduser() if path else default_key_path()
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; replacing it would invalidate every existing signature")
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(secrets.token_hex(32) + "\n")
    os.chmod(path, 0o600)
    return path


def load_key(path: str | Path | None = None) -> bytes:
    path = Path(path).expanduser() if path else default_key_path()
    if not path.exists():
        raise FileNotFoundError(f"no signing key at {path}; create one with: python checkpoint_signing.py keygen")
    key = bytes.fromhex(path.read_text().strip())
    if len(key) < 32:
        raise ValueError(f"signing key at {path} is shorter than 256 bits")
    return key


def key_id(key: bytes) -> str:
    """A short public fingerprint of the key (safe to store in manifests; does not reveal the key)."""
    return hashlib.sha256(b"anthos-key-id:" + key).hexdigest()[:16]


# ── Hashing and signatures ───────────────────────────────────────────────────

def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def manifest_path(ckpt_path: str | Path) -> Path:
    p = Path(ckpt_path)
    return p.with_name(p.name + MANIFEST_SUFFIX)


def _canonical(fields: dict) -> bytes:
    return json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _sign_fields(fields: dict, key: bytes) -> str:
    return hmac.new(key, _canonical(fields), hashlib.sha256).hexdigest()


def sign_checkpoint(ckpt_path: str | Path, key: bytes | None = None) -> Path:
    """Write `<ckpt>.sig.json` for this file. Returns the manifest path."""
    key = key if key is not None else load_key()
    ckpt_path = Path(ckpt_path)
    fields = {
        "format":    FORMAT,
        "algorithm": ALGORITHM,
        "file":      ckpt_path.name,
        "size":      ckpt_path.stat().st_size,
        "sha256":    file_sha256(ckpt_path),
        "signed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "key_id":    key_id(key),
    }
    manifest = dict(fields, signature=_sign_fields(fields, key))
    out = manifest_path(ckpt_path)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(out)
    return out


def verify_checkpoint(ckpt_path: str | Path, key: bytes | None = None) -> tuple[bool, str]:
    """Returns (ok, reason). Checks the signature first, then the file against it."""
    key = key if key is not None else load_key()
    ckpt_path = Path(ckpt_path)
    mpath = manifest_path(ckpt_path)
    if not ckpt_path.exists():
        return False, f"checkpoint not found: {ckpt_path}"
    if not mpath.exists():
        return False, f"no signature manifest ({mpath.name})"
    try:
        manifest = json.loads(mpath.read_text())
        signature = manifest.pop("signature")
    except (ValueError, KeyError, AttributeError):
        return False, "signature manifest is unreadable"

    if manifest.get("format") != FORMAT or manifest.get("algorithm") != ALGORITHM:
        return False, "unsupported signature format"
    if manifest.get("key_id") != key_id(key):
        return False, "signed with a different key"
    if not hmac.compare_digest(str(signature), _sign_fields(manifest, key)):
        return False, "signature does not match the manifest (manifest edited or forged)"
    if manifest.get("file") != ckpt_path.name:
        return False, f"manifest is for {manifest.get('file')!r}, not {ckpt_path.name!r} (file swapped or renamed)"
    if ckpt_path.stat().st_size != manifest.get("size"):
        return False, "file size differs from the signed size (file changed)"
    if file_sha256(ckpt_path) != manifest.get("sha256"):
        return False, "file contents differ from the signed hash (file changed)"
    return True, "valid"


def try_load_key(path: str | Path | None = None) -> bytes | None:
    """The signing key, or None if this machine has none (training must keep working without one)."""
    try:
        return load_key(path)
    except (FileNotFoundError, ValueError):
        return None


def checked_torch_load(ckpt_path: str | Path, key: bytes | None, require_signed: bool = False,
                       log=print, **torch_load_kwargs):
    """
    Load a checkpoint for training, verifying it when possible.

      signed + key present       -> verify; refuse a file that fails
      unsigned or no key         -> refuse if require_signed, else warn and load
                                    (older checkpoints predate signing; a machine may lack the key)
    """
    has_manifest = manifest_path(ckpt_path).exists()
    if key is not None and has_manifest:
        return verified_torch_load(ckpt_path, key, **torch_load_kwargs)
    why = "no signing key on this machine" if key is None else "checkpoint is unsigned"
    if require_signed:
        raise CheckpointVerificationError(f"{ckpt_path}: {why} (--require-signed)")
    log(f"WARNING: loading {ckpt_path} without verification: {why}")
    import torch
    return torch.load(ckpt_path, **torch_load_kwargs)


def verified_torch_load(ckpt_path: str | Path, key: bytes | None = None, **torch_load_kwargs):
    """Verify the signature, and only then torch.load the file. Raises CheckpointVerificationError on failure."""
    ok, reason = verify_checkpoint(ckpt_path, key)
    if not ok:
        raise CheckpointVerificationError(f"{ckpt_path}: {reason}")
    import torch
    return torch.load(ckpt_path, **torch_load_kwargs)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sign and verify Anthos checkpoints.")
    ap.add_argument("--key", help=f"key file (default: $ANTHOS_SIGNING_KEY or {DEFAULT_KEY_PATH})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen", help="create a new signing key (refuses to overwrite)")
    for name in ("sign", "verify"):
        p = sub.add_parser(name, help=f"{name} one or more checkpoint files")
        p.add_argument("files", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd == "keygen":
        try:
            path = generate_key(a.key)
        except FileExistsError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"created signing key {path} (id {key_id(load_key(path))}); keep it private, never commit it")
        return 0

    try:
        key = load_key(a.key)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    failed = 0
    for f in a.files:
        if a.cmd == "sign":
            print(f"signed  {f} -> {sign_checkpoint(f, key).name}")
        else:
            ok, reason = verify_checkpoint(f, key)
            print(f"{'OK  ' if ok else 'FAIL'}  {f}: {reason}")
            failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

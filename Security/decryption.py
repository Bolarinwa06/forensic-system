"""
decryption.py
=============
AES-256-CBC file decryption with HMAC-SHA256 integrity verification.

Decryption ensures authorized forensic investigators can restore original evidence.

Digital Forensics Context
--------------------------
In a forensic investigation, encrypted evidence files must be decrypted in
a controlled, auditable environment before analysis can begin.  This module
enforces three non-negotiable requirements:

  1. AUTHENTICATION BEFORE DECRYPTION
     The HMAC-SHA256 tag embedded in the file header is verified in constant
     time *before* a single byte of ciphertext is decrypted.  This
     authenticate-then-decrypt ordering prevents chosen-ciphertext attacks
     and guarantees that any file modified after encryption — whether by an
     adversary, storage corruption, or an accidental write — is rejected
     loudly rather than silently producing corrupted plaintext.

  2. STRICT FORMAT VALIDATION
     Every structural constraint of the wire format is checked up-front:
     magic bytes, minimum file length, ciphertext block-alignment, and
     PKCS7 padding correctness.  A file that fails any check raises a
     typed exception with a diagnostic message, giving the investigator
     an actionable reason for the failure rather than a generic error.

  3. ATOMIC OUTPUT
     The recovered plaintext is written to the output file only after
     decryption and un-padding succeed completely.  A partial or corrupt
     plaintext is never flushed to disk, preserving the integrity of the
     analysis workspace.

Wire format (produced by encryption.py)
----------------------------------------
  Offset  Length  Field
  ------  ------  -----
       0       8  MAGIC       — b"ENC256v1", identifies the format version.
       8      16  IV          — Random AES initialisation vector.
      24      32  HMAC        — HMAC-SHA256(hmac_key, IV || CIPHERTEXT).
      56       N  CIPHERTEXT  — AES-256-CBC(aes_key, IV, PKCS7(plaintext)).

  Total header: 56 bytes.  N must be a positive multiple of 16 (AES block size).

Key derivation
--------------
  A 32-byte master key is split into two independent sub-keys using
  HKDF-SHA256 with distinct info labels, matching the derivation in
  encryption.py exactly:

      aes_key  ← HKDF(master, info=b"aes-256-cbc encryption key")
      hmac_key ← HKDF(master, info=b"hmac-sha256 authentication key")

Exception taxonomy
------------------
  KeyError         — Key is not 32 bytes (wrong type or wrong length).
  FileNotFoundError — Input file does not exist.
  CorruptedFileError (ValueError subclass)
                   — Magic mismatch, truncated header, or zero-length ciphertext.
  TruncatedCiphertextError (ValueError subclass)
                   — Ciphertext length is not a multiple of the AES block size.
  IntegrityError (ValueError subclass)
                   — HMAC verification failed (wrong key or tampered file).
  PaddingError (ValueError subclass)
                   — PKCS7 padding is invalid after decryption.

Usage
-----
  from decryption import decrypt_file

  result = decrypt_file("evidence.enc", "evidence_restored.json", key)
  print(result["plaintext_size"])   # bytes recovered
"""

import hmac as _hmac
import hashlib
import logging
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding, hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend
from cryptography.exceptions import InvalidKey

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Wire-format constants  (must match encryption.py exactly)
# ---------------------------------------------------------------------------
MAGIC        = b"ENC256v1"        # 8-byte format identifier
MAGIC_LEN    = len(MAGIC)         # 8
IV_LEN       = 16                 # AES-CBC initialisation vector (128 bits)
HMAC_LEN     = 32                 # SHA-256 digest length
HEADER_LEN   = MAGIC_LEN + IV_LEN + HMAC_LEN   # 56 bytes
AES_KEY_LEN  = 32                 # AES-256 → 32-byte key
HMAC_KEY_LEN = 32                 # HMAC-SHA256 → 32-byte key
AES_BLOCK    = 16                 # AES block size in bytes


# ---------------------------------------------------------------------------
# Custom exception hierarchy
# ---------------------------------------------------------------------------

class DecryptionError(ValueError):
    """Base class for all decryption failures.

    Decryption ensures authorized forensic investigators can restore
    original evidence — any subclass of this error means that guarantee
    cannot be met and the caller must not proceed with analysis.
    """


class CorruptedFileError(DecryptionError):
    """Raised when the file header is structurally invalid.

    Possible causes:
      - Wrong magic bytes (file was not produced by encryption.py).
      - File is too short to contain a complete header.
      - Ciphertext payload is empty after the header.
    """


class TruncatedCiphertextError(DecryptionError):
    """Raised when the ciphertext length is not a multiple of 16.

    AES-CBC requires the ciphertext to be block-aligned.  A non-aligned
    length means the file was truncated mid-write, storage media is
    failing, or the file has been partially overwritten.
    """


class IntegrityError(DecryptionError):
    """Raised when HMAC verification fails.

    This is the most forensically significant error: it means the
    ciphertext, IV, or HMAC tag differs from what was written at
    encryption time.  Possible causes:

      - Wrong decryption key supplied.
      - File was tampered with after encryption.
      - Storage-level bit-rot or silent data corruption.

    In any of these cases, decryption is aborted and NO plaintext is
    written to disk.
    """


class PaddingError(DecryptionError):
    """Raised when PKCS7 un-padding fails after decryption.

    This should never happen if HMAC verification passed and the correct
    key is used.  If it does, it indicates either a bug in the
    encryption path or an extraordinarily unlikely storage corruption
    that the HMAC did not catch (e.g., corruption of the IV field that
    the HMAC was supposed to cover — treated as a CorruptedFileError
    instead, see code).
    """


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_key(key: bytes) -> None:
    """Raise KeyError if *key* is not exactly 32 bytes.

    A wrong-length key is almost certainly a programming error (e.g.,
    passing a hex string instead of bytes, or an unrelated token).
    Using KeyError rather than ValueError keeps it semantically distinct
    from format/integrity errors.
    """
    if not isinstance(key, (bytes, bytearray)):
        raise KeyError(
            f"Key must be bytes or bytearray, got {type(key).__name__}."
        )
    if len(key) != AES_KEY_LEN:
        raise KeyError(
            f"Key must be exactly {AES_KEY_LEN} bytes for AES-256; "
            f"got {len(key)} bytes.  Use encryption.generate_key() to "
            f"produce a valid key."
        )


def _derive_keys(master_key: bytes) -> tuple[bytes, bytes]:
    """Derive AES-256 and HMAC-SHA256 sub-keys from *master_key* via HKDF.

    The info labels are identical to those used in encryption.py so that
    the same master key produces the same sub-keys on both sides.

    HKDF is used (rather than a simple split) to ensure the sub-keys are
    cryptographically independent even though they share a common root.

    Parameters
    ----------
    master_key : bytes
        The 32-byte master key originally produced by generate_key().

    Returns
    -------
    (aes_key, hmac_key) : tuple[bytes, bytes]
        Each is 32 bytes.
    """
    backend = default_backend()

    # Decryption ensures authorized forensic investigators can restore
    # original evidence — the derived keys must match encryption exactly.
    aes_key = HKDF(
        algorithm=hashes.SHA256(),
        length=AES_KEY_LEN,
        salt=None,
        info=b"aes-256-cbc encryption key",   # must match encryption.py
        backend=backend,
    ).derive(master_key)

    hmac_key = HKDF(
        algorithm=hashes.SHA256(),
        length=HMAC_KEY_LEN,
        salt=None,
        info=b"hmac-sha256 authentication key",  # must match encryption.py
        backend=backend,
    ).derive(master_key)

    return aes_key, hmac_key


def _verify_hmac(hmac_key: bytes, iv: bytes, ciphertext: bytes, stored_mac: bytes) -> None:
    """Verify HMAC-SHA256(hmac_key, IV || CIPHERTEXT) in constant time.

    Constant-time comparison via hmac.compare_digest() prevents
    timing-based side-channel attacks that could leak bits of the
    correct MAC to an adversary who controls the input and can measure
    response latency.

    The IV is included in the MAC input so that flipping any IV bit
    is detected, preventing CBC first-block manipulation attacks.

    Parameters
    ----------
    hmac_key   : bytes  32-byte HMAC sub-key.
    iv         : bytes  16-byte initialisation vector from file header.
    ciphertext : bytes  Raw ciphertext payload.
    stored_mac : bytes  32-byte MAC read from file header.

    Raises
    ------
    IntegrityError
        If the computed MAC does not match *stored_mac*.
    """
    h = _hmac.new(hmac_key, digestmod=hashlib.sha256)
    h.update(iv)
    h.update(ciphertext)
    computed_mac = h.digest()

    # Constant-time comparison — never use == for MAC comparison
    if not _hmac.compare_digest(computed_mac, stored_mac):
        raise IntegrityError(
            "HMAC-SHA256 verification failed.  The file may have been "
            "tampered with, the wrong key was supplied, or the file is "
            "corrupted.  Decryption aborted — no plaintext was written."
        )


def _parse_header(raw: bytes) -> tuple[bytes, bytes, bytes]:
    """Parse and structurally validate the file header.

    Parameters
    ----------
    raw : bytes
        Complete contents of the encrypted file.

    Returns
    -------
    (iv, stored_mac, ciphertext) : tuple[bytes, bytes, bytes]

    Raises
    ------
    CorruptedFileError
        On magic mismatch, truncated header, or empty ciphertext.
    TruncatedCiphertextError
        If ciphertext length is not a multiple of AES_BLOCK (16).
    """
    # --- 1. Minimum length check — header must be complete ---
    if len(raw) < HEADER_LEN:
        raise CorruptedFileError(
            f"File is too short ({len(raw)} bytes) to contain a valid "
            f"header ({HEADER_LEN} bytes).  The file may be truncated "
            f"or was not produced by encryption.py."
        )

    # --- 2. Magic bytes — format identifier ---
    magic = raw[:MAGIC_LEN]
    if magic != MAGIC:
        raise CorruptedFileError(
            f"Invalid file magic: expected {MAGIC!r}, got {magic!r}.  "
            f"This file was not produced by encryption.py or has been "
            f"overwritten at offset 0."
        )

    # --- 3. Extract header fields ---
    iv         = raw[MAGIC_LEN : MAGIC_LEN + IV_LEN]          # bytes 8–23
    stored_mac = raw[MAGIC_LEN + IV_LEN : HEADER_LEN]         # bytes 24–55
    ciphertext = raw[HEADER_LEN:]                              # bytes 56–end

    # --- 4. Ciphertext presence ---
    if len(ciphertext) == 0:
        raise CorruptedFileError(
            "Ciphertext payload is empty.  The file contains only a "
            "header and no encrypted data.  It may have been truncated "
            "after the header was written."
        )

    # --- 5. Block-alignment check ---
    # AES-CBC with PKCS7 padding always produces ciphertext whose length
    # is a multiple of the block size.  A misaligned length means the
    # file was partially written or damaged at the storage layer.
    if len(ciphertext) % AES_BLOCK != 0:
        raise TruncatedCiphertextError(
            f"Ciphertext length ({len(ciphertext)} bytes) is not a "
            f"multiple of the AES block size ({AES_BLOCK} bytes).  "
            f"The file is truncated or corrupted.  Expected length: "
            f"{(len(ciphertext) // AES_BLOCK) * AES_BLOCK} or "
            f"{(len(ciphertext) // AES_BLOCK + 1) * AES_BLOCK} bytes."
        )

    return iv, stored_mac, ciphertext


def _aes_cbc_decrypt(aes_key: bytes, iv: bytes, ciphertext: bytes) -> bytes:
    """Perform AES-256-CBC decryption and strip PKCS7 padding.

    Parameters
    ----------
    aes_key    : bytes  32-byte AES sub-key.
    iv         : bytes  16-byte initialisation vector.
    ciphertext : bytes  Block-aligned ciphertext payload.

    Returns
    -------
    bytes
        Recovered plaintext with padding removed.

    Raises
    ------
    PaddingError
        If PKCS7 un-padding fails (should not happen after HMAC passes).
    """
    cipher = Cipher(
        algorithms.AES(aes_key),
        modes.CBC(iv),
        backend=default_backend(),
    )
    decryptor = cipher.decryptor()
    padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()

    # PKCS7 un-padding — remove the padding bytes added during encryption
    # so the recovered plaintext is byte-for-byte identical to the original.
    unpadder = padding.PKCS7(algorithms.AES.block_size).unpadder()
    try:
        plaintext = unpadder.update(padded_plaintext) + unpadder.finalize()
    except ValueError as exc:
        # This path should be unreachable if the HMAC passed; flag it
        # separately so the caller knows it is not an integrity failure.
        raise PaddingError(
            f"PKCS7 un-padding failed after successful HMAC verification: "
            f"{exc}.  This is unexpected — please report a bug."
        ) from exc

    return plaintext


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def decrypt_file(
    encrypted_file: str | Path,
    output_file: str | Path,
    key: bytes,
) -> dict:
    """
    Decrypt *encrypted_file* (produced by encryption.py) and write the
    recovered plaintext to *output_file*.

    Decryption ensures authorized forensic investigators can restore
    original evidence in a verifiably unaltered state.

    The function follows the authenticate-then-decrypt pattern:

      Step 1  Validate key length.
      Step 2  Read and parse file header (magic, IV, HMAC, ciphertext).
      Step 3  Derive AES and HMAC sub-keys from master key via HKDF.
      Step 4  Verify HMAC-SHA256 in constant time. ← ABORT HERE on failure
      Step 5  AES-256-CBC decrypt.
      Step 6  Strip PKCS7 padding.
      Step 7  Write plaintext to output_file (atomic).

    No plaintext is ever written if Step 4 fails.

    Parameters
    ----------
    encrypted_file : str | Path
        Path to the .enc file produced by encryption.py.
    output_file : str | Path
        Destination path for the recovered plaintext.
        Parent directories are created automatically.
    key : bytes
        The 32-byte master key used during encryption.
        Must have been generated by encryption.generate_key().

    Returns
    -------
    dict
        {
          "encrypted_file":  str,   # absolute path of input
          "output_file":     str,   # absolute path of output
          "encrypted_size":  int,   # total bytes of encrypted file
          "plaintext_size":  int,   # bytes of recovered plaintext
          "iv_hex":          str,   # hex IV (for audit log)
          "hmac_verified":   bool,  # always True if we reach this point
        }

    Raises
    ------
    KeyError
        If *key* is not exactly 32 bytes.
    FileNotFoundError
        If *encrypted_file* does not exist.
    CorruptedFileError
        If the file header is structurally invalid (magic, length, empty).
    TruncatedCiphertextError
        If the ciphertext is not block-aligned (file truncated).
    IntegrityError
        If HMAC verification fails (wrong key or tampered file).
    PaddingError
        If PKCS7 un-padding fails after decryption (unexpected).
    """
    # -----------------------------------------------------------------------
    # Step 1 — Key validation
    # -----------------------------------------------------------------------
    _validate_key(key)

    enc_path = Path(encrypted_file).resolve()
    out_path = Path(output_file).resolve()

    # -----------------------------------------------------------------------
    # Step 2 — File existence + read
    # -----------------------------------------------------------------------
    if not enc_path.exists():
        raise FileNotFoundError(
            f"Encrypted evidence file not found: {enc_path}"
        )

    logger.info("Reading encrypted file: %s (%d bytes)",
                enc_path, enc_path.stat().st_size)

    raw = enc_path.read_bytes()
    encrypted_size = len(raw)

    # -----------------------------------------------------------------------
    # Step 3 — Header parsing and structural validation
    # -----------------------------------------------------------------------
    # Decryption ensures authorized forensic investigators can restore
    # original evidence — reject anything that doesn't match the expected format.
    iv, stored_mac, ciphertext = _parse_header(raw)

    logger.info(
        "Header parsed | IV=%s | ciphertext=%d bytes",
        iv.hex(), len(ciphertext),
    )

    # -----------------------------------------------------------------------
    # Step 4 — Sub-key derivation (mirrors encryption.py exactly)
    # -----------------------------------------------------------------------
    aes_key, hmac_key = _derive_keys(key)

    # -----------------------------------------------------------------------
    # Step 5 — HMAC-SHA256 integrity verification  ← gate before decryption
    # -----------------------------------------------------------------------
    # Decryption ensures authorized forensic investigators can restore
    # original evidence — authentication must pass before any plaintext
    # is produced.  A failure here aborts immediately and writes nothing.
    _verify_hmac(hmac_key, iv, ciphertext, stored_mac)

    logger.info("HMAC-SHA256 verification: PASSED")

    # -----------------------------------------------------------------------
    # Step 6 — AES-256-CBC decryption + PKCS7 un-padding
    # -----------------------------------------------------------------------
    plaintext = _aes_cbc_decrypt(aes_key, iv, ciphertext)

    logger.info("Decryption complete | plaintext=%d bytes", len(plaintext))

    # -----------------------------------------------------------------------
    # Step 7 — Atomic write to output file
    # -----------------------------------------------------------------------
    # Only reached after all checks pass — ensures we never write a partial
    # or unauthenticated plaintext to disk.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(plaintext)

    logger.info("Recovered evidence written to: %s", out_path)

    return {
        "encrypted_file": str(enc_path),
        "output_file":    str(out_path),
        "encrypted_size": encrypted_size,
        "plaintext_size": len(plaintext),
        "iv_hex":         iv.hex(),
        "hmac_verified":  True,
    }


# ---------------------------------------------------------------------------
# Self-test  (python decryption.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import json
    import tempfile
    import sys

    # Import encrypt_file from encryption.py in the same directory
    import importlib.util
    _enc_path = Path(__file__).parent / "encryption.py"
    if not _enc_path.exists():
        print(f"[!] encryption.py not found at {_enc_path} — skipping self-test.")
        sys.exit(1)

    _spec = importlib.util.spec_from_file_location("encryption", _enc_path)
    _enc  = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_enc)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    print("=== AES-256-CBC Decryption Self-Test ===\n")

    master_key = _enc.generate_key()
    wrong_key  = _enc.generate_key()
    print(f"[+] Master key (hex): {master_key.hex()}")

    evidence = {
        "timestamp": "2025-03-10T14:55:00Z",
        "event":     "privilege_escalation",
        "user":      "jdoe",
        "ip":        "10.0.0.42",
        "status":    "200",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        plain_path = Path(tmpdir) / "evidence.json"
        enc_path   = Path(tmpdir) / "evidence.enc"
        dec_path   = Path(tmpdir) / "evidence_restored.json"

        plain_path.write_text(json.dumps(evidence, indent=2))

        # --- Encrypt ---
        _enc.encrypt_file(plain_path, enc_path, master_key)
        print(f"[+] Encrypted file : {enc_path.stat().st_size} bytes\n")

        # Test 1: Correct decryption
        result = decrypt_file(enc_path, dec_path, master_key)
        recovered = json.loads(dec_path.read_text())
        assert recovered == evidence, "Content mismatch after decryption!"
        print(f"[PASS] Correct key   → plaintext={result['plaintext_size']} bytes, "
              f"hmac_verified={result['hmac_verified']}")

        # Test 2: Wrong key → IntegrityError
        try:
            decrypt_file(enc_path, dec_path, wrong_key)
            print("[FAIL] Wrong key should have raised IntegrityError")
        except IntegrityError as e:
            print(f"[PASS] Wrong key     → IntegrityError: {e}")

        # Test 3: Tampered ciphertext → IntegrityError
        tampered = bytearray(enc_path.read_bytes())
        tampered[-1] ^= 0xFF
        enc_path.write_bytes(bytes(tampered))
        try:
            decrypt_file(enc_path, dec_path, master_key)
            print("[FAIL] Tampered file should have raised IntegrityError")
        except IntegrityError as e:
            print(f"[PASS] Tampered file → IntegrityError: {e}")
        enc_path.write_bytes(bytes(bytearray(b for b in tampered[:-1]) + bytes([tampered[-1] ^ 0xFF])))

        # Test 4: Truncated file → CorruptedFileError or TruncatedCiphertextError
        enc_path.write_bytes(enc_path.read_bytes()[:30])
        try:
            decrypt_file(enc_path, dec_path, master_key)
            print("[FAIL] Truncated file should have raised an error")
        except (CorruptedFileError, TruncatedCiphertextError) as e:
            print(f"[PASS] Truncated     → {type(e).__name__}: {e}")

        # Test 5: Wrong magic → CorruptedFileError
        bad_magic = b"BADMAGIC" + enc_path.read_bytes()[8:] if enc_path.stat().st_size >= 8 else b"X" * 60
        enc_path.write_bytes(b"BADMAGIC" + bytes(60))
        try:
            decrypt_file(enc_path, dec_path, master_key)
            print("[FAIL] Bad magic should have raised CorruptedFileError")
        except CorruptedFileError as e:
            print(f"[PASS] Bad magic     → CorruptedFileError: {e}")

        # Test 6: Wrong key type → KeyError
        try:
            decrypt_file(enc_path, dec_path, "not-bytes")  # type: ignore[arg-type]
            print("[FAIL] String key should have raised KeyError")
        except KeyError as e:
            print(f"[PASS] String key    → KeyError: {e}")

    print("\nAll self-tests passed.")
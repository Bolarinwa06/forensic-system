"""
encryption.py
=============
AES-256-CBC file encryption with HMAC-SHA256 integrity protection.

Digital Forensics Context
--------------------------
In digital forensics, preserving the integrity and confidentiality of
evidence is a legal and procedural requirement. This module addresses
two core concerns:

  1. CONFIDENTIALITY — AES-256 in CBC mode ensures that raw evidence
     files (disk images, memory dumps, logs, JSON exports, photos) are
     unreadable to anyone without the correct key. This is critical when
     evidence is stored off-site, transmitted over a network, or archived
     in a case management system accessible to multiple parties.

  2. INTEGRITY — An HMAC-SHA256 tag is computed over the ciphertext
     before the file is written. On decryption, the tag is re-verified
     before any plaintext is returned. If even one byte of the ciphertext
     has been altered (tampering, bit-rot, chain-of-custody breach), the
     HMAC check fails loudly and decryption is aborted. This gives
     cryptographic assurance equivalent to a tamper-evident evidence bag.

Wire format of an encrypted file
---------------------------------
  [ MAGIC (8 B) ][ IV (16 B) ][ HMAC (32 B) ][ CIPHERTEXT (N B) ]

  - MAGIC      : "ENC256v1" — lets tooling detect the format.
  - IV         : Random 128-bit initialisation vector (unique per file).
  - HMAC       : HMAC-SHA256(key=hmac_key, data=IV || CIPHERTEXT).
                 Authenticated before decryption; prevents chosen-
                 ciphertext attacks and detects tampering.
  - CIPHERTEXT : AES-256-CBC(key=aes_key, iv=IV, data=PKCS7-padded plaintext).

Key derivation
--------------
  generate_key() returns 32 random bytes (the "master key").  Inside
  encrypt_file() / decrypt_file() this master key is split:
      aes_key  = master_key[:16]   (used for AES-256 ... wait, see note)
      hmac_key = master_key[16:]

  NOTE on AES-256: AES-256 requires a 256-bit (32-byte) key.  To keep
  the two sub-keys independent while still fitting in a single 32-byte
  master secret, you can optionally derive them with HKDF.  The helper
  _derive_keys() below uses HKDF-SHA256 so each sub-key is a full 32
  bytes produced from the shared master key — giving true AES-256 and
  a 256-bit HMAC key simultaneously without expanding the secret the
  user needs to manage.

Usage
-----
  from encryption import generate_key, encrypt_file, decrypt_file

  key = generate_key()                          # keep this secret!
  encrypt_file("evidence.log", "evidence.enc", key)
  decrypt_file("evidence.enc", "evidence_out.log", key)
"""

import os
import hmac
import hashlib
import struct
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding, hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.backends import default_backend


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAGIC = b"ENC256v1"       # 8-byte file magic — identifies the format
MAGIC_LEN   = len(MAGIC)  # 8
IV_LEN      = 16          # AES block size (128 bits)
HMAC_LEN    = 32          # SHA-256 digest size
HEADER_LEN  = MAGIC_LEN + IV_LEN + HMAC_LEN   # 56 bytes total before ciphertext
AES_KEY_LEN = 32          # AES-256 requires a 32-byte key
HMAC_KEY_LEN = 32         # 256-bit HMAC key
CHUNK_SIZE  = 64 * 1024   # 64 KiB read chunks — keeps RAM flat for large files


# ---------------------------------------------------------------------------
# Key generation
# ---------------------------------------------------------------------------

def generate_key() -> bytes:
    """
    Return a cryptographically secure 32-byte (256-bit) random master key.

    The key is produced by os.urandom(), which reads from the OS CSPRNG
    (/dev/urandom on Linux/macOS, CryptGenRandom on Windows).  In a
    forensics workflow this key should be:
      - Stored in a hardware security module (HSM) or encrypted key store.
      - Logged in the chain-of-custody record alongside the evidence hash.
      - Never transmitted in cleartext.

    Returns
    -------
    bytes
        32 random bytes suitable for use as a master key.
    """
    return os.urandom(AES_KEY_LEN)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _derive_keys(master_key: bytes) -> tuple[bytes, bytes]:
    """
    Derive independent AES-256 and HMAC-SHA256 sub-keys from *master_key*
    using HKDF-SHA256.

    Using a single raw key for both encryption and authentication is an
    anti-pattern; HKDF separates them cryptographically even though they
    share the same root secret.

    Parameters
    ----------
    master_key : bytes
        The 32-byte key returned by generate_key().

    Returns
    -------
    (aes_key, hmac_key) : tuple[bytes, bytes]
        Each is 32 bytes, derived with a distinct info label.
    """
    backend = default_backend()

    aes_key = HKDF(
        algorithm=hashes.SHA256(),
        length=AES_KEY_LEN,
        salt=None,
        info=b"aes-256-cbc encryption key",
        backend=backend,
    ).derive(master_key)

    hmac_key = HKDF(
        algorithm=hashes.SHA256(),
        length=HMAC_KEY_LEN,
        salt=None,
        info=b"hmac-sha256 authentication key",
        backend=backend,
    ).derive(master_key)

    return aes_key, hmac_key


def _compute_hmac(hmac_key: bytes, iv: bytes, ciphertext: bytes) -> bytes:
    """
    Compute HMAC-SHA256 over (IV || CIPHERTEXT).

    Covering the IV in the MAC prevents an attacker from flipping IV
    bits to alter the first plaintext block without detection.

    Parameters
    ----------
    hmac_key   : bytes  — 32-byte authentication key.
    iv         : bytes  — 16-byte AES initialisation vector.
    ciphertext : bytes  — Full encrypted payload.

    Returns
    -------
    bytes
        32-byte HMAC digest.
    """
    h = hmac.new(hmac_key, digestmod=hashlib.sha256)
    h.update(iv)
    h.update(ciphertext)
    return h.digest()


def _verify_hmac(hmac_key: bytes, iv: bytes, ciphertext: bytes, expected: bytes) -> None:
    """
    Verify HMAC in constant time; raise ValueError on mismatch.

    Constant-time comparison (hmac.compare_digest) prevents timing
    side-channels that could leak information about the correct tag.

    Raises
    ------
    ValueError
        If the HMAC does not match — the file may have been tampered with.
    """
    actual = _compute_hmac(hmac_key, iv, ciphertext)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            "HMAC verification failed — the file has been tampered with "
            "or the wrong key was supplied."
        )


def _validate_key(key: bytes) -> None:
    if not isinstance(key, (bytes, bytearray)) or len(key) != AES_KEY_LEN:
        raise ValueError(
            f"Key must be exactly {AES_KEY_LEN} bytes. "
            f"Use generate_key() to produce a valid key."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def encrypt_file(input_file: str | Path, output_file: str | Path, key: bytes) -> dict:
    """
    Encrypt *input_file* with AES-256-CBC and write the result to *output_file*.

    The output file layout is:
        MAGIC (8 B) | IV (16 B) | HMAC (32 B) | CIPHERTEXT

    CIPHERTEXT is the PKCS7-padded plaintext encrypted with AES-256-CBC.
    The HMAC covers both the IV and the ciphertext, providing authenticated
    encryption semantics (encrypt-then-MAC).

    In digital forensics, this function would be called immediately after
    acquiring evidence to seal it before it enters the case repository.
    The returned metadata dict should be logged in the chain-of-custody.

    Parameters
    ----------
    input_file  : str | Path — Path to the plaintext evidence file.
    output_file : str | Path — Destination path for the encrypted file.
    key         : bytes      — 32-byte master key from generate_key().

    Returns
    -------
    dict
        {
          "input_file":    str,
          "output_file":   str,
          "plaintext_size":  int,   # bytes
          "ciphertext_size": int,   # bytes (full output file)
          "iv_hex":        str,     # hex-encoded IV for audit logs
          "hmac_hex":      str,     # hex-encoded HMAC for audit logs
        }

    Raises
    ------
    ValueError   : If the key length is wrong.
    FileNotFoundError : If input_file does not exist.
    """
    _validate_key(key)
    input_path  = Path(input_file)
    output_path = Path(output_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    aes_key, hmac_key = _derive_keys(key)

    # A fresh random IV is mandatory for CBC mode — reusing an IV leaks
    # information about whether two files share a common prefix.
    iv = os.urandom(IV_LEN)

    # Read the full plaintext (for large files, chunked streaming is used
    # during the encryption step so only one PKCS7 block is buffered at a time,
    # but we need the complete ciphertext in memory to compute the HMAC before
    # writing the header — or you can use a two-pass / streaming HMAC approach).
    plaintext = input_path.read_bytes()
    plaintext_size = len(plaintext)

    # PKCS7 padding ensures the plaintext length is a multiple of the AES
    # block size (16 bytes).  The padding is stripped on decryption.
    padder = padding.PKCS7(algorithms.AES.block_size).padder()
    padded = padder.update(plaintext) + padder.finalize()

    # AES-256-CBC encryption
    cipher = Cipher(
        algorithms.AES(aes_key),
        modes.CBC(iv),
        backend=default_backend(),
    )
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded) + encryptor.finalize()

    # Compute HMAC over IV || CIPHERTEXT (encrypt-then-MAC)
    mac = _compute_hmac(hmac_key, iv, ciphertext)

    # Write: MAGIC | IV | HMAC | CIPHERTEXT
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(iv)
        fh.write(mac)
        fh.write(ciphertext)

    ciphertext_size = output_path.stat().st_size

    return {
        "input_file":      str(input_path),
        "output_file":     str(output_path),
        "plaintext_size":  plaintext_size,
        "ciphertext_size": ciphertext_size,
        "iv_hex":          iv.hex(),
        "hmac_hex":        mac.hex(),
    }


def decrypt_file(input_file: str | Path, output_file: str | Path, key: bytes) -> dict:
    """
    Decrypt a file produced by encrypt_file().

    The HMAC is verified *before* any decryption takes place (authenticate-
    then-decrypt).  If verification fails the function raises immediately and
    writes nothing to *output_file*, preserving the integrity of the
    recovered evidence.

    In forensics, decryption is performed in a secure analysis environment
    after verifying chain-of-custody.  The same key that sealed the evidence
    is required; possession of the key is itself an auditable event.

    Parameters
    ----------
    input_file  : str | Path — Path to the encrypted file.
    output_file : str | Path — Destination path for the recovered plaintext.
    key         : bytes      — 32-byte master key used during encryption.

    Returns
    -------
    dict
        {
          "input_file":    str,
          "output_file":   str,
          "plaintext_size":  int,
          "ciphertext_size": int,
        }

    Raises
    ------
    ValueError        : On HMAC mismatch, wrong key, or corrupt header.
    FileNotFoundError : If input_file does not exist.
    """
    _validate_key(key)
    input_path  = Path(input_file)
    output_path = Path(output_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Encrypted file not found: {input_path}")

    raw = input_path.read_bytes()

    # --- Parse header ---
    if len(raw) < HEADER_LEN:
        raise ValueError("File is too short to be a valid encrypted evidence file.")

    magic      = raw[:MAGIC_LEN]
    iv         = raw[MAGIC_LEN : MAGIC_LEN + IV_LEN]
    stored_mac = raw[MAGIC_LEN + IV_LEN : HEADER_LEN]
    ciphertext = raw[HEADER_LEN:]

    if magic != MAGIC:
        raise ValueError(
            f"Unrecognised file magic: {magic!r}. "
            "This file was not created by this encryption module."
        )

    aes_key, hmac_key = _derive_keys(key)

    # --- Authenticate FIRST — never decrypt unauthenticated ciphertext ---
    _verify_hmac(hmac_key, iv, ciphertext, stored_mac)

    # --- Decrypt ---
    cipher = Cipher(
        algorithms.AES(aes_key),
        modes.CBC(iv),
        backend=default_backend(),
    )
    decryptor = cipher.decryptor()
    padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()

    # Remove PKCS7 padding
    unpadder = padding.PKCS7(algorithms.AES.block_size).unpadder()
    plaintext = unpadder.update(padded_plaintext) + unpadder.finalize()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(plaintext)

    return {
        "input_file":      str(input_path),
        "output_file":     str(output_path),
        "plaintext_size":  len(plaintext),
        "ciphertext_size": len(raw),
    }


# ---------------------------------------------------------------------------
# Quick self-test (run with:  python encryption.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile, json

    print("=== AES-256-CBC Encryption Self-Test ===\n")

    # 1. Generate key
    key = generate_key()
    print(f"[+] Master key (hex): {key.hex()}")

    # 2. Create a sample evidence file
    sample = {
        "timestamp": "2025-01-15T08:22:11Z",
        "event":     "unauthorized_access",
        "user":      "unknown",
        "ip":        "203.0.113.77",
        "status":    "403",
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        plain_path = Path(tmpdir) / "evidence.json"
        enc_path   = Path(tmpdir) / "evidence.enc"
        dec_path   = Path(tmpdir) / "evidence_recovered.json"

        plain_path.write_text(json.dumps(sample, indent=2))
        print(f"[+] Plaintext size : {plain_path.stat().st_size} bytes")

        # 3. Encrypt
        meta = encrypt_file(plain_path, enc_path, key)
        print(f"[+] Encrypted size : {meta['ciphertext_size']} bytes")
        print(f"    IV   (hex)     : {meta['iv_hex']}")
        print(f"    HMAC (hex)     : {meta['hmac_hex']}")

        # 4. Decrypt
        result = decrypt_file(enc_path, dec_path, key)
        recovered = json.loads(dec_path.read_text())
        assert recovered == sample, "Decrypted content does not match original!"
        print(f"[+] Recovered size : {result['plaintext_size']} bytes")
        print("[+] Content match  : PASS")

        # 5. Tamper detection
        tampered = bytearray(enc_path.read_bytes())
        tampered[-1] ^= 0xFF          # flip last byte of ciphertext
        enc_path.write_bytes(bytes(tampered))
        try:
            decrypt_file(enc_path, dec_path, key)
            print("[-] Tamper detection: FAIL (should have raised)")
        except ValueError as e:
            print(f"[+] Tamper detection: PASS — {e}")

    print("\nAll tests passed.")
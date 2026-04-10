"""
blockchain_mock.py
------------------
A lightweight blockchain model for the forensic evidence system.

Each block contains:
    index         — position in the chain
    timestamp     — UTC time the block was created
    evidence_id   — ID of the forensic evidence record
    hash          — SHA-256 hash of this block's contents
    previous_hash — hash of the preceding block (links the chain)

The chain is saved to 'chain.json' inside ai model/datasets/.

Dependencies: none (standard library only)

Project layout:
    Forensic-system/
    ├── Ledger Layer/
    │   └── blockchain_mock.py   ← this script
    └── ai model/
        └── datasets/
            ├── hashed_logs.json
            └── chain.json       ← output
"""

import hashlib
import json
import sys
import logging
from pathlib import Path
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("blockchain_mock.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_FOLDER  = PROJECT_ROOT / "ai model" / "datasets"
INPUT_FILE   = str(DATA_FOLDER / "hashed_logs.json")
OUTPUT_FILE  = str(DATA_FOLDER / "chain.json")

GENESIS_HASH = "0" * 64          # 64-zero string — standard genesis sentinel


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------

class Block:
    """
    A single block in the forensic blockchain.

    Attributes:
        index         : Position of the block in the chain (0 = genesis).
        timestamp     : UTC creation time as an ISO-8601 string.
        evidence_id   : ID of the forensic evidence record (or 'GENESIS').
        hash_value    : The evidence hash payload stored inside the block.
        previous_hash : Hash of the preceding block.
        hash          : SHA-256 digest of this block's own contents.
    """

    def __init__(
        self,
        index:         int,
        evidence_id:   str,
        hash_value:    str,
        previous_hash: str,
    ) -> None:
        self.index         = index
        self.timestamp     = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.evidence_id   = evidence_id
        self.hash_value    = hash_value
        self.previous_hash = previous_hash
        self.hash          = ""          # calculated after construction

    # ── Serialisation ────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Return a plain dict representation of this block."""
        return {
            "index":         self.index,
            "timestamp":     self.timestamp,
            "evidence_id":   self.evidence_id,
            "hash_value":    self.hash_value,
            "previous_hash": self.previous_hash,
            "hash":          self.hash,
        }

    def __repr__(self) -> str:
        return (
            f"Block(index={self.index}, "
            f"evidence_id={self.evidence_id!r}, "
            f"hash={self.hash[:16]}…)"
        )


# ---------------------------------------------------------------------------
# Blockchain
# ---------------------------------------------------------------------------

class Blockchain:
    """
    A singly-linked chain of forensic evidence blocks.

    Each block's previous_hash references the hash of the block before it,
    making any retroactive tampering detectable via verify_chain().
    """

    def __init__(self) -> None:
        self.chain: list[Block] = []
        self._create_genesis_block()

    # ── Genesis ──────────────────────────────────────────────────────────

    def _create_genesis_block(self) -> None:
        """
        Create and append the genesis (index=0) block.
        The genesis block has no real evidence — it anchors the chain.
        """
        genesis = Block(
            index         = 0,
            evidence_id   = "GENESIS",
            hash_value    = GENESIS_HASH,
            previous_hash = GENESIS_HASH,
        )
        genesis.hash = self.calculate_hash(genesis)
        self.chain.append(genesis)
        log.info("Genesis block created  →  hash=%s…", genesis.hash[:16])

    # ── Hashing ──────────────────────────────────────────────────────────

    @staticmethod
    def calculate_hash(block: Block) -> str:
        """
        Compute the SHA-256 digest of a block's core fields.

        The hash is derived from:  index | timestamp | evidence_id | hash_value | previous_hash

        Args:
            block: The block to hash.

        Returns:
            64-character lowercase hex SHA-256 digest.
        """
        raw = "|".join([
            str(block.index),
            block.timestamp,
            block.evidence_id,
            block.hash_value,
            block.previous_hash,
        ])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ── Add block ─────────────────────────────────────────────────────────

    def add_block(self, evidence_id: str, hash_value: str) -> Block:
        """
        Create a new block, link it to the chain, and append it.

        Args:
            evidence_id: The forensic evidence ID for this block.
            hash_value:  The SHA-256 evidence hash from hash_generator.py.

        Returns:
            The newly created and appended Block.
        """
        previous_block = self.chain[-1]

        new_block = Block(
            index         = len(self.chain),
            evidence_id   = evidence_id,
            hash_value    = hash_value,
            previous_hash = previous_block.hash,
        )
        new_block.hash = self.calculate_hash(new_block)
        self.chain.append(new_block)

        print(f"  Block added  →  {evidence_id}")
        return new_block

    # ── Verify chain ──────────────────────────────────────────────────────

    def verify_chain(self) -> bool:
        """
        Walk the full chain and verify two invariants for every block
        (except genesis):

            1. block.hash          == calculate_hash(block)
                Ensures the block's own contents have not been altered.

            2. block.previous_hash == chain[i-1].hash
                Ensures the chain linkage is unbroken.

        Returns:
            True  if every link is intact.
            False if any block is corrupted or tampered.
        """
        for i in range(1, len(self.chain)):
            current  = self.chain[i]
            previous = self.chain[i - 1]

            # ── Check 1: block's own hash is still valid ─────────────────
            recalculated = self.calculate_hash(current)
            if current.hash != recalculated:
                log.error(
                    "Block %d hash mismatch  evidence_id=%s",
                    i, current.evidence_id,
                )
                print(f"\n  ✗  Block {i} has been tampered with!")
                print(f"     evidence_id   : {current.evidence_id}")
                print(f"     Stored hash   : {current.hash}")
                print(f"     Expected hash : {recalculated}")
                return False

            # ── Check 2: previous_hash link is intact ─────────────────────
            if current.previous_hash != previous.hash:
                log.error(
                    "Chain link broken at block %d  evidence_id=%s",
                    i, current.evidence_id,
                )
                print(f"\n  ✗  Chain link broken at block {i}!")
                print(f"     evidence_id     : {current.evidence_id}")
                print(f"     Expected prev   : {previous.hash}")
                print(f"     Actual prev     : {current.previous_hash}")
                return False

        return True

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def length(self) -> int:
        """Total number of blocks including genesis."""
        return len(self.chain)

    @property
    def last_block(self) -> Block:
        """The most recently added block."""
        return self.chain[-1]

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_list(self) -> list[dict]:
        """Return the full chain as a list of plain dicts."""
        return [block.to_dict() for block in self.chain]


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_chain(blockchain: Blockchain, filepath: str = OUTPUT_FILE) -> None:
    """
    Serialise the blockchain to a pretty-printed JSON file.

    Args:
        blockchain: The Blockchain instance to save.
        filepath:   Destination path (default: OUTPUT_FILE).
    """
    destination = Path(filepath)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with open(destination, "w", encoding="utf-8") as fh:
        json.dump(blockchain.to_list(), fh, indent=4, ensure_ascii=False)

    log.info("Chain saved to '%s'  (%d blocks).", filepath, blockchain.length)


# ---------------------------------------------------------------------------
# Load hashed logs
# ---------------------------------------------------------------------------

def load_hashed_logs(filepath: str = INPUT_FILE) -> list[dict]:
    """
    Read hashed evidence records from hashed_logs.json.

    Args:
        filepath: Path to hashed_logs.json.

    Returns:
        List of hashed evidence dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the JSON root is not a list.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Hashed logs not found: '{filepath}'\n"
            "  → Run hash_generator.py first to generate hashed_logs.json."
        )

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError("hashed_logs.json must contain a JSON array at the top level.")

    log.info("Loaded %d records from '%s'.", len(data), filepath)
    return data


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _print_summary(blockchain: Blockchain, is_valid: bool) -> None:
    """Print the final chain summary."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    status_line = "✓  Blockchain valid" if is_valid else "✗  Blockchain corrupted"

    print(f"\n{'=' * 64}")
    print(f"  BLOCKCHAIN SUMMARY")
    print(f"{'=' * 64}")
    print(f"  Status          :  {status_line}")
    print(f"  Total blocks    :  {blockchain.length:,}  (including genesis)")
    print(f"  Genesis hash    :  {blockchain.chain[0].hash[:32]}…")
    print(f"  Latest hash     :  {blockchain.last_block.hash[:32]}…")
    print(f"  Completed at    :  {now}")
    print(f"  Output file     :  {OUTPUT_FILE}")
    print(f"{'=' * 64}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n{'=' * 64}")
    print("  FORENSIC BLOCKCHAIN  —  MOCK LEDGER")
    print(f"{'=' * 64}\n")

    # Step 1 — Load hashed evidence logs
    print(f"Step 1 — Loading hashed logs from:\n  {INPUT_FILE}\n")
    try:
        hashed_logs = load_hashed_logs(INPUT_FILE)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    # Step 2 — Build the blockchain
    print(f"Step 2 — Building blockchain ({len(hashed_logs):,} blocks) …\n")
    bc = Blockchain()

    for record in hashed_logs:
        bc.add_block(
            evidence_id = record["evidence_id"],
            hash_value  = record["hash"],
        )

    # Step 3 — Verify the chain
    print(f"\nStep 3 — Verifying chain integrity …")
    is_valid = bc.verify_chain()

    if is_valid:
        print("\n  ✓  Blockchain valid")
    else:
        print("\n  ✗  Blockchain corrupted")

    # Step 4 — Save to JSON
    print(f"\nStep 4 — Saving chain to:\n  {OUTPUT_FILE}\n")
    save_chain(bc, OUTPUT_FILE)

    _print_summary(bc, is_valid)
    sys.exit(0 if is_valid else 1)
-- =============================================================
-- database_setup.sql
-- -------------------------------------------------------------
-- Creates the forensic_ledger table in PostgreSQL.
-- Safe to run multiple times — skips creation if already exists.
-- =============================================================

CREATE TABLE IF NOT EXISTS forensic_ledger (
    evidence_id     TEXT                    NOT NULL,
    hash            TEXT                    NOT NULL,
    timestamp       TEXT                    NOT NULL,
    "user"          TEXT                    NOT NULL,
    ip              TEXT                    NOT NULL,
    event           TEXT                    NOT NULL,
    status          TEXT                    NOT NULL,
    label           TEXT                    NOT NULL,
    previous_hash   TEXT,
    stored_at       TIMESTAMP               DEFAULT NOW()
);

-- -------------------------------------------------------------
-- Index: speeds up lookups by evidence_id
-- -------------------------------------------------------------

CREATE INDEX IF NOT EXISTS idx_forensic_ledger_evidence_id
    ON forensic_ledger (evidence_id);

-- -------------------------------------------------------------
-- Index: speeds up time-range queries
-- -------------------------------------------------------------

CREATE INDEX IF NOT EXISTS idx_forensic_ledger_stored_at
    ON forensic_ledger (stored_at);

-- -------------------------------------------------------------

DO $$
BEGIN
    RAISE NOTICE 'forensic_ledger table is ready.';
END;
$$;
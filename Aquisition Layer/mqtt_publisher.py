"""
mqtt_publisher.py
-----------------
Loads hashed forensic evidence logs from 'hashed_logs.json' and publishes
each entry to an MQTT broker over the topic  forensic/evidence.

Broker  : test.mosquitto.org  (public test broker)
Topic   : forensic/evidence
Library : paho-mqtt

Project layout:
    Forensic-system/
    ├── Aquisition Layer/
    │   └── mqtt_publisher.py   ← this script
    └── ai model/
        └── datasets/
            └── hashed_logs.json
"""

import json
import time
import logging
import sys
from pathlib import Path
from datetime import datetime, timezone

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print("[ERROR] paho-mqtt is not installed.")
    print("        Run:  pip install paho-mqtt")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Logging setup  (console + file)
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("mqtt_publisher.log", encoding="utf-8"),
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

BROKER_HOST      = "test.mosquitto.org"
BROKER_PORT      = 1883
TOPIC            = "forensic/evidence"
CLIENT_ID        = f"forensic-publisher-{int(time.time())}"   # unique per run

# Timing / reliability
PUBLISH_DELAY    = 0.05     # seconds between publishes (rate-limiting)
RECONNECT_DELAY  = 5        # seconds to wait before each reconnect attempt
MAX_RECONNECTS   = 10       # give up after this many consecutive failures
QOS              = 1        # at-least-once delivery


# ---------------------------------------------------------------------------
# Load hashed logs
# ---------------------------------------------------------------------------

def load_hashed_logs(filepath: str = INPUT_FILE) -> list[dict]:
    """
    Read and parse hashed evidence logs from a JSON file.

    Args:
        filepath: Path to hashed_logs.json.

    Returns:
        List of hashed evidence dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the file is not valid JSON or not a list.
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

    log.info("Loaded %d hashed evidence records from '%s'.", len(data), filepath)
    return data


# ---------------------------------------------------------------------------
# MQTT callbacks
# ---------------------------------------------------------------------------

def on_connect(client, userdata, flags, reason_code, properties=None):
    """Fired when the client connects (or reconnects) to the broker."""
    if reason_code == 0:
        log.info("✓ Connected to broker  %s:%d", BROKER_HOST, BROKER_PORT)
        userdata["connected"] = True
        userdata["reconnect_count"] = 0
    else:
        log.warning("✗ Connection refused  reason_code=%s", reason_code)
        userdata["connected"] = False


def on_disconnect(client, userdata, reason_code, properties=None):
    """Fired on unexpected disconnection."""
    userdata["connected"] = False
    if reason_code != 0:
        log.warning("⚡ Unexpected disconnection  reason_code=%s", reason_code)


def on_publish(client, userdata, mid, reason_code=None, properties=None):
    """Fired when a message has been delivered to the broker."""
    userdata["published_count"] += 1


# ---------------------------------------------------------------------------
# MQTT client factory
# ---------------------------------------------------------------------------

def build_client() -> tuple[mqtt.Client, dict]:
    """
    Create and configure a paho MQTT client with shared userdata.

    Returns:
        Tuple of (client, userdata_dict).
    """
    userdata = {
        "connected":       False,
        "published_count": 0,
        "reconnect_count": 0,
    }

    client = mqtt.Client(
        client_id=CLIENT_ID,
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        userdata=userdata,
    )

    client.on_connect    = on_connect
    client.on_disconnect = on_disconnect
    client.on_publish    = on_publish

    # Keep-alive ping every 60 s — helps detect stale TCP connections
    # (important on flaky Nigerian mobile / ISP networks)
    client.keepalive = 60

    return client, userdata


# ---------------------------------------------------------------------------
# Connection helper with retry logic
# ---------------------------------------------------------------------------

def connect_with_retry(client: mqtt.Client, userdata: dict) -> bool:
    """
    Attempt to connect to the broker, retrying up to MAX_RECONNECTS times.

    Args:
        client:   Configured paho MQTT client.
        userdata: Shared state dict attached to the client.

    Returns:
        True if connected successfully, False if all attempts failed.
    """
    for attempt in range(1, MAX_RECONNECTS + 1):
        try:
            log.info("Connecting to %s:%d  (attempt %d/%d) …",
                     BROKER_HOST, BROKER_PORT, attempt, MAX_RECONNECTS)
            client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
            client.loop_start()

            # Wait up to 8 s for on_connect to fire
            deadline = time.time() + 8
            while time.time() < deadline:
                if userdata["connected"]:
                    return True
                time.sleep(0.2)

            log.warning("Connection attempt %d timed out.", attempt)

        except OSError as exc:
            # OSError covers: no route to host, network unreachable, DNS fail
            log.warning("Network error on attempt %d: %s", attempt, exc)
        except Exception as exc:                          # noqa: BLE001
            log.warning("Unexpected error on attempt %d: %s", attempt, exc)

        userdata["reconnect_count"] += 1
        if attempt < MAX_RECONNECTS:
            log.info("Waiting %d s before next attempt …", RECONNECT_DELAY)
            time.sleep(RECONNECT_DELAY)

    return False


# ---------------------------------------------------------------------------
# Publisher
# ---------------------------------------------------------------------------

def publish_single(
    client:   mqtt.Client,
    userdata: dict,
    record:   dict,
    index:    int,
    total:    int,
) -> bool:
    """
    Publish one hashed evidence record. Re-connects automatically if the
    connection has dropped.

    Args:
        client:   Active MQTT client.
        userdata: Shared state dict.
        record:   Single hashed evidence dict.
        index:    1-based position in the full list.
        total:    Total number of records being published.

    Returns:
        True if published successfully, False otherwise.
    """
    # Re-connect if the link dropped (common on unstable networks)
    if not userdata["connected"]:
        log.warning("Connection lost — attempting reconnect …")
        if not connect_with_retry(client, userdata):
            log.error("Could not reconnect. Skipping record %d.", index)
            return False

    try:
        payload = json.dumps(record, ensure_ascii=False)
        result  = client.publish(TOPIC, payload=payload, qos=QOS)
        result.wait_for_publish(timeout=10)

        evidence_id = record.get("evidence_id", "unknown")
        timestamp   = record.get("data", {}).get("timestamp", "unknown")
        log.info(
            "[%d/%d]  Evidence sent  |  ID: %s  |  timestamp: %s",
            index, total, evidence_id, timestamp,
        )
        return True

    except ValueError as exc:
        # wait_for_publish raises ValueError when the publish failed
        log.error("Publish failed for record %d: %s", index, exc)
        return False
    except Exception as exc:                              # noqa: BLE001
        log.error("Unexpected publish error on record %d: %s", index, exc)
        return False


def publish_all(logs: list[dict]) -> None:
    """
    Connect to the broker and publish every hashed evidence record.

    Args:
        logs: List of hashed evidence dicts from load_hashed_logs().
    """
    client, userdata = build_client()
    total            = len(logs)

    # Initial connection
    if not connect_with_retry(client, userdata):
        log.error(
            "Could not establish initial connection after %d attempts. Aborting.",
            MAX_RECONNECTS,
        )
        sys.exit(1)

    log.info("Publishing %d records to topic '%s' …\n", total, TOPIC)

    success_count = 0
    failed_count  = 0

    for idx, record in enumerate(logs, start=1):
        ok = publish_single(client, userdata, record, idx, total)
        if ok:
            success_count += 1
        else:
            failed_count += 1

        # Small delay — prevents flooding; also reduces pressure on
        # congested mobile / fibre connections common in Nigeria
        time.sleep(PUBLISH_DELAY)

    # Graceful shutdown
    client.loop_stop()
    client.disconnect()

    _print_summary(total, success_count, failed_count, userdata)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _print_summary(
    total:    int,
    success:  int,
    failed:   int,
    userdata: dict,
) -> None:
    """Print a final publish summary to stdout."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n{'=' * 60}")
    print(f"  MQTT PUBLISH SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Broker          : {BROKER_HOST}:{BROKER_PORT}")
    print(f"  Topic           : {TOPIC}")
    print(f"  QoS             : {QOS}")
    print(f"  Total records   : {total:,}")
    print(f"  ✓ Sent          : {success:,}")
    print(f"  ✗ Failed        : {failed:,}")
    print(f"  Reconnects      : {userdata['reconnect_count']}")
    print(f"  Completed at    : {now}")
    print(f"  Log file        : mqtt_publisher.log")
    print(f"{'=' * 60}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n{'=' * 60}")
    print("  FORENSIC MQTT PUBLISHER")
    print(f"{'=' * 60}\n")

    # Step 1 — Load
    print(f"Step 1 — Loading hashed logs from:\n  {INPUT_FILE}\n")
    try:
        hashed_logs = load_hashed_logs(INPUT_FILE)
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        sys.exit(1)

    # Step 2 — Publish
    print(f"Step 2 — Publishing to {BROKER_HOST}  [{TOPIC}] …\n")
    publish_all(hashed_logs)
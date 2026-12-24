"""Run one independent PostgreSQL-backed explanation consumer."""
import logging
from pathlib import Path
import signal
import threading
import time
import tempfile

from app.db.session import SessionLocal
from app.ml.inference.shap_reuse import ExplanationCache
from app.ml.inference.service import get_inference_service
from app.ml.inference.shap_queue import process_once, purge_expired


def main():
    service = get_inference_service()
    cache = ExplanationCache(service._booster)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    housekeeping = heartbeat = 0
    size = 16
    while not stop.is_set():
        try:
            n = process_once(SessionLocal, service, size, cache=cache)
            size = min(64, size * 2) if n == size else max(16, size // 2)
            if time.monotonic() >= housekeeping:
                purge_expired(SessionLocal)
                housekeeping = time.monotonic() + 60
            if time.monotonic() >= heartbeat:
                (Path(tempfile.gettempdir()) / "detexa-shap").touch()
                heartbeat = time.monotonic() + 5
            if not n:
                stop.wait(.025)
        except Exception:
            logging.exception("SHAP worker cycle failed. Outstanding leases will expire.")
            stop.wait(1)


if __name__ == "__main__":
    main()

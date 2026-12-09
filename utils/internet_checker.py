"""Internet connectivity checker for offline-first synchronization."""

import socket
import requests


def is_internet_available(timeout: float = 2.5) -> bool:
    """Check whether internet connectivity is available without blocking."""
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=timeout).close()
        return True
    except OSError:
        pass
    try:
        resp = requests.head("https://api.data.gov.in", timeout=timeout)
        return resp.status_code < 500
    except Exception:
        return False

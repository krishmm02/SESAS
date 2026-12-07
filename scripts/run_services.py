"""Start every SESAS service at once.

    python scripts/run_services.py              # all of them
    python scripts/run_services.py equity visualization
    python scripts/run_services.py --list

Each service runs as its own uvicorn process, which is the point: they are independently
deployable and any one of them can be killed without taking the others down. Ctrl+C stops
them all.

The dashboard is at http://127.0.0.1:8000/app/ (through the gateway) once everything is up.
"""

import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SERVICES = {
    "irradiance":    8001,
    "terrain":       8002,
    "socioecon":     8003,
    "adoption":      8004,
    "equity":        8005,
    "visualization": 8006,
    "geocoding":     8007,
    "roi":           8008,
    "developability":8009,
    "yield":         8010,
    "site":          8011,
    "gateway":       8000,
}

# Service name -> module, where they differ ("yield" is a Python keyword).
MODULES = {"yield": "pv_yield"}

# Upstreams listen before the services that call them: visualization calls equity,
# geocoding, developability and site; roi calls socioecon and yield; the gateway fronts all.
ORDER = ["irradiance", "terrain", "socioecon", "adoption", "equity", "geocoding",
         "developability", "yield", "site", "roi", "visualization", "gateway"]

COLORS = ["\033[36m", "\033[32m", "\033[33m", "\033[35m", "\033[34m", "\033[91m"]
RESET = "\033[0m"


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def pump(stream, name: str, color: str) -> None:
    """Prefix every line with its service so many logs in one terminal stay readable."""
    for line in iter(stream.readline, ""):
        sys.stdout.write(f"{color}[{name:<13}]{RESET} {line}")
        sys.stdout.flush()


def main(argv: list[str]) -> int:
    if "--list" in argv:
        print("\n".join(f"{n:<14} {p}" for n, p in SERVICES.items()))
        return 0

    wanted = [a for a in argv if not a.startswith("-")] or ORDER
    unknown = [w for w in wanted if w not in SERVICES]
    if unknown:
        print(f"Unknown service(s): {unknown}. Use --list.", file=sys.stderr)
        return 2
    wanted = [n for n in ORDER if n in wanted]

    busy = [(n, SERVICES[n]) for n in wanted if port_busy(SERVICES[n])]
    if busy:
        print("These ports are already in use:", file=sys.stderr)
        for n, p in busy:
            print(f"  {n} on {p}", file=sys.stderr)
        print("\nStop the existing process. Windows PowerShell:\n"
              "  Stop-Process -Id (Get-NetTCPConnection -LocalPort PORT).OwningProcess\n"
              "macOS/Linux:  lsof -ti:PORT | xargs kill", file=sys.stderr)
        return 1

    procs = []
    for i, name in enumerate(wanted):
        port = SERVICES[name]
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", f"services.{MODULES.get(name, name)}:app", "--port", str(port)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        procs.append((name, proc))
        threading.Thread(target=pump, args=(proc.stdout, name, COLORS[i % len(COLORS)]),
                         daemon=True).start()
        time.sleep(0.4)

    print(f"\n  {len(procs)} services starting. Dashboard: http://127.0.0.1:8000/app/")
    print("  Ctrl+C to stop all.\n")

    stopping = threading.Event()

    def shutdown(*_):
        if stopping.is_set():
            return
        stopping.set()
        print("\n  stopping...")
        for _, p in procs:
            p.terminate()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # One service exiting must NOT take the others down. This launcher used to call
    # shutdown() on the first exit, which meant `kill $(lsof -ti:8008)` stopped all twelve -
    # the exact opposite of the independence the architecture claims, and a live demo of
    # killing a service would have taken the whole system with it. Now a death is reported
    # once and the survivors keep serving; only Ctrl+C, or losing every service, stops the run.
    reported: set[str] = set()
    try:
        while not stopping.is_set():
            alive = 0
            for name, p in procs:
                if p.poll() is None:
                    alive += 1
                elif name not in reported:
                    reported.add(name)
                    print(f"\n  {name} exited with code {p.returncode} - "
                          f"{len(procs) - len(reported)} service(s) still serving. "
                          f"Restart it with: python scripts/run_services.py {name}\n",
                          file=sys.stderr)
            if alive == 0:
                print("\n  every service has exited.", file=sys.stderr)
                shutdown()
            time.sleep(0.5)
    finally:
        for _, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

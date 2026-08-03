"""
J.A.R.V.I.S — Desktop Launcher
Starts the JARVIS server and opens the browser UI automatically.
Compiled into a standalone .exe via PyInstaller.
"""

import subprocess
import sys
import os
import time
import signal
import threading
import webbrowser
import shutil
from pathlib import Path

# Reconfigure stdout/stderr to use UTF-8 and handle encoding errors gracefully on Windows
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    if hasattr(sys.stderr, 'reconfigure'):
        try:
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

# ─── Configuration ───────────────────────────────────────────────────────────
APP_NAME = "J.A.R.V.I.S"
HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}/app/"
HEALTH_URL = f"http://{HOST}:{PORT}/health"
MAX_WAIT_SECONDS = 120
POLL_INTERVAL = 1.0


def get_project_root() -> Path:
    """Get the project root directory (where this EXE / script lives)."""
    if getattr(sys, 'frozen', False):
        # Running as compiled EXE
        return Path(sys.executable).parent
    else:
        # Running as script
        return Path(__file__).parent


import shutil


def find_python(project_root: Path) -> str:
    """Find the Python executable in the project's .venv or system PATH."""
    # 1. Check local virtual environment (.venv / venv)
    for venv_dir in [".venv", "venv", "env"]:
        venv_python = project_root / venv_dir / "Scripts" / "python.exe"
        if venv_python.exists():
            return str(venv_python)
        venv_python_unix = project_root / venv_dir / "bin" / "python"
        if venv_python_unix.exists():
            return str(venv_python_unix)

    # 2. Find system python on PATH (must not be JARVIS.exe)
    python_in_path = shutil.which("python") or shutil.which("python3")
    if python_in_path and not python_in_path.lower().endswith("jarvis.exe"):
        return python_in_path

    # 3. If running as plain python script, fallback to sys.executable
    if not getattr(sys, 'frozen', False) and not sys.executable.lower().endswith("jarvis.exe"):
        return sys.executable

    return "python"


def print_banner():
    """Show a startup banner in the console."""
    banner = r"""
     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
     ██║███████║██████╔╝██║   ██║██║███████╗
██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
    """
    print(banner)
    print("  My Personal AI Assistant")
    print("  ─" * 25)
    print()


def is_port_in_use(port: int) -> bool:
    """Check if the port is already in use."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((HOST, port)) == 0


def wait_for_server(timeout: int = MAX_WAIT_SECONDS) -> bool:
    """Poll the server until it responds or timeout."""
    import urllib.request
    import urllib.error

    start = time.time()
    dots = 0

    while time.time() - start < timeout:
        try:
            req = urllib.request.Request(HEALTH_URL, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, ConnectionRefusedError, OSError):
            pass

        # Show loading animation
        dots = (dots % 3) + 1
        print(f"\r  ⏳ Starting server{'.' * dots}{' ' * (3 - dots)}", end="", flush=True)
        time.sleep(POLL_INTERVAL)

    return False


def main():
    print_banner()

    project_root = get_project_root()
    python_exe = find_python(project_root)
    run_script = project_root / "run.py"

    if not run_script.exists():
        print(f"  ❌ ERROR: Cannot find run.py at: {run_script}")
        print("  Make sure the EXE is in the JARVIS project folder.")
        input("\n  Press Enter to exit...")
        sys.exit(1)

    # Check if server is already running
    if is_port_in_use(PORT):
        print(f"  ✅ Server is already running on port {PORT}!")
        print(f"  🌐 Opening app window: {URL}")
        try:
            import webview
            webview.create_window("J.A.R.V.I.S", URL, width=1200, height=800, min_size=(800, 600))
            webview.start()
        except Exception as e:
            print(f"  ⚠️ Failed to open app window: {e}. Falling back to browser...")
            webbrowser.open(URL)
            input("\n  Press Enter to exit this window...")
        return

    print(f"  📂 Project: {project_root}")
    print(f"  🐍 Python:  {python_exe}")
    print(f"  🌐 URL:     {URL}")
    print()

    # Start the JARVIS server as a subprocess
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    server_process = subprocess.Popen(
        [python_exe, str(run_script)],
        cwd=str(project_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )

    # Forward server output in a background thread
    def stream_output():
        try:
            for line in iter(server_process.stdout.readline, b""):
                decoded = line.decode("utf-8", errors="replace").rstrip()
                if decoded:
                    print(f"  │ {decoded}")
        except Exception:
            pass

    output_thread = threading.Thread(target=stream_output, daemon=True)
    output_thread.start()

    # Wait for the server to become responsive
    print("  🚀 Launching JARVIS server...\n")

    if wait_for_server():
        print("\r  ✅ Server is ready!                    ")
        print(f"  🌐 Opening app window: {URL}")
        print()
        try:
            import webview
            webview.create_window("J.A.R.V.I.S", URL, width=1200, height=800, min_size=(800, 600))
            webview.start()
            graceful_shutdown()
        except Exception as e:
            print(f"  ⚠️ Failed to open app window: {e}. Falling back to browser...")
            webbrowser.open(URL)
            print("  ─" * 25)
            print("  ℹ️  JARVIS is running. Close this window to stop the server.")
            print("  ─" * 25)
            print()
    else:
        print("\r  ⚠️  Server failed to load or timed out. Attempting fallback to browser...")
        webbrowser.open(URL)

    # Keep running until user closes the window or Ctrl+C
    def graceful_shutdown(signum=None, frame=None):
        print("\n  🛑 Shutting down JARVIS...")
        try:
            if os.name == "nt":
                server_process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                server_process.terminate()
            server_process.wait(timeout=10)
        except Exception:
            server_process.kill()
        print("  ✅ JARVIS stopped. Goodbye!")
        sys.exit(0)

    signal.signal(signal.SIGINT, graceful_shutdown)
    signal.signal(signal.SIGTERM, graceful_shutdown)
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, graceful_shutdown)

    try:
        server_process.wait()
    except KeyboardInterrupt:
        graceful_shutdown()


if __name__ == "__main__":
    main()

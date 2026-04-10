"""
run.py — Production entry point for ForensicAI (Streamlit)
Place this at the ROOT of your project: forensic-system/run.py

NOTE: For Streamlit, this file is NOT used directly by Render.
      Render calls: streamlit run dashboard/app.py
      This file is kept for local convenience only.

LOCAL USAGE:
    python run.py          ← starts the dashboard locally
    streamlit run dashboard/app.py  ← same thing, direct
"""

import subprocess
import sys
import os

def main():
    dashboard_path = os.path.join(
        os.path.dirname(__file__), "dashboard", "app.py"
    )
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        dashboard_path,
        "--server.headless", "true",
    ])

if __name__ == "__main__":
    main()

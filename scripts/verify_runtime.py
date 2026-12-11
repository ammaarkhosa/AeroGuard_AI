"""Exercise offline batch inference or start a fresh loopback-only server for a health probe."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen

import numpy as np
import pandas as pd
from aeroguard.data import ROOT
from aeroguard.inference import load_model, parse_csv, predict


def offline():
    directory = ROOT / "artifacts"
    frame = parse_csv((directory / "example.csv").read_bytes())
    batch = pd.concat([frame] * 2, ignore_index=True)
    reg = load_model(directory, "regression", "Random Forest")
    cls = load_model(directory, "classification", "Logistic Regression")
    args = reg, cls, "Random Forest", "Logistic Regression"
    single = predict(frame, *args)
    multiple = predict(batch, *args)
    np.testing.assert_allclose(multiple.predicted_rul_raw, single.predicted_rul_raw.iat[0], atol=1e-9)
    assert (multiple.predicted_health == single.predicted_health.iat[0]).all()
    return {"single": single.iloc[0].to_dict(), "batch_rul": multiple.predicted_rul_raw.tolist(),
            "batch_health": multiple.predicted_health.tolist()}


def health_probe(launcher=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py"]
    windows_launcher = launcher and sys.platform == "win32"
    if windows_launcher:
        cmd = ["cmd.exe", "/d", "/c", r".\run.bat"]
    elif launcher:
        cmd = ["sh", "run.sh"]
    cmd += ["--server.headless=true", "--server.address=127.0.0.1",
            f"--server.port={port}", "--server.fileWatcherType=none"]
    with subprocess.Popen(cmd, cwd=ROOT) as process:
        try:
            deadline = monotonic() + 60
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Streamlit exited before health probe.")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=3) as response:
                        if response.status == 200 and response.read() == b"ok":
                            print("HTTP 200 /_stcore/health")
                            return
                except OSError:
                    sleep(.5)
            raise RuntimeError("Health probe timed out.")
        finally:
            if windows_launcher and process.poll() is None:
                subprocess.run(["taskkill", "/pid", str(process.pid), "/t", "/f"], check=True,
                               stdout=subprocess.DEVNULL)
            else:
                process.terminate()
            process.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-json", type=Path)
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--launcher", action="store_true", help="Exercise the provided platform launch script")
    args = parser.parse_args()
    if args.sample_json:
        args.sample_json.write_text(json.dumps(offline(), indent=2))
    if args.health:
        health_probe(args.launcher)

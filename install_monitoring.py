"""Установить Prometheus и Grafana в локальную папку .runtime."""

import argparse
import hashlib
import platform
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGES = {
    "prometheus": {
        "directory": "prometheus-3.17.0.linux-amd64",
        "executable": "prometheus",
        "url": (
            "https://github.com/prometheus/prometheus/releases/download/"
            "v3.17.0/prometheus-3.17.0.linux-amd64.tar.gz"
        ),
        "sha256": (
            "9a73a05033c76ccec9dba2285eabdd897d347186908fa79417356f915fdb9427"
        ),
    },
    "grafana": {
        "directory": "grafana-13.4.0",
        "executable": "bin/grafana",
        "url": (
            "https://dl.grafana.com/grafana/release/13.4.0/"
            "grafana_13.4.0_47910217634_linux_amd64.tar.gz"
        ),
        "sha256": (
            "536489fe267a1679697abd4b389223e0ed3a58a94837590ca4cf422ffe8c8d23"
        ),
    },
}


def install(name):
    package = PACKAGES[name]
    runtime = ROOT / ".runtime"
    executable = runtime / package["directory"] / package["executable"]
    if executable.is_file():
        print(f"{name}: уже установлен")
        return
    runtime.mkdir(exist_ok=True)
    archive = runtime / f"{name}.tar.gz"
    digest = hashlib.sha256()
    with urllib.request.urlopen(package["url"], timeout=60) as response:
        with archive.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
    if digest.hexdigest() != package["sha256"]:
        raise ValueError(f"{name}: SHA-256 не совпадает")
    with tarfile.open(archive) as tar:
        tar.extractall(runtime, filter="data")
    if not executable.is_file():
        raise RuntimeError(f"{name}: исполняемый файл не найден")
    print(f"{name}: установлен, SHA-256 проверен")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prometheus-only", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Установщик рассчитан на Linux x86_64.")
    install("prometheus")
    if not args.prometheus_only:
        install("grafana")


if __name__ == "__main__":
    main()

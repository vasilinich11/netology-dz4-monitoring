"""Запуск мониторинга и переключение сценариев."""

import argparse
import functools
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ".runtime" / "output"
API = "http://127.0.0.1:9090"


def get_api(endpoint):
    with urllib.request.urlopen(API + endpoint, timeout=3) as response:
        payload = json.load(response)
    if payload["status"] != "success":
        raise RuntimeError("Ошибка API Prometheus")
    return payload


def snapshot():
    return {
        "captured_at": time.time(),
        "rules": get_api("/api/v1/rules"),
        "f1": get_api(
            "/api/v1/query?" + urllib.parse.urlencode({"query": "ml_model_f1"})
        ),
        "targets": get_api("/api/v1/targets"),
    }


def ensure_free_ports(ports=(3000, 8000, 8080, 9090)):
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as error:
                raise RuntimeError(
                    f"Порт {port} занят. Освободите его перед запуском."
                ) from error


def wait_state(state, expected_f1, timeout=45, processes=()):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError(
                "Служба завершилась. Логи: .runtime/output/service-*.log."
            )
        try:
            value = snapshot()
            rule = next(
                r
                for g in value["rules"]["data"]["groups"]
                for r in g["rules"]
                if r["name"] == "ModelF1Low"
            )
            samples = [
                s
                for s in value["f1"]["data"]["result"]
                if s["metric"].get("job") == "credit_model"
                and s["metric"].get("instance") == "127.0.0.1:8000"
            ]
            target_up = any(
                t["health"] == "up"
                and t["labels"].get("job") == "credit_model"
                and t["labels"].get("instance") == "127.0.0.1:8000"
                for t in value["targets"]["data"]["activeTargets"]
            )
            if (
                rule["state"] == state
                and rule["health"] == "ok"
                and len(samples) == 1
                and target_up
                and abs(float(samples[0]["value"][1]) - expected_f1) < 1e-8
            ):
                return value
        except (urllib.error.URLError, TimeoutError, KeyError, StopIteration):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Не дождались состояния {state}")


def set_scenario(name):
    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    control = runtime / "active_scenario.txt"
    temporary = runtime / "active_scenario.tmp"
    temporary.write_text(name + "\n", encoding="utf-8")
    temporary.replace(control)


def wait_grafana(timeout=45):
    url = "http://127.0.0.1:3000/api/dashboards/uid/credit-model"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                data = json.load(response)
            if data["dashboard"]["uid"] == "credit-model":
                return
        except (urllib.error.URLError, TimeoutError, KeyError):
            time.sleep(0.5)
    raise TimeoutError("Grafana не загрузила дашборд")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["baseline", "drifted"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.scenario:
        set_scenario(args.scenario)
        print(f"Активный сценарий: {args.scenario}")
        return
    binary = ROOT / ".runtime/prometheus-3.17.0.linux-amd64/prometheus"
    grafana = ROOT / ".runtime/grafana-13.4.0"
    if not binary.exists() or not (grafana / "bin/grafana").exists():
        raise SystemExit("Сначала выполните python install_monitoring.py")
    if not (OUT / "results.json").exists():
        raise SystemExit("Сначала выполните python run_experiment.py")
    results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    baseline = results["scenarios"]["baseline"]["f1"]
    drifted = results["scenarios"]["drifted"]["f1"]
    if not baseline >= 0.75 > drifted:
        raise ValueError("Эксперимент не пересекает заданный порог F1")
    ensure_free_ports()
    set_scenario("baseline")
    # Отдельная база метрик для каждого запуска.
    storage = ROOT / ".runtime" / f"tsdb-{time.time_ns()}"
    processes = []
    logs = []
    server = ThreadingHTTPServer(
        ("127.0.0.1", 8080),
        functools.partial(SimpleHTTPRequestHandler, directory=str(OUT)),
    )
    Thread(target=server.serve_forever, daemon=True).start()
    environment = os.environ.copy()
    environment.update(
        {
            "GF_PATHS_DATA": str(ROOT / ".runtime/grafana-data"),
            "GF_PATHS_LOGS": str(ROOT / ".runtime/grafana-logs"),
            "GF_PATHS_PROVISIONING": str(ROOT / "grafana/provisioning"),
            "CREDIT_DASHBOARDS_PATH": str(ROOT / "grafana/dashboards"),
            "GF_SERVER_HTTP_ADDR": "127.0.0.1",
            "GF_SERVER_HTTP_PORT": "3000",
        }
    )
    try:
        commands = [
            [sys.executable, str(ROOT / "exporter.py")],
            [
                str(binary),
                f"--config.file={ROOT / 'prometheus/prometheus.yml'}",
                f"--storage.tsdb.path={storage}",
                "--web.listen-address=127.0.0.1:9090",
            ],
            [
                str(grafana / "bin/grafana"),
                "server",
                "--homepath",
                str(grafana),
                "--config",
                str(ROOT / "grafana/grafana.ini"),
            ],
        ]
        for index, command in enumerate(commands):
            log = (OUT / f"service-{index}.log").open("w", encoding="utf-8")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        wait_state("inactive", baseline, processes=processes)
        wait_grafana()
        print("Grafana: http://127.0.0.1:3000/d/credit-model", flush=True)
        print(
            "Evidently: http://127.0.0.1:8080/evidently_drifted.html",
            flush=True,
        )
        print("Prometheus: http://127.0.0.1:9090/alerts", flush=True)
        if args.check:
            set_scenario("drifted")
            wait_state("pending", drifted, processes=processes)
            wait_state("firing", drifted, processes=processes)
            set_scenario("baseline")
            wait_state("inactive", baseline, processes=processes)
            print("Проверка пройдена: inactive, pending, firing, inactive.")
        else:
            print(
                "Переключение: python demo.py --scenario drifted", flush=True
            )
            while True:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Служба завершилась. Проверьте логи.")
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        set_scenario("baseline")
        for process in reversed(processes):
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

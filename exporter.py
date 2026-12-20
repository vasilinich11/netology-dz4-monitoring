"""Локальный Prometheus exporter. Сценарий переключается текстовым файлом."""

import json
import time
from pathlib import Path

from prometheus_client import CollectorRegistry, Gauge, start_http_server

ROOT = Path(__file__).resolve().parent


def create_registry(results):
    registry = CollectorRegistry()
    group_f1 = Gauge(
        "ml_group_f1",
        "F1 for each sex in the active window",
        ["sex"],
        registry=registry,
    )
    current_f1 = Gauge(
        "ml_model_f1",
        "F1 for positive class good in the active window",
        registry=registry,
    )
    reference_f1 = Gauge(
        "ml_reference_f1",
        "F1 in the fixed reference window",
        registry=registry,
    )
    scenario_f1 = Gauge(
        "ml_scenario_f1",
        "Measured F1 for each experiment scenario",
        ["scenario"],
        registry=registry,
    )
    window_rows = Gauge(
        "ml_window_rows",
        "Number of labeled rows in the active window",
        registry=registry,
    )
    active = Gauge(
        "ml_active_scenario",
        "One for the active scenario, zero otherwise",
        ["scenario"],
        registry=registry,
    )
    reference_f1.set(results["reference"]["f1"])
    for name, result in results["scenarios"].items():
        scenario_f1.labels(scenario=name).set(result["f1"])

    def select(name):
        if name not in results["scenarios"]:
            raise ValueError("Неизвестный сценарий")
        result = results["scenarios"][name]
        current_f1.set(result["f1"])
        window_rows.set(result["n"])
        for sex, group in result["fairness"]["groups"].items():
            value = group["f1"]
            group_f1.labels(sex=sex).set(
                value if value is not None else float("nan")
            )
        for scenario in results["scenarios"]:
            active.labels(scenario=scenario).set(int(scenario == name))

    return registry, select


def main():
    results = json.loads(
        (ROOT / ".runtime/output/results.json").read_text(encoding="utf-8")
    )
    registry, select = create_registry(results)
    control = ROOT / ".runtime/active_scenario.txt"
    if not control.exists():
        control.write_text("baseline\n", encoding="utf-8")
    select(control.read_text(encoding="utf-8").strip())
    server, thread = start_http_server(
        8000, addr="127.0.0.1", registry=registry
    )
    print("Exporter: http://127.0.0.1:8000/metrics", flush=True)
    try:
        while True:
            name = control.read_text(encoding="utf-8").strip()
            if name in results["scenarios"]:
                select(name)
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


if __name__ == "__main__":
    main()

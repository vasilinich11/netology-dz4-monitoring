import socket
from unittest.mock import Mock, patch

import pytest

import demo


def baseline_snapshot():
    return {
        "rules": {
            "data": {
                "groups": [
                    {
                        "rules": [
                            {
                                "name": "ModelF1Low",
                                "state": "inactive",
                                "health": "ok",
                            }
                        ]
                    }
                ]
            }
        },
        "f1": {
            "data": {
                "result": [
                    {
                        "metric": {
                            "job": "credit_model",
                            "instance": "127.0.0.1:8000",
                        },
                        "value": [0, "0.85"],
                    }
                ]
            }
        },
        "targets": {
            "data": {
                "activeTargets": [
                    {
                        "health": "up",
                        "labels": {
                            "job": "credit_model",
                            "instance": "127.0.0.1:8000",
                        },
                    }
                ]
            }
        },
    }


def test_wait_state_accepts_healthy_model_target():
    value = baseline_snapshot()
    f1 = float(value["f1"]["data"]["result"][0]["value"][1])
    with patch.object(demo, "snapshot", return_value=value):
        assert demo.wait_state("inactive", f1, timeout=1) == value


@pytest.mark.parametrize(
    "corruption",
    ["target_job", "metric_instance", "rule_health", "duplicate_metric"],
)
def test_wait_state_rejects_unrelated_or_invalid_samples(corruption):
    value = baseline_snapshot()
    f1 = float(value["f1"]["data"]["result"][0]["value"][1])
    if corruption == "target_job":
        value["targets"]["data"]["activeTargets"][0]["labels"]["job"] = (
            "unrelated_job"
        )
    elif corruption == "metric_instance":
        value["f1"]["data"]["result"][0]["metric"]["instance"] = "other:8000"
    elif corruption == "rule_health":
        rule = next(
            r
            for g in value["rules"]["data"]["groups"]
            for r in g["rules"]
            if r["name"] == "ModelF1Low"
        )
        rule["health"] = "err"
    else:
        value["f1"]["data"]["result"] *= 2
    with (
        patch.object(demo, "snapshot", return_value=value),
        patch.object(demo.time, "sleep"),
    ):
        with pytest.raises(TimeoutError):
            demo.wait_state("inactive", f1, timeout=0.01)


def test_wait_state_stops_if_own_process_exits():
    process = Mock()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="Служба завершилась"):
        demo.wait_state("inactive", 0.85, processes=[process])


def test_port_check_rejects_listener_and_accepts_closed_connections():
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        with pytest.raises(RuntimeError, match=f"Порт {address[1]} занят"):
            demo.ensure_free_ports((address[1],))
        with socket.create_connection(address):
            connection, _ = listener.accept()
            connection.close()
    demo.ensure_free_ports((address[1],))

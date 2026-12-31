"""The API process builds its tokenizer while the engine loads: the first request does not wait for it."""

from types import SimpleNamespace

from freetoken.server import api_server as api
from freetoken.server import supervisor


def test_server_start_warms_the_frontend_tokenizer(monkeypatch):
    order = []
    for name in ("install_api_key", "install_cors", "init_request_logging", "install_polling_access_log_filter",
                 "ZmqAsyncPullQueue", "ZmqAsyncPushQueue"):
        monkeypatch.setattr(api, name, lambda *a, **k: None)
    monkeypatch.setattr(api, "_GLOBAL_STATE", None)
    monkeypatch.setattr(api, "_MODEL_SAMPLING", None)
    monkeypatch.setattr(api, "default_sampling", lambda config: ({}, "framework"))
    monkeypatch.setattr(api.signal, "signal", lambda *a: None)
    monkeypatch.setattr(supervisor, "run_backend_supervisor", lambda *a, **k: None)
    monkeypatch.setattr(api.FrontendManager, "warm_frontend_tokenizer", lambda self: order.append("tokenizer"))
    monkeypatch.setattr(api.uvicorn, "run", lambda *a, **k: order.append("serve"))
    config = SimpleNamespace(server_host="127.0.0.1", server_port=0, api_key=None, cors_origins=None, use_dummy_weight=False,
                             zmq_frontend_addr="", zmq_tokenizer_addr="", frontend_create_tokenizer_link=False,
                             tokenizer_mode="auto", peer=None)
    api.run_api_server(config, lambda: SimpleNamespace(processes=[]), run_shell=False)
    assert order == ["tokenizer", "serve"]

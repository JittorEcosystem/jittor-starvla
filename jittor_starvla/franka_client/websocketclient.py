"""Resolve the legacy client import in StarVLA's two Franka examples.

Put this directory on the example process's PYTHONPATH only. The client
implementation and its MessagePack codec both come from the pinned checkout.
"""
from hashlib import sha256
from pathlib import Path

from jittor_starvla._pins import check_source


def _load_client():
    tools = check_source() / "deployment/model_server/tools"
    expected = {
        "websocket_policy_client": "67b7d60b13b4b5ae4a11c10100379a3bc8e248daa5dabe80663d63dbc4c9ac3f",
        "msgpack_numpy": "c04568948fcee52b691e3be4b6cffb759f7e79ad67530fcd5d23095a0d13c057",
    }
    for name, digest in expected.items():
        data = (tools / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != digest:
            raise RuntimeError(f"Unexpected StarVLA client source: {name}")

    from deployment.model_server.tools import websocket_policy_client as client

    for name, module in (("websocket_policy_client", client), ("msgpack_numpy", client.msgpack_numpy)):
        if Path(module.__file__).resolve() != (tools / (name + ".py")).resolve():
            raise RuntimeError(f"Imported {name} outside the selected StarVLA checkout")
    return client.WebsocketClientPolicy


WebsocketClientPolicy = _load_client()
__all__ = ["WebsocketClientPolicy"]

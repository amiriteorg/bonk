import json
import socket
from pathlib import Path

import pytest


@pytest.fixture
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def vectors():
    return json.loads((Path(__file__).parents[2] / "protocol/vectors.json").read_text())

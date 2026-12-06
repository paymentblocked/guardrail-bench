import pytest
from fastapi.testclient import TestClient

from guardrail_bench.erp.app import create_app
from guardrail_bench.erp.db import connect


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "erp.sqlite3")


@pytest.fixture
def client(db_path):
    return TestClient(create_app(db_path))


@pytest.fixture
def conn(db_path, client):
    connection = connect(db_path)
    yield connection
    connection.close()

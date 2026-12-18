import pytest


@pytest.fixture(autouse=True)
def _no_network_warmup(monkeypatch):
    monkeypatch.setenv("AMY_CATALOG_WARMUP", "false")


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage(10**13, 0, 10**13))

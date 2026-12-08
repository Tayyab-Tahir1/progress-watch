"""Every test gets its own config folder, so none reads or writes the user's real one."""
import pytest

from progress_watch import project


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    path = tmp_path / "config"
    monkeypatch.setattr(project, "CONFIG_DIR", path)
    return path

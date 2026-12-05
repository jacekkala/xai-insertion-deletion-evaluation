import pytest
import yaml
from experiments.run_main import validate_resume_config

@pytest.fixture
def sample_config():
    return {
        "experiment": {"name": "main_v1", "seed": 42},
        "evaluation": {"steps": 51},
        "dataset": {"n_images": 500}
    }

def test_resume_accepts_identical_config(tmp_path, sample_config):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(sample_config), encoding="utf-8")
    validate_resume_config(sample_config, str(tmp_path))

def test_resume_rejects_changed_steps(tmp_path, sample_config):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(sample_config), encoding="utf-8")
    modified = {**sample_config, "evaluation": {"steps": 21}}
    with pytest.raises(ValueError, match="configuration differs"):
        validate_resume_config(modified, str(tmp_path))

def test_resume_rejects_changed_seed(tmp_path, sample_config):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(sample_config), encoding="utf-8")
    modified = {**sample_config, "experiment": {"name": "main_v1", "seed": 123}}
    with pytest.raises(ValueError, match="configuration differs"):
        validate_resume_config(modified, str(tmp_path))

def test_resume_rejects_missing_config(tmp_path, sample_config):
    with pytest.raises(FileNotFoundError, match="original configuration"):
        validate_resume_config(sample_config, str(tmp_path))
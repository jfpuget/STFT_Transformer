"""Shared pytest fixtures for the test suite."""

import tempfile
import shutil
from pathlib import Path
from typing import Generator
import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path)


@pytest.fixture
def sample_audio_data() -> np.ndarray:
    """Generate sample audio data for testing."""
    duration = 1.0  # seconds
    sample_rate = 32000
    frequency = 440  # Hz (A note)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return np.sin(2 * np.pi * frequency * t).astype(np.float32)


@pytest.fixture
def sample_metadata_df() -> pd.DataFrame:
    """Create sample metadata DataFrame for testing."""
    return pd.DataFrame({
        'primary_label': ['bird1', 'bird2', 'bird3'],
        'filename': ['audio1.ogg', 'audio2.ogg', 'audio3.ogg'],
        'duration': [5.0, 3.5, 7.2],
        'sr': [32000, 32000, 32000],
        'length': [160000, 112000, 230400]
    })


@pytest.fixture
def mock_config() -> dict:
    """Mock configuration dictionary for testing."""
    return {
        'PERIOD': 5,
        'IMAGE_HEIGHT': 256,
        'IMAGE_WIDTH': 576,
        'POSWEIGHT': 10,
        'SR': 32000,
        'FOLD': 0
    }


@pytest.fixture
def sample_paths(temp_dir) -> dict:
    """Create sample directory structure for testing."""
    paths = {
        'input': temp_dir / 'input',
        'data': temp_dir / 'data',
        'checkpoints': temp_dir / 'checkpoints',
        'train_audio': temp_dir / 'input' / 'train_short_audio'
    }
    
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    
    return paths


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Set up test environment variables."""
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')


@pytest.fixture
def mock_numpy_array() -> np.ndarray:
    """Create a mock numpy array for testing."""
    return np.random.rand(100, 256).astype(np.float32)


@pytest.fixture
def mock_spectrogram() -> np.ndarray:
    """Create a mock spectrogram for testing."""
    return np.random.rand(256, 576).astype(np.float32)
"""Validation tests to verify the testing infrastructure works correctly."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path


def test_basic_functionality():
    """Test that basic Python functionality works."""
    assert 1 + 1 == 2


def test_numpy_import():
    """Test that numpy is available and working."""
    arr = np.array([1, 2, 3, 4, 5])
    assert arr.sum() == 15
    assert arr.dtype == np.int64


def test_pandas_import():
    """Test that pandas is available and working."""
    df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    assert len(df) == 3
    assert list(df.columns) == ['a', 'b']


def test_pathlib_functionality():
    """Test that pathlib works correctly."""
    path = Path('test_file.txt')
    assert isinstance(path, Path)
    assert path.suffix == '.txt'


def test_fixtures_available(temp_dir, sample_audio_data, sample_metadata_df, mock_config):
    """Test that all fixtures from conftest.py are available."""
    # Test temp_dir fixture
    assert isinstance(temp_dir, Path)
    assert temp_dir.exists()
    
    # Test sample_audio_data fixture
    assert isinstance(sample_audio_data, np.ndarray)
    assert sample_audio_data.dtype == np.float32
    
    # Test sample_metadata_df fixture
    assert isinstance(sample_metadata_df, pd.DataFrame)
    assert len(sample_metadata_df) == 3
    assert 'primary_label' in sample_metadata_df.columns
    
    # Test mock_config fixture
    assert isinstance(mock_config, dict)
    assert 'SR' in mock_config
    assert mock_config['SR'] == 32000


@pytest.mark.unit
def test_unit_marker():
    """Test that the unit marker works."""
    assert True


@pytest.mark.integration
def test_integration_marker():
    """Test that the integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that the slow marker works."""
    import time
    time.sleep(0.1)  # Simulate slow test
    assert True


def test_mock_functionality(mocker):
    """Test that pytest-mock is working."""
    mock_func = mocker.Mock(return_value=42)
    result = mock_func()
    assert result == 42
    mock_func.assert_called_once()


class TestValidationClass:
    """Test class to validate pytest class discovery."""
    
    def test_class_method(self):
        """Test method inside a test class."""
        assert True
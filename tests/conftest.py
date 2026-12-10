import pandas as pd
import pytest


# Shared sample data: pytest gives this fixture to any test in tests/ that asks for test_games
@pytest.fixture
def test_games():
    return pd.DataFrame(
        {
            "release_date": ["2018-01-01", "2018-01-11", "2020-06-15"],
            "n_languages": [1, 10, 25],
            "price": [0.0, 9.99, 59.99],
            "genres": ['["Action"]', '["Indie"]', '["RPG"]'],
            "categories": ['["Single-player"]'] * 3,
            "total_reviews": [0, 9, 99],
        }
    )

import numpy as np
import pytest

from sortsim import nets, sources


@pytest.fixture(scope="session")
def toy_crops():
    """A small rendered set, shared across tests so rendering happens once."""
    from sortsim import scenes

    return scenes.dataset(90, scenes.Randomisation(), seed=123, with_facts=True)


needs_torch = pytest.mark.skipif(not nets.available(), reason="torch not installed")
needs_grade = pytest.mark.skipif(
    not sources.available("grade"), reason="grade photographs not downloaded"
)

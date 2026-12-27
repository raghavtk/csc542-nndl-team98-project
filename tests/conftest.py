import numpy as np
import pytest
from PIL import Image


@pytest.fixture(scope="session")
def fake_montgomery(tmp_path_factory):
    """A folder laid out like the Montgomery download, filled with tiny synthetic X-rays.

    It holds 138 images because the downloader treats a smaller folder as
    incomplete and would try to fetch the real dataset.
    """
    workdir = tmp_path_factory.mktemp("workdir")
    root = workdir / "data" / "montgomery" / "MontgomerySet"
    folders = [root / "CXR_png", root / "ManualMask" / "leftMask", root / "ManualMask" / "rightMask"]
    for folder in folders:
        folder.mkdir(parents=True)

    rng = np.random.default_rng(0)
    for i in range(138):
        left, right = np.zeros((2, 32, 32), dtype=np.uint8)
        left[8:24, 4:13] = 255
        right[8:24, 19:28] = 255
        xray = rng.integers(120, 200, (32, 32), dtype=np.uint8)
        xray[(left > 0) | (right > 0)] //= 4
        for folder, pixels in zip(folders, (xray, left, right)):
            Image.fromarray(pixels).save(folder / f"MCUCXR_{i:04d}_0.png")
    return root

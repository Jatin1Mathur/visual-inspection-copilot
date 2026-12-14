import io

import pytest
from PIL import Image


@pytest.fixture
def png_bytes() -> bytes:
    """A 200 x 200 grey test image with a dark stripe, in memory."""
    img = Image.new("L", (200, 200), color=140)
    for x in range(60, 70):
        for y in range(200):
            img.putpixel((x, y), 40)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

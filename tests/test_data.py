from pathlib import Path

from vic.config import CLASSES
from vic.data import Box, Sample, parse_voc, stratified_split, to_yolo_lines

XML = """<annotation><size><width>200</width><height>200</height><depth>1</depth></size>
<object><name>scratches</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>220</ymax></bndbox></object>
<object><name>scratches</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50</xmax><ymax>220</ymax></bndbox></object>
<object><name>scratches</name><bndbox><xmin>30</xmin><ymin>30</ymin><xmax>30</xmax><ymax>90</ymax></bndbox></object>
</annotation>"""


def test_parse_voc_clips_dedupes_and_drops_degenerate_boxes(tmp_path: Path):
    xml = tmp_path / "scratches_7.xml"
    xml.write_text(XML)
    s = parse_voc(xml, tmp_path)
    assert s.label == CLASSES.index("scratches")
    assert s.boxes == (
        Box(CLASSES.index("scratches"), 10, 20, 50, 200),
    )  # clipped to 200, duplicate and zero-width removed


def test_class_name_with_underscores_is_parsed(tmp_path: Path):
    xml = tmp_path / "rolled-in_scale_12.xml"
    xml.write_text(XML.replace("scratches", "rolled-in_scale"))
    assert parse_voc(xml, tmp_path).label == CLASSES.index("rolled-in_scale")


def test_yolo_lines_are_normalised():
    s = Sample(Path("x.jpg"), 0, 200, 100, (Box(2, 0, 0, 100, 50),))
    assert to_yolo_lines(s) == ["2 0.250000 0.250000 0.500000 0.500000"]


def _fake(n_per_class: int) -> list[Sample]:
    return [Sample(Path(f"{c}_{i}.jpg"), k, 200, 200, ()) for k, c in enumerate(CLASSES) for i in range(n_per_class)]


def test_split_is_stratified_disjoint_and_deterministic():
    samples = _fake(100)
    a, b = stratified_split(samples), stratified_split(samples)
    assert {k: [s.image for s in v] for k, v in a.items()} == {k: [s.image for s in v] for k, v in b.items()}
    names = [s.image for v in a.values() for s in v]
    assert len(names) == len(set(names)) == len(samples)
    for split, expected in (("train", 70), ("val", 15), ("test", 15)):
        for k in range(len(CLASSES)):
            assert sum(s.label == k for s in a[split]) == expected

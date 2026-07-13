"""Tests for the MiniCorteX image inspector."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.inspector import inspect_image


def test_inspection_returns_expected_structure(
    tmp_path: Path,
) -> None:
    """
    Confirm that a valid image returns all required inspection fields.
    """
    gradient = np.tile(
        np.linspace(
            80,
            180,
            100,
            dtype=np.uint8,
        ),
        (100, 1),
    )

    image_path = tmp_path / "normal_part.png"

    Image.fromarray(gradient).save(image_path)

    result = inspect_image(str(image_path))

    expected_fields = {
        "image_filename",
        "status",
        "confidence_score",
        "defect_type",
        "recommendation",
        "processing_time_ms",
    }

    assert set(result.keys()) == expected_fields
    assert result["image_filename"] == "normal_part.png"
    assert result["status"] == "no_defect_detected"
    assert 0.0 <= result["confidence_score"] <= 1.0
    assert result["processing_time_ms"] >= 0.0


def test_high_edge_density_detects_surface_irregularity(
    tmp_path: Path,
) -> None:
    """
    Confirm that an image with frequent strong intensity changes is flagged.
    """
    row_indices, column_indices = np.indices((100, 100))

    checkerboard = (
        (
            (row_indices // 5)
            + (column_indices // 5)
        )
        % 2
        * 255
    ).astype(np.uint8)

    image_path = tmp_path / "irregular_part.png"

    Image.fromarray(checkerboard).save(image_path)

    result = inspect_image(str(image_path))

    assert result["status"] == "defect_detected"
    assert result["defect_type"] == "surface_irregularity"
    assert 0.0 <= result["confidence_score"] <= 1.0


def test_missing_image_raises_file_not_found_error() -> None:
    """
    Confirm that a missing image path raises a clear error.
    """
    with pytest.raises(FileNotFoundError):
        inspect_image("missing_image.png")


def test_unsupported_format_raises_value_error(
    tmp_path: Path,
) -> None:
    """
    Confirm that unsupported file extensions are rejected.
    """
    unsupported_file = tmp_path / "inspection.txt"

    unsupported_file.write_text(
        "This is not an image.",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported image format",
    ):
        inspect_image(str(unsupported_file))


def test_corrupted_image_raises_value_error(
    tmp_path: Path,
) -> None:
    """
    Confirm that an invalid image with a supported extension is rejected.
    """
    corrupted_image = tmp_path / "corrupted.png"

    corrupted_image.write_text(
        "Invalid image content",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Unable to read image file",
    ):
        inspect_image(str(corrupted_image))
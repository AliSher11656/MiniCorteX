"""Core image inspection logic for MiniCorteX."""

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError


# Supported image extensions.
SUPPORTED_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# Prototype anomaly thresholds.
MIN_BRIGHTNESS = 50.0
MAX_BRIGHTNESS = 205.0
MIN_CONTRAST = 18.0
MAX_EDGE_DENSITY = 0.14
EDGE_THRESHOLD = 30.0


def validate_image_path(image_path: str) -> Path:
    """
    Validate that the image exists and has a supported file extension.

    Args:
        image_path: Path to the image file.

    Returns:
        A validated Path object.

    Raises:
        FileNotFoundError: If the image does not exist.
        ValueError: If the file format is not supported.
    """
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Image file not found: {image_path}"
        )

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format: {path.suffix or 'unknown'}. "
            f"Supported formats are: "
            f"{', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    return path


def load_grayscale_image(image_path: Path) -> np.ndarray:
    """
    Load an image and convert it to a grayscale NumPy array.

    Args:
        image_path: Validated path to an image.

    Returns:
        Two-dimensional NumPy array containing grayscale pixel values.

    Raises:
        ValueError: If the image cannot be opened or decoded.
    """
    try:
        with Image.open(image_path) as image:
            image.load()
            grayscale_image = image.convert("L")

            return np.asarray(
                grayscale_image,
                dtype=np.float32,
            )

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            f"Unable to read image file: {image_path.name}"
        ) from exc


def calculate_brightness(pixel_array: np.ndarray) -> float:
    """
    Calculate average grayscale brightness.

    Args:
        pixel_array: Grayscale image pixel values.

    Returns:
        Mean pixel intensity between 0 and 255.
    """
    return float(np.mean(pixel_array))


def calculate_contrast(pixel_array: np.ndarray) -> float:
    """
    Calculate image contrast using pixel intensity standard deviation.

    Args:
        pixel_array: Grayscale image pixel values.

    Returns:
        Standard deviation of the pixel intensities.
    """
    return float(np.std(pixel_array))


def calculate_edge_density(pixel_array: np.ndarray) -> float:
    """
    Estimate the proportion of strong intensity changes in the image.

    Horizontal and vertical neighbouring pixels are compared. A difference
    above EDGE_THRESHOLD is treated as a strong edge.

    Args:
        pixel_array: Grayscale image pixel values.

    Returns:
        Edge density value between 0 and 1.
    """
    if pixel_array.shape[0] < 2 or pixel_array.shape[1] < 2:
        return 0.0

    horizontal_difference = np.abs(
        np.diff(pixel_array, axis=1)
    )
    vertical_difference = np.abs(
        np.diff(pixel_array, axis=0)
    )

    horizontal_edge_density = float(
        np.mean(horizontal_difference > EDGE_THRESHOLD)
    )
    vertical_edge_density = float(
        np.mean(vertical_difference > EDGE_THRESHOLD)
    )

    return (
        horizontal_edge_density + vertical_edge_density
    ) / 2.0


def calculate_anomaly_severities(
    brightness: float,
    contrast: float,
    edge_density: float,
) -> dict[str, float]:
    """
    Calculate normalized severity scores for each anomaly rule.

    A severity of 0 means the metric is inside the expected range.
    Larger values indicate a stronger deviation from the configured
    threshold.

    Args:
        brightness: Mean image brightness.
        contrast: Image intensity standard deviation.
        edge_density: Proportion of strong neighbouring pixel changes.

    Returns:
        Mapping of anomaly type to normalized severity score.
    """
    severities = {
        "brightness_anomaly": 0.0,
        "low_contrast": 0.0,
        "surface_irregularity": 0.0,
    }

    if brightness < MIN_BRIGHTNESS:
        severities["brightness_anomaly"] = min(
            (MIN_BRIGHTNESS - brightness) / MIN_BRIGHTNESS,
            1.0,
        )

    elif brightness > MAX_BRIGHTNESS:
        severities["brightness_anomaly"] = min(
            (brightness - MAX_BRIGHTNESS)
            / (255.0 - MAX_BRIGHTNESS),
            1.0,
        )

    if contrast < MIN_CONTRAST:
        severities["low_contrast"] = min(
            (MIN_CONTRAST - contrast) / MIN_CONTRAST,
            1.0,
        )

    if edge_density > MAX_EDGE_DENSITY:
        severities["surface_irregularity"] = min(
            (edge_density - MAX_EDGE_DENSITY)
            / (1.0 - MAX_EDGE_DENSITY),
            1.0,
        )

    return severities


def calculate_clear_image_confidence(
    brightness: float,
    contrast: float,
    edge_density: float,
) -> float:
    """
    Estimate confidence when no anomaly rule is triggered.

    Confidence is based on the image's distance from the configured
    anomaly boundaries.

    Args:
        brightness: Mean image brightness.
        contrast: Image intensity standard deviation.
        edge_density: Proportion of strong neighbouring pixel changes.

    Returns:
        Confidence value between 0 and 1.
    """
    brightness_range = MAX_BRIGHTNESS - MIN_BRIGHTNESS

    brightness_margin = min(
        brightness - MIN_BRIGHTNESS,
        MAX_BRIGHTNESS - brightness,
    )

    normalized_brightness_margin = np.clip(
        brightness_margin / (brightness_range / 2.0),
        0.0,
        1.0,
    )

    normalized_contrast_margin = np.clip(
        (contrast - MIN_CONTRAST) / MIN_CONTRAST,
        0.0,
        1.0,
    )

    normalized_edge_margin = np.clip(
        (MAX_EDGE_DENSITY - edge_density)
        / MAX_EDGE_DENSITY,
        0.0,
        1.0,
    )

    average_margin = float(
        np.mean(
            [
                normalized_brightness_margin,
                normalized_contrast_margin,
                normalized_edge_margin,
            ]
        )
    )

    return min(0.60 + (0.35 * average_margin), 0.95)


def build_inspection_decision(
    brightness: float,
    contrast: float,
    edge_density: float,
) -> tuple[str, float, str, str]:
    """
    Convert image metrics into a structured inspection decision.

    Args:
        brightness: Mean image brightness.
        contrast: Image intensity standard deviation.
        edge_density: Proportion of strong neighbouring pixel changes.

    Returns:
        Tuple containing status, confidence, defect type,
        and recommendation.
    """
    severities = calculate_anomaly_severities(
        brightness=brightness,
        contrast=contrast,
        edge_density=edge_density,
    )

    defect_type = max(
        severities,
        key=severities.get,
    )
    strongest_severity = severities[defect_type]

    if strongest_severity <= 0:
        confidence = calculate_clear_image_confidence(
            brightness=brightness,
            contrast=contrast,
            edge_density=edge_density,
        )

        return (
            "no_defect_detected",
            round(confidence, 2),
            "none",
            "No immediate QA action required.",
        )

    confidence = min(
        0.55 + (0.45 * strongest_severity),
        0.99,
    )

    recommendations = {
        "brightness_anomaly": (
            "Review camera exposure and lighting conditions, "
            "then manually inspect the part."
        ),
        "low_contrast": (
            "Verify image quality and flag the part for "
            "manual QA review if visual details remain unclear."
        ),
        "surface_irregularity": (
            "Flag the part for manual QA review and inspect "
            "the visible surface condition."
        ),
    }

    return (
        "defect_detected",
        round(confidence, 2),
        defect_type,
        recommendations[defect_type],
    )


def inspect_image(image_path: str) -> dict[str, Any]:
    """
    Inspect an image for potential visual anomalies.

    The inspection uses rule-based brightness, contrast, and edge-density
    analysis. The result is returned as a structured dictionary suitable
    for JSON serialization.

    Args:
        image_path: Path to the image file.

    Returns:
        Structured inspection result.

    Raises:
        FileNotFoundError: If the image file does not exist.
        ValueError: If the format is unsupported or the image is unreadable.
    """
    start_time = perf_counter()

    path = validate_image_path(image_path)
    pixel_array = load_grayscale_image(path)

    brightness = calculate_brightness(pixel_array)
    contrast = calculate_contrast(pixel_array)
    edge_density = calculate_edge_density(pixel_array)

    (
        status,
        confidence,
        defect_type,
        recommendation,
    ) = build_inspection_decision(
        brightness=brightness,
        contrast=contrast,
        edge_density=edge_density,
    )

    processing_time_ms = (
        perf_counter() - start_time
    ) * 1000

    return {
        "image_filename": path.name,
        "status": status,
        "confidence_score": confidence,
        "defect_type": defect_type,
        "recommendation": recommendation,
        "processing_time_ms": round(
            processing_time_ms,
            2,
        ),
    }
"""FastAPI entry point for the MiniCorteX inspection service."""

import logging
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, status

from src.inspector import SUPPORTED_FORMATS, inspect_image
from src.llm_insight import generate_insight


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

logger = logging.getLogger(__name__)


app = FastAPI(
    title="MiniCorteX",
    description=(
        "A lightweight manufacturing image inspection service "
        "with LLM-generated operational insights."
    ),
    version="1.0.0",
)


@app.get("/")
def health_check() -> dict[str, str]:
    """
    Return the current service status.

    Returns:
        Basic service health information.
    """
    return {
        "service": "MiniCorteX",
        "status": "running",
    }


@app.post("/inspect")
def inspect_uploaded_image(
    image: UploadFile = File(
        ...,
        description="Manufacturing part image to inspect.",
    ),
) -> dict[str, Any]:
    """
    Inspect an uploaded image and generate a manager-facing insight.

    The uploaded image is temporarily stored on disk because the core
    inspector accepts an image file path. The temporary file is removed
    after processing.

    Args:
        image: Uploaded manufacturing part image.

    Returns:
        Inspection result and plain-English LLM insight.

    Raises:
        HTTPException: If the image is invalid or processing fails.
    """
    original_filename = image.filename or ""

    if not original_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image must have a filename.",
        )

    image_extension = Path(
        original_filename
    ).suffix.lower()

    if image_extension not in SUPPORTED_FORMATS:
        supported_formats = ", ".join(
            sorted(SUPPORTED_FORMATS)
        )

        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported image format: "
                f"{image_extension or 'unknown'}. "
                f"Supported formats are: {supported_formats}"
            ),
        )

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="wb",
            suffix=image_extension,
            delete=False,
        ) as temporary_file:
            shutil.copyfileobj(
                image.file,
                temporary_file,
            )

            temporary_path = Path(
                temporary_file.name
            )

        inspection_result = inspect_image(
            str(temporary_path)
        )

        inspection_result["image_filename"] = Path(
            original_filename
        ).name

        insight = generate_insight(
            inspection_result
        )

        logger.info(
            "Inspection completed for %s with status %s.",
            original_filename,
            inspection_result["status"],
        )

        return {
            "inspection": inspection_result,
            "insight": insight,
        }

    except ValueError as exc:
        logger.warning(
            "Invalid uploaded image %s: %s",
            original_filename,
            exc,
        )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        logger.error(
            "Temporary image file was not found: %s",
            exc,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Image processing could not be completed.",
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Unexpected inspection failure for %s.",
            original_filename,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "An unexpected error occurred while "
                "processing the image."
            ),
        ) from exc

    finally:
        image.file.close()

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()
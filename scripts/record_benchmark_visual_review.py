"""Record the human visual review of generated benchmark images."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest_path = (
        root / "data/generated/benchmark/image_generation_manifest.json"
    )

    if not manifest_path.is_file():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest.get("images", [])

    if not images:
        raise SystemExit("No image records found in the manifest.")

    expected_count = manifest.get("image_count", len(images))

    if len(images) != expected_count:
        raise SystemExit(
            f"Manifest count mismatch: expected {expected_count}, "
            f"found {len(images)}."
        )

    # Validate every image before changing anything.
    for image in images:
        if image.get("generation_status") != "GENERATED":
            raise SystemExit(
                f"{image.get('image_id')} is not marked GENERATED."
            )

        image_path = root / image["image_path"]

        if not image_path.is_file():
            raise SystemExit(
                f"Generated image is missing: {image_path}"
            )

    reviewed_at = datetime.now(timezone.utc).isoformat()

    review_note = (
        "Human visual review completed. The user confirmed that all "
        "six generated benchmark images look correct, including the "
        "intended controlled visual conditions. This records image-level "
        "visual review only; individual QA answers remain unverified."
    )

    for image in images:
        image["visual_validation_status"] = (
            "HUMAN_VISUAL_REVIEW_PASSED"
        )
        image["visual_review"] = {
            "status": "PASS",
            "method": "manual_visual_review",
            "reviewer": "human_reviewer_user_confirmed",
            "reviewed_at": reviewed_at,
            "review_note": review_note,
        }

    backup_path = manifest_path.with_suffix(
        ".json.pre_visual_review.bak"
    )

    if not backup_path.exists():
        shutil.copy2(manifest_path, backup_path)

    temporary_path = manifest_path.with_suffix(".json.tmp")

    try:
        temporary_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(manifest_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print("\n===== HUMAN VISUAL REVIEW RECORDED =====")
    print(f"Images reviewed: {len(images)}")
    print(f"Review timestamp: {reviewed_at}")
    print(f"Manifest: {manifest_path}")
    print(f"Backup: {backup_path}")

    for image in images:
        print(
            f"{image['image_id']}: "
            f"{image['visual_validation_status']}"
        )

    print("\nQuestion-level answer verification: NOT CHANGED")


if __name__ == "__main__":
    main()

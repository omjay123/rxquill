import zipfile
from pathlib import Path, PurePosixPath

ARCHIVE = Path.home() / "Downloads/HealthVision_AI_Data_Pack_v1.2.zip"
DESTINATION = Path("data/healthvision_v1_2")

if not ARCHIVE.exists():
    raise SystemExit(f"Data pack not found: {ARCHIVE}")

if DESTINATION.exists():
    raise SystemExit(
        f"Destination already exists: {DESTINATION}\n"
        "Nothing was changed. Inspect the folder before retrying."
    )

def destination_for(relative_path):
    parts = PurePosixPath(relative_path).parts

    if not parts or parts[0] != "HealthVision_AI_Data_Pack_v1.2":
        return None

    relative = PurePosixPath(*parts[1:])
    name = relative.as_posix()

    if name.startswith("00_Project_Overview/"):
        category = "project_reference"
    elif name.startswith("01_Knowledge_Base/"):
        category = "knowledge_base"
    elif name.startswith("02_Agent_Skills/"):
        category = "knowledge_base/agent_skills"
        relative = PurePosixPath(*parts[1:])
    elif name.startswith("03_Rule_Catalogue/"):
        category = "knowledge_base/rule_catalogue"
        relative = PurePosixPath(*parts[1:])
    elif name.startswith("04_Image_Generation_Data/"):
        category = "generation_specs"
        relative = PurePosixPath(*parts[1:])
    elif name.startswith("05_Localization_Data/"):
        category = "localization_specs"
        relative = PurePosixPath(*parts[1:])
    elif name.startswith("06_Benchmark_Dataset/"):
        category = "benchmark_reference"
        relative = PurePosixPath(*parts[1:])
        if relative.parts and relative.parts[0] == "images":
            return None
    elif name.startswith("07_Reports_and_Templates/"):
        category = "review_templates"
        relative = PurePosixPath(*parts[1:])
    elif name.startswith("08_References/"):
        category = "knowledge_base/references"
        relative = PurePosixPath(*parts[1:])
    elif name.startswith("09_Config/"):
        category = "knowledge_base/config"
        relative = PurePosixPath(*parts[1:])
    elif relative.name in {
        "README.md",
        "PACKAGE_MANIFEST.txt",
        "SYNTHETIC_DATA_NOTICE.md",
    }:
        category = "source_metadata"
    else:
        return None

    return Path(category).joinpath(*relative.parts)

with zipfile.ZipFile(ARCHIVE) as archive:
    imported = []
    excluded = []

    for item in archive.infolist():
        if item.is_dir():
            continue

        target_relative = destination_for(item.filename)

        if target_relative is None:
            excluded.append(item.filename)
            continue

        target = DESTINATION / target_relative

        if not target.resolve().is_relative_to(DESTINATION.resolve()):
            raise RuntimeError(f"Unsafe archive path: {item.filename}")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(item.filename))
        imported.append(target)

print("\nIMPORT COMPLETE")
print(f"Destination: {DESTINATION}")
print(f"Files imported: {len(imported)}")
print(f"Files excluded: {len(excluded)}")

print("\nIMPORTED CATEGORIES:")
for folder in sorted(p.name for p in DESTINATION.iterdir() if p.is_dir()):
    count = sum(1 for p in (DESTINATION / folder).rglob("*") if p.is_file())
    print(f"  {folder}: {count} files")

print("\nEXCLUDED FILES:")
for name in excluded:
    print(f"  {name}")

print("\nImage files imported:",
      sum(1 for p in DESTINATION.rglob("*")
          if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}))

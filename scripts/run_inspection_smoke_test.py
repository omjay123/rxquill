import json
from pathlib import Path

from rxquill.application import RxQuillApplication
from rxquill.core.inspection_plan import InspectionContext


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "generated" / "images"

images = sorted(
    path for path in IMAGE_DIR.glob("*")
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
)

if not images:
    raise FileNotFoundError(
        f"No generated images found in {IMAGE_DIR}"
    )

image_path = images[-1]
print(f"Inspecting image: {image_path}")

app = RxQuillApplication(project_root=ROOT)

context = InspectionContext(
    market="US",
    language="en-US",
    image_family="healthcare_visual",
    visible_text=True,
    text_required=True,
    brand_guided=True,
    clinical_scene=True,
    reference_constrained=True,
    reference_available=True,
    anatomy_present=True,
)

print("\nStarting image inspection...")
report = app.inspect_image(
    image_path=image_path,
    context=context,
)

output_dir = ROOT / "data" / "generated" / "reports"
output_dir.mkdir(parents=True, exist_ok=True)

report_path = output_dir / f"{report.report_id}.json"
report_path.write_text(
    report.model_dump_json(indent=2),
    encoding="utf-8",
)

print("\n--- Inspection summary ---")
print(f"Report ID: {report.report_id}")
print(f"Image: {report.image_path}")
print(f"Market: {report.market}")
print(f"Language: {report.language}")
print(f"Overall status: {report.overall_status.value}")
print(f"Human review required: {report.human_review_required}")
print(f"Selected rules: {len(report.selected_rule_ids)}")
print(f"Findings: {report.summary_counts.total_findings}")
print(f"Passed: {report.summary_counts.passed}")
print(f"Potential issues: {report.summary_counts.potential_issues}")
print(f"Unable to verify: {report.summary_counts.unable_to_verify}")
print(f"Checks succeeded: {report.summary_counts.checks_succeeded}")
print(f"Checks skipped: {report.summary_counts.checks_skipped}")
print(f"Checks failed: {report.summary_counts.checks_failed}")

print("\n--- Agent execution trace ---")
for execution in report.execution_trace:
    print(
        f"{execution.agent}: {execution.status.value}"
        f" | rules={execution.selected_rule_ids}"
        f" | message={execution.message}"
    )

print("\n--- Findings ---")
for finding in report.findings:
    print(
        f"{finding.rule_id} | {finding.status.value}"
        f" | {finding.severity.value if hasattr(finding.severity, 'value') else finding.severity}"
        f" | {finding.title}"
    )
    print(f"  {finding.explanation}")

print(f"\nFull report saved to: {report_path}")

from pathlib import Path
import json
import csv
import hashlib
import io
import uuid

import streamlit as st
from PIL import Image

from rxquill.application import RxQuillApplication
from rxquill.core.inspection_plan import InspectionContext


PROJECT_ROOT = Path(__file__).resolve().parent


UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def save_uploaded_image(uploaded_file):
    """Validate and persist an uploaded image without trusting its filename."""
    image_bytes = uploaded_file.getvalue()

    if not image_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 20 MB upload limit.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image_format = image.format
            image.verify()
    except Exception as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    extensions = {
        "PNG": ".png",
        "JPEG": ".jpg",
        "WEBP": ".webp",
    }

    if image_format not in extensions:
        raise ValueError("Supported formats: PNG, JPG/JPEG and WEBP.")

    digest = hashlib.sha256(image_bytes).hexdigest()

    if st.session_state.get("rxquill_upload_digest") == digest:
        existing = st.session_state.get("rxquill_uploaded_image")
        if existing and Path(existing).is_file():
            return Path(existing)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"upload_{uuid.uuid4().hex}{extensions[image_format]}"
    destination = UPLOAD_DIR / filename
    destination.write_bytes(image_bytes)

    st.session_state["rxquill_upload_digest"] = digest
    st.session_state["rxquill_uploaded_image"] = str(destination)

    return destination



def submit_for_human_review(
    report=None,
    reviewer_name="",
    reviewer_notes="",
    localization_comparison=None,
):
    """Persist inspection and/or localization evidence for human review."""
    comparison = localization_comparison or {}

    candidate_value = (
        getattr(report, "image_path", None)
        if report is not None
        else comparison.get("target_image_path")
    )
    if not candidate_value:
        raise ValueError("A candidate image is required for human review.")

    image_path = Path(candidate_value).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Candidate image not found: {image_path}")

    queue_path = PROJECT_ROOT / "data" / "state" / "human_review_queue.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)

    queue = (
        json.loads(queue_path.read_text(encoding="utf-8"))
        if queue_path.exists()
        else {"items": []}
    )

    if report is not None:
        report_id = str(report.report_id)
    else:
        comparison_json = json.dumps(
            comparison, sort_keys=True, ensure_ascii=False
        )
        report_id = "LOC-" + hashlib.sha256(
            comparison_json.encode("utf-8")
        ).hexdigest()[:16].upper()

    for existing in queue.get("items", []):
        if existing.get("report_id") == report_id:
            return existing, False

    from datetime import datetime, timezone

    record = {
        "review_id": f"RXR-{uuid.uuid4().hex[:12].upper()}",
        "report_id": report_id,
        "asset_id": str(report.asset_id) if report is not None else None,
        "review_status": "PENDING_HUMAN_REVIEW",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "submitted_by": reviewer_name.strip(),
        "reviewer_notes": reviewer_notes.strip(),
        "candidate_image_path": str(image_path),
        "candidate_image_sha256": hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest(),
        "inspection_report": (
            report.model_dump(mode="json") if report is not None else None
        ),
        "localization_comparison": comparison or None,
        "automated_result_is_not_approval": True,
    }

    queue.setdefault("items", []).append(record)
    temporary_path = queue_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(queue, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(queue_path)

    return record, True


@st.cache_resource
def get_application():
    return RxQuillApplication(project_root=PROJECT_ROOT)


def enum_value(value):
    return value.value if hasattr(value, "value") else str(value)


def build_inspection_context(
    market,
    language,
    image_family,
    visible_text,
    options,
):
    return InspectionContext(
        market=market,
        language=language,
        image_family=image_family,
        visible_text=visible_text,
        text_required=options["text_required"],
        essential_text=options["essential_text"],
        brand_guided=options["brand_guided"],
        localized=options["localized"],
        clinical_scene=options["clinical_scene"],
        reference_constrained=options["reference_constrained"],
        reference_available=options["reference_available"],
        anatomy_present=options["anatomy_present"],
        promotional_content=options["promotional_content"],
        before_after=options["before_after"],
        approved_message_present=options["approved_message_present"],
        health_claim=options["health_claim"],
        infographic=options["infographic"],
        uploaded_or_external=options["uploaded_or_external"],
        product_category_known=options["product_category_known"],
        device_category_known=options["device_category_known"],
        purpose_known=options["purpose_known"],
        audience_known=options["audience_known"],
        channel_known=options["channel_known"],
    )


def show_report(report):
    counts = report.summary_counts

    st.subheader("Inspection summary")
    st.write(report.summary)

    status = enum_value(report.overall_status)

    if status == "PASS":
        st.success(f"Overall status: {status}")
    elif status in ("POTENTIAL_ISSUE", "NEEDS_HUMAN_REVIEW"):
        st.warning(f"Overall status: {status}")
    else:
        st.error(f"Overall status: {status}")

    if report.human_review_required:
        st.warning(
            "Human review is required. This automated report is a "
            "pre-review aid and does not provide medical, legal, "
            "clinical or regulatory approval."
        )

    columns = st.columns(5)
    metrics = [
        ("Total findings", counts.total_findings),
        ("Passed", counts.passed),
        ("Potential issues", counts.potential_issues),
        ("Human review", counts.needs_human_review),
        ("Unable to verify", counts.unable_to_verify),
    ]

    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)

    st.divider()
    st.subheader("Findings")

    if not report.findings:
        st.info("No findings were returned.")
    else:
        for index, finding in enumerate(report.findings, start=1):
            title = (
                f"{index}. {finding.title} "
                f"({finding.rule_id}) — "
                f"{enum_value(finding.status)}"
            )

            with st.expander(title):
                st.write(f"**Category:** {finding.category}")
                st.write(f"**Severity:** {enum_value(finding.severity)}")
                st.write(f"**Explanation:** {finding.explanation}")

                if finding.recommended_action:
                    st.write(
                        f"**Recommended action:** "
                        f"{finding.recommended_action}"
                    )

                if finding.requires_human_review:
                    st.warning("This finding requires human review.")

                if finding.evidence:
                    st.markdown("**Evidence**")
                    for evidence in finding.evidence:
                        st.write(evidence.description)

                        if evidence.observed_text:
                            st.caption(
                                f"Observed text: {evidence.observed_text}"
                            )

                        if evidence.confidence is not None:
                            st.caption(
                                f"Confidence: {evidence.confidence:.2f}"
                            )

    st.divider()
    st.subheader("Agent execution trace")

    for execution in report.execution_trace:
        execution_status = enum_value(execution.status)

        with st.expander(
            f"{execution.agent} — {execution_status}"
        ):
            st.write(
                "Selected rules: "
                + (
                    ", ".join(execution.selected_rule_ids)
                    if execution.selected_rule_ids
                    else "None"
                )
            )

            if execution.message:
                st.write(execution.message)

    with st.expander("Inspection metadata"):
        st.write(f"**Report ID:** {report.report_id}")
        st.write(f"**Asset ID:** {report.asset_id}")
        st.write(f"**Market:** {report.market}")
        st.write(f"**Language:** {report.language}")
        st.write(f"**Image path:** {report.image_path}")

        st.write("**Selected rules**")
        st.write(report.selected_rule_ids)

        st.write("**Knowledge references**")
        st.write(report.knowledge_references)

        st.write("**Image understanding output**")
        st.json(report.image_understanding)

        st.write("**Complete report JSON**")
        st.json(report.model_dump(mode="json"))



# ---------------------------------------------------------
# HealthVision AI - unified conversational interface
# ---------------------------------------------------------

st.set_page_config(
    page_title="HealthVision AI | RxQuill",
    page_icon="🩺",
    layout="wide",
)

# st.title("HealthVision AI")
st.caption(
    "HealthVision AI : Healthcare image generation, understanding "
    "and pre-review assurance"
)

# st.info(
#     "Automated findings support qualified human review. "
#     "They do not constitute medical, legal or regulatory approval."
# )

try:
    application = get_application()
except Exception as exc:
    st.error("Could not initialize the RxQuill application.")
    st.exception(exc)
    st.stop()

if "rxquill_session_id" not in st.session_state:
    st.session_state["rxquill_session_id"] = uuid.uuid4().hex

chat_history = st.session_state.setdefault(
    "rxquill_image_chat_history", []
)

market_config = application.market_selector.market_config
markets = market_config.get("markets", {})

# Keep the UI focused: use conservative defaults for contextual QA.
DEFAULT_MARKET = "IN" if "IN" in markets else next(iter(markets), "US")
default_market_settings = markets.get(DEFAULT_MARKET, {})
DEFAULT_LANGUAGE = default_market_settings.get("default_language")

DEFAULT_INSPECTION_OPTIONS = {
    "text_required": False,
    "essential_text": False,
    "brand_guided": False,
    "localized": False,
    "clinical_scene": False,
    "reference_constrained": False,
    "reference_available": False,
    "anatomy_present": False,
    "promotional_content": False,
    "before_after": False,
    "approved_message_present": False,
    "health_claim": False,
    "infographic": False,
    "uploaded_or_external": False,
    "product_category_known": False,
    "device_category_known": False,
    "purpose_known": False,
    "audience_known": False,
    "channel_known": False,
}


def _is_generation_request(message):
    """Detect natural-language requests to create a new image."""
    text = str(message or "").casefold().strip()

    if not text:
        return False

    negative_prefixes = (
        "don't generate",
        "do not generate",
        "never generate",
        "don't create",
        "do not create",
        "never create",
    )
    if text.startswith(negative_prefixes):
        return False

    words = set(text.replace(",", " ").replace(".", " ").split())

    generation_verbs = {"generate", "create", "make", "draw", "design"}
    image_terms = {
        "image", "images", "picture", "pictures", "visual", "visuals"
    }

    return bool(words & generation_verbs) and bool(words & image_terms)


def _is_localization_request(message):
    text = message.casefold()
    return any(
        phrase in text
        for phrase in (
            "localize",
            "localise",
            "localization",
            "localisation",
            "translate this image",
            "adapt this image for",
            "adapt the image for",
        )
    )


def _is_image_question(message):
    text = message.casefold()
    phrases = (
        "this image",
        "the image",
        "uploaded image",
        "generated image",
        "in this picture",
        "in the picture",
        "what do you see",
        "describe this",
        "analyze this image",
        "analyse this image",
        "inspect this image",
        "look at this",
        "explain this image",
        "what is shown",
        "what does this show",
    )
    return any(phrase in text for phrase in phrases)


def _active_image():
    value = st.session_state.get("rxquill_active_image_path")
    if value and Path(value).is_file():
        return str(Path(value).expanduser().resolve())
    return None


def _ask_localization_question(message):
    chat_history.append({
        "role": "assistant",
        "content": message,
    })



def _generate_image_qa_dataset(image_path):
    """Generate and persist image-grounded questions and answers."""
    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")

    system_prompt = """
You are the visual question-answer dataset generator for HealthVision AI.

Inspect the supplied image directly. Generate 6 useful questions and answers
about facts that are visibly supported by this image.

Return exactly one JSON object:
{
  "items": [
    {
      "question": "A clear question about visible image content",
      "answer": "A concise answer supported by the image",
      "evidence": "What visible detail supports the answer",
      "uncertainty": ""
    }
  ]
}

Rules:
- Every question must be answerable from this image alone.
- Cover different visible aspects: people, objects, actions, setting,
  visible text, and composition where applicable.
- Do not invent details absent from the image.
- Do not infer diagnosis, identity, occupation, treatment efficacy,
  regulatory compliance, or hidden clinical facts.
- If text is unreadable or absent, say so.
- Do not use the original generation prompt as evidence.
- Do not repeat the same question in different wording.
- Return 6 items when possible. Never fabricate an answer to reach 6.
"""

    user_prompt = """
Create an image-specific visual question-and-answer dataset.
Inspect the attached image and return the JSON object only.
"""

    response = application.vlm_client.analyze(
        image_path=str(image),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        json_mode=True,
    )
    parsed = application.vlm_client.parse_json(response)

    items = parsed.get("items") if isinstance(parsed, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("The VLM returned no valid question-and-answer items.")

    image_digest = hashlib.sha256(image.read_bytes()).hexdigest()
    image_id = image_digest[:16]

    rows = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue

        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        uncertainty = str(item.get("uncertainty") or "").strip()

        if not question or not answer:
            continue

        rows.append({
            "image_id": image_id,
            "question_id": f"{image_id}-Q{index:02d}",
            "question": question,
            "answer": answer,
            "visual_evidence": evidence,
            "uncertainty": uncertainty,
        })

    if not rows:
        raise ValueError("The VLM response contained no usable QA records.")

    output_dir = PROJECT_ROOT / "data" / "generated" / "chat_qa"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{image.stem}_{image_id}_qa.csv"
    fieldnames = [
        "image_id",
        "question_id",
        "question",
        "answer",
        "visual_evidence",
        "uncertainty",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "image_id": image_id,
        "image_path": str(image),
        "csv_path": str(csv_path),
        "rows": rows,
        "model": application.vlm_client.model,
    }


def _run_image_qa(image_path):
    image_key = hashlib.sha256(
        str(Path(image_path).resolve()).encode("utf-8")
    ).hexdigest()[:16]

    options = dict(DEFAULT_INSPECTION_OPTIONS)
    options["uploaded_or_external"] = True

    context = build_inspection_context(
        market=DEFAULT_MARKET,
        language=DEFAULT_LANGUAGE,
        image_family=None,
        visible_text=None,
        options=options,
    )

    with st.spinner("Running pre-review image QA with Qwen3-VL..."):
        result = application.supervisor.invoke(
            {
                "task": "inspect",
                "image_path": image_path,
                "context": context,
            },
            thread_id=(
                f"{st.session_state['rxquill_session_id']}:"
                f"inspect:{image_key}"
            ),
        )

    report = result["report"]
    reports = st.session_state.setdefault(
        "rxquill_reports_by_image", {}
    )
    reports[str(Path(image_path).resolve())] = report
    st.session_state["rxquill_active_image_path"] = str(
        Path(image_path).resolve()
    )
    st.success("Pre-review QA completed. Human review is still required.")


def _start_localization(image_path):
    st.session_state["rxquill_pending_localization"] = {
        "source_image_path": str(Path(image_path).resolve()),
        "stage": "market_language",
        "target_market": None,
        "target_language": None,
    }
    _ask_localization_question(
        "Let's localize this image. Which target market and language "
        "should I use? For example: India, Hindi; Germany, German; "
        "or United States, English."
    )


def _parse_market_language(message):
    text = message.casefold()
    market_code = None

    aliases = {
        "US": ("us", "usa", "united states", "america"),
        "DE": ("de", "germany", "deutschland"),
        "IN": ("in", "india", "bharat"),
    }

    for code in markets:
        candidates = aliases.get(code, (code.casefold(),))
        if any(
            phrase in text
            for phrase in candidates
        ):
            market_code = code
            break

    if market_code is None:
        for code in markets:
            if code.casefold() in text.split():
                market_code = code
                break

    if market_code is None:
        return None, None

    languages = markets[market_code].get("languages", [])
    language = None

    for candidate in languages:
        if candidate.casefold() in text:
            language = candidate
            break

    if language is None:
        language = markets[market_code].get("default_language")

    return market_code, language


def _complete_localization(source_path, market_code, language, target_copy):
    target_copy = str(target_copy or "").strip()
    has_approved_copy = bool(target_copy)

    locked_invariants = [
        "Anatomy and orientation must remain unchanged.",
        "Medical device construction must remain unchanged.",
        "Clinical facts and intended message must remain unchanged.",
        "Key objects and scene relationships must remain unchanged.",
        "Approved brand identity must remain unchanged.",
    ]

    edit_prompt = f"""
TASK: Adapt the supplied healthcare image for the target market.

TARGET MARKET: {market_code}
TARGET LANGUAGE / LOCALE: {language}

APPROVED TARGET COPY:
{target_copy if has_approved_copy else "NO APPROVED COPY — THE SOURCE IMAGE HAS NO TEXT."}

LOCALIZATION INSTRUCTIONS:
- Adapt the visual presentation appropriately for the target market.
- Preserve the meaning and intended communication of the original.
- Do not invent claims, warnings, numbers, labels or medical text.
- Do not introduce unsupported clinical information.
{("- Replace visible source-language copy with the exact approved target copy. Adapt text placement and line breaks only as needed." if has_approved_copy else "- Keep the image completely free of visible text, captions, labels, signage and watermarks. Do not add any text.")}

LOCKED MEDICAL AND VISUAL INVARIANTS:
{chr(10).join("- " + item for item in locked_invariants)}

PRESERVATION REQUIREMENTS:
- Preserve anatomy, orientation, people, objects and scene relationships.
- Preserve medical device construction and visible clinical details.
- Preserve brand identity, composition, colors and visual hierarchy.
- Do not add, remove, distort or reinterpret medical objects.
- Do not change clinical facts or the intended message.

This is a localization candidate, not an approved final asset.
"""

    localization_key = hashlib.sha256(
        (
            source_path + "|" + market_code + "|" + language
            + "|" + target_copy.strip()
        ).encode("utf-8")
    ).hexdigest()[:16]

    payload = {
        "task": "localize",
        "source_image_path": source_path,
        "target_image_path": "",
        "target_market": market_code,
        "target_language": language,
        "source_copy": None,
        "target_copy": target_copy.strip(),
        "locked_invariants": locked_invariants,
        "edit_prompt": edit_prompt,
    }

    with st.spinner("Generating the localized image candidate..."):
        result = application.supervisor.invoke(
            payload,
            thread_id=(
                f"{st.session_state['rxquill_session_id']}:"
                f"localize:{localization_key}"
            ),
        )

    candidate_path = result.get("target_image_path")
    if not candidate_path or not Path(candidate_path).is_file():
        raise RuntimeError(
            "Localization completed without a valid candidate image."
        )

    st.session_state["rxquill_localization_candidate_path"] = (
        str(Path(candidate_path).resolve())
    )

    localization_comparison = result.get("localization_comparison")
    if localization_comparison:
        st.session_state.setdefault(
            "rxquill_localization_comparisons_by_image", {}
        )[str(Path(candidate_path).resolve())] = localization_comparison

    localized_generation = result.get("localized_generation")
    if localized_generation:
        st.session_state["rxquill_localized_generation"] = (
            localized_generation
        )

    chat_history.append({
        "role": "assistant",
        "content": (
            f"Localized candidate generated for {market_code} "
            f"({language}). "
            f"{'Approved copy was applied.' if has_approved_copy else 'Visual-only localization was used; no text was added.'} "
            "It has not been QA-checked or approved."
        ),
        "image_path": str(Path(candidate_path).resolve()),
        "localization_comparison": localization_comparison,
        "model": "FLUX.2 Klein",
    })

    st.session_state["rxquill_active_image_path"] = str(
        Path(candidate_path).resolve()
    )
    st.session_state.pop("rxquill_pending_localization", None)


# ---------------------------------------------------------
# Render conversation and image-specific actions
# ---------------------------------------------------------

for index, message in enumerate(chat_history):
    role = message.get("role", "assistant")

    with st.chat_message(role):
        if message.get("content"):
            st.write(message["content"])

        comparison = message.get("localization_comparison")
        if comparison:
            with st.expander("Localization comparison report", expanded=True):
                st.write(f"**Status:** {comparison.get('status', 'UNABLE_TO_VERIFY')}")
                st.write(comparison.get("summary", "No summary returned."))

                st.write("**Translation assessment**")
                st.write(comparison.get("translation_assessment", "Not available."))

                st.write("**Medical and visual invariant assessment**")
                st.write(comparison.get("invariant_assessment", "Not available."))

                findings = comparison.get("findings") or []
                if findings:
                    st.write("**Findings**")
                    for finding in findings:
                        st.markdown(
                            f"- **{finding.get('severity', 'Unspecified')} — "
                            f"{finding.get('title', finding.get('rule_id', 'Finding'))}:** "
                            f"{finding.get('explanation', '')}"
                        )
                        if finding.get("recommended_action"):
                            st.caption(
                                f"Recommended action: {finding['recommended_action']}"
                            )

                if comparison.get("evidence"):
                    st.write("**Evidence**")
                    for item in comparison["evidence"]:
                        st.write(f"• {item}")

                if comparison.get("limitations"):
                    st.write("**Limitations**")
                    for item in comparison["limitations"]:
                        st.write(f"• {item}")

                st.warning(
                    "Automated comparison only. Human medical, legal and "
                    "regulatory review is still required."
                )

        if message.get("analysis"):
            analysis = message["analysis"]
            st.write(analysis.get("answer", "No answer returned."))

            if analysis.get("status"):
                st.caption(f"Assessment: {analysis['status']}")

            if analysis.get("evidence"):
                with st.expander("Visual evidence"):
                    for item in analysis["evidence"]:
                        st.write(f"• {item}")

            if analysis.get("uncertainties"):
                with st.expander("Uncertainties"):
                    for item in analysis["uncertainties"]:
                        st.write(f"• {item}")

            if analysis.get("requires_human_review"):
                st.warning("This answer requires human verification.")

            st.caption(f"Model: {message.get('model', 'Qwen3-VL')}")

        image_value = message.get("image_path")
        if image_value:
            image_path = Path(image_value)
            if image_path.is_file():
                st.image(
                    str(image_path),
                    caption="Image candidate",
                    use_container_width=True,
                )

                qa_dataset = message.get("image_qa_dataset")
                qa_error = message.get("image_qa_error")

                if qa_dataset:
                    with st.expander(
                        f"Generated Image QA Dataset ({len(qa_dataset['rows'])} questions)",
                        expanded=False,
                    ):
                        st.caption(
                            "Questions and answers generated by Qwen3-VL "
                            "from the visible image content. These are not "
                            "regulatory or clinical approval findings."
                        )
                        st.dataframe(
                            qa_dataset["rows"],
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption(
                            f"Model: {qa_dataset['model']} | "
                            f"Image ID: {qa_dataset['image_id']}"
                        )
                        st.download_button(
                            "Download QA CSV",
                            data=Path(qa_dataset["csv_path"]).read_bytes(),
                            file_name=Path(qa_dataset["csv_path"]).name,
                            mime="text/csv",
                            key=f"download_image_qa_{index}_{qa_dataset['image_id']}",
                        )
                elif qa_error:
                    with st.expander(
                        "Generated Image QA Dataset — generation issue",
                        expanded=False,
                    ):
                        st.warning(qa_error)

                image_string = str(image_path.resolve())
                action_col1, action_col2 = st.columns(2)

                with action_col1:
                    if st.button(
                        "Run QA",
                        key=f"rxquill_qa_{index}_{hashlib.md5(image_string.encode()).hexdigest()[:8]}",
                        use_container_width=True,
                    ):
                        try:
                            _run_image_qa(image_string)
                        except Exception as exc:
                            st.error("Image QA could not be completed.")
                            st.exception(exc)

                with action_col2:
                    if st.button(
                        "Localize",
                        key=f"rxquill_localize_{index}_{hashlib.md5(image_string.encode()).hexdigest()[:8]}",
                        use_container_width=True,
                    ):
                        _start_localization(image_string)
                        st.rerun()


# ---------------------------------------------------------
# Contextual localization conversation
# ---------------------------------------------------------

pending_localization = st.session_state.get(
    "rxquill_pending_localization"
)

if pending_localization:
    st.caption(
        "Localization is in progress. Follow the questions in the chat "
        "to provide the target market, language and approved copy."
    )


# ---------------------------------------------------------
# Single chat composer with integrated image upload
# ---------------------------------------------------------

chat_value = st.chat_input(
    "Message HealthVision AI or upload an image...",
    key="rxquill_unified_chat_input",
    accept_file=True,
    file_type=["png", "jpg", "jpeg", "webp"],
    max_upload_size=20,
)

if chat_value is not None:
    user_message = (
        chat_value.text.strip()
        if hasattr(chat_value, "text")
        else str(chat_value).strip()
    )

    uploaded_files = (
        list(chat_value.files)
        if hasattr(chat_value, "files")
        else []
    )

    attached_image_path = None

    if uploaded_files:
        try:
            attached_image_path = str(
                save_uploaded_image(uploaded_files[0]).resolve()
            )
            st.session_state["rxquill_active_image_path"] = (
                attached_image_path
            )
        except Exception as exc:
            st.error(f"Image upload failed: {exc}")
            st.stop()

    current_image = attached_image_path or _active_image()

    if not user_message and attached_image_path:
        chat_history.append({
            "role": "user",
            "content": "Uploaded an image.",
            "image_path": attached_image_path,
        })
        st.rerun()

    if user_message:
        user_entry = {
            "role": "user",
            "content": user_message,
            "image_path": current_image,
        }
        chat_history.append(user_entry)

        try:
            # A pending localization flow takes priority over normal routing.
            pending = st.session_state.get(
                "rxquill_pending_localization"
            )

            if pending:
                if pending["stage"] == "market_language":
                    market_code, language = _parse_market_language(
                        user_message
                    )

                    if not market_code or not language:
                        _ask_localization_question(
                            "I couldn't identify both the target market "
                            "and language. Please reply with a format such "
                            "as 'India, Hindi' or 'Germany, German'."
                        )
                    else:
                        pending["target_market"] = market_code
                        pending["target_language"] = language
                        pending["stage"] = "approved_copy"

                        _ask_localization_question(
                            f"Target: {market_code}, {language}. "
                            "Does the source image contain text? If yes, "
                            "paste the exact approved target-language copy. "
                            "If it has no text, reply: NO TEXT. I will not "
                            "invent or translate medical claims."
                        )

                elif pending["stage"] == "approved_copy":
                    no_text_answers = {
                        "no text",
                        "no visible text",
                        "no text in the image",
                        "visual only",
                        "visual-only",
                    }
                    approved_copy = (
                        ""
                        if user_message.casefold().strip() in no_text_answers
                        else user_message
                    )
                    _complete_localization(
                        source_path=pending["source_image_path"],
                        market_code=pending["target_market"],
                        language=pending["target_language"],
                        target_copy=approved_copy,
                    )

            elif _is_localization_request(user_message):
                if not current_image:
                    _ask_localization_question(
                        "Please attach an image or generate one first. "
                        "Then I can prepare a localized candidate."
                    )
                else:
                    _start_localization(current_image)

            elif _is_generation_request(user_message):
                with st.spinner(
                    "Generating your image with FLUX.2 Klein..."
                ):
                    generation_result = application.supervisor.invoke(
                        {
                            "task": "generate",
                            "prompt": user_message,
                            "width": 1024,
                            "height": 1024,
                            "seed": None,
                        },
                        thread_id=(
                            f"{st.session_state['rxquill_session_id']}:"
                            f"generation:{uuid.uuid4().hex}"
                        ),
                    )

                generation = generation_result["generation"]
                generated_path = Path(
                    generation["image_path"]
                ).expanduser().resolve()

                if not generated_path.is_file():
                    raise FileNotFoundError(
                        f"Generated image not found: {generated_path}"
                    )

                st.session_state["rxquill_generation"] = generation
                st.session_state["rxquill_active_image_path"] = (
                    str(generated_path)
                )

                user_entry["image_path"] = str(generated_path)

                image_qa_dataset = None
                image_qa_error = None

                try:
                    with st.spinner(
                        "Qwen3-VL is creating image-specific questions and answers..."
                    ):
                        image_qa_dataset = _generate_image_qa_dataset(
                            generated_path
                        )
                except Exception as exc:
                    image_qa_error = str(exc)

                chat_history.append({
                    "role": "assistant",
                    "content": (
                        "Image generated successfully. "
                        + (
                            f"Automatically created {len(image_qa_dataset['rows'])} "
                            "image-grounded question-and-answer records."
                            if image_qa_dataset
                            else "Automatic image Q&A dataset generation could not be completed."
                        )
                    ),
                    "image_path": str(generated_path),
                    "image_qa_dataset": image_qa_dataset,
                    "image_qa_error": image_qa_error,
                    "model": "FLUX.2 Klein",
                })

            elif current_image and (
                attached_image_path or _is_image_question(user_message)
            ):
                image_key = hashlib.sha256(
                    current_image.encode("utf-8")
                ).hexdigest()[:16]

                thread_ids = st.session_state.setdefault(
                    "rxquill_chat_thread_ids", {}
                )
                if image_key not in thread_ids:
                    thread_ids[image_key] = (
                        f"{st.session_state['rxquill_session_id']}:"
                        f"chat:{image_key}:{uuid.uuid4().hex}"
                    )

                conversation_context = []
                for item in chat_history[:-1]:
                    if item.get("image_path") != current_image:
                        continue

                    content = (
                        item.get("analysis", {}).get("answer")
                        or item.get("content", "")
                    )
                    if content:
                        conversation_context.append({
                            "role": item["role"],
                            "content": content,
                        })

                with st.spinner(
                    "Qwen3-VL is examining the image..."
                ):
                    result = application.supervisor.invoke(
                        {
                            "task": "chat",
                            "image_path": current_image,
                            "question": user_message,
                            "conversation": conversation_context,
                        },
                        thread_id=thread_ids[image_key],
                    )

                chat_result = result["chat_result"]
                chat_history.append({
                    "role": "assistant",
                    "analysis": chat_result["analysis"],
                    "model": chat_result.get("model", "Qwen3-VL"),
                    "image_path": current_image,
                })

            else:
                # Ordinary conversation: no image generation or QA.
                conversation_context = []
                for item in chat_history[:-1]:
                    content = (
                        item.get("analysis", {}).get("answer")
                        or item.get("content", "")
                    )
                    if content:
                        conversation_context.append({
                            "role": item["role"],
                            "content": content,
                        })

                with st.spinner("HealthVision AI is responding..."):
                    result = application.supervisor.invoke(
                        {
                            "task": "conversation",
                            "question": user_message,
                            "conversation": conversation_context,
                        },
                        thread_id=(
                            f"{st.session_state['rxquill_session_id']}:"
                            f"conversation"
                        ),
                    )

                chat_result = result["chat_result"]
                chat_history.append({
                    "role": "assistant",
                    "content": chat_result.get(
                        "answer",
                        "I couldn't generate a response.",
                    ),
                    "model": chat_result.get("model", "Qwen3-VL"),
                })

            st.rerun()

        except Exception as exc:
            if chat_history and chat_history[-1] is user_entry:
                chat_history.pop()

            st.error("The requested action could not be completed.")
            st.exception(exc)


# ---------------------------------------------------------
# QA report and human-review handoff
# ---------------------------------------------------------

active_report_path = _active_image()
reports_by_image = st.session_state.get(
    "rxquill_reports_by_image", {}
)
report = (
    reports_by_image.get(active_report_path)
    if active_report_path
    else None
)

if report is not None:
    st.divider()
    st.header("Pre-review QA report")
    show_report(report)

    st.divider()
    st.subheader("Human review handoff")

    st.warning(
        "This is an automated pre-review report, not approval. "
        "A qualified medical, legal or regulatory reviewer must "
        "assess the candidate before external use."
    )

    reviewer_name = st.text_input(
        "Reviewer / submitter name",
        key="rxquill_review_submitter",
        placeholder="Enter your name",
    )
    reviewer_notes = st.text_area(
        "Handoff notes (optional)",
        key="rxquill_review_notes",
        placeholder="Add context for the human reviewer...",
    )

    if st.button(
        "Send for Human Review",
        type="primary",
        disabled=not bool(reviewer_name.strip()),
        use_container_width=True,
        key="rxquill_send_human_review",
    ):
        try:
            localization_comparison = st.session_state.get(
                "rxquill_localization_comparisons_by_image", {}
            ).get(active_report_path)

            queued_item, was_created = submit_for_human_review(
                report=report,
                reviewer_name=reviewer_name,
                reviewer_notes=reviewer_notes,
                localization_comparison=localization_comparison,
            )
            st.session_state["rxquill_last_review_submission"] = (
                queued_item
            )

            if was_created:
                st.success("Submitted to the local human-review queue.")
            else:
                st.info("This report is already in the human-review queue.")

        except Exception as exc:
            st.error("Could not submit this item for human review.")
            st.exception(exc)

    last_submission = st.session_state.get(
        "rxquill_last_review_submission"
    )
    if (
        last_submission
        and last_submission.get("report_id") == str(report.report_id)
    ):
        st.info(
            f"Review ID: {last_submission['review_id']} · "
            f"Status: {last_submission['review_status']}"
        )
        st.caption(
            "This is a local handoff record. A qualified reviewer "
            "must complete the review process."
        )


# ---------------------------------------------------------
# Localization comparison human-review handoff
# ---------------------------------------------------------

localization_path = st.session_state.get(
    "rxquill_localization_candidate_path"
)
localization_reports = st.session_state.get(
    "rxquill_localization_comparisons_by_image", {}
)
localization_report = (
    localization_reports.get(str(Path(localization_path).resolve()))
    if localization_path
    else None
)

if localization_report and report is None:
    st.divider()
    st.header("Localization human-review handoff")
    st.warning(
        "This comparison is an automated pre-review assessment, not approval. "
        "A qualified medical, legal or regulatory reviewer must assess the "
        "localized candidate before external use."
    )

    localization_reviewer = st.text_input(
        "Reviewer / submitter name",
        key="rxquill_localization_reviewer",
        placeholder="Enter your name",
    )
    localization_notes = st.text_area(
        "Localization handoff notes (optional)",
        key="rxquill_localization_notes",
        placeholder="Add context for the human reviewer...",
    )

    if st.button(
        "Send Localization for Human Review",
        type="primary",
        disabled=not bool(localization_reviewer.strip()),
        use_container_width=True,
        key="rxquill_send_localization_review",
    ):
        try:
            queued_item, was_created = submit_for_human_review(
                reviewer_name=localization_reviewer,
                reviewer_notes=localization_notes,
                localization_comparison=localization_report,
            )
            st.session_state["rxquill_last_localization_review"] = queued_item

            if was_created:
                st.success("Localization submitted to the local human-review queue.")
            else:
                st.info("This localization comparison is already in the review queue.")

        except Exception as exc:
            st.error("Could not submit localization for human review.")
            st.exception(exc)

    last_localization_submission = st.session_state.get(
        "rxquill_last_localization_review"
    )
    if last_localization_submission:
        st.info(
            f"Review ID: {last_localization_submission['review_id']} · "
            f"Status: {last_localization_submission['review_status']}"
        )
        st.caption(
            "This is a local handoff record, not an external submission. "
            "A qualified reviewer must complete the review."
        )

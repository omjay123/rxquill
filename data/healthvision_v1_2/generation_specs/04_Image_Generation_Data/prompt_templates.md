# Prompt Templates
## Image generation
Create one respectful, clear, non-sensational healthcare image from this specification. Treat the scene spec as authoritative. Do not add claims, diagnosis, outcome, brand marks, labels or patient identifiers unless explicitly listed. Preserve required objects, counts, relations and invariants.
- Purpose: {purpose}; audience: {audience}; market/language: {market}/{language}
- Family: {image_family}; objects: {objects}; relations: {relations}
- Visible text: {approved_text_or_none}; references: {reference_constraints}
- Invariants: {invariants}; prohibited: {prohibited_elements}

## Controlled defect
Keep the baseline scene identical and introduce exactly one defect: {defect}. Record its region. Do not alter unrelated objects, framing or lighting.

## Localization
Adapt {source_image_id} to {target_market}/{target_language}. Change only {approved_changes}. Preserve {locked_invariants}. Do not stereotype or infer demographics. Return translation table, invariant diff and change log.

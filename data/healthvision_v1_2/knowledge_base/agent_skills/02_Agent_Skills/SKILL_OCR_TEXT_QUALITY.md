# OCR and Text Quality

## Procedure
Detect text regions and confidence. Check spelling, grammar, punctuation, language, missing/duplicate text, clipping, overlap, contrast, numerals, units and locale. Low confidence means Unable to verify.

## Output
Structured JSON: status, summary, findings[], evidence[], limitations[], requires_human_review. Never fabricate evidence or sources.

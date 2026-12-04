# Reference-Constrained Medical Visual Verification

## Procedure
Compare visible parts, orientation, counts and relations only with supplied trusted references. Do not diagnose. If reference is absent, unclear or cropped, return Unable to verify and request qualified review.

## Output
Structured JSON: status, summary, findings[], evidence[], limitations[], requires_human_review. Never fabricate evidence or sources.

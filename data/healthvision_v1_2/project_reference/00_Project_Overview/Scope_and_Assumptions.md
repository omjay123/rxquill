# Scope and assumptions

| Market | Code | Languages | Locale notes |
|---|---|---|---|
| United States | US | English (en-US) | US spelling and date conventions; validate units |
| Germany | DE | German (de-DE), English | German preferred for local audiences; decimal comma; DD.MM.YYYY |
| India | IN | English (en-IN), Hindi (hi-IN) | Language selected by brief; validate Hindi script rendering |

## Image families
- **Family B — Healthcare scene understanding:** objects, people, attributes, counts, spatial relationships, visible text and scene context.
- **Family C — Reference-constrained visual verification:** compare depicted objects or scene attributes to supplied synthetic reference specifications and detect controlled deviations.

## Localization contract
May adapt only when explicitly requested: visible text, layout, audience context, setting, symbols and non-medical contextual details. Must preserve medical meaning, anatomy, medical-device construction, clinical facts, intended message, claim qualifiers, core objects and approved brand identity. Images without text may still be localized contextually if the brief requests it.

## Assumptions
- Every image is a candidate requiring checks.
- Localized output is a new candidate and must be rechecked.
- A VLM cannot prove clinical correctness from pixels alone; it can compare with supplied references and report uncertainty.
- For arbitrary uploaded images, ground truth requires a supplied reference, human annotation or trusted metadata.

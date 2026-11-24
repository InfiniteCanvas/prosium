# prosium

Pretraining experiments for a small prose-specialised LM.

Target: roleplay/creative prose, <1B params, on a single DGX Spark (GB10).
Constraints that shape the design:
  - No fixed token dictionary (users invent names that cannot be in it).
  - Byte-level substrate so unseen strings are representable.
  - Looped (weight-shared) layers: hardware is decode-bandwidth-bound, not compute-bound.

Status: **design / literature phase.** No model code yet.
See docs/ for the design notes and open questions.

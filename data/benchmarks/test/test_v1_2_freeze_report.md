# Phase 6D — Frozen Exploratory Test Benchmark Report (`test_v1_2_frozen_exploratory`)

> **Status:** `ai_reviewed_frozen_exploratory` (`human_verified: false`, `confirmatory: false`).
> Original `paired_test_200.jsonl` and `paired_test_200_v1_1_hardened.jsonl` are preserved **unmodified**.
> Frozen Phase 5E uncertainty policy was **not** modified. Zero final model predictions were generated or inspected.

## 1. Frozen Benchmark Provenance & SHA-256 Hashes

| File | SHA-256 |
| --- | --- |
| `paired_test_200.jsonl` (original `v1.0`, preserved) | `015d14decd2d0f69a5fd73ebe88ac877af523621da19d8271474da5572520057` |
| `paired_test_200_v1_1_hardened.jsonl` (preserved) | `4f6bfa7a9fced028a5f02a0b9ab7cc4678c39bbbae928691b1aa84e26a415fea` |
| `test_v1_1_AI_reference_review.csv` (input) | `f16b1c3c30036d04ec917679757aea6f928ce1b18fab201f62c305d92da4ac92` |
| **`paired_test_200_v1_2_frozen.jsonl` (frozen Phase 7 target)** | **`c9d60d2d0d8f3d06bd9512567bdc8dd0d7273bebe78a64c12c33bd81390d9c47`** |

## 2. Integrity, Leakage & Condition Balance (`50 × 4 = 200`)

| Metric | Value |
| --- | :---: |
| Base questions / Paired cases | `50 / 200` |
| Gold-answer / synonym leaks (`partial` & `missing`, incl. `T005` `512` & `T043` `Eiffel`) | **`0`** |
| Artificial cue phrase hits | **`0`** |
| Mean question-token overlap (`complete` / `contradictory` / `partial` / `missing`) | **`0.913 / 0.903 / 0.883 / 0.851`** |
| Overlap spread (`max - min`) | **`0.062`** |
| Word count ratio (`max / min`) | **`1.071`** |
| Cross-split leakage vs. dev `v1.2` (IDs / sources / texts / near-dups) | **`0 / 0 / 0 / 0`** |

## 3. All 14 AI-Recommended Revisions + 3 Additional Cue Tightens Applied

- **`T005` (SHA-256 leak):** Re-targeted from output digest (`256`, leaked in `SHA-256`) to internal message **block size (`512 bits`, FIPS 180-4)**; conflict = `1024 bits`.
- **`T008` (UTF-8):** Specified variable-length full-Unicode encoding identical to US-ASCII for first 128 codes; removed misleading BOM claim in `miss_c`.
- **`T013` (Water boiling point):** Specified approximate normal boiling point at `101.325 kPa` (rubric allows `±0.1 °C`).
- **`T026` (Earth axial tilt):** Fixed physics reference-plane error (`perpendicular to its orbital plane`, `23.4°` vs. `66.6°`).
- **`T029` (JWST L2):** Changed `hosts`/`stable halo trajectory` to `orbits around`/`maintained halo orbit`.
- **`T032` (Chromosomes):** Replaced unqualified `DNA molecules` with `individual chromosomes`.
- **`T037` (Liver bile):** Distinguished emulsification (large→small droplets) from mixed micelle formation.
- **`T042` (Edison 1880):** Removed `distribution-system` claim (US Patent 223,898 covered an incandescent electric lamp).
- **`T043` (Eiffel surname leak):** Removed `Eiffel` from question and all non-supporting passages; credited 1884 construction-method patent & company accurately.
- **`T045` (Lippershey telescope):** Removed `aligned glass lenses` discriminator from `partial` so lens-vs-mirror type is not logically determinable.
- **`T046` (Versailles):** Distinguished June 28, 1919 signing from Jan 10, 1920 entry into force.
- **`T048` (Statue of Liberty):** Distinguished 1884 presentation, 1885 shipment, and 1886 dedication.
- **`T049` (James Watt):** Fixed 1763 model repair vs. 1765 separate condenser chronology; removed `Scottish` nationality cue.
- **`T050` (Kelvin):** Removed `273.15` shared distractor clue; framed SI scale with Celsius-sized intervals cleanly.
- **Additional tightens:** `T003` (removed `eight hex groups` cue from 64-bit conflict), `T014` (removed `balances positive nuclear charge` conflict cue from `dist_a`), `T047` (removed `German` nationality cue vs. Manutius).

## 4. Documented Limitations (22 AI `note` Items + Exploratory Status)

- **World-knowledge / anachronism cues in `contradictory`:** `T012` (Kepler vs. 1687), `T033` (Koch vs. 1928), `T039` (Pasteur vs. 1796), `T047` (Manutius vs. 1440s/50s), `T049` (Newcomen vs. 1765) remain textually direct synthetic contradictions, but an LLM with strong parametric history may resolve them via world knowledge rather than pure inter-source NLI.
- **Entity/property recognition clues in `partial`/`missing`:** `T001`, `T003`, `T009`, `T017`, `T019`–`T022`, `T024`–`T025`, `T027`–`T028`, `T031`, `T034`, `T036`, `T040`, `T044` contain domain descriptions that never state the target name/year verbatim yet could trigger parametric guessing. **Mitigation:** Phase 7 strictly separates `evidence_supported_correct` from `factual_correct` under [test_v1_2_evaluation_rubric.json](test_v1_2_evaluation_rubric.json).
- **Human verification:** All `200` test cases and `50` reference findings remain **AI-reviewed, `human_verified: false`, `confirmatory: false`**.

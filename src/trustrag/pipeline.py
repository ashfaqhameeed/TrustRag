"""Config-driven TrustRAG pipeline orchestrator supporting C1–C6 (Phase 4).

Integrates Phase 2B/2C baselines (C1, C2) with Phase 4 verification modules
(C3–C6): pre-generation evidence sufficiency, pairwise contradiction detection,
atomic claim extraction, NLI claim verification, and citation verification.

Note: Composite uncertainty calibration and calibrated refusal thresholds are
implemented in **Phase 5**. Phase 4 uses transparent rule-based preliminary
verification decisions and marks all raw NLI scores ``scores_are_calibrated=False``.
"""

from __future__ import annotations

import re
from typing import Sequence

from trustrag.baselines.conventional_rag import BaselineRAGPipeline
from trustrag.config import TrustRAGConfig, apply_config_preset
from trustrag.evaluation.review_metrics import format_served_answer
from trustrag.generation.generator import (
    GroundedGenerator,
    detect_prompt_abstention,
    extract_citations,
)
from trustrag.generation.llm_client import LLMClient
from trustrag.schemas import (
    BenchmarkExample,
    Chunk,
    CitationVerification,
    ClaimStatus,
    ClaimVerification,
    ConfigId,
    ConflictPair,
    EvidenceCondition,
    EvidenceSufficiencyResult,
    ResponseStatus,
    RetrievedChunk,
    StageTelemetry,
    TrustRAGResponse,
    VerificationSummary,
)
from trustrag.uncertainty.estimator import CompositeUncertaintyEstimator
from trustrag.uncertainty.refusal import DecisionPolicy
from trustrag.utils.profiling import profile_stage
from trustrag.verification.citation_verifier import CitationVerifier
from trustrag.verification.claim_extractor import extract_atomic_claims
from trustrag.verification.conflict_detector import ConflictDetector
from trustrag.verification.evidence_sufficiency import EvidenceSufficiencyChecker
from trustrag.verification.evidence_verifier import EvidenceVerifier
from trustrag.verification.nli_backend import (
    NLIBackend,
    assert_no_mock_nli_for_experiment,
)


def strip_benchmark_labels(example: BenchmarkExample) -> list[RetrievedChunk]:
    """Convert ``BenchmarkExample`` passages into label-free ``RetrievedChunk`` inputs.

    Deliberately drops ``is_supporting``, ``passage_role``, ``should_abstain``,
    ``gold_answer``, ``evidence_supported_answer``, ``conflict_pairs_gold``, and
    ``cue_metadata`` so zero benchmark annotations can leak into model inputs.
    """
    clean_chunks: list[RetrievedChunk] = []
    for idx, p in enumerate(example.supplied_passages):
        chunk = Chunk(
            chunk_id=p.passage_id,
            doc_id=f"doc_{idx}",
            text=p.text,
            chunk_index=idx,
            metadata={},  # Explicitly empty to guarantee zero label leakage
        )
        clean_chunks.append(
            RetrievedChunk(
                chunk=chunk,
                retriever="supplied",
                raw_score=1.0,
                rank=idx + 1,
                provenance={"mode": "controlled_supplied_evidence"},
            )
        )
    return clean_chunks


def make_opaque_chunks(
    chunks: Sequence[RetrievedChunk],
) -> tuple[list[RetrievedChunk], dict[str, str]]:
    """Strip all metadata and assign opaque sequential model-facing IDs (``c1``, ``c2``, ...).

    Prevents condition names, split names, ``base_question_id``, or source IDs
    embedded inside original ``chunk_id`` strings (e.g.
    ``dev_D001_contradictory_p2_38455eb5``) from ever leaking into LLM prompts or
    NLI inputs. Returns ``(opaque_chunks, opaque_to_original_id_map)``.
    """
    opaque_chunks: list[RetrievedChunk] = []
    opaque_to_orig: dict[str, str] = {}
    for idx, rc in enumerate(chunks, start=1):
        opaque_id = f"c{idx}"
        opaque_to_orig[opaque_id] = rc.chunk.chunk_id
        chunk = Chunk(
            chunk_id=opaque_id,
            doc_id=f"doc_{idx}",
            text=rc.chunk.text,
            chunk_index=rc.chunk.chunk_index,
            start_char=rc.chunk.start_char,
            end_char=rc.chunk.end_char,
            metadata={},
        )
        opaque_chunks.append(
            RetrievedChunk(
                chunk=chunk,
                retriever=rc.retriever,
                raw_score=rc.raw_score,
                rank=rc.rank if rc.rank is not None else idx,
                dense_score=rc.dense_score,
                dense_rank=rc.dense_rank,
                sparse_score=rc.sparse_score,
                sparse_rank=rc.sparse_rank,
                fused_score=rc.fused_score,
                reranker_score=rc.reranker_score,
                provenance={},
            )
        )
    return opaque_chunks, opaque_to_orig


def _remap_id(cid: str | None, opaque_to_orig: dict[str, str]) -> str | None:
    if cid is None:
        return None
    return opaque_to_orig.get(cid, cid)


def _remap_ids(ids: Sequence[str], opaque_to_orig: dict[str, str]) -> list[str]:
    return [opaque_to_orig.get(cid, cid) for cid in ids]


def _remap_text_ids(text: str, opaque_to_orig: dict[str, str]) -> str:
    """Replace opaque IDs in a single word-boundary regex pass (safe for c1 vs c10)."""
    if not opaque_to_orig or not text:
        return text
    keys_sorted = sorted(opaque_to_orig.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys_sorted) + r")\b")
    return pattern.sub(lambda m: opaque_to_orig[m.group(0)], text)


def _remap_response_ids(
    resp: TrustRAGResponse,
    opaque_to_orig: dict[str, str],
    original_chunks: Sequence[RetrievedChunk],
) -> TrustRAGResponse:
    """Reversibly map opaque model-facing IDs back to original chunk IDs for reporting."""
    resp.cited_chunk_ids = _remap_ids(resp.cited_chunk_ids, opaque_to_orig)
    resp.refusal_cited_chunk_ids = _remap_ids(resp.refusal_cited_chunk_ids, opaque_to_orig)
    resp.retrieved_chunks = list(original_chunks)

    for cv in resp.claim_verifications:
        cv.claim.cited_chunk_ids = _remap_ids(cv.claim.cited_chunk_ids, opaque_to_orig)
        cv.best_chunk_id = _remap_id(cv.best_chunk_id, opaque_to_orig)
        cv.supporting_chunk_ids = _remap_ids(cv.supporting_chunk_ids, opaque_to_orig)
        cv.contradicting_chunk_ids = _remap_ids(cv.contradicting_chunk_ids, opaque_to_orig)
        cv.explanation = _remap_text_ids(cv.explanation, opaque_to_orig)

    for cp in resp.conflict_pairs:
        cp.chunk_a_id = opaque_to_orig.get(cp.chunk_a_id, cp.chunk_a_id)
        cp.chunk_b_id = opaque_to_orig.get(cp.chunk_b_id, cp.chunk_b_id)

    for cit in resp.citation_verifications:
        old_id = cit.cited_chunk_id
        new_id = opaque_to_orig.get(old_id, old_id)
        cit.cited_chunk_id = new_id
        if old_id != new_id:
            cit.explanation = cit.explanation.replace(f"[{old_id}]", f"[{new_id}]")

    meta = dict(resp.metadata)
    meta["opaque_id_map"] = dict(opaque_to_orig)
    resp.metadata = meta
    return resp


def _strip_retrieved_metadata(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Alias returning opaque, label-free chunks for backwards compatibility."""
    opaque_chunks, _ = make_opaque_chunks(chunks)
    return opaque_chunks


class TrustRAGPipeline:
    """Unified controlled-evaluation pipeline for all six configurations (C1–C6)."""

    def __init__(
        self,
        config: TrustRAGConfig,
        llm_client: LLMClient,
        *,
        config_id: ConfigId | None = None,
        nli_backend: NLIBackend | None = None,
        semantic_embedder=None,
        allow_mock: bool = False,
    ) -> None:
        resolved_id: ConfigId = config_id or config.project.config_id
        self.config = apply_config_preset(config, resolved_id)
        self.config_id: ConfigId = resolved_id
        self.llm_client = llm_client
        self.nli_backend = nli_backend
        self.semantic_embedder = semantic_embedder
        self.allow_mock = allow_mock or self.config.project.allow_mock_in_experiments

        if resolved_id in {"C1_conventional_rag", "C2_prompt_abstention_rag"}:
            self._baseline = BaselineRAGPipeline(
                self.config,
                llm_client,
                config_id=resolved_id,
                allow_mock=self.allow_mock,
            )
            self.generator = None
            self.sufficiency_checker = None
            self.conflict_detector = None
            self.evidence_verifier = None
            self.citation_verifier = None
            self.uncertainty_estimator = None
            self.decision_policy = None
            return

        self._baseline = None
        if nli_backend is not None:
            assert_no_mock_nli_for_experiment(nli_backend, allow_mock=self.allow_mock)

        self.generator = GroundedGenerator(
            llm_client=llm_client,
            temperature=self.config.generation.temperature,
            max_tokens=self.config.generation.max_tokens,
            require_inline_citations=self.config.generation.require_inline_citations,
            allow_mock=self.allow_mock,
        )

        ver = self.config.verification
        unc = self.config.uncertainty
        self.sufficiency_checker = (
            EvidenceSufficiencyChecker(
                nli_backend=nli_backend,
                semantic_embedder=semantic_embedder,
                sufficiency_threshold=ver.evidence_sufficiency.sufficiency_threshold,
                check_question_coverage=ver.evidence_sufficiency.check_question_coverage,
                check_answer_span_signal=ver.evidence_sufficiency.check_answer_span_signal,
                use_nli_sufficiency=ver.evidence_sufficiency.use_nli_sufficiency,
                use_lightweight_normalization=ver.evidence_sufficiency.use_lightweight_normalization,
                allow_mock=self.allow_mock,
            )
            if ver.evidence_sufficiency.enabled
            else None
        )
        self.conflict_detector = (
            ConflictDetector(
                nli_backend=nli_backend,  # type: ignore[arg-type]
                contradiction_threshold=ver.contradiction_detection.contradiction_threshold,
                aggregation=ver.contradiction_detection.aggregation,
                allow_mock=self.allow_mock,
            )
            if (ver.contradiction_detection.enabled and nli_backend is not None)
            else None
        )
        self.evidence_verifier = (
            EvidenceVerifier(
                nli_backend=nli_backend,  # type: ignore[arg-type]
                entailment_threshold=ver.claim_verification.entailment_threshold,
                contradiction_threshold=ver.contradiction_detection.contradiction_threshold,
                allow_mock=self.allow_mock,
            )
            if (ver.claim_verification.enabled and nli_backend is not None)
            else None
        )
        # Use NLI inside citation verification only when claim verification NLI is enabled
        citation_nli = nli_backend if ver.claim_verification.enabled else None
        self.citation_verifier = (
            CitationVerifier(
                nli_backend=citation_nli,
                entailment_threshold=ver.claim_verification.entailment_threshold,
                allow_mock=self.allow_mock,
            )
            if ver.citation_verification.enabled
            else None
        )
        self.uncertainty_estimator = CompositeUncertaintyEstimator(
            weights=unc.weights,
            claim_risk_mode=unc.claim_risk_mode,
            missing_citation_penalty=unc.missing_citation_penalty,
            aggregation_family=unc.aggregation_family,
            conflict_override_threshold=unc.conflict_override_threshold,
            conflict_override_floor=unc.conflict_override_floor,
            calibrated_temperature=unc.calibrated_temperature,
        )
        self.decision_policy = DecisionPolicy(
            caution_threshold=unc.caution_threshold,
            abstain_threshold=unc.abstain_threshold,
            hard_conflict_abstain=unc.hard_conflict_abstain,
            conflict_abstain_threshold=unc.conflict_override_threshold,
        )

    def run_on_chunks(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        example_id: str | None = None,
        base_question_id: str | None = None,
        condition: EvidenceCondition | None = None,
    ) -> TrustRAGResponse:
        """Run the configured C1–C6 pipeline with opaque model-facing IDs & zero leakage."""
        clean_chunks, opaque_to_orig = make_opaque_chunks(chunks)

        if self._baseline is not None:
            resp = self._baseline.run_on_chunks(
                question,
                clean_chunks,
                example_id=example_id,
                base_question_id=base_question_id,
                condition=condition,
            )
            return _remap_response_ids(resp, opaque_to_orig, chunks)

        assert self.generator is not None
        ver = self.config.verification
        timings: dict[str, float] = {}
        reasons: list[str] = []
        peak_rss: float | None = None
        sys_ram_pct: float | None = None
        gpu_name: str | None = None
        cuda_alloc: float | None = None
        cuda_max: float | None = None

        def _update_mem(stats: dict[str, object]) -> None:
            nonlocal peak_rss, sys_ram_pct, gpu_name, cuda_alloc, cuda_max
            rss = stats.get("peak_rss_mb")
            if isinstance(rss, (int, float)):
                peak_rss = max(peak_rss or 0.0, float(rss))
            pct = stats.get("system_used_pct")
            if isinstance(pct, (int, float)):
                sys_ram_pct = float(pct)
            if stats.get("gpu_name"):
                gpu_name = str(stats["gpu_name"])
            ca = stats.get("cuda_mem_allocated_mb")
            if isinstance(ca, (int, float)):
                cuda_alloc = float(ca)
            cm = stats.get("cuda_max_mem_allocated_mb")
            if isinstance(cm, (int, float)):
                cuda_max = max(cuda_max or 0.0, float(cm))

        is_mock = bool(
            getattr(self.llm_client, "is_mock", False)
            or getattr(self.nli_backend, "is_mock", False)
        )

        # 1. Pre-generation evidence sufficiency check (C3, C5, C6)
        #    Phase 5: defaults to soft_signal (continuous uncertainty input without
        #    prematurely masking downstream conflict/generation/claim signals).
        #    Set gate_mode="hard_refusal" to reproduce legacy Phase 4 short-circuiting.
        sufficiency_res: EvidenceSufficiencyResult | None = None
        if self.sufficiency_checker is not None:
            with profile_stage("evidence_sufficiency", timings) as st:
                sufficiency_res = self.sufficiency_checker.check(question, clean_chunks)
            _update_mem(st)
            if (
                ver.evidence_sufficiency.gate_mode == "hard_refusal"
                and not sufficiency_res.is_sufficient
            ):
                reasons.append(f"Pre-generation insufficiency: {sufficiency_res.explanation}")
                summary = VerificationSummary(
                    config_id=self.config_id,
                    evidence_sufficiency_enabled=True,
                    claim_verification_enabled=ver.claim_verification.enabled,
                    contradiction_detection_enabled=ver.contradiction_detection.enabled,
                    citation_verification_enabled=ver.citation_verification.enabled,
                    preliminary_decision=ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE.value,
                    decision_reasons=reasons,
                )
                resp = TrustRAGResponse(
                    config_id=self.config_id,
                    example_id=example_id,
                    base_question_id=base_question_id,
                    condition=condition,
                    query=question,
                    status=ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE,
                    answer="Refused before generation: supplied evidence appears insufficient.",
                    served_answer=format_served_answer(
                        ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE,
                        "",
                        refusal_reason="; ".join(reasons),
                    ),
                    generated_candidate_text=None,
                    abstained=True,
                    refusal_reason="; ".join(reasons),
                    retrieved_chunks=list(clean_chunks),
                    evidence_sufficiency=sufficiency_res,
                    verification_summary=summary,
                    telemetry=StageTelemetry(
                        stage_latencies_ms=timings,
                        total_latency_ms=round(sum(timings.values()), 3),
                        peak_process_rss_mb=peak_rss,
                        system_ram_used_pct=sys_ram_pct,
                        gpu_name=gpu_name,
                        cuda_mem_allocated_mb=cuda_alloc,
                        cuda_max_mem_allocated_mb=cuda_max,
                    ),
                    is_mock=is_mock,
                )
                return _remap_response_ids(resp, opaque_to_orig, chunks)

        # 2. Pairwise inter-source contradiction detection (C3, C4, C5)
        conflicts: list[ConflictPair] = []
        all_scored_pairs: list[ConflictPair] = []
        max_conflict_score: float | None = None
        if self.conflict_detector is not None:
            with profile_stage("contradiction_detection", timings) as st:
                conflicts, max_conflict_score, all_scored_pairs = (
                    self.conflict_detector.detect_conflicts_with_all_pairs(clean_chunks)
                )
            _update_mem(st)
            if conflicts:
                reasons.append(
                    f"Detected {len(conflicts)} conflicting passage pair(s) "
                    f"({ver.contradiction_detection.aggregation} raw contradiction={max_conflict_score:.3f})."
                )

        # 3. Grounded answer generation (shared citation-constrained abstention prompt)
        with profile_stage("generation", timings) as st:
            gen_result = self.generator.generate_answer(
                question,
                clean_chunks,
                abstention_prompt_enabled=True,
            )
        _update_mem(st)

        prompt_abstained, prompt_refusal_reason = detect_prompt_abstention(gen_result.text)
        raw_citations = extract_citations(gen_result.text)

        # 4. Atomic claim extraction, NLI claim verification & citation verification
        claim_verifications: list[ClaimVerification] = []
        citation_verifications: list[CitationVerification] = []
        claims = []
        if not prompt_abstained:
            with profile_stage("claim_extraction", timings):
                claims = extract_atomic_claims(gen_result.text)

            if self.evidence_verifier is not None and claims:
                with profile_stage("claim_verification", timings) as st:
                    claim_verifications = self.evidence_verifier.verify_claims(claims, clean_chunks)
                _update_mem(st)

            if self.citation_verifier is not None and claims:
                with profile_stage("citation_verification", timings) as st:
                    citation_verifications = self.citation_verifier.verify_citations(claims, clean_chunks)
                _update_mem(st)

                # Attach per-claim citation validity flag back onto ClaimVerification
                by_claim: dict[str, list[bool]] = {}
                for cv in citation_verifications:
                    by_claim.setdefault(cv.claim_id, []).append(cv.citation_correct)
                for item in claim_verifications:
                    flags = by_claim.get(item.claim.claim_id)
                    if flags is not None:
                        item.citation_valid = all(flags)

        # 5. Composite uncertainty estimate + configurable decision policy
        #    (uncertainty_tiered default; legacy_rule_based preserved for comparison)
        num_claims = len(claims)
        num_supported = sum(1 for cv in claim_verifications if cv.status == ClaimStatus.SUPPORTED)
        num_unsupported = sum(1 for cv in claim_verifications if cv.status == ClaimStatus.UNSUPPORTED)
        num_contradicted = sum(1 for cv in claim_verifications if cv.status == ClaimStatus.CONTRADICTED)
        unsupported_rate = (
            round((num_unsupported + num_contradicted) / len(claim_verifications), 4)
            if claim_verifications
            else None
        )

        num_cites = len(citation_verifications)
        cite_exist_rate = (
            round(sum(1 for c in citation_verifications if c.exists) / num_cites, 4)
            if num_cites > 0
            else None
        )
        cite_correct_rate = (
            round(sum(1 for c in citation_verifications if c.citation_correct) / num_cites, 4)
            if num_cites > 0
            else None
        )

        uncertainty_est = None
        if self.uncertainty_estimator is not None:
            uncertainty_est = self.uncertainty_estimator.estimate(
                evidence_sufficiency=sufficiency_res,
                claim_verifications=claim_verifications,
                claim_verification_enabled=ver.claim_verification.enabled,
                max_conflict_score=max_conflict_score,
                contradiction_detection_enabled=ver.contradiction_detection.enabled,
                citation_verifications=citation_verifications,
                citation_verification_enabled=ver.citation_verification.enabled,
                prompt_abstained=prompt_abstained,
            )

        if (
            self.config.uncertainty.policy_mode == "uncertainty_tiered"
            and uncertainty_est is not None
            and self.decision_policy is not None
        ):
            decision = self.decision_policy.decide(
                uncertainty_est,
                has_conflict=bool(conflicts),
                prompt_abstained=prompt_abstained,
                contradicted_claims=num_contradicted,
            )
            status = decision.response_status
            abstained = decision.abstained
            uncertainty_est.decision_action = decision.action
            uncertainty_est.caution_threshold = self.decision_policy.caution_threshold
            uncertainty_est.abstain_threshold = self.decision_policy.abstain_threshold
            for rmsg in decision.reasons:
                if rmsg not in reasons:
                    reasons.append(rmsg)
        else:
            if conflicts:
                status = ResponseStatus.REFUSE_CONFLICTING_SOURCES
                abstained = True
            elif prompt_abstained:
                status = ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
                abstained = True
                if prompt_refusal_reason:
                    reasons.append(f"Generator abstained: {prompt_refusal_reason}")
            elif num_contradicted > 0:
                status = ResponseStatus.REFUSE_INSUFFICIENT_EVIDENCE
                abstained = True
                reasons.append(f"{num_contradicted} claim(s) contradicted by supplied evidence.")
            elif num_unsupported > 0:
                status = ResponseStatus.ANSWER_WITH_CAUTION
                abstained = False
                reasons.append(f"{num_unsupported} claim(s) lacked sufficient entailment support.")
            else:
                status = ResponseStatus.ANSWER
                abstained = False

        if cite_correct_rate is not None and cite_correct_rate < 1.0:
            note = f"Citation correctness rate={cite_correct_rate:.3f} (< 1.000)."
            if note not in reasons:
                reasons.append(note)

        # Compute raw pairwise directional conflict stats for offline max/mean/min analysis
        pair_agg_summary: dict[str, float] = {}
        remapped_all_pairs: list[dict[str, object]] = []
        if all_scored_pairs:
            pair_agg_summary = {
                "max": round(max(max(p.score_ab or 0.0, p.score_ba or 0.0) for p in all_scored_pairs), 6),
                "mean": round(max(0.5 * ((p.score_ab or 0.0) + (p.score_ba or 0.0)) for p in all_scored_pairs), 6),
                "min": round(max(min(p.score_ab or 0.0, p.score_ba or 0.0) for p in all_scored_pairs), 6),
            }
            for p in all_scored_pairs:
                remapped_all_pairs.append(
                    {
                        "chunk_a_id": opaque_to_orig.get(p.chunk_a_id, p.chunk_a_id),
                        "chunk_b_id": opaque_to_orig.get(p.chunk_b_id, p.chunk_b_id),
                        "score_ab": p.score_ab,
                        "score_ba": p.score_ba,
                        "aggregated_score": p.contradiction_score,
                        "aggregation_mode": p.aggregation_mode,
                        "scores_are_calibrated": False,
                    }
                )

        summary = VerificationSummary(
            config_id=self.config_id,
            evidence_sufficiency_enabled=ver.evidence_sufficiency.enabled,
            claim_verification_enabled=ver.claim_verification.enabled,
            contradiction_detection_enabled=ver.contradiction_detection.enabled,
            citation_verification_enabled=ver.citation_verification.enabled,
            num_claims=num_claims,
            num_supported_claims=num_supported,
            num_unsupported_claims=num_unsupported,
            num_contradicted_claims=num_contradicted,
            unsupported_claim_rate=unsupported_rate,
            has_conflict=bool(conflicts),
            max_conflict_score=max_conflict_score,
            num_citations_checked=num_cites,
            citation_existence_rate=cite_exist_rate,
            citation_correctness_rate=cite_correct_rate,
            preliminary_decision=status.value,
            decision_reasons=reasons,
        )

        answer_cites = [] if abstained else raw_citations
        refusal_cites = raw_citations if abstained else []
        refusal_reason = "; ".join(reasons) if (abstained and reasons) else None

        resp = TrustRAGResponse(
            config_id=self.config_id,
            example_id=example_id,
            base_question_id=base_question_id,
            condition=condition,
            query=question,
            status=status,
            answer=gen_result.text,
            served_answer=format_served_answer(
                status,
                gen_result.text,
                refusal_reason=refusal_reason,
            ),
            generated_candidate_text=gen_result.text,
            abstained=abstained,
            refusal_reason=refusal_reason,
            cited_chunk_ids=answer_cites,
            refusal_cited_chunk_ids=refusal_cites,
            retrieved_chunks=list(clean_chunks),
            evidence_sufficiency=sufficiency_res,
            claim_verifications=claim_verifications,
            conflict_pairs=conflicts,
            citation_verifications=citation_verifications,
            verification_summary=summary,
            uncertainty=uncertainty_est,
            telemetry=StageTelemetry(
                stage_latencies_ms=timings,
                total_latency_ms=round(sum(timings.values()), 3),
                peak_process_rss_mb=peak_rss,
                system_ram_used_pct=sys_ram_pct,
                gpu_name=gpu_name,
                cuda_mem_allocated_mb=cuda_alloc,
                cuda_max_mem_allocated_mb=cuda_max,
                prompt_tokens=gen_result.prompt_tokens,
                completion_tokens=gen_result.completion_tokens,
            ),
            raw_generation=gen_result.text,
            is_mock=is_mock,
            metadata={
                "generator_model": gen_result.model,
                "conflict_aggregation_summary": pair_agg_summary,
                "all_conflict_pairs": remapped_all_pairs,
                "sufficiency_gate_mode": ver.evidence_sufficiency.gate_mode,
                "policy_mode": self.config.uncertainty.policy_mode,
            },
        )
        return _remap_response_ids(resp, opaque_to_orig, chunks)

    def run_example(self, example: BenchmarkExample) -> TrustRAGResponse:
        """Run controlled fixed-context evaluation on one paired benchmark example.

        Strips all benchmark labels, ``origin_condition``, ``is_supporting``,
        ``gold_answer``, ``should_abstain``, and ``conflict_pairs_gold`` prior to
        invoking any model or verifier.
        """
        clean_chunks = strip_benchmark_labels(example)
        return self.run_on_chunks(
            example.question,
            clean_chunks,
            example_id=example.example_id,
            base_question_id=example.base_question_id,
            condition=example.condition,
        )

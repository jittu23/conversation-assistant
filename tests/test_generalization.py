"""Offline Phase 20 acceptance tests (no real credentials or audio)."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from app.runtime_settings import RuntimeSettings, load_settings
from app.core.speech_vocabulary import suggest_terms, validate_terms
from app.core.session_profile import SessionProfile
from app.core.knowledge_index import KnowledgeDocument, KnowledgeIndex
from app.core.speech_to_text import build_url


class SettingsTests(unittest.TestCase):
    def test_legacy_defaults_preserved(self):
        self.assertEqual(load_settings({}), RuntimeSettings())
        self.assertEqual(load_settings({}).alignment_hard_ms, 500)
        self.assertEqual(load_settings({}).answer_budget_ms, 3000)

    def test_explicit_overrides(self):
        cfg = load_settings({"CA_RAG_TOP_K": "3", "CA_RETRY_COUNT": "0",
                             "CA_ALIGNMENT_SOFT_MS": "180", "CA_LLM_TEMPERATURE": ".2"})
        self.assertEqual((cfg.rag_top_k, cfg.retry_count, cfg.alignment_soft_ms, cfg.llm_temperature),
                         (3, 0, 180, .2))

    def test_invalid_config_details_without_echo(self):
        for env in (
            {"CA_RAG_TOP_K": "credential-like-fake-value"},
            {"CA_ALIGNMENT_HARD_MS": "100"},
            {"CA_FLUX_EAGER_THRESHOLD": ".8"},
            {"CA_RAG_CHUNK_CHARS": "200", "CA_RAG_OVERLAP_CHARS": "100"},
            {"CA_RAG_MAX_REFERENCE_CHARS": "400"},
            {"CA_RETRY_COUNT": "-1"},
            {"CA_LLM_TEMPERATURE": "NaN"},
            {"CA_RAG_DENSE_THRESHOLD": "inf"},
            {"CA_CONTINUATION_SOFT_MS": "500", "CA_CONTINUATION_HARD_MS": "400"},
        ):
            with self.subTest(env=next(iter(env))), self.assertRaises(ValueError) as caught:
                load_settings(env)
            self.assertNotIn("credential-like-fake-value", str(caught.exception))

    def test_provider_urls_consume_settings(self):
        cfg = replace(RuntimeSettings(), flux_eot_threshold=.75, flux_eager_threshold=.5,
                      flux_eot_timeout_ms=1100, nova_endpointing_ms=220)
        with patch("app.core.speech_to_text.SETTINGS", cfg):
            flux = parse_qs(urlsplit(build_url("flux-general-en", 16000)).query)
            nova = parse_qs(urlsplit(build_url("nova-3", 16000)).query)
        self.assertEqual(flux["eot_threshold"], ["0.75"])
        self.assertEqual(flux["eager_eot_threshold"], ["0.5"])
        self.assertEqual(flux["eot_timeout_ms"], ["1100"])
        self.assertEqual(nova["endpointing"], ["220"])

    def test_settings_no_new_credentials_fields(self):
        self.assertFalse(any("key" in key or "secret" in key
                            for key in vars(RuntimeSettings())))


class VocabularyGeneralizationTests(unittest.TestCase):
    def test_independent_industries(self):
        cases = (
            ("Methods: enthalpy balance, froth flotation, comminution\n"
             "Equipment uses Variable Frequency Drive (VFD).",
             ("enthalpy balance", "froth flotation", "comminution", "VFD")),
            ("Skills: IFRS 16, deferred tax, hedge accounting\n"
             "Analyze expected credit loss (ECL).",
             ("IFRS 16", "deferred tax", "hedge accounting", "ECL")),
            ("Technologies: OpenBMC, Yocto, U-Boot, Zephyr, C#", 
             ("OpenBMC", "Yocto", "U-Boot", "Zephyr", "C#")),
            ("Methods: flow cytometry, immunohistochemistry\n"
             "Measure polymerase chain reaction (PCR).",
             ("flow cytometry", "immunohistochemistry", "PCR")),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                terms = suggest_terms(SessionProfile(job_description=source))
                for wanted in expected:
                    self.assertIn(wanted, terms)
                self.assertNotIn("LangGraph", terms)
                self.assertNotIn("RAG", terms)
                self.assertEqual(terms, validate_terms(terms))

    def test_unseen_synthetic_entity(self):
        notes = "Project Name: Neralith Process Engine\nUses VexaFlow and QuentariDB."
        terms = suggest_terms(SessionProfile(project_details=notes))
        self.assertIn("Neralith Process Engine", terms)
        self.assertIn("VexaFlow", terms)
        self.assertIn("QuentariDB", terms)

    def test_acronym_expansion_from_source(self):
        terms = suggest_terms(SessionProfile(job_description="Analyze demand with automatic frequency restoration reserve (AFRR)."))
        self.assertIn("AFRR", terms)
        self.assertIn("automatic frequency restoration reserve", terms)

    def test_repeated_lowercase_phrase(self):
        text = "kinetic isotope effect. kinetic isotope effect."
        terms = suggest_terms(SessionProfile(job_description=text))
        self.assertIn("kinetic isotope effect", terms)

    def test_source_removal(self):
        old = suggest_terms(SessionProfile(project_details="Project Name: VexaFlow"))
        new = suggest_terms(SessionProfile(project_details="Project Name: QuentariDB"))
        self.assertIn("VexaFlow", old)
        self.assertIn("QuentariDB", new)
        self.assertNotIn("VexaFlow", new)

    def test_contact_and_secret_lines_excluded(self):
        text = ("Name: ExampleName\nPhone: +00 000 000 0000\n"
                "Email: ExampleCorp@example.test\nAPI key: FakeSecretKey\n"
                "Skills: VexaFlow, wavelet analysis")
        terms = suggest_terms(SessionProfile(resume=text))
        self.assertIn("VexaFlow", terms)
        self.assertIn("wavelet analysis", terms)
        self.assertFalse(any("example" in t.lower() or "secret" in t.lower() for t in terms))

    def test_no_generic_injection(self):
        self.assertEqual(suggest_terms(SessionProfile()), ())
        terms = suggest_terms(SessionProfile(job_description="Clean ordinary sentence with no names."))
        self.assertNotIn("RAG", terms)

    def test_knowledge_only(self):
        index = KnowledgeIndex([KnowledgeDocument("notes.txt",
                     "Methods: modal analysis, vibrometry\nTool uses NeralithDAQ.")])
        self.assertIn("modal analysis", suggest_terms(None, index))
        self.assertIn("NeralithDAQ", suggest_terms(None, index))

    def test_bounded_and_deterministic(self):
        # Max source scanning and transport budgets apply independently.
        text = ("Project Name: VexaFlow\n" * 30000)
        fake_index = SimpleNamespace(chunks=[SimpleNamespace(text=text)])
        result = suggest_terms(None, fake_index)
        self.assertEqual(result, validate_terms(result))
        self.assertEqual(result, suggest_terms(None, fake_index))

    def test_no_raw_transcript_replacement(self):
        from app.core.session_profile import build_question_input
        raw = "How do training sites work?"
        suggest_terms(SessionProfile(project_details="Methods: climbing stairs"))
        self.assertEqual(build_question_input(raw), raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)

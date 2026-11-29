import unittest

from ffs.validation import check, export_speech_fields, final_disposition


class ExportSpeechFieldsTests(unittest.TestCase):
    def test_country_code_and_complete_source_text(self):
        text = 'First paragraph, with a comma.\n\nSecond paragraph "quoted".'
        master = {"S001": {"metadata": {"speaker": "ITA"}, "original_text": text},
                  "S002": {"metadata": {"speaker": "EU"}, "original_text": text}}
        self.assertEqual(export_speech_fields(master, "S001"),
                         {"country_code": "ITA", "speech_text": text})
        self.assertEqual(export_speech_fields(master, "S002")["country_code"], "EU")

    def test_rejects_unexpected_speaker_metadata(self):
        master = {"S001": {"metadata": {"speaker": "Italy"}, "original_text": "text"}}
        with self.assertRaises(ValueError):
            export_speech_fields(master, "S001")


class FinalDispositionTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            {"segment_id": "S001-001", "text": "Artificial intelligence (AI) raises questions."},
            {"segment_id": "S001-002", "text": "The risks include manipulation."},
            {"segment_id": "S001-003", "text": "ICT should respect rights."},
        ]
        self.units = {
            "S001-001#01": {"segment_id": "S001-001", "quote": self.segments[0]["text"]},
            "S001-002#01": {"segment_id": "S001-002", "quote": self.segments[1]["text"]},
            "S001-003#01": {"segment_id": "S001-003", "quote": self.segments[2]["text"]},
        }
        self.fidelity = {"decision": "SUPPORTED", "claim_sentence_ids": ["S001-002#01"]}
        self.locator = {"claim_sentence_ids": ["S001-002#01"],
                        "ai_anchor_sentence_ids": ["S001-001#01"]}
        self.links = {"S001-002#01": True}
        self.fidelity["segment_ids"] = ["S001-002"]
        self.adjudication = {"disposition": "INCLUDE_REVISED",
                             "claim_sentence_ids": ["S001-002#01"],
                             "segment_ids": ["S001-002"],
                             "ai_anchor_sentence_ids": ["S001-001#01"]}

    def decide(self):
        return final_disposition(self.fidelity, self.locator, self.links,
                                 self.adjudication, self.units, self.segments)

    def test_valid_contextual_claim(self):
        self.assertTrue(self.decide())

    def test_final_model_cannot_rescue_unfaithful_candidate(self):
        self.fidelity["decision"] = "UNSUPPORTED"
        self.assertFalse(self.decide())

    def test_final_model_cannot_swap_claim_sentence(self):
        self.adjudication["claim_sentence_ids"] = ["S001-003#01"]
        self.assertFalse(self.decide())

    def test_generic_ict_antecedent_blocks_contextual_ai_link(self):
        self.links["S001-002#01"] = False
        self.assertFalse(self.decide())

    def test_unlinked_nearby_ai_does_not_pass(self):
        self.links["S001-002#01"] = False
        self.assertFalse(self.decide())

    def test_one_explicit_ai_sentence_does_not_license_other_claim_sentence(self):
        self.fidelity["claim_sentence_ids"] = ["S001-001#01", "S001-002#01"]
        self.locator["claim_sentence_ids"] = ["S001-001#01", "S001-002#01"]
        self.adjudication["claim_sentence_ids"] = ["S001-001#01"]
        self.adjudication["ai_anchor_sentence_ids"] = ["S001-001#01"]
        self.links["S001-002#01"] = False
        self.assertFalse(self.decide())

    def test_all_material_sentences_must_be_linked(self):
        self.fidelity["claim_sentence_ids"] = ["S001-001#01", "S001-002#01"]
        self.fidelity["segment_ids"] = ["S001-001", "S001-002"]
        self.locator["claim_sentence_ids"] = self.fidelity["claim_sentence_ids"]
        self.adjudication["claim_sentence_ids"] = self.fidelity["claim_sentence_ids"]
        self.adjudication["segment_ids"] = self.fidelity["segment_ids"]
        self.links["S001-002#01"] = False
        self.assertFalse(self.decide())
        self.links["S001-002#01"] = True
        self.assertTrue(self.decide())

    def test_revised_adjudication_cannot_swap_segments(self):
        self.adjudication["segment_ids"] = ["S001-003"]
        self.assertFalse(self.decide())


class TechnicalNormalizationTests(unittest.TestCase):
    def test_label_repair_requires_short_ai_specific_label(self):
        self.assertEqual(check("label_repair", {"label": "Concerns about artificial intelligence"},
                               {}, []),
                         {"label": "Concerns about artificial intelligence"})
        # Recall fix C: a label that does not name AI gets the "AI: " prefix instead of a rejection.
        self.assertEqual(check("label_repair", {"label": "Concerns about technology"}, {}, []),
                         {"label": "AI: Concerns about technology"})
        with self.assertRaises(ValueError):
            check("label_repair", {"label": "one two three four five six seven eight nine ten eleven"}, {}, [])

    def test_claim_scope_selects_only_fidelity_sentence_ids(self):
        segments = [{"segment_id": "S001-001", "text": "AI needs oversight. It can spread lies."}]
        candidate = {"allowed_sentence_ids": ["S001-001#01", "S001-001#02"]}
        self.assertEqual(check("claim_scope", {"claim_sentence_ids": ["S001-001#02"]},
                               candidate, segments),
                         {"claim_sentence_ids": ["S001-001#02"]})
        with self.assertRaisesRegex(ValueError, "subset"):
            check("claim_scope", {"claim_sentence_ids": []}, candidate, segments)

    def test_label_coverage_requires_boolean_and_reason(self):
        self.assertEqual(check("label_coverage", {"covered": False,
            "reason": "opportunity omitted"}, {}, []),
            {"covered": False, "reason": "opportunity omitted"})
        with self.assertRaises(ValueError):
            check("label_coverage", {"covered": "false", "reason": "omitted"}, {}, [])

    def test_referent_relation_case_is_normalized_but_wrong_claim_is_rejected(self):
        segments = [{"segment_id": "S001-001", "text": "AI is useful. That system helps."}]
        candidate = {"claim_sentence_ids": ["S001-001#02"],
                     "allowed_sentence_ids": ["S001-001#01", "S001-001#02"]}
        result = check("referent", {"relation": "coreference",
                     "referring_expression": "That system",
                     "antecedent_sentence_ids": ["S001-001#01"]}, candidate, segments)
        self.assertEqual(result["relation"], "COREFERENCE")
        wrong = {**candidate, "claim_sentence_ids": ["S001-001#01"]}
        with self.assertRaisesRegex(ValueError, "unverifiable"):
            check("referent", {"relation": "coreference",
                  "referring_expression": "That system",
                  "antecedent_sentence_ids": ["S001-001#01"]}, wrong, segments)


if __name__ == "__main__":
    unittest.main()

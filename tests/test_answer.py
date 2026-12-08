from __future__ import annotations

import unittest
from unittest.mock import patch

from src.answer import _validate_bnss35, ask_ollama, render_bnss35_answer


class ValidateBnss35Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.valid = {
            "arrest_grounds": "A cognizable offence is committed in the officer's presence, or another listed ground applies.",
            "over_seven_years_ground": (
                "On credible information of a cognizable offence punishable with more than seven years or death, "
                "the officer has reason to believe the person committed it."
            ),
            "up_to_seven_years_conditions": (
                "For offences punishable with less than seven years or extending to seven years, the officer has "
                "reason to believe and arrest is necessary; reasons are recorded in writing."
            ),
            "notice_rule": "Notice is issued when arrest is not required under sub-section (1).",
        }

    def test_accepts_complete_section_35_summary(self) -> None:
        self.assertEqual(_validate_bnss35(self.valid)["over_seven_years_ground"], self.valid["over_seven_years_ground"])

    def test_rejects_missing_separate_over_seven_year_ground(self) -> None:
        incomplete = dict(self.valid)
        incomplete.pop("over_seven_years_ground")
        with self.assertRaisesRegex(ValueError, "required BNSS"):
            _validate_bnss35(incomplete)

    def test_rejects_over_seven_ground_without_credible_information(self) -> None:
        incomplete = dict(self.valid, over_seven_years_ground="For a crime punishable with more than seven years or death, the officer believes the person did it.")
        with self.assertRaisesRegex(ValueError, "separate over-seven-years/death"):
            _validate_bnss35(incomplete)

    @patch("src.answer._ollama_json_response")
    def test_arrest_question_uses_source_summary_without_explicit_section_phrase(self, ollama) -> None:
        rows = [
            {"source_document_id": "bnss-2023", "section_number": "35", "text": (
                "(1) Any police officer may arrest (a) who commits, in the presence of a police officer, a cognizable offence; "
                "(b) for offences less than seven years or which may extend to seven years, reason to believe, "
                "such arrest is necessary, his reasons in writing; (c) credible information, more than seven years "
                "or death sentence, reason to believe. (3) arrest of a person is not required under sub-section (1) issue notice; "
                "(5) he shall not be arrested; (6) fails to comply or unwilling to identify himself, "
                "subject to such orders as may have been passed by a competent Court. (4) it shall be the duty "
                "of that person to comply. (7) such person is infirm or is above sixty years of age; "
                "No arrest shall be made without prior permission of an officer not below the rank of Deputy Superintendent of Police. "
                "presence in the Court whenever required cannot be ensured."
            )},
            {"source_document_id": "bnss-2023", "section_number": "58", "text": "other"},
        ]
        answer = ask_ollama("For an offence punishable with up to seven years, what conditions apply before arrest?", rows)
        self.assertIn("arrest is necessary", answer.casefold())
        self.assertIn("more than seven years or with death", answer.casefold())
        self.assertIn("over 60", answer.casefold())
        self.assertIn("opinion that they ought to be arrested", answer.casefold())
        self.assertNotIn("concluding arrest is necessary", answer.casefold())
        self.assertNotIn("_ollama_json_response", str(ollama.call_args))

    def test_source_summary_fails_closed_when_clause_missing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "incomplete for a structured summary"):
            render_bnss35_answer("35. (1) Arrest without warrant.")


if __name__ == "__main__":
    unittest.main()

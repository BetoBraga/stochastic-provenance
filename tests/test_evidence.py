"""Regression tests for historical evidence validation (CPU only)."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import check_evidence


class EvidenceValidationTests(unittest.TestCase):
    def setUp(self):
        self.summary = check_evidence.read("summary.json")
        self.records = check_evidence.read("qwen-paired-records.json")
        self.case = self.records["qwen06_high_reuse"]

    def check(self, summary_text=None):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "summary.json").write_text(
                summary_text if summary_text is not None else json.dumps(self.summary),
                encoding="utf-8",
            )
            (root / "qwen-paired-records.json").write_text(json.dumps(self.records), encoding="utf-8")
            with patch.object(check_evidence, "ROOT", root), redirect_stdout(StringIO()):
                check_evidence.check()

    def test_current_fixtures_pass(self):
        self.check()

    def test_widened_interval_is_rejected_even_when_it_covers_the_median(self):
        row = next(row for row in self.summary["performance"] if row["id"] == "qwen06_high_reuse")
        for field, delta in (("ci95_low", -0.01), ("ci95_high", 0.01)):
            with self.subTest(field=field), patch.dict(row, {field: row[field] + delta}):
                with self.assertRaisesRegex(ValueError, field):
                    self.check()

    def test_duplicate_json_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            self.check('{"performance": [], ' + json.dumps(self.summary)[1:])

    def test_duplicate_summary_id_is_rejected(self):
        self.summary["performance"].append(deepcopy(self.summary["performance"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate performance ID"):
            self.check()

    def test_column_order_must_match_estimators(self):
        self.case["columns"][1:3] = reversed(self.case["columns"][1:3])
        with self.assertRaisesRegex(ValueError, "unexpected paired-record columns"):
            self.check()

    def test_distinct_but_wrong_repetition_indices_are_rejected(self):
        self.case["pairs"][0][0] = 99
        with self.assertRaisesRegex(ValueError, "repetition indices 0 through 6"):
            self.check()

    def test_nonfinite_aggregate_is_rejected(self):
        row = next(row for row in self.summary["performance"] if row["evidence"] == "aggregate_only")
        row["ci95_high"] = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite JSON"):
            self.check()

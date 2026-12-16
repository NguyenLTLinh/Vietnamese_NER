from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.preprocessing import prepare_annotation, segment_data


class PreprocessingSafetyTests(unittest.TestCase):

    def test_segmentation_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            output_path = temp / "segmented.csv"
            output_path.write_text("keep this file", encoding="utf-8")

            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(segment_data, "INPUT_PATH", temp / "missing.csv")
                )
                stack.enter_context(
                    patch.object(segment_data, "OUTPUT_PATH", output_path)
                )
                stack.enter_context(
                    patch.object(
                        segment_data,
                        "ANNOTATION_PATH",
                        temp / "annotation.csv",
                    )
                )
                with self.assertRaises(FileExistsError):
                    segment_data.main()

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "keep this file",
            )

    def test_segmentation_refuses_to_change_tokens_after_annotation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            output_path = temp / "segmented.csv"
            annotation_path = temp / "annotation.csv"
            annotation_path.write_text("labeled data", encoding="utf-8")

            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(segment_data, "INPUT_PATH", temp / "missing.csv")
                )
                stack.enter_context(
                    patch.object(segment_data, "OUTPUT_PATH", output_path)
                )
                stack.enter_context(
                    patch.object(
                        segment_data,
                        "ANNOTATION_PATH",
                        annotation_path,
                    )
                )
                with self.assertRaises(FileExistsError):
                    segment_data.main()

            self.assertFalse(output_path.exists())
            self.assertEqual(
                annotation_path.read_text(encoding="utf-8"),
                "labeled data",
            )

    def test_segmentation_rejects_duplicate_document_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            input_path = temp / "cleaned.csv"
            output_path = temp / "segmented.csv"
            pd.DataFrame(
                [
                    {"id": "doc_1", "content": "First document."},
                    {"id": "doc_1", "content": "Second document."},
                ]
            ).to_csv(input_path, index=False, encoding="utf-8-sig")

            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(segment_data, "INPUT_PATH", input_path)
                )
                stack.enter_context(
                    patch.object(segment_data, "OUTPUT_PATH", output_path)
                )
                stack.enter_context(
                    patch.object(
                        segment_data,
                        "ANNOTATION_PATH",
                        temp / "annotation.csv",
                    )
                )
                with self.assertRaisesRegex(ValueError, "Duplicate document IDs"):
                    segment_data.main()

            self.assertFalse(output_path.exists())

    def test_annotation_template_supports_dynamic_document_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            input_path = temp / "segmented.csv"
            output_path = temp / "annotation.csv"
            pd.DataFrame(
                [
                    {
                        "id": "doc_a",
                        "segmented_content": "One sentence .\nSecond sentence .",
                        "sentence_count": 2,
                        "segmented_word_count": 6,
                    },
                    {
                        "id": "doc_b",
                        "segmented_content": "Another sentence .",
                        "sentence_count": 1,
                        "segmented_word_count": 3,
                    },
                ]
            ).to_csv(input_path, index=False, encoding="utf-8-sig")

            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(prepare_annotation, "INPUT_PATH", input_path)
                )
                stack.enter_context(
                    patch.object(prepare_annotation, "OUTPUT_PATH", output_path)
                )
                prepare_annotation.main()

            result = pd.read_csv(
                output_path,
                keep_default_na=False,
                encoding="utf-8-sig",
            )

            self.assertEqual(result["document_id"].nunique(), 2)
            self.assertEqual(len(result), 9)
            self.assertTrue(result["label"].eq("").all())

    def test_annotation_template_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            output_path = temp / "annotation.csv"
            output_path.write_text("labeled data", encoding="utf-8")

            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(
                        prepare_annotation,
                        "INPUT_PATH",
                        temp / "missing.csv",
                    )
                )
                stack.enter_context(
                    patch.object(prepare_annotation, "OUTPUT_PATH", output_path)
                )
                with self.assertRaises(FileExistsError):
                    prepare_annotation.main()

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "labeled data",
            )


if __name__ == "__main__":
    unittest.main()

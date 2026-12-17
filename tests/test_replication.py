"""Regression checks for observed extraction failures and stale-run protection."""
from pathlib import Path
import tempfile
import unittest

from replication.run_guard import protect_outputs
from replication.translation_output import extract_gemma_v2


class OutputExtractionTests(unittest.TestCase):
    def test_first_answer_survives_later_channel(self):
        raw = 'Doğru çeviri.<turn|>thought\n<channel|>İşte metinlerin Türkçe çevirileri:'
        self.assertEqual(extract_gemma_v2(raw, 'Turkish'), 'Doğru çeviri.')

    def test_skip_intro_and_heading_without_rewriting_number(self):
        raw = 'Ось кілька варіантів перекладу:\n\n**Варіант 1 (точний):**\nПриблизно 400 001 випадок.'
        self.assertEqual(extract_gemma_v2(raw, 'Ukrainian'), 'Приблизно 400 001 випадок.')

    def test_normal_translation_is_retained(self):
        self.assertEqual(extract_gemma_v2('Mỗi sáng, mọi người đi làm.<eos><pad>', 'Vietnamese'),
                         'Mỗi sáng, mọi người đi làm.')


class RunProtectionTests(unittest.TestCase):
    def test_changed_inputs_reject_resume_even_with_same_record_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = {'input_hashes': {'memory': 'original'}, 'record_count': 498}
            protect_outputs(root, 'model', 'full', ['A_clean'], original)
            folder = root/'full/model__A_clean'
            (folder/'preds.shard_00_of_01.jsonl').write_text('{}\n', encoding='utf-8')
            protect_outputs(root, 'model', 'full', ['A_clean'], original, resume=True)
            with self.assertRaisesRegex(ValueError, 'protocol changed'):
                protect_outputs(root, 'model', 'full', ['A_clean'],
                                dict(original, input_hashes={'memory': 'different'}), resume=True)

    def test_legacy_results_cannot_be_silently_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);folder = root/'full/model__A_clean';folder.mkdir(parents=True)
            pred = folder/'preds.shard_00_of_01.jsonl';pred.write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Legacy results'):
                protect_outputs(root, 'model', 'full', ['A_clean'], {}, resume=True)
            self.assertEqual(pred.read_text(), '{}\n')


if __name__ == '__main__':
    unittest.main()

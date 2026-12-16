import unittest
from memory_mt.core import eligible, validate_terms, hybrid_rank, prompt, CONDITIONS


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.m = {'id': 'a', 'lang': 'tr', 'source': 'A sporting event.',
                  'target': 'Bir spor etkinliği.', 'document_id': 'doc1'}

    def test_leakage(self):
        self.assertFalse(eligible(self.m, dict(self.m, id='b')))
        self.assertFalse(eligible(self.m, dict(self.m, id='b', source='New race')))
        self.assertTrue(eligible(self.m, dict(self.m, id='b', source='New race', document_id='doc2')))

    def test_term_validation_and_boundaries(self):
        term = {'source': 'event', 'target': 'etkinliği', 'scope': 'contextual', 'context': 'sport'}
        self.assertEqual(len(validate_terms(self.m, [term])), 1)
        self.assertEqual(validate_terms(self.m, [dict(term, target='invented')]), [])
        self.assertEqual(validate_terms(self.m, [dict(term, source='vent')]), [])
        self.assertEqual(validate_terms(self.m, [dict(term, context='')]), [])

    def test_four_conditions(self):
        q = {'source': 'Next race', 'lang_name': 'Turkish'}
        term = {'source': 'race', 'target': 'yarış', 'scope': 'universal'}
        outputs = [prompt(q, [], [self.m], [term], c) for c in CONDITIONS]
        self.assertEqual(len(set(outputs)), 4)

    def test_fusion(self):
        self.assertEqual(hybrid_rank([.9, .1, .2], [0, 10, 0])[:2], [0, 1])


if __name__ == '__main__':
    unittest.main()

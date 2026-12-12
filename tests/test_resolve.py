import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from resolve import Assistant, ROOT, evaluate, load_documents, tokens

class FakeModel:
    def __init__(self, answer): self.answer = answer
    def generate(self, question, sources): return self.answer

class BrokenModel:
    def generate(self, question, sources): raise URLError('offline')

class ResolveTests(unittest.TestCase):
    def setUp(self): self.assistant = Assistant()
    def test_documents(self): self.assertEqual(len(load_documents(ROOT/'knowledge')), 24)
    def test_tokenization(self): self.assertEqual(tokens('How is VPN reset?'), ['vpn','reset'])
    def test_vpn(self):
        r = self.assistant.ask('How do I reset my VPN password?')
        self.assertEqual(r['sources'][0]['source'], 'vpn.md')
        self.assertIn('five minutes', r['answer'])
    def test_backups(self): self.assertIn('30 days', self.assistant.ask('Backup snapshot retention')['answer'])
    def test_incident(self): self.assertIn('15 minutes', self.assistant.ask('P1 incident response target')['answer'])
    def test_unknown(self): self.assertEqual(self.assistant.ask('Explain photosynthesis')['mode'], 'abstain')
    def test_empty(self): self.assertEqual(self.assistant.ask('')['sources'], [])
    def test_valid_citation(self): self.assertEqual(Assistant(generator=FakeModel('Reset using the portal [1].')).ask('VPN password reset')['mode'], 'rag')
    def test_invalid_citation(self): self.assertEqual(Assistant(generator=FakeModel('Reset [99].')).ask('VPN password reset')['mode'], 'extractive')
    def test_missing_citation(self): self.assertIn('warning', Assistant(generator=FakeModel('No citations.')).ask('VPN password reset'))
    def test_offline_fallback(self): self.assertEqual(Assistant(generator=BrokenModel()).ask('VPN password reset')['mode'], 'extractive')
    def test_custom_knowledge(self):
        with TemporaryDirectory() as d:
            Path(d,'policy.md').write_text('# Bicycle storage\nBicycle storage is in garage B.')
            self.assertIn('garage B', Assistant(Path(d)).ask('Bicycle storage')['answer'])
    def test_evaluation(self):
        r = evaluate(self.assistant, ROOT/'examples/evaluation.json')
        self.assertGreaterEqual(r['retrieval_recall_at_3'], .85)
        self.assertGreaterEqual(r['out_of_scope_abstention'], .75)

if __name__ == '__main__': unittest.main()

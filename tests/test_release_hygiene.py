"""Source-only release check, excluding local Git/cache metadata."""
import hashlib
import json
from pathlib import Path
import re
import unittest


class ReleaseTest(unittest.TestCase):
    def test_export_hashes(self):
        root = Path(__file__).resolve().parents[1]
        for entry in json.loads((root/'SOURCE_MANIFEST.json').read_text()):
            self.assertEqual(hashlib.sha256((root/entry['file']).read_bytes()).hexdigest(),
                             entry['export_sha256'], entry['file'])

    def test_no_private_resources(self):
        root = Path(__file__).resolve().parents[1]
        patterns = [r'/(?:nfs|nfs_cachefs|Users|home)/',
                    r'\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
                    r'gh[pousr]_[A-Za-z0-9]{20,}', r'github_pat_[A-Za-z0-9_]+',
                    r'-----BEGIN [A-Z ]*PRIVATE KEY-----',
                    r'(?i)(?:password|api_key|access_token)\s*=\s*[\x27\x22][^\x27\x22]{6,}[\x27\x22]']
        for p in root.rglob('*'):
            if not p.is_file() or any(x in p.parts for x in ('.git', '__pycache__', '.pytest_cache')):
                continue
            if p.suffix not in ('.py', '.md', '.json', '.toml') or p == Path(__file__):
                continue
            text = p.read_text()
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text), str(p.relative_to(root)))


if __name__ == '__main__':
    unittest.main()

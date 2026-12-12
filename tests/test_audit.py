import tempfile, unittest, zipfile
from pathlib import Path
from PIL import Image
from src.audit_data import audit
from data.download import extract_archive
class TestData(unittest.TestCase):
    def test_tiny_fixture_not_real_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/'realwaste/plastic'; p.mkdir(parents=True)
            Image.new('RGB',(8,9),(100,10,20)).save(p/'a.png'); (p/'b.png').write_bytes((p/'a.png').read_bytes()); (p/'bad.jpg').write_text('bad')
            result=audit(root,root/'out'); self.assertEqual(result['realwaste']['valid_images'],2); self.assertEqual(len(result['realwaste']['errors']),1); self.assertEqual(result['exact_duplicate_extra_files'],1); self.assertEqual(result['realwaste']['status'],'FAIL');self.assertEqual(result['trashnet']['status'],'FAIL')
    def test_zip_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); z=root/'bad.zip'
            with zipfile.ZipFile(z,'w') as f: f.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError): extract_archive(z,root/'out')
if __name__=='__main__': unittest.main()

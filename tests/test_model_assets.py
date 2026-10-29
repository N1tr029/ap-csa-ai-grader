import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from csa_grader.model_assets import local_weight_files,verify_model_assets,weight_map_digest

class ModelAssetTests(unittest.TestCase):
    def test_missing_and_corrupt_model_shards_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);names=['model-00001-of-00002.safetensors','model-00002-of-00002.safetensors'];hashes={}
            for i,name in enumerate(names):
                content=f'fake shard {i}'.encode();(root/name).write_bytes(content);hashes[name]=hashlib.sha256(content).hexdigest()
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':dict(zip(['a','b'],names))}))
            (root/'download-manifest.json').write_text(json.dumps({'model_sha256':weight_map_digest(hashes)}))
            verify_model_assets(root)
            (root/names[0]).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'weights differ'):verify_model_assets(root)
            (root/names[1]).unlink()
            with self.assertRaisesRegex(ValueError,'incomplete'):local_weight_files(root)
    def test_single_file_keeps_the_historical_digest(self):
        self.assertEqual(weight_map_digest({'model.safetensors':'abc'}),'abc')

if __name__=='__main__':unittest.main()

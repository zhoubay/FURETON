"""Projection input identity is enforced even for NumPy-only cached evaluation."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.data.artifacts import sha256_file
from fureton.train.registry import get_training_recipe
from fureton.train.provenance import validate_projected_cache


class ProjectionLineageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        shutil.copytree(ROOT / 'configs', self.root / 'configs')
        shutil.copy(ROOT / 'pyproject.toml', self.root / 'pyproject.toml')
        recipe = get_training_recipe(self.root, 'esm2_8M_ft')
        self.method, self.base = recipe['method'], recipe['backbone']
        self.recipe, self.entries = recipe, {}
        for name in (self.base['cache_path'], self.method['checkpoint_path'], *recipe['inputs'].values()):
            self.put(name, b'fixture payload; no tensor execution\n')
        self.base_meta = {'method_id': self.base['id'], 'dimension': self.base['embedding_dimension'],
             'cache_file': Path(self.base['cache_path']).name, **self.identity(self.base['cache_path']),
             'pooling': self.base['pooling'], 'special_token_policy': self.base['special_token_policy'],
             'accessions_sha256': 'a'*64}
        self.base_meta['cache_sha256'] = self.base_meta.pop('sha256')
        self.put_json(self.base['cache_metadata_path'], self.base_meta)
        self.inputs = {'backbone_cache_sha256': self.entries[self.base['cache_path']]['sha256'],
               'backbone_accessions_sha256': 'a'*64,
               **{field+'_sha256':self.entries[name]['sha256'] for field,name in recipe['inputs'].items()}}
        self.head_meta = {'method_id':self.method['id'], 'backbone_id':self.base['id'], 'pass':True,
               'artifact_kind':'projection_checkpoint', 'checkpoint_file':Path(self.method['checkpoint_path']).name,
               'checkpoint_sha256':self.entries[self.method['checkpoint_path']]['sha256'],
               'size_bytes':self.entries[self.method['checkpoint_path']]['size_bytes'], 'input_hashes':self.inputs}
        self.put_json(recipe['checkpoint_metadata_path'], self.head_meta)
        self.metadata = {'method_id':self.method['id'], 'backbone_id':self.base['id'],
               'source_registry_sha256':sha256_file(self.root/'configs/methods.json'),
               'training_config_sha256':recipe['config_sha256'],
               'backbone_cache_path':self.base['cache_path'], 'backbone_cache_metadata_path':self.base['cache_metadata_path'],
               'head_checkpoint_path':self.method['checkpoint_path'],
               'head_checkpoint_sha256':self.head_meta['checkpoint_sha256'],
               'backbone_cache_sha256':self.inputs['backbone_cache_sha256'],
               'backbone_accessions_sha256':'a'*64, 'backbone_pooling':self.base['pooling'], 'accessions_sha256':'a'*64}

    def tearDown(self):
        self.temp.cleanup()

    def identity(self,name):
        path=self.root/name
        return {'sha256':sha256_file(path),'size_bytes':path.stat().st_size}

    def put(self,name,data):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        self.entries[name]={'path':name,'availability':'local',**self.identity(name)}

    def put_json(self,name,data):
        self.put(name,(json.dumps(data)+'\n').encode())

    def validate(self):
        return validate_projected_cache(self.root,self.method,self.metadata,self.entries)

    def test_registered_lineage_uses_config_bound_checkpoint_sidecar_without_torch(self):
        report=self.validate()
        self.assertTrue(report['pass'])
        self.assertFalse(report['head_tensors_loaded'])
        self.assertFalse(report['backbone_model_loaded'])
        self.assertEqual(len(report['input_identities']),6)

    def test_cache_and_head_input_identity_mismatch_rejected(self):
        for field in ('backbone_cache_sha256','backbone_accessions_sha256','head_checkpoint_sha256'):
            original=self.metadata[field]
            self.metadata[field]='f'*64
            with self.subTest(field=field), self.assertRaises(ValueError):self.validate()
            self.metadata[field]=original
        self.head_meta['input_hashes']={**self.inputs,'split_sha256':'f'*64}
        self.put_json(self.recipe['checkpoint_metadata_path'],self.head_meta)
        with self.assertRaisesRegex(ValueError,'input identities'):self.validate()

    def test_altered_registered_payload_rejected_before_scoring(self):
        (self.root/self.method['checkpoint_path']).write_bytes(b'changed checkpoint')
        with self.assertRaises(ValueError):self.validate()

    def test_readout_and_row_order_cannot_be_relabelled(self):
        self.metadata['accessions_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'row identities'):self.validate()
        self.metadata['accessions_sha256']='a'*64
        self.base_meta['pooling']='cls'
        self.put_json(self.base['cache_metadata_path'],self.base_meta)
        with self.assertRaisesRegex(ValueError,'readout'):self.validate()

    def test_changed_configuration_and_foreign_registered_head_rejected(self):
        self.metadata['training_config_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'training configuration'):self.validate()
        self.metadata['training_config_sha256']=self.recipe['config_sha256']
        self.metadata['head_checkpoint_path']='data/checkpoints/foreign.pt'
        self.metadata['head_checkpoint_metadata_path']=self.recipe['checkpoint_metadata_path']
        self.put(self.metadata['head_checkpoint_path'],b'foreign')
        with self.assertRaisesRegex(ValueError,'different registered method'):self.validate()

    def test_local_dependencies_require_explicit_sidecars_and_matching_bytes(self):
        for field in ('backbone_cache_path','backbone_cache_metadata_path','head_checkpoint_path','head_checkpoint_metadata_path'):
            original=self.metadata.get(field,self.recipe['checkpoint_metadata_path'])
            local='local/dependencies/'+Path(original).name
            if 'metadata' in field:local='local/dependencies/'+field+'.json'
            self.put(local,(self.root/original).read_bytes())
            self.entries.pop(local)
            self.metadata[field]=local
        self.assertTrue(self.validate()['pass'])
        self.metadata.pop('head_checkpoint_metadata_path')
        with self.assertRaises(ValueError):self.validate()


if __name__ == '__main__':
    unittest.main()

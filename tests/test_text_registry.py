"""Effective text recipes preserve raw identities and bind cache configuration."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from fureton.data.artifacts import sha256_file
from fureton.models.registry import get_method, get_effective_method, load_registry


class TextRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        (self.root/"configs").mkdir()
        (self.root/"pyproject.toml").write_text("# toy project")
        (self.root/"configs/project.toml").write_text('[project]\nname="FURETON"\n')
        self.raw={"schema_version":"1.0","methods":[
            {"id":"protein","label":"Protein","family":"esm2","aliases":["protein_alias"],
             "inputs":["sequence"],"pooling":"mean","score":"cosine","supervision":"zero_shot_or_control",
             "historical_revision":"unknown","license_status":"unknown","result_path":"results/protein.json"},
            {"id":"text_jasper","label":"Text Jasper","family":"text","aliases":["text_alias"],
             "inputs":["description"],"pooling":"sentence_transformer","score":"cosine","supervision":"zero_shot_or_control",
             "historical_revision":"unknown","license_status":"unknown","result_path":"results/text.json",
             "cache_path":"data/embeddings/toy.npz","cache_metadata_path":"data/metadata/toy.json",
             "upstream_model_id":None,"embedding_dimension":2,"special_token_policy":"unspecified"}]}
        self.dump("configs/methods.json",self.raw)
        self.original=(self.root/"configs/methods.json").read_bytes()
        self.binding={"schema_version":"1.0","methods":[{"id":"text_jasper","encoder_id":"jasper",
            "description_path":"data/descriptions/toy.jsonl","description_metadata_path":"data/metadata/description.json",
            "description_source":"evolla"}]}
        self.dump("configs/text_methods.json",self.binding)
        self.recipes=json.loads((ROOT/"configs/text_encoders.json").read_text())
        self.recipes["encoders"]=[dict(next(r for r in self.recipes["encoders"] if r["id"] == "jasper"),dimension=2)]
        self.dump("configs/text_encoders.json",self.recipes)

    def dump(self,name,value):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

    def test_text_overlay_changes_only_effective_recipe_and_preserves_raw_bytes(self):
        raw=get_method(self.root,"text_alias")
        effective=get_effective_method(self.root,"text_alias")
        self.assertEqual(raw["pooling"],"sentence_transformer")
        self.assertEqual(effective["id"],"text_jasper")
        self.assertEqual(effective["pooling"],"token_compression_masked_mean_projection")
        self.assertEqual(effective["embedding_dimension"],2)
        self.assertEqual(effective["special_token_policy"],"custom_token_compression_attention_mask")
        self.assertEqual(effective["upstream_model_id"],"infgrad/Jasper-Token-Compression-600M")
        self.assertEqual(effective["historical_revision"],"unknown")
        self.assertNotEqual(effective["historical_revision"],effective["paper_declared_revision"])
        self.assertEqual((self.root/"configs/methods.json").read_bytes(),self.original)
        self.assertEqual(load_registry(self.root),self.raw)

    def test_nontext_methods_do_not_need_or_read_text_registry(self):
        (self.root/"configs/text_methods.json").unlink()
        (self.root/"configs/text_encoders.json").unlink()
        self.assertEqual(get_effective_method(self.root,"protein_alias"),get_method(self.root,"protein"))

    def test_binding_cannot_override_frozen_paths_or_score(self):
        self.binding["methods"][0].update(cache_path="local/injected.npz",result_path="local/injected.json",
                                          score="dot",family="esm2",source_cache_sha256="f"*64)
        self.dump("configs/text_methods.json",self.binding)
        effective=get_effective_method(self.root,"text_alias")
        raw=get_method(self.root,"text_alias")
        for key in ("cache_path","result_path","score","family"):
            self.assertEqual(effective[key],raw[key])
        self.assertNotIn("source_cache_sha256",effective)

    def test_missing_duplicate_unknown_and_escaping_bindings_rejected(self):
        variants=[]
        missing=deepcopy(self.binding);missing["methods"]=[];variants.append(missing)
        duplicate=deepcopy(self.binding);duplicate["methods"]*=2;variants.append(duplicate)
        for key,value in (("id","protein"),("encoder_id","missing"),("description_path","../outside.jsonl")):
            changed=deepcopy(self.binding);changed["methods"][0][key]=value;variants.append(changed)
        for data in variants:
            with self.subTest(data=data):
                self.dump("configs/text_methods.json",data)
                with self.assertRaises(ValueError): get_effective_method(self.root,"text_jasper")

    def test_effective_recipe_hashes_are_complete_config_byte_hashes(self):
        effective=get_effective_method(self.root,"text_jasper")
        self.assertEqual(effective["encoder_registry_sha256"],sha256_file(self.root/"configs/text_encoders.json"))
        self.assertEqual(effective["text_method_registry_sha256"],sha256_file(self.root/"configs/text_methods.json"))

    def test_encoder_dimension_cannot_redefine_frozen_method_identity(self):
        self.recipes["encoders"][0]["dimension"]=3
        self.dump("configs/text_encoders.json",self.recipes)
        with self.assertRaisesRegex(ValueError,"dimension differs"):
            get_effective_method(self.root,"text_jasper")


@unittest.skipUnless(importlib.util.find_spec("numpy"),"optional NumPy not installed")
class TextEvaluationTests(TextRegistryTests):
    def setUp(self):
        super().setUp()
        spec=importlib.util.spec_from_file_location("text_evaluation_cli_fixture",ROOT/"scripts/evaluate.py")
        self.cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.cli)
        self.entries={}
        benchmark={"version":"final","config":{"ic_threshold":3},
            "split":{"train":["A","B"],"val":["V"],"test":["Q"]},
            "pairs":{"train":[],"val":[],"test":[{"query":"Q","candidate":"A","shared":{"MF":["GO:1"]}}]},"stats":{}}
        self.dump("data/benchmark/benchmark_final.json",benchmark)
        self.register("data/benchmark/benchmark_final.json")

    def config_hashes(self):
        return {name:sha256_file(self.root/name) for name in ("configs/methods.json","configs/text_methods.json","configs/text_encoders.json")}

    def register(self,name,*,bind=False):
        path=self.root/name
        self.entries[name]={"path":name,"sha256":sha256_file(path),"size_bytes":path.stat().st_size,"availability":"local"}
        if bind:self.entries[name]["source_identity"]={"input_sha256":self.config_hashes()}
        self.dump("MANIFEST.json",{"snapshot_id":"toy","artifacts":list(self.entries.values())})

    def cache(self,*,local=False,changes=None):
        import numpy as np
        from fureton.models.cache import write_cache
        effective=get_effective_method(self.root,"text_jasper")
        metadata={"method_id":"text_jasper","encoder_id":"jasper","upstream_model_id":effective["upstream_model_id"],
            "pooling":effective["pooling"],"special_token_policy":effective["special_token_policy"],
            "encoder_registry_sha256":effective["encoder_registry_sha256"],
            "text_method_registry_sha256":effective["text_method_registry_sha256"],
            "source_registry_sha256":sha256_file(self.root/"configs/methods.json"),
            "tokenizer":effective["text_tokenizer"],"max_seq_length":effective["text_max_seq_length"]}
        metadata.update(changes or {})
        name="local/cache.npz" if local else "data/embeddings/toy.npz"
        meta="local/cache.metadata.json" if local else "data/metadata/toy.json"
        write_cache(self.root/name,["A","B","Q","V"],np.asarray([[1,0],[0,1],[1,0],[0,-1]],dtype=np.float32),metadata,
                    metadata_path=self.root/meta)
        if not local:
            self.register(name,bind=True);self.register(meta,bind=True)
        return name,meta

    def invoke(self,*args):
        output=io.StringIO()
        with redirect_stdout(output),redirect_stderr(io.StringIO()):
            status=self.cli.main(["--project-root",str(self.root),"--method","text_alias","--output","local/result.json",*args])
        return status,json.loads(output.getvalue())

    def test_registered_text_evaluation_uses_native_readout_and_records_both_new_configs(self):
        self.cache()
        status,summary=self.invoke()
        self.assertEqual(status,0,summary)
        report=json.loads((self.root/"local/result.json").read_text())
        self.assertEqual(report["method"],"text_jasper")
        self.assertEqual(report["method_metadata"]["pooling"],"token_compression_masked_mean_projection")
        self.assertEqual(report["method_metadata"]["historical_revision"],"unknown")
        self.assertEqual(report["text_configuration_sha256"],self.config_hashes())
        self.assertEqual(report["results"]["ALL"]["metrics"]["MAP"],1.0)
        self.assertEqual((self.root/"configs/methods.json").read_bytes(),self.original)

    def test_local_text_cache_requires_same_effective_configuration(self):
        name,_=self.cache(local=True)
        status,summary=self.invoke("--emb-cache",name)
        self.assertEqual(status,0,summary)
        report=json.loads((self.root/"local/result.json").read_text())
        self.assertEqual(report["input_policy"],"local_override")
        self.assertEqual(report["method_metadata"]["embedding_dimension"],2)

    def test_frozen_cache_configured_tokenizer_does_not_claim_historical_runtime(self):
        recipe=get_effective_method(self.root,"text_jasper")
        self.cache(changes={"tokenizer":{"configured_class":recipe["text_tokenizer"],
            "configured_max_seq_length":recipe["text_max_seq_length"],"historical_revision":"unknown"}})
        meta="data/metadata/toy.json"
        value=json.loads((self.root/meta).read_text());value.pop("max_seq_length")
        self.dump(meta,value);self.register(meta,bind=True)
        status,summary=self.invoke()
        self.assertEqual(status,0,summary)
        self.assertNotIn("max_seq_length",value)
        self.assertEqual(value["tokenizer"]["historical_revision"],"unknown")

    def test_text_cache_rejects_wrong_pooling_encoder_or_configuration(self):
        for changes in ({"pooling":"sentence_transformer"},{"encoder_id":"minilm"},{"upstream_model_id":"wrong/model"},
                        {"special_token_policy":"unspecified"},{"encoder_registry_sha256":"f"*64},
                        {"text_method_registry_sha256":"f"*64},{"source_registry_sha256":"f"*64},
                        {"max_seq_length":128},{"tokenizer":"WrongTokenizer"},
                        {"tokenizer":{"configured_class":"Qwen2Tokenizer","configured_max_seq_length":128}},
                        {"configured_max_seq_length":128}):
            with self.subTest(changes=changes):
                name,meta=self.cache(local=True,changes=changes)
                with mock.patch.object(self.cli,"build_embedding_scorer",side_effect=AssertionError("Invalid metadata must fail before scoring")):
                    status,error=self.invoke("--emb-cache",name)
                self.assertEqual(status,1,error)
                self.assertFalse((self.root/"local/result.json").exists())
                (self.root/name).unlink();(self.root/meta).unlink()

    def test_registered_text_input_requires_manifest_config_dependency_binding(self):
        name,_=self.cache()
        self.entries[name]["source_identity"]["input_sha256"]["configs/text_encoders.json"]="e"*64
        self.dump("MANIFEST.json",{"snapshot_id":"toy","artifacts":list(self.entries.values())})
        status,error=self.invoke()
        self.assertEqual(status,1,error)
        self.assertIn("configuration binding",error["error"])

    def test_changed_registry_and_configuration_during_evaluation_are_rejected(self):
        self.cache()
        original=self.cli.evaluate
        def changing(*args,**kwargs):
            report=original(*args,**kwargs)
            with (self.root/"configs/text_encoders.json").open("a") as stream:stream.write(" ")
            return report
        with mock.patch.object(self.cli,"evaluate",side_effect=changing):
            status,error=self.invoke()
        self.assertEqual(status,1,error)
        self.assertIn("changed during evaluation",error["error"])
        self.assertFalse((self.root/"local/result.json").exists())


if __name__ == "__main__":unittest.main()

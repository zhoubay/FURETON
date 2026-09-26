import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fureton.models import adapters, esmc, pooling

try:
    import torch
except ImportError:
    torch = None


def fixed_provenance(model="esmc_300m"):
    files = [{"name": "model.safetensors", "size": 42, "sha256": "1" * 64}]
    result = {
        "schema_version": 1, "model_name": model, "cache_model": model, "artifact_kind": "backbone",
        "loader_id": "esm.models.esmc.EsmcModel", "tokenizer_class": "esm.models.esmc.tokenizer.EsmcTokenizer",
        "special_token_ids": {"bos": 0, "cls": 0, "eos": 2, "mask": 32, "pad": 1},
        "checkpoint_files": files, "checkpoint_sha256": esmc.canonical_digest(files),
        "checkpoint_fingerprint": esmc.canonical_digest(files),
        "data_files": [{"name": "fasta", "size": 12, "sha256": "2" * 64}],
        "code_files": [{"name": "loader", "size": 99, "sha256": "3" * 64}],
        "sequence_map_sha256": "4" * 64, "accessions_sha256": "5" * 64, "accession_count": 2,
        "esm_version": "3.4.1", "torch_version": "2.11.0+cu126", "transformers_version": "4.57.6",
        "compute_dtype": "float32", "storage_dtype": "float32", "attention_backend": "sdpa",
        "max_length": 1024, "truncation_side": "right", "pooling": "mean",
        "special_token_policy": "all_nonpadding_tokens_including_bos_eos",
    }
    result["fingerprint"] = esmc.canonical_digest(result)
    return result


class AdapterPolicyTests(unittest.TestCase):
    def test_supported_primary_variants_and_native_readouts(self):
        for name, dimension in [("esm2_t6_8M", 320), ("esm2_t12_35M", 480), ("esm2_t30_150M", 640), ("esm2_t33_650M", 1280)]:
            self.assertEqual(adapters.adapter_spec("esm2", name)["dimension"], dimension)
        self.assertEqual(adapters.adapter_spec("esmc", "esmc_600m")["dimension"], 1152)
        self.assertEqual(adapters.adapter_spec("saprot", "SaProt_650M_AF2")["input_modalities"], ["sequence", "foldseek_3di"])
        self.assertEqual(adapters.adapter_spec("protrek", "ProTrek_35M")["pooling"], "cls_projection_l2")
        self.assertEqual(adapters.adapter_spec("protst", "protst_esm1b")["pooling"], "residue_mean_projection")
        self.assertEqual(adapters.adapter_spec("protst", "protbert")["pooling"], "pooler_projection")
        for name in ["proteindt_InfoNCE", "proteindt_EBM_NCE_1", "proteindt_EBM_NCE_2"]:
            spec = adapters.adapter_spec("proteindt", name)
            self.assertEqual((spec["dimension"], spec["max_length"]), (256, 512))

    def test_nonpaper_models_and_mislabelled_pooling_rejected(self):
        for family, name in [("esm2", "esm2_t36_3B"), ("esmc", "esmc_6B"), ("protst", "unknown")]:
            with self.assertRaises(ValueError): adapters.adapter_spec(family, name)
        for family, name in [("protrek", "ProTrek_650M"), ("protst", "esm2"), ("proteindt", "infonce")]:
            with self.assertRaises(ValueError): adapters.adapter_spec(family, name, pooling="mean")
        for options in [{"pooling": "cls"}, {"pooling": "residue_mean"}, {"max_length": 2048}]:
            with self.assertRaises(ValueError): adapters.adapter_spec("esmc", "esmc_300m", **options)

    def test_pooling_variants_have_distinct_identities(self):
        self.assertEqual(pooling.pooling_identity("esm2", "mean"), "esm2")
        self.assertEqual(pooling.pooling_identity("esm2", "cls"), "esm2_cls")
        self.assertEqual(pooling.pooling_identity("esm2", "residue_mean"), "esm2_residue_mean")

    def test_saprot_alignment_is_required_and_preserved(self):
        self.assertEqual(adapters.interleave_saprot(["MA", "GK"], ["DT", "#A"]), ["MdAt", "G#Ka"])
        for tokens in [None, ["D"], ["DT", "A"], ["D ", "AA"]]:
            with self.assertRaises(ValueError): adapters.interleave_saprot(["MA", "GK"], tokens)

    def test_fixed_provenance_validates_without_external_files(self):
        for model in ["esmc_300m", "esmc_600m"]:
            report = esmc.validate_fixed_provenance(fixed_provenance(model), model, artifact_kind="backbone")
            self.assertTrue(report["pass"])
            self.assertFalse(report["runtime_executed"])

    def test_fixed_provenance_rejects_unsupported_policy_and_corruption(self):
        with self.assertRaises(ValueError): esmc.validate_fixed_provenance({"model_name": "esmc_300m"})
        p = fixed_provenance(); p["accession_count"] = 3
        with self.assertRaisesRegex(ValueError, "fingerprint"): esmc.validate_fixed_provenance(p)
        p = fixed_provenance(); p["checkpoint_files"][0]["sha256"] = "f" * 64
        p["fingerprint"] = esmc.canonical_digest({k:v for k,v in p.items() if k != "fingerprint"})
        with self.assertRaisesRegex(ValueError, "checkpoint"): esmc.validate_fixed_provenance(p)

    def test_recomputed_fingerprint_does_not_bypass_fixed_policy(self):
        for field, value in [("model_name", "esmc_6b"), ("pooling", "cls"), ("max_length", 2048),
                             ("compute_dtype", "float16"), ("attention_backend", "flash"),
                             ("esm_version", "2.0"), ("special_token_policy", "residues_only")]:
            with self.subTest(field=field):
                p = fixed_provenance(); p[field] = value
                p["fingerprint"] = esmc.canonical_digest({k:v for k,v in p.items() if k != "fingerprint"})
                with self.assertRaises(ValueError): esmc.validate_fixed_provenance(p)

    def test_cli_preview_works_with_core_runtime_and_no_inputs(self):
        command = [sys.executable, *(["-S"] if sys.version_info >= (3, 11) else []), str(ROOT / "scripts/embed_proteins.py"), "--family", "esm2",
                   "--model", "esm2_t6_8M", "--model-dir", "/absent/model", "--pooling", "cls"]
        result = subprocess.run(command, cwd=tempfile.gettempdir(), text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        report = json.loads(result.stdout)
        self.assertFalse(report["will_execute"])
        self.assertFalse(report["will_write"])
        self.assertTrue(report["method_id"].endswith("_cls"))

    def test_esmc_preview_and_provenance_validation_are_lightweight(self):
        command = [sys.executable, *(["-S"] if sys.version_info >= (3, 11) else []),
                   str(ROOT / "scripts/embed_proteins.py"), "--family", "esmc",
                   "--model", "esmc_300m", "--model-dir", "/absent/checkpoint"]
        result = subprocess.run(command, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["will_execute"])
        code = """
import builtins, json, sys
sys.path.insert(0, sys.argv[1])
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'numpy', 'esm', 'transformers'}:
        raise AssertionError('Provenance validation must not load a model framework')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from fureton.models.esmc import validate_fixed_provenance
print(json.dumps(validate_fixed_provenance(json.loads(sys.argv[2]))))
"""
        result = subprocess.run(
            [sys.executable, *(["-S"] if sys.version_info >= (3, 11) else []), "-c", code,
             str(ROOT / "src"), json.dumps(fixed_provenance())], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertTrue(json.loads(result.stdout)["pass"])
        self.assertFalse(json.loads(result.stdout)["runtime_executed"])


@unittest.skipIf(torch is None, "optional torch not installed")
class TensorAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "config.json").write_text("{}")

    def tearDown(self):
        self.temporary.cleanup()

    def registered_esmc_fixture(self):
        import numpy as np
        from fureton.data.artifacts import sha256_file
        from fureton.models.cache import write_cache
        (self.root / "configs").mkdir()
        (self.root / "pyproject.toml").write_text("# toy project")
        (self.root / "configs/project.toml").write_text('[project]\nname = "FURETON"\n')
        provenance = fixed_provenance()
        provenance["accessions_sha256"] = esmc.canonical_digest(["A", "B"])
        provenance["model_dir"] = "/historical/model/location"
        provenance["fingerprint"] = esmc.canonical_digest({k:v for k,v in provenance.items() if k != "fingerprint"})
        checked = esmc.validate_fixed_provenance(provenance)
        portable = {k:v for k,v in provenance.items() if k not in {"fingerprint", "model_dir"}}
        cache_name, meta_name = "data/embeddings/toy.npz", "data/metadata/toy.json"
        method = {"id":"esmc_300M", "label":"ESMC toy", "family":"esmc", "inputs":["sequence"],
                  "pooling":"mean", "score":"cosine", "supervision":"zero_shot_or_control",
                  "historical_revision":"unknown", "license_status":"unknown", "result_path":None,
                  "model_name":"esmc_300m", "cache_path":cache_name,
                  "cache_metadata_path":meta_name, "checkpoint_fingerprint":provenance["checkpoint_fingerprint"],
                  "checkpoint_files":provenance["checkpoint_files"], "special_token_policy":provenance["special_token_policy"]}
        (self.root / "configs/methods.json").write_text(json.dumps({"schema_version":"1.0", "methods":[method]}))
        dependencies = {"configs/methods.json":sha256_file(self.root / "configs/methods.json")}
        metadata = {"method_id":method["id"], "model_name":method["model_name"], "pooling":"mean",
                    "source_cache_sha256":"a" * 64, "benchmark_inputs":dependencies,
                    "special_token_policy":method["special_token_policy"], "esmc_fixed":{
                        "source_validation":checked, "portable_provenance":portable,
                        "portable_provenance_sha256":esmc.canonical_digest(portable)}}
        write_cache(self.root/cache_name, ["A", "B"], np.ones((2,960),dtype=np.float32), metadata,
                    metadata_path=self.root/meta_name)
        manifest = {"artifacts":[{"path":name,"availability":"local","sha256":sha256_file(self.root/name),
                                  "size_bytes":(self.root/name).stat().st_size} for name in (cache_name,meta_name)]}
        manifest["artifacts"][0].update(source_sha256="a" * 64,
            source_identity={"sha256":"a" * 64,"input_sha256":dependencies})
        manifest["artifacts"][1]["source_identity"] = {"sha256":None,
            "input_sha256":{**dependencies,cache_name:manifest["artifacts"][0]["sha256"]}}
        (self.root / "MANIFEST.json").write_text(json.dumps(manifest))
        return cache_name, meta_name, manifest

    def test_registered_fixed_cache_binds_portable_identity_without_rehashing_original(self):
        cache, metadata, _ = self.registered_esmc_fixture()
        report = esmc.validate_registered_cache(self.root, cache, metadata)
        self.assertTrue(report["pass"])
        self.assertFalse(report["runtime_executed"])
        self.assertNotEqual(report["source_fingerprint"], report["portable_provenance_sha256"])
        self.assertEqual(report["accession_count"], 2)
        self.assertEqual(esmc.validate_registered_cache(self.root, cache)["accession_count"], 2)
        with self.assertRaisesRegex(ValueError,"registry binding"):
            esmc.validate_registered_cache(self.root, cache, "data/metadata/wrong.json")
        with self.assertRaisesRegex(ValueError,"identity mismatch"):
            esmc.validate_registered_cache(self.root, cache, model_name="esmc_600m")
        with self.assertRaises(ValueError):
            esmc.validate_registered_cache(self.root, str(self.root/cache))

    def test_registered_fixed_cache_rejects_tampering_policy_and_unbound_files(self):
        from fureton.data.artifacts import sha256_file
        cache, metadata, manifest = self.registered_esmc_fixture()
        path = self.root / metadata
        original = path.read_bytes()
        path.write_bytes(original+b" ")
        with self.assertRaisesRegex(ValueError,"size"):
            esmc.validate_registered_cache(self.root, cache)
        path.write_bytes(original)
        manifest["artifacts"][0]["availability"] = "planned"
        (self.root / "MANIFEST.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,"local artifacts"):
            esmc.validate_registered_cache(self.root, cache)
        manifest["artifacts"][0]["availability"] = "local"
        for field in ("portable_provenance_sha256", "policy", "checkpoint", "source_cache_sha256", "registry_dependency"):
            with self.subTest(field=field):
                current = json.loads(original)
                fixed = current["esmc_fixed"]
                if field == "portable_provenance_sha256": fixed[field] = "f" * 64
                elif field == "checkpoint": fixed["source_validation"]["checkpoint_fingerprint"] = "f" * 64
                elif field == "source_cache_sha256": current[field] = "f" * 64
                elif field == "registry_dependency": current["benchmark_inputs"]["configs/methods.json"] = "f" * 64
                else:
                    fixed["portable_provenance"]["attention_backend"] = "flash"
                    fixed["portable_provenance_sha256"] = esmc.canonical_digest(fixed["portable_provenance"])
                path.write_text(json.dumps(current))
                manifest["artifacts"][1].update(sha256=sha256_file(path),size_bytes=path.stat().st_size)
                (self.root / "MANIFEST.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): esmc.validate_registered_cache(self.root, cache)

    def test_special_tokens_and_padding_have_distinct_pooling_effects(self):
        hidden = torch.tensor([[[2.0], [8.0], [20.0], [100.0]], [[3.0], [9.0], [12.0], [15.0]]])
        ids = torch.tensor([[0, 5, 2, 1], [0, 5, 6, 2]])
        attention = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
        tokenizer = types.SimpleNamespace(cls_token_id=0, bos_token_id=0, eos_token_id=2, pad_token_id=1)
        residue = pooling.residue_mask(ids, attention, tokenizer)
        self.assertTrue(torch.equal(pooling.pool_hidden(hidden, attention.unsqueeze(-1).float()), torch.tensor([[10.0], [9.75]])))
        self.assertTrue(torch.equal(pooling.pool_hidden(hidden, residue, "residue_mean"), torch.tensor([[8.0], [10.5]])))
        self.assertTrue(torch.equal(pooling.pool_hidden(hidden, residue, "cls"), torch.tensor([[2.0], [3.0]])))
        with self.assertRaises(ValueError): pooling.pool_hidden(hidden, torch.zeros(2,4,1))
        with self.assertRaises(ValueError): pooling.residue_mask(ids, attention, object())

    def test_masked_mean_uses_half_hidden_float_mask_arithmetic(self):
        hidden = torch.arange(24, dtype=torch.float16).reshape(2,3,4)
        mask = torch.tensor([[[1.],[1.],[0.]],[[1.],[1.],[1.]]])
        expected = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        actual = pooling.pool_hidden(hidden, mask)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual, expected))

    def fake_transformers(self, dimension=320):
        class Tokenizer:
            cls_token_id = bos_token_id = 0
            eos_token_id, pad_token_id, mask_token_id = 2, 1, 32
            truncation_side = "right"
            def __call__(self, sequences, **kwargs):
                self.sequences, self.options = sequences, kwargs
                return {"input_ids": torch.tensor([[0,5,2,1]] * len(sequences)),
                        "attention_mask": torch.tensor([[1,1,1,0]] * len(sequences))}
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight = torch.nn.Parameter(torch.ones(1)); self.config = types.SimpleNamespace(hidden_size=dimension)
            def forward(self, input_ids, attention_mask, **kwargs):
                self.arguments = kwargs
                hidden = torch.tensor([2.,8.,20.,100.]).reshape(1,4,1).expand(input_ids.shape[0],4,dimension)
                return types.SimpleNamespace(last_hidden_state=hidden, hidden_states=(hidden,))
        tokenizer, model = Tokenizer(), Model()
        module = types.SimpleNamespace(AutoTokenizer=mock.Mock(), AutoModel=mock.Mock(), EsmTokenizer=mock.Mock(), EsmForMaskedLM=mock.Mock())
        for name in ("AutoTokenizer", "EsmTokenizer"): getattr(module,name).from_pretrained.return_value = tokenizer
        for name in ("AutoModel", "EsmForMaskedLM"): getattr(module,name).from_pretrained.return_value = model
        return module, tokenizer, model

    def test_hf_loads_local_frozen_weights_and_mean_features(self):
        module, tokenizer, model = self.fake_transformers()
        with mock.patch.dict(sys.modules, {"transformers": module}):
            adapter = adapters.load_adapter("esm2", "esm2_t6_8M", model_dir=self.root)
        result = adapter.embed_batch(["M", "AC"])
        self.assertEqual(result.shape, (2,320))
        self.assertTrue(torch.equal(result, torch.full((2,320),10.)))
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertTrue(module.AutoModel.from_pretrained.call_args.kwargs["local_files_only"])
        self.assertEqual(tokenizer.options["max_length"], 1024)
        self.assertEqual(adapter.metadata["model_revision"], "unknown")

    def test_saprot_calls_hidden_states_and_interleaves_before_tokenizing(self):
        module, tokenizer, model = self.fake_transformers(480)
        with mock.patch.dict(sys.modules, {"transformers": module}):
            adapter = adapters.load_adapter("saprot", "SaProt_35M_AF2", model_dir=self.root)
        adapter.embed_batch(["MA"], three_di=["DT"])
        self.assertEqual(tokenizer.sequences, ["MdAt"])
        self.assertTrue(model.arguments["output_hidden_states"])
        with self.assertRaises(ValueError): adapter.embed_batch(["MA"])

    def test_native_adapters_dispatch_only_protein_interfaces(self):
        spec = adapters.adapter_spec("protrek", "ProTrek_35M")
        model = mock.Mock(); model.get_repr.return_value = torch.ones(2,1024)
        adapter = adapters.ProteinAdapter(spec, model, object(), "cpu", "float32")
        adapter.embed_batch(["AC", "M"])
        model.get_repr.assert_called_once_with(["AC", "M"], batch_size=2, verbose=False)
        self.assertFalse(model.get_text_repr.called)
        self.assertFalse(model.get_structure_repr.called)
        spec = adapters.adapter_spec("protst", "esm2")
        packed = types.SimpleNamespace(residue_feature=torch.ones(3,2)); packed.to = lambda device: packed
        protein_class = mock.Mock(); protein_class.pack.return_value = packed
        model = mock.Mock(return_value={"graph_feature": torch.ones(2,512)})
        adapter = adapters.ProteinAdapter(spec, model, object(), "cpu", "float32", protein_class=protein_class)
        adapter.embed_batch(["AC", "M"])
        self.assertEqual(protein_class.from_sequence.call_count,2)
        self.assertEqual(model.call_count,1)
        with self.assertRaises(ValueError): adapter.embed_batch(["AC"], three_di=["DT"])

    def test_proteindt_uses_pooler_projection_and_spaced_sequence(self):
        _, tokenizer, _ = self.fake_transformers(1024)
        model = mock.Mock(return_value={"pooler_output": torch.full((2,1024), 7.)})
        projection = mock.Mock(return_value=torch.full((2,256), 11.))
        adapter = adapters.ProteinAdapter(adapters.adapter_spec("proteindt", "InfoNCE"), model, tokenizer, "cpu", "float32", projection)
        result = adapter.embed_batch(["AC", "M"])
        self.assertEqual(tokenizer.sequences,["A C", "M"])
        self.assertEqual(tokenizer.options["max_length"],512)
        self.assertTrue(torch.equal(projection.call_args.args[0], torch.full((2,1024),7.)))
        self.assertTrue(torch.equal(result,torch.full((2,256),11.)))

    def test_protrek_loads_only_protein_prefix_with_strict_keys(self):
        directory = self.root / "checkout/model/ProTrek"; directory.mkdir(parents=True)
        (self.root / "esm2_config").mkdir()
        (directory / "protein_encoder.py").write_text('''import torch
class ProteinEncoder(torch.nn.Module):
    def __init__(self, config_path, out_dim, load_pretrained):
        super().__init__()
        assert load_pretrained is False
        self.weight = torch.nn.Parameter(torch.zeros(out_dim))
        self.tokenizer = object()
    def get_repr(self, proteins, batch_size, verbose):
        return self.weight.unsqueeze(0).expand(len(proteins), -1)
''')
        checkpoint = self.root / "weights.pt"
        torch.save({"model":{"1.weight":torch.full((1024,),3.), "2.text":torch.ones(1)}}, checkpoint)
        adapter = adapters.load_adapter("protrek", "ProTrek_35M", model_dir=self.root, checkout=self.root / "checkout")
        self.assertTrue(torch.equal(adapter.embed_batch(["AC"]),torch.full((1,1024),3.)))
        self.assertEqual(adapter.metadata["pooling"],"cls_projection_l2")
        torch.save({"model":{"1.wrong":torch.ones(1)}},checkpoint)
        with self.assertRaises(RuntimeError): adapters.load_adapter("protrek", "ProTrek_35M", model_dir=self.root, checkout=self.root / "checkout")

    def test_protst_local_loader_rebuilds_only_mapping_buffer(self):
        class NativeProtBert(torch.nn.Module):
            def __init__(self, path, output_dim):
                super().__init__()
                self.base, self.tokenizer = self.load_weight(path)
                self.weight = torch.nn.Parameter(torch.zeros(output_dim))
                self.register_buffer("mapping", torch.tensor([7,8]))
        source = self.root / "protst"; source.mkdir()
        (source / "model.py").write_text("# toy source\n")
        (source / "data.py").write_text("# toy data\n")
        module = types.SimpleNamespace(PretrainProtBert=NativeProtBert)
        data = types.SimpleNamespace(Protein=object, __file__=str(source / "data.py"))
        transformers = types.SimpleNamespace(BertModel=mock.Mock(), BertTokenizer=mock.Mock())
        transformers.BertModel.from_pretrained.return_value = object()
        transformers.BertTokenizer.from_pretrained.return_value = object()
        checkpoint = self.root / "protst.pth"
        torch.save({"model":{"protein_model.weight":torch.ones(512),"protein_model.mapping":torch.tensor([0]),"text_model.weight":torch.zeros(1)}},checkpoint)
        with mock.patch.object(adapters,"_import_protst",return_value=(module,data,self.root)), mock.patch.dict(sys.modules,{"transformers":transformers}):
            model, _, _, _, _ = adapters._load_protst("protbert",self.root,checkpoint,self.root,self.root)
        self.assertTrue(torch.equal(model.mapping,torch.tensor([7,8])))
        self.assertTrue(torch.equal(model.weight,torch.ones(512)))
        self.assertTrue(transformers.BertModel.from_pretrained.call_args.kwargs["local_files_only"])
        torch.save({"model":{"protein_model.unexpected":torch.ones(1)}},checkpoint)
        with mock.patch.object(adapters,"_import_protst",return_value=(module,data,self.root)), mock.patch.dict(sys.modules,{"transformers":transformers}):
            with self.assertRaisesRegex(ValueError,"incomplete"):adapters._load_protst("protbert",self.root,checkpoint,self.root,self.root)

    def test_proteindt_local_loader_loads_both_protein_and_projection(self):
        _, tokenizer, _ = self.fake_transformers(1024)
        class Bert(torch.nn.Module):
            def __init__(self, config):
                super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1))
            def forward(self, input_ids, attention_mask):
                return {"pooler_output":torch.ones(input_ids.shape[0],1024)}
        transformers = types.SimpleNamespace(BertConfig=mock.Mock(),BertModel=Bert,BertTokenizer=mock.Mock())
        transformers.BertConfig.from_pretrained.return_value = types.SimpleNamespace(hidden_size=1024)
        transformers.BertTokenizer.from_pretrained.return_value = tokenizer
        torch.save({"weight":torch.ones(1),"embeddings.position_ids":torch.arange(2)},self.root / "protein_model.pth")
        torch.save({"weight":torch.zeros(256,1024),"bias":torch.full((256,),2.)},self.root / "protein2latent_model.pth")
        with mock.patch.dict(sys.modules,{"transformers":transformers}):
            adapter=adapters.load_adapter("proteindt","InfoNCE",model_dir=self.root,backbone_dir=self.root)
        self.assertTrue(torch.equal(adapter.model.weight,torch.ones(1)))
        self.assertTrue(torch.equal(adapter.embed_batch(["AC","M"]),torch.full((2,256),2.)))
        self.assertFalse(adapter.projection.training)
        self.assertIn("checkpoint/protein2latent_model.pth",adapter.source_files)

    def test_embedding_cli_execute_uses_cache_writer_and_pins_input_resources(self):
        spec=importlib.util.spec_from_file_location("embed_cli_test",ROOT / "scripts/embed_proteins.py")
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        (self.root / "configs").mkdir();(self.root / "configs/project.toml").write_text("")
        (self.root / "pyproject.toml").write_text("")
        fasta=self.root / "toy.fasta";fasta.write_text(">B\nAC\n>A\nM\n")
        accs=self.root / "toy.txt";accs.write_text("B\nA\n")
        fake=types.SimpleNamespace(metadata={"pooling":"mean"},source_files={"model/config.json":self.root / "config.json"},
                                   embed_batch=lambda sequences,three_di=None:torch.ones(len(sequences),320))
        from fureton.models.cache import write_cache, load_cache
        writer=mock.Mock(wraps=write_cache)
        args=["--project-root",str(self.root),"--family","esm2","--model","esm2_t6_8M","--model-dir",str(self.root),
              "--fasta",str(fasta),"--accessions",str(accs),"--execute"]
        with mock.patch.object(cli,"load_adapter",return_value=fake),mock.patch.dict(sys.modules,{"fureton.models.cache":types.SimpleNamespace(write_cache=writer)}),mock.patch("builtins.print"):
            self.assertEqual(cli.main(args),0)
        self.assertEqual(writer.call_args.args[1],["A","B"])
        metadata=writer.call_args.args[3]
        self.assertEqual(metadata["model_revision"],"unknown")
        self.assertTrue(metadata["new_inference"])
        self.assertIn("fasta",metadata["inputs"])
        self.assertIn("src/fureton/models/pooling.py",metadata["code_resources"])
        cache=load_cache(self.root / "local/embeddings/proteins.npz")
        self.assertEqual(cache.accessions,("A","B"))
        self.assertEqual(cache.embeddings.shape,(2,320))
        self.assertEqual(cache.metadata["sequence_source"]["fasta"],metadata["inputs"]["fasta"])

    def test_fixed_environment_rejects_optional_attention(self):
        fake_torch = types.SimpleNamespace(__version__="2.11.0+cu126",version=types.SimpleNamespace(cuda="12.6"),cuda=types.SimpleNamespace(is_available=lambda:True))
        modules = {"esm":types.SimpleNamespace(__version__="3.4.1"),"torch":fake_torch,"transformers":types.SimpleNamespace(__version__="4.57.6")}
        with mock.patch.dict(sys.modules,modules), mock.patch.object(esmc.sys,"version_info",(3,12,14)), mock.patch.object(esmc.importlib.util,"find_spec",return_value=None):
            self.assertTrue(esmc.validate_environment()["pass"])
        with mock.patch.dict(sys.modules,modules), mock.patch.object(esmc.sys,"version_info",(3,12,14)), mock.patch.object(esmc.importlib.util,"find_spec",side_effect=lambda name: object() if name=="flash_attn" else None):
            with self.assertRaisesRegex(RuntimeError,"optional attention"):esmc.validate_environment()

    @unittest.skipUnless(importlib.util.find_spec("safetensors") is not None, "optional safetensors not installed")
    def test_checkpoint_probe_compares_actual_tiny_safetensors(self):
        from safetensors.torch import save_file
        keys = ["embed.weight", "transformer.norm.weight"]
        for layer in [0,1]:
            keys.extend([f"transformer.blocks.{layer}.attn.layernorm_qkv.weight",f"transformer.blocks.{layer}.ffn.fc1_weight",f"transformer.blocks.{layer}.ffn.fc2_weight"])
        state = {key:torch.arange(32,dtype=torch.float32).reshape(2,16) for key in keys}
        save_file({"esmc."+key:value for key,value in state.items()},str(self.root / "model.safetensors"))
        model = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=2),state_dict=lambda:state)
        self.assertEqual(esmc.checkpoint_probes(model,self.root)["probe_count"],8)
        state[keys[-1]][0,0] = -1
        with self.assertRaisesRegex(ValueError,"probe mismatch"):esmc.checkpoint_probes(model,self.root)


if __name__ == "__main__":
    unittest.main()

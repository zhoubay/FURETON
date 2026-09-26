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
sys.path.insert(0,str(ROOT / "src"))
from fureton.text import generation

try:
    import torch
except ImportError:
    torch = None


class GenerationPolicyTests(unittest.TestCase):
    def test_all_recipes_use_distinct_inputs_and_fixed_greedy_decoding(self):
        for name in generation.METHODS:
            recipe = generation.generation_recipe(name,ROOT)
            self.assertEqual(recipe["decoding"],{"do_sample":False,"num_beams":1,"max_new_tokens":256})
            self.assertEqual(recipe["historical_model_revision"],"unknown")
        self.assertEqual(generation.generation_recipe("evolla")["protein_max_length_residues"],1024)
        self.assertEqual(generation.generation_recipe("prot2text_v2")["sequence_max_length_residues"],1024)
        self.assertEqual(generation.generation_recipe("instructbiomol")["llama_max_length_tokens"],450)

    def test_evolla_structure_alignment_matches_its_wrapper(self):
        self.assertEqual(generation.prepare_proteins("evolla",["ACD","MK"],["t","uvwx"]),
                         [{"aa_seq":"ACD","foldseek":"t##"},{"aa_seq":"MK","foldseek":"uv"}])
        with self.assertRaises(ValueError): generation.prepare_proteins("evolla",["A"],None)
        with self.assertRaises(ValueError): generation.prepare_proteins("evolla",["A"],[" "])

    def test_prot2text_truncates_residues_before_special_tokens(self):
        self.assertEqual(len(generation.prepare_proteins("prot2text_v2",["M"*1030])[0]),1024)
        with self.assertRaises(ValueError): generation.prepare_proteins("prot2text_v2",["M"],["a"])

    def test_instructbiomol_requires_aligned_saprot_tokens(self):
        self.assertEqual(generation.prepare_proteins("instructbiomol",["MA"],["DT"]),(["MA"],["MdAt"]))
        for structural in (None,["D"],["D "]):
            with self.assertRaises(ValueError): generation.prepare_proteins("instructbiomol",["MA"],structural)

    def test_evolla_postprocessing_extracts_assistant_content(self):
        self.assertEqual(generation.postprocess_evolla("prompt assistant\n\n Function. "),"Function.")
        self.assertEqual(generation.postprocess_evolla("prompt<|eot_id|> Function. "),"Function.")
        self.assertEqual(generation.postprocess_evolla("  Function.  "),"Function.")

    def test_cli_preview_needs_no_framework_or_payload(self):
        command = [sys.executable,*(["-S"] if sys.version_info >= (3, 11) else []),str(ROOT / "scripts/generate_descriptions.py"),"--method","evolla",
                   "--model-dir","/absent/model","--processor-dir","/absent/processor","--three-di","/absent/3di.json"]
        result = subprocess.run(command,cwd=tempfile.gettempdir(),capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        value = json.loads(result.stdout)
        self.assertFalse(value["will_execute"])
        self.assertFalse(value["will_write"])
        self.assertEqual(value["recipe"]["decoding"]["max_new_tokens"],256)

    def test_cli_rejects_public_outputs_and_incomplete_asset_specs(self):
        for args in (["--output","data/generated.jsonl"], ["--output","local/../elsewhere.jsonl"], []):
            command = [sys.executable,*(["-S"] if sys.version_info >= (3, 11) else []),str(ROOT / "scripts/generate_descriptions.py"),
                       "--method","prot2text_v2","--model-dir","/absent/model",*args]
            result = subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,1,result.stdout+result.stderr)


@unittest.skipIf(torch is None,"optional torch not installed")
class GeneratorAdapterTests(unittest.TestCase):
    class Batch(dict):
        def to(self,device): return self

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "config.json").write_text("{}")

    def tearDown(self): self.temporary.cleanup()

    def test_evolla_calls_processor_and_greedy_generation(self):
        processor = mock.Mock()
        processor.return_value = self.Batch(input_ids=torch.ones((2,4),dtype=torch.long))
        processor.tokenizer.pad_token_id = 0
        processor.batch_decode.return_value = ["assistant\n\n one", "assistant\n\n two"]
        model = mock.Mock()
        adapter = generation.TextGenerator("evolla",generation.generation_recipe("evolla"),model,"cpu","float32",processor=processor)
        self.assertEqual(adapter.generate_batch(["MA","GK"],["x","abcd"]),["one","two"])
        self.assertEqual(processor.call_args.kwargs["proteins"],[{"aa_seq":"MA","foldseek":"x#"},{"aa_seq":"GK","foldseek":"ab"}])
        self.assertEqual(processor.call_args.kwargs["messages_list"][0][1]["content"],"What is the function of this protein?")
        self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"],256)
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(model.generate.call_args.kwargs["num_beams"],1)

    def prot2text_fixture(self):
        esm = mock.Mock(return_value=self.Batch(input_ids=torch.tensor([[0,5,6,2]]),attention_mask=torch.ones(1,4,dtype=torch.long)))
        llama = mock.Mock()
        llama.apply_chat_template.return_value = self.Batch(input_ids=torch.tensor([[8,128003,128003,128003,128003]]),attention_mask=torch.ones(1,5,dtype=torch.long))
        llama.batch_decode.return_value = ["  Function description.  "]
        model = mock.Mock();model.generate.return_value = torch.tensor([[1,2]])
        adapter = generation.TextGenerator("prot2text_v2",generation.generation_recipe("prot2text_v2"),model,"cpu","float32",esm_tokenizer=esm,llama_tokenizer=llama)
        return adapter,model,esm,llama

    def test_prot2text_placeholder_alignment_and_generation_arguments(self):
        adapter,model,esm,llama = self.prot2text_fixture()
        self.assertEqual(adapter.generate_batch(["MA"]),["Function description."])
        conversation = llama.apply_chat_template.call_args.args[0][0]
        self.assertEqual(conversation[1]["content"].count("<|reserved_special_token_1|>"),4)
        self.assertTrue(conversation[0]["content"].endswith("professional language. "))
        options = model.generate.call_args.kwargs
        self.assertEqual((options["eos_token_id"],options["pad_token_id"],options["num_beams"],options["max_new_tokens"]),(128009,128002,1,256))
        self.assertFalse(options["do_sample"])
        self.assertTrue(torch.equal(options["protein_attention_mask"],torch.ones(1,4,dtype=torch.long)))

    def test_prot2text_rejects_misaligned_tokens_before_generation(self):
        adapter,model,esm,llama = self.prot2text_fixture()
        llama.apply_chat_template.return_value["input_ids"][0,1] = 9
        with self.assertRaisesRegex(ValueError,"placeholders"): adapter.generate_batch(["MA"])
        model.generate.assert_not_called()
        adapter,model,esm,llama = self.prot2text_fixture()
        esm.return_value["attention_mask"][0,3] = 0
        with self.assertRaisesRegex(ValueError,"ESM token count"): adapter.generate_batch(["MA"])
        model.generate.assert_not_called()

    def test_instructbiomol_dispatch_keeps_order_motif_indices_and_no_labels(self):
        model = mock.Mock();model.generate.return_value = ["  A function  ","Other function"]
        adapter = generation.TextGenerator("instructbiomol",generation.generation_recipe("instructbiomol"),model,"cpu","float32",motifs=("MA","K","A"))
        self.assertEqual(adapter.generate_batch(["MA","GK"],["DT","AB"]),["A function","Other function"])
        batch,inputs,target = model.generate.call_args.args
        self.assertEqual(batch,(["MA","GK"],["MdAt","GaKb"]))
        self.assertEqual(inputs["input_enc_fps"],[[0,2],[1]])
        self.assertEqual(inputs["target_seqs"],["",""])
        self.assertEqual(target,"text")
        self.assertFalse(model.llama_model.generation_config.do_sample)
        self.assertEqual(model.generate.call_args.kwargs,{"num_beams":1,"max_new_tokens":256})

    def test_evolla_loader_requires_local_assets_and_processor_limits(self):
        processor = mock.Mock(protein_max_length=1024,text_max_length=512)
        model = torch.nn.Linear(1,1)
        hf = types.SimpleNamespace(AutoModelForCausalLM=object(),AutoTokenizer=object(),
            EvollaProcessor=mock.Mock(),EvollaForProteinText2Text=mock.Mock())
        hf.EvollaProcessor.from_pretrained.return_value = processor
        hf.EvollaForProteinText2Text.from_pretrained.return_value = model
        with mock.patch.dict(sys.modules,{"transformers":hf}):
            adapter = generation.load_generator("evolla",assets={"model_dir":self.root,"processor_dir":self.root},dtype="float32")
            self.assertTrue(hf.EvollaProcessor.from_pretrained.call_args.kwargs["local_files_only"])
            self.assertTrue(hf.EvollaForProteinText2Text.from_pretrained.call_args.kwargs["local_files_only"])
            self.assertFalse(adapter.model.training)
            self.assertTrue(all(not p.requires_grad for p in adapter.model.parameters()))
            processor.protein_max_length = 512
            with self.assertRaisesRegex(ValueError,"processor must"): generation.load_generator("evolla",assets={"model_dir":self.root,"processor_dir":self.root})

    def test_prot2text_loader_checks_special_tokens_and_left_padding(self):
        model = torch.nn.Linear(1,1);model.config = types.SimpleNamespace(placeholder_id=128003)
        esm = mock.Mock();llama = mock.Mock(pad_token_id=128002)
        llama.convert_tokens_to_ids.return_value = 128003
        hf = types.SimpleNamespace(AutoModelForCausalLM=mock.Mock(),AutoTokenizer=mock.Mock())
        hf.AutoModelForCausalLM.from_pretrained.return_value = model
        hf.AutoTokenizer.from_pretrained.side_effect = [esm,llama]
        with mock.patch.dict(sys.modules,{"transformers":hf}):
            adapter = generation.load_generator("prot2text_v2",assets={k:self.root for k in ("model_dir","esm_tokenizer_dir","llama_tokenizer_dir")})
        self.assertEqual(adapter.llama_tokenizer.padding_side,"left")
        self.assertTrue(hf.AutoModelForCausalLM.from_pretrained.call_args.kwargs["trust_remote_code"])
        for call in hf.AutoTokenizer.from_pretrained.call_args_list:
            self.assertTrue(call.kwargs["local_files_only"])

    def test_instructbiomol_loader_reuses_native_methods_and_requires_decoder_weights(self):
        from fureton.text import generation_instructbiomol as ibm
        instances = []
        class NativeModel(torch.nn.Module):
            def __new__(cls):
                obj = super().__new__(cls);instances.append(obj);return obj
            def generate(self,*args,**kwargs): return ["native"]
        class NativeEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__();self.encoder,self.tokenizer = self.init_encoder()
            def get_dim(self): return self.encoder.config.hidden_size
        class Projection(torch.nn.Module):
            def forward(self,*args): return "native_projector"
        class Llama(torch.nn.Module):
            def __init__(self,config):
                super().__init__();self.weight=torch.nn.Parameter(torch.zeros(2));self.config=config
                self.generation_config=types.SimpleNamespace(do_sample=True)
        base = torch.nn.Linear(2,2);base.config=types.SimpleNamespace(hidden_size=2)
        tokenizer = types.SimpleNamespace(eos_token="eos",truncation_side="right")
        hf = types.SimpleNamespace(AutoTokenizer=mock.Mock(),EsmModel=mock.Mock(),EsmTokenizer=mock.Mock(),
                                  LlamaConfig=mock.Mock(),LlamaForCausalLM=Llama)
        hf.AutoTokenizer.from_pretrained.return_value=tokenizer
        hf.EsmTokenizer.from_pretrained.return_value=tokenizer
        hf.EsmModel.from_pretrained.side_effect=lambda *a,**kw: base
        hf.LlamaConfig.from_pretrained.return_value=types.SimpleNamespace(hidden_size=2)
        (self.root/"pytorch_model.bin").write_bytes(b"toy")
        (self.root/"code").mkdir()
        recipe = {**generation.generation_recipe("instructbiomol"),"projector_hidden_size":8,
                  "projector_encoder_layers":1,"projector_decoder_layers":1,"projector_num_protein_tokens":3,"num_protein_motifs":5}
        paths={k:self.root for k in ("checkout","model_dir","esm_model_dir","saprot_model_dir")}
        def weights(*args,**kwargs):
            result=dict(instances[-1].state_dict())
            result["llama_model.weight"]=torch.full((2,),3.)
            result["enc_proj_dict.mol_enc.ignored"]=torch.ones(1)
            return {k:v for k,v in result.items() if not k.startswith("enc_proj_dict.prot_enc.input_encoder_")}
        modules=(types.SimpleNamespace(UniModel=NativeModel),
                 types.SimpleNamespace(Protein1dEncoder=NativeEncoder,Protein3dEncoder=NativeEncoder),
                 types.SimpleNamespace(EncoderProjector=Projection))
        with mock.patch.dict(sys.modules,{"transformers":hf}), mock.patch.object(ibm,"_native_modules",return_value=modules), mock.patch.object(torch,"load",side_effect=weights):
            model,evidence,_=ibm.load_protein_generator(paths,recipe,torch.device("cpu"),torch.float32)
            self.assertEqual(model.generate(),["native"])
            self.assertEqual(set(model.enc_proj_dict),{"prot_enc"})
            self.assertEqual(model.enc_proj_dict["prot_enc"].query_tokens.shape,(1,2,8))
            self.assertTrue(torch.equal(model.llama_model.weight,torch.full((2,),3.)))
            self.assertFalse(model.llama_model.generation_config.do_sample)
            with mock.patch.object(torch,"load",return_value={"enc_proj_dict.mol_enc.only":torch.ones(1)}):
                with self.assertRaisesRegex(ValueError,"misses decoder"): ibm.load_protein_generator(paths,recipe,torch.device("cpu"),torch.float32)

    def test_cli_execute_writes_real_description_and_metadata_files_with_fake_model(self):
        try:
            from fureton.text.descriptions import read_descriptions
        except ImportError:
            self.skipTest("description writer is being integrated")
        name="generation_cli_fixture"
        spec=importlib.util.spec_from_file_location(name,ROOT/"scripts/generate_descriptions.py")
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        (self.root/"configs").mkdir()
        (self.root/"pyproject.toml").write_text("# toy")
        (self.root/"configs/project.toml").write_text('[project]\nname="FURETON"\n')
        (self.root/"configs/text_generation.json").write_bytes((ROOT/"configs/text_generation.json").read_bytes())
        (self.root/"seq.fasta").write_text(">B\nMA\n>A\nGK\n")
        (self.root/"ids.txt").write_text("B\nA\n")
        fake=types.SimpleNamespace(metadata={"new_generation":True,"historical_generation_reproduction_claimed":False},
                                   source_files={"model/config.json":self.root/"config.json"})
        fake.generate_batch=mock.Mock(side_effect=lambda seqs,three_di=None:["Description of "+s for s in seqs])
        args=["--method","prot2text_v2","--model-dir",str(self.root),"--esm-tokenizer-dir",str(self.root),
              "--llama-tokenizer-dir",str(self.root),"--project-root",str(self.root),"--fasta","seq.fasta",
              "--accessions","ids.txt","--output","local/new.jsonl","--execute"]
        with mock.patch.object(cli,"load_generator",return_value=fake), mock.patch("builtins.print"):
            self.assertEqual(cli.main(args),0)
            self.assertEqual(cli.main(args),1)
        self.assertEqual(read_descriptions(self.root/"local/new.jsonl"),{"A":"Description of GK","B":"Description of MA"})
        metadata=json.loads((self.root/"local/new.metadata.json").read_text())
        self.assertEqual(metadata["model_revision"],"unknown")
        self.assertTrue(metadata["inputs"]["fasta"]["sha256"])
        self.assertTrue(metadata["descriptions"]["sha256"])


if __name__ == "__main__": unittest.main()

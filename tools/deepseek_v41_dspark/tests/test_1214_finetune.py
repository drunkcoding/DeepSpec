"""CPU integration regression tests for DeepSeek-V4.1-Flash-1214 block8 MTP/DSpark fine-tuning.

Runs entirely on CPU with a real miniature block_size=8 model; no external checkpoints,
network, or GPU operations. Only the trainer's stock print helpers are redirected to
`print` because they touch `torch.cuda` / an uninitialized process group.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "tools" / "deepseek_v41_dspark" / "scripts"
for _path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from deepspec.modeling.dspark.deepseek_v41 import (  # noqa: E402
    DeepSeekV41DSparkModel,
    build_draft_config,
)
from deepspec.modeling.dspark.loss import compute_dspark_loss  # noqa: E402
from deepspec.trainer import dspark_trainer as dspark_trainer_module  # noqa: E402
from deepspec.trainer.dflash2_trainer import load_target_embed_and_head_fast  # noqa: E402
from deepspec.trainer.dspark_trainer import DeepSeekV41DSparkTrainer  # noqa: E402
from deepspec.trainer.mtp_loader import is_f32_mtp_key, load_mtp_sidecar  # noqa: E402
from deepspec.utils import BF16Optimizer  # noqa: E402
from deepspec.utils.metrics import reset as reset_metrics  # noqa: E402
import extract_bundled_dspark_1214 as extract_mod  # noqa: E402
import path1_frozen_expert_mtp as path1_mod  # noqa: E402
import path2_full_mxfp4_mtp as path2_mod  # noqa: E402

SIDECAR_LOCK = "deepseek-v4.1-flash-1214"
PIPELINE_SCRIPT = SCRIPTS_DIR / "run_dsv41_dspark_pipeline.sh"

# Miniature block_size=8 geometry from extract_bundled_dspark_1214.py self-test.
MINI_MODEL_ARGS = {
    "vocab_size": 256,
    "hidden_size": 64,
    "num_draft_layers": 3,
    "num_target_layers": 40,
    "target_layer_ids": [36, 37, 38],
    "num_attention_heads": 8,
    "kv_latent_dim": 64,
    "qk_rope_head_dim": 16,
    "rope_in_place": True,
    "rope_interleaved": True,
    "use_attn_sink": True,
    "q_lora_rank": 32,
    "o_lora_rank_per_group": 32,
    "o_num_groups": 2,
    "sliding_window": 32,
    "max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-20,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "ffn_type": "moe",
    "moe_intermediate_size": 32,
    "num_routed_experts": 4,
    "num_experts_per_tok": 2,
    "num_shared_experts": 1,
    "router_scoring_func": "sqrtsoftplus",
    "routed_scaling_factor": 1.5,
    "swiglu_limit": 10.0,
    "block_size": 8,
    "mask_token_id": 250,
    "num_anchors": 4,
    "markov_rank": 16,
    "markov_head_type": "vanilla",
    "confidence_head_alpha": 1.0,
    "confidence_head_with_markov": True,
    "confidence_head_type": "linear",
}


class _MiniFixtureBase(unittest.TestCase):
    @staticmethod
    def _write_sidecar(directory, tensors, metadata, config):
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in tensors.items()},
            str(directory / "model.safetensors"),
            metadata=metadata,
        )
        (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.tmpdir = pathlib.Path(cls._tmp.name)

        orig_local = dspark_trainer_module.print_on_local_main
        orig_global = dspark_trainer_module.print_on_global_main
        dspark_trainer_module.print_on_local_main = print
        dspark_trainer_module.print_on_global_main = print

        def _restore_prints():
            dspark_trainer_module.print_on_local_main = orig_local
            dspark_trainer_module.print_on_global_main = orig_global

        cls.addClassCleanup(_restore_prints)

        cls.base_cfg = build_draft_config(target_config=None, model_args=MINI_MODEL_ARGS)
        torch.manual_seed(0)
        ref_model = DeepSeekV41DSparkModel(cls.base_cfg).to(torch.bfloat16)
        for name, param in ref_model.named_parameters():
            if is_f32_mtp_key(name):
                param.data = param.data.float()
        for name, buf in ref_model.named_buffers():
            if is_f32_mtp_key(name):
                buf.data = buf.data.float()

        cls.sidecar_tensors = {
            key: val.detach()
            .to(torch.float32 if is_f32_mtp_key(key) else torch.bfloat16)
            .contiguous()
            .clone()
            for key, val in ref_model.state_dict().items()
            if not key.startswith(("embed_tokens.", "lm_head."))
        }

        config = json.loads(json.dumps(cls.base_cfg.to_dict(), default=str))
        config.pop("_attn_implementation", None)
        config.update(
            {
                "architectures": ["DeepSeekV41DSparkModel"],
                "model_type": "deepseek_v41_dspark",
                "block_size": 8,
                "target_revision_lock": SIDECAR_LOCK,
                "has_embed_tokens": False,
                "tie_word_embeddings": False,
                "torch_dtype": "bfloat16",
                "mtp_finetune_mode": "full",
            }
        )
        cls.sidecar_config = config
        cls.sidecar_metadata = {
            "format": "pt",
            "producer": "test_mini_fixture",
            "dspark_block_size": "8",
            "target_revision_lock": SIDECAR_LOCK,
        }
        cls.sidecar_dir = cls.tmpdir / "sidecar_block8"
        cls._write_sidecar(cls.sidecar_dir, cls.sidecar_tensors, cls.sidecar_metadata, cls.sidecar_config)

        cls.target_dir = cls.tmpdir / "target_native"
        cls.target_dir.mkdir(parents=True, exist_ok=True)
        gen = torch.Generator().manual_seed(123)
        cls.embed_weight = torch.randn(256, 64, generator=gen).to(torch.bfloat16)
        cls.head_weight = torch.randn(256, 64, generator=gen).to(torch.bfloat16)
        save_file(
            {
                "embed.weight": cls.embed_weight.contiguous(),
                "head.weight": cls.head_weight.contiguous(),
            },
            str(cls.target_dir / "model.safetensors"),
        )

    def _sidecar_variant(self, tensors, *, metadata=None, config=None):
        directory = pathlib.Path(tempfile.mkdtemp(dir=self._tmp.name))
        self._write_sidecar(
            directory,
            tensors,
            dict(self.sidecar_metadata) if metadata is None else metadata,
            dict(self.sidecar_config) if config is None else config,
        )
        return directory

    def _build_model(self, mode="full", *, sidecar_dir=None):
        trainer = DeepSeekV41DSparkTrainer.__new__(DeepSeekV41DSparkTrainer)
        trainer.precision_dtype = torch.bfloat16
        model_args = dict(MINI_MODEL_ARGS)
        model_args["mtp_finetune_mode"] = mode
        model_args["pretrained_draft_path"] = str(self.sidecar_dir if sidecar_dir is None else sidecar_dir)
        return trainer._build_draft_model(target_config=None, model_args=model_args)


class TestStrictLoaderAndTrainer(_MiniFixtureBase):
    def setUp(self):
        reset_metrics()

    def tearDown(self):
        reset_metrics()

    def test_native_embed_head_fixture_and_initialize(self):
        emb, head = load_target_embed_and_head_fast(str(self.target_dir), torch.bfloat16)
        self.assertEqual(emb.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(emb, self.embed_weight))
        self.assertTrue(torch.equal(head, self.head_weight))

        model = load_mtp_sidecar(str(self.sidecar_dir), self.base_cfg, precision_dtype=torch.bfloat16)
        self.assertEqual(torch.count_nonzero(model.embed_tokens.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(model.lm_head.weight).item(), 0)
        model.initialize_embeddings_and_head(embed_tokens=emb, lm_head=head, freeze=True)
        self.assertTrue(torch.equal(model.embed_tokens.weight.detach(), self.embed_weight))
        self.assertTrue(torch.equal(model.lm_head.weight.detach(), self.head_weight))
        self.assertFalse(model.embed_tokens.weight.requires_grad)
        self.assertFalse(model.lm_head.weight.requires_grad)

        # Native 1214 embeddings require both `embed.weight` and `head.weight`.
        bad_dir = pathlib.Path(tempfile.mkdtemp(dir=self._tmp.name))
        save_file({"embed.weight": self.embed_weight.contiguous()}, str(bad_dir / "model.safetensors"))
        with self.assertRaises(ValueError):
            load_target_embed_and_head_fast(str(bad_dir), torch.bfloat16)

    def test_strict_load_roundtrips_saved_parameters(self):
        model = load_mtp_sidecar(str(self.sidecar_dir), self.base_cfg, precision_dtype=torch.bfloat16)
        state = model.state_dict()
        self.assertEqual(set(state), set(self.sidecar_tensors) | {"embed_tokens.weight", "lm_head.weight"})
        for key, expected in self.sidecar_tensors.items():
            self.assertEqual(state[key].dtype, expected.dtype, key)
            self.assertTrue(torch.equal(state[key], expected), key)

    def test_both_modes_trainability_and_loaded_values(self):
        for mode in ("frozen_experts", "full"):
            with self.subTest(mode=mode):
                model = self._build_model(mode)
                state = model.state_dict()
                for key, expected in self.sidecar_tensors.items():
                    self.assertTrue(torch.equal(state[key], expected), f"{mode}:{key}")
                n_experts = n_dense = 0
                for name, param in model.named_parameters():
                    if name.startswith(("embed_tokens.", "lm_head.")):
                        self.assertFalse(param.requires_grad, name)
                    elif ".experts." in name:
                        n_experts += 1
                        self.assertEqual(param.requires_grad, mode == "full", name)
                    else:
                        n_dense += 1
                        self.assertTrue(param.requires_grad, name)
                self.assertGreater(n_experts, 0)
                self.assertGreater(n_dense, 0)

    def test_forward_backward_optimizer_and_reload_both_modes(self):
        for mode in ("frozen_experts", "full"):
            with self.subTest(mode=mode):
                torch.manual_seed(7)
                model = self._build_model(mode)
                emb, head = load_target_embed_and_head_fast(str(self.target_dir), torch.bfloat16)
                model.initialize_embeddings_and_head(embed_tokens=emb, lm_head=head, freeze=True)
                model.train()
                pristine = {name: param.detach().clone() for name, param in model.named_parameters()}
                expert_names = [name for name, _ in model.named_parameters() if ".experts." in name]
                target_names = ["embed_tokens.weight", "lm_head.weight"]

                gen = torch.Generator().manual_seed(11)
                input_ids = torch.randint(0, 256, (2, 64), generator=gen)
                target_hidden = torch.randn(2, 64, 3 * 64, generator=gen).to(torch.bfloat16)
                target_last = torch.randn(2, 64, 64, generator=gen).to(torch.bfloat16)
                loss_mask = torch.ones(2, 64, dtype=torch.float32)

                outputs = model(
                    input_ids=input_ids,
                    target_hidden_states=target_hidden,
                    loss_mask=loss_mask,
                    target_last_hidden_states=target_last,
                )
                loss = compute_dspark_loss(
                    outputs=outputs,
                    loss_decay_gamma=1.0,
                    ce_loss_alpha=1.0,
                    l1_loss_alpha=0.5,
                    confidence_head_alpha=1.0,
                )
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()

                any_nonzero_grad = False
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        if param.grad is not None:
                            self.assertTrue(torch.isfinite(param.grad).all().item(), name)
                            any_nonzero_grad = any_nonzero_grad or bool(
                                torch.count_nonzero(param.grad).item()
                            )
                    else:
                        self.assertIsNone(param.grad, name)
                self.assertTrue(any_nonzero_grad)
                for name in target_names:
                    self.assertIsNone(model.get_parameter(name).grad, name)

                optimizer = BF16Optimizer(
                    model,
                    lr=5e-2,
                    total_steps=10,
                    warmup_ratio=0.1,
                    weight_decay=0.0,
                )
                optimizer.step()

                self.assertTrue(
                    (model.get_parameter("main_proj.weight").detach() != pristine["main_proj.weight"])
                    .any()
                    .item()
                )
                for name in target_names:
                    self.assertTrue(torch.equal(model.get_parameter(name).detach(), pristine[name]), name)
                changed_experts = [
                    name
                    for name in expert_names
                    if not torch.equal(model.get_parameter(name).detach(), pristine[name])
                ]
                if mode == "frozen_experts":
                    self.assertEqual(changed_experts, [])
                else:
                    self.assertGreater(len(changed_experts), 0)

                updated = {
                    key: val.detach().cpu().contiguous()
                    for key, val in model.state_dict().items()
                    if not key.startswith(("embed_tokens.", "lm_head."))
                }
                reload_dir = self._sidecar_variant(updated)
                reloaded = load_mtp_sidecar(str(reload_dir), self.base_cfg, precision_dtype=torch.bfloat16)
                reloaded_state = reloaded.state_dict()
                self.assertEqual(
                    set(reloaded_state),
                    set(updated) | {"embed_tokens.weight", "lm_head.weight"},
                )
                for key, expected in updated.items():
                    self.assertTrue(torch.equal(reloaded_state[key], expected), key)

    def test_strict_load_rejects_missing_and_extra_keys(self):
        missing_key = "layers.0.attn.wkv.weight"
        self.assertIn(missing_key, self.sidecar_tensors)
        missing = {k: v for k, v in self.sidecar_tensors.items() if k != missing_key}
        missing_dir = self._sidecar_variant(missing)
        with self.assertRaises(ValueError) as cm:
            load_mtp_sidecar(str(missing_dir), self.base_cfg, precision_dtype=torch.bfloat16)
        self.assertIn("Missing", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            self._build_model("full", sidecar_dir=missing_dir)
        self.assertIn("Missing", str(cm.exception))

        extra = dict(self.sidecar_tensors)
        extra["unexpected.weight"] = torch.zeros(1, dtype=torch.bfloat16)
        extra_dir = self._sidecar_variant(extra)
        with self.assertRaises(ValueError) as cm:
            load_mtp_sidecar(str(extra_dir), self.base_cfg, precision_dtype=torch.bfloat16)
        self.assertIn("Unexpected", str(cm.exception))

    def _assert_strict_error(self, metadata, config, expected):
        directory = self._sidecar_variant(self.sidecar_tensors, metadata=metadata, config=config)
        with self.assertRaises(ValueError) as cm:
            load_mtp_sidecar(str(directory), self.base_cfg, precision_dtype=torch.bfloat16)
        self.assertIn(expected, str(cm.exception))

    def test_strict_load_rejects_missing_or_malformed_metadata(self):
        base_cfg = dict(self.sidecar_config)
        base_meta = dict(self.sidecar_metadata)

        no_lock_cfg = dict(base_cfg)
        no_lock_cfg.pop("target_revision_lock", None)
        no_lock_meta = dict(base_meta)
        no_lock_meta.pop("target_revision_lock", None)
        self._assert_strict_error(no_lock_meta, no_lock_cfg, "target_revision_lock")

        no_horizon_cfg = dict(base_cfg)
        no_horizon_cfg.pop("block_size", None)
        no_horizon_cfg.pop("dspark_block_size", None)
        no_horizon_meta = dict(base_meta)
        no_horizon_meta.pop("dspark_block_size", None)
        no_horizon_meta.pop("block_size", None)
        self._assert_strict_error(no_horizon_meta, no_horizon_cfg, "horizon")

        malformed_meta = dict(base_meta)
        malformed_meta.pop("dspark_block_size", None)
        malformed_cfg = dict(base_cfg)
        malformed_cfg["block_size"] = "eight"
        self._assert_strict_error(malformed_meta, malformed_cfg, "Malformed sidecar horizon")

        zero_cfg = dict(base_cfg)
        zero_cfg["block_size"] = 0
        self._assert_strict_error(base_meta, zero_cfg, "must be positive")

        wrong_horizon_cfg = dict(base_cfg)
        wrong_horizon_cfg["block_size"] = 5
        self._assert_strict_error(base_meta, wrong_horizon_cfg, "Wrong horizon")

        wrong_arch_cfg = dict(base_cfg)
        wrong_arch_cfg["architectures"] = ["LlamaForCausalLM"]
        self._assert_strict_error(base_meta, wrong_arch_cfg, "Unexpected sidecar architectures")

        lock_1017_cfg = dict(base_cfg)
        lock_1017_cfg["target_revision_lock"] = "deepseek-v4.1-flash-1017"
        self._assert_strict_error(base_meta, lock_1017_cfg, "Revision lock violation")

    def test_trainer_rejects_missing_sidecar_or_path(self):
        trainer = DeepSeekV41DSparkTrainer.__new__(DeepSeekV41DSparkTrainer)
        trainer.precision_dtype = torch.bfloat16
        base_args = dict(MINI_MODEL_ARGS)
        base_args["mtp_finetune_mode"] = "frozen_experts"

        with self.assertRaises(ValueError):
            trainer._build_draft_model(target_config=None, model_args=dict(base_args))
        with self.assertRaises(FileNotFoundError):
            trainer._build_draft_model(
                target_config=None,
                model_args={**base_args, "pretrained_draft_path": str(self.tmpdir / "does_not_exist")},
            )
        empty_dir = pathlib.Path(tempfile.mkdtemp(dir=self._tmp.name))
        with self.assertRaises(FileNotFoundError):
            trainer._build_draft_model(
                target_config=None,
                model_args={**base_args, "pretrained_draft_path": str(empty_dir)},
            )


class TestKeyMappingAndRevisionLock(unittest.TestCase):
    def test_exact_six_real_names_roundtrip(self):
        pairs = extract_mod.HARDCODED_1214_KEY_MAP
        self.assertEqual(len(pairs), 6)
        for src, dst in pairs:
            self.assertEqual(extract_mod.map_source_key_to_deepspec(src), dst, src)
            self.assertEqual(extract_mod.map_source_key_to_deepspec("model." + src), dst, src)
            self.assertEqual(extract_mod.map_deepspec_key_to_mtp(dst), src, dst)
        extract_mod.validate_key_mapping_rules()

    def test_1017_revision_rejected(self):
        for source in (
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4.1-Flash-20261017",
        ):
            with self.subTest(source=source):
                with self.assertRaises(RuntimeError):
                    extract_mod.verify_1214_revision_lock(source, None)
        self.assertEqual(
            extract_mod.verify_1214_revision_lock("deepseek-ai/DeepSeek-V4.1-Flash-1214", None)[
                "target_revision_lock"
            ],
            SIDECAR_LOCK,
        )


class TestPipelineCliFlags(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)

        # Run a copy of the shell pipeline in an isolated fake repo root so shell argument
        # validation never depends on repo artifacts or touches remote/GPU resources.
        self.fake_repo = self.root / "repo"
        self.pipeline = (
            self.fake_repo / "tools" / "deepseek_v41_dspark" / "scripts" / "run_dsv41_dspark_pipeline.sh"
        )
        self.pipeline.parent.mkdir(parents=True)
        shutil.copy2(PIPELINE_SCRIPT, self.pipeline)

        self.log_path = self.root / "python_calls.tsv"
        bindir = self.root / "bin"
        bindir.mkdir()
        fake_python = bindir / "python3"
        fake_python.write_text(
            "#!/bin/sh\n"
            "{ printf 'CALL'; for a in \"$@\"; do printf '\\t%s' \"$a\"; done; printf '\\n'; } >> \"$FAKE_PY_LOG\"\n",
            encoding="utf-8",
        )
        fake_python.chmod(0o755)
        self.home = self.root / "home"
        self.home.mkdir()
        self.env = os.environ.copy()
        self.env["PATH"] = f"{bindir}{os.pathsep}{self.env.get('PATH', '')}"
        self.env["FAKE_PY_LOG"] = str(self.log_path)
        self.env["HOME"] = str(self.home)

    def _run(self, *args, **env_overrides):
        if self.log_path.exists():
            self.log_path.unlink()
        env = dict(self.env)
        env.update(env_overrides)
        proc = subprocess.run(
            ["bash", str(self.pipeline), *args],
            cwd=str(self.fake_repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        calls = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding="utf-8").splitlines():
                fields = line.split("\t")
                if fields and fields[0] == "CALL":
                    calls.append(fields[1:])
        return proc, calls

    @staticmethod
    def _flag(argv, flag):
        return argv[argv.index(flag) + 1] if flag in argv else None

    @staticmethod
    def _opts(argv):
        return [argv[i + 1] for i, tok in enumerate(argv[:-1]) if tok == "--opts"]

    def test_path1_block8_rolling_flags(self):
        jsonl = self.root / "train.jsonl"
        jsonl.write_text('{"text": "a"}\n{"text": "b"}\n', encoding="utf-8")
        cache = self.root / "cache"
        proc, calls = self._run(
            "--stage",
            "path1_block8",
            "--topology",
            "rolling",
            "--skip-quant",
            TRAIN_JSONL=str(jsonl),
            CACHE_ROOT=str(cache),
            SHARD_SIZE="1",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        extracts = [c for c in calls if c and c[0].endswith("extract_bundled_dspark_1214.py")]
        builds = [c for c in calls if c and c[0].endswith("tap_server_dsv41.py")]
        trains = [c for c in calls if c and c[0] == "train.py"]
        self.assertEqual(len(extracts), 1)
        extract = extracts[0]
        self.assertEqual(extract[1], "extract")
        self.assertEqual(self._flag(extract, "--source-model"), "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(self._flag(extract, "--block-size"), "8")
        self.assertEqual(
            self._flag(extract, "--output-dir"),
            "./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark_block8",
        )
        self.assertEqual(len(builds), 2)
        for idx, call in enumerate(builds):
            self.assertEqual(call[1], "build-rolling-cache")
            self.assertEqual(self._flag(call, "--sample-offset"), str(idx))
            self.assertEqual(self._flag(call, "--max-samples"), "1")
            self.assertTrue(self._flag(call, "--output-dir").endswith(f"shard_{idx:03d}"))
        self.assertEqual(len(trains), 2)
        for idx, call in enumerate(trains):
            self.assertEqual(
                self._flag(call, "--config"),
                "config/dspark/mtp_path1_frozen_experts_block8_dsv41_1214.py",
            )
            opts = self._opts(call)
            self.assertIn("model.target_model_name_or_path=deepseek-ai/DeepSeek-V4.1-Flash-1214", opts)
            self.assertIn(
                "model.pretrained_draft_path=./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark_block8",
                opts,
            )
            self.assertIn(f"data.target_cache_path={cache}/shard_{idx:03d}", opts)
            self.assertIn("data.min_loss_tokens=16", opts)
            self.assertIn("train.num_train_epochs=1", opts)

    def test_path2_block8_disagg_flags_and_invalid_cli(self):
        jsonl = str(self.root / "online.jsonl")
        proc, calls = self._run(
            "--stage",
            "path2_block8",
            "--topology",
            "disagg",
            "--tap-host",
            "10.1.2.3",
            "--tap-port",
            "19999",
            "--train-jsonl",
            jsonl,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        extracts = [c for c in calls if c and c[0].endswith("extract_bundled_dspark_1214.py")]
        trains = [c for c in calls if c and c[0] == "train.py"]
        self.assertEqual(len(extracts), 1)
        self.assertEqual(self._flag(extracts[0], "--block-size"), "8")
        self.assertTrue(self._flag(extracts[0], "--output-dir").endswith("_block8"))
        self.assertEqual(len(trains), 1)
        train = trains[0]
        self.assertEqual(
            self._flag(train, "--config"),
            "config/dspark/mtp_path2_full_mxfp4_block8_dsv41_1214.py",
        )
        opts = self._opts(train)
        self.assertIn(
            "model.pretrained_draft_path=./artifacts/checkpoints/deepseek_v41_flash_1214_bundled_dspark_block8",
            opts,
        )
        self.assertIn("data.target_cache_path=null", opts)
        self.assertIn(f"data.train_jsonl_path={jsonl}", opts)
        self.assertIn("data.online_tap_host=10.1.2.3", opts)
        self.assertIn("data.online_tap_port=19999", opts)
        self.assertFalse([c for c in calls if c and c[0].endswith("tap_server_dsv41.py")])

        bad_cases = [
            (("--stage", "path2_block8", "--topology", "colocated"), "cannot use --topology colocated"),
            (
                (
                    "--stage",
                    "unknown_stage",
                ),
                "Unsupported --stage",
            ),
            (("--bogus-option",), "Unknown argument"),
        ]
        for args, expected in bad_cases:
            with self.subTest(args=args):
                proc, calls = self._run(*args)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(expected, proc.stderr)
                self.assertEqual(calls, [])

    def test_python_pipeline_cli_flags_parse(self):
        ns = extract_mod.build_parser().parse_args(
            [
                "extract",
                "--source-model",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--output-dir",
                "./out",
                "--block-size",
                "8",
            ]
        )
        self.assertEqual((ns.cmd, ns.block_size), ("extract", 8))

        ns = path1_mod.build_parser().parse_args(
            [
                "export-overlay",
                "--checkpoint",
                "ckpt",
                "--upstream-model",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--output-dir",
                "out",
                "--block-size",
                "8",
            ]
        )
        self.assertEqual((ns.cmd, ns.block_size), ("export-overlay", 8))

        ns = path2_mod.build_parser().parse_args(
            [
                "qat-mxfp4",
                "--checkpoint",
                "ckpt",
                "--target-model",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--target-cache",
                "cache",
                "--epochs",
                "1",
                "--output-dir",
                "out",
            ]
        )
        self.assertEqual((ns.cmd, ns.epochs), ("qat-mxfp4", 1))

        ns = path2_mod.build_parser().parse_args(
            [
                "export-full-shards",
                "--checkpoint",
                "ckpt",
                "--upstream-model",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--output-dir",
                "out",
                "--block-size",
                "8",
            ]
        )
        self.assertEqual((ns.cmd, ns.block_size), ("export-full-shards", 8))


if __name__ == "__main__":
    unittest.main()

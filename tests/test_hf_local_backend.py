"""Deterministic unit and guardrail tests for HFLocalBackend and ZeroGPU Space packaging."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from liars_agent.agents.llm_agent import LLMAgent
from liars_agent.contracts import current_contract
from liars_agent.engine.state import LiarsBarEngine
from liars_agent.training.hf_local_backend import (
    HFLocalBackend,
    collect_stop_token_ids,
    resolve_pad_token_id,
    run_torch_generate,
    run_torch_score_bluff,
    slice_completion_at_stop,
)
from liars_agent.training.tinker_backend import ModelResponseError
from liars_agent.ui.app import create_ui, render_table_html
from liars_agent.ui.common import (
    configured_agent_factory,
    resolve_available_ai_choices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    eos_token_id = 248046
    pad_token_id = 248044

    def __init__(self) -> None:
        self.template_calls: list[dict] = []
        self._vocab = {101: '{"p_bluff": 0.42, "action": "PLAY_1_T"}', 102: "extra"}

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        return_dict: bool = False,
    ):
        self.template_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
                "return_dict": return_dict,
            }
        )
        return [1, 2, 3, 4]

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return "".join(self._vocab.get(int(t), "") for t in token_ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "0":
            return [15]
        if text == "1":
            return [16]
        return [99, 100]


class HFLocalBackendTests(unittest.TestCase):
    def test_single_source_of_truth_demo_configs_match_v6_contract(self):
        expected = current_contract("adaptive_v6")
        demo_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "hf_zerogpu_demo.yaml").read_text(encoding="utf-8")
        )
        adapter_meta = json.loads(
            (REPO_ROOT / "configs" / "hf_rl_adapter_metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(demo_cfg["contract"], expected)
        self.assertEqual(adapter_meta["contract"], expected)
        self.assertEqual(demo_cfg["base_model"], adapter_meta["base_model"])
        self.assertEqual(adapter_meta["hf_repo_id"], "FINTERIGION/liars-bar-qwen3.5-9b")

    def test_zerogpu_space_template_guardrails(self):
        req_lines = [
            line.strip()
            for line in (REPO_ROOT / "spaces" / "zerogpu_demo" / "requirements.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        pkgs = [line.split(">=")[0].split("==")[0].split("<")[0].strip().lower() for line in req_lines]
        for forbidden in ("gradio", "spaces", "huggingface_hub", "torch"):
            self.assertNotIn(forbidden, pkgs)
        self.assertIn("transformers", pkgs)
        self.assertIn("peft", pkgs)

        app_src = (REPO_ROOT / "spaces" / "zerogpu_demo" / "app.py").read_text(encoding="utf-8")
        ast.parse(app_src)
        idx_spaces = app_src.index("import spaces")
        idx_torch = app_src.index("import torch")
        idx_tf = app_src.index("from transformers import")
        idx_peft = app_src.index("from peft import")
        self.assertLess(idx_spaces, idx_torch)
        self.assertLess(idx_spaces, idx_tf)
        self.assertLess(idx_spaces, idx_peft)
        self.assertNotIn('device_map="auto"', app_src)
        self.assertNotIn("device_map='auto'", app_src)
        self.assertIn('torch_device="cpu"', app_src)
        self.assertIn("transformers>=5.2.0,<6", req_lines)
        readme_text = (REPO_ROOT / "spaces" / "zerogpu_demo" / "README.md").read_text(encoding="utf-8")
        self.assertIn("sdk_version: 6.33.0", readme_text)

    def test_collect_stop_ids_and_slice_completion(self):
        class FakeTextCfg:
            eos_token_id = 248044

        class FakeCfg:
            eos_token_id = None
            text_config = FakeTextCfg()

        class FakeModel:
            config = FakeCfg()

        tok = FakeTokenizer()
        stop_ids = collect_stop_token_ids(tok, FakeModel())
        self.assertEqual(stop_ids, [248046, 248044])
        self.assertEqual(resolve_pad_token_id(tok, stop_ids), 248044)

        trimmed, reason = slice_completion_at_stop([101, 248046, 248044], stop_ids, max_tokens=10)
        self.assertEqual(trimmed, [101])
        self.assertEqual(reason, "stop")

        # Hitting EOS on the exact final token must still count as "stop".
        trimmed_exact, reason_exact = slice_completion_at_stop([101, 102, 248044], stop_ids, max_tokens=3)
        self.assertEqual(trimmed_exact, [101, 102])
        self.assertEqual(reason_exact, "stop")

        trimmed_len, reason_len = slice_completion_at_stop([101, 102, 103], stop_ids, max_tokens=3)
        self.assertEqual(trimmed_len, [101, 102, 103])
        self.assertEqual(reason_len, "length")

    def test_sample_pickle_boundary_chat_template_and_checkpoint_guard(self):
        tok = FakeTokenizer()
        seen_payloads: list[dict] = []

        def fake_generate(
            prompt_token_ids,
            *,
            num_samples,
            temperature,
            top_p,
            max_tokens,
            seed,
            stop_token_ids,
            pad_token_id,
        ):
            payload = {
                "prompt_token_ids": prompt_token_ids,
                "num_samples": num_samples,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "seed": seed,
                "stop_token_ids": stop_token_ids,
                "pad_token_id": pad_token_id,
            }
            # ZeroGPU IPC requires strictly pickleable primitive arguments & return values.
            pickle.dumps(payload)
            seen_payloads.append(payload)
            out = [
                {"completion_token_ids": [101], "stop_reason": "stop", "latency_ms": 12.5}
                for _ in range(num_samples)
            ]
            pickle.dumps(out)
            return out

        backend = HFLocalBackend(
            base_model="Qwen/Qwen3.5-9B",
            adapter_id="FINTERIGION/liars-bar-qwen3.5-9b",
            tokenizer=tok,
            generate_fn=fake_generate,
            stop_token_ids=[248046, 248044],
            pad_token_id=248044,
        )

        # Checkpoint mismatch must raise rather than silently serving the merged adapter.
        with self.assertRaisesRegex(ValueError, "cannot serve checkpoint"):
            backend.sample([{"role": "user", "content": "hi"}], checkpoint=None)
        with self.assertRaisesRegex(ValueError, "cannot serve checkpoint"):
            backend.sample([{"role": "user", "content": "hi"}], checkpoint="other/adapter")

        res = backend.sample(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
            checkpoint="FINTERIGION/liars-bar-qwen3.5-9b",
            num_samples=1,
            temperature=0.45,
            top_p=0.9,
            max_tokens=256,
            seed=12345,
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].stop_reason, "stop")
        self.assertEqual(res[0].text, '{"p_bluff": 0.42, "action": "PLAY_1_T"}')
        self.assertEqual(tok.template_calls[-1]["enable_thinking"], False)
        self.assertEqual(tok.template_calls[-1]["add_generation_prompt"], True)
        self.assertEqual(seen_payloads[-1]["seed"], 12345)
        self.assertEqual(seen_payloads[-1]["stop_token_ids"], [248046, 248044])

        bad_count_backend = HFLocalBackend(
            base_model="Qwen/Qwen3.5-9B",
            adapter_id="FINTERIGION/liars-bar-qwen3.5-9b",
            tokenizer=tok,
            generate_fn=lambda *a, **kw: [],
        )
        with self.assertRaises(ModelResponseError):
            bad_count_backend.sample(
                [{"role": "user", "content": "hi"}],
                checkpoint="FINTERIGION/liars-bar-qwen3.5-9b",
                num_samples=1,
            )

    def test_run_torch_generate_and_score_bluff_greedy_seeded_and_logits(self):
        class FakeTensor:
            def __init__(self, arr):
                self._arr = np.asarray(arr)

            def tolist(self):
                return self._arr.tolist()

            def float(self):
                return FakeTensor(self._arr.astype(np.float32))

            def __getitem__(self, idx):
                res = self._arr[idx]
                return FakeTensor(res) if isinstance(res, np.ndarray) else FakeTensor(np.asarray(res))

            def item(self):
                return float(self._arr.item())

        seed_calls: list[int] = []
        fork_calls: list[list] = []

        fake_torch = types.ModuleType("torch")
        fake_torch.long = "long"
        fake_torch.device = lambda name: types.SimpleNamespace(type=name, index=None)
        fake_torch.tensor = lambda data, dtype=None, device=None: FakeTensor(data)
        fake_torch.ones_like = lambda t, dtype=None: FakeTensor(np.ones_like(t._arr))
        fake_torch.inference_mode = contextlib.nullcontext
        fake_torch.manual_seed = lambda s: seed_calls.append(int(s))

        @contextlib.contextmanager
        def _fork_rng(devices=None, enabled=True):
            fork_calls.append(list(devices or []))
            yield

        fake_torch.random = types.SimpleNamespace(fork_rng=_fork_rng)
        fake_torch.cuda = types.SimpleNamespace(
            current_device=lambda: 0,
            manual_seed=lambda s: seed_calls.append(int(s)),
        )

        def _log_softmax(t, dim=-1):
            a = t._arr.astype(np.float64)
            m = np.max(a, axis=dim, keepdims=True)
            lse = m + np.log(np.sum(np.exp(a - m), axis=dim, keepdims=True))
            return FakeTensor(a - lse)

        fake_torch.log_softmax = _log_softmax

        class FakeModel:
            def __init__(self):
                self.device = types.SimpleNamespace(type="cpu", index=None)
                self.gen_calls: list[dict] = []
                self.fwd_calls: list[dict] = []

            def generate(self, **kwargs):
                self.gen_calls.append(dict(kwargs))
                prompt = kwargs["input_ids"].tolist()[0]
                n = int(kwargs["num_return_sequences"])
                return FakeTensor([prompt + [101, 248046] for _ in range(n)])

            def __call__(self, **kwargs):
                self.fwd_calls.append(dict(kwargs))
                logits = np.full((1, 1, 20), -10.0, dtype=np.float32)
                logits[0, 0, 15] = 1.0
                logits[0, 0, 16] = 2.0
                return types.SimpleNamespace(logits=FakeTensor(logits))

        model = FakeModel()
        with patch.dict(sys.modules, {"torch": fake_torch}):
            # 1) Greedy decoding (temperature <= 0) with num_samples=3 duplicates 1 sequence and omits temperature/top_p/generator.
            greedy_out = run_torch_generate(
                model,
                [1, 2, 3],
                num_samples=3,
                temperature=0.0,
                top_p=0.9,
                max_tokens=16,
                seed=99,
                stop_token_ids=[248046, 248044],
                pad_token_id=248044,
            )
            self.assertEqual(len(greedy_out), 3)
            self.assertEqual(greedy_out[0]["completion_token_ids"], [101])
            self.assertEqual(greedy_out[0]["stop_reason"], "stop")
            gcall = model.gen_calls[-1]
            self.assertFalse(gcall["do_sample"])
            self.assertEqual(gcall["num_return_sequences"], 1)
            self.assertNotIn("temperature", gcall)
            self.assertNotIn("top_p", gcall)
            self.assertNotIn("generator", gcall)
            self.assertEqual(gcall["eos_token_id"], [248046, 248044])
            self.assertEqual(seed_calls, [])

            # 2) Seeded single-sample sampling uses fork_rng + manual_seed and sets top_k=0 (never generator=).
            sampled_out = run_torch_generate(
                model,
                [1, 2, 3],
                num_samples=1,
                temperature=0.45,
                top_p=0.9,
                max_tokens=16,
                seed=777,
                stop_token_ids=[248046, 248044],
                pad_token_id=248044,
            )
            self.assertEqual(len(sampled_out), 1)
            scall = model.gen_calls[-1]
            self.assertTrue(scall["do_sample"])
            self.assertEqual(scall["temperature"], 0.45)
            self.assertEqual(scall["top_p"], 0.9)
            self.assertEqual(scall["top_k"], 0)
            self.assertNotIn("generator", scall)
            self.assertEqual(seed_calls, [777])
            self.assertEqual(len(fork_calls), 1)

            # 3) Multi-sample sampling does not invoke fork_rng.
            multi_out = run_torch_generate(
                model,
                [1, 2, 3],
                num_samples=2,
                temperature=0.45,
                top_p=0.9,
                max_tokens=16,
                seed=777,
                stop_token_ids=[248046, 248044],
                pad_token_id=248044,
            )
            self.assertEqual(len(multi_out), 2)
            self.assertEqual(len(fork_calls), 1)

            # 4) score_bluff uses logits_to_keep=1 and exact log_softmax.
            scored = run_torch_score_bluff(model, [1, 2, 3], token_id_zero=15, token_id_one=16)
            self.assertEqual(model.fwd_calls[-1]["logits_to_keep"], 1)
            self.assertAlmostEqual(scored["logprob_one"] - scored["logprob_zero"], 1.0, places=5)

    def test_score_bluff_math_and_validation(self):
        tok = FakeTokenizer()

        def fake_score(prompt_token_ids, *, token_id_zero, token_id_one):
            pickle.dumps((prompt_token_ids, token_id_zero, token_id_one))
            self.assertEqual(token_id_zero, 15)
            self.assertEqual(token_id_one, 16)
            out = {"logprob_zero": -1.2, "logprob_one": -0.3, "latency_ms": 8.0}
            pickle.dumps(out)
            return out

        backend = HFLocalBackend(
            base_model="Qwen/Qwen3.5-9B",
            adapter_id="FINTERIGION/liars-bar-qwen3.5-9b",
            tokenizer=tok,
            score_bluff_fn=fake_score,
        )
        with self.assertRaisesRegex(ValueError, "cannot serve checkpoint"):
            backend.score_bluff([{"role": "user", "content": "bluff?"}], checkpoint=None)
        with self.assertRaisesRegex(ValueError, "cannot serve checkpoint"):
            backend.score_bluff([{"role": "user", "content": "bluff?"}], checkpoint="other/adapter")

        scored = backend.score_bluff(
            [{"role": "user", "content": "bluff?"}],
            checkpoint="FINTERIGION/liars-bar-qwen3.5-9b",
        )
        expected_prob = 1.0 / (1.0 + math.exp(-(-0.3 - (-1.2))))
        self.assertAlmostEqual(scored.probability, expected_prob, places=12)
        self.assertEqual(scored.estimated_cost_usd, 0.0)

        bad_backend = HFLocalBackend(
            base_model="Qwen/Qwen3.5-9B",
            adapter_id="FINTERIGION/liars-bar-qwen3.5-9b",
            tokenizer=tok,
            score_bluff_fn=lambda *a, **kw: {"logprob_zero": float("nan"), "logprob_one": -0.5, "latency_ms": 1.0},
        )
        with self.assertRaises(ModelResponseError):
            bad_backend.score_bluff(
                [{"role": "user", "content": "bluff?"}],
                checkpoint="FINTERIGION/liars-bar-qwen3.5-9b",
            )

    def test_llm_agent_tinker_isolation_and_hf_local_contract_enforcement(self):
        hf_meta_path = REPO_ROOT / "configs" / "hf_rl_adapter_metadata.json"

        # Default/Tinker backend must STILL reject HF adapter metadata lacking tinker:// sampler_path.
        with self.assertRaisesRegex(ValueError, "Tinker sampler_path"):
            LLMAgent(
                name="qwen35_9b_lora_rl",
                mode="lora_rl",
                model_version="Qwen/Qwen3.5-9B",
                adapter_path=hf_meta_path,
                method_version="adaptive_v6",
            )

        # Tinker backend must reject dict adapter_path.
        with self.assertRaisesRegex(ValueError, "metadata file path"):
            LLMAgent(
                name="qwen35_9b_lora_rl",
                mode="lora_rl",
                model_version="Qwen/Qwen3.5-9B",
                adapter_path=json.loads(hf_meta_path.read_text(encoding="utf-8")),
                method_version="adaptive_v6",
            )

        tok = FakeTokenizer()
        backend = HFLocalBackend(
            base_model="Qwen/Qwen3.5-9B",
            adapter_id="FINTERIGION/liars-bar-qwen3.5-9b",
            tokenizer=tok,
            generate_fn=lambda *a, **kw: [{"completion_token_ids": [101], "stop_reason": "stop", "latency_ms": 5.0}],
        )
        agent = LLMAgent(
            name="qwen35_9b_lora_rl_balanced_companion",
            mode="lora_rl",
            model_version="Qwen/Qwen3.5-9B",
            adapter_path=hf_meta_path,
            backend=backend,
            method_version="adaptive_v6",
            include_belief_in_select=False,
        )
        self.assertEqual(agent.checkpoint, "FINTERIGION/liars-bar-qwen3.5-9b")

        # Wrong contract must be rejected even on HFLocalBackend.
        bad_meta = json.loads(hf_meta_path.read_text(encoding="utf-8"))
        bad_meta["contract"]["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "contract"):
            LLMAgent(
                name="qwen35_9b_lora_rl",
                mode="lora_rl",
                model_version="Qwen/Qwen3.5-9B",
                adapter_path=bad_meta,
                backend=backend,
                method_version="adaptive_v6",
            )

        # Local directory with adapter_config.json + contract_metadata.json auto-populates local_adapter_dir.
        with tempfile.TemporaryDirectory() as tmp:
            adapter_dir = Path(tmp) / "local_adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            cm = {
                "base_model": "Qwen/Qwen3.5-9B",
                "contract": current_contract("adaptive_v6"),
            }
            (adapter_dir / "contract_metadata.json").write_text(json.dumps(cm), encoding="utf-8")
            local_backend = HFLocalBackend(
                base_model="Qwen/Qwen3.5-9B",
                adapter_id=str(adapter_dir),
                tokenizer=tok,
            )
            local_agent = LLMAgent(
                name="qwen35_9b_lora_rl",
                mode="lora_rl",
                model_version="Qwen/Qwen3.5-9B",
                adapter_path=adapter_dir,
                backend=local_backend,
                method_version="adaptive_v6",
            )
            self.assertEqual(local_agent.checkpoint, str(adapter_dir))

    def test_configured_agent_factory_hf_local_and_zero_shot_disabled(self):
        cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "hf_zerogpu_demo.yaml").read_text(encoding="utf-8")
        )
        cfg["rl_adapter"] = str(REPO_ROOT / cfg["rl_adapter"])
        cfg["classifier_weights"] = str(REPO_ROOT / cfg["classifier_weights"])

        choices = resolve_available_ai_choices(cfg)
        self.assertNotIn("qwen35_9b_zero_shot", choices)
        self.assertIn("qwen35_9b_lora_rl_blind_box", choices)
        self.assertIn("qwen35_9b_lora_rl_tempo_clearer", choices)
        self.assertIn("small_classifier", choices)

        tok = FakeTokenizer()
        engine = LiarsBarEngine(game_id="hf_smoke", game_seed=101)
        obs = engine.get_observation(engine.current_turn_seat)
        from liars_agent.agents.canonical_actions import legal_action_ids_for_method

        valid_canonical_id = legal_action_ids_for_method(obs, "adaptive_v6")[0]
        tok._vocab[101] = json.dumps({"p_bluff": None, "chosen_action_id": valid_canonical_id})
        backend = HFLocalBackend(
            base_model="Qwen/Qwen3.5-9B",
            adapter_id="FINTERIGION/liars-bar-qwen3.5-9b",
            tokenizer=tok,
            generate_fn=lambda *a, **kw: [{"completion_token_ids": [101], "stop_reason": "stop", "latency_ms": 4.0}],
        )
        factory = configured_agent_factory(cfg, prewarm=True, backend_override=backend)
        self.assertIsNone(factory.start_prewarm())

        with self.assertRaisesRegex(ValueError, "Zero-shot mode is disabled"):
            factory("qwen35_9b_zero_shot", 42)

        agent = factory("qwen35_9b_lora_rl_blind_box", 42)
        agent.include_belief_in_select = False
        act, rec = agent.select_action(obs)
        self.assertIn(act.action_id, {a.action_id for a in obs.legal_actions})
        self.assertFalse(rec.was_fallback)
        self.assertEqual(rec.latency_ms, 4.0)

    def test_ui_step_cap_pause_and_resume_without_deadlock(self):
        html_paused = render_table_html(
            {
                "status": "paused_step_limit",
                "human_seat": None,
                "winner_seat": None,
                "current_turn_seat": 1,
                "seat_agents": ["card_counter"] * 4,
                "is_game_over": False,
                "observation": {
                    "target_rank": "A",
                    "round_id": 1,
                    "step_id": 2,
                    "observer_seat": 0,
                    "players_public_status": [
                        {"seat": i, "alive": True, "shots_taken": 0, "max_chambers": 6, "hand_count": 5, "next_shot_lethal_prob": 1 / 6}
                        for i in range(4)
                    ],
                    "last_claim": None,
                    "legal_actions": [],
                    "own_hand": ["A", "K", "Q", "J", "JOKER"],
                    "own_played_cards_this_round": [],
                    "current_round_history": [],
                    "past_rounds_history": [],
                },
            }
        )
        self.assertIn("继续 AI 回合", html_paused)
        self.assertNotIn("服务异常暂停", html_paused)

        with self.assertRaisesRegex(ValueError, "max_ai_steps_per_click"):
            create_ui(max_ai_steps_per_click=0)

        demo = create_ui(log_path=None, max_ai_steps_per_click=2)
        fn_by_api = {
            dep["api_name"]: demo.fns[idx].fn
            for idx, dep in enumerate(demo.config["dependencies"])
            if dep.get("api_name")
        }
        start_fn = fn_by_api["start_game"]
        resume_fn = fn_by_api["resume_ai"]

        # 4 AI seats with max_ai_steps_per_click=2 must pause after exactly 2 steps and enable resume_btn.
        start_frames = list(
            start_fn("card_counter", "card_counter", "card_counter", "card_counter", False, 0.45, False, True, 2026)
        )
        last_start = start_frames[-1]
        session = last_start[0]
        self.assertEqual(len(session.engine.step_truth_logs), 2)
        self.assertFalse(session.engine.is_game_over())
        self.assertIsNone(session.ai_error)
        self.assertIn("继续 AI 回合", last_start[1])
        self.assertTrue(last_start[5].constructor_args["interactive"])

        # Calling resume_ai must also respect max_ai_steps_per_click=2.
        resume_frames = list(resume_fn(session, False))
        last_resume = resume_frames[-1]
        self.assertEqual(len(session.engine.step_truth_logs), 4)
        self.assertTrue(last_resume[5].constructor_args["interactive"])

        # submit_action (on_action) must also respect max_ai_steps_per_click.
        demo_one = create_ui(log_path=None, max_ai_steps_per_click=1)
        fn_one = {
            dep["api_name"]: demo_one.fns[idx].fn
            for idx, dep in enumerate(demo_one.config["dependencies"])
            if dep.get("api_name")
        }
        # Find a deterministic seed where Seat 0 (human) starts first so submit_action triggers AI turns.
        human_start_frames = list(
            fn_one["start_game"]("human", "card_counter", "card_counter", "card_counter", False, 0.45, False, True, 2026)
        )
        hs = human_start_frames[-1][0]
        while hs.needs_ai_turn():
            hs = list(fn_one["resume_ai"](hs, False))[-1][0]
        self.assertFalse(hs.engine.is_game_over())
        choices = hs.human_action_choices()
        play_choice = next(cid for label, cid in choices if "质疑" not in label)
        steps_before = len(hs.engine.step_truth_logs)
        act_frames = list(fn_one["submit_action"](hs, play_choice, False))
        last_act = act_frames[-1]
        # 1 human PLAY + exactly 1 AI step before pausing (Seats 1, 2, 3 are all AI).
        self.assertEqual(len(hs.engine.step_truth_logs), steps_before + 2)
        self.assertTrue(last_act[5].constructor_args["interactive"])
        self.assertIn("继续 AI 回合", last_act[1])

    def test_deploy_script_staging_bundle_isolated_subprocess(self):
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        try:
            from deploy_hf_space import deploy_space, stage_space_bundle
        finally:
            sys.path.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            existing_dir = Path(tmp) / "existing_dir"
            existing_dir.mkdir()
            (existing_dir / "keep.txt").write_text("safe", encoding="utf-8")
            with patch("huggingface_hub.HfApi") as mock_api:
                with self.assertRaises(FileExistsError):
                    deploy_space("FINTERIGION/liars-bar-demo", stage_dir=existing_dir, overwrite=False)
            self.assertTrue((existing_dir / "keep.txt").exists())

            staged = stage_space_bundle(Path(tmp) / "space_bundle", repo_root=REPO_ROOT)
            for rel in (
                "app.py",
                "README.md",
                "requirements.txt",
                "configs/hf_zerogpu_demo.yaml",
                "configs/hf_rl_adapter_metadata.json",
                "assets/small_classifier_weights.json",
                "src/liars_agent/training/hf_local_backend.py",
                "src/liars_agent/ui/app.py",
                "src/liars_agent/ui/presentation.py",
            ):
                self.assertTrue((staged / rel).exists(), f"Missing staged file: {rel}")
            self.assertFalse((staged / "results").exists())
            self.assertFalse((staged / "outputs").exists())
            self.assertEqual(list(staged.rglob("__pycache__")), [])

            staged_cfg = yaml.safe_load((staged / "configs" / "hf_zerogpu_demo.yaml").read_text(encoding="utf-8"))
            self.assertEqual(staged_cfg["classifier_weights"], "assets/small_classifier_weights.json")

            # Verify staged bundle runs cleanly from /tmp with empty PYTHONPATH.
            probe = f"""
import json, pathlib, sys, yaml
app_dir = pathlib.Path({str(staged)!r})
sys.path.insert(0, str(app_dir / "src"))
import liars_agent
assert pathlib.Path(liars_agent.__file__).resolve().is_relative_to(app_dir.resolve())
cfg = yaml.safe_load((app_dir / "configs" / "hf_zerogpu_demo.yaml").read_text(encoding="utf-8"))
cfg["rl_adapter"] = str((app_dir / cfg["rl_adapter"]).resolve())
cfg["classifier_weights"] = str((app_dir / cfg["classifier_weights"]).resolve())
assert pathlib.Path(cfg["rl_adapter"]).exists()
assert pathlib.Path(cfg["classifier_weights"]).exists()
from liars_agent.training.hf_local_backend import HFLocalBackend
from liars_agent.ui.common import configured_agent_factory
backend = HFLocalBackend(base_model=cfg["base_model"], adapter_id="FINTERIGION/liars-bar-qwen3.5-9b")
factory = configured_agent_factory(cfg, backend_override=backend)
clf = factory("small_classifier", 42)
rl = factory("qwen35_9b_lora_rl_blind_box", 42)
assert clf.name == "small_classifier"
assert rl.checkpoint == "FINTERIGION/liars-bar-qwen3.5-9b"
from liars_agent.ui.presentation import build_ui_launch_kwargs
launch_kw = build_ui_launch_kwargs()
assert "theme" in launch_kw and "css" in launch_kw
print("ISOLATED_BUNDLE_OK")
"""
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            self.assertIn("ISOLATED_BUNDLE_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()

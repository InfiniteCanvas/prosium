#!/usr/bin/env python3
"""Regression tests for `gen_prosium_ambient.py`, runnable with no third-party packages.

    uv run python tools/sft/test_gen_prosium_ambient.py

Standard library only, because the generator it tests is standard library only. Every
case below pins a behaviour that was measured on the gold seed rows before the tool
entered the repo; numbers in the comments are what the seed file actually produced.
"""
from __future__ import annotations

import io
import json
import random
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gen_prosium_ambient as gpa  # noqa: E402

SEED_PATH = HERE / "data" / "prosium_ambient_seed_54.jsonl"
CAST_RE = re.compile(r"^- (.+?) \(", re.M)


def load_seeds() -> list[dict]:
    with SEED_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def card_for(row: dict) -> dict:
    """Reconstruct the card fields `validate_dialogue` reads from a seed row."""
    return {
        "prompt": row["prompt"],
        "mode": row["mode"],
        "mood": row["mood"],
        "biome": row["biome"],
        "cast": gpa.extract_cast_from_prompt(row["prompt"]),
    }


class GoldSeedFile(unittest.TestCase):
    def test_seed_file_shape(self) -> None:
        rows = load_seeds()
        self.assertEqual(len(rows), 54)
        self.assertEqual({r["biome"] for r in rows}, set(gpa.BIOME_SPECS))
        for r in rows:
            for key in ("id", "biome", "mode", "mood", "prompt", "completion", "text"):
                self.assertIn(key, r)
            # The prompt/completion split must reassemble to the logged text exactly.
            self.assertEqual(r["prompt"] + r["completion"], r["text"])
            self.assertTrue(r["text"].isascii(), r["id"])

    def test_byte_counts_match_text(self) -> None:
        for r in load_seeds():
            self.assertEqual(r["prompt_bytes"], len(r["prompt"].encode()), r["id"])
            self.assertEqual(r["completion_bytes"], len(r["completion"].encode()), r["id"])
            self.assertEqual(r["total_bytes"], len(r["text"].encode()), r["id"])

    def test_cast_extraction_keeps_titles(self) -> None:
        # The corrected seed names titled speakers in full ("Master Brigg:"), so the
        # cast list must be read with its titles, not truncated to first tokens.
        casts = {}
        for r in load_seeds():
            casts[r["id"]] = card_for(r)["cast"]
        self.assertEqual(casts["blk_02"], ["Master Brigg", "Salka"])
        self.assertEqual(casts["hsp_02"], ["Chirurgeon Hal", "Captain Rona"])
        self.assertEqual(casts["mkt_01"], ["Maren", "Tovik"])
        modes = {r["id"]: r["mode"] for r in load_seeds()}
        for cid, cast in casts.items():
            expected = 1 if modes[cid] == "single_bark" else 2
            self.assertEqual(len(cast), expected, cid)
            for name in cast:
                self.assertNotIn("(", name, cid)


class Validator(unittest.TestCase):
    def test_every_gold_row_is_accepted(self) -> None:
        # Before the next_turn handling, all 9 gold next_turn rows were rejected
        # (`scene_lines=1`, then `bad_line_format`). Now 54/54 pass.
        for r in load_seeds():
            ok, reason, _ = gpa.validate_dialogue(card_for(r), r["completion"])
            self.assertTrue(ok, f"{r['id']}: {reason}")

    def test_self_test_passes(self) -> None:
        # The generator's own gate: gold seeds, derived rows, natural speech, slop traps.
        gpa.run_self_test(load_seeds())

    def test_next_turn_is_one_quoted_utterance(self) -> None:
        row = {"prompt": "Scene: x\nCast:\n- Maren (fishmonger)\nDialogue:\nTovik:", "mode": "next_turn", "cast": ["Maren"]}
        ok, _, clean = gpa.validate_dialogue(row, ' "Fourteen coppers and no less, friend."')
        self.assertTrue(ok)
        # Leading space is preserved so prompt + completion reads as "<Speaker>: "..."
        self.assertTrue(clean.startswith(' "'), clean)

        two = ' "Fourteen coppers and no less."\n "And I will not go lower today."'
        ok, reason, _ = gpa.validate_dialogue(row, two)
        self.assertFalse(ok)
        self.assertEqual(reason, "bad_next_turn_format")

        no_quotes = "Maren: \"Fourteen coppers and no less, friend.\""
        ok, reason, _ = gpa.validate_dialogue(row, no_quotes)
        self.assertFalse(ok)
        self.assertEqual(reason, "bad_next_turn_format")

    def test_rejects_unknown_speaker(self) -> None:
        row = {"prompt": "", "mode": "single_bark", "cast": ["Maren"]}
        ok, reason, _ = gpa.validate_dialogue(row, 'Tovik: "Some line of speech here."')
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("unknown_speaker"), reason)

    def test_titled_speaker_accepts_bare_last_name_alias(self) -> None:
        row = {"prompt": "Cast:\n", "mode": "ambient_scene", "cast": ["Master Brigg", "Salka"]}
        comp = (
            'Brigg: "Hollowfen work, and the silver peels right off."\n'
            'Salka: "Then inlay it all and be quick about it."\n'
            'Brigg: "Six silvers for the wire and the labour."\n'
            'Salka: "Half down now, and the rest once they shoot straight."'
        )
        ok, reason, clean = gpa.validate_dialogue(row, comp)
        self.assertTrue(ok, reason)
        # The alias is canonicalised on output so the corpus names one person one way.
        self.assertIn("Master Brigg: ", clean)
        self.assertNotIn("Brigg: ", clean.replace("Master Brigg: ", ""))

    def test_consecutive_same_speaker_is_caught_through_alias(self) -> None:
        row = {"prompt": "Cast:\n", "mode": "ambient_scene", "cast": ["Master Brigg", "Salka"]}
        comp = (
            'Master Brigg: "Hollowfen work, and the silver peels right off."\n'
            'Brigg: "Then inlay it all and be quick about it."\n'
            'Salka: "Six silvers for the wire and the labour."\n'
            'Salka: "Half down now, and the rest once they shoot straight."'
        )
        ok, reason, _ = gpa.validate_dialogue(row, comp)
        self.assertFalse(ok)
        self.assertEqual(reason, "consecutive_same_speaker")

    def test_rejects_non_ascii_letters(self) -> None:
        row = {"prompt": "", "mode": "single_bark", "cast": ["Maren"]}
        ok, reason, _ = gpa.validate_dialogue(row, 'Maren: "Caf\u00e9 is open tonight, friend."')
        self.assertFalse(ok)
        self.assertEqual(reason, "non_ascii")

    def test_normalises_typographic_punctuation_to_ascii(self) -> None:
        row = {"prompt": "", "mode": "single_bark", "cast": ["Maren"]}
        ok, _, comp = gpa.validate_dialogue(row, "Maren: \u201cTake the short road \u2014 it\u2019s drier.\u201d")
        self.assertTrue(ok)
        self.assertNotIn("\u2014", comp)
        self.assertIn(" -- ", comp)

    def test_natural_speech_is_not_treated_as_slop(self) -> None:
        # Every one of these was a false reject under the first validator ("not un...",
        # "that old...", "? No,", "in the end" were hard patterns).
        row = {"prompt": "", "mode": "single_bark", "cast": ["Maren"]}
        for line in [
            "Maren: \"Not until the ferry cable is spliced back together.\"",
            "Maren: \"Not unless you drop it to ten coppers, friend.\"",
            "Maren: \"You still carrying that old lantern from Saltmere?\"",
            "Maren: \"Two silvers? No, I will walk to the mill before paying that.\"",
            "Maren: \"Paid four silvers in the end and kept my boots dry.\"",
        ]:
            ok, reason, _ = gpa.validate_dialogue(row, line)
            self.assertTrue(ok, f"{reason}: {line}")

    def test_slop_traps_are_caught(self) -> None:
        row = {"prompt": "", "mode": "single_bark", "cast": ["Maren"]}
        for line, expected in [
            ('Maren: "Keep it. The ale is not unpleasant tonight."', "slop:litotes_slop"),
            ('Maren: "Hundreds, no, thousands of crows circled the fen."', "slop:false_retraction"),
            ('Maren: "That familiar ache settled behind my ribs again."', "slop:unearned_familiarity"),
            ('Maren: "He left without a word -- or so he thought."', "slop:trailer_line"),
            ('Maren: "Ah, traveler, behold the tapestry of fate!"', "slop:llm_cliche"),
            ('Maren: "Why had he returned? To find closure at the mill."', "slop:rhetorical_self_answer"),
        ]:
            ok, reason, _ = gpa.validate_dialogue(row, line)
            self.assertFalse(ok, line)
            self.assertEqual(reason, expected, line)

    def test_soft_patterns_warn_without_rejecting(self) -> None:
        soft = dict(gpa.SOFT_SLOP_PATTERNS)
        self.assertEqual(set(soft), {"word_chain", "adj_stack_3"})
        hit = 'Maren: "She felt the dread. Dread like cold water."'
        self.assertIn("word_chain", gpa.find_soft_warnings(hit))
        # Documented limit: the five-letter rule means 4-letter chains are not reported.
        self.assertEqual(gpa.find_soft_warnings("It was cold. Cold as the river."), [])
        self.assertEqual(gpa.find_soft_warnings("And then dread. Dread came."), ["word_chain"])
        # Soft means logged, not discarded: the same line must still validate.
        row = {"prompt": "", "mode": "single_bark", "cast": ["Maren"]}
        ok, reason, _ = gpa.validate_dialogue(row, hit)
        self.assertTrue(ok, reason)

    def test_soft_warnings_are_reported_by_self_test(self) -> None:
        # They were computed on seeds but only printed on failure and on `--self-test`,
        # so an ordinary run never surfaced them. Pin that the count is reported.
        captured = io.StringIO()
        with redirect_stdout(captured):
            gpa.run_self_test(load_seeds())
        self.assertIn("Soft warnings on seeds:", captured.getvalue())


class ScenarioCards(unittest.TestCase):
    def test_cards_render_without_unfilled_slots(self) -> None:
        rng = random.Random(1337)
        for biome in gpa.BIOME_SPECS:
            for single_bark in (False, True):
                card = gpa.build_scenario_card(rng, biome, single_bark=single_bark)
                self.assertNotIn("{", card["prompt"], f"{biome}: {card['prompt']}")
                self.assertEqual(gpa.extract_cast_from_prompt(card["prompt"]), card["cast"])
                self.assertEqual(len(card["cast"]), 1 if single_bark else 2)
                self.assertEqual(len(set(card["cast"])), len(card["cast"]), f"{biome}: repeated speaker")

    def test_generated_cards_validate_against_a_conforming_reply(self) -> None:
        # The teacher is handed only bare names, so its replies must always be matchable.
        rng = random.Random(4242)
        for _ in range(500):
            biome = rng.choice(list(gpa.BIOME_SPECS))
            card = gpa.build_scenario_card(rng, biome, single_bark=rng.random() < 0.15)
            n = 1 if card["mode"] == "single_bark" else 6
            comp = "\n".join(
                f'{card["cast"][i % len(card["cast"])]}: "An ordinary spoken line, the {i} one."'
                for i in range(n)
            )
            ok, reason, _ = gpa.validate_dialogue(card, comp)
            self.assertTrue(ok, f"{biome}/{card['mode']}: {reason}\n{card['prompt']}")

    def test_no_role_or_name_carries_an_unmatchable_comma(self) -> None:
        # A comma in the cast line makes the speaker regex unmatchable, so the card's
        # rows could never validate. (`senior wardwright` previously broke this.)
        self.assertNotIn("senior wardwright", gpa.BIOME_SPECS["mage_immaterial"]["roles_a"])
        for biome, spec in gpa.BIOME_SPECS.items():
            for key in ("roles_a", "roles_b"):
                for role in spec[key]:
                    self.assertNotIn(",", role, f"{biome}.{key}: {role!r}")
        for name in gpa.NAMES:
            self.assertFalse(re.search(r"[,():]", name), name)


class Derivation(unittest.TestCase):
    def test_next_turn_rows_are_tagged_and_slice_the_prompt(self) -> None:
        row = next(r for r in load_seeds() if r["id"] == "mkt_01")
        out = gpa.derive_next_turn_rows(row, random.Random(0))
        self.assertEqual(len(out), 2)
        for nt in out:
            self.assertEqual(nt["split"], "sft_only")
            self.assertEqual(nt["mode"], "next_turn")
            self.assertEqual(nt["prompt"] + nt["completion"], nt["text"])
            self.assertTrue(nt["prompt"].startswith(row["prompt"]))
            self.assertTrue(nt["prompt"].endswith(":"), nt["prompt"][-40:])

    def test_next_turn_rows_are_re_validated_through_the_self_test(self) -> None:
        # run_self_test derives and validates 70 slices; assert that count is nonzero so
        # the check cannot pass vacuously.
        seeds = load_seeds()
        rng = random.Random(0)
        n = sum(len(gpa.derive_next_turn_rows(s, rng)) for s in seeds)
        self.assertEqual(n, 70)
        gpa.run_self_test(seeds)


class EndToEnd(unittest.TestCase):
    def test_dry_run_exits_cleanly(self) -> None:
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(HERE / "gen_prosium_ambient.py"),
             "--seed", str(SEED_PATH), "--dry-run", "3"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Self-test PASSED", proc.stdout)
        self.assertIn("DRY RUN CARD 3", proc.stdout)

    def test_self_test_flag_exits_zero(self) -> None:
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(HERE / "gen_prosium_ambient.py"), "--seed", str(SEED_PATH), "--self-test"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("54/54 gold seeds", proc.stdout)
        self.assertIn("70/70 derived next_turn rows", proc.stdout)

    def test_accepting_run_tags_rows_sft_only(self) -> None:
        # Drive main() with the teacher call stubbed out, so the row shape written to
        # disk is checked without an API key or network.
        from unittest import mock

        def fake_teacher(base_url, api_key, model, messages, **kw):
            card = messages[-1]["content"]
            cast = gpa.extract_cast_from_prompt(card)
            if len(cast) == 1:
                return f'{cast[0]}: "Sleet on the cobbles tonight, so mind your step."'
            a, b = cast
            return "\n".join([
                f'{a}: "Fourteen coppers for the crate, and no less than that."',
                f'{b}: "Twelve, and I haul it to the cart myself before dawn."',
                f'{a}: "Thirteen. My feet are soaked through already."',
                f'{b}: "Fine. Thirteen, coin first, and the crate comes back."',
                f'{a}: "Tuesday, then. And no chips in the lid this time."',
                f'{b}: "Not one chip. You count them as I load the cart."',
            ])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            argv = ["gen_prosium_ambient.py", "--seed", str(SEED_PATH), "--out", str(out),
                    "--api-key", "test", "--count", "3", "--derive-next-turn",
                    "--single-bark-frac", "0.0"]
            log = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(gpa, "call_teacher", side_effect=fake_teacher), \
                 redirect_stdout(log):
                gpa.main()
            rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["split"], "sft_only", r["id"])
            self.assertEqual(r["prompt"] + r["completion"], r["text"])
        # Soft warnings are reported per progress line, not only in the self-test.
        self.assertIn("soft_warns=", log.getvalue())
        primary = [r for r in rows if r["mode"] != "next_turn"]
        self.assertEqual(len(primary), 3)
        self.assertGreaterEqual(len(rows) - len(primary), 3)

    def test_15k_card_diversity_and_distributions(self) -> None:
        biomes = list(gpa.BIOME_SPECS.keys())
        scenes: set[str] = set()
        prompts: set[str] = set()
        titled_cnt = 0
        archaic_cnt = 0
        num_counts: dict[str, int] = {}
        n_cards = 15000

        for i in range(n_cards):
            local_rng = random.Random(10001 + i * 9973)
            b = biomes[i % len(biomes)]
            card = gpa.build_scenario_card(local_rng, b, single_bark=(local_rng.random() < 0.15))
            p = card["prompt"]
            self.assertNotIn("{", p)
            self.assertTrue(p.isascii(), p)
            prompts.add(p)
            scenes.add(p.splitlines()[0])
            if any(" " in name for name in card["cast"]):
                titled_cnt += 1
            if card["register"] == "archaic":
                archaic_cnt += 1
            for tok in set(re.findall(r"\b\d+\b", p)):
                num_counts[tok] = num_counts.get(tok, 0) + 1

        self.assertGreaterEqual(len(scenes), 10000)
        self.assertGreaterEqual(len(prompts), 14500)
        titled_frac = titled_cnt / n_cards
        archaic_frac = archaic_cnt / n_cards
        self.assertGreaterEqual(titled_frac, 0.10)
        self.assertLessEqual(titled_frac, 0.45)
        self.assertGreaterEqual(archaic_frac, 0.10)
        self.assertLessEqual(archaic_frac, 0.30)
        max_num_frac = max(num_counts.values()) / n_cards if num_counts else 0.0
        self.assertLessEqual(max_num_frac, 0.12, f"Dominant numeric token: {max(num_counts.items(), key=lambda x: x[1])}")

    def test_strip_thinking_tags(self) -> None:
        raw = '<think>\nReasoning about the scene.\n</think>\nMaren: "Twelve coppers and no less."'
        self.assertEqual(gpa.strip_thinking_tags(raw), 'Maren: "Twelve coppers and no less."')
        raw_upper = '<THINK>Plan line 1</THINK>Tovik: "Deal."'
        self.assertEqual(gpa.strip_thinking_tags(raw_upper), 'Tovik: "Deal."')
        raw_unclosed = '<think>cut off before closing'
        self.assertEqual(gpa.strip_thinking_tags(raw_unclosed), "")

    def test_call_teacher_payload_variants(self) -> None:
        from unittest import mock

        captured: list[dict] = []

        class FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=60):
            captured.append(json.loads(req.data.decode("utf-8")))
            return FakeResp(json.dumps({"choices": [{"message": {"content": '<think>x</think>Maren: "Fine."'}}]}).encode("utf-8"))

        msgs = [{"role": "user", "content": "hi"}]
        with mock.patch.object(gpa.urllib.request, "urlopen", side_effect=fake_urlopen):
            out1 = gpa.call_teacher("https://example.com/v1", "k", "qwen4-max", msgs, no_thinking=True)
            out2 = gpa.call_teacher("https://example.com/v1", "k", "MiniMax-M4", msgs, reasoning_effort="low")
            out3 = gpa.call_teacher("https://example.com/v1", "k", "glm-5.4", msgs, thinking_enabled=True, reasoning_effort="low")

        self.assertEqual(out1, 'Maren: "Fine."')
        self.assertEqual(out2, 'Maren: "Fine."')
        self.assertEqual(out3, 'Maren: "Fine."')

        self.assertEqual(captured[0].get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", captured[0])
        self.assertNotIn("thinking", captured[0])

        self.assertEqual(captured[1].get("reasoning_effort"), "low")
        self.assertNotIn("enable_thinking", captured[1])
        self.assertNotIn("thinking", captured[1])

        self.assertEqual(captured[2].get("thinking"), {"type": "enabled"})
        self.assertEqual(captured[2].get("reasoning_effort"), "low")
        self.assertNotIn("enable_thinking", captured[2])

    def test_id_prefix_and_teacher_model_propagation(self) -> None:
        from unittest import mock

        def fake_teacher(base_url, api_key, model, messages, **kw):
            card = messages[-1]["content"]
            cast = gpa.extract_cast_from_prompt(card)
            if len(cast) == 1:
                return f'{cast[0]}: "Sleet on the cobbles tonight, so mind your step."'
            a, b = cast
            return "\n".join([
                f'{a}: "Fourteen coppers for the crate, and no less than that."',
                f'{b}: "Twelve, and I haul it to the cart myself before dawn."',
                f'{a}: "Thirteen. My feet are soaked through already."',
                f'{b}: "Fine. Thirteen, coin first, and the crate comes back."',
                f'{a}: "Tuesday, then. And no chips in the lid this time."',
                f'{b}: "Not one chip. You count them as I load the cart."',
            ])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mm4.jsonl"
            argv = [
                "gen_prosium_ambient.py", "--seed", str(SEED_PATH), "--out", str(out),
                "--api-key", "test", "--model", "MiniMax-M4", "--id-prefix", "mm4",
                "--count", "2", "--derive-next-turn", "--single-bark-frac", "0.0",
            ]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(gpa, "call_teacher", side_effect=fake_teacher), \
                 redirect_stdout(io.StringIO()):
                gpa.main()
            rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]

        self.assertGreaterEqual(len(rows), 4)
        for r in rows:
            self.assertTrue(r["id"].startswith("mm4_"), r["id"])
            self.assertEqual(r["teacher_model"], "MiniMax-M4")
            self.assertIn(r["register"], ("standard", "archaic"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
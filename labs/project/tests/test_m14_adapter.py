"""Module 14: `ft adapter prompts` (a fake backend stands in for the GPU)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cli_train import InTmp, run  # noqa: E402
from test_train import FakeTrainBackend  # noqa: E402

from ftkit.core.check import check_dir  # noqa: E402
from ftkit.core.schema import load_schema, validate  # noqa: E402


class Recording(FakeTrainBackend):
    """Answers with the prompt it was given, so two answers are the same text unless the adapter is on."""

    def __init__(self, *a, adapter_changes=True, **k):
        super().__init__(*a, **k)
        self.asked = []
        self.adapter_changes = adapter_changes

    def generate(self, handle, messages, template_kwargs, decoding):
        self.asked.append((messages, dict(decoding), self.adapter_on))
        suffix = "!" if self.adapter_on and self.adapter_changes else ""
        return {"text": messages[-1]["content"] + suffix, "tokens_in": 1, "tokens_out": 1, "prompt_tail": []}

    def generate_adapter_off(self, handle, messages, template_kwargs, decoding):
        self.asked.append((messages, dict(decoding), False))
        return {"text": messages[-1]["content"], "tokens_in": 1, "tokens_out": 1, "prompt_tail": []}


class Prompts(InTmp):
    def setUp(self):
        super().setUp()
        self.backend = Recording()
        self.backend.save_adapter(None, "work/adapter")
        Path("prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
            {"id": "greet", "prompt": "Say hello."}, {"id": "sum", "prompt": "What is 2 + 2?"})))

    def go(self, backend=None, prompts="prompts.jsonl", out="out"):
        return run("adapter", "prompts", "--adapter", "work/adapter", "--prompts", prompts, "--out", out, backend=backend or self.backend)

    def report(self):
        path = next(Path("out/report").glob("adapter-prompts-*.json"))
        return path, json.loads(path.read_text())

    def test_it_writes_a_valid_report_named_with_the_run_id(self):
        code, out, err = self.go()
        self.assertEqual((code, err), (0, ""))
        path, doc = self.report()
        self.assertEqual(validate(doc, load_schema("adapter-prompts/1")), [])
        self.assertEqual(path.name, f"adapter-prompts-{doc['run_id']}.json")
        self.assertEqual([i["id"] for i in doc["items"]], ["greet", "sum"])
        self.assertEqual(len(doc["adapter_sha256"]), 64)

    def test_base_is_the_adapter_off_answer_and_adapter_is_the_adapter_on_answer(self):
        self.go()
        _, doc = self.report()
        item = doc["items"][0]
        self.assertEqual((item["prompt"], item["base"], item["adapter"], item["same"]), ("Say hello.", "Say hello.", "Say hello.!", False))

    def test_same_is_true_when_the_text_is_equal(self):
        self.go(Recording(adapter_changes=False))
        _, doc = self.report()
        self.assertTrue(all(i["same"] for i in doc["items"]))

    def test_each_prompt_is_one_user_message_with_200_new_tokens(self):
        self.go()
        self.assertEqual(len(self.backend.asked), 4)
        for messages, decoding, _ in self.backend.asked:
            self.assertEqual([m["role"] for m in messages], ["user"])
            self.assertEqual(decoding["max_new_tokens"], 200)
            self.assertIn("temperature", decoding)

    def test_it_prints_each_prompt_and_a_count(self):
        code, out, _ = self.go()
        self.assertIn("greet", out)
        self.assertRegex(out, r"sum\s*:?\s+different")
        self.assertIn("0 of 2 answers are the same text", out)
        self.assertIn("wrote out/report/adapter-prompts-", out)

    def test_the_count_when_all_are_the_same(self):
        _, out, _ = self.go(Recording(adapter_changes=False))
        self.assertRegex(out, r"greet\s*:?\s+same")
        self.assertIn("2 of 2 answers are the same text", out)

    def test_it_asserts_nothing_so_different_answers_are_still_exit_0(self):
        self.assertEqual(self.go()[0], 0)

    def test_a_run_manifest_is_written_beside(self):
        self.go()
        _, doc = self.report()
        manifest = json.loads(Path(f"out/runs/{doc['run_id']}.json").read_text())
        self.assertEqual((manifest["schema"], manifest["kind"], manifest["evidence"]), ("run/1", "adapter-prompts", "measured"))
        self.assertEqual(manifest["model"]["adapter_sha256"], doc["adapter_sha256"])
        self.assertEqual(manifest["decoding"]["max_new_tokens"], 200)
        self.assertEqual(manifest["dataset"]["records"], 2)

    def test_the_files_pass_ft_check(self):
        self.go()
        count, problems = check_dir("out")
        self.assertEqual((count > 0, problems), (True, []))

    def test_no_gpu_is_2(self):
        code, _, err = self.go(FakeTrainBackend(cuda=False))
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error: "))

    def test_a_missing_adapter_is_2(self):
        code, _, err = run("adapter", "prompts", "--adapter", "nope", "--prompts", "prompts.jsonl", "--out", "out", backend=Recording())
        self.assertEqual(code, 2)
        self.assertIn("adapter_model.safetensors", err)

    def test_a_missing_prompts_file_is_2(self):
        code, _, err = self.go(prompts="none.jsonl")
        self.assertEqual(code, 2)
        self.assertIn("none.jsonl", err)

    def test_a_bad_prompts_file_is_2_and_names_the_line(self):
        cases = {"not json": "line 1", json.dumps({"id": "a"}): "prompt", json.dumps({"prompt": "x"}): "id",
                 json.dumps({"id": "a", "prompt": ""}): "prompt", json.dumps([1]): "line 1"}
        for text, word in cases.items():
            Path("bad.jsonl").write_text(text + "\n")
            code, out, err = self.go(prompts="bad.jsonl")
            self.assertEqual((code, out), (2, ""), text)
            self.assertTrue(err.startswith("error: "), text)
            self.assertIn(word, err, text)

    def test_duplicate_ids_and_an_empty_file_are_2(self):
        Path("dup.jsonl").write_text(json.dumps({"id": "a", "prompt": "x"}) + "\n" + json.dumps({"id": "a", "prompt": "y"}) + "\n")
        self.assertEqual(self.go(prompts="dup.jsonl")[0], 2)
        Path("empty.jsonl").write_text("\n")
        self.assertEqual(self.go(prompts="empty.jsonl")[0], 2)


if __name__ == "__main__":
    unittest.main()

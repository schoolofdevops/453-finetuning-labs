"""The `ft` command. Exit codes: 0 done; 1 the answer is no; 2 the command could not do its job."""
import argparse
import importlib.util
import json
import re
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

from .core import KitError
from .core import bundle as bundle_mod
from .core import bundlecheck
from .core import contract as contract_mod
from .core import check as check_mod
from .core import client, pins as pins_mod, server, template as template_mod, tokens
from .core import criteria as criteria_mod, evaluate as evaluate_mod, records as records_mod, seal as seal_mod
from .core import predict as predict_mod, promptcheck as promptcheck_mod, report as report_mod
from .core.schema import load_schema, validate
from .core import retrieval as retrieval_mod, tools as tools_mod, gpu as gpu_mod
from .core import train as train_mod, trainread as trainread_mod, analysis as analysis_mod, adapterprompts as adapterprompts_mod
from .core import dataset as dataset_mod, negatives as negatives_mod, sources as sources_mod, wording as wording_mod
from .core.pins import cache_dir, labs_root

TASK_DIR = Path(__file__).resolve().parent / "tasks" / "k8s-rca"


def server_url(pins):
    return f"http://{pins['server']['host']}:{pins['server']['port']}"


def build_parser():
    parser = argparse.ArgumentParser(prog="ft", description="Tools for the fine-tuning labs.")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("pins", help="print the pinned versions and look for the tools")
    p.add_argument("--module", metavar="mN", help="exit 2 when a tool this module needs is missing")

    p = sub.add_parser("serve", help="start, stop or inspect the local model server")
    p.add_argument("--model", default="base", metavar="KEY", help="model key from pins.json (default: base)")
    p.add_argument("--ctx", type=int, metavar="N", help="context size in tokens (default: the pinned limit)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--stop", action="store_true", help="stop the server")
    group.add_argument("--status", action="store_true", help="say whether the server is running")

    p = sub.add_parser("ask", help="send one bundle's evidence to the running server")
    p.add_argument("--bundle", required=True, metavar="ID_OR_PATH", help="a bundle ID, or the path of a bundle folder")
    p.add_argument("--prompt", default="plain-v1", metavar="ID", help="prompt id (default: plain-v1)")
    p.add_argument("--impl", metavar="FILE", help="a Python file whose ask() replaces the kit's")
    p.add_argument("--temperature", type=float, metavar="T")
    p.add_argument("--seed", type=int, metavar="N")
    p.add_argument("--dry-run", action="store_true", help="print the messages and send nothing")

    p = sub.add_parser("tokens", help="show how a text file splits into tokens")
    p.add_argument("file")
    p.add_argument("--count", action="store_true", help="print only the count")

    p = sub.add_parser("template", help="show how a conversation looks after the model's chat template")
    tsub = p.add_subparsers(dest="template_command", metavar="ACTION")
    t = tsub.add_parser("show", help="print the prompt text the running server builds from a messages file")
    t.add_argument("--model", default="base", metavar="KEY", help="model key the server must be holding (default: base)")
    t.add_argument("file", metavar="messages.json", help="a JSON list of messages, or an object with a messages list")

    p = sub.add_parser("bundle", help="show the evidence of an incident bundle, or check that bundles are well formed")
    bsub = p.add_subparsers(dest="bundle_command", metavar="ACTION")
    b = bsub.add_parser("show", help="list a bundle's evidence items, or print one item with line numbers")
    b.add_argument("bundle", metavar="ID_OR_PATH", help="a bundle ID, or the path of a bundle folder")
    b.add_argument("--item", metavar="E<n>", help="print this evidence item with line numbers")
    b = bsub.add_parser("validate", help="check that bundles are well formed (default: every recorded bundle)")
    b.add_argument("path", nargs="?", help="a bundle folder, or a folder of bundles")

    p = sub.add_parser("contract", help="the task's output contract: the cause codes, and a check of one answer")
    csub = p.add_subparsers(dest="contract_command", metavar="ACTION")
    csub.add_parser("taxonomy", help="print the cause codes, family by family")
    c = csub.add_parser("validate", help="check one answer file against the contract and a bundle's evidence")
    c.add_argument("answer", metavar="answer.json", help="a file holding an answer/1 object, or a reference/1 object")
    c.add_argument("--bundle", metavar="ID_OR_PATH", help="a bundle ID, or the path of a bundle folder")
    c.add_argument("--impl", metavar="FILE", help="a Python file whose validate_answer(answer, evidence_ids) replaces the kit's")
    c.add_argument("--schema", metavar="FILE", help="a schema file to use instead of the task's (with --impl: sets SCHEMA_PATH in that file)")

    p = sub.add_parser("eval", help="score a prediction file against the reference answers")
    p.add_argument("--pred", required=True, metavar="FILE", help="a prediction file (JSONL)")
    p.add_argument("--split", metavar="S", help="the split the incidents must belong to (train, val or test)")
    p.add_argument("--out", metavar="DIR", help="where to write the scores (default: work/scores beside work/predictions)")
    p.add_argument("--impl", metavar="FILE", help="a Python file whose score_record() replaces the kit's")
    p.add_argument("--bundles", action="append", metavar="DIR", help="an extra folder of incident bundles, searched after the built-in ones (repeat for more)")
    p.add_argument("--json", action="store_true", help="print the scores as one JSON object")

    p = sub.add_parser("test", help="the sealed test set: record its checksum, or try to open it")
    tsub = p.add_subparsers(dest="test_command", metavar="ACTION")
    t = tsub.add_parser("seal-check", help="record the sealed archive's checksum, and compare an archive's bytes with it")
    t.add_argument("--checksum", metavar="FILE", help="a test-<dataset>.sha256 file (default: shared/sealed/test-v1.sha256)")
    t.add_argument("--archive", metavar="FILE", help="hash this archive and compare; it is never extracted")
    t.add_argument("--record", metavar="FILE", help="write the sealed/1 record here")
    tsub.add_parser("open", help="extract the sealed test set (refused until module 15)")

    p = sub.add_parser("criteria", help="check the release criteria, and freeze them before training")
    csub2 = p.add_subparsers(dest="criteria_command", metavar="ACTION")
    c = csub2.add_parser("check", help="check a criteria file; with --lock, freeze it or confirm it is unchanged")
    c.add_argument("file", metavar="criteria.json")
    c.add_argument("--lock", metavar="FILE", help="the lock file to write the first time and compare afterwards")

    p = sub.add_parser("data", help="build training records from incident bundles")
    dsub = p.add_subparsers(dest="data_command", metavar="ACTION")
    d = dsub.add_parser("build", help="build records, check each one, and write them only when every one passes")
    d.add_argument("--bundle", action="append", metavar="ID_OR_PATH", help="a bundle ID or folder; repeat for more (default: every recorded bundle)")
    d.add_argument("--kind", action="append", metavar="K", help="diagnose, rca, classify or extract; repeat for more (default: diagnose)")
    d.add_argument("--prompt", metavar="ID", help="the prompt to put in every record (default: the task's prompt for each kind)")
    d.add_argument("--impl", metavar="FILE", help="a Python file whose build_record() replaces the kit's")
    d.add_argument("--out", required=True, metavar="FILE", help="the JSONL file to write")
    d.add_argument("--json", action="store_true", help="print the result as one JSON object")
    d = dsub.add_parser("check", help="check record files: format, support, duplicates, split leakage, teaching text")
    d.add_argument("files", nargs="*", metavar="FILE", help="one or more JSONL record files, checked together")
    d.add_argument("--only", action="append", metavar="NAME", help="run only this check (%s); repeat for more" % ", ".join(DATA_CHECKS))
    d.add_argument("--impl", metavar="FILE", help="a Python file whose dedupe_key(record) replaces the kit's")
    d.add_argument("--json", action="store_true", help="print the result as one JSON object")
    d = dsub.add_parser("count", help="count records by the reference answer's verdict and cause code, with a row for every cause code (also the ones with none)")
    d.add_argument("files", nargs="*", metavar="records.jsonl", help="one or more JSONL record files; each gets its own table")
    d = dsub.add_parser("sample", help="write a smaller file with the same mix of labels (stratified by verdict and cause code)",
                        description="Per label, keeps round(F * count) records (half rounds up, at least 1), chosen with a shuffle seeded by --seed, "
                                    "and writes them in the order of the input file. The same seed gives the same file.")
    d.add_argument("file", metavar="records.jsonl")
    d.add_argument("--fraction", required=True, metavar="F", help="the share to keep, above 0 and at most 1")
    d.add_argument("--seed", type=int, metavar="N", help="default: the pinned seed")
    d.add_argument("--out", required=True, metavar="FILE")
    d = dsub.add_parser("dedupe", help="keep the first record of each group of duplicates")
    d.add_argument("--in", dest="source", required=True, metavar="FILE")
    d.add_argument("--out", required=True, metavar="FILE")
    d.add_argument("--impl", metavar="FILE", help="a Python file whose dedupe_key(record) replaces the kit's")
    d = dsub.add_parser("split", help="split records into the training and validation sets by group")
    d.add_argument("--in", dest="source", required=True, metavar="FILE")
    d.add_argument("--out-dir", required=True, metavar="DIR")
    d.add_argument("--impl", metavar="FILE", help="a Python file whose grouped_split(records, group_key, fractions, seed) replaces the kit's")
    d.add_argument("--fractions", default="train=0.75,val=0.25", metavar="S=F,...", help="default: train=0.75,val=0.25")
    d.add_argument("--seed", type=int, metavar="N", help="default: the pinned seed")
    d.add_argument("--name", default="practice", metavar="NAME", help="the dataset's name in dataset.json")
    d.add_argument("--built-from", metavar="TEXT", help="what the records came from (default: the input file's name)")
    d = dsub.add_parser("snapshot", help="write dataset.json for train.jsonl / val.jsonl files that are already split (nothing is reshuffled)")
    d.add_argument("--dir", required=True, metavar="DIR", help="the folder holding val.jsonl and, when it exists, train.jsonl")
    d.add_argument("--name", default="practice", metavar="NAME", help="the dataset's name in dataset.json")
    d.add_argument("--built-from", metavar="TEXT", help="what the records came from (default: the folder's name)")
    d = dsub.add_parser("negative", help="build an ask-for-more record: a diagnosed incident without its decisive evidence")
    d.add_argument("--bundle", required=True, metavar="ID_OR_PATH")
    d.add_argument("--drop", metavar="E3,E4", help="the evidence items to remove (default: the reference answer's decisive items)")
    d.add_argument("--impl", metavar="FILE", help="a Python file whose ask_for_more(bundle, kept, dropped) replaces the kit's")
    d.add_argument("--out", required=True, metavar="FILE")
    d.add_argument("--json", action="store_true", help="print the result as one JSON object")
    d = dsub.add_parser("sources", help="check a source register")
    d.add_argument("file", metavar="sources.json")
    d = dsub.add_parser("card", help="write a dataset card from the dataset and its register, or check one")
    d.add_argument("--dataset", metavar="dataset.json")
    d.add_argument("--sources", metavar="sources.json")
    d.add_argument("--out", metavar="FILE", help="where to write a new card")
    d.add_argument("--force", action="store_true", help="replace a card that already exists")
    d.add_argument("--check", metavar="FILE", help="check this card against the dataset instead of writing one")
    d = dsub.add_parser("lengths", help="measure record lengths in tokens with the running model's tokenizer")
    d.add_argument("file", metavar="FILE")
    d.add_argument("--write", metavar="FILE", help="write the records with meta.tokens_in and tokens_out filled in")
    d.add_argument("--limit", type=int, metavar="N", help="the input limit to compare with (default: the pinned limit)")
    d = dsub.add_parser("reword", help="ask the running model to reword the text of a reviewed answer")
    d.add_argument("--bundle", required=True, metavar="ID_OR_PATH")
    d.add_argument("--out", required=True, metavar="FILE")
    d.add_argument("--temperature", type=float, default=0.7, metavar="T", help="default: 0.7, so that the wording varies")
    d = dsub.add_parser("reword-check", help="check that a rewording adds no name, number or evidence ID")
    d.add_argument("file", metavar="reworded.json")
    d.add_argument("--bundle", required=True, metavar="ID_OR_PATH")

    p = sub.add_parser("predict", help="run a system over a split and write a prediction file and its run manifest")
    p.add_argument("--system", required=True, metavar="ID", help="B0 (plain prompt) or B1 (engineered prompt); F0 is the adapter trained in module 12")
    p.add_argument("--split", metavar="S", help="the split to run (train or val; the test set is sealed)")
    p.add_argument("--adapter", metavar="DIR", help="a trained adapter folder: the answers come from the GPU session, not the local server (system F0)")
    p.add_argument("--records", metavar="FILE", help="run the incidents named by these records (the split is read from them) instead of a split")
    p.add_argument("--bundles", action="append", metavar="DIR", help="an extra folder of incident bundles, searched after the built-in ones (repeat for more)")
    p.add_argument("--out", default="work", metavar="DIR", help="the work folder: predictions/ and runs/ are written under it (default: work)")
    p.add_argument("--prompt-file", metavar="FILE", help="use this system prompt instead of the system's own")
    p.add_argument("--bundle", action="append", metavar="ID", help="run only this incident (repeat for more)")
    p.add_argument("--limit", type=int, metavar="N", help="run only the first N incidents of the split")
    p.add_argument("--module", default="m9", metavar="mN", help="the module the run belongs to, for the manifest (default: m9)")
    p.add_argument("--index", metavar="FILE", help="the index for a retrieval system (default: <out>/index.sqlite)")
    p.add_argument("--query-impl", metavar="FILE", help="a file with make_query(items) for a retrieval system (default: the kit's error-line rule)")
    p.add_argument("--json", action="store_true", help="print a summary as one JSON object")

    p = sub.add_parser("index", help="build and search the retrieval index (BM25 over the documentation and runbooks)")
    isub = p.add_subparsers(dest="index_command", metavar="ACTION")
    q = isub.add_parser("build", help="split the documents into passages, check none holds an answer, write the index")
    q.add_argument("--docs", metavar="DIR", help="the documents (default: shared/docs)")
    q.add_argument("--out", default="work/index.sqlite", metavar="FILE", help="default: work/index.sqlite")
    q = isub.add_parser("search", help="print the best passages for a query, or for a bundle's evidence")
    q.add_argument("query", nargs="?", metavar="QUERY")
    q.add_argument("--bundle", metavar="ID", help="build the query from this incident's evidence")
    q.add_argument("--query-impl", metavar="FILE", help="a file with make_query(items)")
    q.add_argument("--index", default="work/index.sqlite", metavar="FILE")
    q.add_argument("--k", type=int, metavar="N", help="passages to show (default: the task's k)")

    p = sub.add_parser("tools", help="list and run the read-only helper tools on a recorded incident")
    tsub2 = p.add_subparsers(dest="tools_command", metavar="ACTION")
    tsub2.add_parser("list", help="the helper tools the task supplies")
    q = tsub2.add_parser("run", help="run one helper on one incident's evidence")
    q.add_argument("name", metavar="TOOL")
    q.add_argument("--bundle", required=True, metavar="ID")
    q.add_argument("--file", metavar="FILE", help="a helper file of your own (default: the task's helpers)")

    p = sub.add_parser("prompt", help="build worked examples for a prompt, and check that a prompt holds no validation incident")
    psub = p.add_subparsers(dest="prompt_command", metavar="ACTION")
    q = psub.add_parser("example", help="print one worked example: chosen evidence lines and the reviewed answer")
    q.add_argument("--bundle", required=True, metavar="ID", help="an incident of the training side")
    q.add_argument("--items", required=True, metavar="E1,E2", help="the evidence items to show")
    q.add_argument("--match", metavar="REGEX", help="keep only the lines that match")
    q = psub.add_parser("check", help="check a prompt file: worked examples listed, none from the validation set, nothing left to write")
    q.add_argument("file", metavar="FILE")
    q.add_argument("--json", action="store_true", help="print the result as one JSON object")

    p = sub.add_parser("report", help="read score files side by side")
    rsub = p.add_subparsers(dest="report_command", metavar="ACTION")
    q = rsub.add_parser("families", help="the joint score by fault family, one column per score file")
    q.add_argument("scores", nargs="+", metavar="SCORES.json")
    q.add_argument("--labels", metavar="a,b,c", help="column headings instead of the system names: one per score file, in the same order")
    q = rsub.add_parser("gap", help="each system's joint accuracy and its distance to the release criterion")
    q.add_argument("scores", nargs="+", metavar="SCORES.json")
    q = rsub.add_parser("errors", help="the wrong answers of one score file, by expected label and error type",
                        description="Each wrong record gets exactly one error type, the first that fits: invalid answer (the answer failed the "
                                    "contract check); missed (a fault was expected, the answer said healthy or insufficient evidence); "
                                    "wrong cause (the answer named a fault, with a cause that is not accepted); wrong component (the cause "
                                    "is right, the component is not); false alarm (healthy or insufficient evidence was expected, the "
                                    "answer named a fault); wrong verdict (healthy and insufficient evidence were mixed up). "
                                    "Needs the cause codes that ft eval writes into the .records.jsonl file beside the score file.")
    q.add_argument("score", metavar="SCORES.json")
    q.add_argument("--json", action="store_true", help="print the result as one JSON object")
    q = rsub.add_parser("changes", help="what changed between two score files of the same incidents: fixed, broken, still wrong",
                        description="A record is right when its `correct` field is true, the same notion `ft report errors` uses. "
                                    "Both files must cover the same incident ids. A broken record is information, not a failure.")
    q.add_argument("before", metavar="BEFORE.json")
    q.add_argument("after", metavar="AFTER.json")
    q.add_argument("--json", action="store_true", help="print the result as one JSON object")
    q = rsub.add_parser("decision", help="check a written go or no-go decision against the score files")
    q.add_argument("decision", metavar="decision.json")
    q.add_argument("scores", nargs="+", metavar="SCORES.json")

    p = sub.add_parser("train", help="train a LoRA adapter from a config; --plan, --dry-run and --show-labels look first; `report` reads the results")
    p.add_argument("--config", metavar="FILE", help="a train-config/1 file")
    p.add_argument("--plan", action="store_true", help="print the config in words and the adapter's weight count (no GPU needed)")
    p.add_argument("--impl", metavar="FILE", help="with --plan: a Python file whose trainable_weights(layers, r) replaces the kit's")
    p.add_argument("--rank", type=int, metavar="N", help="with --plan: count at this rank instead of the config's")
    p.add_argument("--dry-run", action="store_true", help="load the model and attach the adapter, print the real counts, train nothing (needs a GPU)")
    p.add_argument("--resume", nargs="?", const="auto", metavar="DIR", help="continue from the latest checkpoint under the config's out folder, or from the checkpoint folder DIR")
    p.add_argument("--show-labels", metavar="RECORD_ID", help="print which tokens of one record count towards the loss (tokenizer only)")
    trsub = p.add_subparsers(dest="train_command", metavar="ACTION")
    t = trsub.add_parser("report", help="seen beside unseen incidents, the training runs, from the work folder")
    t.add_argument("--work", required=True, metavar="DIR")
    t = trsub.add_parser("curve", help="training loss and validation loss at each validation pass, from one or more train logs")
    t.add_argument("logs", nargs="*", metavar="FILE", help="train logs, for example m13/work/train-logs/*.jsonl")
    t = trsub.add_parser("diff", help="the settings that differ between two train configs (change one thing per experiment)")
    t.add_argument("config_a", metavar="configA.json")
    t.add_argument("config_b", metavar="configB.json")
    t.add_argument("--expect", metavar="key[,key...]", help="exit 1 unless exactly these keys differ (out is always left out), for example adapter.r")
    t = trsub.add_parser("checkpoints", help="each checkpoint of a run with its losses and, once scored, its validation score")
    t.add_argument("work", metavar="DIR", help="the work folder that holds runs/ and scores/")
    t.add_argument("--manifest", action="store_true", help="also print the run manifest's path, model revision, dataset hashes, time and peak memory")

    p = sub.add_parser("adapter", help="check a trained adapter")
    asub = p.add_subparsers(dest="adapter_command", metavar="ACTION")
    a = asub.add_parser("check", help="answer one incident with the base model, with the adapter on and with it switched off")
    a.add_argument("--adapter", required=True, metavar="DIR")
    a.add_argument("--bundle", required=True, metavar="ID")
    a.add_argument("--bundles", action="append", metavar="DIR", help="an extra folder of incident bundles")
    a.add_argument("--out", required=True, metavar="WORK", help="the work folder; the result is written to <WORK>/report/adapter-check.json")
    a = asub.add_parser("prompts", help="answer everyday prompts with the adapter off and on, and keep both answers (judges nothing)")
    a.add_argument("--adapter", required=True, metavar="DIR")
    a.add_argument("--prompts", required=True, metavar="FILE", help='a JSONL file of {"id": ..., "prompt": ...} lines')
    a.add_argument("--out", required=True, metavar="DIR", help="the work folder; the result is written to <DIR>/report/adapter-prompts-<run id>.json")

    p = sub.add_parser("gpu", help="GPU session: estimate, check, load the model, ask once, compare the estimate with the measurement")
    gsub = p.add_subparsers(dest="gpu_command", metavar="ACTION")
    g = gsub.add_parser("estimate", help="the model's parts, or the memory its weights need at a precision")
    g.add_argument("--model", required=True, metavar="KEY")
    g.add_argument("--parts", action="store_true", help="print the parts table from pins.json")
    g.add_argument("--precision", choices=["bf16", "nf4"])
    g.add_argument("--impl", metavar="FILE", help="a file with estimate_gb(parts, precision)")
    g.add_argument("--out", metavar="FILE", help="write the estimate as gpu-estimate/1")
    g.add_argument("--measured", action="store_true", help="load the model and count its parts (needs a GPU session)")
    g.add_argument("--json", action="store_true")
    g = gsub.add_parser("check", help="the GPU, its memory and the installed packages against the lock")
    g.add_argument("--json", action="store_true")
    g = gsub.add_parser("load", help="load the pinned model and record the memory before and after")
    g.add_argument("--model", default="base", metavar="KEY")
    g.add_argument("--precision", required=True, choices=["bf16", "nf4"])
    g.add_argument("--module", required=True, metavar="mN")
    g = gsub.add_parser("ask", help="load the model and answer one incident through the chat template")
    g.add_argument("--model", default="base", metavar="KEY")
    g.add_argument("--bundle", required=True, metavar="ID")
    g.add_argument("--precision", required=True, choices=["bf16", "nf4"])
    g.add_argument("--module", required=True, metavar="mN")
    g.add_argument("--max-new-tokens", type=int, metavar="N")
    g = gsub.add_parser("compare", help="the estimate against the measured memory")
    g.add_argument("--estimate", required=True, metavar="FILE")
    g.add_argument("--session", required=True, metavar="FILE")
    g.add_argument("--json", action="store_true")

    p = sub.add_parser("check", help="validate the JSON files in work/ folders")
    p.add_argument("dir", nargs="?", help="a folder to check (default: every labs/mN/work)")
    return parser


def cmd_pins(args):
    if args.module:
        pins_mod.module_number(args.module)
    pins = pins_mod.load_pins()
    text, missing = pins_mod.report(pins, args.module)
    print(text)
    if missing:
        print(f"error: {', '.join(missing)} is needed for {args.module} and was not found. See the Environment page.", file=sys.stderr)
        return 2
    return 0


def cmd_serve(args):
    pins = pins_mod.load_pins()
    cache = cache_dir()
    if args.stop:
        print("server stopped" if server.stop(cache) else "no server is running")
        return 0
    if args.status:
        st = server.status(cache)
        if not st["running"]:
            print("server: not running")
            return 0
        print("server: running")
        print(f"pid: {st['pid']}")
        print(f"url: {st['url']}")
        if st.get("key"):
            print(f"model: {st['key']}")
        print(f"context: {st['ctx']} tokens")
        print(f"model file: {st['model_gb']:.2f} GB")
        print(f"resident memory: {st['rss_gb']:.2f} GB")
        return 0
    url = server.start(pins, args.model, cache, ctx=args.ctx)
    print(f"server ready at {url}")
    return 0


def _load_impl(path):
    path = Path(path)
    if not path.is_file():
        raise KitError(f"--impl file not found: {path}")
    spec = importlib.util.spec_from_file_location("ft_impl_client", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    if not callable(getattr(module, "ask", None)):
        raise KitError(f"{path} has no function named ask")
    return module.ask


def _call_impl(ask, path, messages, base_url, max_tokens):
    try:
        return ask(messages, base_url=base_url, max_tokens=max_tokens)
    except urllib.error.HTTPError as exc:
        raise KitError(client.server_message(exc)) from None
    except urllib.error.URLError as exc:
        raise KitError(f"cannot reach the server at {base_url} ({exc.reason}). Start it with: uv run ft serve") from None
    except Exception as exc:
        raise KitError(f"ask() in {path} raised {type(exc).__name__}: {exc}") from None


def cmd_ask(args):
    if args.impl and (args.temperature is not None or args.seed is not None):
        raise KitError("--temperature and --seed work only with the kit's own client; drop --impl or drop them")
    pins = pins_mod.load_pins()
    bundle = bundle_mod.find_bundle(args.bundle, labs_root() / "shared" / "bundles" / "seed")
    prompt_file = TASK_DIR / "prompts" / f"{args.prompt}.md"
    if not prompt_file.is_file():
        known = ", ".join(sorted(p.stem for p in prompt_file.parent.glob("*.md")))
        raise KitError(f"unknown prompt {args.prompt!r}; available: {known}")
    messages = [
        {"role": "system", "content": prompt_file.read_text(encoding="utf-8").strip()},
        {"role": "user", "content": bundle_mod.render(bundle)},
    ]
    if args.dry_run:
        for message in messages:
            print(f"--- {message['role']} ---")
            print(message["content"])
        return 0
    base_url, max_tokens = server_url(pins), pins["decoding"]["max_new_tokens"]
    if args.impl:
        answer = _call_impl(_load_impl(args.impl), args.impl, messages, base_url, max_tokens)
    else:
        answer = client.ask(messages, base_url=base_url, max_tokens=max_tokens,
                            temperature=pins["decoding"]["temperature"] if args.temperature is None else args.temperature,
                            seed=pins["seed"] if args.seed is None else args.seed)
    print(answer)
    return 0


def cmd_tokens(args):
    path = Path(args.file)
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError):
        raise KitError(f"no such file: {path}") from None
    pieces = tokens.tokenize(text, server_url(pins_mod.load_pins()))
    if not args.count:
        print(tokens.show(pieces))
    print(tokens.count_line(len(pieces), text))
    return 0


def cmd_template(args):
    if args.template_command != "show":
        raise KitError("say what to do: uv run ft template show --model KEY messages.json")
    pins = pins_mod.load_pins()
    if args.model not in pins["models"]:
        raise KitError(f"unknown model key {args.model!r}; pins.json has: {', '.join(pins['models'])}")
    messages = template_mod.load_messages(args.file)
    st = server.status(cache_dir())
    if not st["running"]:
        raise KitError(f"no server is running. Start it with: uv run ft serve --model {args.model}")
    if st.get("key") != args.model:
        raise KitError(f"the running server holds {st.get('key') or 'an unknown model'}, not {args.model}. "
                       f"Run: uv run ft serve --stop, then: uv run ft serve --model {args.model}")
    print(template_mod.render(messages, base_url=st["url"]), end="")
    return 0


def cmd_check(args):
    dirs = [Path(args.dir)] if args.dir else check_mod.default_dirs(labs_root())
    total, problems = 0, []
    for directory in dirs:
        count, found = check_mod.check_dir(directory)
        total += count
        problems += found
    for problem in problems:
        print(f"invalid: {problem}", file=sys.stderr)
    print(f"checked {total} {'file' if total == 1 else 'files'}: {len(problems)} invalid")
    return 1 if problems else 0


def _load_validate_impl(path, schema_file):
    path = Path(path)
    if not path.is_file():
        raise KitError(f"--impl file not found: {path}")
    spec = importlib.util.spec_from_file_location("ft_impl_validator", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    if not callable(getattr(module, "validate_answer", None)):
        raise KitError(f"{path} has no function named validate_answer")
    if schema_file:
        module.SCHEMA_PATH = Path(schema_file)
    return module.validate_answer


def _read_answer(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None
    if isinstance(value, dict) and value.get("schema") == "reference/1" and "answer" in value:
        return value["answer"]
    return value


def _read_schema(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def cmd_contract(args):
    task = TASK_DIR.name
    if args.contract_command == "taxonomy":
        families = contract_mod.load_taxonomy(task)["families"]
        width = max(len(m["code"]) for f in families for m in f["mechanisms"])
        for family in families:
            print(family["title"])
            for m in family["mechanisms"]:
                print(f"  {m['code']:<{width}}  {m['title']}")
        print(f"{len(contract_mod.cause_codes(families))} cause codes in {len(families)} families")
        return 0
    if args.contract_command == "validate":
        if not args.bundle:
            raise KitError("say which incident the answer is for: --bundle ID_OR_PATH")
        answer = _read_answer(args.answer)
        folder = bundle_mod.find_bundle(args.bundle, labs_root() / "shared" / "bundles" / "seed")
        ids = contract_mod.bundle_evidence_ids(folder)
        if args.impl:
            fn = _load_validate_impl(args.impl, args.schema)
            try:
                problems = fn(answer, ids)
            except Exception as exc:
                raise KitError(f"validate_answer() in {args.impl} raised {type(exc).__name__}: {exc}") from None
            if not isinstance(problems, list):
                raise KitError(f"validate_answer() in {args.impl} must return a list of problems, not {type(problems).__name__}")
        else:
            schema = _read_schema(args.schema) if args.schema else contract_mod.load_schema(task)
            problems = contract_mod.validate_answer(answer, ids, schema=schema, rules=contract_mod.load_rules(task))
        if not problems:
            print(f"valid: {args.answer} (bundle {folder.name})")
            return 0
        for problem in problems:
            print(f"invalid: {problem}")
        print(f"{len(problems)} {'problem' if len(problems) == 1 else 'problems'}")
        return 1
    raise KitError("say what to do: uv run ft contract taxonomy, or uv run ft contract validate answer.json --bundle ID")


def cmd_bundle(args):
    seed = labs_root() / "shared" / "bundles" / "seed"
    if args.bundle_command == "show":
        folder = bundle_mod.find_bundle(args.bundle, seed)
        print(bundlecheck.show_item(folder, args.item) if args.item else bundlecheck.summary(folder))
        return 0
    if args.bundle_command == "validate":
        folders = bundlecheck.bundle_dirs(args.path or seed)
        invalid = 0
        for folder in folders:
            problems = bundlecheck.validate_bundle(folder)
            if problems:
                invalid += 1
                print(f"invalid  {folder.name}")
                for problem in problems:
                    print(f"  {problem}")
            else:
                print(f"ok       {folder.name}  {bundlecheck.item_count(folder)} items  review: {bundlecheck.review_status(folder)}")
        print(f"{len(folders)} bundles checked: {invalid} invalid")
        return 1 if invalid else 0
    raise KitError("say what to do: uv run ft bundle show ID_OR_PATH, or uv run ft bundle validate")


def cmd_eval(args):
    doc = evaluate_mod.run(args.pred, task_dir=TASK_DIR, seed_dir=labs_root() / "shared" / "bundles" / "seed",
                           split=args.split, out_dir=args.out, impl=args.impl, extra_dirs=args.bundles or ())
    written = doc.pop("_written")
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        print(evaluate_mod.format_report(doc))
        print(f"wrote {written}")
    return 0


def cmd_test(args):
    if args.test_command == "open":
        seal_mod.refuse_open()
    if args.test_command == "seal-check":
        checksum = args.checksum or labs_root() / "shared" / "sealed" / "test-v1.sha256"
        if not args.checksum and not Path(checksum).is_file():
            raise KitError("the school has not published a checksum file yet. Name one with --checksum FILE")
        doc = seal_mod.check(checksum, archive=args.archive, record=args.record)
        print(f"dataset: {doc['dataset']}")
        print(f"sha256: {doc['sha256']}")
        print(f"archive: {doc['archive']} (not opened)")
        if doc["verified"]:
            print("the archive's bytes match the checksum")
        if args.record:
            print(f"recorded in {args.record}")
        return 0
    raise KitError("say what to do: uv run ft test seal-check, or uv run ft test open")


def cmd_criteria(args):
    if args.criteria_command != "check":
        raise KitError("say what to do: uv run ft criteria check criteria.json")
    result = criteria_mod.check(args.file, task_dir=TASK_DIR, lock=args.lock)
    print(f"{args.file}: {len(result['criteria'])} criteria")
    for e in result["criteria"]:
        if not isinstance(e, dict):
            continue
        against = f" against {e['against']}" if e.get("against") else ""
        print(f"  {e.get('id', '?'):<16}{e.get('metric')} {e.get('op')} {e.get('value')} on {e.get('on')}{against} ({e.get('split')})")
    print(f"sha256: {result['sha256']}")
    problems = result["problems"]
    for problem in problems:
        print(f"invalid: {problem}")
    if problems:
        print(f"{len(problems)} {'problem' if len(problems) == 1 else 'problems'}")
        return 1
    if result["lock"] == "frozen":
        print(f"frozen in {args.lock}")
    elif result["lock"] == "unchanged":
        print(f"unchanged since it was frozen in {args.lock}")
    return 0


def _plural(n, word):
    return f"{n} {word if n == 1 else word + 's'}"


DATA_CHECKS = ["records", "support", "duplicates", "split", "one-split", "teaching"]


def _read_records(paths, strict):
    """Return (records, problems). A line that is not a JSON object is a problem, or a setup error when strict."""
    records, problems = [], []
    for path in paths:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (FileNotFoundError, IsADirectoryError):
            raise KitError(f"no such file: {path}") from None
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                value, issue = None, f"{path} line {number}: not valid JSON ({exc.msg} at column {exc.colno})"
            else:
                issue = None if isinstance(value, dict) else f"{path} line {number}: not a JSON object"
            if issue:
                if strict:
                    raise KitError(issue)
                problems.append(issue)
            else:
                records.append(value)
    return records, problems


def _usable(record):
    messages = record.get("messages")
    return (isinstance(messages, list) and len(messages) == 3 and all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages)
            and all(isinstance(record.get(k), str) for k in ("kind", "record_id", "split", "blueprint_id")))


def _key_function(impl, task):
    if impl:
        fn = dataset_mod.load_function(impl, "dedupe_key")

        def key(record):
            try:
                value = fn(record)
            except Exception as exc:
                raise KitError(f"dedupe_key() in {impl} raised {type(exc).__name__} for {record.get('record_id')}: {exc}") from None
            if not isinstance(value, str):
                raise KitError(f"dedupe_key() in {impl} must return a string, not {type(value).__name__}")
            return value
        return key
    rules = dataset_mod.normalise_rules(task)
    return lambda record: dataset_mod.dedupe_key(record, rules)


def cmd_data_check(args):
    if not args.files:
        raise KitError("say which files to check: uv run ft data check FILE [FILE ...]")
    names = args.only or DATA_CHECKS
    for name in names:
        if name not in DATA_CHECKS:
            raise KitError(f"unknown check {name!r}; the checks are: {', '.join(DATA_CHECKS)}")
    task = TASK_DIR.name
    key = _key_function(args.impl, task)
    everything, parse_problems = _read_records(args.files, strict=False)
    records = [r for r in everything if _usable(r)]
    group = dataset_mod.group_key(task)
    label = group[:-3] if group.endswith("_id") else group
    seed = labs_root() / "shared" / "bundles" / "seed"
    out, result, total = [], {}, 0
    if "records" in names:
        bad = list(parse_problems)
        for record in everything:
            if _usable(record):
                items = [{"id": i} for i in dataset_mod.evidence_blocks(record["messages"][1]["content"])]
                bad += records_mod.check_record(record, SimpleNamespace(items=items), task)
            else:
                bad += records_mod.check_record(record, SimpleNamespace(items=[]), task)
        invalid = len({p.split(":")[0] for p in bad})
        out.append(f"records: {len(everything)} checked, {invalid} invalid")
        out += [f"  invalid: {p}" for p in bad]
        total += len(bad)
        result["format"] = {"checked": len(everything), "invalid": invalid, "problems": bad}
    if "support" in names:
        causes = dataset_mod.support_rules(task)
        verdicts = [dataset_mod.support_problem(r, causes) for r in records]
        unsupported = [p for status, p in verdicts if status == "unsupported"]
        unchecked = sum(1 for status, _ in verdicts if status == "unchecked")
        diagnoses = sum(1 for status, _ in verdicts if status != "skipped")
        extra = f" ({unchecked} could not be checked: no signs for their cause)" if unchecked else ""
        if unsupported:
            many = len(unsupported) != 1
            out.append(f"support: {len(unsupported)} of {diagnoses} diagnoses {'are' if many else 'is'} not supported by {'their' if many else 'its'} evidence{extra}")
            out += [f"  {p}" for p in unsupported]
        elif diagnoses:
            out.append(f"support: all {diagnoses} diagnoses are supported by their evidence{extra}")
        else:
            out.append("support: no diagnoses to check")
        total += len(unsupported)
        result["support"] = {"diagnoses": diagnoses, "unsupported": unsupported, "unchecked": unchecked}
    if "duplicates" in names:
        groups = dataset_mod.duplicate_groups(records, key)
        extra_records = sum(len(g) - 1 for g in groups)
        across = [g for g in groups if len({r["split"] for r in g}) > 1]
        if groups:
            tail = f"{len(across)} {'group' if len(across) == 1 else 'groups'} across splits" if across else "none across splits"
            out.append(f"duplicates: {_plural(len(groups), 'group')}, {_plural(extra_records, 'extra record')} ({tail})")
            out += ["  " + ", ".join(f"{r['record_id']} ({r['split']})" for r in g) for g in groups]
        else:
            out.append(f"duplicates: none found among {len(records)} records")
        total += len(groups)
        result["duplicates"] = {"groups": len(groups), "extra": extra_records, "across_splits": len(across),
                                "members": [[r["record_id"] for r in g] for g in groups]}
    if "split" in names:
        found = dataset_mod.leaks(records, group)
        if found:
            out.append(f"split: {_plural(len(found), label)} {'is' if len(found) == 1 else 'are'} in more than one split")
            for name, splits in found.items():
                out.append(f"  {name}: " + ", ".join(f"{s} {len(ids)}" for s, ids in splits.items()))
        else:
            out.append(f"split: no {label} is in more than one split")
        total += len(found)
        result["split"] = {"leaking": {g: {s: ids for s, ids in sp.items()} for g, sp in found.items()}}
    if "one-split" in names:
        mixed, per_file = [], []
        for path in args.files:
            found = {}
            for record in _read_records([path], strict=False)[0]:
                if isinstance(record.get("split"), str):
                    found.setdefault(record["split"], []).append(str(record.get("record_id")))
            minority = None
            if len(found) > 1:
                minority = min(found, key=lambda name: (len(found[name]), name == "train", name))
                mixed.append(path)
            per_file.append({"file": path, "splits": {name: len(ids) for name, ids in found.items()}, "mixed": minority is not None,
                             "minority": minority, "record_ids": found[minority][:5] if minority else [],
                             "more": max(0, len(found[minority]) - 5) if minority else 0})
        details = []
        for item in per_file:
            if not item["mixed"]:
                continue
            counts = ", ".join(f"{name} {n}" for name, n in item["splits"].items())
            more = f" and {item['more']} more" if item["more"] else ""
            details.append(f"  {item['file']}: {counts}. First records of {item['minority']}: {', '.join(item['record_ids'])}{more}. "
                           "Validation or test records must never be trained on")
        if mixed:
            out.append(f"one split per file: {_plural(len(mixed), 'file')} {'holds' if len(mixed) == 1 else 'hold'} records of more than one split")
            out += details
        else:
            out.append("one split per file: no file holds more than one split")
        total += len(mixed)
        result["one_split"] = {"mixed": len(mixed), "files": per_file}
    if "teaching" in names:
        lines = dataset_mod.teaching_lines(seed)
        found = dataset_mod.teaching_leaks(records, lines) if lines else {}
        if not lines:
            out.append("teaching: no teaching files found to compare with")
        elif found:
            out.append(f"teaching: {_plural(len(found), 'record')} {'holds' if len(found) == 1 else 'hold'} a line of a teaching file")
            out += [f"  {rid}" for rid in found]
        else:
            out.append(f"teaching: no teaching text found in {len(records)} records")
        total += len(found)
        result["teaching"] = {"records": sorted(found)}
    if args.json:
        print(json.dumps({"records": len(everything), **result, "problems": total}, indent=2))
        return 1 if total else 0
    print("\n".join(out))
    print(_plural(total, "problem") if total else ("all checks passed" if names == DATA_CHECKS else "no problems found"))
    return 1 if total else 0


def cmd_data_count(args):
    if not args.files:
        raise KitError("say which files to count: uv run ft data count FILE [FILE ...]")
    codes = analysis_mod.cause_codes()
    docs = []
    for path in args.files:
        records, _ = _read_records([path], strict=True)
        docs.append((path, analysis_mod.count_labels(records, codes)))
    for number, (path, doc) in enumerate(docs):
        if number:
            print()
        print("\n".join(analysis_mod.count_lines(path, doc)))
    return 0


def cmd_data_sample(args):
    try:
        fraction = float(args.fraction)
    except ValueError:
        raise KitError(f"--fraction must be a number above 0 and at most 1, not {args.fraction!r}") from None
    if not 0 < fraction <= 1:
        raise KitError(f"--fraction must be above 0 and at most 1, not {args.fraction}. For half of the records use --fraction 0.5")
    if Path(args.out).resolve() == Path(args.file).resolve():
        raise KitError(f"--out is the input file {args.file}. Write the sample to a new file")
    records, _ = _read_records([args.file], strict=True)
    if not records:
        raise KitError(f"{args.file} has no records")
    seed = pins_mod.load_pins()["seed"] if args.seed is None else args.seed
    kept, table = analysis_mod.sample_records(records, fraction, seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(records_mod.to_line(r) + "\n" for r in kept), encoding="utf-8")
    width = max(len(label) for label in table)
    print(f"{'label'.ljust(width)}  {'before':>6}  {'after':>5}")
    for label, (before, after) in table.items():
        print(f"{label.ljust(width)}  {before:>6}  {after:>5}")
    print(f"{len(records)} -> {len(kept)} records (fraction {fraction:g}, seed {seed})")
    print(f"wrote {out}")
    return 0


def cmd_data_dedupe(args):
    key = _key_function(args.impl, TASK_DIR.name)
    records, _ = _read_records([args.source], strict=True)
    seen, kept, dropped = {}, [], []
    groups = set()
    for record in records:
        k = key(record)
        if k in seen:
            dropped.append((record, seen[k]))
            groups.add(k)
        else:
            seen[k] = record["record_id"]
            kept.append(record)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(records_mod.to_line(r) + "\n" for r in kept), encoding="utf-8")
    print(f"read {_plural(len(records), 'record')}")
    print(f"dropped {_plural(len(dropped), 'duplicate')} in {_plural(len(groups), 'group')}" + (":" if dropped else ""))
    for record, first in dropped:
        print(f"  {record['record_id']} is the same as {first}")
    print(f"kept {_plural(len(kept), 'record')}")
    print(f"wrote {out}")
    return 0


def _fractions(text):
    fractions = {}
    for part in text.split(","):
        name, _, value = part.partition("=")
        try:
            fractions[name.strip()] = float(value)
        except ValueError:
            raise KitError(f"--fractions must look like train=0.75,val=0.25, not {text!r}") from None
    if "test" in fractions:
        raise KitError("the test set is sealed: the school builds it apart from this data, and nothing here splits one off. Use train and val")
    if abs(sum(fractions.values()) - 1) > 1e-6:
        raise KitError(f"the fractions must add up to 1; these add up to {sum(fractions.values()):g}")
    return fractions


def cmd_data_snapshot(args):
    """dataset.json for files already split by blueprint before capture. Counts are what the files hold; test is 0, with no hash."""
    folder = Path(args.dir)
    if not folder.is_dir():
        raise KitError(f"no such folder: {folder}")
    task = TASK_DIR.name
    splits = {}
    for name in ("train", "val"):
        path = folder / f"{name}.jsonl"
        splits[name] = _read_records([path], strict=True)[0] if path.exists() else []
    doc = dataset_mod.dataset_doc(args.name, task, splits, args.built_from or folder.name, dataset_mod.group_key(task))
    (folder / "dataset.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    for name in ("train", "val"):
        print(f"{name}: {_plural(doc['counts'][name], 'record')} in {_plural(doc['blueprints'][name], 'blueprint')}")
    print("test: 0 records (the test set is sealed)")
    print(f"wrote {folder / 'dataset.json'}")
    return 0


def cmd_data_split(args):
    task = TASK_DIR.name
    fractions = _fractions(args.fractions)
    fn = dataset_mod.load_function(args.impl, "grouped_split") if args.impl else dataset_mod.grouped_split
    records, _ = _read_records([args.source], strict=True)
    group = dataset_mod.group_key(task)
    seed = pins_mod.load_pins()["seed"] if args.seed is None else args.seed
    try:
        result = fn(records, group, fractions, seed)
    except Exception as exc:
        raise KitError(f"grouped_split() raised {type(exc).__name__}: {exc}") from None
    problems = dataset_mod.check_split_result(records, result, group)
    if problems:
        for problem in problems:
            print(f"invalid: {problem}")
        print(f"{_plural(len(problems), 'problem')}")
        print("nothing was written")
        return 1
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        (out_dir / f"{name}.jsonl").write_text("".join(records_mod.to_line(r) + "\n" for r in rows), encoding="utf-8")
    doc = dataset_mod.dataset_doc(args.name, task, result, args.built_from or Path(args.source).name, group)
    (out_dir / "dataset.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    for name in ("train", "val"):
        print(f"{name}: {_plural(doc['counts'][name], 'record')} in {_plural(doc['blueprints'][name], 'blueprint')}")
    print("test: 0 records (the test set is sealed)")
    print(f"wrote {', '.join(str(out_dir / f) for f in [f'{n}.jsonl' for n in result] + ['dataset.json'])}")
    return 0


def cmd_data_negative(args):
    task = TASK_DIR.name
    folder = bundle_mod.find_bundle(args.bundle, labs_root() / "shared" / "bundles" / "seed")
    bundle = records_mod.load_bundle(folder)
    builder_path = TASK_DIR / records_mod.records_config(task)["builder"]
    ask = dataset_mod.load_function(args.impl or builder_path, "ask_for_more")
    drop = [d.strip() for d in args.drop.split(",") if d.strip()] if args.drop else None
    record, problems = negatives_mod.negative_record(bundle, drop, ask, task, records_mod.task_builder(task))
    if problems:
        for problem in problems:
            print(f"invalid: {problem}")
        print(f"{_plural(len(problems), 'problem')}")
        print("nothing was written")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(records_mod.to_line(record) + "\n", encoding="utf-8")
    gone = sorted(set(i["id"] for i in bundle.items) - set(dataset_mod.evidence_blocks(record["messages"][1]["content"])), key=lambda i: int(i[1:]))
    kept = sorted(dataset_mod.evidence_blocks(record["messages"][1]["content"]), key=lambda i: int(i[1:]))
    if args.json:
        print(json.dumps({"record_id": record["record_id"], "dropped": gone, "kept": kept, "out": str(out)}, indent=2))
        return 0
    print(f"built 1 record from {bundle.id} without {', '.join(gone)} (insufficient-evidence)")
    print(f"kept {', '.join(kept)}")
    print(f"wrote {out}")
    return 0


def _read_json_file(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KitError(f"no such file: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KitError(f"{path} is not valid JSON: {exc}") from None


def cmd_data_sources(args):
    doc = _read_json_file(args.file)
    problems = sources_mod.register_problems(doc)
    if problems:
        for problem in problems:
            print(f"invalid: {problem}")
        print(_plural(len(problems), "problem"))
        return 1
    print(_plural(len(doc["sources"]), "source"))
    for line in sources_mod.register_lines(doc):
        print(f"  {line}")
    return 0


def cmd_data_card(args):
    if args.check:
        if not args.dataset:
            raise KitError("say which dataset the card describes: --dataset dataset.json")
        problems = sources_mod.card_problems(Path(args.check).read_text(encoding="utf-8") if Path(args.check).is_file() else _missing(args.check),
                                             _read_json_file(args.dataset))
        for problem in problems:
            print(f"invalid: {problem}")
        if problems:
            print(_plural(len(problems), "problem"))
            return 1
        print(f"{args.check}: the card is complete")
        return 0
    if not (args.dataset and args.sources and args.out):
        raise KitError("say what to do: ft data card --dataset dataset.json --sources sources.json --out FILE, or ft data card --check FILE --dataset dataset.json")
    register = _read_json_file(args.sources)
    problems = sources_mod.register_problems(register)
    if problems:
        for problem in problems:
            print(f"invalid: {problem}")
        print("fix the register first: a card lists its sources")
        return 1
    out = Path(args.out)
    if out.exists() and not args.force:
        raise KitError(f"{out} already exists and may hold your words. Add --force to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(sources_mod.card_skeleton(_read_json_file(args.dataset), register), encoding="utf-8")
    print(f"wrote {out}")
    print(f"{len(sources_mod.CARD_SECTIONS)} sections are left for you: " + ", ".join(t for t, _ in sources_mod.CARD_SECTIONS))
    return 0


def _missing(path):
    raise KitError(f"no such file: {path}")


def _running_server():
    st = server_mod_status()
    if not st["running"]:
        raise KitError("no server is running. Start it with: uv run ft serve")
    return st


def server_mod_status():
    return server.status(cache_dir())


def cmd_data_lengths(args):
    pins = pins_mod.load_pins()
    records, _ = _read_records([args.file], strict=True)
    st = _running_server()
    count = lambda text: len(tokens.tokenize(text, st["url"]))
    rows = [dataset_mod.with_lengths(r, count) for r in records]
    limit = args.limit or pins["limits"]["max_input_tokens"]
    report = dataset_mod.lengths_report(rows, limit)
    print(f"{_plural(report['count'], 'record')}: shortest {report['min_in']} tokens, median {report['median_in']}, "
          f"longest {report['longest']['record_id']} ({report['longest']['tokens_in']} tokens)")
    over = report["over"]
    print(f"limit: {limit} input tokens; " + ("no record is over it" if not over else f"{_plural(len(over), 'record')} {'is' if len(over) == 1 else 'are'} over it"))
    for rid in over:
        print(f"  {rid}")
    longest = next(r for r in rows if r["record_id"] == report["longest"]["record_id"])
    user = longest["messages"][1]["content"]
    kinds = {m.group(1): m.group(2) for m in re.finditer(r"^\[([A-Z]+[0-9]+)\] ([^(\n]+?) \(", user, re.MULTILINE)}
    print("the longest record, by evidence item:")
    for ident, block in dataset_mod.evidence_blocks(user).items():
        print(f"  {ident} {kinds.get(ident, '')}: {count(block)} tokens")
    if args.write:
        out = Path(args.write)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(records_mod.to_line(r) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {out}")
    return 0


REWORD_SYSTEM = ("You reword text for an incident runbook. Use different words and a different sentence structure, so that it does not read "
                 "the same, but keep every name, number, evidence ID and command exactly as written, and add no fact. Reply with one JSON object with the keys \"unknowns\" (a list with exactly the same number of entries as the input, "
                 "so an empty list stays empty) and \"next_check\" (a string), and nothing else.")


def cmd_data_reword(args):
    pins = pins_mod.load_pins()
    folder = bundle_mod.find_bundle(args.bundle, labs_root() / "shared" / "bundles" / "seed")
    bundle = records_mod.load_bundle(folder)
    answer = bundle.reference["answer"]
    original = {"unknowns": list(answer["unknowns"]), "next_check": answer["next_check"]}
    st = _running_server()
    messages = [{"role": "system", "content": REWORD_SYSTEM}, {"role": "user", "content": json.dumps(original, ensure_ascii=False)}]
    reply = client.ask(messages, base_url=st["url"], max_tokens=pins["decoding"]["max_new_tokens"], temperature=args.temperature, seed=pins["seed"])
    try:
        reworded = wording_mod.parse_reply(reply)
    except ValueError as exc:
        raise KitError(f"the model's reply was not JSON in the form asked for: {exc}") from None
    doc = {"schema": "reworded/1", "bundle_id": bundle.id, "model": st.get("key") or "base", "original": original, "reworded": reworded}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"reworded the next check of {bundle.id} with {doc['model']}")
    if reworded == original:
        print("note: the model gave back the original words")
    print(f"wrote {out}")
    return 0


def cmd_data_reword_check(args):
    doc = _read_json_file(args.file)
    folder = bundle_mod.find_bundle(args.bundle, labs_root() / "shared" / "bundles" / "seed")
    schema_problems = dataset_mod_validate(doc)
    problems = schema_problems or wording_mod.wording_problems(doc["original"], doc["reworded"], bundle_mod.render(folder))
    for problem in problems:
        print(f"invalid: {problem}")
    if problems:
        print(_plural(len(problems), "problem"))
        return 1
    print("ok: the rewording adds no name, number or evidence ID that the evidence and the original do not hold")
    return 0


def dataset_mod_validate(doc):
    from .core.schema import load_schema, validate
    return validate(doc, load_schema("reworded/1")) if isinstance(doc, dict) else ["the file must be a JSON object"]


def cmd_data(args):
    handlers = {"check": cmd_data_check, "count": cmd_data_count, "sample": cmd_data_sample, "dedupe": cmd_data_dedupe, "split": cmd_data_split, "snapshot": cmd_data_snapshot, "negative": cmd_data_negative,
                "sources": cmd_data_sources, "card": cmd_data_card, "lengths": cmd_data_lengths, "reword": cmd_data_reword,
                "reword-check": cmd_data_reword_check}
    if args.data_command in handlers:
        return handlers[args.data_command](args)
    if args.data_command != "build":
        raise KitError("say what to do: uv run ft data build --out FILE, or uv run ft data check FILE")
    task = TASK_DIR.name
    config = records_mod.records_config(task)
    kinds = args.kind or ["diagnose"]
    for kind in kinds:
        if kind not in config["targets"]:
            raise KitError(f"unknown kind {kind!r}; this task has: {', '.join(config['targets'])}")
    seed = labs_root() / "shared" / "bundles" / "seed"
    folders = [bundle_mod.find_bundle(b, seed) for b in args.bundle] if args.bundle else bundlecheck.bundle_dirs(seed)
    bundles = [records_mod.load_bundle(f) for f in folders]
    builder = records_mod.load_builder(args.impl) if args.impl else records_mod.task_builder(task)
    records, problems = records_mod.build(bundles, kinds, task, builder, prompt_id=args.prompt)
    if problems:
        for problem in problems:
            print(f"invalid: {problem}")
        failed = len({p.split(":")[0] for p in problems})
        print(f"{_plural(len(problems), 'problem')} in {_plural(failed, 'record')}")
        print("nothing was written")
        return 1
    lines = [records_mod.to_line(r) for r in records]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    redacted = {}
    for record in records:
        for kind, count in record["meta"]["redacted"].items():
            redacted[kind] = redacted.get(kind, 0) + count
    digest = records_mod.sha256_of_lines(lines)
    if args.json:
        print(json.dumps({"records": len(records), "bundles": len(bundles), "kinds": kinds, "redacted": dict(sorted(redacted.items())),
                          "sha256": digest, "out": str(out)}, indent=2))
        return 0
    print(f"built {_plural(len(records), 'record')} from {_plural(len(bundles), 'bundle')} ({', '.join(kinds)})")
    if redacted:
        detail = ", ".join(f"{k} {n}" for k, n in sorted(redacted.items()))
        print(f"redacted: {_plural(sum(redacted.values()), 'value')} ({detail})")
    else:
        print("redacted: nothing matched")
    print(f"sha256: {digest}")
    print(f"wrote {out}")
    return 0


def _bundle_roots():
    base = labs_root() / "shared" / "bundles"
    return base / "seed", base / "val"


def _task_systems():
    task = json.loads((TASK_DIR / "task.json").read_text(encoding="utf-8"))
    return task.get("systems", {})


def _build_context(spec, args, out):
    """The function that makes the passages and helper-results block, and what the manifest records about them."""
    import hashlib
    cfg, tool_cfg = _task_cfg("retrieval"), _task_cfg("tools")
    index = Path(args.index) if args.index else out / "index.sqlite"
    make, label, loaded, names = None, None, None, spec.get("tools", [])
    info = None
    if spec.get("retrieval"):
        index_hash = retrieval_mod.index_sha256(index)
        make, label = _query_fn(args.query_impl)
        info = {"index_sha256": index_hash, "k": cfg["k"], "passage_chars": cfg["passage_chars"], "query": label}
    helpers = TASK_DIR / tool_cfg["file"]
    if names:
        problems = tools_mod.source_problems(helpers)
        if problems:
            raise KitError("the helper file breaks the read-only rule: " + "; ".join(problems))
        loaded = tools_mod.load_tools(helpers)
    tools_info = [{"name": n, "file_sha256": hashlib.sha256(helpers.read_bytes()).hexdigest()} for n in names]

    def context(folder):
        items = tools_mod.snapshot(folder)
        parts = []
        if make:
            hits = retrieval_mod.search(index, make(items), cfg["k"])
            body = retrieval_mod.format_passages(hits, cfg["passage_chars"]) if hits else "(no passage matched)"
            parts.append("Reference passages (from the documentation and the runbooks; they may not apply to this incident):\n\n" + body)
        if names:
            results = tools_mod.run(loaded, names, items)
            parts.append("Helper results (computed from the evidence above by read-only helpers):\n\n" + tools_mod.format_results(results, tool_cfg["chars"]))
        return "\n\n".join(parts)
    return context, info, tools_info


def cmd_predict(args):
    import platform
    import time
    from datetime import datetime, timezone

    if args.split == "test":
        raise KitError("the test set is sealed: nothing runs on it before module 15")
    systems = _task_systems()
    if args.system not in systems:
        raise KitError(f"unknown system {args.system!r}; available: {', '.join(sorted(systems))}")
    spec = systems[args.system]
    if spec.get("adapter") and not args.adapter:
        raise KitError(f"system {args.system} answers with a trained adapter: add --adapter DIR")
    if args.adapter and not spec.get("adapter"):
        raise KitError(f"system {args.system} has no adapter; --adapter is only for: "
                       + ", ".join(sorted(k for k, v in systems.items() if v.get("adapter"))))
    backend = None
    if args.adapter:
        backend = gpu_mod.get_backend()
        _need_cuda(backend, "answering with an adapter")
    pins = pins_mod.load_pins()
    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        prompt_id = prompt_path.stem
        if not prompt_path.is_file():
            raise KitError(f"prompt file not found: {prompt_path}")
    else:
        prompt_id = systems[args.system]["prompt"]
        prompt_path = TASK_DIR / "prompts" / f"{prompt_id}.md"
    system_text = prompt_path.read_text(encoding="utf-8").strip()

    seed, val = _bundle_roots()
    extra = args.bundles or []
    split = args.split
    if args.records:
        rows = train_mod.read_records(args.records)
        splits = {r.get("split") for r in rows}
        if len(splits) != 1:
            raise KitError(f"{args.records} holds records of more than one split ({', '.join(sorted(map(str, splits)))}); run one split at a time")
        found_split = splits.pop()
        if args.split and args.split != found_split:
            raise KitError(f"{args.records} holds {found_split} records, not {args.split}")
        split = found_split
        if split == "test":
            raise KitError("the test set is sealed: nothing runs on it before module 15")
        ids = list(dict.fromkeys(r["record_id"].split(".")[0] for r in rows))
    elif args.bundle:
        ids = args.bundle
    elif not split:
        raise KitError("say which incidents to run: --split S, or --records FILE")
    if args.records or args.bundle:
        folders = [bundle_mod.find_bundle(b, seed, extra) for b in ids]
    else:
        folders = sorted((f.parent for root in (seed, val, *map(Path, extra)) for f in root.glob("*/bundle.json")
                          if json.loads(f.read_text(encoding="utf-8")).get("split") == split), key=lambda f: f.name)
    for folder in folders:
        found = json.loads((folder / "bundle.json").read_text(encoding="utf-8")).get("split")
        if found != split:
            raise KitError(f"{folder.name} is in the {found} split, not {split}")
    if args.limit is not None:
        folders = folders[:args.limit]
    if not folders:
        raise KitError(f"no incident of the {split} split was found under {seed.parent}")

    schema, rules = contract_mod.load_schema(TASK_DIR.name), contract_mod.load_rules(TASK_DIR.name)
    validate = lambda answer, ids: contract_mod.validate_answer(answer, ids, schema=schema, rules=rules)
    decoding = {**pins["decoding"], "seed": pins["seed"]}
    base_url = server_url(pins)
    ask = lambda messages: client.ask(messages, base_url=base_url, max_tokens=decoding["max_new_tokens"],
                                      temperature=decoding["temperature"], seed=decoding["seed"])
    adapter_sha = None
    if backend:
        adapter_sha = train_mod.adapter_sha256(args.adapter)
        pin = pins["models"]["base"]
        handle = backend.load_train(pin["repo"], pin["revision"], "nf4", train_mod._compute_dtype(pins))
        handle = backend.load_adapter(handle, args.adapter)
        backend.reset_peak()
        ask = lambda messages: backend.generate(handle, messages, pin.get("template_kwargs", {}), pins["decoding"])["text"]
    moment = datetime.now(timezone.utc)
    run_id = predict_mod.new_run_id(moment)
    started = time.monotonic()
    tty = sys.stderr.isatty()

    def progress(done, total, line):
        if tty:
            print(f"\r{done}/{total} {line['record_id']}", end="", file=sys.stderr, flush=True)

    retrieval_info, tools_info, context = None, [], None
    if spec.get("retrieval") or spec.get("tools"):
        context, retrieval_info, tools_info = _build_context(spec, args, Path(args.out))
    lines = predict_mod.run_all(folders, system_text, ask, validate, run_id=run_id, system=args.system, progress=progress, context=context)
    if tty:
        print(file=sys.stderr)
    wall = time.monotonic() - started
    model = pins["models"]["base"]
    if backend:
        model_info = {"key": "base", "repo": model["repo"], "revision": model["revision"], "adapter_sha256": adapter_sha,
                      "precision": "nf4", "runtime": f"transformers {backend.versions().get('transformers')}"}
        template_info = {"source": "tokenizer", "sha256": None}
        device_info = backend.device()
    else:
        model_info = {"key": "base", "repo": model["repo"], "revision": model["revision"], "adapter_sha256": None,
                      "precision": model["gguf"]["precision"], "runtime": f"llama.cpp {pins['tools']['llama.cpp']['version']}"}
        template_info = {"source": "model file", "sha256": model["gguf"]["sha256"]}
        device_info = {"class": "apple-silicon-gpu" if (platform.system(), platform.machine()) == ("Darwin", "arm64") else "cpu",
                       "name": platform.platform(), "memory_gb": None}
    manifest = predict_mod.manifest(
        run_id=run_id, module=args.module, system=args.system,
        model=model_info,
        split=split, record_ids=[l["record_id"] for l in lines],
        prompt={"id": prompt_id, "file": str(args.prompt_file or prompt_path.relative_to(TASK_DIR.parent.parent)),
                "sha256": predict_mod.sha256_text(system_text)},
        decoding=decoding, limits=pins["limits"], template=template_info, device=device_info,
        wall_s=round(wall, 1), per_answer_s=round(wall / len(lines), 1), retrieval=retrieval_info, tools=tools_info)
    if backend:
        manifest["timing"]["peak_memory_gb"] = round(backend.peak_allocated_gb(), 3)
    out = Path(args.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    pred_file = out / "predictions" / f"{args.system}-{split}-{run_id}.jsonl"
    pred_file.write_text("".join(json.dumps(l) + "\n" for l in lines), encoding="utf-8")
    run_file = out / "runs" / f"{run_id}.json"
    run_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    passed = sum(1 for l in lines if l["valid"])
    summary = {"system": args.system, "prompt": prompt_id, "split": split, "records": len(lines), "valid": passed,
               "per_answer_s": manifest["timing"]["per_answer_s"], "wall_s": manifest["timing"]["wall_s"],
               "predictions": str(pred_file), "manifest": str(run_file)}
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(f"system {args.system}, prompt {prompt_id}, split {split}: {len(lines)} incidents")
    print(f"decoding: temperature {decoding['temperature']}, top_p {decoding['top_p']}, max_new_tokens {decoding['max_new_tokens']}, seed {decoding['seed']}")
    print(f"answers that passed the contract check: {passed} of {len(lines)}")
    print(f"seconds per answer: {summary['per_answer_s']} ({len(lines)} answers in {summary['wall_s']} s)")
    print(f"wrote {pred_file}")
    print(f"wrote {run_file}")
    return 0


def cmd_prompt(args):
    seed, val = _bundle_roots()
    if args.prompt_command == "example":
        folder = bundle_mod.find_bundle(args.bundle, seed)
        try:
            print(promptcheck_mod.example_block(folder, [i.strip() for i in args.items.split(",") if i.strip()], args.match))
        except KitError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1 if "cites" in str(exc) else 2
        return 0
    if args.prompt_command != "check":
        print("usage: ft prompt example|check", file=sys.stderr)
        return 2
    path = Path(args.file)
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError):
        raise KitError(f"no such prompt file: {path}") from None
    result = promptcheck_mod.check_prompt(text, training=promptcheck_mod.load_set([seed]), protected=promptcheck_mod.load_set([val]))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"prompt {path}")
        print(f"worked examples: {len(result['examples'])}" + (f" ({', '.join(result['examples'])})" if result["examples"] else ""))
        if result["problems"]:
            for problem in result["problems"]:
                print(f"problem: {problem}")
        else:
            print("problems: none")
    return 1 if result["problems"] else 0


def _load_scores(names):
    docs = []
    for name in names:
        try:
            docs.append(json.loads(Path(name).read_text(encoding="utf-8")))
        except FileNotFoundError:
            raise KitError(f"no such file: {name}") from None
        except json.JSONDecodeError as exc:
            raise KitError(f"{name} is not valid JSON: {exc.msg}") from None
    return docs


def _joint_criterion():
    criteria = json.loads((TASK_DIR / "criteria.json").read_text(encoding="utf-8"))["criteria"]
    return next(c for c in criteria if c["id"] == "joint")


def cmd_report(args):
    if args.report_command == "families":
        labels = None
        if args.labels is not None:
            labels = [x.strip() for x in args.labels.split(",")]
            if len(labels) != len(args.scores):
                raise KitError(f"--labels gives {len(labels)} {'name' if len(labels) == 1 else 'names'} for {len(args.scores)} score "
                               f"{'file' if len(args.scores) == 1 else 'files'}. Give one name per score file, separated by commas")
            if not all(labels):
                raise KitError("--labels has an empty name. Give one non-empty name per score file, separated by commas")
        print(report_mod.families_table(_load_scores(args.scores), labels))
        return 0
    if args.report_command == "errors":
        doc = analysis_mod.errors_report(args.score)
        print(json.dumps(doc, indent=2) if args.json else "\n".join(analysis_mod.errors_lines(doc)))
        return 0
    if args.report_command == "changes":
        doc = analysis_mod.changes_report(args.before, args.after)
        print(json.dumps(doc, indent=2) if args.json else "\n".join(analysis_mod.changes_lines(doc)))
        return 0
    if args.report_command == "gap":
        print(report_mod.gap_table(_load_scores(args.scores), _joint_criterion()))
        return 0
    if args.report_command == "decision":
        try:
            decision = json.loads(Path(args.decision).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise KitError(f"no such file: {args.decision}") from None
        except json.JSONDecodeError as exc:
            raise KitError(f"{args.decision} is not valid JSON: {exc.msg}") from None
        schema = load_schema("go-decision/1")
        problems = validate(decision, schema) + report_mod.decision_problems(decision, _load_scores(args.scores), _joint_criterion())
        for problem in problems:
            print(problem)
        print("decision matches the scores" if not problems else f"{len(problems)} problem(s) in {args.decision}")
        return 1 if problems else 0
    print("usage: ft report families|gap|errors|changes|decision ...", file=sys.stderr)
    return 2


def _task_cfg(key):
    return json.loads((TASK_DIR / "task.json").read_text(encoding="utf-8")).get(key, {})


def _query_fn(impl):
    """(function items -> query text, label). The default is the task's error-line rule."""
    if impl:
        path = Path(impl)
        if not path.is_file():
            raise KitError(f"query file not found: {path}")
        spec = importlib.util.spec_from_file_location("my_query", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
        if not callable(getattr(module, "make_query", None)):
            raise KitError(f"{path} has no function make_query(items)")
        return module.make_query, f"make_query in {path}"
    patterns = _task_cfg("retrieval")["error_patterns"]
    return (lambda items: retrieval_mod.error_query(items, patterns)), "error lines of the evidence"


def _show_hits(hits):
    for number, h in enumerate(hits, 1):
        print(f"{number}. [{h['id']}] {h['heading']}  (score {h['score']})")
    if not hits:
        print("no passage matches")


def cmd_index(args):
    cfg = _task_cfg("retrieval")
    if args.index_command == "build":
        docs = Path(args.docs) if args.docs else labs_root() / cfg["docs"]
        found = retrieval_mod.passages(docs)
        problems = retrieval_mod.leak_problems(found, _bundle_roots())
        if problems:
            for problem in problems:
                print(problem)
            print(f"index not built: {len(problems)} problem(s) found; a corpus must not hold an incident or its answer")
            return 1
        built = retrieval_mod.build_index(found, args.out)
        names = {p["doc"] for p in found}
        print(f"built {args.out}: {built['passages']} passages from {len(names)} documents")
        print(f"index sha256: {built['sha256'][:12]}")
        print("leak check: clean")
        return 0
    if args.index_command == "search":
        k = args.k or cfg["k"]
        if args.bundle:
            seed, _ = _bundle_roots()
            items = tools_mod.snapshot(bundle_mod.find_bundle(args.bundle, seed))
            make, label = _query_fn(args.query_impl)
            query = make(items)
            print(f"query: {label}")
            print("query terms: " + ", ".join(retrieval_mod.terms(query)[:12]))
        elif args.query:
            query = args.query
        else:
            raise KitError("give a query, or --bundle ID")
        _show_hits(retrieval_mod.search(args.index, query, k))
        return 0
    print("usage: ft index build|search ...", file=sys.stderr)
    return 2


def cmd_tools(args):
    helpers = TASK_DIR / _task_cfg("tools")["file"]
    if args.tools_command == "list":
        for name, fn in tools_mod.load_tools(helpers).items():
            print(f"{name}  {(fn.__doc__ or '').strip().splitlines()[0] if fn.__doc__ else ''}")
        return 0
    if args.tools_command == "run":
        path = Path(args.file) if args.file else helpers
        problems = tools_mod.source_problems(path)
        if problems:
            for problem in problems:
                print(problem)
            print(f"{path} breaks the read-only rule")
            return 1
        seed, _ = _bundle_roots()
        items = tools_mod.snapshot(bundle_mod.find_bundle(args.bundle, seed))
        print(tools_mod.run(tools_mod.load_tools(path), [args.name], items)[args.name])
        return 0
    print("usage: ft tools list|run ...", file=sys.stderr)
    return 2


def _load_estimate_impl(path):
    path = Path(path)
    if not path.is_file():
        raise KitError(f"--impl file not found: {path}")
    spec = importlib.util.spec_from_file_location("ft_impl_memory", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    if not callable(getattr(module, "estimate_gb", None)):
        raise KitError(f"{path} has no function named estimate_gb")
    return module.estimate_gb


def _need_gpu(backend, what):
    if not backend.available():
        raise KitError(f"{what} needs a CUDA GPU and PyTorch, and this machine has none. Run it in a GPU session (module 11 lab, part B), "
                       f"or use the supplied session file {gpu_mod.SUPPLIED_FILE}")


def _need_cuda(backend, what):
    if not backend.available():
        raise KitError(f"{what} needs a GPU, and there is no CUDA GPU here (or PyTorch is not installed). "
                       "Run it in the GPU session of the module 12 lab (part B), or use the supplied results: bash m12/supplied/use.sh")


def _session_path(module):
    pins_mod.module_number(module)
    return Path(module) / "work" / "report" / "gpu-session.json"


def _gpu_estimate(args, pins):
    if args.measured:
        backend = gpu_mod.get_backend()
        _need_gpu(backend, "--measured")
        model = pins["models"][args.model] if args.model in pins["models"] else gpu_mod._model(pins, args.model)
        handle = backend.load(model["repo"], model["revision"], "nf4", pins.get("gpu", {}).get("quantisation"))
        counts = backend.part_counts(handle)
        rows = [("embedding modules", counts["embedding"]), ("4-bit linear layers (original weights)", counts["quantised_linear"]),
                ("everything else", counts["other"])]
        total = sum(n for _, n in rows)
        if args.json:
            print(json.dumps({"parts": dict(rows), "total": total}, indent=2))
            return 0
        for name, n in rows:
            print(f"{name:<40} {n:>15,}")
        print(f"{'total':<40} {total:>15,}")
        return 0
    if args.parts:
        if args.json:
            print(json.dumps({"parts": gpu_mod.parts_from_pins(pins, args.model)}, indent=2))
        else:
            print("\n".join(gpu_mod.parts_table(pins, args.model)))
        if not args.precision:
            return 0
    if not args.precision:
        raise KitError("give --parts, --precision, or --measured")
    parts, bits = gpu_mod.parts_from_pins(pins, args.model), gpu_mod.bits_from_pins(pins)
    if args.impl:
        fn = _load_estimate_impl(args.impl)
        try:
            value = fn(parts, args.precision)
        except Exception as exc:
            raise KitError(f"estimate_gb() in {args.impl} raised {type(exc).__name__}: {exc}") from None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise KitError(f"estimate_gb() in {args.impl} must return a number, not {type(value).__name__}")
        label = f"estimate_gb in {args.impl}"
    else:
        value, label = gpu_mod.estimate_gb(parts, args.precision, bits), "the kit's reference estimate_gb"
    doc = {"schema": "gpu-estimate/1", "model": args.model, "precision": args.precision,
           "estimated_gb": round(value, 3), "impl": str(args.impl) if args.impl else None}
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        print(f"{args.model} at {args.precision}: {value:.2f} GB for the weights ({label})")
        if args.out:
            print(f"wrote {args.out}")
    return 0


def _gpu_check(args, pins):
    lock = gpu_mod.read_lock(labs_root() / pins["gpu"]["lock"])
    report = gpu_mod.check(gpu_mod.get_backend(), lock)
    if args.json:
        print(json.dumps(report, indent=2))
        return report["code"]
    if report["code"] == 2:
        print("no CUDA GPU found, or PyTorch is not installed.")
        print(f"A GPU session is needed for this command. Without one, use the supplied file {gpu_mod.SUPPLIED_FILE}.")
        return 2
    dev, mem = report["device"], report["memory"]
    print(f"GPU: {dev['name']}, {dev['memory_gb']} GB total")
    print(f"memory in use on the card: {mem['card_used_mib']} MiB")
    print(f"python {report['python']}")
    for p in report["packages"]:
        mark = "ok" if p["ok"] else "DIFFERS"
        print(f"{p['name']:<16} installed {p['installed'] or 'missing':<12} locked {p['locked']:<12} {mark}")
    if report["code"] == 1:
        print("installed versions differ from gpu/requirements.lock: " + ", ".join(p["name"] for p in report["packages"] if not p["ok"]))
    return report["code"]


def _gpu_load_table(entry):
    print(f"{'':<22}{'before':>10}{'after':>10}")
    for label, key, unit in (("allocated (GB)", "allocated_gb", ""), ("reserved (GB)", "reserved_gb", ""), ("card used (MiB)", "card_used_mib", "")):
        print(f"{label:<22}{entry['before'][key]!s:>10}{entry['after'][key]!s:>10}")
    print(f"peak allocated (GB) {entry['peak_allocated_gb']}, model footprint (GB) {entry['footprint_gb']}, load time {entry['load_s']} s")


def _gpu_load(args, pins):
    backend = gpu_mod.get_backend()
    _need_gpu(backend, "loading the model")
    path = _session_path(args.module)
    handle, entry = gpu_mod.load_model(backend, pins, args.model, args.precision)
    gpu_mod.append_load(path, backend, pins, args.model, args.module, entry)
    print(f"loaded {args.model} at {args.precision}")
    _gpu_load_table(entry)
    print(f"recorded in {path}")
    return 0


def _gpu_ask(args, pins):
    backend = gpu_mod.get_backend()
    _need_gpu(backend, "asking the model")
    path = _session_path(args.module)
    folder = bundle_mod.find_bundle(args.bundle, labs_root() / "shared" / "bundles" / "seed")
    system_text = (TASK_DIR / "prompts" / "engineered-v1.md").read_text(encoding="utf-8").strip()
    messages = predict_mod.build_messages(folder, system_text)
    handle, _ = gpu_mod.load_model(backend, pins, args.model, args.precision)
    run_pins = pins
    if args.max_new_tokens:
        run_pins = {**pins, "decoding": {**pins["decoding"], "max_new_tokens": args.max_new_tokens}}
    out = gpu_mod.generate(backend, handle, messages, run_pins, args.model)
    print("prompt, last 3 lines:")
    for line in out.get("prompt_tail", []):
        print(f"  {line}")
    print("answer:")
    print(out["text"])
    print(f"tokens in {out['tokens_in']}, tokens out {out['tokens_out']}, {out['seconds']} s, {out['tokens_per_s']} tokens per second")
    gpu_mod.append_answer(path, backend, pins, args.model, args.module, {
        "precision": args.precision, "bundle_id": args.bundle, "tokens_in": out["tokens_in"], "tokens_out": out["tokens_out"],
        "seconds": out["seconds"], "tokens_per_s": out["tokens_per_s"], "text": out["text"]})
    print(f"recorded in {path}")
    return 0


def _gpu_compare(args, pins):
    estimate, session = gpu_mod.read_json(args.estimate), gpu_mod.read_json(args.session)
    if not isinstance(estimate, dict) or "estimated_gb" not in estimate or "precision" not in estimate:
        raise KitError(f"{args.estimate} is not a gpu-estimate/1 file")
    if not isinstance(session, dict) or not isinstance(session.get("loads"), list):
        raise KitError(f"{args.session} is not a gpu-session/1 file")
    rows, code = gpu_mod.compare(estimate, session, pins, estimate.get("model", "base"))
    if args.json:
        print(json.dumps({"rows": rows, "within_percent": gpu_mod.TOLERANCE_PERCENT, "code": code}, indent=2))
        return code
    print(f"{'precision':<10}{'estimated GB':>14}{'measured GB':>14}{'difference':>12}  source")
    for r in rows:
        print(f"{r['precision']:<10}{r['estimated_gb']:>14}{r['measured_gb']:>14}{r['difference_percent']:>11}%  {r['source']}")
    first = rows[0]
    verdict = "within" if code == 0 else "outside"
    print(f"{first['precision']}: {verdict} {gpu_mod.TOLERANCE_PERCENT:.0f} percent of the measurement")
    return code


def cmd_gpu(args):
    handlers = {"estimate": _gpu_estimate, "check": _gpu_check, "load": _gpu_load, "ask": _gpu_ask, "compare": _gpu_compare}
    if args.gpu_command not in handlers:
        print("usage: ft gpu estimate|check|load|ask|compare ...", file=sys.stderr)
        return 2
    return handlers[args.gpu_command](args, pins_mod.load_pins())


def _load_count_impl(path):
    path = Path(path)
    if not path.is_file():
        raise KitError(f"--impl file not found: {path}")
    spec = importlib.util.spec_from_file_location("ft_impl_lora", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise KitError(f"{path} could not be loaded: {type(exc).__name__}: {exc}") from None
    if not callable(getattr(module, "trainable_weights", None)):
        raise KitError(f"{path} has no function named trainable_weights")
    return module.trainable_weights


def _bundle_answer_reader(extra):
    seed, _ = _bundle_roots()
    extra = [*extra, labs_root() / "m12" / "supplied" / "bundles"]

    def read(bundle_id):
        try:
            folder = bundle_mod.find_bundle(bundle_id, seed, extra)
            return json.loads((folder / "reference" / "answer.json").read_text(encoding="utf-8")).get("answer")
        except (KitError, OSError, json.JSONDecodeError):
            return None
    return read


def cmd_train(args):
    if args.train_command == "report":
        doc = train_mod.build_report(args.work, _bundle_answer_reader([]))
        path = Path(args.work) / "report" / "first-adapter.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print("\n".join(train_mod.report_lines(doc)))
        print(f"wrote {path}")
        return 0
    if args.train_command == "curve":
        print("\n".join(trainread_mod.curve_report(args.logs)))
        return 0
    if args.train_command == "diff":
        expect = None if args.expect is None else [e.strip() for e in args.expect.split(",")]
        lines, code = analysis_mod.diff_lines(analysis_mod.read_train_config(args.config_a), analysis_mod.read_train_config(args.config_b), expect)
        print("\n".join(lines))
        return code
    if args.train_command == "checkpoints":
        for table in trainread_mod.checkpoint_tables(args.work):
            if args.manifest:
                print("\n".join(trainread_mod.manifest_lines(table)))
            print("\n".join(trainread_mod.table_lines(table)))
        return 0
    if not args.config:
        raise KitError("say what to train: uv run ft train --config FILE (add --plan, --dry-run or --show-labels to look first), or ft train report --work DIR")
    cfg = train_mod.read_config(args.config)
    pins = pins_mod.load_pins()
    if args.plan:
        count_fn = _load_count_impl(args.impl) if args.impl else train_mod.trainable_weights
        print("\n".join(train_mod.plan_lines(cfg, pins, count_fn, r=args.rank)))
        return 0
    backend = gpu_mod.get_backend()
    if args.show_labels:
        train_mod.show_labels(backend, cfg, pins, args.show_labels)
        return 0
    _need_cuda(backend, "training" if not args.dry_run else "the dry run")
    if args.dry_run:
        return train_mod.dry_run(backend, cfg, pins)
    try:
        train_mod.run_training(backend, cfg, pins, resume=args.resume)
    except train_mod.TrainFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_adapter_prompts(args):
    from datetime import datetime, timezone
    backend = gpu_mod.get_backend()
    _need_cuda(backend, "answering prompts with an adapter")
    doc, path = adapterprompts_mod.run(backend, pins_mod.load_pins(), args.adapter, args.prompts, args.out, datetime.now(timezone.utc))
    print("\n".join(adapterprompts_mod.lines(doc, path)))
    return 0


def cmd_adapter(args):
    if args.adapter_command == "prompts":
        return cmd_adapter_prompts(args)
    if args.adapter_command != "check":
        print("usage: ft adapter check|prompts ...", file=sys.stderr)
        return 2
    backend = gpu_mod.get_backend()
    _need_cuda(backend, "checking an adapter")
    pins = pins_mod.load_pins()
    seed, _ = _bundle_roots()
    folder = bundle_mod.find_bundle(args.bundle, seed, args.bundles or [])
    train_mod.adapter_sha256(args.adapter)
    system_text = (TASK_DIR / "prompts" / "contract-v1.md").read_text(encoding="utf-8").strip()
    messages = predict_mod.build_messages(folder, system_text)
    schema, rules = contract_mod.load_schema(TASK_DIR.name), contract_mod.load_rules(TASK_DIR.name)
    ids = contract_mod.bundle_evidence_ids(folder)

    def judge(text):
        answer, _ = predict_mod._judge(text, ids, lambda a, i: contract_mod.validate_answer(a, i, schema=schema, rules=rules))
        shown = answer if answer is not None else _loose_json(text)
        return {"verdict": shown.get("verdict") if shown else None, "cause_code": shown.get("cause_code") if shown else None,
                "valid": answer is not None}

    doc = train_mod.adapter_check(backend, pins, args.adapter, folder.name, messages, judge)
    path = Path(args.out) / "report" / "adapter-check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print("\n".join(train_mod.adapter_check_lines(doc)))
    print(f"wrote {path}")
    return 0 if doc["off_equals_base"] else 1


def _loose_json(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


COMMANDS = {"train": cmd_train, "adapter": cmd_adapter, "gpu": cmd_gpu, "index": cmd_index, "tools": cmd_tools, "predict": cmd_predict, "prompt": cmd_prompt, "report": cmd_report, "data": cmd_data, "eval": cmd_eval, "test": cmd_test, "criteria": cmd_criteria, "bundle": cmd_bundle, "contract": cmd_contract, "pins": cmd_pins, "serve": cmd_serve, "ask": cmd_ask, "tokens": cmd_tokens, "template": cmd_template, "check": cmd_check}


def main(argv=None):
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits 2 on bad arguments, 0 for --help
        return exc.code if isinstance(exc.code, int) else 2
    if not args.command:
        parser.print_usage(sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](args)
    except KitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

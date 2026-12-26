"""Tests of the scripts in benchmarks/ and examples/. No dataset is downloaded."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_judge import (
    CategoryDefinition,
    Judge,
    JudgeProvider,
    Placeholder,
    ProviderResult,
)

ROOT = Path(__file__).parent.parent
BENCHMARKS = ROOT / "benchmarks" / "run_benchmarks.py"
EXAMPLES = ROOT / "examples"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("number", [1, 2, 10, 20, 25, 40, 50, 60, 99, 100, 200])
def test_validation_cases_are_balanced(number):
    script = load(EXAMPLES / "reproduce_validation.py")
    cases = script.generate_synthetic_test_cases(number)
    assert len(cases) == number
    assert sum(case["expected"] for case in cases) == number // 2
    assert len({case["id"] for case in cases}) == number


class FakeDataset:
    """Three rows with the columns of mteb/summeval, which has a list of summaries for
    each article, EdinburghNLP/xsum and abisee/cnn_dailymail."""

    rows = [
        {
            "text": f"Article {i}.",
            "human_summaries": [f"Human {i} a.", f"Human {i} b."],
            "machine_summaries": [f"System {s} on article {i}." for s in range(2)],
            "document": f"Document {i}.",
            "summary": f"Summary {i}.",
            "article": f"Article {i}.",
            "highlights": f"Highlights {i}.",
        }
        for i in range(3)
    ]

    def __len__(self):
        return len(self.rows)

    def select(self, indices):
        chosen = FakeDataset()
        chosen.rows = [self.rows[i] for i in indices]
        return chosen

    def __getitem__(self, column):
        return [row[column] for row in self.rows]


def load_dataset(name, *args, split):
    """Refuse a name without a namespace, as Hugging Face does."""
    if name.count("/") != 1:
        raise ValueError(f"Repository id must be 'namespace/name', got '{name}'")
    return FakeDataset()


@pytest.fixture
def packages(monkeypatch):
    """Stand-ins for the packages that the scripts need and the tests do not install."""

    def score_multi(references, summary):
        assert all(isinstance(text, str) for text in [*references, summary])
        return {
            name: SimpleNamespace(fmeasure=0.5)
            for name in ("rouge1", "rouge2", "rougeL")
        }

    packages = {
        name: MagicMock()
        for name in (
            "datasets",
            "nltk",
            "nltk.translate",
            "nltk.translate.bleu_score",
            "pandas",
            "rouge_score",
            "scipy",
        )
    }
    packages["datasets"].load_dataset.side_effect = load_dataset
    packages["nltk.translate.bleu_score"].sentence_bleu.return_value = 0.5
    scorer = packages["rouge_score"].rouge_scorer.RougeScorer.return_value
    scorer.score_multi.side_effect = score_multi
    packages["pandas"].DataFrame.side_effect = list
    for name, package in packages.items():
        monkeypatch.setitem(sys.modules, name, package)
    return packages


def run_benchmarks(options, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    command = f"run {options} --provider mock --output out.json"
    monkeypatch.setattr(sys, "argv", command.split())
    load(BENCHMARKS).main()
    return json.loads(Path("out.json").read_text())


def test_summeval_benchmark(packages, monkeypatch, tmp_path):
    results = run_benchmarks("--dataset summeval --samples 3", monkeypatch, tmp_path)

    assert results["summeval"]["num_samples"] == 3
    # One summary for each article, from the next system each time
    scorer = packages["rouge_score"].rouge_scorer.RougeScorer.return_value
    assert [call.args for call in scorer.score_multi.call_args_list] == [
        (["Human 0 a.", "Human 0 b."], "System 0 on article 0."),
        (["Human 1 a.", "Human 1 b."], "System 1 on article 1."),
        (["Human 2 a.", "Human 2 b."], "System 0 on article 2."),
    ]


@pytest.mark.parametrize("name", ["cnn_dailymail", "xsum"])
async def test_summarization_example(name, packages, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    packages["pandas"].DataFrame.side_effect = None
    script = load(EXAMPLES / "evaluate_summarization.py")
    script.Judge = lambda **settings: Judge(provider=LowScores())
    script.analyze_results = MagicMock()
    result = await script.evaluate_model_outputs("model", name, num_samples=2)
    assert result["dataset"] == name
    [rows] = packages["pandas"].DataFrame.call_args.args
    assert len(rows) == 2


def test_cnn_dailymail_benchmark(packages, monkeypatch, tmp_path):
    results = run_benchmarks("--dataset cnn_dailymail --samples 2", monkeypatch, tmp_path)
    assert results["cnn_dailymail"]["num_samples"] == 2


@pytest.mark.parametrize("options", ["--all --samples 2", "--samples 2"])
def test_all_benchmarks(options, packages, monkeypatch, tmp_path):
    results = run_benchmarks(options, monkeypatch, tmp_path)["benchmarks"]
    assert set(results) == {"summeval", "xsum", "qags"}
    assert [result["num_samples"] for result in results.values()] == [2, 2, 2]


class LowScores(JudgeProvider):
    """Scores every property 0.05."""

    def __init__(self):
        super().__init__("low-scores")

    async def evaluate(self, content, category, examples=None):
        scores = {prop.name: 0.05 for prop in category.characteristic_properties}
        return ProviderResult(False, 0.9, scores, "", "", self.model)

    async def batch_evaluate(self, contents, category):
        raise NotImplementedError


async def test_scripts_report_the_scores_of_the_model(packages, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    judge = Judge(provider=LowScores())
    runner = load(BENCHMARKS).BenchmarkRunner(judge)
    category = runner.create_evaluation_category("summeval")
    sample = await runner.evaluate_sample("Source.", "Summary.", ["Human."], category)
    assert set(sample["llm_judge"]["property_scores"].values()) == {0.05}

    script = load(EXAMPLES / "evaluate_summarization.py")
    [row] = await script.evaluate_summary_batch(judge, ["Article."], ["Summary."])
    names = ("factual_accuracy", "coherence", "coverage")
    assert [row[name] for name in names] == [0.05] * 3


def shipped_categories():
    """Every category that the scripts and the validation guide define."""
    benchmarks = load(BENCHMARKS).BenchmarkRunner
    for name in ("summeval", "qags", "samsum"):
        yield benchmarks.create_evaluation_category(None, name)
    study = load(EXAMPLES / "nlg_validation_study.py")
    yield from study.NLGBenchmark(Judge(provider="mock")).categories.values()
    evaluator = load(EXAMPLES / "evaluate_summarization.py").SummarizationEvaluator
    yield evaluator.create_summary_quality_category()
    yield evaluator.create_hallucination_detection_category()
    yield load(EXAMPLES / "reproduce_validation.py").create_evaluation_category()
    guide = (ROOT / "validation" / "REPRODUCE_VALIDATION.md").read_text("utf-8")
    [snippet] = [
        block.split("```")[0]
        for block in guide.split("```python\n")[1:]
        if "CategoryDefinition(" in block.split("```")[0]
    ]
    names = {}
    exec(snippet, names)
    yield names["good_summary_category"]


def test_shipped_categories_measure_a_property_or_leave_it_to_the_model(packages):
    texts = ["", "However, it dont work. " * 99]
    categories = list(shipped_categories())
    assert all(isinstance(category, CategoryDefinition) for category in categories)
    for category in categories:
        for prop in category.characteristic_properties:
            # A function that gives every text the same value measures nothing
            first, second = [prop.measure(text) for text in texts]
            assert first != second or isinstance(
                prop.measurement_function, Placeholder
            ), f"{category.name}: {prop.name}"


@pytest.mark.parametrize("missing", ["datasets", "rouge_score", "nltk", "scipy"])
def test_benchmark_stops_without_its_packages(missing, tmp_path):
    code = (
        "import runpy, sys\n"
        "from unittest.mock import MagicMock\n"
        "for name in ('datasets', 'rouge_score', 'nltk', 'nltk.translate',\n"
        "             'nltk.translate.bleu_score', 'scipy'):\n"
        "    sys.modules[name] = MagicMock()\n"
        "missing = sys.argv.pop(1)\n"
        "for name in list(sys.modules):\n"
        "    if name.split('.')[0] == missing:\n"
        "        sys.modules[name] = None  # As if it were not installed\n"
        "runpy.run_path(sys.argv.pop(1), run_name='__main__')\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, missing, str(BENCHMARKS), "--provider", "mock"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert run.returncode == 1
    assert "pip install datasets rouge-score nltk scipy" in run.stderr
    assert "Traceback" not in run.stderr
    assert run.stdout == ""

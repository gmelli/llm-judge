# Changelog

All notable changes to the LLM-as-Judge library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- API reference, usage guide and development guide
- `EvaluationError`, with the `provider` and `model` that failed
- `weights` for `Judge`, with `ConsensusMode.WEIGHTED`. `ConsensusJudge` accepts a `cost_tracker`
- `Placeholder`, a measurement function that marks a property only the model can judge
- `model_score` in each property score
- `timeout` for the Gemini provider, 600 seconds by default and at least 10
- `close()` for `Judge` and the providers

### Changed
- **Breaking:** `evaluate()` and `batch_evaluate()` raise `EvaluationError` when a provider fails, refuses, stops early, or sends a reply that is not the requested JSON. They used to return a verdict, usually "no match" with confidence 0.0. The confidence and every property score must be a number from 0 to 1
- **Breaking:** A missing provider package raises `ImportError` and a missing API key raises `ValueError`. For OpenAI and Claude, both used to be returned as "no match". Without the Gemini package, the mock provider judged instead
- **Breaking:** `Judge(providers=...)`, an empty list, a provider class and other unusable values raise `TypeError`. The mock provider used to judge instead. Pass a name, a provider instance or a list of instances
- **Breaking:** The default models are now `gpt-6-luna`, `claude-opus-5-6` and `gemini-3.5-flash-lite`
- **Breaking:** `temperature` defaults to `None`, which uses the model's own default, instead of 0.1. Current OpenAI models reject any other value. Claude no longer accepts a temperature, so it is ignored with a warning
- **Breaking:** Python 3.8 is no longer supported. The `providers` extra needs `openai` 1.55.3 up to 3.x, `anthropic` 0.40.0 up to 2.x, and `google-genai` 1.39.0 up to 3.x
- **Breaking:** Google support now uses `google-genai` instead of `google-generativeai`, which Google no longer supports. Each provider has its own client and key; the old package had one key for the whole program. `GeminiProvider.client` is now a `google.genai.Client`. The default model completed one live evaluation with the new package on 2026-12-26
- **Breaking:** `failed_properties` and `passed_properties` compare the local measurement with the property's threshold. They used to ignore both when the model gave a score, and pass everything above 0.5. The model's score now decides only for a property that has no measurement. If a measurement function returns a constant because only the model can judge the property, use `Placeholder`. Otherwise the property always passes, or always fails
- **Breaking:** The `raw_score` of a property no longer holds the model's score. Read `model_score`. For several providers, `value` no longer holds their average score, and `property_scores` has the properties of the category only. `metadata["provider_scores"]` has the averages under the names that the models used
- **Breaking:** The keys of `Judge.cache` are tuples, no longer strings. They hold the code of the measurement functions, so a cache with results for a category with such functions cannot be pickled, and neither can its judge. After `clear_cache()` and `close()`, the judge can be pickled
- **Breaking:** `Judge` raises `TypeError` for settings next to provider instances, such as `temperature` or a misspelt name. They had no effect
- **Breaking:** The weights of a `ConsensusJudge` must be above 0
- `thinking_budget` is sent to every Gemini model when you set it. For models other than 2.0 and 2.5 it was ignored
- A batch of OpenAI, Claude or Gemini evaluations runs up to `max_concurrent` requests at the same time. A Gemini provider runs at most 100. The requests used to run one after another, and held up every other asyncio task. Calls of `evaluate()` that you start together, for example with `asyncio.gather`, are now all open at the same time too. Use `batch_evaluate()` to limit them
- A consensus evaluation asks its providers at the same time. If one fails, it raises after the others have finished
- `Judge()` without a provider still uses the mock provider, and now warns
- When an evaluation fails, `batch_evaluate()` finishes the others before it raises
- An unknown model logs a warning, because its cost is a guess of 10 USD per million tokens, in and out

### Fixed
- Evaluations with the default OpenAI, Claude and Gemini models, which all failed because those models had been shut down
- Wrong cached verdicts: texts with the same first 100 characters shared one result, and so did categories with the same name
- `CategoryRegistry.load()`, which failed on every file written by `save_to_yaml()`
- `ConsensusMode.STRICT`, which reported a match below 75% agreement
- A property threshold of `False`, which every value met
- Claude evaluations with `anthropic` 1.0 and later, and Claude replies that begin with a thinking block
- Costs of OpenAI, Claude and consensus evaluations, which were missing from the cost summary. Prices are those of December 2026
- Token counts of Gemini evaluations, which were guessed from the length of the text. They now come from the reply and include the thinking
- `evaluation_cost` of a consensus result, which was always 0
- Cost recommendations, which named models that have been shut down. The savings now come from the price table. The advice to batch evaluations is gone, because batches cost the same
- `get_cache_stats()`, which always reported 0 hits and 0 misses
- `examples/reproduce_validation.py`, which reported results from the mock provider when the chosen provider could not be created
- `examples/reproduce_validation.py --num-samples 100`, which generated 111 cases, 62 of them bad. Now it generates 100, half of them good
- `examples/evaluate_summarization.py`, which failed on every run, and `benchmarks/run_benchmarks.py`, which sent a Gemini model name to every provider unless `--model` was given
- `benchmarks/run_benchmarks.py --all`, which failed on `summeval` and `xsum`. It no longer includes `reddit_tifu`, which current versions of `datasets` cannot load
- `benchmarks/run_benchmarks.py --dataset cnn_dailymail` and `examples/evaluate_summarization.py`, which asked Hugging Face for a dataset name that it no longer accepts
- `benchmarks/run_benchmarks.py`, which used invented ROUGE and BLEU scores, or invented texts, when a package was missing. Now it stops and names the packages

### Validated
- 82% accuracy on 100 synthetic test cases, against 58% for a word-overlap baseline. No bad summary was accepted, and 36% of the good ones were rejected
- This was measured on Gemini 1.5 Flash, which has since been shut down. The current default models have not been validated. The OpenAI and Gemini defaults each completed one live evaluation on 2026-12-26, Gemini with `google-genai`. Claude has been tested only against a local stand-in for its API
- In that live check, Gemini's reply carried no score for either property. With Gemini, a property that only the model can judge (`Placeholder`) may be decided by its constant

## [0.1.0] - 2024-12-14

### Added
- Initial release of LLM-as-Judge library
- Core category system with formal properties
- Three LLM providers: OpenAI, Anthropic, Google Gemini
- Mock provider for testing
- Consensus mechanisms for multi-provider evaluation
- Category registry with built-in categories
- Content comparison functionality
- Batch evaluation support
- Result caching system
- Comprehensive test suite
- GitHub Actions CI/CD pipeline
- Pre-commit hooks configuration
- Jupyter notebook demo with 10 examples
- Contributing guidelines

### Categories
- Academic Writing
- Technical Documentation
- Safe Content
- Custom category support

### Providers
- OpenAI (GPT-4, GPT-3.5)
- Anthropic (Claude 3 Opus, Sonnet, Haiku)
- Google (Gemini 1.5 Pro, Flash)
- Mock provider for testing

### Features
- Property-based evaluation with custom measurement functions
- Example-based learning with positive/negative examples
- Before/after content comparison
- Multi-provider consensus (unanimous, majority, weighted, strict)
- Async/await support for concurrent operations
- Type hints throughout
- Comprehensive error handling
- Result caching for performance

### Documentation
- README with installation and usage
- API reference documentation
- Contributing guidelines
- MIT License
- Example notebooks

[0.1.0]: https://github.com/gmelli/llm-judge/releases/tag/v0.1.0
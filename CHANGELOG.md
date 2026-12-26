# Changelog

All notable changes to the LLM-as-Judge library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- API reference, usage guide and development guide
- `EvaluationError`, with the `provider` and `model` that failed

### Changed
- **Breaking:** `evaluate()` and `batch_evaluate()` raise `EvaluationError` when a provider fails, refuses, stops early, or sends a reply that is not the requested JSON. They used to return a verdict, usually "no match" with confidence 0.0. The confidence and every property score must be a number from 0 to 1
- **Breaking:** A missing provider package raises `ImportError` and a missing API key raises `ValueError`. For OpenAI and Claude, both used to be returned as "no match". Without the Gemini package, the mock provider judged instead
- **Breaking:** `Judge(providers=...)`, an empty list, a provider class and other unusable values raise `TypeError`. The mock provider used to judge instead. Pass a name, a provider instance or a list of instances
- **Breaking:** The default models are now `gpt-6-luna`, `claude-opus-5-6` and `gemini-3.5-flash-lite`
- **Breaking:** `temperature` defaults to `None`, which uses the model's own default, instead of 0.1. Current OpenAI models reject any other value. Claude no longer accepts a temperature, so it is ignored with a warning
- **Breaking:** Python 3.8 is no longer supported. The `providers` extra needs `openai` 1.55.3 up to 3.x, `anthropic` 0.40.0 up to 2.x, and `google-generativeai` 0.5.4 or later
- `Judge()` without a provider still uses the mock provider, and now warns
- When an evaluation fails, `batch_evaluate()` finishes the others before it raises
- An unknown OpenAI or Claude model logs a warning, because its cost is a guess

### Fixed
- Evaluations with the default OpenAI, Claude and Gemini models, which all failed because those models had been shut down
- Wrong cached verdicts: texts with the same first 100 characters shared one result
- `ConsensusMode.STRICT`, which reported a match below 75% agreement
- A property threshold of `False`, which every value met
- Claude evaluations with `anthropic` 1.0 and later, and Claude replies that begin with a thinking block
- Costs of OpenAI and Claude evaluations, which were missing from the cost summary. Prices are those of December 2026
- `evaluation_cost` of a consensus result, which was always 0. The cost summary still leaves consensus runs out
- Cost recommendations, which named models that have been shut down. The savings now come from the price table
- `get_cache_stats()`, which always reported 0 hits and 0 misses
- `examples/reproduce_validation.py`, which reported results from the mock provider when the chosen provider could not be created
- `examples/evaluate_summarization.py`, which failed on every run, and `benchmarks/run_benchmarks.py`, which sent a Gemini model name to every provider unless `--model` was given

### Validated
- 82% accuracy on 100 synthetic test cases, against 58% for a word-overlap baseline. No bad summary was accepted, and 36% of the good ones were rejected
- This was measured on Gemini 1.5 Flash, which has since been shut down. The current default models have not been validated. The OpenAI and Gemini defaults each completed one live evaluation on 2026-12-25; Claude has been tested only against a local stand-in for its API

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
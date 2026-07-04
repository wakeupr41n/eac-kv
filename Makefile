# EAC: Edit-Aligned Capacity Curves — Makefile
# =============================================
# Usage:
#   make install        Install the eac package in development mode
#   make test           Run the full test suite
#   make scan           Run EAC calibration scan (C4, Qwen3-8B, default settings)
#   make policy         Build EAC policy from scan output
#   make pre-eac        Run pre-EAC validation experiments (quick mode)
#   make figures        Generate all paper figures
#   make paper          Build the paper PDF (requires LaTeX)
#   make full           Full reproduction pipeline (GPU required, 6–8h)

PYTHON := python

# ── Installation ──────────────────────────────────────────────
.PHONY: install install-dev

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

# ── Testing ───────────────────────────────────────────────────
.PHONY: test lint

test:
	pytest tests/ -v

lint:
	ruff check src/ experiments/ tests/ scripts/

# ── Core EAC Pipeline ────────────────────────────────────────
.PHONY: scan policy

scan:
	$(PYTHON) -m eac.scan \
		--model qwen8b --text-file mistral_c4_40.txt \
		--max-examples 16 --max-length 512 \
		--output results/scan.json

policy:
	$(PYTHON) -m eac.policy \
		--scan results/scan.json \
		--budget 0.4 --edit-family head-drop \
		--output results/policy.json

# ── Pre-EAC Experiments ──────────────────────────────────────
.PHONY: pre-eac

pre-eac:
	bash scripts/run_redesign.sh --quick

# ── Extended Benchmarks ──────────────────────────────────────
.PHONY: longbench kvsculpt

longbench:
	bash experiments/scripts/run_longbench_extended.sh

kvsculpt:
	bash experiments/scripts/run_kvsculpt_compare.sh

# ── Full Reproduction (GPU required) ─────────────────────────
.PHONY: full

full:
	bash experiments/scripts/deploy_all.sh

# ── Analysis ──────────────────────────────────────────────────
.PHONY: analyze

analyze:
	$(PYTHON) -m experiments.analysis.eac_runs
	$(PYTHON) -m experiments.analysis.headwise

# ── Figures & Paper ──────────────────────────────────────────
.PHONY: figures paper clean

figures:
	bash scripts/generate_figures.sh

paper:
	cd paper && bash build.sh
	cd paper && bash build.sh arxiv

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/

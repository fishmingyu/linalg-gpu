UV_CACHE_DIR := $(CURDIR)/.uv-cache
export UV_CACHE_DIR

.PHONY: setup check smoke benchmark results-check math-demo serve qr-smoke eigh-smoke cholesky-smoke

setup:
	python3 scripts/bootstrap.py

check:
	python3 scripts/verify_layout.py --system
	python3 scripts/validate_results.py
	python3 -m json.tool demo/trace-schema.json >/dev/null
	python3 -m json.tool results/gb200/manifest.json >/dev/null
	python3 -m py_compile scripts/*.py demo/math/recap.py cholesky/eval.py cholesky/run_official.py cholesky/task.py
	@if command -v node >/dev/null 2>&1; then \
		for file in demo/*.js; do node --check "$$file" || exit 1; done; \
	else echo "SKIP: node unavailable; browser JavaScript syntax not checked"; fi

smoke:
	python3 scripts/reproduce.py smoke

benchmark:
	python3 scripts/reproduce.py public
	python3 scripts/validate_results.py .build/reproduction

results-check:
	python3 scripts/validate_results.py

math-demo:
	qr/.venv/bin/python demo/math/recap.py --operation all

serve:
	python3 -m http.server 8000 --directory .

qr-smoke:
	python3 scripts/reproduce.py smoke --algorithm qr

eigh-smoke:
	python3 scripts/reproduce.py smoke --algorithm eigh

cholesky-smoke:
	python3 scripts/reproduce.py smoke --algorithm cholesky

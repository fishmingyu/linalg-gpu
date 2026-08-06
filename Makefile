UV_CACHE_DIR := $(CURDIR)/.uv-cache
export UV_CACHE_DIR

.PHONY: check demo serve qr-smoke qr-public-benchmark eigh-assembly eigh-smoke eigh-public-benchmark cholesky-smoke

check:
	python3 scripts/verify_layout.py --system

demo:
	python3 -m pip install -r demos/requirements.txt
	python3 demos/recap.py --operation all

serve:
	python3 -m http.server 8000 --directory visualizer

qr-smoke:
	cd qr && uv run python benchmark.py --mode test --case 20,32,1,dense,43214

qr-public-benchmark:
	mkdir -p .build
	cd qr && uv run python benchmark.py --mode benchmark --max-repeats 20 --json-out ../.build/qr-public-benchmark.json

eigh-assembly:
	cd eigh && uv run python scripts/build_submission.py --check

eigh-smoke:
	cd eigh && PYTHONPATH=. uv run python benchmarks/bench_eigh.py --suite smoke-tests --mode test --continue-on-error

eigh-public-benchmark:
	mkdir -p .build
	cd eigh && PYTHONPATH=. uv run python benchmarks/bench_eigh.py --suite official-benchmarks --mode benchmark --leaderboard-prewarm --max-repeats 20 --json-out ../.build/eigh-public-benchmark.json --continue-on-error

cholesky-smoke:
	cd cholesky && uv run python smoke.py

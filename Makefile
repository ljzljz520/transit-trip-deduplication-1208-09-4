PYTHON ?= python3

.PHONY: verify test demo bench ad ad-no-perf ad-test query serve clean

verify:
	$(PYTHON) scripts/verify.py

verify-tests:
	$(PYTHON) scripts/verify.py --with-tests

test:
	$(PYTHON) -m unittest discover -s tests -v

demo:
	$(PYTHON) -m roadnet demo

bench:
	$(PYTHON) -m roadnet bench

ad:
	$(PYTHON) -m roadnet ad

ad-no-perf:
	$(PYTHON) -m roadnet ad --no-perf

ad-test:
	$(PYTHON) -m unittest tests.test_ad_model tests.test_ad_recognizer tests.test_ad_ledger tests.test_ad_scenario tests.test_ad_performance tests.test_ad_cli tests.test_ad_web -v

query:
	$(PYTHON) -m roadnet query --train G101 --time 08:00

serve:
	$(PYTHON) -m roadnet serve --host 127.0.0.1 --port 8765

clean:
	rm -rf .roadnet __pycache__ roadnet/__pycache__ tests/__pycache__

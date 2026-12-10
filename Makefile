PYTHON ?= python3

.PHONY: verify test demo bench query serve clean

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

query:
	$(PYTHON) -m roadnet query --train G101 --time 08:00

serve:
	$(PYTHON) -m roadnet serve --host 127.0.0.1 --port 8765

clean:
	rm -rf .roadnet __pycache__ roadnet/__pycache__ tests/__pycache__

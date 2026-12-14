# Needs Docker and GNU make. `make help` lists the targets.

BUGSINPY_COMMIT := 316b95e2353ecda832bad9b42f86fa7c2fcec8ac
IMAGE := bugsinpy:316b95e

WORKERS      ?= 4
EVAL_TIMEOUT ?= 3000
ARGS         ?=

MANIFEST := /data/ast_same_function_manifest_with_code
MOUNTS := -v "$(CURDIR)/src:/app" -v "$(CURDIR)/data:/data" -v "$(CURDIR)/config:/config" \
	-v "$(CURDIR)/results:/results" -v "$(CURDIR)/fixtures:/fixtures" -v "$(CURDIR)/batches:/batches"
ENV := -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1
AS_USER := --user $(shell id -u):$(shell id -g) -e HOME=/tmp

# run as the current user so output files are not owned by root
DOCKER := docker run --rm $(AS_USER) $(ENV) $(MOUNTS) -w /app
RUN := $(DOCKER) $(IMAGE)
# the per-bug conda environments need root
RUN_BUGS := docker run --rm $(MOUNTS) -v "$(CURDIR)/fixtures/envs:/opt/conda/envs" -w /app $(IMAGE)

GEN := python run_generation.py --manifest $(MANIFEST).jsonl --results-root /results --templates context
# $(1) = docker command, $(2) = extra options
define generation
$(1) $(GEN) --models /config/sweep.json $(2)
$(1) $(GEN) --models /config/deepseek-reasoning.json --temperatures 0.0 --request-timeout 3600 $(2)
$(1) $(GEN) --models /config/glm-reasoning.json --temperatures 1.0 --request-timeout 3600 $(2)
endef

EVAL := python run_evaluation.py --results-root /results --fixtures /fixtures/index.json \
	--manifest $(MANIFEST).csv --timeout $(EVAL_TIMEOUT)
BATCH := python make_openai_batch.py --manifest $(MANIFEST).jsonl --fixtures /fixtures/index.json

.PHONY: help image dirs published dataset fixtures generate-dry generate openai-batches openai-ingest \
	evaluate evaluate-rerun aggregate

help:
	@echo "make image           build the Docker images"
	@echo "make published       unpack the study results and build their CSVs"
	@echo "make dataset         extract the bugs from BugsInPy into rebuilt_data/"
	@echo "make fixtures        check out and compile every bug"
	@echo "make generate-dry    count the Nebius requests, send nothing"
	@echo "make generate        generate tests on Nebius (needs NEBIUS_API_KEY)"
	@echo "make openai-batches  write the OpenAI batch files into batches/"
	@echo "make openai-ingest   read batches/*.out.jsonl into results/"
	@echo "make evaluate        run pass rate, coverage and mutation testing"
	@echo "make evaluate-rerun  redo mutation results with untested mutants"
	@echo "make aggregate       build results/database/*.csv"

image:
	docker image inspect $(IMAGE) >/dev/null 2>&1 || \
		docker build -t $(IMAGE) "https://github.com/reproducing-research-projects/BugsInPy.git#$(BUGSINPY_COMMIT)"

dirs:
	@mkdir -p results fixtures/envs batches rebuilt_data

# only the files the CSVs are built from, about 3 GB
published: image
	mkdir -p published
	cat results.tar.xz.part-* | tar -xJf - -C published --wildcards '*/metadata.json' '*/result.json' '*/test_generated.py'
	docker run --rm $(AS_USER) $(ENV) -v "$(CURDIR)/src:/app" -v "$(CURDIR)/data:/data" \
		-v "$(CURDIR)/published:/published" -w /app $(IMAGE) python aggregate.py \
		--results-root /published/results --out-dir /published/database --manifest $(MANIFEST).csv

dataset: image dirs
	docker run --rm $(ENV) -v "$(CURDIR)/src:/app" -v "$(CURDIR)/data:/data:ro" \
		-v "$(CURDIR)/rebuilt_data:/out" -e OUTPUT_DIR=/out -e BUGSINPY_INDEX=/data/bugsinpy-index.csv \
		-w /app $(IMAGE) python dataset_filter.py

fixtures: image dirs
	$(RUN_BUGS) python build_fixtures.py --manifest $(MANIFEST).jsonl --fixtures /fixtures $(ARGS)

generate-dry: image dirs
	$(call generation,$(RUN),--dry-run $(if $(wildcard fixtures/index.json),--fixtures /fixtures/index.json) $(ARGS))

generate: image dirs
	@test -n "$$NEBIUS_API_KEY" || { echo "NEBIUS_API_KEY is not set"; exit 1; }
	$(call generation,$(DOCKER) -e NEBIUS_API_KEY $(IMAGE),--fixtures /fixtures/index.json $(ARGS))

openai-batches: image dirs
	set -e; for m in luna terra; do \
		$(RUN) $(BATCH) --model-id gpt-5.6-$$m --out /batches/$$m.jsonl; \
		$(RUN) $(BATCH) --model-id gpt-5.6-$$m --efforts low medium high xhigh --temperatures 0.0 \
			--max-output-tokens 128000 --out /batches/$$m-reasoning.jsonl; \
	done

openai-ingest: image dirs
	set -e; for f in batches/*.out.jsonl; do \
		n=$$(basename $$f .out.jsonl); \
		case $$n in terra*) d="GPT-5.6 Terra";; *) d="GPT-5.6 Luna";; esac; \
		$(RUN) python ingest_openai_batch.py --input /batches/$$n.jsonl --output /batches/$$n.out.jsonl \
			--results-root /results --display "$$d"; \
	done

evaluate: image dirs
	$(RUN_BUGS) $(EVAL) --workers $(WORKERS) --schedule-weights /data/schedule_weights.json $(ARGS)

evaluate-rerun: image dirs
	$(RUN_BUGS) $(EVAL) --rerun-untested $(ARGS)

aggregate: image dirs
	$(RUN) python aggregate.py --results-root /results --out-dir /results/database \
		--manifest $(MANIFEST).csv

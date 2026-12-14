# Replication package

This package contains the artifacts for the study described in *Think harder, not hotter? Temperature and reasoning effort in LLM unit test generation*.

Six models wrote unit tests for 107 single-function bugs from 12 Python projects in
[BugsInPy](https://github.com/reproducing-research-projects/BugsInPy): GPT-5.6 Luna,
GPT-5.6 Terra, DeepSeek V4 Pro, GLM-5.2, Llama 3.3 70B and Qwen3 235B. The temperature was
varied from 0.0 to 1.0 and, on the first four models, also the reasoning effort. Each
configuration was run five times, which gives 41,730 analysed test files. Every file was
run on the buggy and the fixed version of its bug and measured for bug detection, pass
rate, line and branch coverage and mutation score.

The package includes the selected bugs, the pipeline code, the model settings, and all
requests, answers, generated tests and results of the study.

## Layout

| Path | Content |
|---|---|
| `src/` | pipeline code |
| `config/` | settings of the Nebius models |
| `data/` | selected bugs, audit files, BugsInPy index and reproduction runs |
| `results.tar.xz.part-*` | all results of the study, one archive in eight parts |

Inside the archive:

```
results/llm=<model>[-<effort>]/template=context/<project>/<bug>/t<temperature>/gen<1-5>/
results/database/file_level.csv    one row per test file
results/database/test_level.csv    one row per test
```

Each `gen` folder holds the request, the model's answer, the generated test, its metadata,
and the results and logs of the three evaluation steps (`pass_rate`, `coverage`,
`mutation`). Reasoning runs of GPT and DeepSeek are stored under `t0.0` and those of GLM
under `t1.0`.

The archive also contains the pilots that are not part of the analysis
(`deepseek-v4-flash*`, `glm-5.3-flash-max` and `template=minimal`).

## Re-running

Needs Docker, GNU make, xz and network access. The compiled bugs need about 60 GB of disk.

Rebuild the CSVs from the published results into `published/database/`:

```bash
make published
```

Run the whole pipeline again:

```bash
make dataset          # optional, the result is already in data/
make fixtures         # check out and compile the bugs

export NEBIUS_API_KEY=...
make generate-dry     # sends nothing
make generate         # Llama, Qwen, DeepSeek, GLM

make openai-batches   # GPT: upload each batches/*.jsonl to the OpenAI batch API,
make openai-ingest    # save its output as batches/<name>.out.jsonl

make evaluate         # pass rate, coverage, mutation testing
make evaluate-rerun   # mutation results that have untested mutants
make aggregate        # results/database/{file,test}_level.csv
```

All steps can be restarted and continue where they stopped. `WORKERS=8 make evaluate` sets
the number of bugs evaluated in parallel (about half the CPU cores). `make help` lists all
targets.

To unpack everything, run `cat results.tar.xz.part-* | tar -xJf -` (about 90 GB).


## Third-party material

The data, prompts and results contain source code from BugsInPy and the projects it draws on.

Copyright in these components remains with their respective authors and contributors. Users of this replication package are responsible for complying with the applicable third-party license requirements.

This repository does not alter, replace, or supersede the license terms that apply to any third-party material included herein.

# Credits

Hoardwyrm exists because many people published their code and writing openly. This file credits the data it learns from,
including work under licenses that never asked for credit. Thank you.

## Source code

**[The Stack (deduplicated)](https://huggingface.co/datasets/bigcode/the-stack-dedup)** by the [BigCode project](https://www.bigcode-project.org/),
revision `17cad72c886a`. Kocetkov et al., *The Stack: 3 TB of permissively licensed source code*, 2022.

We use its TypeScript, Python, Rust and Go files (and, from the next data build, Markdown, shell, SQL, YAML and Dockerfiles),
and only those whose every detected license is one of:
0BSD, Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSL-1.0, CC0-1.0, ISC, MIT, MIT-0, Unlicense, Zlib.

The code belongs to its authors: the developers of the public repositories collected in The Stack. There are too many to
name here. The pipeline keeps the repository, path and license of each file up to the deduplicated stage.

## Code changes

[CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft) by BigCode (Muennighoff et al., "OctoPack:
Instruction Tuning Code Large Language Models", 2023), revision `fc56fe33c030`. Dataset license: MIT. Each record carries the
license of its repository, and we keep only those on the allowlist above. The authors of those repositories wrote the code and
the commit messages.

## GitHub commit history

Commit changes and messages collected from public repositories under their own licenses (`scripts/data-github.py`). Each
repository is credited with its copyright notice and license in [docs/github-repos.md](docs/github-repos.md). Used for
training only, not republished. Open an issue to have a repository removed.

## Documentation and coding fundamentals

| repository | authors | licenses |
|---|---|---|
| [rust-lang/book](https://github.com/rust-lang/book) | The Rust Project Developers | MIT, Apache-2.0 |
| [rust-lang/rust-by-example](https://github.com/rust-lang/rust-by-example) | The Rust Project Developers | MIT, Apache-2.0 |
| [rust-lang/reference](https://github.com/rust-lang/reference) | The Rust Project Developers | MIT, Apache-2.0 |
| [rust-lang/api-guidelines](https://github.com/rust-lang/api-guidelines) | The Rust Project Developers | MIT, Apache-2.0 |
| [rust-lang/rfcs](https://github.com/rust-lang/rfcs) | The Rust Project Developers and RFC authors | MIT, Apache-2.0 |
| [rust-lang/nomicon](https://github.com/rust-lang/nomicon) | The Rust Project Developers | MIT, Apache-2.0 |
| [python/cpython](https://github.com/python/cpython) | Python Software Foundation | PSF-2.0 |
| [python/peps](https://github.com/python/peps) | PEP authors (public domain or CC0) | LicenseRef-PublicDomain, CC0-1.0 |
| [google/styleguide](https://github.com/google/styleguide) | Google | CC-BY-3.0, Apache-2.0 |
| [golang/website](https://github.com/golang/website) | The Go Authors | CC-BY-4.0, BSD-3-Clause |
| [mmcgrana/gobyexample](https://github.com/mmcgrana/gobyexample) | Mark McGranaghan | CC-BY-3.0 |
| [microsoft/TypeScript-Website](https://github.com/microsoft/TypeScript-Website) | Microsoft | CC-BY-4.0, MIT |
| [OpenDSA/OpenDSA](https://github.com/OpenDSA/OpenDSA) | Ville Karavirta, Cliff Shaffer and OpenDSA contributors | MIT |
| [patmorin/ods](https://github.com/patmorin/ods) | Pat Morin, Open Data Structures (opendatastructures.org) | CC-BY-2.5-CA |
| [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python) | TheAlgorithms and contributors | MIT |
| [TheAlgorithms/Rust](https://github.com/TheAlgorithms/Rust) | The Algorithms | MIT |
| [TheAlgorithms/Go](https://github.com/TheAlgorithms/Go) | The Algorithms and contributors | MIT |
| [TheAlgorithms/TypeScript](https://github.com/TheAlgorithms/TypeScript) | The Algorithms | MIT |
| [aosabook/aosabook](https://github.com/aosabook/aosabook) | chapter authors, The Architecture of Open Source Applications (aosabook.org) | CC-BY-3.0 |
| [aosabook/500lines](https://github.com/aosabook/500lines) | chapter authors, 500 Lines or Less (aosabook.org) | CC-BY-3.0, MIT |
| [google/eng-practices](https://github.com/google/eng-practices) | Google | CC-BY-3.0 |
| [microsoft/code-with-engineering-playbook](https://github.com/microsoft/code-with-engineering-playbook) | Microsoft | CC-BY-4.0, MIT |
| [donnemartin/system-design-primer](https://github.com/donnemartin/system-design-primer) | Donne Martin | CC-BY-4.0 |
| [heroku/12factor](https://github.com/heroku/12factor) | Adam Wiggins | MIT |
| [aip-dev/google.aip.dev](https://github.com/aip-dev/google.aip.dev) | Google and AIP authors | CC-BY-4.0, Apache-2.0 |
| [microsoft/api-guidelines](https://github.com/microsoft/api-guidelines) | Microsoft | CC-BY-4.0 |
| [quii/learn-go-with-tests](https://github.com/quii/learn-go-with-tests) | Christopher James | MIT |
| [tmrts/go-patterns](https://github.com/tmrts/go-patterns) | Tamer Tas and contributors | Apache-2.0 |
| [google/comprehensive-rust](https://github.com/google/comprehensive-rust) | Google | CC-BY-4.0, Apache-2.0 |
| [rust-lang/async-book](https://github.com/rust-lang/async-book) | Aaron Turon and async-book contributors | MIT |
| [basarat/typescript-book](https://github.com/basarat/typescript-book) | Basarat Ali Syed | CC-BY-4.0 |
| [labs42io/clean-code-typescript](https://github.com/labs42io/clean-code-typescript) | Labs42 and contributors | MIT |
| [zedr/clean-code-python](https://github.com/zedr/clean-code-python) | Ryan McDermott, adapted by Rigel Di Scala (zedr) | MIT |
| [reactjs/react.dev](https://github.com/reactjs/react.dev) | Meta and React documentation contributors | CC-BY-4.0 |
| [vuejs/docs](https://github.com/vuejs/docs) | Yuxi (Evan) You and Vue documentation contributors | CC-BY-4.0 |
| [nodejs/node](https://github.com/nodejs/node) | Node.js contributors | MIT |
| [denoland/docs](https://github.com/denoland/docs) | the Deno authors | MIT |
| [django/django](https://github.com/django/django) | Django Software Foundation and contributors | BSD-3-Clause |
| [kubernetes/website](https://github.com/kubernetes/website) | The Kubernetes Authors | CC-BY-4.0 |
| [docker/docs](https://github.com/docker/docs) | Docker, Inc. and contributors | Apache-2.0 |
| [tldr-pages/tldr](https://github.com/tldr-pages/tldr) | the tldr-pages team and contributors | CC-BY-4.0 |
| [postgres/postgres](https://github.com/postgres/postgres) | PostgreSQL Global Development Group and the Regents of the University of California | PostgreSQL |
| [github/docs](https://github.com/github/docs) | GitHub, Inc. and contributors | CC-BY-4.0, MIT |
| [ossf/python-secure-coding-guide](https://github.com/ossf/python-secure-coding-guide) | OpenSSF and contributors | CC-BY-4.0, MIT |
| [ossf/secure-sw-dev-fundamentals](https://github.com/ossf/secure-sw-dev-fundamentals) | David A. Wheeler and the Open Source Security Foundation (OpenSSF) | CC-BY-4.0 |

The exact commit of each is in [docs/attribution.md](docs/attribution.md).

## Benchmarks

Not trained on. We use them to evaluate the model and to find and remove copies of their tasks from the training data.

- [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) (OpenAI)
- [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (Google Research)
- [HumanEval+ and MBPP+](https://github.com/evalplus/evalplus) (EvalPlus)
- [BigCodeBench](https://huggingface.co/datasets/bigcode/bigcodebench) (BigCode)
- [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E) (Northeastern University PRL and contributors)

## Changes we make to the data

Files are filtered and deduplicated, secrets and e-mail addresses are replaced, documentation includes and shared snippets are inlined, and the
results are grouped by repository and tokenized. We also derive exercises from the source code (introduced bugs and their
fixes, compiler errors, questions about definitions); the code in them is credited as above. No author or project listed here endorses Hoardwyrm.

## Corrections

If your work is missing, credited wrongly, or you want it left out of future training runs, please open an issue.

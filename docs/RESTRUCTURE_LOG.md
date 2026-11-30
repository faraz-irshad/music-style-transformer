Phase 1 files created: pyproject.toml, Makefile, .env.example, src/accompaniment package tree; moved/deleted: none.
Phase 1 tests: 127 passed before and after; 6 Anticipation subtests passed; CPU runner retains its baseline seed assertion failure.
Phase 1 unexpected: .venv-inference lacked pytest, pandas, scikit-learn, and matplotlib; installed missing test dependencies in the venv.
Phase 1 verification: editable install and `import accompaniment` passed; architecture test not created yet.
Phase 1 unverified: clean-clone setup, CLI entry points, web dependencies, and GPU/Colab behavior.
Phase 2 files created: domain note/style/melody/accompaniment/validation/harmony/errors, domain tests, architecture test; moved/deleted: none; legacy Note callers now import the domain type.
Phase 2 tests: 134 passed versus 127 baseline; 6 Anticipation subtests passed; domain, architecture, and model-import checks passed.
Phase 2 unexpected: legacy AST import tests required updating remaining research imports rather than relying on compatibility aliases.
Phase 2 verification: one `class Note` remains; old module symbols are aliases to the canonical class; architecture test passes.
Phase 2 unverified: behavior of future application services and the full dependency-direction graph after later phases.
Phase 3 files created: application ports and infrastructure ML/rules/replay/audio/MIDI/config adapters; moved/deleted: WavRenderResult definition moved to infrastructure, other legacy implementations remain delegated through adapters.
Phase 3 tests: 138 passed versus 127 baseline; 6 Anticipation subtests passed; adapter, architecture, MIDI round-trip, and compatibility tests passed.
Phase 3 unexpected: MIDI serialization introduces normal floating-point timing rounding, covered with approximate comparisons in the codec test.
Phase 3 verification: settings read config.yaml; adapters construct without model/audio initialization; config values and existing sampling behavior remain unchanged.
Phase 3 unverified: replay against a real indexed demo, actual model-backed generation, FluidSynth availability, GPU and Colab runs.
Phase 4 files created: generation/validation/job/upload services and DTOs plus fake-port tests; moved/deleted: none.
Phase 4 tests: 146 passed versus 127 baseline; 6 Anticipation subtests passed; application and architecture tests passed.
Phase 4 unexpected: server count tests that failed in the wrong Phase 0 environment pass in the prepared inference venv; no server fix was needed.
Phase 4 behavior change: zero added accompaniment notes now yield `is_valid=False` with a reason and a failed job; missing melody notes remain failures and fewer than 10 groups remains a warning.
Phase 4 unverified: full API wiring, real model-backed service execution, and actual audio rendering.
Phase 5 files created: FastAPI dependencies/app/routes/schemas and API TestClient suite; moved/deleted: legacy controller server and its tests removed after ported endpoint/error/range coverage passed.
Phase 5 tests: 148 passed versus 127 baseline; 6 Anticipation subtests passed; API, local-inference, and architecture tests passed.
Phase 5 unexpected: TestClient required the `httpx2` package with the installed Starlette release; added it to the dev dependency group.
Phase 5 verification: all original `/api` endpoints, statuses, JSON fields, upload limits, background states, byte ranges, and `/docs` are wired; demo health smoke test returned 200.
Phase 5 unverified: GPU/model inference, actual FluidSynth rendering, browser integration, and demo generation without an indexed saved fixture.
Phase 6 files created: CLI entry points and regression test; moved research data/training/evaluation modules into src/accompaniment/research; retained three approved Colab import shims.
Phase 6 tests: 149 passed versus the prepared-venv baseline of 127; 6 Anticipation subtests passed; architecture guard passed.
Phase 6 unexpected: editable console scripts could not import the legacy model package until setuptools included it; all three CLI help commands now work outside the repository.
Phase 6 verification: generation filenames and CSV fields are tested; research and Colab compatibility imports pass; old notebook imports resolve through the approved shims.
Phase 6 unverified: no GPU generation, model training/evaluation, real render, or Colab notebook execution; notebooks remain scheduled for Phase 9.
Phase 7 files moved: view/ is now web/; Workspace.tsx is split into GenerationPage and PrecomputedExamplePage; App now selects between those pages.
Phase 7 tests: 149 passed versus the prepared-venv baseline of 127; 6 Anticipation subtests passed; architecture guard and npm run build passed.
Phase 7 unexpected: the saved demo index is empty, so the precomputed page clearly reports no examples instead of displaying fabricated audio.
Phase 7 verification: browser smoke test confirms /api/health renders the backend-disconnected notice; the saved-results page displays the Precomputed example label.
Phase 7 unverified: live upload/generation/audio playback and visual behavior with real saved outputs; the backend was not running during the browser smoke test.
Phase 8 files created: Makefile (setup/doctor/demo/run/test/clean), scripts/setup.sh, scripts/doctor.sh, scripts/add_demo_example.py, data/demo/README.md, tests/test_demo.py; modified: ReplayGenerator (has_examples property, improved empty-demo error), health route (mode+demo_ready fields), ApiServices (demo_ready field), pyproject.toml (httpx2→httpx).
Phase 8 tests: 158 passed versus 149 baseline; architecture guard passed; httpx2 uninstalled and replaced with httpx.
Phase 8 unexpected: health route initially imported infrastructure directly, violating the architecture rule; fixed by computing demo_ready in the composition root (dependencies.py) and exposing it on ApiServices; installed Starlette warns about httpx but project policy requires httpx (not httpx2).
Phase 8 verification: make test runs 158 tests; make doctor reports Python venv, node, npm, fluidsynth ok; empty data/demo/ yields demo_ready=false in /api/health; add_demo_example.py rejects zero-added-note outputs.
Phase 8 unverified: make setup on a clean machine, make demo browser launch, make run with real GPU, add_demo_example.py end-to-end with a real generated MIDI.

"""声明的预测 Seal 全部通过后才连接冻结人口的监督。"""

from collections import Counter
from pathlib import Path

from werewolf.artifact_io import canonical_json_bytes, open_artifact_envelope, publish_artifact, verify_artifact
from werewolf.tom.final_evaluation import primary_prediction_rows
from werewolf.tom_llm.common import digest, require, require_digest
from werewolf.tom_llm.evaluation import (
    DEEPSEEK_EVALUATION_DIGEST, DEEPSEEK_EVALUATION_PROTOCOL,
    DISTRIBUTION_EVALUATION_DIGEST, DISTRIBUTION_EVALUATION_PROTOCOL,
    TEST_EVALUATION_DIGEST, TEST_EVALUATION_PROTOCOL, compare, independent_test_csv, independent_test_diagnostics,
)
from werewolf.tom_llm.experiment import (
    TEST_SCOPE, VERSION, new_destination, open_run, require_development_population, require_test_population, row_keys,
    safe_path,
)
from werewolf.tom_llm.live_runner import read_predictions
from werewolf.tom_llm.model_spec import BASELINE_MODEL
from werewolf.tom_llm.multimodel import (
    audit_set_compatibility, audit_set_test_source, committed_source, public_games, source_identity,
)
from werewolf.tom_llm.prompt import CONDITIONS, DISTRIBUTION_PROTOCOL, SET_PROTOCOL
from werewolf.tom_llm.provider_semantics import DEEPSEEK_RESPONSES, CloudSpec, DeepSeekResponsesSpec
from werewolf.tom_llm.reference import TEST_PARENT_ANALYSIS, open_development_reference, open_test_public_reference
from werewolf.tom_llm.selection import open_selection
from werewolf.tom_llm.task import ORIGINAL_SET_REPORT, SET_REPORT_METHODS, THINKING_PAIRS, public_tasks

PRIMARY_COUNTS = (1456, 1063)
LOCAL_CONTRASTS = (("raw-thinking", "raw-non-thinking"), ("structured-non-thinking", "raw-non-thinking"))
HISTORICAL_SET_ROOT = Path("/data/yuxiao/TomBaseline-data/experiments/set-based-development")
SET_TEST_ROOT = Path("/data/yuxiao/TomBaseline-data/experiments/set-based-independent-test")
SET_TEST_ANALYSIS = "01bd3e8af662c7b5964f9cecc9bd0348f9b67ce16727a5b19d605495be8e0b3b"
DISTRIBUTION_TEST_ROOT = SET_TEST_ROOT.with_name("distribution-based-independent-test")
DISTRIBUTION_TEST_ANALYSIS = "46bc65ed179514537794cd4cd31b17ddf4c77383367d8be33c24317c2ac97dc3"
DEEPSEEK_ANALYSIS = "deepseek_flash_responses_independent_test"
THINKING_ANALYSIS = "local_thinking_independent_test"
JOINT_THINKING_ANALYSIS = "tom_baseline_thinking_joint_independent_test"
HISTORICAL_SET_SEALS = {
    "raw-non-thinking": "fe42563a6bfc1447be4970b751759e56ecad92aa2522c2d2266f35905acf4a5e",
    "qwen3-raw": "bd7f10742f6a90113a4b5eff3f49c56a0ea09da539ff0ffcb83143e1805eb253",
    "mistral-raw": "6e940605854d21b69c818978dd196e6c0935f8563aab9de967b0b7510b87e6dc",
    "glm4-raw": "d3132662611587919de1dfd9ec29c202af1e0c51eeba696f4640e1b57b84607c",
}


def verify_historical_set_run(run, seal_digest, historical_source):
    """旧模型保留原合同，并按当前部署实现复核其参数与物理身份。"""
    from werewolf.tom_llm.deployment import profile
    from werewolf.tom_llm.physical import verify_model

    record = run.record
    name = record["run_id"]
    require(run.protocol == SET_PROTOCOL and name in HISTORICAL_SET_SEALS
            and run.root == HISTORICAL_SET_ROOT / name and seal_digest == HISTORICAL_SET_SEALS[name],
            "unapproved historical Set Seal")
    require(record["source"] == historical_source and record["mode"] == "live"
            and record["scope"] == "development", "historical Set Source/scope mismatch")
    runtime = record["runtime"]
    model = runtime["argv_options"]["model"]
    require(runtime == profile(run.spec, root=run.root, model_directory=model,
                               environment_prefix=runtime["environment_prefix"], gpu_uuid=runtime["gpu_uuid"],
                               execution=record["execution"]), "historical Set runtime differs")
    require(record["model_evidence"] == verify_model(run.spec, model), "historical Set model assets differ")


def _paired_set_test(selection, public, public_keys, source, reference_digest, executions):
    """验证既有 Set 预测，不读取旧评分载荷。"""
    past_source, changed = audit_set_test_source(source)
    analysis = open_artifact_envelope(SET_TEST_ROOT / "analysis",
                                    expected_artifact_type="tom_baseline_analysis", expected_schema_version=SET_PROTOCOL)
    m = analysis.manifest
    require(analysis.manifest_digest == SET_TEST_ANALYSIS and m["scope"] == TEST_SCOPE
            and m["evaluation_protocol_digest"] == TEST_EVALUATION_DIGEST
            and m["selection_digest"] == digest(selection) and m["public_identity_digest"] == digest(public_keys)
            and m["epoch35_seal"] == reference_digest and set(m["prediction_seals"]) == set(SET_REPORT_METHODS),
            "frozen Set Test Analysis mismatch")
    models, efficiency = {}, {}
    for name in SET_REPORT_METHODS:
        run = open_run(SET_TEST_ROOT / name, protocol=SET_PROTOCOL)
        require(run.record["scope"] == TEST_SCOPE and run.record["selection"] == selection
                and run.record["source"] == past_source and run.record["execution"] == executions[name],
                "Set Test Run scope, Source, Selection or execution mismatch")
        generated = [t for _, prefixes in public for t in public_tasks(prefixes, condition=name, protocol=SET_PROTOCOL)]
        seal, rows = read_predictions(run, m["prediction_seals"][name])
        require(run.tasks == generated and row_keys(rows) == public_keys, "Set Test public rows mismatch")
        models[name] = rows
        efficiency[name] = _efficiency(rows, seal.manifest["summary"], cloud=False)
    return models, m, past_source, changed, efficiency


def _efficiency(rows, journal, *, cloud):
    result = {
        "requests": len(rows), "planned_requests": journal["request_count"], "attempts": journal["attempts"],
        "received": journal["received"], "wall_seconds": journal.get("wall_seconds"),
        "first_dispatch_unix_ns": journal.get("first_dispatch_unix_ns"),
        "last_event_unix_ns": journal.get("last_event_unix_ns"),
        "known_billed_requests": journal.get("known_billed_requests"),
        "elapsed_seconds_sum": sum(row["elapsed_seconds"] for row in rows),
    }
    if cloud:
        result["returned_model_identities"] = dict(Counter(row["provider_response"]["model_identity"] for row in rows))
        result["backend_fingerprints"] = dict(Counter(
            row["provider_response"]["system_fingerprint"] for row in rows
            if row["provider_response"].get("system_fingerprint")))
    for key in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens_native", "answer_tokens_native",
                "cached_input_tokens", "cache_write_tokens"):
        values = [row["usage"][key] for row in rows if key in row["usage"]]
        result[key] = {"sum": sum(values) if values else None, "observed_requests": len(values)}
    return result


def analyze_runs(sealed_runs, destination, *, split_path, collection, checkpoint, reference_path, reference_digest,
                 expected_runs=None, protocol=VERSION, scope="development"):
    destination = new_destination(destination)
    expected = {name: None for name in CONDITIONS} if expected_runs is None else expected_runs
    test = scope == TEST_SCOPE
    distribution = protocol == DISTRIBUTION_PROTOCOL
    require(not distribution or not destination.is_relative_to(SET_TEST_ROOT),
            "Distribution Analysis must be outside the frozen Set Test results")
    eval_digest = DISTRIBUTION_EVALUATION_DIGEST if distribution else TEST_EVALUATION_DIGEST
    require(scope == "development" or test and protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)
            and set(expected) == set(SET_REPORT_METHODS), "Independent Test requires the frozen six-model list")
    expansion = not test and protocol == SET_PROTOCOL and set(expected) == set(SET_REPORT_METHODS)
    require(test or protocol == VERSION or protocol == SET_PROTOCOL and (expansion or set(expected) == set(ORIGINAL_SET_REPORT)),
            "Set analysis requires a frozen six-method report list")
    require(expected and len(sealed_runs) == len(expected), "complete declared seals required")
    split, selection = (open_selection(split_path, scope=TEST_SCOPE) if test
                        else open_selection(split_path, checkpoint=checkpoint))
    source = source_identity()
    historical_source, changed = audit_set_compatibility(source) if expansion else (None, None)
    public = list(public_games(split, collection, selection))
    models, seals, executions, efficiency, model_specs = {}, {}, {}, {}, {}
    input_sources = {}
    local_bindings, mode = {}, None
    public_keys = None
    for root, seal_digest in sealed_runs.items():
        require_digest(seal_digest)
        run = open_run(root, protocol=protocol)
        record = run.record
        require(record["scope"] == scope, "sealed Run scope mismatch; smoke cannot enter formal analysis")
        require(record["selection"] == selection, "sealed Run Selection does not match analysis")
        if test:
            require(record["mode"] == "live" and record["evaluation_protocol_digest"] == eval_digest,
                    "Independent Test requires a live Run and the frozen evaluation protocol")
        name = record["run_id"]
        require(name in expected and name not in models, "undeclared or duplicate Development condition")
        if expansion and name in HISTORICAL_SET_SEALS:
            verify_historical_set_run(run, seal_digest, historical_source)
        else:
            require(record["source"] == source, "sealed Run Source does not match Development")
        cloud = isinstance(run.spec, CloudSpec)
        require(expected[name] == run.spec if cloud else expected[name] is None, "report model identity drift")
        require(mode is None or record["mode"] == mode, "cannot combine Mock and live Runs")
        mode = record["mode"]
        if not cloud:
            runtime = record["runtime"]
            binding = (run.spec.digest, record["model_evidence"],
                       runtime["environment_prefix"] if runtime else None, runtime["gpu_uuid"] if runtime else None)
            require(local_bindings.setdefault(run.spec.key, binding) == binding,
                    "local Runs disagree on model assets or runtime")
        seal, rows = read_predictions(run, seal_digest)
        if public_keys is None:
            public_keys = row_keys(run.tasks)
            (require_test_population if test else require_development_population)(selection, public_keys)
        history = run.spec.record()["history"] if cloud else None
        generated = [task for _, prefixes in public
                     for task in public_tasks(prefixes, condition=name, history=history, protocol=protocol)]
        require(generated == run.tasks and row_keys(rows) == public_keys, "sealed public task identity mismatch")
        models[name], seals[name], executions[name] = rows, seal.manifest_digest, record["execution"]
        input_sources[name] = record["source"]
        model_specs[name] = {"digest": run.spec.digest, "spec": run.spec.record()}
        efficiency[name] = _efficiency(rows, seal.manifest["summary"], cloud=cloud)
    require(set(models) == set(expected), "incomplete Development condition matrix")
    if mode == "live":
        from werewolf.tom_llm.deployment import baseline_root
        baseline_root(destination)
    methods_protocols = None
    paired_methods = ()
    if distribution:
        set_models, set_manifest, set_source, set_diff, set_efficiency = _paired_set_test(
            selection, public, public_keys, source, reference_digest, executions)
        paired_methods = tuple((f"distribution/{name}", name) for name in SET_REPORT_METHODS)
        models = {**set_models, **{dist: models[name] for dist, name in paired_methods}}
        efficiency = {**set_efficiency, **{dist: efficiency[name] for dist, name in paired_methods}}
        methods_protocols = {**dict.fromkeys(SET_REPORT_METHODS, SET_PROTOCOL),
                             **dict.fromkeys((dist for dist, _ in paired_methods), DISTRIBUTION_PROTOCOL)}
    if test:
        reference, _, inputs, coverage = open_test_public_reference(
            split_path, collection, reference_path, selection, public_keys=public_keys, expected=reference_digest)
    else:
        reference, inputs, coverage = open_development_reference(
            reference_path, reference_digest, public, selection, public_keys=public_keys, source=source,
            historical_source=historical_source)
    primary, population = primary_prediction_rows(inputs)
    nu_count = sum(row["nu"] for row in population)
    if test:
        missing = set(selection["game_bundles"]) - {row["game_id"] for row in primary}
        require(not missing, f"Independent Test games without Primary rows: {sorted(missing)}")
        require(nu_count > 0, "Independent Test has no NU rows")
        if distribution:
            require(digest(population) == set_manifest["primary_identity_digest"],
                    "Distribution and Set Primary/NU identities differ")
    else:
        require((len(primary), nu_count) == PRIMARY_COUNTS, "frozen Primary or NU population drift")
    efficiency["epoch35"] = {**reference.manifest.get("timing", {}), "device": reference.manifest["device"]}
    evidence = {"prediction_seals": seals, "epoch35_seal": reference.manifest_digest}
    deepseek = {m["spec"]["history"]: name for name, m in model_specs.items()
                if m["spec"].get("provider") == "deepseek"}
    history_contrast = ()
    if set(deepseek) == {"raw", "structured"}:
        raw, structured = (model_specs[deepseek[h]]["spec"] for h in ("raw", "structured"))
        require(all(raw[k] == structured[k] for k in raw if k not in ("run_id", "history")),
                "DeepSeek history comparison requires matching model and execution settings")
        history_contrast = ((deepseek["structured"], deepseek["raw"]),)
    contrasts = (
        *(pair for pair in LOCAL_CONTRASTS if all(name in models for name in pair)),
        *history_contrast,
        *((name, "epoch35") for name in models),
        *((name, "uniform") for name in (*models, "epoch35")),
        *paired_methods,
    )
    local_binding = local_bindings.get(BASELINE_MODEL)
    result = {
        "mode": mode, "selection": selection, "source": source, **evidence,
        "execution": executions, "model_specs": model_specs,
        "model_spec_digest": local_binding[0] if local_binding else None,
        "model_asset_evidence_digest": digest(local_binding[1]) if local_binding and local_binding[1] else None,
        "local_model_asset_evidence_digests": {key: digest(binding[1]) for key, binding in local_bindings.items()
                                               if binding[1] is not None},
        "coverage": {"games": coverage["game_count"], "pre": coverage["pre_count"],
                     "public_requests_per_condition": len(public_keys),
                     "epoch35_rows": coverage["public_prediction_row_count"],
                     "primary": len(primary), "nu": nu_count, "primary_identity_digest": digest(population)},
        "efficiency": efficiency,
        **compare(primary, models, selection["game_bundles"], epoch35=True, contrasts=contrasts,
                  protocol=protocol, method_protocols=methods_protocols),
    }
    if expansion:
        result["report_runs"] = list(SET_REPORT_METHODS)
        result["excluded_methods"] = {"yi-raw": "smoke_length_4_of_4", "ministral-raw": "smoke_not_sent"}
        result["source_compatibility"] = {
            "prediction_sources": input_sources, "epoch35_source": reference.manifest["source"],
            "audited_file_differences": changed, "historical_set_seals": HISTORICAL_SET_SEALS,
        }
    fields = {"artifact_type": "tom_baseline_analysis", "schema_version": protocol,
              "scope": scope, "mode": mode, **evidence}
    if test:
        fields.update(selection_digest=digest(selection), public_identity_digest=digest(public_keys),
                      primary_identity_digest=digest(population), evaluation_protocol_digest=eval_digest)
        result.update(
            report_runs=list(SET_REPORT_METHODS), scope=scope, test_identity=fields,
            evaluation_protocol=DISTRIBUTION_EVALUATION_PROTOCOL if distribution else TEST_EVALUATION_PROTOCOL,
            prediction_sources=input_sources, epoch35_source=reference.manifest["source"],
            epoch35_parent_analysis_seal=TEST_PARENT_ANALYSIS,
            epoch35_model={k: reference.manifest[k] for k in ("checkpoint_digest", "graph_digest",
                                                            "temporal_artifact_digest")},
            excluded_methods={"yi-raw": "smoke_length_4_of_4", "ministral-raw": "smoke_not_sent"},
        )
        result["coverage"]["per_game"] = {
            game: {"pre": len(prefixes), "epoch35_rows": len(rows),
                   "public_requests": sum(row["observer_alive"] for row in rows),
                   "primary": result["system"]["cells"]["epoch35"]["game_scores"][game]["row_count"],
                   "nu": sum(row["game_id"] == game and row["nu"] for row in population)}
            for bundle, prefixes, rows in inputs for game in (bundle.manifest["game_id"],)
        }
        result["supplement"] = independent_test_diagnostics(primary, models, result["system"],
                                                            paired_methods=paired_methods)
        if distribution:
            fields["set_analysis_seal"] = SET_TEST_ANALYSIS
            result.update(set_prediction_seals=set_manifest["prediction_seals"],
                          set_prediction_source=set_source, set_source_file_differences=set_diff,
                          llm_metric_protocols=methods_protocols, distribution_run_prefix="distribution/")
    files = {"analysis.json": canonical_json_bytes(result)}
    if test:
        files.update(independent_test_csv(result))
    return publish_artifact(destination, manifest_fields=fields, files=files)


def analyze_deepseek_runs(sealed_runs, destination, *, split_path, collection, reference_path, reference_digest,
                          expected_runs, thinking_runs=None, base_analysis=None):
    """复核各自冻结的历史合同，使用同一评价函数独立封存 16 方法报告。"""
    return _analyze_test_extension(
        sealed_runs, destination, split_path=split_path, collection=collection, reference_path=reference_path,
        reference_digest=reference_digest, expected_runs=expected_runs, thinking_runs=thinking_runs,
        base_analysis=base_analysis)


def analyze_thinking_runs(sealed_runs, destination, *, split_path, collection, reference_path, reference_digest,
                          protocol):
    """在两份历史分析锚点上增加一个协议的同模型思考开关配对。"""
    require(protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL), "unsupported Thinking report protocol")
    return _analyze_test_extension(
        sealed_runs, destination, split_path=split_path, collection=collection, reference_path=reference_path,
        reference_digest=reference_digest, thinking_protocol=protocol)


def _analyze_test_extension(sealed_runs, destination, *, split_path, collection, reference_path, reference_digest,
                            expected_runs=None, thinking_protocol=None, thinking_runs=None, base_analysis=None):
    from werewolf.tom_llm.deployment import baseline_root

    destination = new_destination(destination)
    baseline_root(destination)
    roots = {safe_path(root): require_digest(seal) for root, seal in sealed_runs.items()}
    additions = {safe_path(root): (protocol, require_digest(seal))
                 for root, (protocol, seal) in (thinking_runs or {}).items()}
    require(bool(additions) == (base_analysis is not None), "Thinking requires a frozen 16-method analysis anchor")
    historical = (
        (SET_TEST_ROOT, SET_PROTOCOL, SET_TEST_ANALYSIS, TEST_EVALUATION_DIGEST, "",
         "9c25b1d71267a00ca2e4d30419706ccdca04246a"),
        (DISTRIBUTION_TEST_ROOT, DISTRIBUTION_PROTOCOL, DISTRIBUTION_TEST_ANALYSIS, DISTRIBUTION_EVALUATION_DIGEST,
         "distribution/", "dbc447d9651099b09a94ac00fd743e3cb34115ff"),
    )
    require(all(not destination.is_relative_to(path) for path in (*roots, *additions, *(h[0] for h in historical))),
            "extension report requires an independent destination")
    if thinking_protocol is None:
        require(len(roots) == 2 and {p.name for p in roots} == set(expected_runs) == set(DEEPSEEK_RESPONSES)
                and all(isinstance(spec, DeepSeekResponsesSpec) and spec.key == name
                        for name, spec in expected_runs.items()), "two explicit DeepSeek contracts are required")
        spec_records = [{k: v for k, v in spec.record().items() if k != "run_id"} for spec in expected_runs.values()]
        require(spec_records[0] == spec_records[1], "DeepSeek comparison requires matching execution conditions")
    else:
        require(len(roots) == len(THINKING_PAIRS) and {p.name for p in roots} == set(THINKING_PAIRS),
                "three explicit Thinking contracts are required")
    source = source_identity()
    require(source["source_inventory_clean"], "formal report requires committed Source")
    split, selection = open_selection(split_path, scope=TEST_SCOPE)
    public = list(public_games(split, collection, selection))
    keys = row_keys(task for _, prefixes in public for task in public_tasks(
        prefixes, condition=SET_REPORT_METHODS[0], protocol=SET_PROTOCOL))
    require_test_population(selection, keys)
    selection_digest, public_digest = digest(selection), digest(keys)
    models, protocols, seals, sources, efficiency = {}, {}, {}, {}, {}
    execution_sources = {}
    anchors, primary_digests = {}, set()

    def load(root, protocol, seal_digest, run_source, method, cloud=None):
        run = open_run(root, protocol=protocol)
        record = run.record
        require(record["scope"] == TEST_SCOPE and record["mode"] == "live"
                and record["selection"] == selection
                and record["run_id"] == root.name, "prediction contract identity differs")
        require(run.spec == cloud if cloud is not None else not isinstance(run.spec, CloudSpec),
                "prediction provider identity differs")
        generated = [task for _, prefixes in public for task in public_tasks(
            prefixes, condition=root.name, history="raw" if cloud is not None else None, protocol=protocol)]
        seal, rows = read_predictions(run, seal_digest)
        require(run.tasks == generated and row_keys(rows) == keys, "prediction public task identity differs")
        summary = seal.manifest["summary"]
        replacement = summary.get("replacement")
        parent_source = record["source"]
        if replacement is not None:
            # Seal 回放已核对续跑授权、未知前缀与 Wire；分别验证两段 Git Source。
            resume_source = replacement["resume_source"]
            require(isinstance(run.spec, DeepSeekResponsesSpec)
                    and parent_source == committed_source(parent_source["source_revision"])
                    and resume_source == committed_source(resume_source["source_revision"]),
                    "DeepSeek continuation Source differs")
            execution_sources[method] = {"resume_source": resume_source,
                                         "authorization_digest": replacement["authorization_digest"]}
        else:
            require(parent_source == run_source, "prediction contract identity differs")
        models[method], protocols[method], seals[method], sources[method] = rows, protocol, seal.manifest_digest, parent_source
        efficiency[method] = _efficiency(rows, summary, cloud=cloud is not None)
        if "finish_reasons" in summary:
            efficiency[method].update(finish_reasons=summary["finish_reasons"], execution=record["execution"],
                                      runtime=record["runtime"])
        if cloud is not None:
            efficiency[method].update({k: summary[k] for k in
                                       ("logical_requests", "physical_attempts", "cost_estimated_requests",
                                        "estimated_cost_usd")})

    for path, protocol, expected, eval_digest, prefix, revision in historical:
        anchor = open_artifact_envelope(path / "analysis", expected_artifact_type="tom_baseline_analysis",
                                        expected_schema_version=protocol)
        m = anchor.manifest
        require(anchor.manifest_digest == expected and m["scope"] == TEST_SCOPE and m["mode"] == "live"
                and m["evaluation_protocol_digest"] == eval_digest and m["selection_digest"] == selection_digest
                and m["public_identity_digest"] == public_digest and m["epoch35_seal"] == reference_digest
                and set(m["prediction_seals"]) == set(SET_REPORT_METHODS), "historical Analysis anchor differs")
        primary_digests.add(require_digest(m["primary_identity_digest"]))
        anchors[protocol] = anchor.manifest_digest
        historical_source = committed_source(revision)
        for name in SET_REPORT_METHODS:
            load(path / name, protocol, m["prediction_seals"][name], historical_source, prefix + name)
    require(len(primary_digests) == 1, "historical Analysis Primary populations differ")
    paired = tuple((f"distribution/{name}", name) for name in SET_REPORT_METHODS)
    if thinking_protocol is None:
        for path, seal in roots.items():
            load(path, DEEPSEEK_RESPONSES[path.name], seal, source, path.name, expected_runs[path.name])
        paired += (("deepseek-flash-distribution-nt", "deepseek-flash-set-nt"),)
        schema_version, evaluation, evaluation_digest = (
            DEEPSEEK_ANALYSIS, DEEPSEEK_EVALUATION_PROTOCOL, DEEPSEEK_EVALUATION_DIGEST)
        if additions:
            base_path, base_digest = base_analysis
            base = verify_artifact(safe_path(base_path), expected_artifact_type="tom_baseline_analysis",
                                   expected_schema_version=DEEPSEEK_ANALYSIS)
            expected_base = {"scope": TEST_SCOPE, "mode": "live", "prediction_seals": seals,
                             "historical_analysis_seals": anchors, "epoch35_seal": reference_digest,
                             "selection_digest": selection_digest, "public_identity_digest": public_digest,
                             "evaluation_protocol_digest": DEEPSEEK_EVALUATION_DIGEST}
            require(base.manifest_digest == require_digest(base_digest)
                    and all(base.manifest[key] == value for key, value in expected_base.items())
                    and not destination.is_relative_to(base.path), "16-method Analysis identity differs")
            primary_digests.add(require_digest(base.manifest["primary_identity_digest"]))
            require(len(primary_digests) == 1, "16-method Analysis Primary population differs")
            design = {(path.name, protocol) for path, (protocol, _) in additions.items()}
            require(len(design) == len(additions) and {name for name, _ in design} <= THINKING_PAIRS.keys()
                    and design == {(name, protocol) for name, _ in design
                                   for protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)},
                    "Thinking requires paired Set and Distribution Seals per model")
            matched = []
            for path, (protocol, seal) in additions.items():
                prefix = "distribution/" if protocol == DISTRIBUTION_PROTOCOL else ""
                on, off = prefix + path.name, prefix + THINKING_PAIRS[path.name]
                load(path, protocol, seal, source, on)
                matched.append((on, off))
            paired += tuple(matched)
            schema_version = JOINT_THINKING_ANALYSIS
            evaluation = {**evaluation, "study": schema_version,
                          "methods": [*evaluation["methods"], *(on for on, _ in matched)],
                          "thinking_pairs": [list(pair) for pair in matched]}
            evaluation_digest = digest(evaluation)
    else:
        prefix = "distribution/" if thinking_protocol == DISTRIBUTION_PROTOCOL else ""
        within_model = tuple((prefix + on, prefix + off) for on, off in THINKING_PAIRS.items())
        for path, seal in roots.items():
            load(path, thinking_protocol, seal, source, prefix + path.name)
        paired += within_model
        schema_version = THINKING_ANALYSIS
        evaluation = {**DISTRIBUTION_EVALUATION_PROTOCOL, "study": schema_version,
                      "methods": [*DISTRIBUTION_EVALUATION_PROTOCOL["methods"], *(on for on, _ in within_model)],
                      "thinking_protocol": thinking_protocol, "thinking_pairs": [list(pair) for pair in within_model]}
        evaluation_digest = digest(evaluation)

    reference, _, inputs, coverage = open_test_public_reference(
        split_path, collection, reference_path, selection, public_keys=keys, expected=reference_digest)
    primary, population = primary_prediction_rows(inputs)
    primary_digest = digest(population)
    nu_count = sum(row["nu"] for row in population)
    require(primary_digest in primary_digests and nu_count > 0, "Primary or NU population differs")
    contrasts = (*((name, "epoch35") for name in models), *((name, "uniform") for name in (*models, "epoch35")), *paired)
    result = compare(primary, models, selection["game_bundles"], epoch35=True, contrasts=contrasts,
                     protocol=DISTRIBUTION_PROTOCOL, method_protocols=protocols)
    require(set(result["system"]["cells"]) == set(evaluation["methods"]), "joint report methods differ")
    assets = {"historical_analysis_seals": anchors, "prediction_seals": seals,
              "epoch35_seal": reference.manifest_digest}
    if additions:
        assets["base_analysis_seal"] = base.manifest_digest
    fields = {"artifact_type": "tom_baseline_analysis", "schema_version": schema_version, "scope": TEST_SCOPE,
              "mode": "live", **assets, "selection_digest": selection_digest, "public_identity_digest": public_digest,
              "primary_identity_digest": primary_digest, "evaluation_protocol_digest": evaluation_digest}
    efficiency["epoch35"] = {**reference.manifest.get("timing", {}), "device": reference.manifest["device"]}
    result.update(
        scope=TEST_SCOPE, mode="live", selection=selection, source=source, test_identity=fields,
        evaluation_protocol=evaluation, llm_metric_protocols=protocols,
        prediction_sources=sources, prediction_continuation_sources=execution_sources,
        epoch35_source=reference.manifest["source"], efficiency=efficiency, **assets,
        supplement=independent_test_diagnostics(primary, models, result["system"], paired_methods=paired),
        coverage={"games": coverage["game_count"], "pre": coverage["pre_count"],
                  "public_requests_per_condition": len(keys), "epoch35_rows": coverage["public_prediction_row_count"],
                  "primary": len(primary), "nu": nu_count, "primary_identity_digest": primary_digest,
                  "per_game": {
                      game: {"pre": len(prefixes), "epoch35_rows": len(rows),
                             "public_requests": sum(row["observer_alive"] for row in rows),
                             "primary": result["system"]["cells"]["epoch35"]["game_scores"][game]["row_count"],
                             "nu": sum(row["game_id"] == game and row["nu"] for row in population)}
                      for bundle, prefixes, rows in inputs for game in (bundle.manifest["game_id"],)
                  }},
    )
    return publish_artifact(destination, manifest_fields=fields,
                            files={"analysis.json": canonical_json_bytes(result), **independent_test_csv(result)})

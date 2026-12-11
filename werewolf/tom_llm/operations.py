"""轻量配置编排；仅调用单一执行器和服务所有权模块。"""

import json
import sys

from werewolf.tom_llm.common import require,strict_json
from werewolf.tom_llm.experiment import TEST_SCOPE, VERSION,safe_path,prepare_run,open_run
from werewolf.tom_llm.model_spec import BASELINE_MODEL, LOCAL_MODELS, ModelSpec, execution_settings
from werewolf.tom_llm.prompt import CONDITIONS, DISTRIBUTION_PROTOCOL, SET_PROTOCOL
from werewolf.tom_llm.provider_semantics import CloudSpec, DeepSeekResponsesSpec, open_cloud_spec
from werewolf.tom_llm.task import ORIGINAL_SET_REPORT, RAW_LOCAL_MODELS, SET_CONDITIONS, SET_REPORT_METHODS, THINKING_PAIRS


def load_config(path):
    path = safe_path(path)
    if path.suffix=='.json':
        c = strict_json(path.read_bytes())
    else:
        import yaml
        class Loader(yaml.SafeLoader):
            def construct_mapping(self,node,deep=False):
                keys = [self.construct_object(key,deep=deep) for key,_ in node.value]
                require(all(type(k) is str for k in keys) and len(set(keys))==len(keys),'duplicate/non-string YAML key')
                return super().construct_mapping(node,deep=deep)
        require(path.suffix in ('.yaml','.yml'),'JSON/YAML configuration required')
        c = yaml.load(path.read_bytes(),Loader=Loader)
    common = {"output_root", "split", "collection", "checkpoint"}
    local = {"gpu_uuid", "model_directory", "environment_prefix"}
    all_local = local | {"local_model_directories"}
    require(type(c) is dict and common <= set(c) <= common | all_local | {"cloud_runs", "report_runs", "protocol", "scope"}
            and (not set(c) & all_local or local <= set(c)), "Development Baseline configuration fields differ")
    extra_models = c.get("local_model_directories", {})
    require(type(extra_models) is dict and set(extra_models) <= set(RAW_LOCAL_MODELS.values())
            and all(type(path) is str and path for path in extra_models.values()), "unknown local model/directory")
    entries = c.get("cloud_runs", [])
    require(type(entries) is list and (local <= set(c) or entries), "no Baseline runtime configured")
    specs = [open_cloud_spec(entry) for entry in entries]
    cloud_ids = {spec.key for spec in specs}
    require(len(cloud_ids) == len(specs), "duplicate cloud run id")
    require(not cloud_ids.intersection(LOCAL_MODELS), "cloud run id conflicts with a local model")
    if any(isinstance(spec, DeepSeekResponsesSpec) for spec in specs):
        require(all(isinstance(spec, DeepSeekResponsesSpec) for spec in specs)
                and not set(c) & all_local and c.get("scope") == TEST_SCOPE and "protocol" not in c,
                "DeepSeek Test requires an isolated configuration with protocol bound by run id")
        if "report_runs" in c:
            runs = c["report_runs"]
            require(type(runs) is list and all(type(name) is str for name in runs)
                    and len(runs) == len(cloud_ids) and set(runs) == cloud_ids,
                    "DeepSeek report runs differ from the configuration")
        return c
    require(len({(entry["provider"], entry["history"]) for entry in entries}) == len(entries),
            "duplicate cloud provider/history condition")
    if "report_runs" in c:
        runs = c["report_runs"]
        allowed = cloud_ids | {name for name in LOCAL_MODELS if local_directory(c, name) is not None}
        require(type(runs) is list and runs and all(type(name) is str and name in allowed for name in runs)
                and len(set(runs)) == len(runs), "invalid Development report run list")
    protocol = c.get("protocol", VERSION)
    require(protocol in (VERSION, SET_PROTOCOL, DISTRIBUTION_PROTOCOL), "unknown Baseline protocol")
    scope = c.get("scope", "development")
    if protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL) and set(c.get("report_runs", ())) & THINKING_PAIRS.keys():
        require(scope == TEST_SCOPE and not entries and set(c["report_runs"]) == set(THINKING_PAIRS),
                "Thinking Test requires a separate three-model configuration")
        return c
    if protocol == SET_PROTOCOL:
        require(not entries and set(c.get("report_runs", ())) in (set(ORIGINAL_SET_REPORT), set(SET_REPORT_METHODS)),
                "Set configuration requires a frozen six-method report list")
    require(protocol != DISTRIBUTION_PROTOCOL or not entries and set(c.get("report_runs", ())) == set(SET_REPORT_METHODS),
            "Distribution configuration requires the frozen six-model list")
    require(scope == "development" or scope == TEST_SCOPE and protocol in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL)
            and set(c.get("report_runs", ())) == set(SET_REPORT_METHODS), "invalid Independent Test setup")
    return c


def cloud_spec(c, run_id):
    return next((open_cloud_spec(r) for r in c.get("cloud_runs", []) if r["run_id"] == run_id), None)


def local_directory(c, run_id):
    key = LOCAL_MODELS.get(run_id)
    if key == BASELINE_MODEL:
        return c.get("model_directory")
    return c.get("local_model_directories", {}).get(key)


def run_root(c, run_id):
    cloud = cloud_spec(c, run_id)
    if isinstance(cloud, DeepSeekResponsesSpec):
        return safe_path(c["output_root"]) / run_id
    if c.get("protocol") in (SET_PROTOCOL, DISTRIBUTION_PROTOCOL) and (
            run_id in THINKING_PAIRS or set(c.get("report_runs", ())) == set(THINKING_PAIRS)):
        require(c.get("scope") == TEST_SCOPE and set(c.get("report_runs", ())) == set(THINKING_PAIRS)
                and run_id in THINKING_PAIRS and local_directory(c, run_id) is not None,
                "Thinking Run requires its separate Independent Test configuration")
        return safe_path(c["output_root"]) / run_id
    require(c.get("protocol") != SET_PROTOCOL or run_id in SET_CONDITIONS, "Set requires a local Raw condition")
    require(local_directory(c, run_id) is not None or cloud is not None, 'invalid run-id')
    require((c.get("scope") != TEST_SCOPE and c.get("protocol") != DISTRIBUTION_PROTOCOL)
            or run_id in SET_REPORT_METHODS, "run is outside the frozen model list")
    return safe_path(c['output_root'])/run_id


def configured_run(c, run_id, **kwargs):
    cloud = cloud_spec(c, run_id)
    protocol = cloud.protocol if isinstance(cloud, DeepSeekResponsesSpec) else c.get("protocol", VERSION)
    run = open_run(run_root(c, run_id), protocol=protocol, **kwargs)
    require((run.record["scope"] == TEST_SCOPE) == (c.get("scope") == TEST_SCOPE),
            "Run scope differs from configuration")
    return run


def keyed(values):
    result = {}
    for item in values:
        key,value = item.split('=',1)
        require(key not in result,'duplicate sealed run')
        result[key] = value
    return result


def prepare(c, args):
    from werewolf.tom_llm.deployment import baseline_root, profile
    root = run_root(c, args.run_id)
    cloud = cloud_spec(c, args.run_id)
    physical_limit = getattr(args, "physical_attempt_limit", None)
    require(physical_limit is None or isinstance(cloud, DeepSeekResponsesSpec),
            "physical attempt limit is specific to DeepSeek Responses")
    if isinstance(cloud, DeepSeekResponsesSpec):
        baseline_root(root)
        return prepare_run(root, run_id=args.run_id, split_path=safe_path(c["split"]),
                           collection=safe_path(c["collection"]), checkpoint=safe_path(c["checkpoint"]),
                           cloud_spec=cloud, smoke=args.smoke, request_limit=args.request_limit,
                           physical_attempt_limit=physical_limit, protocol=cloud.protocol, scope=TEST_SCOPE)
    if cloud is not None:
        baseline_root(root)
        return prepare_run(root, run_id=args.run_id, split_path=safe_path(c["split"]),
                           collection=safe_path(c["collection"]), checkpoint=safe_path(c["checkpoint"]),
                           smoke=args.smoke, cloud_spec=cloud, request_limit=getattr(args, "request_limit", None))
    require(getattr(args, "request_limit", None) is None, "request limit is only used for cloud runs")
    spec = ModelSpec(LOCAL_MODELS[args.run_id])
    runtime = profile(spec, root=root, model_directory=local_directory(c, args.run_id),
                      environment_prefix=c["environment_prefix"], gpu_uuid=c["gpu_uuid"],
                      execution=execution_settings(spec, args.run_id))
    return prepare_run(root, run_id=args.run_id, split_path=safe_path(c["split"]),
                       collection=safe_path(c["collection"]), checkpoint=safe_path(c["checkpoint"]),
                       smoke=args.smoke, runtime=runtime, protocol=c.get("protocol", VERSION),
                       scope=c.get("scope", "development"))


def execute(c, args):
    from werewolf.tom_llm.live_runner import HttpsTransport, Journal,run_lock,run_model,recover_received,read_predictions
    require(args.execute_live and sys.platform=='linux','explicit --execute-live on Ubuntu required')
    cloud = cloud_spec(c, args.run_id)
    responses = isinstance(cloud, DeepSeekResponsesSpec)
    replacement = getattr(args, "replacement_authorization", None)
    require(replacement is None or responses and args.resume,
            "replacement authorization requires an explicit DeepSeek Responses resume")
    fee_option = getattr(args, "max_fee_usd", None)
    if responses:
        from werewolf.tom_llm.api_smoke import (
            CREDENTIALS, _credential_transports, formal_fee_guard, formal_fee_limit, verify_formal_qualification,
        )

        require(getattr(args, "credentials", None) is None, "DeepSeek Responses uses its fixed protected credential file")
        limit = formal_fee_limit(fee_option)
        verify_formal_qualification(cloud)
    else:
        require(fee_option is None, "--max-fee-usd is specific to DeepSeek Responses")
    root = run_root(c, args.run_id)
    run = configured_run(c, args.run_id, check_source=replacement is None)
    require(run.record["mode"] == "live", "CPU/Mock Run cannot start a real model")
    require(cloud == run.spec if isinstance(run.spec, CloudSpec) else cloud is None,
            "Run provider differs from current configuration")
    if replacement is not None:
        from werewolf.tom_llm.multimodel import source_identity
        from werewolf.tom_llm.responses_recovery import read_authority

        authority = read_authority(run, replacement)
        require(formal_fee_limit(authority["fee_cap_usd"]) == limit
                and authority["resume_source"] == source_identity(), "replacement fee cap or Source drift")
    with run_lock(root):
        if (root/'seal').exists():
            seal, _ = read_predictions(run)
            return seal
        journal = Journal(run)
        require(args.resume or journal.sequence==0,'existing journal requires explicit --resume')
        if args.resume and journal.current == "received":
            recover_received(run, journal)
        require(not journal.summary()['blocked'] or replacement is not None and journal.current == "unknown",
                'unknown result; no restart/resend')
        if len(journal.rows)==run.record['request_count']:
            return run_model(run, None, resume=True, journal=journal, replacement_digest=replacement,
                             before_dispatch=formal_fee_guard(journal, limit) if replacement else None)
        if cloud is not None:
            from werewolf.tom_llm.multimodel import public_games
            from werewolf.tom_llm.selection import open_selection
            from werewolf.tom_llm.task import public_tasks

            if responses:
                split, selection = open_selection(safe_path(c["split"]), scope=TEST_SCOPE)
            else:
                split, selection = open_selection(safe_path(c["split"]), checkpoint=safe_path(c["checkpoint"]))
            expected = [task for _, prefixes in public_games(split, safe_path(c["collection"]), selection)
                        for task in public_tasks(prefixes, condition=cloud.key, history=cloud.record()["history"],
                                                 protocol=run.protocol if responses else None)]
            if run.record["scope"] == "smoke":
                smoke_keys = {(t["game_id"], t["boundary_id"], t["observer"]) for t in run.tasks}
                expected = [t for t in expected if (t["game_id"], t["boundary_id"], t["observer"]) in smoke_keys]
            require(selection == run.record["selection"] and expected == run.tasks,
                    "cloud tasks differ from the authorized public population")
            if responses:
                transports, _ = _credential_transports(CREDENTIALS, {cloud.key: cloud})
                return run_model(run, transports[cloud.key], resume=args.resume, journal=journal,
                                 before_dispatch=formal_fee_guard(journal, limit), replacement_digest=replacement)
            return run_model(run, HttpsTransport(run.spec, credentials=getattr(args, "credentials", None)),
                             resume=args.resume, journal=journal)
        from werewolf.tom_llm.service_manager import Service
        manager = Service(root=run.root,spec=run.spec,runtime=run.record['runtime'],
                          model_evidence=run.record['model_evidence'],
                          owner={'run_digest':run.artifact.manifest_digest})
        from werewolf.tom_llm.deployment import profile
        runtime = run.record['runtime']
        require(runtime==profile(run.spec,root=run.root,model_directory=runtime['argv_options']['model'],
            environment_prefix=runtime['environment_prefix'],gpu_uuid=runtime['gpu_uuid'],
            execution=run.record['execution']),'runtime settings drift')
        manager.start(execute=True)
        from werewolf.tom_llm.live_runner import HttpTransport
        transport = HttpTransport('http://127.0.0.1:'+str(run.record['runtime']['argv_options']['port']),
                                  alive_check=manager.guard, timeout=run.record['execution']['http_timeout_seconds'])
        try:
            result = run_model(run,transport,resume=args.resume,journal=journal)
        except BaseException as error:
            try:
                manager.stop(execute=True)
            except Exception as stop_error:
                error.add_note('Owned service stop needs review: '+str(stop_error))
            raise
        manager.stop(execute=True)
        return result


def dispatch(args):
    if args.operation == "api-smoke":
        from werewolf.tom_llm.api_smoke import preflight, prepare_smoke, readback, run_live_smoke

        require(args.credentials is None, "API Smoke uses its fixed protected credential file")
        if args.smoke_action == "run":
            return run_live_smoke(execute_live=args.execute_live, resume=args.resume)
        return {"preflight": preflight, "prepare": prepare_smoke, "readback": readback}[args.smoke_action]()
    c = load_config(args.config)
    if args.operation == "metadata":
        from werewolf.tom_llm.live_runner import HttpsTransport

        spec = cloud_spec(c, args.run_id)
        require(spec is not None, "metadata requires a configured cloud run id")
        require(not isinstance(spec, DeepSeekResponsesSpec),
                "DeepSeek Responses live requests require separate authorization")
        return HttpsTransport(spec, credentials=getattr(args, "credentials", None)).metadata()
    if args.operation == "report":
        from werewolf.tom_llm.baseline_analysis import HISTORICAL_SET_ROOT, HISTORICAL_SET_SEALS, analyze_runs
        if any(isinstance(open_cloud_spec(entry), DeepSeekResponsesSpec) for entry in c.get("cloud_runs", [])):
            from werewolf.tom_llm.baseline_analysis import analyze_deepseek_runs
            from werewolf.tom_llm.provider_semantics import DEEPSEEK_RESPONSES

            submitted = keyed(args.sealed_run)
            require(set(DEEPSEEK_RESPONSES) <= set(submitted), "both DeepSeek Prediction Seals are required")
            seals = {run_root(c, run_id): submitted.pop(run_id) for run_id in DEEPSEEK_RESPONSES}
            base = (getattr(args, "base_analysis", None), getattr(args, "base_analysis_digest", None))
            added = {}
            for label, protocol, path in (
                    ("thinking-set", SET_PROTOCOL, getattr(args, "thinking_set_config", None)),
                    ("thinking-distribution", DISTRIBUTION_PROTOCOL, getattr(args, "thinking_distribution_config", None))):
                if path is None:
                    continue
                config = load_config(path)
                require(config.get("protocol") == protocol and config.get("scope") == TEST_SCOPE
                        and set(config.get("report_runs", ())) == set(THINKING_PAIRS)
                        and all(config[k] == c[k] for k in ("split", "collection")), "Thinking configuration differs")
                for run_id in THINKING_PAIRS:
                    key = f"{label}/{run_id}"
                    if key in submitted:
                        added[run_root(config, run_id)] = (protocol, submitted.pop(key))
            require(not submitted and (all(base) if added else not any(base)),
                    "unknown Seal or missing 16-method Analysis anchor")
            return analyze_deepseek_runs(
                seals, safe_path(args.output),
                split_path=safe_path(c["split"]), collection=safe_path(c["collection"]),
                reference_path=safe_path(args.epoch35), reference_digest=args.epoch35_digest,
                expected_runs={run_id: cloud_spec(c, run_id) for run_id in DEEPSEEK_RESPONSES},
                thinking_runs=added, base_analysis=base if added else None)
        planned = c.get("report_runs", list(CONDITIONS))
        submitted = keyed(args.sealed_run)
        require(set(submitted) == set(planned), "provided seals differ from the configured report run list")
        if c.get("scope") == TEST_SCOPE and set(planned) == set(THINKING_PAIRS):
            from werewolf.tom_llm.baseline_analysis import analyze_thinking_runs

            return analyze_thinking_runs(
                {run_root(c, run_id): seal for run_id, seal in submitted.items()}, safe_path(args.output),
                split_path=safe_path(c["split"]), collection=safe_path(c["collection"]),
                reference_path=safe_path(args.epoch35), reference_digest=args.epoch35_digest, protocol=c["protocol"])
        scope = c.get("scope", "development")
        expansion = scope == "development" and c.get("protocol") == SET_PROTOCOL and set(planned) == set(SET_REPORT_METHODS)
        sealed = {(HISTORICAL_SET_ROOT / run_id if expansion and run_id in HISTORICAL_SET_SEALS else run_root(c, run_id)):
                  submitted[run_id] for run_id in planned}
        return analyze_runs(sealed, safe_path(args.output), split_path=safe_path(c["split"]),
                            collection=safe_path(c["collection"]), checkpoint=safe_path(c["checkpoint"]),
                            reference_path=safe_path(args.epoch35), reference_digest=args.epoch35_digest,
                            expected_runs={name: cloud_spec(c, name) for name in planned},
                            protocol=c.get("protocol", VERSION), scope=scope)
    if args.operation == "predict-epoch35":
        from werewolf.tom_llm.reference import predict_development_reference

        require(c.get("scope") != TEST_SCOPE, "Independent Test reuses the frozen Epoch 35 prediction Seal")
        return predict_development_reference(safe_path(c["split"]), safe_path(c["collection"]),
            safe_path(c["checkpoint"]), safe_path(args.temporal), safe_path(c["output_root"])/"epoch35",
            device=args.device)
    if args.operation == "prepare":
        return prepare(c, args).artifact
    if args.operation=='run':
        return execute(c,args)
    run = configured_run(c, args.run_id, with_tasks=False)
    from werewolf.tom_llm.service_manager import Service
    if args.operation=='stop':
        require(run.record['mode']=='live' and run.record["runtime"] is not None, 'owned local Run runtime required')
        return Service(root=run.root,spec=run.spec,runtime=run.record['runtime'],
                       model_evidence=run.record['model_evidence'],
                       owner={'run_digest':run.artifact.manifest_digest}).stop(execute=args.execute_live)
    from werewolf.tom_llm.live_runner import status
    result = status(run)
    if run.record['mode']=='live' and run.record["runtime"] is not None:
        result['service'] = Service(root=run.root,spec=run.spec,runtime=run.record['runtime'],
                                    model_evidence=run.record['model_evidence'],
                                    owner={'run_digest':run.artifact.manifest_digest}).status()
    return result


def invoke(args):
    result = dispatch(args)
    if hasattr(result,'manifest_digest'):
        result = {'path':str(result.path),'digest':result.manifest_digest}
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))
    return 0

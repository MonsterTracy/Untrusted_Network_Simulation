"""轻量配置编排；仅调用单一执行器和服务所有权模块。"""

import json
import sys

from werewolf.tom_llm.common import require,strict_json
from werewolf.tom_llm.experiment import safe_path,prepare_run,open_run
from werewolf.tom_llm.model_spec import BASELINE_MODEL, ModelSpec, execution_settings
from werewolf.tom_llm.prompt import CONDITIONS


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
    fields = {"output_root", "split", "collection", "checkpoint", "gpu_uuid", "model_directory", "environment_prefix"}
    require(type(c) is dict and set(c) == fields, "Development Baseline configuration fields differ")
    return c


def run_root(c, run_id):
    require(run_id in CONDITIONS, 'invalid run-id')
    return safe_path(c['output_root'])/run_id


def keyed(values):
    result = {}
    for item in values:
        key,value = item.split('=',1)
        require(key not in result,'duplicate sealed run')
        result[key] = value
    return result


def prepare(c, args):
    from werewolf.tom_llm.deployment import profile
    root = run_root(c, args.run_id)
    spec = ModelSpec(BASELINE_MODEL)
    runtime = profile(spec, root=root, model_directory=c["model_directory"],
                      environment_prefix=c["environment_prefix"], gpu_uuid=c["gpu_uuid"],
                      execution=execution_settings(spec, args.run_id))
    return prepare_run(root, run_id=args.run_id, split_path=safe_path(c["split"]),
                       collection=safe_path(c["collection"]), checkpoint=safe_path(c["checkpoint"]),
                       smoke=args.smoke, runtime=runtime)


def execute(c, args):
    from werewolf.tom_llm.live_runner import Journal,run_lock,run_model,recover_received,read_predictions
    from werewolf.tom_llm.service_manager import Service
    require(args.execute_live and sys.platform=='linux','explicit --execute-live on Ubuntu required')
    root = run_root(c, args.run_id)
    run = open_run(root, check_source=True)
    require(run.record["mode"] == "live", "CPU/Mock Run cannot start a real model")
    with run_lock(root):
        if (root/'seal').exists():
            seal, _ = read_predictions(run)
            return seal
        journal = Journal(run)
        require(args.resume or journal.sequence==0,'existing journal requires explicit --resume')
        recover_received(run,journal) if args.resume else None
        require(not journal.summary()['blocked'],'unknown result; no restart/resend')
        if len(journal.rows)==run.record['request_count']:
            return run_model(run,None,resume=True,journal=journal)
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
    c = load_config(args.config)
    if args.operation == "report":
        from werewolf.tom_llm.baseline_analysis import analyze_runs
        sealed = {run_root(c, run_id): value for run_id, value in keyed(args.sealed_run).items()}
        return analyze_runs(sealed, safe_path(args.output), split_path=safe_path(c["split"]),
                            collection=safe_path(c["collection"]), checkpoint=safe_path(c["checkpoint"]),
                            reference_path=safe_path(args.epoch35), reference_digest=args.epoch35_digest)
    if args.operation == "predict-epoch35":
        from werewolf.tom_llm.reference import predict_development_reference

        return predict_development_reference(safe_path(c["split"]), safe_path(c["collection"]),
            safe_path(c["checkpoint"]), safe_path(args.temporal), safe_path(c["output_root"])/"epoch35",
            device=args.device)
    if args.operation == "prepare":
        return prepare(c, args).artifact
    if args.operation=='run':
        return execute(c,args)
    run = open_run(run_root(c,args.run_id),with_tasks=False)
    from werewolf.tom_llm.service_manager import Service
    if args.operation=='stop':
        require(run.record['mode']=='live','real Run runtime required')
        return Service(root=run.root,spec=run.spec,runtime=run.record['runtime'],
                       model_evidence=run.record['model_evidence'],
                       owner={'run_digest':run.artifact.manifest_digest}).stop(execute=args.execute_live)
    from werewolf.tom_llm.live_runner import status
    result = status(run)
    if run.record['mode']=='live':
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

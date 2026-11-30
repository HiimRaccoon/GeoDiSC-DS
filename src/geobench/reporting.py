"""Recompute locked predictions and aggregate exactly three official seeds."""
import csv
import io
import json
from pathlib import Path
import numpy as np
from .artifacts import publish_records,sha256_file,verify_lock
from .bindings import CONDITIONS,SEEDS,encoded
from .evaluation import prediction_exports,csv_bytes,official_checkpoint
from .metrics import aggregate_seeds,format_aggregate,format_percentage

OVERALL=('macro_f1','top1_accuracy','top5_accuracy','weighted_f1','balanced_accuracy')


def generation_exposure(root,pool_lock):
    root=Path(root);result=[];pending=list(pool_lock['dependencies']);seen=set()
    while pending:
        dep=pending.pop()
        if dep in seen or not dep.startswith(('pools/','augmentation/')):continue
        seen.add(dep);dependency=verify_lock(root/dep,boundary=root);pending.extend(dependency['dependencies'])
        if 'candidates.jsonl' in dependency['files']:
            decisions=[json.loads(line) for line in (root/dep).with_name('candidates.jsonl').read_text().splitlines()]
            result.append({'lock':dep,'attempts':sum(row.get('status') in ('accepted','rejected','blocked') for row in decisions),
                'accepted':sum(row.get('status')=='accepted' for row in decisions),'rejected':sum(row.get('status')=='rejected' for row in decisions),
                'shortage':sum(row.get('status')=='shortage' for row in decisions)})
    return sorted(result,key=lambda row:row['lock'])


def cross_variant_duplicates(root,pool_paths):
    """Informational final audit also covers pools published concurrently."""
    root=Path(root);indexes={'sha256':{},'decoded_pixel_sha256':{}};matches={}
    for pool in sorted(set(pool_paths)):
        path=root/pool;lock=verify_lock(path,boundary=root)
        if 'manifest.csv' not in lock['files']:continue
        with path.with_name('manifest.csv').open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
        for row in rows:
            if row.get('sample_type')!='final_synthetic':continue
            item={'pool':pool,'image_id':row['image_id'],'class_id':int(row['class_id'])}
            for field,index in indexes.items():
                digest=row.get(field)
                if not digest:raise ValueError('missing final-synthetic duplicate audit hash')
                for previous in index.get(digest,[]):
                    if previous['pool']==pool:continue
                    key=(previous['pool'],previous['image_id'],pool,row['image_id'])
                    match=matches.setdefault(key,{'left':previous,'right':item,'file_match':False,'pixel_match':False})
                    match['file_match' if field=='sha256' else 'pixel_match']=True
                index.setdefault(digest,[]).append(item)
    return [matches[key] for key in sorted(matches)]


def report(root,*,owner_token):
    root=Path(root).resolve();deps={};per_seed=[];values={};support={};class_values={};provenance=[];strengths=set();pool_paths=set()
    for condition in CONDITIONS:
        for seed in SEEDS:
            run_id=f'{condition}/{seed}'
            descriptor,source,authority,best,identity=official_checkpoint(root,run_id)
            if 'strength' in descriptor['dependencies']:
                selected=root/descriptor['dependencies']['strength']['path'];verify_lock(selected,boundary=root)
                strengths.add(json.loads(selected.with_name('selected_strength.json').read_text())['selected_strength'])
            if source!=authority:raise ValueError('official results must use independently trained official checkpoints')
            target=root/f'runs/{condition}/seed_{seed}';path=target/'evaluation_lock.json'
            lock=verify_lock(path,boundary=root);deps[path.relative_to(root).as_posix()]=sha256_file(path)
            if lock['dependencies'].get(authority.relative_to(root).as_posix())!=sha256_file(authority):
                raise ValueError('evaluation authority dependency mismatch')
            metadata=json.loads((target/'evaluation_metadata.json').read_text())
            if metadata['run_id']!=run_id or metadata['checkpoint_sha256']!=sha256_file(source.parent/'best_checkpoint.pt'):
                raise ValueError('evaluation checkpoint identity mismatch')
            data=root/descriptor['dependencies']['data']['path'];verify_lock(data,boundary=root)
            def read(name):
                with (data.parent/name).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
            classes=read('class_groups.csv');groups={name:[int(r['class_id']) for r in classes if r['group']==name] for name in ('head','medium','extreme-tail')}
            recorded=json.loads((target/'metrics.json').read_text())
            for split in ('val','test'):
                rows=sorted(read(split+'.csv'),key=lambda r:(int(r['class_id']),r['relative_path']))
                logits=np.load(target/f'logits_{split}.npy',allow_pickle=False)
                exports,metrics=prediction_exports(rows,logits,groups,classes)
                for kind,content in exports.items():
                    filename=f'{kind}_{split}.{"npy" if kind=="logits" else "csv"}'
                    if filename not in lock['files'] or (target/filename).read_bytes()!=content:
                        raise ValueError('prediction recomputation mismatch')
                if recorded['validation' if split=='val' else 'test']!=metrics:
                    raise ValueError('stored metrics differ from raw predictions')
                current={'samples':len(rows),'output_classes':124,'supports':[r['support'] for r in metrics['per_class']],
                         'evaluated_class_ids':[i for i,r in enumerate(metrics['per_class']) if r['evaluable']],
                         'groups':{g:{key:v[key] for key in ('support','num_evaluable_classes')} for g,v in metrics['groups'].items()},
                         'classes':classes,'class_groups_sha256':sha256_file(data.parent/'class_groups.csv'),
                         'manifest_sha256':sha256_file(data.parent/(split+'.csv'))}
                if split in support and support[split]!=current: raise ValueError('evaluation supports differ across official runs')
                support[split]=current
                scopes={'overall':{key:metrics[key] for key in OVERALL},**{
                    group:{key:result[key] for key in ('macro_f1','macro_recall')} for group,result in metrics['groups'].items()}}
                for scope,results in scopes.items():
                    for metric,value in results.items():
                        key=(condition,split,scope,metric)
                        values.setdefault(key,[]).append({'seed':seed,'value':value})
                        per_seed.append({'condition':condition,'seed':seed,'split':split,'scope':scope,'metric':metric,'value':value,
                            'support':metrics['support'] if scope=='overall' else metrics['groups'][scope]['support'],
                            'evaluated_classes':metrics['num_evaluable_classes'] if scope=='overall' else metrics['groups'][scope]['num_evaluable_classes'],
                            'selected_epoch':best['epoch'],'checkpoint_sha256':metadata['checkpoint_sha256'],'source':identity})
                for c,result in enumerate(metrics['per_class']):
                    for metric in ('f1','recall'):
                        class_values.setdefault((condition,split,c,metric),[]).append({'seed':seed,'value':result[metric]})
            provenance.append({'run_id':run_id,'selected_epoch':best['epoch'],'source_lock':source.relative_to(root).as_posix(),
                               'evaluation_lock':path.relative_to(root).as_posix(),'dependencies':descriptor['dependencies'],
                               'evaluation_history':metadata.get('execution_history',[])})
            if (source.parent/'run_metadata.json').exists():
                provenance[-1]['training_history']=json.loads((source.parent/'run_metadata.json').read_text()).get('execution_history',[])
            pool_path=root/descriptor['dependencies']['pool']['path'];pool_lock=verify_lock(pool_path,boundary=root)
            pool_paths.add(pool_path.relative_to(root).as_posix())
            if 'pool.json' in pool_lock['files']:
                provenance[-1]['pool_summary']=json.loads((pool_path.parent/'pool.json').read_text())
            history_path=source.parent/'history.json'
            if history_path.exists():
                history=json.loads(history_path.read_text())
                provenance[-1]['training_exposure']={'epochs':len(history),'committed_samples':sum(row.get('samples',0) for row in history),
                    'optimizer_steps':sum(row.get('optimizer_steps',0) for row in history)}
            provenance[-1]['generation_exposure']=generation_exposure(root,pool_lock)
    aggregate=[]
    for (condition,split,scope,metric),records in values.items():
        aggregate.append({'condition':condition,'split':split,'scope':scope,'metric':metric,
                          'seeds':records,**aggregate_seeds(records)})
    per_class=[]
    for (condition,split,c,metric),records in class_values.items():
        summary=aggregate_seeds(records)
        info=next(row for row in support[split]['classes'] if int(row['class_id'])==c)
        per_class.append({'condition':condition,'split':split,'class_id':c,'class_name':info['class_name'],'group':info['group'],
                          'n_original':info['n_original'],'n_train':info['n_train'],'singleton':info['singleton'],'metric':metric,
                          'support':support[split]['supports'][c],**summary,'display':format_aggregate(summary)})
    def comparison(aliases):
        rows=[]
        for alias,condition in aliases:
            for item in aggregate:
                if item['condition']==condition and item['split']=='test':
                    rows.append({'alias':alias,'condition':condition,'scope':item['scope'],'metric':item['metric'],
                                 'evaluated_classes':len(support['test']['evaluated_class_ids']) if item['scope']=='overall' else support['test']['groups'][item['scope']]['num_evaluable_classes'],
                                 'real_support':support['test']['samples'] if item['scope']=='overall' else support['test']['groups'][item['scope']]['support'],
                                 'display_percent':format_aggregate(item)})
        return csv_bytes(rows,list(rows[0]))
    main=comparison([(c,c) for c in ('E0','E1E2','E3-A4')])
    ablation=comparison([('Base','E1E2'),*[(f'A{i}',f'E3-A{i}') for i in range(1,5)]])
    if len(strengths)>1:raise ValueError('official conditions disagree on selected strength')
    text=['# GeoDiSC-DS benchmark report','',
          'RQ1 compares E0 with E1E2. RQ2 compares E1E2 with E3-A4. Overall Macro F1 is the primary metric.',
          'Results retain three seeds and sample standard deviations. Unsupported classes have N/A scores.',
          'Official identities: 18. Unique classifier executions: 21 = 3 seed-2027 tuning runs + 18 official runs, excluding retries.',
          'Validation and test use fixed real manifests. Singleton classes remain in the classifier output space.',
          'Main and ablation tables share E1E2/Base and A4 artifacts; no extra test executions are introduced.','',
          '| Condition | Test Macro F1 (%) |','|---|---|']
    for item in aggregate:
        if item['split']=='test' and item['scope']=='overall' and item['metric']=='macro_f1':
            text.append(f'| {item["condition"]} | {format_aggregate(item)} |')
    text += ['','Tuning checkpoints are validation-only and never tested or promoted. All six official conditions train independently with seeds 42, 123 and 2026.',
             f'Shared selected strength: {next(iter(strengths)) if strengths else "not supplied by this artifact fixture"}.']
    def markdown_comparison(title,data):
        rows=list(csv.DictReader(io.StringIO(data.decode())))
        text.extend(['',f'## {title}','','| Variant | Scope | Metric | Evaluated classes | Real support | Mean ± sample std (%) |',
                     '|---|---|---|---:|---:|---|'])
        text.extend(f'| {r["alias"]} | {r["scope"]} | {r["metric"]} | {r["evaluated_classes"]} | {r["real_support"]} | {r["display_percent"]} |' for r in rows)
    markdown_comparison('Main comparison: E0, E1E2, E3-A4',main)
    markdown_comparison('Cumulative ablation: Base, A1, A2, A3, A4',ablation)
    text += ['','## Per-seed appendix','','| Condition | Seed | Split | Scope | Metric | Value (%) | Epoch | Checkpoint |',
             '|---|---:|---|---|---|---:|---:|---|']
    text.extend(f'| {r["condition"]} | {r["seed"]} | {r["split"]} | {r["scope"]} | {r["metric"]} | {format_percentage(r["value"])} | {r["selected_epoch"]} | {r["checkpoint_sha256"]} |' for r in per_seed)
    text += ['','Per-class F1/Recall, support, groups and singleton flags for all 124 output labels are retained in [per_class_comparison.csv](per_class_comparison.csv).']
    text += ['','## Evidence','', 'See evaluation_support.json, per_seed_metrics.csv, aggregate_metrics.json, main_comparison.csv, ablation_comparison.csv and per_class_comparison.csv.']
    text += ['','## Real evaluation support','', '| Split | Samples | Evaluated classes |','|---|---:|---:|']
    for split,value in support.items():text.append(f'| {split} | {value["samples"]} | {len(value["evaluated_class_ids"])} |')
    text += ['','## Exposure and provenance','',
             'The aggregate provenance records retain every official dependency, pool summary, committed optimizer/sample counts and available generation attempt ledgers. These diagnostics are not additional classifier metrics.',
             'Shared initialization/runtime and data hashes are recorded per run. A4 points to the canonical A3 pool; cached reference/mining dependencies remain fixed.',
             'Geo adaptations follow E3 specification G08: population-statistic condition rescaling, decreasing active time, CFG-combined positive CHW squared distance, native SD1.5 img2img, DINOv3 reference mining and same-class Mixup. This is not a claim of numerical parity with the pinned upstream DiSC-DS implementation.',
             'Limitations: only supported classes enter macro averages, singleton classes can lack evaluation support, and three-seed sample variability is not a guarantee of geographic generalization.']
    for entry in provenance:
        relative=entry['evaluation_lock'].removesuffix('evaluation_lock.json')
        text.append(f'- {entry["run_id"]}: epoch {entry["selected_epoch"]}; [validation confusion](../{relative}confusion_matrix_val.csv), [test confusion](../{relative}confusion_matrix_test.csv).')
        for phase,key in (('training','training_history'),('evaluation','evaluation_history')):
            events=entry.get(key,[])
            text.append(f'  {phase}: {sum(r["event"]=="failure" for r in events)} failures; {sum(r["event"]=="resume" for r in events)} resume events. Source versions and dependency hashes are retained in aggregate_metrics.json.')
    text += ['','## Deployment verification history','']
    inspections=[]
    for path in sorted((root/'deployment/preflight').rglob('lock.json')):
        receipt=verify_lock(path,boundary=root)
        if receipt['identity']=='deployment-preflight':
            record=json.loads((path.parent/'preflight.json').read_text())
            inspections.append({'path':path.relative_to(root).as_posix(),'sha256':sha256_file(path),'verification':record['verification']})
            deps[path.relative_to(root).as_posix()]=sha256_file(path)
    if inspections:
        for item in inspections:text.append(f'- [{item["path"]}](../{item["path"]}): '+json.dumps(item['verification'],sort_keys=True))
    else:text.append('No locked deployment verification report was supplied. Pending V gates are not inferred from classifier scores or local fixture success.')
    duplicates=cross_variant_duplicates(root,pool_paths)
    text+=['',f'Cross-variant final-image exact duplicate pairs: {len(duplicates)}. These are logged without rejection in cross_variant_duplicates.json; shared real/E1 rows and the A3/A4 pool alias are excluded.']
    contents={'cross_variant_duplicates.json':encoded(duplicates),
        'evaluation_support.json':encoded(support),'per_seed_metrics.csv':csv_bytes(per_seed,list(per_seed[0])),
        'aggregate_metrics.json':encoded({'results':aggregate,'provenance':provenance,'verification_history':inspections}),
        'main_comparison.csv':main,'ablation_comparison.csv':ablation,
        'per_class_comparison.csv':csv_bytes(per_class,list(per_class[0])), 'final_report.md':('\n'.join(text)+'\n').encode()}
    return publish_records(root,'reports','benchmark-report',contents,deps,owner_token=owner_token,lock_name='report_lock.json')

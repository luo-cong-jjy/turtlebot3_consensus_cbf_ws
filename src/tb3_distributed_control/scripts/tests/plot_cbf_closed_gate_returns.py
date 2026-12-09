#!/usr/bin/env python3
"""Aggregate original-model return witnesses, not causal time savings."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_above(root,suffix):
    return next(p/suffix for p in [root.resolve(),*root.resolve().parents] if (p/suffix).exists())


def build(results,output,input_manifest=None,chain_root=None,chain_manifest=None):
    results=Path(results);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if input_manifest is None:input_manifest=find_above(results,Path('阶段成果归档/2026-12-08_回归曲率前馈验证/保护清单.json'))
    if chain_manifest is None:chain_manifest=find_above(results,Path('阶段成果归档/2026-12-08_回归耗时分解/保护清单.json'))
    if chain_root is None:chain_root=find_above(results,Path('四脚本对比证据/回归耗时分解_2026-12-08/results'))
    manifest=json.loads(Path(input_manifest).read_text())['files'];cm=json.loads(Path(chain_manifest).read_text())['files']
    totals=Counter();report={};input_hashes={};chain_counts=defaultdict(float);chain_hashes={};episodes=[];persistent=0;maxdiff=0.
    cases=sorted(results.glob('*/summary.json'));assert len(cases)==7
    for p in cases:
        case=p.parent.name;s=json.loads(p.read_text());a=json.loads((p.parent/'candidates.json').read_text());closed=[r for r in a if r['kind']=='closed']
        for f,sha in s['input_sha256'].items():assert manifest['全部验证/'+case+'/'+Path(f).name]['sha256']==sha;input_hashes[f]=sha
        assert s['positive_control_count_matches'] and s['numpy_native_max_difference']<1e-10;maxdiff=max(maxdiff,s['numpy_native_max_difference'])
        totals['open_controls']+=s['positive_controls'];totals['native_numpy_checks']+=s['native_numpy_comparison_inputs']
        totals['closed_snapshots']+=len(closed);totals['with_witness']+=sum(r['model_qualified_count']>0 for r in closed);totals['with_nonnegative_witness']+=sum(r['nonnegative_witness_count']>0 for r in closed)
        byrobot=defaultdict(list)
        for r in closed:
            byrobot[r['robot']].append(r)
            totals['all_three_external_preview_fail']+=all(not c['screens']['external_preview'] for c in r['candidates'])
            for c in r['candidates']:
                totals['closed_candidates']+=1;totals['qualified_candidates']+=c['model_qualified'];totals['qualified_nonnegative_candidates']+=c['qualified_with_nonnegative_nodes']
                for name,valid in c['screens'].items():
                    if not valid:totals['candidate_fail_'+name]+=1
                for kind in ['peer','external']:
                    if c[kind+'_dcbf_min_residual'] is not None and c[kind+'_dcbf_min_residual']<-2e-6:totals['candidate_fail_'+kind+'_hard_dcbf']+=1
                if c['local_screen_qualified'] and not c['original_validator_qualified']:totals['candidate_fail_validator_only']+=1
        for robot,rr in byrobot.items():
            rr.sort(key=lambda r:r['source_sequence']);episode=[];previous=None
            for r in rr:
                valid={c['duration'] for c in r['candidates'] if c['qualified_with_nonnegative_nodes']}
                before={c['duration'] for c in previous['candidates'] if c['qualified_with_nonnegative_nodes']} if previous else set()
                consecutive=bool(valid and previous and before and r['source_sequence']==previous['source_sequence']+1 and 0<r['time']-previous['time']<=.15+1e-8)
                if consecutive and valid & before:persistent+=1
                if valid:
                    if not consecutive and episode:episodes.append(dict(case=case,robot=robot,points=len(episode),start=episode[0]['time'],end=episode[-1]['time']));episode=[]
                    episode.append(r)
                elif episode:episodes.append(dict(case=case,robot=robot,points=len(episode),start=episode[0]['time'],end=episode[-1]['time']));episode=[]
                previous=r
            if episode:episodes.append(dict(case=case,robot=robot,points=len(episode),start=episode[0]['time'],end=episode[-1]['time']))
        chain_file=Path(chain_root)/case/'support_chains.json';raw=chain_file.read_bytes();sha=hashlib.sha256(raw).hexdigest();assert cm['全部诊断/results/'+case+'/support_chains.json']['sha256']==sha;chain_hashes[str(chain_file.resolve())]=sha
        idx={(r['robot'],r['source_sequence']):r for r in closed};casechain=defaultdict(float)
        for c in json.loads(raw):
            if not c['receiver_has_local_witness'] or c['source_gate_eligible'] is not False:continue
            r=idx.get((c['source'],c['source_sequence']));label='source_not_assessed' if r is None else 'source_with_model_witness' if r['nonnegative_witness_count'] else 'source_without_model_witness'
            chain_counts[label]+=c['seconds'];casechain[label]+=c['seconds']
        durations=Counter()
        for robot in s['robots'].values():
            assert abs(sum(robot['recorded_context_seconds'].values())-35)<1e-6
            durations.update(robot['recorded_context_seconds'])
        totals['source_closed_witness_robot_seconds']+=durations['closed_with_witness'];totals['source_closed_without_witness_robot_seconds']+=durations['closed_without_witness']
        report[case]=dict(closed=s['closed_samples'],witness=s['closed_with_model_witness'],positive_controls=s['positive_controls'],source_context_robot_seconds=dict(durations),mapped_ready_support_robot_seconds=dict(casechain))
    summary=dict(cases=len(cases),totals=dict(totals),with_witness_snapshot_fraction=totals['with_witness']/totals['closed_snapshots'],original_open_control_counts_all_match=True,numpy_native_max_difference=maxdiff,input_files_matched=len(input_hashes),support_chain_files_matched=len(chain_hashes),source_input_sha256=input_hashes,support_chain_sha256=chain_hashes,per_case=report,snapshot_episodes=episodes,same_duration_qualified_on_consecutive_source_pairs=persistent,mapped_ready_support_source_closed_robot_seconds=dict(chain_counts),
        scope='Offline three-duration bank on recorded compensated source inputs. 8s external means/held axes soft preview, 1s hard constraints including peers. No new closed-loop trajectory or foreground state revalidation. Multiple constraints may fail simultaneously; percentages are not probabilities or exhaustive infeasibility. Receiver robot-seconds mapped to a source witness are not saved time. Consecutive source inputs are original-history snapshots, not a single executed alternative trajectory.')
    (output/'aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    labels=[p.parent.name.replace('V2_r016_','') for p in cases];x=np.arange(len(cases));fig,ax=plt.subplots(figsize=(10,4.5),constrained_layout=True)
    for j,p in enumerate(cases):
        r=report[p.parent.name];ax.bar(j,r['closed'],color='#dddddd');ax.bar(j,r['witness'],color='#009e73');ax.text(j,r['closed']+4,f"{r['witness']}/{r['closed']}",ha='center',fontsize=8)
    ax.set_xticks(x);ax.set_xticklabels(labels,rotation=20,ha='right');ax.set_ylabel('Closed-gate source snapshots');ax.set_title('Original model qualification: tested (grey), at least one witness (green)');fig.savefig(output/'closed_gate_witness_counts.png',dpi=180);plt.close(fig)
    rr=json.loads((results/'V2_r016_over211/candidates.json').read_text());fig,ax=plt.subplots(figsize=(12,4.5),constrained_layout=True)
    legend={}
    for r in rr:
        if r['kind']=='closed':label='Closed gate: model witness' if r['nonnegative_witness_count'] else 'Closed gate: no witness';color='#009e73' if r['nonnegative_witness_count'] else '#e69f00'
        else:label='Original gate open';color='#0072b2'
        obj=ax.scatter(r['time'],r['robot'],s=12,c=color);legend[label]=obj
    ax.set_xlim(4,39);ax.set_yticks(range(5));ax.set_yticklabels([f'Robot {i}' for i in range(5)]);ax.invert_yaxis();ax.set_xlabel('Recorded source input time (s)');ax.set_title('Enabled overtaking211: original-history source snapshots, not executed counterfactual');ax.legend(legend.values(),legend.keys(),fontsize=8,loc='upper left',bbox_to_anchor=(1,1));fig.savefig(output/'closed_gate_opportunity_timeline.png',dpi=180);plt.close(fig)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--output',required=True);p.add_argument('--input-manifest');p.add_argument('--chain-root');p.add_argument('--chain-manifest');a=p.parse_args();r=build(a.results,a.output,a.input_manifest,a.chain_root,a.chain_manifest);print(json.dumps({k:v for k,v in r.items() if k not in ('source_input_sha256','support_chain_sha256','snapshot_episodes','per_case')},indent=2))

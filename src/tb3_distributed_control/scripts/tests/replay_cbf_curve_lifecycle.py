#!/usr/bin/env python3
"""Frozen-input full-run reference replay, never a new closed-loop experiment."""
import argparse,hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2];sys.path[:0]=[str(P/'scripts'),str(P/'纯仿真代码')]
import mpc_dcbf_cached_solver as core


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    manifest=json.loads((a.directory/'run_manifest.json').read_text())
    assert json.loads((a.directory/'exit_status.json').read_text())['experiment_completed'] and manifest['duration']==180.
    a.output.mkdir(parents=True,exist_ok=False);report={};examples=[]
    with (a.output/'decisions.jsonl').open('w') as output:
        for i in range(5):
            seen=set();memory={};counts=Counter();ms=[];first_fault=None
            for line in (a.directory/('tb3_'+str(i)+'_solver_trace.jsonl')).open():
                r=json.loads(line);local=r['manager']['local_worker'];w=local.get('record',{})
                if not 0<=r['trajectory_time']<=180:continue
                seq=local.get('sequence');s=w.get('input_snapshot')
                if r['status']=='solver_failed_stop' and first_fault is None:first_fault=r
                if not s or seq in seen:continue
                seen.add(seq);cfg=dict(s['config'],curved_lifecycle=True,backup_increment_boundaries=True)
                core.warm_spatial_rollouts(cfg)
                state=np.array(s['state']);goals=np.array(s['goals']);previous=np.array(s['previous'])
                memory.update(progress_previous=previous,progress_bounds=s['bounds'],intent_sequence=seq)
                begin=time.perf_counter()
                core.continuous_guidance(state,goals,s['obstacles'],cfg,memory)
                ms.append(1000*(time.perf_counter()-begin))
                sp=memory.get('spatial_summary',{});intent=memory.get('intent_summary',{});packet=memory.get('intent_proposal')
                counts['inputs']+=1;counts['mode_'+str(sp.get('mode'))]+=1
                active=bool(packet and packet[6]);counts['active_requests']+=active
                if active:
                    assert memory.get('spatial_request_valid') and sp['request_qualification']['valid']
                    counts['qualified_active_requests']+=1
                    counts['request_only_peer_blocked']+=sp.get('mode')=='request_peer_space'
                plan=memory.get('progress_plan')
                if plan is not None:
                    checker=core.make_validation_problem(cfg)
                    assert checker.validate(plan,state,s['obstacles'],s['bounds'],previous)
                    counts['original_hard_validated_prefixes']+=1
                oldsp=w.get('spatial_pass',{});target=sp.get('target_offset');gate=sp.get('activation',{})
                if sp.get('mode')=='side_shift_hold' and target is not None:
                    focus=next((v for v in gate.get('obstacles',[]) if v['name']==sp.get('obstacle')),None)
                    if focus and focus.get('predicted_trigger_distance',0.)>.11:
                        counts['outward_clear_two_second_focus']+=1
                        counts['outward_clear_large_target']+=abs(target)>.5
                if oldsp.get('mode')=='no_valid_spatial_reference' and w.get('intent_proposal',[0]*7)[6] and not active:counts['old_invalid_active_now_withdrawn']+=1
                row=dict(robot=i,time=r['trajectory_time'],sequence=seq,mode=sp.get('mode'),
                    focus=sp.get('obstacle'),target=target,lifecycle=sp.get('lifecycle'),
                    request_qualification=sp.get('request_qualification'),active_request=active,
                    intent_mode=intent.get('mode'),adopted_reference=bool(intent.get('adopted_reference')),
                    original_hard_plan_checked=plan is not None,reference_wall_ms=ms[-1])
                output.write(json.dumps(row)+'\n')
                if i in (0,2) and 79.9<r['trajectory_time']<80.2:examples.append(row)
            fallback={}
            if first_fault is not None:
                s=first_fault['manager']['input_snapshot'];x=np.array(s['state']);g=np.array(s['goals']);previous=np.array(s['previous']);original_cfg=s['config']
                raw=s.get('guidance');guide=(np.array(raw['vectors']),raw['level'],np.array(raw['headings'])) if raw else (np.zeros((original_cfg['horizon'],2)),0.)
                for name,enabled in [('original_grid',False),('intersection_edges',True)]:
                    cfg=dict(original_cfg,backup_increment_boundaries=enabled);manager=core.MPCSolverManager.__new__(core.MPCSolverManager);manager.config=cfg
                    checker=core.make_validation_problem(cfg);start=time.perf_counter()
                    candidate,checked,valid=manager._screen_backup(checker,x,g,s['obstacles'],s['bounds'],previous,
                        np.zeros((cfg['horizon'],2)),np.tile(previous,(cfg['horizon'],1)),guide,start+1.)
                    row=dict(found=candidate is not None,checked=checked,first_step_valid=valid,wall_ms=1000*(time.perf_counter()-start))
                    if candidate is not None:
                        u=candidate['controls'][:1];states=core.rollout(x,u,cfg['dt'])
                        short=dict(controls=u,states=states,plan_controls=np.zeros_like(u))
                        assert checker.validate(short,x,s['obstacles'],s['bounds'],previous,one_step=True)
                        row.update(command=u[0].tolist(),successor=candidate.get('successor_witness'),validated_steps=candidate['validated_steps'])
                    fallback[name]=row
            report[str(i)]=dict(counts=counts,reference_wall_ms=dict(mean=float(np.mean(ms)),p95=float(np.percentile(ms,95)),maximum=max(ms)),first_fault_fallback=fallback)
            (a.output/('robot_'+str(i)+'_checkpoint.json')).write_text(json.dumps(report[str(i)],indent=2)+'\n')
            print('robot',i,json.dumps(report[str(i)]),flush=True)
    source_files=[Path(__file__).resolve(),P/'纯仿真代码/mpc_dcbf_cached_solver.py',P/'纯仿真代码/mpc_dcbf_curve_reference.py',P/'纯仿真代码/mpc_dcbf_curve_lifecycle.py']
    result=dict(source=str(a.directory.resolve()),source_commit=manifest['source_commit'],robots=report,
        analysis_source_sha256={str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        examples_80_seconds=examples,
        limits='All recorded ego states, incoming peer requests and obstacle forecasts are unchanged. Local reference memory advances through these frozen inputs; peers do not react to the counterfactual. No new NLP, Gazebo run, physical safety or closed-loop improvement claim. Timings exclude graph warm-up and use no online preview deadline; first-fault fallback uses 1s diagnostic budget.')
    (a.output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

"""Prefer already qualified outbound references with measured update reserve."""
import numpy as np


def prefer_update_reserve(valid,preserved,assessment):
    valid=np.asarray(valid,bool);preserved=np.asarray(preserved,bool)
    detail=dict(enabled=True,assessed=bool(assessment.get('assessed')),applied=False,
                qualified_before=int(valid.sum()),scope='Soft ranking preference from the previous forecast update; not a future error bound')
    if not assessment.get('assessed'):
        detail['reason']=assessment.get('reason','unassessed')
        return valid.copy(),detail
    reserved=np.asarray(assessment['reserved_min_h'],float)
    if reserved.shape!=valid.shape or preserved.shape!=valid.shape or not np.isfinite(reserved).all():
        raise ValueError('Invalid candidate update assessment')
    # Same existing 1cm soft preview floor. Never add a rejected candidate or
    # alter hard safety/input tolerances. Preserve nominal/return decisions.
    preferred=valid&~preserved&(reserved>=.01)
    detail.update(reserved_min_h=reserved.tolist(),outbound_preferred=int(preferred.sum()))
    if preferred.any():
        result=valid&(preferred|preserved);detail['applied']=bool(np.any(result!=valid))
    else:
        result=valid.copy();detail['reason']='no_qualified_alternative_with_update_reserve'
    detail['qualified_after']=int(result.sum())
    return result,detail

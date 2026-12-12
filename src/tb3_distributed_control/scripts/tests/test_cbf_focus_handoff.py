from pathlib import Path
import sys,copy,unittest
import numpy as np
PACKAGE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(PACKAGE/'scripts'),str(PACKAGE/'纯仿真代码')]
from cbf_mpc_core import default_config
from mpc_dcbf_cached_solver import return_focus_handoff


def inputs():
    cfg=default_config();cfg.update(spatial_focus_handoff=True,spatial_activation_threshold=.22,spatial_activation_preview_seconds=2.,delta_limit=True)
    state=np.zeros(3);goals=np.zeros((11,3));goals[:,0]=.012*np.arange(11)
    def obs(name,x):return dict(name=name,center=[x,0],a=.2,b=.2,theta=0.)
    return cfg,state,goals,[obs('old',-1.),obs('new',.5)],dict(progress_previous=np.array([.12,0]),progress_bounds=[-.22,.22]),dict(name='old',returning=True)


class FocusHandoffTests(unittest.TestCase):
    def test_cleared_returning_target_yields_to_triggered_nearer_target(self):
        cfg,s,g,o,m,old=inputs();before=copy.deepcopy(o);r=return_focus_handoff(s,g,o,cfg,m,old)
        self.assertEqual(r['from_obstacle'],'old');self.assertEqual(r['to_obstacle'],'new');self.assertTrue(r['activation']['triggered']);self.assertEqual(o,before)

    def test_disabled_single_actor_and_outward_phases_do_not_switch(self):
        cfg,s,g,o,m,old=inputs()
        for config,obs,phase in [(dict(cfg,spatial_focus_handoff=False),o,old),(cfg,o[:1],old),(cfg,o,dict(old,returning=False))]:
            self.assertIsNone(return_focus_handoff(s,g,obs,config,m,phase))

    def test_hysteresis_and_old_target_clearance_are_required(self):
        cfg,s,g,o,m,old=inputs();o[0]['center']=[.65,0];o[1]['center']=[.62,0]
        self.assertIsNone(return_focus_handoff(s,g,o,cfg,m,old))
        o[0]['center']=[.4,0];o[1]['center']=[.35,0]
        self.assertIsNone(return_focus_handoff(s,g,o,cfg,m,old))

    def test_peer_and_untriggered_far_targets_cannot_take_focus(self):
        cfg,s,g,o,m,old=inputs();o[1]['peer']=True
        self.assertIsNone(return_focus_handoff(s,g,o,cfg,m,old))
        o[1].pop('peer');o[0]['center']=[-4,0];o[1]['center']=[3.,0]
        self.assertIsNone(return_focus_handoff(s,g,o,cfg,m,old))

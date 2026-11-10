"""S2 tests load the actual new module without importing the CARLA registry."""
import copy
import importlib.util
import json
import unittest

import torch
import yaml
from s1_support import ROOT, FIX, make_policy, fixture, norm, paper_band_oracle, run_reference

path = ROOT/'frea/scenario/scenario_policy/rl/boundary_objectives.py'
spec = importlib.util.spec_from_file_location('s2_boundary_objectives', path)
objectives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(objectives)


def config(kind, mode='train'):
    return yaml.safe_load((ROOT/('frea/scenario/config/fppo_adv_'+kind+'_'+mode+'.yaml')).read_text())


class S2Configuration(unittest.TestCase):
    def test_train_eval_pairs_and_distinct_model_paths(self):
        paths=set()
        for kind in ('band_legacy','pcpo_legacy','pcpo_band_legacy','band_paper_core'):
            train, evaluation=config(kind),config(kind,'eval')
            self.assertEqual(train['policy_type'],'fppo_adv_'+kind)
            self.assertEqual(train['model_path'],evaluation['model_path'])
            paths.add(train['model_path'])
            for key in train:
                if key.startswith(('band_', 'pcpo_')):
                    self.assertEqual(train[key],evaluation[key],key)
            self.assertEqual(train['scenario_state_shape'],[4,6])
            self.assertEqual(train['gamma'],.98)
            self.assertEqual(train['reward_shaping'],False)
        self.assertEqual(len(paths),4)
        self.assertNotIn('frea/scenario/scenario_data/model_ckpt/fppo_adv',paths)

    def test_schedule_effective_values_match_old_train_and_do_not_mutate(self):
        for kind,old_kind in [('band_legacy','band'),('pcpo_band_legacy','combined')]:
            cfg=config(kind); saved=copy.deepcopy(cfg)
            for episode in (0,1,799,800,801,1400,2000):
                with self.subTest(kind=kind,episode=episode):
                    actual=objectives.resolve_band_parameters(cfg,episode)
                    expected=run_reference(old_kind,episode=episode)['effective_band']
                    for key in ('band_eps','band_w','band_far_w','band_inf_w','band_entry_bonus',
                                'band_stay_bonus','band_pot_w','band_far_scale','band_inf_scale'):
                        self.assertAlmostEqual(actual[key],expected[key],places=12,msg=key)
            self.assertEqual(cfg,saved)
            for episode,edge in [(-1,0),(2500,2000)]:
                self.assertEqual(objectives.resolve_band_parameters(cfg,episode),
                                 objectives.resolve_band_parameters(cfg,edge))

    def test_schedule_is_configurable_and_warm_boundary_jump_is_preserved(self):
        cfg=config('band_legacy')
        self.assertGreater(objectives.resolve_band_parameters(cfg,799)['band_w'],1.49)
        self.assertEqual(objectives.resolve_band_parameters(cfg,800)['band_w'],1.2)
        cfg['band_w_late']=[2.,4.]
        self.assertEqual(objectives.resolve_band_parameters(cfg,1400)['band_w'],3.)
        cfg['band_schedule']='none'; cfg['band_eps']=.7
        self.assertEqual(objectives.resolve_band_parameters(cfg,0)['band_eps'],.7)
        self.assertEqual(objectives.resolve_band_parameters(cfg,2000)['band_eps'],.7)

    def test_invalid_schedule_values_fail(self):
        for key,value in [('band_eps',0),('band_w',float('nan')),('band_schedule','typo'),
                          ('band_schedule_episodes',0),('band_warmup_ratio',1),
                          ('band_eps_late',[1,0]),('band_w_warm',[1]),('band_far_scale_ratio',0)]:
            cfg=config('band_legacy'); cfg[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                objectives.resolve_band_parameters(cfg,1000 if key=='band_eps_late' else 1)


class S2BandKernels(unittest.TestCase):
    def test_legacy_reward_against_frozen_source_dense_values_shapes_dtypes(self):
        for kind,old_kind in [('band_legacy','band'),('pcpo_band_legacy','combined')]:
            cfg=config(kind); cfg['band_schedule']='none'; cfg['band_scale_mode']='fixed'
            params=objectives.resolve_band_parameters(cfg,0); old=make_policy(old_kind)
            for dtype in (torch.float32,torch.float64):
                x=torch.cat((torch.linspace(-4,3,71,dtype=dtype),torch.tensor([-.5,-.25,0],dtype=dtype)))
                for value in (x,x[:,None],x[:0]):
                    actual=objectives.legacy_band_reward(value,params)
                    expected=old._compute_boundary_band_shaping(value)[0]
                    torch.testing.assert_close(actual,expected)
                    self.assertEqual(actual.shape,value.shape)
                    self.assertEqual(actual.dtype,dtype)

    def test_paper_reward_matches_independent_oracle(self):
        cfg=config('band_paper_core'); params=objectives.resolve_band_parameters(cfg,1)
        x=torch.tensor([-1.,-.5001,-.5,-.25,-.0001,0.,.0001,.25])
        torch.testing.assert_close(objectives.paper_band_reward(x,params),paper_band_oracle(x.tolist()))
        self.assertEqual(objectives.paper_band_reward(torch.tensor([0.]),params).item(),0)

    def test_components_sum_matches_actual_historical_train_reward(self):
        f=fixture(); vh=torch.tensor(f['ego_CBV_obs'])[:,0,0]; nxt=torch.tensor(f['ego_CBV_next_obs'])[:,0,0]
        for kind,old_kind in [('band_legacy','band'),('pcpo_band_legacy','combined')]:
            cfg=config(kind); saved=copy.deepcopy(cfg)
            for episode in (0,1,799,800,801,2000):
                parts=objectives.band_reward_components(vh,nxt,cfg,episode,.98)
                result=torch.tensor(f['rewards'])+parts['core']+parts['entry']+parts['stay']+parts['potential']
                expected=run_reference(old_kind,episode=episode)
                torch.testing.assert_close(result,torch.tensor(expected['shaped_rewards']),atol=1e-6,rtol=1e-5)
                # Carry the migrated reward through the existing GAE, not just the core kernel.
                p=make_policy(old_kind)
                with torch.no_grad():
                    values=p.value(torch.tensor(f['obs'])); nv=p.value(torch.tensor(f['next_obs']))
                    gae=p.get_advantages_GAE(result,1-torch.tensor(f['dones']),values,nv,1-torch.tensor(f['terminated']))
                torch.testing.assert_close(gae,torch.tensor(expected['get_advantages_GAE']),atol=1e-6,rtol=1e-5)
            self.assertEqual(cfg,saved)

    def test_entry_repeats_stay_uncapped_and_terminal_potential_not_corrected(self):
        cfg=config('pcpo_band_legacy'); cfg['band_schedule']='none'
        vh=torch.tensor([-.6,-.6,.1,-.25]); nxt=torch.tensor([-.25,-.25,-.25,.2])
        parts=objectives.band_reward_components(vh,nxt,cfg,1,.98)
        torch.testing.assert_close(parts['entry'],torch.tensor([.4,.4,0.,0.]))
        torch.testing.assert_close(parts['stay'],torch.tensor([.1,.1,.1,0.]))
        torch.testing.assert_close(parts['potential'],torch.tensor([.1,.1,.1,-.196]))
        # Fourth point may be terminal: the historical kernel does not zero next_phi.
        for component,flag in [('entry','band_entry_enabled'),('stay','band_stay_enabled'),('potential','band_potential_enabled')]:
            disabled=copy.deepcopy(cfg); disabled[flag]=False
            out=objectives.band_reward_components(vh,nxt,disabled,1,.98)
            self.assertEqual(out[component].abs().sum().item(),0)
            for other in parts:
                if other!=component: torch.testing.assert_close(out[other],parts[other])
        cfg['band_enabled']=False
        self.assertTrue(all(v.count_nonzero()==0 for v in objectives.band_reward_components(vh,nxt,cfg,1,.98).values()))

    def test_paper_profile_has_only_core_and_shape_mismatch_rejected(self):
        cfg=config('band_paper_core'); x=torch.tensor([-.8,-.25,.2])
        parts=objectives.band_reward_components(x,x,cfg,2000,.98)
        self.assertTrue(all(parts[k].count_nonzero()==0 for k in ('entry','stay','potential')))
        with self.assertRaises(ValueError):
            objectives.band_reward_components(x,x[:,None],cfg,1,.98)


class S2PCPOKernels(unittest.TestCase):
    def test_constraint_barrier_intrinsic_match_both_legacy_classes(self):
        cfg=config('pcpo_legacy')
        for kind in ('pcpo','combined'):
            p=make_policy(kind)
            for dtype in (torch.float32,torch.float64):
                vh=torch.tensor([-.1,0,.1,-.3],dtype=dtype)
                distance=torch.tensor([.2,.09,8.,.01],dtype=dtype)
                g=objectives.legacy_constraint_g(vh,distance,.1,cfg['pcpo_constraint_offset'],cfg['pcpo_unsafe_value'])
                # Historical CUDA(tensor(-.1)) constructs float32 before conversion.
                torch.testing.assert_close(g,p._compute_constraint_g(vh,distance),atol=1e-8,rtol=1e-6)
                b=objectives.legacy_extended_log_barrier(g,cfg['pcpo_tau'],cfg['pcpo_eps'])
                torch.testing.assert_close(b,p._extended_log_barrier(g))
                a=torch.tensor([.3,-.3,1.,-.2],dtype=dtype)
                bonus=objectives.legacy_intrinsic_bonus(g,vh,a,cfg['pcpo_alpha'],cfg['pcpo_beta'],cfg['pcpo_delta'],cfg['pcpo_eps'])
                torch.testing.assert_close(bonus,p._compute_constraint_intrinsic_reward(g,vh,a))

    def test_barrier_continuity_derivative_and_loss_detach(self):
        cfg=config('pcpo_legacy'); threshold=-1/400
        g=torch.tensor([threshold-1e-8,threshold,threshold+1e-8],dtype=torch.float64,requires_grad=True)
        value=objectives.legacy_extended_log_barrier(g,20.,1e-8)
        self.assertLess((value.max()-value.min()).item(),1e-6)
        torch.testing.assert_close(torch.autograd.grad(value.sum(),g)[0],torch.full((3,),20.,dtype=torch.float64),rtol=1e-5,atol=1e-5)
        new=torch.tensor([.1,.2,.3],requires_grad=True); old=torch.zeros(3)
        terms=objectives.legacy_pcpo_loss_terms(g,old,new,cfg)
        self.assertFalse(terms['barrier'].requires_grad)
        grad=torch.autograd.grad(terms['barrier']+terms['kl'],new)[0]
        torch.testing.assert_close(grad,torch.full_like(new,-.005/3))
        torch.testing.assert_close(terms['barrier'],-.1*value.detach().mean())

    def test_kl_matches_old_expression_and_weights_are_independent(self):
        cfg=config('pcpo_legacy'); old=torch.tensor([-.4,-.7]); new=torch.tensor([-.2,-.8],requires_grad=True); g=torch.tensor([-.1,.01])
        terms=objectives.legacy_pcpo_loss_terms(g,old,new,cfg)
        torch.testing.assert_close(terms['kl'],.5*.01*(old-new).mean())
        changed=copy.deepcopy(cfg); changed['pcpo_delta']=.8
        torch.testing.assert_close(objectives.legacy_pcpo_loss_terms(g,old,new,changed)['kl'],terms['kl'])
        for flag,key in [('pcpo_barrier_enabled','barrier'),('pcpo_kl_enabled','kl')]:
            changed=copy.deepcopy(cfg); changed[flag]=False
            self.assertEqual(objectives.legacy_pcpo_loss_terms(g,old,new,changed)[key].item(),0)
        changed['pcpo_mode']='none'
        self.assertTrue(all(x.item()==0 for x in objectives.legacy_pcpo_loss_terms(g,old,new,changed).values()))

    def test_intrinsic_configuration_and_safe_to_safe_contract(self):
        cfg=config('pcpo_legacy'); p=make_policy('pcpo')
        vh=torch.tensor([-.1,-.1,.1,.1]); nxt=torch.tensor([-.1,.1,-.1,.1])
        g=torch.full((4,),-.2); a=torch.tensor([.3,-.3,.3,-.3]); reward=torch.ones(4)
        bonus=objectives.legacy_configured_intrinsic_bonus(g,vh,a,cfg)
        expected=p.get_surrogate_advantages(a,reward,vh,nxt,g)
        selected=make_policy().get_surrogate_advantages(a,reward+bonus,vh,nxt)
        torch.testing.assert_close(selected,expected)
        saved=copy.deepcopy(cfg); cfg['pcpo_intrinsic_enabled']=False
        self.assertEqual(objectives.legacy_configured_intrinsic_bonus(g,vh,a,cfg).count_nonzero(),0)
        cfg=saved; cfg['pcpo_mode']='none'
        self.assertEqual(objectives.legacy_configured_intrinsic_bonus(g,vh,a,cfg).count_nonzero(),0)

    def test_shape_and_invalid_barrier_parameters(self):
        with self.assertRaises(ValueError): objectives.legacy_extended_log_barrier(torch.zeros(2),0,1e-8)
        with self.assertRaises(ValueError): objectives.legacy_sample_kl(torch.zeros(2),torch.zeros(2,1))
        with self.assertRaises(ValueError): objectives.legacy_constraint_g(torch.zeros(2),torch.zeros(2,1),.1,.01,-.1)

if __name__=='__main__': unittest.main()

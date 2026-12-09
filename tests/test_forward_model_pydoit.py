import sys
if './' not in sys.path:
    sys.path.append('./')

import os
import time
import shutil
import tempfile
import unittest
from feniQS.forward_model.forward_model_pydoit import *
from test_forward_model import get_minimal_qsm_and_solve_options, fw_theta_to_model_pars, model_updater

# The tasks of the forward model of the minimal cantilever (see test_forward_model).
# The forward model is built from the stored base inputs (here: 'setup').

SETUP = {'res_x': 4, 'res_y': 1, 'E': 1000.}

def get_tasks(tmp, tag='a', setup=None, base_ID=None, reset_dep=False):
    """ A master (with the given 'setup') or, if 'base_ID' is given, a worker (of the base, which is stored by the master).
        'tag' makes the database of the process different. """
    builds = [] # one entry per forward model built by the factory (one per process)
    def base_fw_builder_callable(root_path, base_inputs):
        s = base_inputs['setup']
        model, solve_options = get_minimal_qsm_and_solve_options(f"{tmp}/model_{tag}_{len(builds)}/"
                                                                 , res_x=s['res_x'], res_y=s['res_y'], E=s['E'])
        builds.append(1)
        return QSMForwardModel(model, solve_options, fw_theta_to_model_pars, model_updater
                               , model_par_names=['E'], root_path=root_path)
    kwargs = {'base_inputs': {'setup': SETUP if setup is None else setup}} if base_ID is None else {'base_ID': base_ID}
    tw = ForwardModelPydoit(root=tmp + '/store/', name='cantilever', base_fw_builder_callable=base_fw_builder_callable, run_callable=run_qsm
                               , verbosity=0, reset_dep=reset_dep, **kwargs)
    return tw, builds

def run_qsm(fw, theta, run_dir):
    return fw.run(theta, run_dir=run_dir)

# Module-level functions (needed for real processes, which are started by 'spawn' for n_workers>1)
def mp_builder(root_path, base_inputs):
    s = base_inputs['setup']
    model, solve_options = get_minimal_qsm_and_solve_options(root_path, res_x=s['res_x'], res_y=s['res_y'], E=s['E'])
    return QSMForwardModel(model, solve_options, fw_theta_to_model_pars, model_updater, model_par_names=['E'])

def failing_builder(root_path, base_inputs):
    raise RuntimeError("the build has failed")

FLAKY = {'fail': True}
def flaky_builder(root_path, base_inputs): # (fails only the first time)
    if FLAKY['fail']:
        FLAKY['fail'] = False
        raise RuntimeError("the build has failed (once)")
    return mp_builder(root_path, base_inputs)

def mp_run_callable(fw, theta, run_dir):
    """ Marks every execution of a run by a file (named by the process), to count the executions across processes. """
    open(f"{run_dir}executed_by_{os.getpid()}_{time.time_ns()}", 'w').close()
    return fw.run(theta, run_dir=run_dir)

def executions(tw, IDs):
    """ The processes (their IDs), which have executed any run of the IDs; one entry per execution. """
    return [int(f.split('_')[2]) for ID in IDs for f in os.listdir(tw.run_dir(ID)) if f.startswith('executed_by_')]

def num_runs(tw):
    return 0 if tw.fw is None else len(tw.fw.records)

def status(tw, ID):
    return yamlLoad_asDict(tw.run_dir(ID) + 'status.yaml')

def force(tw, ID):
    """ The stored reaction force (see the built-in 'reaction_forces'). """
    return np.array(yamlLoad_asDict(tw.run_dir(ID) + 'reaction_forces.yaml')['force_left_y'])

class TestForwardModelPydoit(unittest.TestCase):

    def test_incremental_mode_skips_runs_that_are_up_to_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, builds = get_tasks(tmp)
            ID1 = tw.run([1000.])
            ID2 = tw.run([2000.])
            ID3 = tw.run([1000.]) # (the same as the first)
            assert ID1 == ID3 and ID1 != ID2
            assert [status(tw, ID)['status'] for ID in (ID1, ID2, ID3)] == ['ok'] * 3
            assert num_runs(tw) == 2 and len(builds) == 1 # (the third is skipped, the model is built once)
            assert np.allclose(force(tw, ID2), 2. * force(tw, ID1), rtol=1e-8)
            assert status(tw, ID1)['theta'] == [1000.] and status(tw, ID1)['ID'] == ID1
            assert status(tw, ID1)['rank'] == 0 and status(tw, ID1)['build_time_s'] > 0. and status(tw, ID2)['build_time_s'] == 0. # (built for the first run only)
            assert sorted(os.listdir(tw.profiling_dir)) == ['round_0_summary.yaml', 'round_1_summary.yaml'] # (no summary for the skipped third run)
            summary = yamlLoad_asDict(tw.profiling_dir + 'round_1_summary.yaml')
            assert summary['round'] == 1 and summary['n_workers'] == 1 and summary['ranks'][0]['executed_IDs'] == [ID2]

    def test_run_is_repeated_if_it_is_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, _ = get_tasks(tmp)
            ID1 = tw.run([1000.])
            os.remove(tw.run_dir(ID1) + 'status.yaml')
            ID2 = tw.run([1000.])
            assert ID2 == ID1 and num_runs(tw) == 2 and os.path.isfile(tw.run_dir(ID1) + 'status.yaml')

    def test_failed_run_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, _ = get_tasks(tmp)
            ID1 = tw.run([-1.]) # (invalid E)
            s = status(tw, ID1)
            assert s['status'] == 'error' and 'positive' in s['message']
            assert not os.path.isfile(tw.run_dir(ID1) + 'reaction_forces.yaml')
            ID2 = tw.run([-1.])
            assert ID2 == ID1 and status(tw, ID2)['status'] == 'error' and num_runs(tw) == 1

    def test_batch_mode_in_one_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, _ = get_tasks(tmp)
            IDs = tw.run_batch([[1000.], [2000.], [3000.], [2000.]])
            assert IDs[1] == IDs[3] and len(set(IDs)) == 3
            assert num_runs(tw) == 3 # (the duplicate is run once)
            f = [force(tw, ID) for ID in IDs]
            assert np.allclose(f[1], 2. * f[0], rtol=1e-8) and np.allclose(f[2], 3. * f[0], rtol=1e-8)
            assert np.allclose(f[3], f[1], rtol=1e-12)

    def test_batch_mode_with_workers_having_shards_of_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            master, _ = get_tasks(tmp, tag='master')
            workers = [get_tasks(tmp, tag=t, base_ID=master.base_ID)[0] for t in ('a', 'b')] # (as in two processes)
            thetas = [[1000.], [2000.], [3000.], [2000.]]
            IDs = master.allocate_batch(thetas) # (by one process)
            assert IDs[1] == IDs[3] and len(set(IDs)) == 3
            shards = master.assign_ids_to_ranks(IDs, 2) # (by the master, before any worker runs)
            for rank, tw in enumerate(workers):
                tw.run_ids(shards[rank])
            assert sum(num_runs(tw) for tw in workers) == 3 and all(num_runs(tw) > 0 for tw in workers)
            assert num_runs(master) == 0 # (the master has not built any model)
            shards = master.assign_ids_to_ranks(IDs, 2) # (again by the master, now all runs are completed)
            for rank, tw in enumerate(workers): # a second round does not repeat anything
                tw.run_ids(shards[rank])
            assert sum(num_runs(tw) for tw in workers) == 3
            f = [force(master, ID) for ID in IDs] # (the results are in the folders of runs, whichever worker ran them)
            assert np.allclose(f[1], 2. * f[0], rtol=1e-8) and np.allclose(f[2], 3. * f[0], rtol=1e-8)

    def test_assignment_of_partitions_to_ranks(self):
        assign = ForwardModelPydoit._assign_partitions_to_ranks
        def n_to_run_of(**kwargs): # (all 64 partitions, with the given numbers of IDs without status.yaml, e.g. p5=1)
            n_to_run = {p: 0 for p in range(64)}
            n_to_run.update({int(k[1:]): v for k, v in kwargs.items()})
            return n_to_run
        cases = ((6, n_to_run_of(p5=1, p11=1, p17=1, p23=1)) # (all of one residue class modulo 6)
                 , (4, n_to_run_of()) # (none)
                 , (3, n_to_run_of(**{f"p{p}": 1 for p in range(7)}))
                 , (100, n_to_run_of(p1=2, p2=1)) # (more ranks than partitions)
                 , (2, n_to_run_of(p0=3, p1=3, p2=2, p3=2, p4=2)))
        for n_workers, n_to_run in cases:
            partitions_of_rank = assign(n_to_run, n_workers)
            assert sorted(partitions_of_rank.keys()) == list(range(n_workers))
            assert sorted(p for ps in partitions_of_rank.values() for p in ps) == list(range(64)) # (every partition to exactly one rank)
            load = [sum(n_to_run[p] for p in ps) for ps in partitions_of_rank.values()] # (the IDs without status per rank)
            assert max(load) - min(load) <= max(n_to_run.values()) # (balanced, up to the largest partition)
            assert partitions_of_rank == assign(n_to_run, n_workers) # (deterministic)
        # the partitions with one ID without status.yaml each are spread to different ranks (as many as there are ranks)
        partitions_of_rank = assign(cases[0][1], 6)
        assert len([ps for ps in partitions_of_rank.values() if any(cases[0][1][p] > 0 for p in ps)]) == 4

    def test_assignment_of_ids_to_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, _ = get_tasks(tmp)
            partition_of = ForwardModelPydoit.partition_of
            IDs = list(range(200)) # (several IDs per partition, as there are 64 partitions)
            IDs_without_status = [1, 65, 5, 11, 17, 23] # (the IDs 1 and 65 are in one partition)
            for ID in IDs: # (all runs are completed, except the following ones)
                if ID not in IDs_without_status:
                    os.makedirs(tw.run_dir(ID), exist_ok=True)
                    open(tw.run_dir(ID) + STATUS_FILE, 'w').close()
            shards = tw.assign_ids_to_ranks(IDs, 6)
            assert sorted(shards.keys()) == list(range(6))
            assert sorted(ID for s in shards.values() for ID in s) == IDs # (every ID exactly once)
            rank_of = {ID: rank for rank, s in shards.items() for ID in s}
            for p in range(64): # (all IDs of a partition are handled by one rank)
                assert len({rank_of[ID] for ID in IDs if partition_of(ID) == p}) == 1
            assert rank_of[1] == rank_of[65]
            # the partitions 5, 11, 17, 23 (of one residue class modulo 6) and the partition 1 (two IDs) are spread: loads 2, 1, 1, 1, 1 on 5 ranks
            assert len({rank_of[ID] for ID in (1, 5, 11, 17, 23)}) == 5
            assert shards == tw.assign_ids_to_ranks(IDs, 6) # (deterministic)

    def test_a_different_number_of_workers_does_not_repeat_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            master, _ = get_tasks(tmp, tag='master')
            thetas = [[1000. + 100. * k] for k in range(8)]
            IDs = master.allocate_batch(thetas)
            def round_of_workers(n_workers, tag, ids=IDs): # (returns the number of runs of all workers)
                workers = [get_tasks(tmp, tag=f"{tag}{r}", base_ID=master.base_ID)[0] for r in range(n_workers)]
                shards = master.assign_ids_to_ranks(ids, n_workers) # (by the master, before any worker runs)
                for rank, tw in enumerate(workers):
                    tw.run_ids(shards[rank])
                return sum(num_runs(tw) for tw in workers)
            assert round_of_workers(3, 'x') == 8
            assert round_of_workers(2, 'y') == 0 # (nothing is repeated, although the distribution of tasks over workers is different)
            assert round_of_workers(5, 'z') == 0
            assert round_of_workers(1, 'w') == 0
            new_IDs = IDs + master.allocate_batch([[5000.]]) # (only the new one is run, by whichever worker has its partition)
            assert round_of_workers(4, 'v', ids=new_IDs) == 1

    def test_real_processes_for_n_workers_larger_than_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw = ForwardModelPydoit(root=tmp + '/store/', name='cantilever', base_fw_builder_callable=mp_builder, run_callable=mp_run_callable
                                    , base_inputs={'setup': SETUP}, verbosity=0)
            thetas = [[1000. + 100. * k] for k in range(6)]
            IDs = tw.run_batch(thetas, n_workers=3) # (3 workers, each runs 2 IDs)
            ex = executions(tw, IDs)
            assert len(ex) == 6 and len(set(ex)) == 3 and os.getpid() not in ex # (done by 3 other processes)
            assert tw.fw is None # (this process has not built any model)
            assert sorted(os.listdir(tw.root_outputs_of_base + 'base_forward_model/')) == [f"built_in_rank_{r}" for r in range(3)] # (one per rank)
            assert all(status(tw, ID)['status'] == 'ok' for ID in IDs)
            summary_file = tw.profiling_dir + 'round_0_summary.yaml'
            summary = yamlLoad_asDict(summary_file) # (profiling of the round)
            assert summary['round'] == 0 and summary['n_workers'] == 3 and summary['n_executed'] == 6 and summary['n_skipped'] == 0
            assert [r['rank'] for r in summary['ranks']] == [0, 1, 2]
            assert sorted(ID for r in summary['ranks'] for ID in r['executed_IDs']) == sorted(IDs)
            assert all(status(tw, ID)['rank'] == r['rank'] for r in summary['ranks'] for ID in r['executed_IDs']) # (the rank, which executed a run)
            assert all(r['build_time_s'] > 0. and r['run_time_s'] > 0. for r in summary['ranks']) # (every worker built its model once)
            assert summary['wall_time_s'] > 0. and summary['speedup'] > 0. and summary['load_balance'] >= 1.
            assert not os.path.exists(tw.profiling_dir + 'round_ranks_tmp/') # (the files of ranks are merged and removed)
            f = [force(tw, ID) for ID in IDs]
            assert all(np.allclose(f[k], (1. + 0.1 * k) * f[0], rtol=1e-8) for k in range(6))
            status_before = [status(tw, ID) for ID in IDs]
            for n_workers in (2, 5, 1, 4): # (a different number of workers, also 1, which is run by the master itself: nothing is repeated)
                assert tw.run_batch(thetas, n_workers=n_workers) == IDs
                assert len(executions(tw, IDs)) == 6
            assert tw.fw is None
            assert os.listdir(tw.profiling_dir) == ['round_0_summary.yaml'] # (rounds, which executed nothing, write no summary)
            assert yamlLoad_asDict(summary_file) == summary
            assert [status(tw, ID) for ID in IDs] == status_before # (also the profiling of the runs is not changed by skipping)
            new_IDs = tw.run_batch(thetas + [[5000.]], n_workers=4) # (only the new theta is run)
            assert new_IDs[:6] == IDs and len(executions(tw, new_IDs)) == 7
            assert sorted(os.listdir(tw.profiling_dir)) == ['round_0_summary.yaml', 'round_1_summary.yaml'] # (the new round has its own summary)
            assert yamlLoad_asDict(tw.profiling_dir + 'round_1_summary.yaml')['n_executed'] == 1
            with self.assertRaises(ValueError):
                tw.run_ids(IDs, n_workers=0)

    def test_failed_build_is_reported_and_only_the_missing_runs_are_run_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw = ForwardModelPydoit(root=tmp + '/store/', name='cantilever', base_fw_builder_callable=flaky_builder, run_callable=run_qsm
                                    , base_inputs={'setup': SETUP}, verbosity=0)
            IDs = tw.allocate_batch([[1000.], [2000.], [3000.]])
            with self.assertRaises(RuntimeError) as cm: # (the build fails for the first ID only)
                tw.run_ids(IDs)
            assert 'not completed' in str(cm.exception)
            done = [os.path.isfile(tw.run_dir(ID) + 'status.yaml') for ID in IDs]
            assert done == [False, True, True] # (the others are not lost)
            summary = yamlLoad_asDict(tw.profiling_dir + 'round_0_summary.yaml')
            assert summary['failed_IDs'] == [IDs[0]] and summary['n_executed'] == 2 and summary['n_skipped'] == 0
            tw.run_ids(IDs) # (only the missing one is run now)
            assert all(status(tw, ID)['status'] == 'ok' for ID in IDs) and num_runs(tw) == 3
            assert yamlLoad_asDict(tw.profiling_dir + 'round_1_summary.yaml')['n_executed'] == 1

    def test_failed_build_in_workers_is_reported_by_the_master(self):
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = {'name': 'cantilever', 'run_callable': mp_run_callable, 'base_inputs': {'setup': SETUP}, 'verbosity': 0}
            tw = ForwardModelPydoit(root=tmp + '/store/', base_fw_builder_callable=failing_builder, **kwargs)
            IDs = tw.allocate_batch([[1000. + 100. * k] for k in range(4)])
            with self.assertRaises(RuntimeError) as cm:
                tw.run_ids(IDs, n_workers=2)
            assert 'not completed' in str(cm.exception) and str(IDs) in str(cm.exception)
            summary = yamlLoad_asDict(tw.profiling_dir + 'round_0_summary.yaml')
            assert summary['failed_IDs'] == IDs and all(r['failed'] for r in summary['ranks'])
            tw_ok = ForwardModelPydoit(root=tmp + '/store/', base_fw_builder_callable=mp_builder, **kwargs) # (the same base)
            tw_ok.run_ids(IDs, n_workers=2)
            assert all(status(tw_ok, ID)['status'] == 'ok' for ID in IDs)

    def test_forward_models_of_all_processes_are_built_from_the_same_stored_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            setup = {'res_x': 6, 'res_y': 1, 'E': 1500.}
            master, _ = get_tasks(tmp, tag='master', setup=setup)
            worker, _ = get_tasks(tmp, tag='worker', base_ID=master.base_ID)
            assert os.path.isfile(master.base_dir + 'setup.yaml') and worker.base_inputs() == {'setup': setup}
            for tw in (master, worker): # both are built from the stored base (not from any other input)
                model = tw.get_fw().model
                assert model.struct.pars.res_x == 6 and np.isclose(model.pars.E.values()[0], 1500.)

    def test_a_different_base_gives_different_folders_of_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw1, _ = get_tasks(tmp, tag='a')
            tw1_again, _ = get_tasks(tmp, tag='b') # the same base inputs: the same base
            tw2, _ = get_tasks(tmp, tag='c', setup={'res_x': 6, 'res_y': 1, 'E': 1000.})
            assert tw1_again.base_ID == tw1.base_ID and tw2.base_ID != tw1.base_ID
            ID1, ID1_again, ID2 = tw1.allocate([1000.]), tw1_again.allocate([1000.]), tw2.allocate([1000.]) # (the same theta)
            assert ID1 == ID1_again # (IDs are counted per base)
            assert tw1.run_dir(ID1) == tw1_again.run_dir(ID1_again) != tw2.run_dir(ID2) # (different folders of different bases)
            assert f"from_base_{tw1.base_ID}/" in tw1.run_dir(ID1) and f"from_base_{tw2.base_ID}/" in tw2.input_dir(ID2)

    def test_any_forward_model_with_a_run_callable(self):
        class Fake: # (not a QSMForwardModel)
            def __init__(self, factor):
                self.factor, self.calls = factor, 0
        class Res:
            def __init__(self, status, message=''):
                self.status, self.message = status, message
        def builder(root_path, base_inputs):
            return Fake(base_inputs['setup']['factor'])
        def run_callable(fw, theta, run_dir):
            assert os.path.isdir(run_dir) # (created by the wrapper)
            fw.calls += 1
            if theta[0] < 0.:
                return Res('invalid', 'negative')
            if theta[0] == 0.:
                raise RuntimeError("zero")
            yamlDump_pyObject_toDict({'y': float(fw.factor * theta[0])}, run_dir + 'y.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            tw = ForwardModelPydoit(root=tmp + '/store/', name='fake', base_fw_builder_callable=builder, run_callable=run_callable
                                    , base_inputs={'setup': {'factor': 3.}}, verbosity=0)
            IDs = tw.run_batch([[2.], [-1.], [0.], [2.]])
            assert IDs[0] == IDs[3] and tw.fw.calls == 3
            assert yamlLoad_asDict(tw.run_dir(IDs[0]) + 'y.yaml')['y'] == 6.
            assert [status(tw, ID)['status'] for ID in IDs[:3]] == ['ok', 'invalid', 'error']
            assert status(tw, IDs[1])['message'] == 'negative' and 'zero' in status(tw, IDs[2])['message']
            tw.run_ids(IDs) # nothing is repeated, including the failed ones
            assert tw.fw.calls == 3

    def test_reset_dep_recovers_lost_databases_without_repeating_completed_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, _ = get_tasks(tmp, tag='a')
            IDs = tw.run_batch([[1000.], [2000.]])
            assert num_runs(tw) == 2
            shutil.rmtree(tmp + '/store/doit/') # (all databases are lost)
            tw_default, _ = get_tasks(tmp, tag='b')
            tw_default.run_batch([[1000.], [2000.]])
            assert num_runs(tw_default) == 2 # (by default, the completed runs are repeated)
            shutil.rmtree(tmp + '/store/doit/')
            tw_reset, _ = get_tasks(tmp, tag='c', reset_dep=True)
            os.remove(tw.run_dir(IDs[1]) + 'status.yaml') # (one run is not completed)
            assert tw_reset.run_batch([[1000.], [2000.], [3000.]]) == IDs + [2]
            assert num_runs(tw_reset) == 2 # (the completed run 0 is not repeated, while the uncompleted 1 and the new 2 are run)
            tw_reset2, _ = get_tasks(tmp, tag='d', reset_dep=True)
            tw_reset2.run_batch([[1000.], [2000.], [3000.]])
            assert num_runs(tw_reset2) == 0 # (everything is up-to-date)

    def test_invalid_use_of_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw, _ = get_tasks(tmp)
            with self.assertRaises(ValueError): # (neither the inputs nor the ID of a base)
                ForwardModelPydoit(root=tmp + '/store/', name='cantilever', base_fw_builder_callable=lambda root_path, base_inputs: None, run_callable=run_qsm)
            with self.assertRaises(ValueError): # (both)
                ForwardModelPydoit(root=tmp + '/store/', name='cantilever', base_fw_builder_callable=lambda root_path, base_inputs: None, run_callable=run_qsm
                                      , base_inputs={'setup': SETUP}, base_ID=tw.base_ID)
            with self.assertRaises(FileNotFoundError): # (a base that does not exist)
                get_tasks(tmp, tag='d', base_ID=99)

if __name__ == "__main__":
    df.set_log_level(30)
    unittest.main()

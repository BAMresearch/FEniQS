import sys
if './' not in sys.path:
    sys.path.append('./')

import os
import tempfile
import unittest
from feniQS.structure.struct_cantilever_beam import *
from feniQS.problem.QSM_Elastic import *
from feniQS.forward_model.forward_model import *

# A minimal forward model: a tiny linear-elastic cantilever (a single parameter theta = [E]).
# Its reaction forces are exactly proportional to E, which makes the checks simple and cheap.

def get_minimal_qsm_and_solve_options(_path, res_x=4, res_y=1, E=1000.):
    pars_struct = ParsCantileverBeam2D()
    pars_struct.res_x = res_x
    pars_struct.res_y = res_y
    pars_struct._write_files = False
    pars_struct._plot = False # no figures of mesh and loading (they would interrupt the tests)
    pars = ElasticPars(pars0=pars_struct)
    pars.constraint = 'PLANE_STRESS'
    pars.E = E
    model = get_QSM_Elastic(pars_struct, CantileverBeam2D, pars, _path=_path)
    solve_options = QuasiStaticSolveOptions(get_fenicsSolverOptions(case='linear'))
    solve_options.checkpoints = [1.0]
    solve_options.dt = 1.0
    solve_options.reaction_places = ['left_y']
    return model, solve_options

def fw_theta_to_model_pars(theta):
    if theta[0] <= 0.:
        raise ValueError("E must be positive.")
    return theta # the model parameters are the same: [E]

def model_updater(model, model_pars):
    model.pars.E.assign(model_pars[0]) # E is a 'softened' parameter (df.Constant)

def get_forward_model(tmp, **kwargs):
    model, solve_options = get_minimal_qsm_and_solve_options(tmp + '/model/')
    kwargs.setdefault('model_par_names', ['E'])
    return QSMForwardModel(model, solve_options, fw_theta_to_model_pars, model_updater, **kwargs)

class TestQSMForwardModel(unittest.TestCase):

    def test_outputs_scale_with_E_and_model_is_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp)
            o1 = fw([1000.])
            o2 = fw([2000.])
            o3 = fw([1000.])
            assert list(o1.keys()) == ['force_left_y'] and len(o1['force_left_y']) == 1
            assert abs(o1['force_left_y'][0]) > 1e-8
            assert np.allclose(o2['force_left_y'], 2. * o1['force_left_y'], rtol=1e-8)
            assert np.allclose(o3['force_left_y'], o1['force_left_y'], rtol=1e-12)
            assert len(fw.records) == 3 and all(r.status == 'ok' for r in fw.records)
            assert all(r.computation_time_s > 0. for r in fw.records)

    def test_every_run_has_its_own_folder_log_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp, root_path=tmp + '/runs/')
            r1, r2 = fw.run([1000.]), fw.run([2000.])
            assert r1.path != r2.path
            for n, r in enumerate((r1, r2), 1): # (n: the counter of the runs)
                run_name = f"{fw.base_name}_{n}"
                assert r.path.endswith(f"/{run_name}/") # folder named by the counter
                assert os.path.isfile(r.path + 'solve_summary.yaml')
                assert os.listdir(r.path).count(f"{run_name}.log") == 1 # log file named by the folder
                assert [f for f in os.listdir(r.path) if f.endswith('.log')] == [f"{run_name}.log"]
                with open(r.path + f"{run_name}.log") as f:
                    assert f.read().count('SUMMARY') == 1 # (no mixing of logs of different runs)
                assert fw.model._name == f"{fw.base_name}_2" # the model is renamed (last run)
            for r, E in ((r1, 1000.), (r2, 2000.)): # the inputs of every run are recorded
                run_inputs = yamlLoad_asDict(r.path + 'run_inputs.yaml')
                assert run_inputs['theta'] == [E]
                assert run_inputs['model_pars'] == [E] and run_inputs['model_par_names'] == ['E']
                assert yamlLoad_asDict(r.path + 'pars.yaml')['E'] == E # (all parameters of the model, as updated)

    def test_given_run_dir_is_used_for_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp, root_path=tmp + '/runs/')
            run_dir = tmp + '/custom/run_7' # (does not exist yet, no trailing slash)
            r1 = fw.run([1000.], run_dir=run_dir)
            assert r1.path == run_dir + '/' and fw.model._name == 'run_7'
            assert yamlLoad_asDict(r1.path + 'run_inputs.yaml')['theta'] == [1000.]
            assert os.path.isfile(r1.path + 'run_7.log') and os.path.isfile(r1.path + 'reaction_forces.yaml')
            r2 = fw.run([2000.]) # (without a given folder, the counter is used: runs so far, plus one)
            assert r2.path.endswith(f"/{fw.base_name}_2/")

    def test_default_outputs_are_stored_in_the_folder_of_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp, root_path=tmp + '/runs/')
            for r in (fw.run([1000.]), fw.run([2000.])):
                stored = yamlLoad_asDict(r.path + 'reaction_forces.yaml')
                assert stored.keys() == r.outputs.keys()
                assert all(np.allclose(stored[k], r.outputs[k], rtol=1e-12) for k in stored)

    def test_builtin_extraction_takes_no_kwargs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp)
            with self.assertRaises(TypeError):
                fw.run([1000.], extract_kwargs={'store': True})
            assert len(fw.records) == 0 # (it fails before any run)
            assert fw.run([1000.], extract_kwargs={}).status == 'ok'

    def test_failing_run_does_not_raise_and_model_stays_usable(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp, root_path=tmp + '/runs/')
            o1 = fw([1000.])
            res = fw.run([-1.])
            assert res.status == 'error' and res.outputs is None and 'positive' in res.message
            run_inputs = yamlLoad_asDict(res.path + 'run_inputs.yaml') # (theta is recorded, though the mapping failed)
            assert run_inputs['theta'] == [-1.] and run_inputs['model_pars'] is None
            assert np.allclose(fw([1000.])['force_left_y'], o1['force_left_y'], rtol=1e-12)

    def test_model_pars_must_be_a_list_tuple_or_array_with_matching_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp)
            fw.fw_theta_to_model_pars = lambda theta: float(theta[0]) # a scalar
            res = fw.run([1000.])
            assert res.status == 'error' and 'list, tuple or np.ndarray' in res.message
            fw.fw_theta_to_model_pars = lambda theta: [theta[0], theta[0]] # 2 values, but 1 name
            res = fw.run([1000.])
            assert res.status == 'error' and 'names' in res.message
            fw.fw_theta_to_model_pars = fw_theta_to_model_pars
            assert fw.run([1000.]).status == 'ok'

    def test_update_path_custom_outputs_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fw = get_forward_model(tmp, extract_outputs=lambda m, scale=1.: {'n_steps': np.array([scale * len(m.pps[0].ts)])})
            fw.update_model_name('my_name')
            fw.update_model_path(tmp + '/custom')
            assert fw.model._path == tmp + '/custom/' and fw.model._name == 'my_name'
            n_steps = fw([1000.])['n_steps'] # (no root_path: the path and the name are kept)
            assert list(fw([1000.]).keys()) == ['n_steps']
            assert np.allclose(fw([1000.], extract_kwargs={'scale': 2.})['n_steps'], 2. * n_steps) # kwargs of extract_outputs
            assert fw.model._path == tmp + '/custom/' and fw.model._name == 'my_name'
            assert os.path.isfile(tmp + '/custom/solve_summary.yaml') and os.path.isfile(tmp + '/custom/run_inputs.yaml')
            assert os.path.isfile(tmp + '/custom/my_name.log')
            model, solve_options = get_minimal_qsm_and_solve_options(tmp + '/model2/')
            with self.assertRaises(TypeError):
                QSMForwardModel(object(), solve_options, fw_theta_to_model_pars, model_updater)
            with self.assertRaises(ValueError):
                QSMForwardModel(model, solve_options, fw_theta_to_model_pars, model_updater, extract_outputs='stresses')

if __name__ == "__main__":
    df.set_log_level(30)
    unittest.main()

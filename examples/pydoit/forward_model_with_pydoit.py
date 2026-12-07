"""
Illustration of the use of a forward model as pydoit tasks (ForwardModelPydoit).
The class is generic: the user provides a builder of the base forward model (base_fw_builder_callable)
and a runner of it for one theta (run_callable), and the class takes care of the IDs, folders and up-to-dateness.
Here, the forward model is a QSMForwardModel of a tiny linear-elastic cantilever beam with a single parameter theta = [E] (Young's modulus).
Its reaction force is proportional to E, which makes the results easy to check.

    Part 1: Mode I (incremental): one theta at a time.
    Part 2: Mode II (batches): the master allocates IDs, and n_workers separate processes (workers) run subsets of IDs.
    Part 3: Running the same thetas again (also with a different number of workers): nothing is run again (even the forward model is not built).
"""
import os
import shutil
from feniQS.structure.struct_cantilever_beam import *
from feniQS.problem.QSM_Elastic import *
from feniQS.forward_model.forward_model_pydoit import *

df.set_log_level(30)

## User-level variables
root = './examples/pydoit/forward_model_with_pydoit_files/' # everything is stored here
delete_root_first = False # to start from scratch (otherwise, runs of previous executions are up-to-date and skipped)
base_inputs = {'setup': {'res_x': 8, 'res_y': 2, 'E': 1000.}} # inputs shared by all runs (the base)
thetas_incremental = [[1000.], [2000.], [1000.], [5000.], [3000.], [4000.]] # including repeated values
thetas_batch = thetas_incremental + [[1500.], [2500.], [3500.], [4500.]] # the fourth one is a repetition of the second one
n_workers = 3 # the number of workers in Mode II


## The definition of the forward model (plain code, which is all a user has to write)
def fw_theta_to_model_pars(theta):
    """ Parameter vector theta -> parameter values of the model (here, the same: [E]). """
    if theta[0] <= 0.:
        raise ValueError("E must be positive.")
    return theta

def model_updater(model, model_pars):
    """ Updates the (already built) model with the values of the model parameters. """
    model.pars.E.assign(model_pars[0]) # E is a 'softened' parameter (df.Constant)

def get_qsm_and_solve_options(path, res_x, res_y, E):
    pars_struct = ParsCantileverBeam2D()
    pars_struct.res_x = res_x
    pars_struct.res_y = res_y
    pars_struct._write_files = False
    pars_struct._plot = False
    pars = ElasticPars(pars0=pars_struct)
    pars.constraint = 'PLANE_STRESS'
    pars.E = E
    model = get_QSM_Elastic(pars_struct, CantileverBeam2D, pars, _path=path)
    solve_options = QuasiStaticSolveOptions(get_fenicsSolverOptions(case='linear'))
    solve_options.checkpoints = [1.0]
    solve_options.dt = 1.0
    solve_options.reaction_places = ['left_y']
    return model, solve_options

def base_fw_builder_callable(root_path, base_inputs):
    """
    The builder of the base forward model, which is called (at most once) in each process by ForwardModelPydoit.
    All that defines the model comes from 'base_inputs' (the stored inputs of the base).
    """
    s = base_inputs['setup']
    model, solve_options = get_qsm_and_solve_options(root_path, s['res_x'], s['res_y'], s['E'])
    return QSMForwardModel(model, solve_options, fw_theta_to_model_pars, model_updater, model_par_names=['E'])

def run_callable(fw, theta, run_dir):
    """ How the forward model is run for one theta: the results are written into the given folder of the run (run_dir). """
    return fw.run(theta, run_dir=run_dir)

def get_force(tw, ID):
    """ The results of every run are kept in its folder (here, the file of the built-in 'reaction_forces'). """
    return yamlLoad_asDict(tw.run_dir(ID) + 'reaction_forces.yaml')['force_left_y'][0]

if __name__ == "__main__": # (required for n_workers>1: every worker process imports this script, but must not run the following)

    if delete_root_first and os.path.isdir(root):
        shutil.rmtree(root)

    ## Part 1: Mode I (incremental)
    print("\n=== Part 1: Mode I (incremental) ===")
    tw = ForwardModelPydoit(root=root + 'pydoit/', name='cantilever', base_fw_builder_callable=base_fw_builder_callable, run_callable=run_callable
                            , base_inputs=base_inputs, verbosity=1)
    print(f"ID of the base: {tw.base_ID}")
    for theta in thetas_incremental:
        ID = tw.run(theta) # (the third one is up-to-date, and is skipped)
        print(f"theta={theta}: ID={ID}, force_left_y={get_force(tw, ID)}, folder: {tw.run_dir(ID)}")
    n_runs = 0 if tw.fw is None else len(tw.fw.records) # (the forward model is not built, if all runs are up-to-date)
    print(f"Number of runs performed by the forward model in this process: {n_runs} (for {len(thetas_incremental)} thetas)")

    ## Part 2: Mode II (batches, in n_workers separate processes)
    print("\n=== Part 2: Mode II (batches) ===")
    # (a) The master allocates the IDs of the whole batch (only the master allocates IDs).
    master = ForwardModelPydoit(root=root + 'pydoit/', name='cantilever', base_fw_builder_callable=base_fw_builder_callable, run_callable=run_callable
                                , base_inputs=base_inputs, verbosity=1)
    IDs = master.allocate_batch(thetas_batch)
    print(f"IDs of the batch: {IDs}")
    # (b) The runs are distributed over separate processes (workers), each of which runs its own subset of IDs.
    master.run_ids(IDs, n_workers=n_workers) # (returns when all workers have finished)
    # (c) Any process can read any result from the folders of the runs.
    for theta, ID in zip(thetas_batch, IDs):
        print(f"theta={theta}: ID={ID}, force_left_y={get_force(master, ID)}")
    print(f"The forward model has been built in this (master) process: {master.fw is not None}")

    ## Part 3: the same thetas again (even with a different number of workers, nothing is run again)
    print("\n=== Part 3: running the same thetas again ===")
    tw_again = ForwardModelPydoit(root=root + 'pydoit/', name='cantilever', base_fw_builder_callable=base_fw_builder_callable, run_callable=run_callable
                                  , base_inputs=base_inputs, verbosity=1)
    IDs_again = tw_again.run_batch(thetas_incremental)
    IDs_batch_again = tw_again.run_batch(thetas_batch, n_workers=2) # (a different number of workers than in Part 2)
    print(f"IDs: {IDs_again} and {IDs_batch_again}; the forward model has been built in this process: {tw_again.fw is not None}")

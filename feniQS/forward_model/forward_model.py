import os, copy, time
from dataclasses import dataclass
import numpy as np
from feniQS.problem.model_time_varying import *

pth_forward_model = CollectPaths('./feniQS/forward_model/forward_model.py')
pth_forward_model.add_script(pth_model_time_varying)

def get_reaction_forces_outputs(model, reaction_places):
    """
    Outputs {'force_<place>': np.ndarray} with the sum over DOFs of the reaction forces at the checkpoints, per reaction place.
    The outputs (which are small) are also written to 'reaction_forces.yaml' in the folder of the model.
    """
    rf = model.pps[0].reaction_forces_checked # hierarchy: reactions-group, time, DOFs
    assert len(rf) == len(reaction_places), f"{len(rf)} reaction groups, but {len(reaction_places)} reaction places."
    outputs = {f"force_{place}": np.array([float(np.sum(f)) for f in rf[i]]) for i, place in enumerate(reaction_places)}
    yamlDump_pyObject_toDict({k: v.tolist() for k, v in outputs.items()}, model._path + 'reaction_forces.yaml')
    return outputs

@dataclass
class QSMForwardResult:
    """
    Record of one run of a QSMForwardModel.
        status: 'ok', 'aborted' (time-stepping aborted), 'error' (an exception was raised), or 'invalid' (non-finite outputs).
        outputs: dictionary {key: np.ndarray}, or None if status is not 'ok'.
    """
    theta: np.ndarray
    status: str
    outputs: dict = None
    computation_time_s: float = 0.
    path: str = ''
    message: str = ''

class QSMForwardModel:
    def __init__(self, model, solve_options, fw_theta_to_model_pars, model_updater
                 , model_par_names=None, extract_outputs='reaction_forces', root_path=None):
        """
        Forward model: maps a parameter vector 'theta' to outputs (dictionary) of a quasi-static model (QSM), which is built
        only once and reused (it is updated and its fields are reset for every run).
        model: QuasiStaticModel, with its BCs already imposed.
        solve_options: QuasiStaticSolveOptions. A copy is used, with plotting switched off and the reset of fields switched on.
        fw_theta_to_model_pars: callable, theta (np.ndarray) -> parameter values of the model (list, tuple or np.ndarray).
        model_updater: callable (model, model_pars) -> None, which updates the model with the parameter values
            (as an np.ndarray); e.g. lambda m, p: m.update_material_parameters({'E': p[0]}) for a plasticity model.
        model_par_names: (optional) list of names of the model parameters, only for labeling them in 'run_inputs.yaml'.
        extract_outputs: either 'reaction_forces' (see 'get_reaction_forces_outputs', with places from solve_options.reaction_places)
            or a callable (model, **kwargs) -> {key: np.ndarray}. The kwargs are given to 'run' (see 'extract_kwargs');
            'reaction_forces' takes no kwargs.
            Storing the outputs (if desired) is part of this callable ('reaction_forces' stores its small outputs).
            The folder of the model, where the results of the run are kept, is 'model._path'.
        root_path: if given, every run is by default (see 'run_dir' of 'run') in its own folder '<root_path>/<name>_<n>/', and the model is
            renamed to '<name>_<n>', where <name> is the name of the model when given here (this makes its files distinguishable).
            Otherwise, the path and the name of the model are kept (unless 'run_dir' is given).
            In every folder: log, summary, checkpoint files, 'run_inputs.yaml' (theta and the model parameters)
            and 'pars.yaml' (all parameters of the model).
        """
        if not isinstance(model, QuasiStaticModel):
            raise TypeError(f"The model must be a QuasiStaticModel. Got '{type(model).__name__}'.")
        self.model = model
        self.base_name = model._name
        self.solve_options = copy.copy(solve_options)
        self.solve_options._plot = False
        self.solve_options._reset = True
        self.fw_theta_to_model_pars = fw_theta_to_model_pars
        self.model_updater = model_updater
        self.model_par_names = None if model_par_names is None else list(model_par_names)
        if isinstance(extract_outputs, str):
            if extract_outputs != 'reaction_forces':
                raise ValueError(f"The only recognized string for 'extract_outputs' is 'reaction_forces'. Got '{extract_outputs}'.")
            extract_outputs = self._extract_reaction_forces
        self.extract_outputs = extract_outputs
        self.root_path = None if root_path is None else root_path.rstrip('/') + '/'
        self.records = [] # list of QSMForwardResult (all runs, in order)

    def _extract_reaction_forces(self, model):
        """ The built-in extraction of outputs ('reaction_forces'); it takes no kwargs. """
        return get_reaction_forces_outputs(model, self.solve_options.reaction_places)

    def update_model_name(self, name):
        """
        Sets the name of the model, which is used for naming its files.
        NOTE: Call this before 'update_model_path', since the log file is created (and named) when the path is updated.
        """
        self.model._name = name

    def update_model_path(self, path):
        """ Sets the folder of the model (log, summary, files); the log file of the previous path is released. """
        lg = self.model.logger.file
        for h in list(lg.handlers):
            h.close()
            lg.removeHandler(h)
        self.model._path = path.rstrip('/') + '/' # (also sets up a new log file)

    def _dump_run_inputs(self, theta, model_pars=None):
        """ Writes the inputs of the run (theta, and the model parameters given by it) to the folder of the model. """
        yamlDump_pyObject_toDict({'theta': theta.tolist()
                                  , 'model_par_names': self.model_par_names
                                  , 'model_pars': None if model_pars is None else model_pars.tolist()}
                                 , self.model._path + 'run_inputs.yaml')

    def run(self, theta, run_dir=None, extract_kwargs=None):
        """
        Runs the model at theta. Never raises for a failing simulation (see QSMForwardResult.status).
        run_dir: the folder of the run, which is created if needed. The model is renamed to the name of this folder, and its path is set to it.
            Default (None): '<root_path>/<name>_<n>/' with n as the number of runs of this forward model so far, plus one (if 'root_path'
            is given), otherwise the path and the name of the model are kept.
        extract_kwargs: dictionary of keyword arguments of 'extract_outputs' (default: empty).
            The built-in 'reaction_forces' takes none (a non-empty dictionary raises a TypeError, before any solve).
        """
        extract_kwargs = {} if extract_kwargs is None else extract_kwargs
        if len(extract_kwargs) > 0 and self.extract_outputs == self._extract_reaction_forces: # (to fail before any solve)
            raise TypeError(f"The built-in extraction of outputs ('reaction_forces') takes no extract_kwargs. Got {extract_kwargs}.")
        theta = np.array(theta, dtype=float)
        if run_dir is None and self.root_path is not None: # default folder of the run
            run_dir = f"{self.root_path}{self.base_name}_{len(self.records) + 1}/"
        if run_dir is not None:
            run_dir = run_dir.rstrip('/') + '/'
            os.makedirs(run_dir, exist_ok=True)
            self.update_model_name(os.path.basename(run_dir.rstrip('/'))) # (before the path)
            self.update_model_path(run_dir)
        t0 = time.perf_counter()
        status, outputs, message = 'ok', None, ''
        try:
            self._dump_run_inputs(theta) # (already recorded, if the following mapping fails)
            model_pars = self.fw_theta_to_model_pars(theta)
            if not isinstance(model_pars, (list, tuple, np.ndarray)):
                raise TypeError(f"'fw_theta_to_model_pars' must return a list, tuple or np.ndarray. Got '{type(model_pars).__name__}'.")
            model_pars = np.array(model_pars, dtype=float)
            if self.model_par_names is not None and len(self.model_par_names) != len(model_pars):
                raise ValueError(f"{len(model_pars)} model parameters, but {len(self.model_par_names)} names.")
            self._dump_run_inputs(theta, model_pars)
            self.model_updater(self.model, model_pars)
            self.model.yamlDump_pars() # all parameters of the model, as updated for this run
            ts, _ = self.model.solve(self.solve_options, write_pars=False, _show_plot=False)
            if ts.aborted:
                status, message = 'aborted', 'Time-stepping aborted (time-step became too small).'
                self._close_post_processors()
            else:
                outputs = self.extract_outputs(self.model, **extract_kwargs)
                if not all(np.all(np.isfinite(v)) for v in outputs.values()):
                    status, message, outputs = 'invalid', 'Non-finite outputs.', None
        except Exception as e:
            status, message, outputs = 'error', f"{type(e).__name__}: {e}", None
            self._close_post_processors()
        res = QSMForwardResult(theta=theta, status=status, outputs=outputs,
                               computation_time_s=time.perf_counter() - t0,
                               path=self.model._path, message=message)
        self.records.append(res)
        return res

    def __call__(self, theta, run_dir=None, extract_kwargs=None):
        """ Returns the outputs (dictionary) at theta, or None if the simulation failed (see self.records[-1].status). """
        return self.run(theta, run_dir=run_dir, extract_kwargs=extract_kwargs).outputs

    def _close_post_processors(self): # (the time-stepper closes them only after a complete run)
        for pp in getattr(self.model, 'pps', []):
            try:
                pp.close_files()
            except Exception:
                pass
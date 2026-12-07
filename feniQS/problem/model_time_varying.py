from datetime import datetime
from feniQS.general.parameters import *
from feniQS.general.general import *
from feniQS.problem.problem import *
from feniQS.problem.time_stepper import *
from feniQS.general.yaml_functions import *

pth_model_time_varying = CollectPaths('./feniQS/problem/model_time_varying.py')
pth_model_time_varying.add_script(pth_general)
pth_model_time_varying.add_script(pth_problem)
pth_model_time_varying.add_script(pth_time_stepper)
pth_model_time_varying.add_script(pth_yaml_functions)

class QuasiStaticSolveOptions(ParsBase):
    def __init__(self, solver_options=None, **options_dict):
        ## SOLVER
        if solver_options is None:
            solver_options = get_fenicsSolverOptions()
        self.solver_options = remove_ineffective_fenicsSolverOptions(solver_options, _print=True)
        if len(options_dict)==0: # Default values are set
            ## TIME (general)
            self.t_start = 0.
            self.t_end = 1.
            self.checkpoints = [] # determining LOAD-STEPs
            self.dt = None
            self.dt_max = 1.0
            self.dt_min = 1e-6
            ## TIME (adaptive)
            self.increase_num_iter = 8
            self.increase_factor = 1.2
            ## POST-PROCESS
            self.reaction_places = []
            self.stress_places = []
            ## OTHERs
            self._reset = True
            self._plot = True
        else: # Get froma a dictionary
            self.__dict__.update(options_dict)
        
    def yamlDump_toDict(self, _path, _name='solve_options'):
        ParsBase.yamlDump_toDict(self, _path=_path, _name=_name)

class QuasiStaticModel:
    """
    This is a base class, whose methods "establish_model" and "build_solver" must be overwritten.
    Also, some other methods can be over- or further- written; e.g.: set_pps, solve.
    """
    def __init__(self, pars, softenned_pars=[], _path=None, _name='QuasiStaticModel'):
        self.pars = pars
        self.soften_pars(softenned_pars)
        self._name = _name
        self._path = _path
        
        self.fen = None
        self.established = False
        self.time_varying_loadings = {}
        self.establish_model()
        
        self.solver_built = False
        
        ## PRE-PROCESS
        self.prep_methods = [] # methods called prior to every time-step (e.g. for adjusting loads/BCs) --> See TimeStepper
        self.prep_args = {} # optional arguments (dictionary) to the prep_methods
        ## POST-PROCESS
        self.pps = []
    
    def __setattr__(self, name, value):
        super().__setattr__(name, value) # standard self.name=value
        if name=='_path': # If we change the path, we then update the logger, accordingly.
            if self._path is None:
                self._path = './QS_MODELs/' + self._name + '/'
            self._make_logger_and_path()
        elif name=='penalty_dofs' and hasattr(self, 'fen'):
            self.fen.penalty_dofs = value
    
    def soften_pars(self, softenned_pars_list):
        self.softenned_pars = softenned_pars_list
        self.pars.soften(self.softenned_pars)
        
    def _make_logger_and_path(self):
        make_path(self._path)
        self.logger = LoggerSetup(self._path + self._name + '.log')
        self.logger.file.info("##### PRE-PROCESSING #####")
    
    def revise_BCs(self, remove=False, new_BCs=None, new_BCs_dofs=None, _as='hom', label=''):
        """
        label: (optional) name of the revision (so far, only used in the warning message).
        """
        try:
            n_hom_0, n_inhom_0 = len(self.fen.bcs_DR_dofs), len(self.fen.bcs_DR_inhom_dofs)
            self.fen.revise_BCs(remove=remove, new_BCs=new_BCs, new_BCs_dofs=new_BCs_dofs, _as=_as)
            n_hom, n_inhom = len(self.fen.bcs_DR_dofs), len(self.fen.bcs_DR_inhom_dofs)
            _kind = 'homogeneous' if _as=='hom' else 'inhomogeneous'
            _n_added = n_hom if _as=='hom' else n_inhom
            if not remove:
                _n_added -= n_hom_0 if _as=='hom' else n_inhom_0
            _msg = (f"The BCs of the model have been modified" + (f" ({label})" if label else "") + ": "
                    + (f"removed {n_hom_0 + n_inhom_0} Dirichlet DOFs and " if remove else "")
                    + f"added {0 if new_BCs is None else len(new_BCs)} {_kind} BC(s) with {_n_added} DOFs. "
                    + f"Total Dirichlet DOFs: {n_hom + n_inhom} (homogeneous: {n_hom}, inhomogeneous: {n_inhom}). "
                    + "Consider rebuilding the solver with desired solve_options.")
            import textwrap
            _msg = "\tWARNING (revise_BCs):\n" \
                + textwrap.fill(_msg, width=100, initial_indent="\t", subsequent_indent="\t") # indented (also the wrapped lines)
            self.logger.console.warning(_msg)
            self.logger.file.warning(_msg)
        except Exception as e:
            raise AttributeError(f"The model has no fenics object yet. Reconsider establish_model routine.\n{e}")
    
    def _log_header(self):
        lg = self.logger.file
        lg.info("\n##### PROBLEM & SETTINGs #####")
        lg.info(f"=== Quasi-static solve of '{self._name}' | Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
        lg.info(f"Total DOFs = {self.fen.get_i_full().dim()} | Dirichlet DOFs: homogeneous = {len(self.fen.bcs_DR_dofs)}"
                f", inhomogeneous = {len(self.fen.bcs_DR_inhom_dofs)}")
        lg.info(f"Peak RAM of this process so far (the built model) = {get_peak_ram_gb():.2f} GB")
        lg.info(f"MPI processes = {df.MPI.size(self.fen.mesh.mpi_comm())} | OMP_NUM_THREADS = {os.environ.get('OMP_NUM_THREADS')}"
                f" | Available CPU cores = {os.cpu_count()}")
        lg.info("\n##### SOLVE & POST-PROCESSING #####")

    def _log_summary(self, ts):
        """ Writes the summary of the time-stepping to the log file and to 'solve_summary.yaml'. """
        s = ts.get_summary()
        s['num_mpi_processes'] = df.MPI.size(self.fen.mesh.mpi_comm())
        lg = self.logger.file
        lg.info(f"\n##### SUMMARY ({'ABORTED' if s['aborted'] else 'completed'}) #####")
        def _value_str(k, v): # for times in seconds (keys ending with '_s'), minutes and hours are added in parentheses when large
            if not isinstance(v, float):
                return f"{v}"
            s_v = f"{v:.1f}" if v >= 1e3 else f"{v:.4g}"
            if k.endswith('_s') and v >= 300.:
                minutes = v / 60.
                s_v += f" ({minutes:.1f} min = {minutes / 60.:.1f} h)" \
                    if minutes >= 300. else f" ({minutes:.1f} min)"
            return s_v
        for k, v in s.items():
            if k in ('aborted', 'num_mpi_processes'): # These two are excluded to avoid duplication
                continue
            lg.info(f"{k} = {_value_str(k, v)}")
        yamlDump_pyObject_toDict(s, self._path + 'solve_summary.yaml')
        return s

    def establish_model(self): # must be overwritten
        ### MESH ###
        ### MATERIAL ###
        ### FEniCS PROBLEM ###
        ### BCs and LOADs ###
        pass
        
    def build_solver(self, solve_options): # must be overwritten
        ### BUILD SOLVER ###
        pass
    
    def set_pps(self, solve_options):
        ### POST-PROCESS ###
        pass

    def solve(self, solve_options, other_pps=[], _reset_pps=True, write_pars=True, _show_plot=True):
        if not self.established:
            raise NotImplementedError("No FEniCS model has yet been built. "
                + "Consider overwriting method 'establish_model' in the model class.")
        else:
            if isinstance(solve_options, dict):
                solve_options = QuasiStaticSolveOptions(**solve_options)
            if not self.solver_built:
                self.build_solver(solve_options)
            if not self.solver_built:
                raise NotImplementedError("No solver has yet been built. "
                    + "Consider overwriting method 'build_solver' in the model class.")
            t_end = solve_options.t_end
            checkpoints = solve_options.checkpoints
            t_start = solve_options.t_start
            dt = solve_options.dt
            increase_num_iter = solve_options.increase_num_iter
            increase_factor = solve_options.increase_factor
            dt_min = solve_options.dt_min
            dt_max = solve_options.dt_max
            if solve_options._reset:
                self.fen.reset_fields()
            # Post-processing
            if _reset_pps:
                self.set_pps(solve_options)
            self.pps += other_pps
            
            # define time-stepper
            if isinstance(self.fen.solver, (df.LinearVariationalSolver, MyKrylovSolver)): # linear solvers
                residual_title = "Linear solver's residual norm (abs) at free DOFs"
            else: # nonlinear solvers
                residual_title = "Nonlinear solver's residual norm (abs)"
            ts = TimeStepper(self.fen.solve, self.pps, \
                             time_adjusting_methods=self.prep_methods, time_adjusting_args=self.prep_args, \
                             logger=self.logger.file, solution_field=self.fen.get_F_and_u()[1], \
                             increase_num_iter=increase_num_iter, increase_factor=increase_factor, _dt_min=dt_min, _dt_max=dt_max, \
                             solve_info_function=getattr(self.fen, 'get_solve_info', None), residual_title=residual_title)
            # solve
            if dt==None:
                dt = t_end / 50.
            self._log_header()
            iterations = ts.adaptive(t_end=t_end, t_start=t_start, dt=dt, checkpoints=checkpoints)
            self._log_summary(ts)
            if solve_options._plot:
                fig = plt.figure()
                plt.plot(ts.ts, iterations, marker='.')
                plt.title('Number of iterations over time\nSum = ' + str(sum(iterations)) + ', # time steps = ' + str(len(ts.ts)))
                plt.xlabel('t')
                plt.ylabel('Iterations number')
                plt.savefig(self._path + 'iterations.png', bbox_inches='tight', dpi=300)
                if _show_plot:
                    plt.show()
                plt.close()
            if write_pars:
                self.yamlDump_pars()
                yamlDump_pyObject_toDict(solve_options, self._path + 'solve_options.yaml')
                # FEM features (e.g. number of total DOFs & number of DOFs for BCs)
                fem_features = {'num_DOFs_total': self.fen.get_i_full().dim()}
                _a = 0
                for i, bc_DR in enumerate(self.fen.bcs_DR):
                    _n = len(bc_DR.get_boundary_values())
                    fem_features[f"num_DOFs_BC_DR_hom_{i+1}"] = _n
                    _a += _n
                assert _a==len(self.fen.bcs_DR_dofs) \
                    , (f"The total number of DOFs for Dirichlet BCs is not consistent with "
                       f"the sum of DOFs of individual DR BCs.\n{_a} != {len(self.fen.bcs_DR_dofs)}")
                fem_features[f"num_DOFs_BCs_DR_hom_total"] = _a
                _b = 0
                for i, bc_DR_inhom in enumerate(self.fen.bcs_DR_inhom):
                    _n = len(bc_DR_inhom.get_boundary_values())
                    fem_features[f"num_DOFs_BC_DR_inhom_{i+1}"] = _n
                    _b += _n
                assert _b==len(self.fen.bcs_DR_inhom_dofs) \
                    , (f"The total number of DOFs for inhomogeneous Dirichlet BCs is not consistent with "
                       f"the sum of DOFs of individual inhomogeneous DR BCs.\n{_b} != {len(self.fen.bcs_DR_inhom_dofs)}")
                fem_features[f"num_DOFs_BCs_DR_inhom_total"] = _b
                fem_features[f"num_DOFs_BCs_DR_total"] = _a + _b
                _c = len(self.fen.bcs_NM_dofs)
                fem_features[f"num_DOFs_BCs_NM_total"] = _c
                yamlDump_pyObject_toDict(fem_features, self._path + 'fem_features.yaml')
            
            return ts, iterations, solve_options
    
    def yamlDump_pars(self, file_name=None):
        d2 = self.pars.get_hardened_dict()
        if file_name is None:
            file_name = self._path + 'pars.yaml'
        yamlDump_pyObject_toDict(d2, file_name)
    
    def get_reaction_dofs(self, reaction_places):
        pass
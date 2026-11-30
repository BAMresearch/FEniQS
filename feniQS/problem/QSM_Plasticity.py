"""
QSM:
    Quasi Static Model
"""
from feniQS.problem.model_time_varying import *
from feniQS.problem.problem_plastic import *
from feniQS.problem.post_process import *
from feniQS.general.yaml_functions import *

pth_QSM_Plasticity = CollectPaths('./feniQS/problem/QSM_Plasticity.py')
pth_QSM_Plasticity.add_script(pth_model_time_varying)
pth_QSM_Plasticity.add_script(pth_problem_plastic)
pth_QSM_Plasticity.add_script(pth_post_process)
pth_QSM_Plasticity.add_script(pth_yaml_functions)

def get_QSM_Plasticity(pars_struct, cls_struct, pars_plasticity, _path=None, _name=None):
    struct = cls_struct(pars=pars_struct, _path=_path, _name=_name)
    return QSModelPlasticity(pars=pars_plasticity, struct=struct, _path=_path, _name=_name)

class QSModelPlasticity(QuasiStaticModel):
    def __init__(self, pars, struct, _path=None, _name=None \
                 , penalty_dofs=[], penalty_weight=0.):
        if isinstance(pars, dict):
            pars = ParsBase(**pars)
        ## The parameters of model might include structure parameters, thus, it must be updated accordingly.
        if struct.pars is not None:
            for kp in pars.__dict__.keys():
                if kp in struct.pars.__dict__.keys():
                    pars.__dict__[kp] = struct.pars.__dict__[kp]
        if _name is None:
            _name = 'QsPlasticity_' + struct._name
        self.struct = struct
        if not pars.mat_type.lower()=='plasticity':
            raise ValueError('The material type must be plasticity.')
        self.penalty_dofs = penalty_dofs
        self.penalty_weight = df.Constant(penalty_weight)
        QuasiStaticModel.__init__(self, pars, pars.softenned_pars, _path, _name)
    
    def establish_model(self): # over-written
        if self.pars._write_files:
            _n = 'model' if self._name=='' else self._name
            write_to_xdmf(self.struct.mesh, xdmf_name=_n+'_mesh.xdmf', xdmf_path=self._path)
        
        ### MATERIAL ###
        mat = self._build_material_model(self.pars)

        ### PROBLEM ###
        self.fen = FenicsPlastic(mat, self.struct.mesh, fen_config=self.pars \
                                 , dep_dim=self.struct.mesh.geometric_dimension())
        # build variationals
        try:
            sigma_scale = self.struct.special_fenics_fields['sigma_scale']
        except KeyError:
            sigma_scale = 1.0
        self.fen.bcs_NM_tractions, self.fen.bcs_NM_measures = self.struct.get_tractions_and_dolfin_measures()
        self.fen.concentrated_forces = self.struct.get_concentrated_forces()
        self.time_varying_loadings = {}
        for direction, cfs in self.fen.concentrated_forces.items():
            for i, cf in enumerate(cfs):
                ff = cf['value']
                if (isinstance(ff, df.Expression) or isinstance(ff, df.UserExpression)) and hasattr(ff, 't'):
                    self.time_varying_loadings.update({f"f_concentrated_{direction}_{i}": ff})
        self.fen.build_variational_functionals(f=self.pars.f, integ_degree=self.pars.integ_degree, expr_sigma_scale=sigma_scale)
        self.fen.bcs_NM_dofs = self.struct.get_tractions_dofs(i_full=self.fen.get_i_full(), i_u=self.fen.get_iu())
        
        ### POST-PROCESS (default: regardless of solve_options) ###
        self.pps_default = {} # By default, no postprocessor (e.g. to compute/store residuals, for analytical computation of Jacobian)
        
        self.established = True
        
        self._commit_struct_to_model()
    
    def _build_material_model(self, pars):
        """
        Builds the (NumPy-based) material model from the material-related parameters of 'pars'.
        """
        if pars.yield_surf['type'].lower()=='von-mises':
            sig0 = pars.yield_surf['pars']['sig0']
            hardening_isotropic_law = {
                'law': pars.hardening_isotropic['law'],
                'modulus': pars.hardening_isotropic['modulus'],
                'sig_u': pars.hardening_isotropic['sig_u'],
            }
            yf = Yield_VM(sig0, constraint=pars.constraint
                          , hardening_isotropic_law=hardening_isotropic_law)
            if pars.hardening_isotropic['modulus'] == 0: ## perfect plasticity (No hardening)
                mat = PlasticConsitutivePerfect(E=pars.E+pars.E_min \
                                                , nu=pars.nu, constraint=pars.constraint, yf=yf)
            else: ## Isotropic-hardenning plasticity
                hhp = pars.hardening_isotropic['hypothesis']
                if hhp.lower() == 'unit':
                    ri = RateIndependentHistory() # p = 1, i.e.: kappa_dot = lamda_dot
                elif hhp.lower() == 'plastic-work':
                    ri = RateIndependentHistory_PlasticWork(yf) # kappa_dot = plastic work rate
                else:
                    raise ValueError(f"The provided isotropic hardening hypothesis '{hhp}' is not recognized/implemented.")
                mat = PlasticConsitutiveRateIndependentHistory(E=pars.E+pars.E_min \
                                                               , nu=pars.nu, constraint=pars.constraint, yf=yf, ri=ri)
        else:
            raise NotImplementedError(f"The plasticity model for the given yield surface type '{pars.yield_surf['type']}' is not implemented.")
        return mat

    def update_material_parameters(self, pars, reset_fields=True):
        """
        Updates the material parameters of the model (E, E_min, nu, yield_surf, hardening_isotropic) and rebuilds the material model.
        NOTE: Only these material parameters are effective.
            Any non-material-related parameters in 'pars' (e.g. mesh, element degrees, loading) is ignored.
            Also, 'constraint' is checked, because it must not change w.r.t. the already-built problem.
        pars: PlasticityPars (a full set of parameters) or a dictionary.
            A dictionary is merged (also its nested dictionaries) into the current parameters;
            e.g. {'E': 1200., 'yield_surf': {'pars': {'sig0': 11.}}}.
        reset_fields: If True, the fields of the problem (displacement, plastic strain, history variables, ...)
            are reset. If False, they are kept, while they still correspond to the previous material.
        """
        keys = ('E', 'E_min', 'nu', 'yield_surf', 'hardening_isotropic')
        def _merge(base, new): # returns a merged copy of the dictionary 'base'
            merged = dict(base)
            for k, v in new.items():
                merged[k] = _merge(base[k], v) if (isinstance(v, dict) and isinstance(base.get(k), dict)) else v
            return merged
        if isinstance(pars, dict):
            new_pars = PlasticityPars(**_merge(self.pars.__dict__, pars))
        else:
            new_pars = pars
        if new_pars.constraint != self.pars.constraint:
            raise ValueError(f"The constraint of the model cannot be changed ('{self.pars.constraint}' to '{new_pars.constraint}').")
        self.fen.mat = self._build_material_model(new_pars)
        for k in keys:
            self.pars.__dict__[k] = copy.deepcopy(new_pars.__dict__[k])
        if reset_fields:
            self.fen.reset_fields()

    def build_solver(self, solve_options):
        ### BUILD SOLVER ###
        tvls = list(self.time_varying_loadings.values()) # The order does not matter for adjusting 't' of time_varying_loadings
        self.fen.build_solver(solver_options=solve_options.solver_options, time_varying_loadings=tvls)
        self.solver_built = True

    def set_pps(self, solve_options, DG_degree=0):
        self.pps = []
        reaction_dofs = self.get_reaction_dofs(reaction_places=solve_options.reaction_places)
        _n = 'model' if self._name=='' else self._name
        self.pps.append(PostProcessPlastic(self.fen, _n, self._path \
                        , reaction_dofs=reaction_dofs, write_files=self.pars._write_files, DG_degree=DG_degree))
        for pp in self.pps_default.values():
            self.pps.append(pp)
    
    def solve(self, solve_options, other_pps=[], _reset_pps=True, write_pars=True, _show_plot=True):
        ts, iterations, solve_options = QuasiStaticModel.solve(
            self, solve_options=solve_options, other_pps=other_pps
          , _reset_pps=_reset_pps, write_pars=write_pars, _show_plot=_show_plot)
        return ts, iterations
    
    def _commit_struct_to_model(self):
        """
        To commit BCs and time-varying loadings from structure to the model.
        Also, to handle penalizing DOFs; i.e. putting linear springs at certain DOFs.
        """
        bcs_hom, bcs_inhom = self.struct.get_BCs(i_u=self.fen.get_iu(), fresh=True)
        self.time_varying_loadings.update(self.struct.get_time_varying_loadings())
        bcs_hom_bcs = [bc['bc'] for bc in bcs_hom.values()]
        bcs_hom_dofs = [bc['bc_dofs'] for bc in bcs_hom.values()]
        bcs_inhom_bcs = [bc['bc'] for bc in bcs_inhom.values()]
        bcs_inhom_dofs = [bc['bc_dofs'] for bc in bcs_inhom.values()]
        self.revise_BCs(remove=True, new_BCs=bcs_hom_bcs, new_BCs_dofs=bcs_hom_dofs,
                        _as='hom', label='&'.join(bcs_hom.keys()))
        self.revise_BCs(remove=False, new_BCs=bcs_inhom_bcs, new_BCs_dofs=bcs_inhom_dofs,
                        _as='inhom', label='&'.join(bcs_inhom.keys()))
        
        penalty_features = self.struct.get_penalty_features(self.fen.get_iu())
        if len(penalty_features)>0:
            pws = [] # penalty weights
            pdofss = []
            for penalty in penalty_features.values():
                pw = penalty['weight']
                if penalty['u0']!=0. or not any([isinstance(pw, a) for a in [int, float, np.float64]]):
                    raise NotImplementedError(f"Penalty feature is not implemented for nonzero reference disp. and for non-uniform penalty weight.")
                pw0 = pw if len(pws)==0 else pws[-1]
                if pw!=pw0:
                    raise NotImplementedError(f"Penalty feature is not implemented for multiple different penalty weights.")
                pws.append(pw)
                pdofss += penalty['dofs']
            self.penalty_dofs = pdofss
            self.penalty_weight.assign(pw) # the same
    
    def get_reaction_dofs(self, reaction_places):
        return self.struct.get_reaction_dofs(reaction_places, i_u=self.fen.get_iu())

def run_QSM_plasticity_default(pars, solve_options, cls_struct
                             , _name=None, _path=None, _msg=True, _return=True, _show_plot=True):
    ### MODEL ###
    model = get_QSM_Plasticity(
        pars_struct=pars,
        cls_struct=cls_struct,
        pars_plasticity=pars,
        _path=_path,
        _name=_name,
    )
    ### SOLVE ###
    model.solve(solve_options, _show_plot=_show_plot)
    ### POST-PROCESS ###
    pp0 = model.pps[0]
    ## Reaction forces
    try:
        rps = solve_options.reaction_places
    except AttributeError:
        rps = solve_options['reaction_places']
    tits = [f"Reaction force at {rp}" for rp in rps]
    file_names = [f"{model._path}reaction_force_{rp}" for rp in rps]
    fss = pp0.plot_reaction_forces(tits=tits, full_file_names=file_names, _show_plot=_show_plot)
    try:
        struct_loadings = model.struct.loadings
        for ip, rp in enumerate(rps):
            try:
                struct_loading = struct_loadings[rp]
                loaded_us = evaluate_expression_of_t(struct_loading, ts=pp0.ts)[1]
                fs = fss[ip]
                fig = plt.figure()
                plt.plot(loaded_us, fs, marker='*', linestyle='--')
                plt.title(f"Load-displacement at {rp}")
                plt.xlabel('Displacement')
                plt.ylabel('Force')
                file_name = f"{model._path}load_displacement_{rp}"
                plt.savefig(f"{file_name}.png", bbox_inches='tight', dpi=500)
                if _show_plot:
                    plt.show()
                plt.close()
                ld = np.array([loaded_us, fs]).T
                yamlDump_array(ld, f"{file_name}.yaml")
            except KeyError:
                print(f"WARNING (Post-process):\n\tThe structure's loadings attribute does not include reaction_place={rp}. Respective load-displacement data was not extracted.")
    except AttributeError:
        print(f"WARNING (Post-process):\n\tThe structure has no attribute 'loadings' containing dictionary of loading signals. No load-displacement data was extracted.")
    ## Stresses
    try:
        sps = solve_options.stress_places
    except AttributeError:
        sps = solve_options['stress_places']
    try:
        stress_points = model.struct.get_coordinates(coordinate_places=sps, resolution=None)
        for sp in sps:
            _points = stress_points[sp]
            if (_points is None) or (len(_points)==0):
                print(f"WARNING (Post-process):\n\tStructure's 'get_coordinates' method returned no points for stress_place '{sp}'. Respective stress data was not extracted.")
            else:
                _points = np.array(_points)
                _stresses = pp0.eval_checked_sig(points=_points)
                _sig_comp = np.array(_stresses['components']) # hierarchy : time, points, stress_components
                _sig_VM = np.array(_stresses['VM']) # hierarchy : time, points
                yamlDump_array(_points, f"{model._path}coordinates_{sp}.yaml")
                yamlDump_array(_sig_comp, f"{model._path}stresses_components_{sp}.yaml")
                yamlDump_array(_sig_VM, f"{model._path}stresses_VM_{sp}.yaml")
                _strains = pp0.eval_checked_eps(points=_points)
                _eps_comp = np.array(_strains['components']) # hierarchy : time, points, strain_components
                _eps_VM = np.array(_strains['VM']) # hierarchy : time, points
                yamlDump_array(_eps_comp, f"{model._path}strains_components_{sp}.yaml")
                yamlDump_array(_eps_VM, f"{model._path}strains_VM_{sp}.yaml")
    except (NotImplementedError):
        print(f"WARNING (Post-process):\n\tAll stress_places '{sps}' were ignored. The 'get_coordinates' method is not implemented/overwritten for the respective structure.")
    ### RETURNs ###
    if _msg:
        print(f"Quasi-static plasticity results stored in:\n\t'{model._path}'.")
    if _return:
        return model
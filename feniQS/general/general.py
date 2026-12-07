import logging
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import copy

try:
    import seaborn as sns
    sns.set_theme(style="darkgrid") # style must be one of: white, dark, whitegrid, darkgrid, ticks
except ModuleNotFoundError:
    print(f"\n\n\t{'-' * 70}\n\tWARNING: It is recommended to install 'seaborn' to get nicer plots.\n\t{'-' * 70}\n\n")

from pathlib import Path
ROOT_FEniQS = Path(__file__).parent.parent.parent # The root directory of the whole repository

class CollectPaths:
    def __init__(self, relative_path, ROOT=ROOT_FEniQS):
        """
        relative_path:
            The relative path of a file w.r.t. the given ROOT.
        """
        if relative_path[0]=='.':
            relative_path = relative_path[1:]
        self.path0 = os.path.abspath(f"{ROOT}{relative_path}")
        if not os.path.isfile(self.path0):
            raise ValueError(f"The given 'path0 = {self.path0}' does not point to any file.")
        self.ROOT = ROOT
        self.pths = [self.path0]
    def add_script(self, script_collector):
        for p in script_collector.pths:
            if p not in self.pths:
                self.pths.append(p)
    def add_path(self, pth):
        if pth not in self.pths:
            self.pths.append(pth)
    @staticmethod
    
    def merge_pths(list_of_pths):
        assert isinstance(list_of_pths, list)
        assert all([isinstance(p, list) for p in list_of_pths])
        paths = []
        for pths in list_of_pths:
            for p in pths:
                if p not in paths:
                    paths.append(p)
        return paths

    @staticmethod
    def merge_pths_of_collectors(collectors):
        assert isinstance(collectors, list)
        assert all([isinstance(c, CollectPaths) for c in collectors])
        pths = []
        for c in collectors:
            for p in c.pths:
                if p not in pths:
                    pths.append(p)
        return pths

pth_general = CollectPaths('./feniQS/general/general.py')

def rotate_points_around_point_2D(XYs, theta, origin=np.array([[0, 0]])):
    """
    It rotates a bunch of points (XYs) around a given point (origin) for theta 'radians'.
    """
    XYs = np.array(XYs)
    assert XYs.shape[1] == 2
    c, s = np.cos(theta), np.sin(theta)
    rot_matrix = np.array([[c, s], [-s, c]])
    return np.dot(XYs - origin, rot_matrix) + origin

def determinant_or_pseudo_determinant(A, return_log=False, zero_eigen_value_thr=1e-10):
    minus_ps = [100, 200, 300, 400, 500]
    p_max = max([p for p in minus_ps if not np.log(10.**(-p))==-np.inf])
    zero_det_thr = 10. ** (- p_max)
    det = np.linalg.det(A)
    if det > zero_det_thr:
        if return_log:
            return np.log(det)
        else:
            return det
    else: # we compute pseudo-determinant
        print("\n\tWARNING:\n\t\tThe matrix given is very close to singular, therefore, a pseudo-determinant is computed.")
        evs = np.linalg.eigvals(A)
        evs.sort()
        if return_log:
            log_det = 0.
            for ev in evs:
                if ev > zero_eigen_value_thr:
                    log_det += np.log(ev)
            if np.imag(log_det) > zero_eigen_value_thr:
                print("\n\tWARNING:\n\t\tThe pseudo-determinant of the matrix given has turned out to be complex (log_det={log_det}). Only the real part is returned.")
            return np.real(log_det)
        else:
            det = 1.
            for ev in evs:
                if ev > zero_eigen_value_thr:
                    det *= ev
            if np.imag(det) > zero_eigen_value_thr:
                print("\n\tWARNING:\n\t\tThe pseudo-determinant of the matrix given has turned out to be complex ({det}). Only the real part is returned.")
            return np.real(det)

def static_condensation(A, sub_dofs):
    """
    https://en.wikipedia.org/wiki/Guyan_reduction
    https://en.wikipedia.org/wiki/Schur_complement
    """
    assert len(A.shape) == 2
    assert A.shape[0] == A.shape[1]
    assert max(sub_dofs) < A.shape[0]
    sub_dofs2 = [i for i in range(A.shape[0]) if i not in sub_dofs]
    Ar = A[np.ix_(sub_dofs, sub_dofs)]
    B = A[np.ix_(sub_dofs, sub_dofs2)]
    C = A[np.ix_(sub_dofs2, sub_dofs)]
    D = A[np.ix_(sub_dofs2, sub_dofs2)]
    return Ar - B @ np.linalg.inv(D) @ C

class MemoryTracker:
    def __init__(self):
        self.memory = []
        self.remarks = []
        self.pid = os.getpid()
        self("init")
    def __call__(self, remark):
        import psutil
        py = psutil.Process(self.pid)
        gb = py.memory_info()[0] / 2.0 ** 30
        self.remarks.append(remark)
        self.memory.append(gb)
    def plot_summary(self):
        m = np.asarray(self.memory)
        plt.plot(self.remarks, m - m[0], "-kx")
        plt.bar(self.remarks[1:], np.diff(m))
        plt.xticks(rotation=90)
        plt.ylabel("memory [GB]")
        plt.show()
    def __str__(self):
        s = ""
        for remark, mem in zip(self.remarks, self.memory):
            s += f"{remark:20}{mem-self.memory[0]:5.3f} GB\n"
        return s

def exp_spatial_correlation(points, cor_length=None, cor_length_scale=0. \
                            , cor_length_scale_feature='mean'):
    """
    If the cor_length is NOT given (is None), it is set to:
        'cor_length_scale * (Maximum OR Minimum OR Average) of dual distances between all points',
        which is decided by the input 'cor_length_scale_feature' beaing either of 'max', 'min', 'mean'.
        The 'cor_length_scale' is larger than 0 and usually less than 1.
    """
    import scipy.spatial as scispa
    distances = scispa.distance.cdist(points, points, metric='euclidean')
    assert all([(a==0.) for a in np.diag(distances)])
    if cor_length is None:
        assert (0. < cor_length_scale)
        off_diagonal_vector = distances[~np.eye(distances.shape[0], dtype=bool)]
        assert all([a not in off_diagonal_vector for a in np.diag(distances)])
        if cor_length_scale_feature=='mean':
            f = np.mean
        elif cor_length_scale_feature=='min':
            f = np.min
        elif cor_length_scale_feature=='max':
            f = np.max
        else:
            raise ValueError(f"The given input 'cor_length_scale_feature'='{cor_length_scale_feature}' is not implemented.")
        cor_length = f(off_diagonal_vector) * cor_length_scale
    return cor_length, np.exp(- distances / cor_length)

def compute_jacobian_cd(f, X, X_ids=None, _eps=1e-5, zero_thr=1e-10):
    """
    f: A callable with:
        input:  A long vector (X)
        output: Either a long vector or a dictionary whose values are long vectors.
    X: A long vector as the input to f (at which the jacobian is computed).
    X_ids: IDs of X with respect to which the jacobian is computed.
    """
    if X_ids is None:
        X_ids = range(len(X))
    l = len(X_ids)
    jac_cd = None # will be allocated as soon as 'f' is called first.
    def _allocate_jac_cd(an_f_output):
        if isinstance(an_f_output, dict):
            jac_cd = {}
            for k, f in an_f_output.items():
                jac_cd[k] = np.zeros((f.size, l))
        else: # array
            jac_cd = np.zeros((an_f_output.size, l))
        return jac_cd
    print(f"\n----- Computation of jacobian using central difference started with respect to {l} input entries. -----")
    for i_cd in range(l):
        ix = X_ids[i_cd]
        xi = X[ix]
        x_minus = copy.deepcopy(X)
        x_plus = copy.deepcopy(X)
        if abs(xi) <= zero_thr: # too close to zero
            dxi = 2. * _eps
            x_minus[ix] = xi - dxi/2.
            x_plus[ix] = xi + dxi/2.
        else:
            dxi = 2. * _eps * abs(xi)
            x_minus[ix] = xi - dxi/2.
            x_plus[ix] = xi + dxi/2.
        f_minus = copy.deepcopy(f(x_minus))
        f_plus = copy.deepcopy(f(x_plus))
        if jac_cd is None:
            jac_cd = _allocate_jac_cd(f_minus)
        if isinstance(f_plus, dict):
            for k in f_plus.keys():
                jac_cd[k][:, i_cd] = (f_plus[k] - f_minus[k]) / dxi
        else:
            jac_cd[:, i_cd] = ((f_plus - f_minus) / dxi)
    print(f"\n----- Computation of jacobian using central difference ended. -----")
    return jac_cd

def linear_interpolation_with_nearest_extrapolation(points, values, new_points):
    """
    This is NOT suitable if the domain (union of the given points) is non-convex:
        REASON: Some of new_points can be out of domain (which means they must be treated by 'extrapolation'),
        but they are still treated by 'interpolation', since the domain is non-convex.
    """
    from scipy.interpolate import griddata
    vals_nearest = griddata(points, values, new_points, method='nearest') # it somehow does extrapolation, too.
    fv = int(100 * np.max(abs(values))) # some filled value that is certainly not in data.
    vals = griddata(points, values, new_points, method='linear', fill_value=fv)
    _ids = np.where(vals==fv)[0] # detect extrapolation positions.
    vals[_ids] = vals_nearest[_ids] # replace 'fv' with nearest value at extrapolation positions detected.
    return vals

def nearest_values(points, values, new_points):
    from scipy.interpolate import griddata
    vals_nearest = griddata(points, values, new_points, method='nearest') # it somehow does extrapolation, too.
    return vals_nearest

def interANDextrapolation_with_Rbf(points, values, new_points, function='multiquadric'):
    assert points.shape[1]==new_points.shape[1]
    assert points.shape[0]==values.shape[0]
    assert points.shape[1] <= 3
    from scipy.interpolate import Rbf
    _mode = '1-D' if len(values.shape)==1 else 'N-D'
    _d = 3 - points.shape[1] # missing dimensions (up to 3)
    zz = np.zeros((points.shape[0], 1))
    zz_new = np.zeros((new_points.shape[0], 1))
    for _i in range(_d):
        points = np.concatenate((points, zz), axis=1)
        new_points = np.concatenate((new_points, zz_new), axis=1)
    rbfi = Rbf(points[:,0], points[:,1], points[:,2], values, function=function, mode=_mode)
    return rbfi(new_points[:,0], new_points[:,1], new_points[:,2])

def interANDextrapolation_with_weightedLS(
        points, values, new_points, function='linear',
        weight_function=None, points_tol=None,
        _print=False, regularization=1e-12):
    """
    Interpolation and extrapolation using weighted least squares (WLS),
    solving one independent linear model per output column.

    - If new_point coincides with a known point (within points_tol),
      its known value is returned (pure interpolation).
    - Else: solve WLS fit locally using distance-based weights.
    """
    # Basic checks
    if function!='linear':
        raise NotImplementedError(f"The given type of ansatz function '{function}' is not implemented.")
    n, dim = points.shape
    values = np.atleast_2d(values)
    lv = values.shape[1]
    assert dim == new_points.shape[1], "Dim mismatch between points and new_points."
    assert n == values.shape[0], "Mismatch in number of input points and values."
    
    # KDTree for fast NN search
    from scipy.spatial import cKDTree
    tree = cKDTree(points)

    # Determine interpolation tolerance if not provided
    if points_tol is None:
        if n > 1:
            dists, _ = tree.query(points, k=2)
            nn = dists[:, 1] # nearest distance (column 1) except a point to itself (column 0)
            nonzero = nn[nn > 0]
            points_tol = (np.min(nonzero) if nonzero.size else 1e-6) * 1e-8
        else:
            points_tol = 1e-12

    # Default weight function: inverse distance powered
    if weight_function is None:
        def weight_function(p0, _power=2.0, _factor=1.0):
            d = np.linalg.norm(points - p0, axis=1)
            d = np.clip(d, 1e-12, None) # avoid divide by zero
            return _factor * d ** (-_power)
    else:
        assert callable(weight_function)
    
    # A = [points | 1]: independent variables (with bias term)
    A = np.hstack((points, np.ones((n, 1))))  # (n, dim+1)

    # WLS for each new point
    eps = 1e-14
    vals_out = []
    for pn in new_points:
        # Check exact match
        dist, idx = tree.query(pn)
        if dist <= points_tol:
            vals_out.append(values[idx].copy())
            continue
        # Compute weights
        ws = np.asarray(weight_function(pn), dtype=float)
        if ws.shape[0] != n:
            raise ValueError("weight_function must return vector of length equal to number of points.")
        # Ensure nonnegative finite weights
        ws = np.nan_to_num(ws, nan=0.0, posinf=np.finfo(float).max)
        ws[ws < 0] = 0.0
        # If all weights zero: fallback to nearest neighbor
        if np.all(ws <= eps):
            vals_out.append(values[idx].copy())
            continue
        
        sqrt_w = np.sqrt(ws) # is multiplied to A and values, which would equivalenty mean weighing the error (A@X-values) with "ws".
        A_Wsq = sqrt_w[:, None] * A  # weighted A, element-wise
        A_Wsq_T_A_Wsq = A_Wsq.T @ A_Wsq
        A_Wsq_T_A_Wsq += regularization * np.eye(dim + 1)
        
        # Evaluate WLS separately per value column
        pred = np.zeros(lv)
        pn_ext = np.append(pn, 1.0)
        for j in range(lv):
            y_Wsq = sqrt_w * values[:, j]
            # Solve min || WA @ beta - Wy ||^2  → WA^T WA beta = WA^T Wy
            A_Wsq_T_y_Wsq = A_Wsq.T @ y_Wsq
            try:
                beta = np.linalg.solve(A_Wsq_T_A_Wsq, A_Wsq_T_y_Wsq)
            except np.linalg.LinAlgError:
                # fallback to least-squares
                beta, *_ = np.linalg.lstsq(A_Wsq, y_Wsq, rcond=None)
            pred[j] = beta @ pn_ext
        vals_out.append(pred)
        if _print:
            print(f"The data-point {pn} was interpolated/extrapolated using WLS.")
    return np.vstack(vals_out)

class SumRowsIn2DArray:
    def __init__(self, A, rows_groups, first_fix_row=None):
        assert (type(A)==np.ndarray)
        sh = A.shape
        assert (len(sh)==2)
        for g in rows_groups:
            for r in g:
                assert (r < sh[0])
        
        if first_fix_row is None:
            first_fix_row = sh[0]
        self.first_fix_row = first_fix_row
        
        joint_rows = [r for g in rows_groups for r in g]
        single_rows = [[i] for i in range(0, self.first_fix_row) if i not in joint_rows]
        fix_rows = [i for i in range(self.first_fix_row, sh[0]) ]
        
        self.rows_groups = rows_groups + single_rows
        self.A = A
        self._A_summed = np.zeros((len(self.rows_groups) + len(fix_rows), sh[1]))
        for i, r in enumerate(fix_rows):
            self._A_summed[len(self.rows_groups) + i, :] = self.A[r, :]
    @property
    def summed(self):
        for i, g in enumerate(self.rows_groups):
            self._A_summed[i,:] = 0.0
            for r in g:
                self._A_summed[i,:] += self.A[r]
        return self._A_summed

class Split2DArray:
    def __init__(self, A, rows_groups):
        assert (type(A)==np.ndarray)
        sh = A.shape
        assert (len(sh)==2)
        if rows_groups==[[]]:
            rows_groups=[]
        for g in rows_groups:
            for r in g:
                assert (r < sh[0])
        self.A = A
        self.rows_groups = rows_groups
        
        joint_rows = [r for g in rows_groups for r in g]
        self.rows_rest = [[i] for i in range(0, sh[0]) if i not in joint_rows] # single rows
        
        self._A_groups = np.zeros((len(self.rows_groups), sh[1]))
        self._A_rest = np.zeros((len(self.rows_rest), sh[1]))
        
    def split(self):
        for i, g in enumerate(self.rows_groups):
            self._A_groups[i,:] = 0.0
            for r in g:
                self._A_groups[i,:] += self.A[r]
        for i, r in enumerate(self.rows_rest):
            self._A_rest[i,:] = self.A[r] # single row
        return self._A_groups, self._A_rest

class ConcatenateBlockArray2D:
    """
    The instance of this class has a property "assembled" which will be concatenated from the actual value of a block array (A).
    self.A:
        the intended block array, whose all entries are:
            - either None
            - or 2-D np.array objects of the SAME shape
    self.assembled: 
        the assembled FULL 2-D array concatenated from blocks of self.A
    """
    def __init__(self, A):
        self.A = A
        self.Sh = self.A.shape
        self.sh = self.A[0][0].shape
        self._A = np.zeros((self.Sh[0]*self.sh[0], self.Sh[1]*self.sh[1])) # initiate
    @property
    def assembled(self):
        for i in range(self.Sh[0]):
            for j in range(self.Sh[1]):
                if self.A[i][j] is not None:
                    self._A[i*self.sh[0]:(i+1)*self.sh[0], j*self.sh[1]:(j+1)*self.sh[1]] = self.A[i][j][:,:]
        return self._A

class CallToGetUpdatedAttributes:
    """
    This is a helper class, whose instance will be called (without any argument) in order to return the last updated attributes of an object.
    This is needed because the attributes might have changed however any previous copy/reference of them have NOT been updated accordingly.
        obj: an object (instance) whose updated attributes are intended to be returned.
        attributes_list: list of strings denoting the attributes of obj (of course, must match the class from which obj is instanced).
    The __call__ method returns:
        a list containing the last updated values of the desired attributes. In case of only one attribute, it is returned directly (not in a list).
    """
    def __init__(self, obj, attributes_list):
        self.obj = obj
        self.attrs_list = attributes_list
    def __call__(self):
        atts = []
        for a in self.attrs_list:
            atts.append(getattr(self.obj, a))
        if len(self.attrs_list)==1:
            return atts[0]
        else:
            return atts

def animate_list_of_2d_curves(x_fix, ys_list, _delay=200 \
                              , xl='x', yl='y', _tit='Animation', _marker='', _linestyle='solid' \
                              , _path='./', _name='animate', _format='.gif', dpi=200):
    fig = plt.figure()
    dx = max(x_fix) - min(x_fix)
    dy = np.max(ys_list) - np.min(ys_list)
    dx_ = 0.02 * dx
    dy_ = 0.02 * dy
    ax = plt.axes(xlim=(min(x_fix) - dx_, max(x_fix) + dx_), ylim=(np.min(ys_list) - dy_, np.max(ys_list) + dy_) )
    ax.set_title(_tit)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    line, = ax.plot([], [], marker=_marker, linestyle=_linestyle)
    def init_():
        line.set_data([], [])
        return line,
    def animate_(i):
        line.set_data(x_fix, ys_list[i])
        return line,
    anim = FuncAnimation(fig, animate_, init_func=init_,
                        frames=len(ys_list), interval=_delay, blit=True)
    anim.save(_path+_name+_format, writer='imagemagick', dpi=dpi)

def plots_together(xs, ys, labels=None, x_label='x', y_label='y', _tit='PLOTS', _name='plots', _path='./', _format='.png', sz=14):
    assert len(xs)==len(ys)
    if labels is None:
        labels = [str(i+1) for i in range(len(xs))]
    assert len(xs)==len(labels)
    plt.figure()
    _markers = int(np.ceil(len(xs)/23)) * [",", ".", "o", "v", "^", "<", ">", "1", "2", "3", "4", "8", "s", "p", "P", "*", "h", "H", "+", "x", "X", "D", "d"]
    for i,x in enumerate(xs):
        plt.plot(x, ys[i], marker=_markers[i], label=labels[i])
    plt.title(_tit, fontsize=sz)
    plt.xlabel(x_label, fontsize=sz)
    plt.ylabel(y_label, fontsize=sz)
    plt.xticks(fontsize=sz)
    plt.yticks(fontsize=sz)
    plt.legend()
    plt.savefig(_path + _name + _format)
    plt.show()

def write_attributes(obj, _name='object', _path='./', _format='.txt'):
    make_path(_path)
    with open(_path + 'Attributes_of_' + _name + _format, 'w') as f:
        f.write('Attributes of ' + _name + ':\n')
        f.write('\n'.join(["%s = %s" % (k,v) for k,v in obj.__dict__.items()]))

class LoggerSetup:
    def __init__(self, file_name='loger_unnamed.log'):
        self.file_name = file_name
        
        # console logger (log to console)
        self.console = logging.getLogger('console')
        self.console.setLevel(logging.DEBUG)
        # create and add console handler
        self.console.handlers = []
        ch = logging.StreamHandler()
        ch.setLevel(logging.DEBUG)
        self.console.addHandler(ch)
        
        # file logger (log to file)
        self.file = logging.getLogger('file:' + os.path.abspath(self.file_name)) # Much safer to include the file name in the logger name.
        self.file.setLevel(logging.DEBUG)
        self.file.propagate = False # (the messages must go only to this file, not to the root logger)
        for h in self.file.handlers: # (only if the same file is set again) release the previous handler
            h.close()
        self.file.handlers = []
        # create and add file handler
        fh = logging.FileHandler(self.file_name, mode='w+') # "w+" is for overwriting
        fh.setLevel(logging.DEBUG)
        self.file.addHandler(fh)

def get_peak_ram_gb():
    """
    Get the peak RAM (resident memory in GB, so far) occupied by the process in which this function is called.
    It also includes the memory allocated by C++/PETSc.
    It is NaN if it is not available (e.g. on Windows).
    """
    try:
        import resource, sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss # (in bytes on macOS, in kB on Linux)
        return peak / (1024.**3 if sys.platform == 'darwin' else 1024.**2)
    except Exception:
        return float('nan')

def whoami(): # return the name of current method
    import sys
    return sys._getframe(1).f_code.co_name
    
def make_path(path):
    os.makedirs(path, exist_ok=True) # (safe if concurrent processes create it at the same time)

def clean_directory(directory):
    """
    Clean/remove all files located within a directory.
    """
    for file_name in os.listdir(directory):
        file = directory + file_name
        if os.path.isfile(file):
            os.remove(file)

def find_mixup(XY, XY_mixed, tol):
    """
    XY and XY_mixed both are list of np.array entries.
    They both have the same entries, but sorted differently.
    The method returns "ids", such that:
        XY_mixed[i] = XY[ids[i]] for all possible "i"s
    IMPORTANT assumption:
        Either of XY and XY_mixed has NO duplicate entries (in each of them, all entries are different).
    """
    assert(len(XY) == len(XY_mixed))
    ids = find_among_points(points=XY_mixed, points0=XY, tol=tol)
    return ids

def almost_equal_arrays(A1, A2, tol, _method='norm2', raise_error=True):
    """
    A1 is the reference array
    A2 is the array to be compared with A1
    It returns:
        B: boolean of whether A1 is almost equal to A2
        max_err: the maximum error between A1 and A2
    """
    assert A1.shape==A2.shape
    B = True
    max_err = 0.0
    
    if _method == 'norm2':
        if np.linalg.norm(A1)<=1e-8 or np.linalg.norm(A2)<=1e-8:
            reff = 1.0
        else:
            reff = np.linalg.norm(A1)
        err = np.linalg.norm(A1-A2) / reff
        max_err = err
        if not err < tol:
            B = False
            if raise_error:
                raise AssertionError("The given arrays are not identical with relative norm-2 error=" + str(err) + " .")
    elif _method == 'entry':
        sizes = A1.shape
        if len(sizes)==1:
            print(' --------------- to be developed for 1D ---- ')
        elif len(sizes)==2:
            for i in range(sizes[0]):
                for j in range(sizes[1]):
                    if A1[i][j]<1e-9 or A2[i][j]<1e-9:
                        reff = 1.0
                    else:
                        reff = abs(A1[i][j])
                    err = abs(A1[i][j] - A2[i][j]) / reff
                    max_err = max(max_err, err)
                    if not err < tol:
                        B = False
                        if raise_error:
                            raise AssertionError("The given arrays are not identical with relative error=" + str(err) + "at entry of i,j=" + str(i) + "," + str(j) + " .")
        else:
            print(' --------------- to be developed for higher dimensions ---- ')
    
    return B, max_err
        
def overlay_2plots(back, front, save_to):
    try:
        from PIL import Image
    except ImportError:
        import Image
    background = Image.open(back)
    overlay = Image.open(front)
    imbg_width, imbg_height = background.size
    overlay = overlay.resize((imbg_width, imbg_height), Image.LANCZOS)
    background = background.convert("RGBA")
    overlay = overlay.convert("RGBA")
    new_img = Image.blend(background, overlay, 0.5)
    new_img.save(save_to, "PNG")        
    
def add_unique_points(new_points, points0=[], _eps=1e-12):
    """
    Add new_points to points0 if they are minimum "_eps" far away from themselves and points0. --> avoid repeated points.
    """
    if not isinstance(points0, list):
        points0 = points0.tolist()
    added_points = []
    for p in new_points:
        _new = True
        for p0 in points0:
            if np.linalg.norm(p0 - p) < _eps:
                _new=False
                break
        if _new:
            points0.append(p)
            added_points.append(p)
    return points0, added_points

def find_among_points(points, points0, tol):
    """
    points: the target points to be found.
    points0: the points among which we want to find target points.
    tol: a tolerance which decides two points are matching.
    Returns:
        _ids: the IDs of entries in points0 which correspond to target points (with the same order as points).
            If any point (of points) is NOT found in points0, then the corresponding _ids will be set to None.
    """
    _ids = [None for i in range(len(points))]
    if len(points0)==0 or len(points)==0:
        return _ids
    from scipy.spatial import cKDTree
    P = np.asarray(points, dtype=float)
    P0 = np.asarray(points0, dtype=float)
    # Points with non-finite coordinates (e.g. NaN at void DVC points) can never match (and are not accepted by cKDTree).
    ids0 = np.flatnonzero(np.isfinite(P0).all(axis=1)) # indices (in points0) of the finite candidates
    ids_t = np.flatnonzero(np.isfinite(P).all(axis=1)) # indices (in points) of the finite targets
    if len(ids0)==0 or len(ids_t)==0:
        return _ids
    # Nearest neighbour of every target point (O(n log n) instead of looping over all points0 for each target)
    dists, nn = cKDTree(P0[ids0]).query(P[ids_t])
    for i, d, j in zip(ids_t, dists, nn):
        if d <= tol:
            _ids[i] = int(ids0[j])
    return _ids

def contour_plot_2d_irregular(xs, ys, zs, res=0.5, _tits=['Title'], xl='', yl='', levels=15 \
                                  , _path='./', _name='contourplot', _format='.pdf', dpi=100, _show_plot=True):
    """
    zs: A list of several z (ideally for 1 or 2 or 3 z entries. A more number of entries needs adjustment of subplots).
    x, y, zs: 1-D arrays of the same length representing some arbitrary irregular data points.
    res: The resolution (number of grid per length) at every direction.
    
    Source: https://matplotlib.org/stable/gallery/images_contours_and_fields/irregulardatagrid.html
    """
    fig = plt.figure()
    
    nz = len(zs)
    _min = 1e20
    _max = -1e20
    for i,z in enumerate(zs):
        _min=min(_min, min(z))
        _max=max(_max, max(z))
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    cmap = cm.get_cmap('RdBu_r', lut=levels)
    normalizer = Normalize(_min,_max)
    im = cm.ScalarMappable(norm=normalizer, cmap=cmap)
    
    axs = []
    for i,z in enumerate(zs):
        x = xs[i]; y = ys[i];
        ax = fig.add_subplot(nz,1,i+1)
        plt.subplots_adjust(hspace=nz*0.5)
        ax.axes.set_aspect('equal')
        
        # plot scatter of data itself
        ax.plot(x, y, 'ko', ms=2)
        
        # Create grid values
        x0 = min(x); x1 = max(x)
        y0 = min(y); y1 = max(y)
        ngridx = max(2, int(round(res * (x1-x0))))
        ngridy = max(2, int(round(res * (y1-y0))))
        xi = np.linspace(x0, x1, )
        yi = np.linspace(y0, y1, ngridy)
        
        # WAY 1: Linearly interpolate the data (x, y) on a grid defined by (xi, yi).
        import matplotlib.tri as tri
        triang = tri.Triangulation(x, y)
        interpolator = tri.LinearTriInterpolator(triang, z)
        Xi, Yi = np.meshgrid(xi, yi)
        zi = interpolator(Xi, Yi)
            # The following would be an alternative to the four lines above:
            # from scipy.interpolate import griddata
            # zi = griddata((x, y), z, (xi[None, :], yi[:, None]), method='linear')
        ax.contour(xi, yi, zi, levels=levels, linewidths=0.5, colors='k')
        cntr = ax.contourf(xi, yi, zi, levels=levels, cmap=cmap, norm=normalizer) # for colours
        
        # WAY 2: Directly supply the unordered, irregularly spaced coordinates to tricontour.
        # ax.tricontour(x, y, z, levels=levels, linewidths=0.5, colors='k')
        # cntr = ax.tricontourf(x, y, z, levels=levels, cmap=cmap, norm=normalizer) # for colours
        
        ax.set(xlim=(x0, x1), ylim=(y0, y1))
        ax.set_title(_tits[i])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        axs.append(ax)
    
    cbar = fig.colorbar(im, ax=axs, orientation="vertical")
    # cbar = fig.colorbar(im, ax=axs, orientation="horizontal")
    # cbar.set_ticks(np.arange(...))
    # cbar.set_ticklabels(['low', 'medium', 'high', ...])
    
    if isinstance(_path, str):
        _path = [_path]
    else:
        assert isinstance(_path, list) or isinstance(_path, tuple)
        assert all([isinstance(_p, str) for _p in _path])
    for _p in _path:
        plt.savefig(_p + _name + _format, bbox_inches='tight', dpi=dpi)
    if _show_plot:
        plt.ion()
        plt.show(block=False)
    else:
        plt.ioff()
    
def plot_interpolated_objective(callable_objective, X0, X1, res=20 \
                                , xl='Interpolation factor', yl='Objective', tit='Interpolated objective' \
                                   , _save=True, _path='', _name='interpolated_objective', _format='.png', dpi=200):
    dX = np.array(X1) - np.array(X0)
    ws = np.linspace(0.0, 1.0, res+1)
    os = []
    for w in ws:
        X = X0 + w * dX
        os.append(callable_objective(X))
    plt.figure()
    plt.plot(ws, os, marker='*', linestyle='')
    plt.xlabel(xl)
    plt.ylabel(yl)
    plt.title(tit)
    if _save:
        plt.savefig(_path + _name + _format, bbox_inches='tight', dpi=dpi)
    plt.show()

def repeat_periodic_ids(p_ids, N):
    """
    Every entry of the list "p_ids" is a list of "ids".
    The merge of all lists in "p_ids" must include EVERY index between 0 and some number ONLY once. 
    N is the number of the full "ids" generated.
    Length of the merged "ids" must be a counter of N.
    
    example:
        given p = [[3,1], [4,2,5,0]]
        , we get:
            repeat_periodic_ids(p, 18) =
            [[3, 1, 9, 7, 15, 13], [4, 2, 5, 0, 10, 8, 11, 6, 16, 14, 17, 12]]
    """
    n_ps = len(p_ids) # number of different sets of periodic ids
    m_ids = [] # merged ids
    for p in p_ids:
        m_ids += p
    n_ids = len(m_ids)
    
    assert(N%n_ids==0)
    assert(max(m_ids) + 1 == n_ids)
    assert(sorted(m_ids)==list(range(max(m_ids)+1)))
    
    N = int(N/n_ids) # number of repeatations
    ids = n_ps * [[]]
    for n in range(N):
        shift = n * n_ids
        for j, ids_j in enumerate(p_ids):
            new_ids_j = [i+shift for i in ids_j]
            ids[j] = ids[j] + new_ids_j
    return ids

def area_under_XY_data(Xs, Ys):
    Xs_sorted = []; Ys_sorted = []
    for x, y in sorted(zip(Xs, Ys)):
        Xs_sorted.append(x)
        Ys_sorted.append(y)
    _sum = 0.
    for i in range(1, len(Xs_sorted)):
        delta_x = Xs_sorted[i] - Xs_sorted[i - 1]
        delta_y_ave =  (Ys_sorted[i] + Ys_sorted[i-1]) / 2.
        _sum += delta_x * delta_y_ave
    return _sum

def plot_convergence_of_Us(Uss, ch_IDs=None, _path='./'):
    """
    Uss:
        List of arrays each being:
            - for a mesh refinement level (increasing)
            - displacements at any certain number of checkpoints
    """
    assert all(len(us.shape)==3 for us in Uss)
    if ch_IDs is None:
        uss = Uss; ll = 'all'; LL = '(all load-steps)'
    else:
        assert len(ch_IDs)==2
        a1, a2 = ch_IDs
        uss = [us[a1:a2,:,:] for us in Uss]
        ll = f"ls_{a1}_{a2}"; LL = f"(load-steps=[{a1},{a2}])"
    n_meshes = len(uss)
    res_levels = range(1, n_meshes)
    u0_norm = np.linalg.norm(uss[0])
    errs_a = [np.linalg.norm(uss[i+1]-uss[i]) for i in range(n_meshes-1)]
    errs_r0 = [ee/u0_norm for ee in errs_a]
    
    fig, axes = plt.subplots(nrows=1, ncols=2)
    fig.subplots_adjust(top=0.85, wspace=0.65)
    
    axes[0].plot(res_levels, errs_a, linestyle='--', marker='o')
    axes[0].set_xlabel('i : refinement level')
    axes[0].set_xticks(res_levels)
    axes[0].set_ylabel("Log ( absolute error ) =\nlog ( | U[i] - U[i-1] | )")
    axes[0].set_yscale('log')
    
    axes[1].plot(res_levels, errs_r0, linestyle='--', marker='o')
    axes[1].set_xlabel('i : refinement level')
    axes[1].set_xticks(res_levels)
    axes[1].set_ylabel("Log ( relative error ) =\nlog ( | U[i] - U[i-1] | / | U[0] | )")
    axes[1].set_yscale('log')
    
    fig.suptitle(f"Error between successive solved displacements\n{LL}")
    plt.savefig(_path + f"mesh_errors_{ll}.png", bbox_inches='tight', dpi=300)
    
    plt.show()

def convert_string_to_color(input_string, colormap="viridis"):
    """
    Convert a string to a color by hashing it and mapping to a Matplotlib colormap.
    colormap (str): The name of the Matplotlib colormap to use (default is 'viridis').
    Returns an RGBA color tuple.
    """
    import hashlib
    import matplotlib.cm as cm
    string_hash = int(hashlib.md5(input_string.encode('utf-8')).hexdigest(), 16)
    normalized_value = (string_hash & 0xFFFFFFFF) / 0xFFFFFFFF # in range [0.1] 
    cmap = cm.get_cmap(colormap)
    return cmap(normalized_value) # Returns RGBA
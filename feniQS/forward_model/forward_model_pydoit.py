"""
TERMINOLOGY of IDs (all integers used throughout this script):
    ID in [0, 1, 2, ...]:
        The identifier of a run, i.e. of one set of simulation inputs (theta), within a base ('from_base_<base_ID>').
        It also names the folders of the run.
        An ID is unique only within its base.
        The 'base_ID' is the identifier of a base, i.e. of the stored 'base_inputs', which define the forward model used in all runs.
    partition ('p') in [0, NUM_PYDOIT_PARTITIONS-1]:
        The identifier of a group of IDs, which share one pydoit database (partition = ID % NUM_PYDOIT_PARTITIONS).
        It only serves for managing the pydoit files and the workflow (up-to-dateness of the runs).
    rank in [0, n_workers-1]:
        The identifier of a parallel worker (a process) within a round
        , where a round is one call of 'run_ids' (one launch of the workers to run a set of IDs).
        Each partition 'p' of IDs - and all its runs - is handled by exactly one rank in a round.
        The master assigns the partitions to the ranks at the start of the round
        , such that the IDs without 'status.yaml' are balanced (see 'assign_ids_to_ranks').
            (The simpler rule p % n_workers (implemented in 'shard_ids', but commented out) is not used anymore.)
        So, n_workers larger than NUM_PYDOIT_PARTITIONS is neither effective nor harmful
        , as the surplus ranks get no IDs (no process is started for them).
        The workers started by 'run_ids' are pinned to cores (on Linux), where the lowest core is taken last.
        The number of ranks may be larger than the number of cores, although this is not optimal (the workers then share cores).
    core:
        The identifier of a CPU unit of the machine, as numbered by the operating system (with hyperthreading, a logical CPU).
    master (not an identifier):
        The main process, which calls 'run_ids' (or 'run_batch'), allocates the IDs, and starts the workers.
        It only waits for the workers to finish, unless there is only one rank, which is then run by the master itself.
"""
import os
import time
import shutil
import datetime as _dt # (an alias: the star-imports below bring in another name 'datetime', the class)
import multiprocessing
import numpy as np
from feniQS.general.pydoit import run_pydoit_task
from feniQS.general.parameters import ParsBase
from feniQS.general.yaml_functions import yamlLoad_asDict, yamlDump_pyObject_toDict
from feniQS.forward_model.forward_model import *

pth_forward_model_pydoit = CollectPaths('./feniQS/forward_model/forward_model_pydoit.py')
pth_forward_model_pydoit.add_script(pth_forward_model)

NUM_PYDOIT_PARTITIONS = 64
# The number of partitions of the IDs of runs (partition = ID % NUM_PYDOIT_PARTITIONS), where each partition has its own pydoit database.
# DO NOT CHANGE it once runs exist (the IDs would move to other databases, and be repeated).

STATUS_FILE = 'status.yaml' # small file marking a completed run (also a failed one); it is the target of the pydoit task of the run

class ForwardModelPydoit:
    def __init__(self, root, name
               , base_fw_builder_callable, run_callable, base_inputs=None, base_ID=None, extra_file_dep=None
               , verbosity=2, reset_dep=False, rank=0):
        """
        - Runs a forward model (fw), by default a QSMForwardModel, as pydoit tasks (a task is skipped, if it is up-to-date)
          , where every set of fw parameters (theta) has a trackable ID.
        - One assumption is that all runs are based on the same fw object, while different runs
          have different values of theta (the fw object is updated for every run in a soft manner).
        - So, the base fw (used in all runs) is built once (per process) according to the inputs given as 'base_inputs'.
        - These 'base_inputs' are stored (as yaml files) in a folder of their own (under '<root>/BASE/'), with a unique ID, too.
        - Therefore, the ID of any run is assigned according to its 'theta' within a corresponding folder of the given 'base_inputs' ('from_base_<base_ID>').
        
        IMPORTANT: Up-to-dateness is judged ONLY by the stored 'theta' and 'base_inputs' (plus 'extra_file_dep'),
        and NOT by the parameters of the underlying QS model.
        This allows for skipping the construction of the fw for this uptodateness check.
        Besides, other changes in the way the fw is constructed can be handled via 'extra_file_dep'.
        
        The running of tasks can be handled in two modes:
        MODE I: Incremental (on one process):
            First, this object is constructed with 'base_inputs' (in the master process, which also stores the base_inputs).
            The base fw object is lazily (only if needed) constructed with 'base_inputs'.
            'run' allocates the ID of a single instance of 'theta' and runs it (if not up-to-date) and returns its ID.
        MODE II: Parallel (via batches across several processes):
            1. The master employs the 'base_inputs' and the given instances of 'theta' to allocate the IDs of
               all these instances (essentially the batches) with 'allocate_batch'.
               The IDs are therefore allocated ONLY by one master process, so that no ID is given twice.
            2. 'run_ids(IDs, n_workers)' starts 'n_workers' separate processes (workers), each with its own rank (0 to n_workers-1).
               In each process, a worker first constructs this object with 'base_ID' of the stored base_inputs.
               This guarantees that the base fw object is identical for all runs and all processes.
               Then the worker runs its subset of the IDs (see 'assign_ids_to_ranks' for the assignment of IDs to ranks).
               A worker never allocates any ID, as all IDs are allocated by the master (in 1).
               The master only waits for all workers to finish (it builds no fw itself), and raises an error if any worker has failed.
            ('run_batch(thetas, n_workers)' does 1 and 2 together. With n_workers=1 (default), everything runs in this process.)
            NOTE for n_workers>1: The workers are started by the 'spawn' method of 'multiprocessing', which requires that:
                - 'base_fw_builder_callable' and 'run_callable' are importable (functions defined at the module level, not lambda or local functions).
                - The script, which calls it, is protected by: if __name__ == "__main__": ... (otherwise, each worker would run the script again).

        PARTITIONS:
            Every ID belongs to one of NUM_PYDOIT_PARTITIONS partitions, whose ID is (ID % NUM_PYDOIT_PARTITIONS)
            , and each partition has its own pydoit database ('<root>/doit/from_base_<base_ID>/partition_<k>.db').
            So, the database file of each ID is determined by the ID only (not by the process/rank).
            A "round" is one launch of a group of workers (with a given number of workers/ranks, n_workers)
            to run a set of IDs, until all of them have finished.
            In each round, a partition is handled by exactly one worker/rank, so that no database is written by two processes/ranks.
            Which rank handles a partition is decided by the master at the start of every round (see 'assign_ids_to_ranks').
            So, the same ID may be handled by a different rank in another round (e.g. with a different number of workers, or when other IDs are completed already).
            However, the up-to-dateness of an ID is always tracked in the same database file, which depends only on the ID (its partition),
            and never on the rank (the number of workers).
            Therefore, repeating a request with a different number of workers (or in a single process) never repeats any run.
            IMPORTANT: Never start a new round (on the same base) while a previous round is still running
                       , because two rounds, which run at the same time, may handle one partition (database) by two processes.

        The results of the runs are kept in the folders of the runs (see 'run_dir'), where the file 'status.yaml'
        marks a completed run (also a failed one, which is not repeated) and is the target of its pydoit task.
        
        PROFILING:
            This class also keeps the profiling of every run in its 'status.yaml' (rank, start time, build time of the fw (if it was built), and run time).
            These features are never changed by later (skipped) rounds.
            Here, a round means any call of 'run_ids' (also in Mode I or with n_workers=1, where there is only one rank).
            Every round that executes at least one run writes its own summary:
            '<root>/PROFILING/from_base_<base_ID>/round_<k>_summary.yaml' (k = 0, 1, ...)
            , with the wall time, the speedup, the load balance, and the following per rank information:
                the assigned/executed/skipped IDs, the build time of the fw and the sum of run times.
            The speedup is the sum of the run times of all runs (over all ranks) divided by the wall time of the entire round.
            The wall time also includes the builds and the start-up of workers, which are not part of the run times.
            So, it never exceeds n_workers (larger is better), while it can be less than 1 for small models.
            The load balance is the largest wall time of a rank over the mean wall time of ranks (1 is perfect).
            The IDs, which are not completed in the round, are listed as 'failed_IDs' (in total and per rank), not as skipped ones.
            A rank, whose worker has failed, is marked with 'failed: True' (the summary is still written, before the error is raised).
            A round, which executes nothing and has no failed ID (all skipped), writes no summary.
            The index k relies on one master process at a time (as for the allocation of IDs).

        root:
            The root folder of everything, including:
            - all bases ('<root>/BASE/'),
            - inputs of runs ('<root>/INPUTs/from_base_<base_ID>/<name>_<ID>/'),
            - runs ('<root>/OUTPUTs/from_base_<base_ID>/<name>_<ID>/'),
            - and pydoit databases ('<root>/doit/from_base_<base_ID>/partition_<k>.db', see PARTITIONS).
        name:
            The name of the forward model.
            The folder of each run with an ID becomes '<root>/OUTPUTs/from_base_<base_ID>/<name>_<ID>/' (created before the run).
        base_inputs OR base_ID:
            Exactly one of 'base_inputs' and 'base_ID' must be given.
            The base_inputs is altogether used to define/build the base fw object used in all runs, which is a dictionary:
                {name: dictionary or ParsBase instance}.
            The base_inputs is uniquely (a new one, or an existing one that has the same inputs) stored
            under '<root>/BASE/', with a unique 'base_ID'.
            The base_inputs forms an input argument to 'base_fw_builder_callable' (see below).
        base_fw_builder_callable:
            A callable (root_path, base_inputs) -> forward model (any object that 'run_callable' can run)
            The 'root_path' is the folder, where the fw is built.
            It will be set to '<root>/OUTPUTs/from_base_<base_ID>/base_forward_model/built_in_rank_<rank>/' (see 'rank')
            , so that no two processes of a round build in the same folder (which would possibly cause conflicts).
            The 'base_inputs' is determined from the given base_inputs (provided in the constructor of this class).
            The forward model is built lazily (only if needed) and once per process (see 'fw'), and is reused for all runs of each process.
        run_callable:
            A callable (fw, theta, run_dir) -> result, which runs the forward model for one theta.
            'run_dir' is the folder of such a run, where this callable stores any outputs.
            The result is None or any object with 'optional' attributes: 'status' (default 'ok') and 'message' (default '').
            Any run that raises an exception is recorded as well, with status being 'error', so it will never be repeated.
            NOTE: Such an error is recorded whatever its cause (e.g. a MemoryError may come from a bad theta or from a busy machine).
                To repeat such a run, delete the 'status.yaml' in the folder of the run (see 'run_dir'), after inspecting its 'message'.
            For a QSMForwardModel, this should be: lambda fw, theta, run_dir: fw.run(theta, run_dir=run_dir).
        extra_file_dep:
            List of further files that the tasks depend on (e.g. a mesh file, python scripts).
        verbosity: verbosity of the pydoit tasks.
        reset_dep:
            Passed to 'run_pydoit_task' (see there). If True, the pydoit databases are rebuilt from the current state of the dependencies.
            This recovers lost databases without repeating completed runs, but never use it after changing any input.
        rank:
            The rank of this process (default is 0).
            Each rank (worker) builds its forward model in a separate folder whose name is set by its rank as:
            'built_in_rank_<rank>' (see 'base_fw_builder_callable'). These folders are reused by later rounds, consistently.
        """
        if (base_inputs is None) == (base_ID is None):
            raise ValueError("Give exactly one of 'base_inputs' (to store the base, as the master) and 'base_ID' (to use a stored base, as a worker).")
        self.base_fw_builder_callable = base_fw_builder_callable
        self.run_callable = run_callable
        self.root = root.rstrip('/') + '/'
        self.root_base = self.root + 'BASE/'
        self.root_inputs = self.root + 'INPUTs/'
        self.root_outputs = self.root + 'OUTPUTs/'
        self.name = name
        self.extra_file_dep = [] if extra_file_dep is None else list(extra_file_dep)
        self.verbosity = verbosity
        self.reset_dep = reset_dep
        self.rank = rank
        self._fw = None
        self._executed = [] # runs executed by this process in its last call of '_run_ids_in_this_process' (for profiling)
        self._build_time_s = 0. # time of building the fw in that call (0 if it was built before)
        if base_inputs is not None:
            pars_list = [p if isinstance(p, ParsBase) else ParsBase(**p) for p in base_inputs.values()]
            base_ID, _ = ParsBase.unique_write(pars_list=pars_list, pars_names=list(base_inputs.keys())
                                               , root=self.root_base, subdir=f"{self.name}_base")
        self.base_ID = base_ID
        if not os.path.isdir(self.base_dir):
            raise FileNotFoundError(f"The base with the ID {self.base_ID} does not exist: '{self.base_dir}'.")
        self.base_names = sorted(f[:-len('.yaml')] for f in os.listdir(self.base_dir) if f.endswith('.yaml'))
        self._init_kwargs = {'root': self.root, 'name': self.name, 'base_fw_builder_callable': base_fw_builder_callable
                             , 'run_callable': run_callable, 'base_ID': self.base_ID
                             , 'extra_file_dep': self.extra_file_dep, 'verbosity': verbosity, 'reset_dep': reset_dep} # (to construct a worker in another process)

    @property
    def base_dir(self):
        return f"{self.root_base}{self.name}_base_{self.base_ID}/"

    @staticmethod
    def partition_of(ID):
        return ID % NUM_PYDOIT_PARTITIONS

    def dep_file(self, partition):
        """ The pydoit database of a partition (see PARTITIONS). """
        return f"{self.root}doit/from_base_{self.base_ID}/partition_{partition}.db"

    @property
    def root_inputs_of_base(self):
        return f"{self.root_inputs}from_base_{self.base_ID}/"

    @property
    def root_outputs_of_base(self):
        return f"{self.root_outputs}from_base_{self.base_ID}/"

    @property
    def profiling_dir(self):
        return f"{self.root}PROFILING/from_base_{self.base_ID}/"

    @property
    def fw(self):
        """ The forward model of this process (None, as long as it has not been needed). """
        return self._fw

    def base_inputs(self):
        """ The stored inputs of the base: {name: dictionary}. """
        return {n: yamlLoad_asDict(f"{self.base_dir}{n}.yaml") for n in self.base_names}

    def get_fw(self):
        if self._fw is None:
            t0 = time.perf_counter()
            root_path = f"{self.root_outputs_of_base}base_forward_model/built_in_rank_{self.rank}/"
            self._fw = self.base_fw_builder_callable(root_path=root_path, base_inputs=self.base_inputs())
            self._build_time_s += time.perf_counter() - t0
        return self._fw

    def input_dir(self, ID):
        return f"{self.root_inputs_of_base}{self.name}_{ID}/"

    def run_dir(self, ID):
        return f"{self.root_outputs_of_base}{self.name}_{ID}/"

    def input_files(self, ID):
        return [f"{self.input_dir(ID)}theta.yaml"] + [f"{self.base_dir}{n}.yaml" for n in self.base_names]

    def allocate(self, theta):
        """ Returns the ID of theta within the base (a new one, if theta is new for this base). Call it only from one process at a time. """
        theta = np.asarray(theta, dtype=float)
        assert theta.ndim == 1, "theta must be a 1-D vector."
        ID, _ = ParsBase.unique_write(pars_list=[ParsBase(theta=[float(t) for t in theta])]
                                      , pars_names=['theta'], root=self.root_inputs_of_base, subdir=self.name)
        return ID

    def allocate_batch(self, thetas):
        """ Returns the list of IDs of the given thetas (equal thetas have the same ID). """
        return [self.allocate(theta) for theta in thetas]

    def read_theta(self, ID):
        return np.array(yamlLoad_asDict(self.input_dir(ID) + 'theta.yaml')['theta'], dtype=float)

    # NOTE: 'shard_ids' is commented out, since it is not used anymore: 'run_ids' uses 'assign_ids_to_ranks' instead.
    # 'shard_ids' gives every rank the partitions p with p % n_workers == rank, which depends on the IDs only (not on the completed runs).
    # So, if the remaining IDs of a partially finished round are of one residue class modulo n_workers (e.g. since one rank was slow),
    # all of them go to the same one rank in a second round, and the benefit of the parallelization is lost.
    # 'assign_ids_to_ranks' balances the IDs without 'status.yaml' over the ranks, perfectly if no two of them are in the same partition.
    # IDs of the same partition always stay on one rank, since every partition can be handled by exactly one rank at any time (one database, one writer).
    # @staticmethod
    # def shard_ids(IDs, rank, n_workers):
    #     """
    #     The unique IDs, which belong to the worker 'rank' (0 to n_workers-1). It is deterministic and by whole partitions
    #     (partition modulo n_workers), so that each partition (with its database) is handled by exactly one worker.
    #     It depends on the IDs only (not on the completed runs).
    #     """
    #     return [ID for ID in dict.fromkeys(IDs) if ForwardModelPydoit.partition_of(ID) % n_workers == rank]

    @staticmethod
    def _assign_partitions_to_ranks(n_IDs_to_run_per_partition, n_workers):
        """
        Returns {rank: [partitions]} for a round with n_workers ranks, where every partition goes to exactly one rank (one database, one writer).
        n_IDs_to_run_per_partition: {partition: the number of its IDs, which certainly have to be run}, for all partitions of the round.
        The partitions with such IDs come first, the largest ones first, each to the rank with the fewest IDs to run so far.
        The other partitions (none of their IDs is known to have to be run) are given round-robin to all ranks, since some of them may still have to be run.
        """
        partitions_of_rank = {rank: [] for rank in range(n_workers)}
        load = [0] * n_workers # the number of IDs to run per rank so far
        # the partitions with IDs to run: each to the rank with the lowest load (the lowest rank, if equal)
        for p in sorted((p for p in n_IDs_to_run_per_partition if n_IDs_to_run_per_partition[p] > 0), key=lambda p: (-n_IDs_to_run_per_partition[p], p)):
            rank = min(range(n_workers), key=lambda r: (load[r], r))
            partitions_of_rank[rank].append(p)
            load[rank] += n_IDs_to_run_per_partition[p]
        # the other partitions: round-robin
        for i, p in enumerate(sorted(p for p in n_IDs_to_run_per_partition if n_IDs_to_run_per_partition[p] == 0)):
            partitions_of_rank[i % n_workers].append(p)
        return partitions_of_rank

    def assign_ids_to_ranks(self, IDs, n_workers):
        """
        Returns {rank: IDs} for a round with n_workers ranks.
        All IDs of a partition go to the same rank (see '_assign_partitions_to_ranks').
        The IDs without 'status.yaml' (related to incomplete runs) are identified here, so call it once in the master, before any worker starts.
        This information is used to better balance the distribution of the IDs to the ranks, so that the workers finish at about the same time.
        """
        partitions = {} # the IDs of every partition
        for ID in dict.fromkeys(IDs):
            partitions.setdefault(self.partition_of(ID), []).append(ID)
        # the number of IDs, which certainly have to be run (without status.yaml), in every partition:
        n_IDs_to_run_per_partition = {p: sum(not os.path.isfile(self.run_dir(ID) + STATUS_FILE) for ID in partition_IDs)
                                      for p, partition_IDs in partitions.items()}
        partitions_of_rank = self._assign_partitions_to_ranks(n_IDs_to_run_per_partition, n_workers)
        return {rank: [ID for p in ps for ID in partitions[p]] for rank, ps in partitions_of_rank.items()} # the IDs of the partitions of every rank

    def _dump_status(self, ID, theta, status, message, computation_time_s, build_time_s, started_at):
        d = {'ID': ID, 'theta': [float(t) for t in theta], 'status': status, 'message': message
             , 'computation_time_s': computation_time_s, 'build_time_s': build_time_s
             , 'rank': self.rank, 'started_at': started_at}
        file_name = self.run_dir(ID) + STATUS_FILE
        yamlDump_pyObject_toDict(d, file_name + '.tmp')
        os.replace(file_name + '.tmp', file_name) # (the status file exists only for a completed run)

    def _run_action(self, ID, theta):
        """ The action of the task of a run: it runs the forward model and marks the run as completed. """
        started_at = _dt.datetime.now().isoformat(timespec='seconds')
        build_time_before = self._build_time_s
        fw = self.get_fw()
        build_time_s = self._build_time_s - build_time_before # (non-zero only for the run, which triggered the build)
        os.makedirs(self.run_dir(ID), exist_ok=True)
        t0 = time.perf_counter()
        status, message = 'ok', ''
        try:
            res = self.run_callable(fw, np.asarray(theta, dtype=float), self.run_dir(ID))
            status = getattr(res, 'status', 'ok')
            message = getattr(res, 'message', '')
        except Exception as e:
            status, message = 'error', f"{type(e).__name__}: {e}"
        computation_time_s = time.perf_counter() - t0
        self._dump_status(ID, theta, status, message, computation_time_s, build_time_s, started_at)
        self._executed.append({'ID': int(ID), 'run_time_s': computation_time_s})
        return True # (the task itself is successful, even if the status of the run is not 'ok'; it is not repeated)

    def run_ids(self, IDs, n_workers=1):
        """
        Runs the (unique) IDs as pydoit tasks (up-to-date ones are skipped).
        n_workers=1: in this process, one partition after the other (each with its own database).
        n_workers>1: in n_workers separate processes (workers)
        , where each worker runs the IDs assigned to its rank by 'assign_ids_to_ranks' (see MODE II).
        This call returns when all workers have finished, and raises a RuntimeError if any of them has failed.
        Whatever the number of processes, a RuntimeError is also raised if any of the IDs is not completed (has no 'status.yaml')
        , e.g. since the build of the fw has failed.
        A failed task does not stop the other IDs (continue_on_failure=True in using run_pydoit_task).
        Thus, requesting the same IDs again (after fixing the cause) skips the completed runs, and only runs the others.
        """
        if not (isinstance(n_workers, (int, np.integer)) and n_workers >= 1):
            raise ValueError(f"'n_workers' must be a positive integer. Got {n_workers}.")
        IDs = list(dict.fromkeys(IDs))
        if n_workers > 1:
            # (the master reads, which IDs have no 'status.yaml', once here, before any worker starts)
            shards = self.assign_ids_to_ranks(IDs, n_workers)
        else:
            shards = {self.rank: IDs}
        shards = {rank: s for rank, s in shards.items() if len(s) > 0} # (no process for a rank without any ID)
        t_round = time.perf_counter()
        if len(shards) <= 1:
            info = self._run_ids_in_this_process(IDs)
            self._write_round_summary(1, IDs, [info], time.perf_counter() - t_round)
            if len(info['failed_IDs']) > 0:
                raise RuntimeError(self._not_completed_message(info['failed_IDs']))
            return
        ctx = multiprocessing.get_context('spawn') # (not 'fork', which is unsafe once FEniCS/MPI is loaded)
        ranks = list(shards.keys())
        rank_dir = self.profiling_dir + 'round_ranks_tmp/' # (each worker writes its own file here; the master merges them)
        shutil.rmtree(rank_dir, ignore_errors=True)
        os.makedirs(rank_dir, exist_ok=True)
        workers = [ctx.Process(target=_worker_main, args=(self._init_kwargs, rank, shards[rank], rank_dir)) for rank in ranks]
        try:
            # First we get the cores that this process is allowed to use (e.g. restricted by 'taskset')
            allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None # None if pinning is not available (not on Linux)
            # The order of taking the cores: the lowest core (core 0 normally) comes last, so it is used only if all cores are demanded
            order = allowed[1:] + allowed[:1] if allowed else None
            for rank, w in zip(ranks, workers):
                if order:
                    # Restrict the master (its calling thread) to the core of this rank, just before starting the worker.
                    # A new process starts with the same allowed cores as its creator, so the worker, with all its threads, stays on this core.
                    os.sched_setaffinity(0, {order[rank % len(order)]})
                    # Effectively, the number of ranks (workers) can be larger than the number of cores, but the workers are then time-shared on the cores (which is not optimal).
                w.start()
            if order:
                # give the master its cores back
                os.sched_setaffinity(0, set(allowed))
            for w in workers:
                w.join()
        finally:
            for w in workers: # (e.g. on a keyboard interrupt, no worker is left behind)
                if w.is_alive():
                    w.terminate()
                    w.join()
        failed = [rank for rank, w in zip(ranks, workers) if w.exitcode != 0]
        infos = []
        for rank in ranks:
            f = f"{rank_dir}rank_{rank}.yaml"
            info = yamlLoad_asDict(f) if os.path.isfile(f) else {'rank': rank, 'assigned_IDs': [int(ID) for ID in shards[rank]]
                                                                 , 'failed_IDs': [int(ID) for ID in shards[rank]]} # (the worker has crashed)
            if rank in failed:
                info['failed'] = True
            infos.append(info)
        shutil.rmtree(rank_dir, ignore_errors=True)
        self._write_round_summary(n_workers, IDs, infos, time.perf_counter() - t_round)
        if len(failed) > 0:
            failed_IDs = sorted(ID for info in infos for ID in info['failed_IDs'])
            raise RuntimeError(f"The workers with the ranks {failed} (of {len(workers)}) have failed (see their messages above). "
                               + self._not_completed_message(failed_IDs))

    @staticmethod
    def _not_completed_message(IDs):
        return (f"The runs with the IDs {IDs} are not completed (see the messages above)."
                + " After fixing the cause, request them again: the completed runs are skipped, and only these are run.")

    def _write_round_summary(self, n_workers, IDs, infos, wall_time_s):
        """ Writes the summary of a round as the next 'round_<k>_summary.yaml', unless nothing was executed in it (see PROFILING). """
        n_executed = sum(len(i.get('executed_IDs', [])) for i in infos)
        failed_IDs = sorted(ID for i in infos for ID in i.get('failed_IDs', []))
        if n_executed == 0 and len(failed_IDs) == 0:
            return
        os.makedirs(self.profiling_dir, exist_ok=True)
        ks = [int(f[len('round_'):-len('_summary.yaml')]) for f in os.listdir(self.profiling_dir)
              if f.startswith('round_') and f.endswith('_summary.yaml')]
        k = max(ks) + 1 if len(ks) > 0 else 0
        run_times = sum(i.get('run_time_s', 0.) for i in infos)
        walls = [i['wall_time_s'] for i in infos if 'wall_time_s' in i]
        summary = {'round': k, 'finished_at': _dt.datetime.now().isoformat(timespec='seconds')
                   , 'n_workers': int(n_workers), 'IDs': [int(ID) for ID in IDs]
                   , 'n_executed': n_executed, 'n_skipped': sum(len(i.get('skipped_IDs', [])) for i in infos)
                   , 'n_failed': len(failed_IDs), 'failed_IDs': failed_IDs
                   , 'wall_time_s': wall_time_s
                   , 'sum_of_run_times_s': run_times
                   , 'sum_of_build_times_s': sum(i.get('build_time_s', 0.) for i in infos)
                   , 'speedup': run_times / wall_time_s if wall_time_s > 0 else None # (sum of run times over wall time, which also includes the builds and the start-up)
                   , 'load_balance': max(walls) / (sum(walls) / len(walls)) if len(walls) > 0 and sum(walls) > 0 else None # (the largest over the mean wall time of ranks; 1 is perfect)
                   , 'startup_and_join_overhead_s': wall_time_s - max(walls) if len(walls) > 0 else None
                   , 'ranks': sorted(infos, key=lambda i: i['rank'])}
        yamlDump_pyObject_toDict(summary, f"{self.profiling_dir}round_{k}_summary.yaml")

    def _run_ids_in_this_process(self, IDs):
        """ Runs the IDs in this process, and returns the profiling info of this rank (see PROFILING). """
        IDs = list(dict.fromkeys(IDs))
        self._executed = []
        self._build_time_s = 0.
        t0 = time.perf_counter()
        self._run_tasks(IDs)
        executed = [e['ID'] for e in self._executed]
        failed = [int(ID) for ID in IDs if not os.path.isfile(self.run_dir(ID) + STATUS_FILE)] # (not completed, e.g. the build of the fw has failed)
        return {'rank': self.rank, 'assigned_IDs': [int(ID) for ID in IDs], 'executed_IDs': executed, 'failed_IDs': failed
                , 'skipped_IDs': [int(ID) for ID in IDs if int(ID) not in executed and int(ID) not in failed]
                , 'build_time_s': self._build_time_s, 'run_time_s': sum(e['run_time_s'] for e in self._executed)
                , 'wall_time_s': time.perf_counter() - t0}

    def _run_tasks(self, IDs):
        tasks_of_partitions = {}
        for ID in dict.fromkeys(IDs):
            tasks_of_partitions.setdefault(self.partition_of(ID), []).append(
                {'name': f"ID_{ID}"
                 , 'file_dep': self.input_files(ID) + self.extra_file_dep
                 , 'title': lambda task: f"{task.name} (rank {self.rank})" # (display only; the name identifies the task in the database)
                 , 'targets': [self.run_dir(ID) + STATUS_FILE]
                 , 'actions': [(self._run_action, [], {'ID': ID, 'theta': self.read_theta(ID).tolist()})]})
        for partition, tasks in sorted(tasks_of_partitions.items()):
            run_pydoit_task(tasks, basename=self.name, verbosity=self.verbosity, dep_file=self.dep_file(partition), reset_dep=self.reset_dep
                            , continue_on_failure=True) # (a failed task, e.g. by a failing build of the fw, does not stop the other IDs)

    def run(self, theta):
        """ Incremental mode: allocates the ID of theta, runs it (if not up-to-date), and returns the ID (see 'run_dir'). """
        ID = self.allocate(theta)
        self.run_ids([ID])
        return ID

    def run_batch(self, thetas, n_workers=1):
        """
        Batch mode: allocates the IDs (in this process), runs all thetas (if not up-to-date) with 'run_ids(IDs, n_workers)'
        and returns their IDs (in the same order).
        """
        IDs = self.allocate_batch(thetas)
        self.run_ids(IDs, n_workers=n_workers)
        return IDs

def _worker_main(init_kwargs, rank, IDs, rank_dir):
    """
    The function of a worker process (see MODE II): it constructs its own object (with its rank) for the stored base, and runs its IDs.
    Its profiling info is written into its own file (in 'rank_dir'), which the master merges into the summary of the round.
    """
    info = ForwardModelPydoit(**init_kwargs, rank=rank)._run_ids_in_this_process(IDs)
    yamlDump_pyObject_toDict(info, f"{rank_dir}rank_{rank}.yaml")
    if len(info['failed_IDs']) > 0: # (the exit code of this worker tells the master that it has failed)
        raise RuntimeError(f"Rank {rank}: the runs with the IDs {info['failed_IDs']} are not completed.")
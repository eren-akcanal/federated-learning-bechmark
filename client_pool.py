"""Persistent, GPU-pinned workers for independent FL client training jobs.

The parent process owns the communication rounds and aggregation. Workers receive
CPU tensors only, build their own client dataloaders, and return CPU results.
"""

import copy
import logging
import os
import random
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import torch
import torch.multiprocessing as mp


_worker_args = None
_worker_device = None
_worker_logger = None
_client_loaders = {}


def _client_seed(init_seed, round_id, client_id):
    """Return a stable seed that does not depend on worker scheduling order."""
    return int(init_seed) + int(round_id) * 1_000_003 + int(client_id) * 10_007


def _configure_worker(gpu_visibility, args, log_base_path):
    """Initialize one spawned process; called before experiments constructs a model."""
    global _worker_args, _worker_device, _worker_logger

    # Do this before the first CUDA operation. Inside the worker the chosen GPU is
    # then always the logical device cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_visibility)
    os.environ["OMP_NUM_THREADS"] = str(args.client_cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.client_cpu_threads)

    torch.set_num_threads(args.client_cpu_threads)
    torch.set_num_interop_threads(args.client_cpu_threads)

    pid = os.getpid()
    log_root, log_extension = os.path.splitext(log_base_path)
    worker_log_path = "%s.worker-%d%s" % (log_root, pid, log_extension or ".log")
    handler = logging.FileHandler(worker_log_path)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-8s %(message)s", datefmt="%m-%d %H:%M"
    ))
    _worker_logger = logging.getLogger("client_worker.%d" % pid)
    _worker_logger.setLevel(logging.DEBUG)
    _worker_logger.propagate = False
    _worker_logger.addHandler(handler)

    _worker_args = args
    _worker_device = torch.device("cuda:0")
    # set_device initializes CUDA. Some PyTorch versions otherwise reject peak
    # memory-stat resets before the first allocation with "Invalid device argument".
    torch.cuda.set_device(_worker_device)
    _worker_logger.info("Worker ready on visible GPU %s", gpu_visibility)


def _get_client_loader(experiments, client_id, dataidxs):
    """Build each disjoint client loader once per worker and retain only its subset."""
    if client_id in _client_loaders:
        return _client_loaders[client_id]

    args = _worker_args
    noise_level = args.noise
    if client_id == args.n_parties - 1:
        noise_level = 0

    loader_kwargs = {
        "num_workers": args.client_dataloader_workers,
        "persistent_workers": args.client_dataloader_workers > 0,
    }
    if args.noise_type == "space":
        train_dl, _, _, _ = experiments.get_dataloader(
            args.dataset, args.datadir, args.batch_size, 32, dataidxs,
            noise_level, client_id, args.n_parties - 1, **loader_kwargs
        )
    else:
        noise_level = args.noise / (args.n_parties - 1) * client_id
        train_dl, _, _, _ = experiments.get_dataloader(
            args.dataset, args.datadir, args.batch_size, 32, dataidxs,
            noise_level, **loader_kwargs
        )

    _client_loaders[client_id] = train_dl
    return train_dl


def _train_client(job):
    """Run exactly one client. This function executes in a spawned worker."""
    # Import lazily: experiments imports this module only inside its main guard.
    import experiments

    client_id = job["client_id"]
    round_id = job["round_id"]
    alg = job["alg"]
    args = _worker_args
    device = _worker_device

    experiments.args = args
    experiments.logger = _worker_logger

    seed = _client_seed(args.init_seed, round_id, client_id)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    train_dl = _get_client_loader(experiments, client_id, job["dataidxs"])
    _worker_logger.info(
        "Round %d network %s. n_training: %d",
        round_id, client_id, len(train_dl.dataset)
    )

    nets, _, _ = experiments.init_nets(args.net_config, args.dropout_p, 1, args)
    net = nets[0]
    global_net = copy.deepcopy(net)
    global_net.load_state_dict(job["global_state"])
    global_net.eval()

    # Job payloads are private to this invocation. Moving entries to CUDA does
    # not mutate the parent's dictionaries.
    ps_c = job["ps_c"]
    v = job["v"]
    common_args = (
        client_id, net, global_net, train_dl, None, args.epochs, args.lr,
        args.optimizer, args, ps_c, v, device, job["step"]
    )

    if alg == "fedmuon":
        _, _, delta_w, optimizer_state = experiments.train_net_muon(*common_args)
    elif alg == "fedadamw":
        _, _, delta_w, optimizer_state = experiments.train_net_adamw(*common_args)
    elif alg == "fedsophia":
        _, _, delta_w, optimizer_state = experiments.train_net_sophia(*common_args)
    else:
        raise ValueError("Parallel client training does not support algorithm %s" % alg)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    # Optimizer states may contain entries that were initialized on CUDA but
    # were never extracted by the legacy training functions. Normalize every
    # returned tensor to CPU before multiprocessing serializes the result.
    delta_w = {k: value.detach().to("cpu").clone() for k, value in delta_w.items()}
    optimizer_state = {
        k: value.detach().to("cpu").clone() for k, value in optimizer_state.items()
    }
    stats = {
        "elapsed": elapsed,
        "peak_memory_allocated": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        ),
        "peak_memory_reserved": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
        ),
    }
    return {
        "client_id": client_id,
        "delta_w": delta_w,
        "optimizer_state": optimizer_state,
        "n_samples": len(train_dl.dataset),
        "stats": stats,
    }


def _cpu_state(state):
    return {k: value.detach().to("cpu").clone() for k, value in state.items()}


def _parse_client_devices(args):
    """Resolve logical CUDA IDs and their CUDA_VISIBLE_DEVICES spellings."""
    if not torch.cuda.is_available():
        raise RuntimeError("--client-backend process requires at least one CUDA GPU")

    available = torch.cuda.device_count()
    requested = args.client_devices.strip() if args.client_devices else ""
    if not requested or requested.lower() == "auto":
        requested = str(args.device)
    if requested.lower() == "all":
        indices = list(range(available))
    else:
        indices = []
        for item in requested.split(","):
            name = item.strip()
            # Accept both intuitive logical IDs (0,1) and torch spellings.
            if name.isdigit():
                index = int(name)
            else:
                device = torch.device(name)
                if device.type != "cuda":
                    raise ValueError("Client devices must be CUDA devices, got %s" % item)
                index = torch.cuda.current_device() if device.index is None else device.index
            indices.append(index)

    if not indices:
        raise ValueError("No client GPUs selected")
    if len(set(indices)) != len(indices):
        raise ValueError("--client-devices contains duplicate GPUs")
    if any(index < 0 or index >= available for index in indices):
        raise ValueError(
            "Client GPU IDs %s are outside the %d visible CUDA devices" % (indices, available)
        )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    visibility_ids = visible.split(",") if visible else [str(i) for i in range(available)]
    return [(index, visibility_ids[index]) for index in indices]


class GPUClientPool:
    """A bounded pool of persistent spawned processes distributed over GPUs."""

    def __init__(self, args, log_base_path):
        if args.clients_per_gpu < 1:
            raise ValueError("--clients-per-gpu must be at least 1")
        if args.client_dataloader_workers < 0:
            raise ValueError("--client-dataloader-workers cannot be negative")
        if args.client_cpu_threads < 1:
            raise ValueError("--client-cpu-threads must be at least 1")

        self.args = args
        self.devices = _parse_client_devices(args)
        self.capacity = {
            device_id: args.clients_per_gpu for device_id, _ in self.devices
        }
        self._closed = False
        context = mp.get_context("spawn")
        self.executors = {
            device_id: ProcessPoolExecutor(
                max_workers=args.clients_per_gpu,
                mp_context=context,
                initializer=_configure_worker,
                initargs=(visibility, args, log_base_path),
            )
            for device_id, visibility in self.devices
        }

    def run_round(self, round_id, selected, global_model, ps_c, v, alg,
                  net_dataidx_map, step):
        """Train all selected clients and return results in selection order."""
        if self._closed:
            raise RuntimeError("The client pool is already shut down")

        # Make one immutable CPU snapshot for the whole round. Jobs refer to the
        # same Python payload objects; workers never share mutable CUDA state.
        global_state = _cpu_state(global_model.state_dict())
        ps_c_state = _cpu_state(ps_c)
        v_state = _cpu_state(v)
        step_cpu = step.detach().to("cpu").clone()
        pending = [
            {
                "client_id": int(client_id),
                "round_id": int(round_id),
                "alg": alg,
                "dataidxs": net_dataidx_map[int(client_id)],
                "global_state": global_state,
                "ps_c": ps_c_state,
                "v": v_state,
                "step": step_cpu,
            }
            for client_id in sorted(int(client_id) for client_id in selected)
        ]

        results = {}
        in_flight = {}
        futures_to_devices = {}
        slots_used = {device_id: 0 for device_id, _ in self.devices}

        def submit_next(device_id, job):
            future = self.executors[device_id].submit(_train_client, job)
            in_flight[future] = (device_id, job)
            futures_to_devices[future] = device_id
            slots_used[device_id] += 1

        try:
            # Round-robin the initial wave over every GPU's finite slots, then
            # refill a slot as soon as one client completes. Unequal partitions
            # therefore do not leave an available GPU idle behind a fixed batch.
            while pending:
                submitted = False
                for device_id, _ in self.devices:
                    if pending and slots_used[device_id] < self.capacity[device_id]:
                        submit_next(device_id, pending.pop(0))
                        submitted = True
                if not submitted:
                    break

            while in_flight:
                completed, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                for future in completed:
                    device_id, job = in_flight.pop(future)
                    futures_to_devices.pop(future, None)
                    slots_used[device_id] -= 1
                    try:
                        result = future.result()
                    except Exception as exc:
                        for other in in_flight:
                            other.cancel()
                        raise RuntimeError(
                            "Client %d failed on cuda:%d in round %d"
                            % (job["client_id"], device_id, round_id)
                        ) from exc
                    results[result["client_id"]] = result
                    if pending:
                        submit_next(device_id, pending.pop(0))
        finally:
            # Retain futures and their device mapping until shared-memory tensor
            # payloads have been fully consumed by all workers.
            futures_to_devices.clear()

        # Preserve legacy aggregation order, independently of job completion order.
        ordered = [results[int(client_id)] for client_id in selected]
        m_list = [result["optimizer_state"] for result in ordered]
        d_list = [result["delta_w"] for result in ordered]
        n_list = [result["n_samples"] for result in ordered]
        stats = {result["client_id"]: result["stats"] for result in ordered}
        return m_list, d_list, n_list, stats

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        for executor in self.executors.values():
            executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()

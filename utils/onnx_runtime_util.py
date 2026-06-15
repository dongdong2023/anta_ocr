import os

import onnxruntime as ort

from utils.logger_util import MyLogger


provider_logger = MyLogger().get_tag_logger("model")


def _build_provider_list(use_gpu=True, gpu_id=0, gpu_mem_gb=2):
    providers = ["CPUExecutionProvider"]
    if use_gpu:
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": gpu_id,
                    "gpu_mem_limit": int(gpu_mem_gb * 1024 * 1024 * 1024),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "DEFAULT",
                    "do_copy_in_default_stream": True,
                },
            ),
            "CPUExecutionProvider",
        ]
    return providers


def _resolve_thread_config(use_gpu):
    if use_gpu:
        return 1, 1

    cpu_count = os.cpu_count() or 1
    intra_threads = max(1, min(cpu_count, 4))
    inter_threads = 1 if intra_threads == 1 else 2
    return intra_threads, inter_threads


def build_session_options(use_gpu=True):
    so = ort.SessionOptions()
    intra_threads, inter_threads = _resolve_thread_config(use_gpu)
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = inter_threads
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return so


def create_session(model_path, use_gpu=True, gpu_id=0, gpu_mem_gb=2):
    so = build_session_options(use_gpu=use_gpu)
    providers = _build_provider_list(use_gpu=use_gpu, gpu_id=gpu_id, gpu_mem_gb=gpu_mem_gb)
    session = ort.InferenceSession(model_path, sess_options=so, providers=providers)
    log_session_provider(model_path, session, use_gpu)
    return session


def log_session_provider(model_path, session, requested_gpu):
    providers = session.get_providers()
    options = session.get_session_options()
    provider_logger.debug(
        f"[ONNX] {model_path} providers={providers}, "
        f"intra_threads={options.intra_op_num_threads}, inter_threads={options.inter_op_num_threads}"
    )
    if requested_gpu and "CUDAExecutionProvider" not in providers:
        provider_logger.error(f"[ONNX] GPU requested but CUDAExecutionProvider is unavailable for {model_path}")

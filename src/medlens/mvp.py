"""Dependency-free shipping policies; research runners retain their protocols.

The ID names a frozen application configuration, not a claim of scientific
validation. Returned snapshots are fresh JSON-safe values for durable job records.
"""

import sys

VERIFICATION_POLICY = 'citation-and-scope-v1'
POLICY_ID = 'medlens-mvp-source-findings-v7'
LLAMA_POLICY_ID = 'medlens-llama-source-findings-v5'
STUDY_FIELDS = ("population", "comparison", "measured_outcome", "direction", "time_frame", "uncertainty")
SELECTION_POLICY = 'bge-topic-coverage-v1'
SOURCE_LIMITS = {'focused': 3, 'overview': 5, 'ranked_list': 5}
CONTEXT_LIMIT = 3
REQUEST_TIMEOUT_SECONDS = 180.0
REQUEST_CLEANUP_RESERVE_SECONDS = 3.0
REQUEST_DELIVERY_RESERVE_SECONDS = 2.0
DEFAULT_CANDIDATE_LIMIT = 100
MIN_CANDIDATE_LIMIT = 1
MAX_CANDIDATE_LIMIT = 300
DEFAULT_TOP_K = 10
MIN_TOP_K = 1
MAX_TOP_K = 10
ANSWER_STYLE = 'source-findings'
ANSWER_MODEL = '4b'
INFERENCE_ENGINE = 'mlx'
EMBEDDING_DEVICE = 'mps'


def select_backend(backend=None, *, gpu=0, llama_dir=None):
    """Keep the original Apple policy for historical runs and non-Windows hosts."""
    if backend is None:
        backend = 'vulkan' if sys.platform == 'win32' else INFERENCE_ENGINE
    if backend not in ('mlx', 'cpu', 'vulkan'):
        raise ValueError('Choose mlx, cpu or vulkan')
    if type(gpu) is not int or gpu < 0 or (gpu and backend != 'vulkan'):
        raise ValueError('A nonzero GPU index requires Vulkan and must be positive')
    if backend == 'mlx' and llama_dir is not None:
        raise ValueError('Use --llama-dir only with cpu or vulkan')
    return backend


def add_backend_arguments(parser):
    parser.add_argument('--backend', choices=('mlx', 'cpu', 'vulkan'), default=select_backend(),
        help='Qwen inference backend (default: %(default)s). CPU and Vulkan use BGE on CPU.')
    parser.add_argument('--gpu-index', type=int, default=0, help='Vulkan device number (default: 0)')
    parser.add_argument('--llama-dir', help='Local llama.cpp builds and GGUF (default: ROOT/.cache/llama.cpp)')


def policy_snapshot(backend=INFERENCE_ENGINE, *, gpu=0):
    """Describe the application policy without importing models or runtime code."""
    backend = select_backend(backend, gpu=gpu)
    apple = backend == 'mlx'
    return {
        'id': POLICY_ID if apple else LLAMA_POLICY_ID,
        'request_deadline': {
            'seconds': REQUEST_TIMEOUT_SECONDS,
            'cleanup_reserve_seconds': REQUEST_CLEANUP_RESERVE_SECONDS,
            'delivery_reserve_seconds': REQUEST_DELIVERY_RESERVE_SECONDS,
            'origin': 'transport-ingress-before-validation-and-admission',
            'enforcement': ('owned-windows-job-termination-and-reap' if not apple and sys.platform == 'win32'
                            else 'owned-request-process-group-termination-and-reap'),
            'timeout_is_abstention': False,
            'client_delivery': 'measured-separately-including-polling-and-output',
        },
        'source': {
            'database': 'PubMed', 'fresh_search': True, 'text': 'title-and-abstract',
            'candidate_limit': {
                'default': DEFAULT_CANDIDATE_LIMIT,
                'min': MIN_CANDIDATE_LIMIT, 'max': MAX_CANDIDATE_LIMIT,
            },
        },
        'retrieval': {
            'method': 'dense-cosine-max-window', 'device': EMBEDDING_DEVICE if apple else 'cpu',
            'top_k': {'default': DEFAULT_TOP_K, 'min': MIN_TOP_K, 'max': MAX_TOP_K},
            'evidence_selection': {'policy': SELECTION_POLICY, 'source_limits': SOURCE_LIMITS.copy(),
                                   'context_article_limit': CONTEXT_LIMIT},
        },
        'answer': {
            'style': ANSWER_STYLE, 'model_profile': ANSWER_MODEL, 'study_fields': list(STUDY_FIELDS),
            'synthesis': 'local-synthesis-v1', 'max_model_calls': 2,
            'verification': VERIFICATION_POLICY,
            'engine': INFERENCE_ENGINE if apple else 'llama.cpp', 'independent_validation': False,
            **({} if apple else {'device': f'Vulkan{gpu}' if backend == 'vulkan' else 'cpu'}),
        },
    }

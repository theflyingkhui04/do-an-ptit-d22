"""CPU argument/byte/source/evidence contracts. No Triton/CUDA numerics are emulated."""
import ast
import copy
import functools
import hashlib
import io
import json
import os
import subprocess
import tarfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

import test_protocol_b_boundary as base_tests
import test_protocol_b_boundary_p177_k0_control as control_tests
from experiments import protocol_b_boundary_observer as observer
from experiments import protocol_b_boundary_sources as sources
from experiments.protocol_b import EvidenceError, fingerprint, file_sha


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setenv("M203_P177_ATTENTION_SUBSTITUTION", "1")
    monkeypatch.delenv("M203_P177_PRODUCER_K0", raising=False)
    old = observer._local
    import threading
    observer._local = threading.local()
    observer._early.clear()
    yield
    observer._local = old
    observer._early.clear()


def test_exact_source_transform_order_and_unrelated_ast_rejection():
    raw=base_tests.pinned_sources()[sources.ATTENTION_SOURCE].encode()
    assert sources.transform(sources.ATTENTION_SOURCE,raw)==raw
    patched=sources.transform(sources.ATTENTION_SOURCE,raw,attention=True)
    assert ast.dump(sources.normalized_transform_ast(sources.ATTENTION_SOURCE,patched,attention=True))==ast.dump(ast.parse(raw))
    text=patched.decode()
    assert text.count(sources.ATTENTION_HOOK)==1
    assert text.index(sources.ATTENTION_HOOK)<text.index("        return output\n\n    def _pth_key_value_caches(")
    for bad in [patched.replace(b"softmax_scale=self.scale",b"softmax_scale=0.0"),patched.replace(sources.ATTENTION_HOOK.encode(),b""),
                patched.replace(sources.ATTENTION_HOOK.encode(),sources.ATTENTION_HOOK.encode()*2)]:
        with pytest.raises(EvidenceError):sources.validate_transform(sources.ATTENTION_SOURCE,raw,bad,attention=True)
    # The pinned compute-only operation has no cache-write argument or invocation.
    tree=ast.parse(__import__('inspect').getsource(observer.attention_apply))
    calls=[n.func.attr if isinstance(n.func,ast.Attribute) else getattr(n.func,'id','') for n in ast.walk(tree) if isinstance(n,ast.Call)]
    assert not any('cache_update' in name or 'reshape_and_cache' in name for name in calls)
    assert calls.count('compute')==calls.count('copy_')==1



"""Exclusive ownership of an experiment dispatcher."""
from contextlib import contextmanager
import fcntl

@contextmanager
def dispatcher_lock(root):
    with (root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

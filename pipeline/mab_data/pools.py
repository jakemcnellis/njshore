"""Worker processes that start before any thread does.

A forked worker copies its parent's locks as they stand. Started from a busy thread it can copy one that is held, and then it
hangs when it exits: on Dec 24 2026 a storm update stood still for five minutes that way. Here the workers start at once, from
the thread that asks for them, and forget the parent's other pools."""
from concurrent.futures import ProcessPoolExecutor, process, thread


def _calm(): process._threads_wakeups.clear(); thread._threads_queues.clear()


def workers(n):
    ex = ProcessPoolExecutor(n, initializer=_calm); ex.submit(int).result()       # with fork, the first job starts every worker
    return ex

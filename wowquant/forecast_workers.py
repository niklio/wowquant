"""Parallelize independent ordinary fits while preserving discovery order."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import multiprocessing
import threading

from .discounts import discounted_tier
from .forecasts import DURATIONS, annotate_ordinary_trial


def ordinary_fit(session, spec):
    rows = session.predict(spec)
    if spec.strategy == "flip":
        rows.extend(discounted_tier(session, spec))
    return rows


_session = None


def _worker_init(session):
    global _session
    _session = session


def _fit_spec(spec):
    before = _session.exclusions.copy()
    rows = ordinary_fit(_session, spec)
    return rows, _session.exclusions - before


def _fit_target(job):
    spec, (target, rolling, anchor), duration = job
    before = _session.exclusions.copy()
    evidence = []
    rows = _session.predict(spec, _target_limit=target, _frontier_mode=True,
                            _rolling_first_ask=rolling, _confirmed_trade_anchor=anchor,
                            _duration=duration, _evidence=evidence,
                            )
    return rows, _session.exclusions - before, evidence


def _split_plan(session, spec, pool):
    phase = copy(session)
    phase.exclusions = Counter()
    phase._prices = {}
    phase._windows = {}
    phase._microstructures = {}
    phase._craft_post_windows = {}

    def submit_targets(spec, jobs):
        # Long rolling replays are started quickly. Results are still folded
        # into the same static/rolling trial order used by discovery control.
        replies = {}
        for index in sorted(range(len(jobs)), key=lambda index: jobs[index][1], reverse=True):
            durations = DURATIONS if jobs[index][1] else (None,)
            replies[index] = [
                pool.apply_async(_fit_target, ((spec, jobs[index], duration),))
                for duration in durations
            ]
        forecasts = []
        for index in range(len(jobs)):
            parts = [future.get() for future in replies[index]]
            if len(parts)==1:
                rows, excluded, _ = parts[0]
                phase.exclusions.update(excluded)
            else:
                rows = [row for forecasts, _, _ in parts for row in forecasts]
                evidence = [state for _, _, states in parts for state in states]
                annotate_ordinary_trial(rows, evidence)
                if not rows:
                    phase.exclusions.update(parts[0][1])
            forecasts.append(rows)
        return forecasts

    phase.fit_targets = submit_targets
    return ordinary_fit(phase, spec), phase.exclusions


def fit_ordinary(session, specs, workers):
    """Fork a read-only tape from the single-threaded report process."""
    if (workers <= 1 or len(specs) <= 1 or threading.active_count() != 1
            or "fork" not in multiprocessing.get_all_start_methods()):
        return [row for spec in specs for row in ordinary_fit(session, spec)]

    def work_size(index):
        spec = specs[index]
        quote = session.tape.get(spec.item, session.hour)
        return spec.strategy == "craft", quote.listed if quote else 0

    # Start large craft replays early. Restore catalog order before the
    # cross-family significance control and allocation tie breaks.
    order = sorted(range(len(specs)), key=work_size, reverse=True)
    context = multiprocessing.get_context("fork")
    split = [index for index in order[:12] if specs[index].strategy == "craft"]
    single = [index for index in order if index not in split]
    with context.Pool(min(workers, len(specs)), initializer=_worker_init,
                      initargs=(session,)) as pool:
        with ThreadPoolExecutor(max_workers=max(1, len(split))) as organizers:
            pieces = {index:organizers.submit(_split_plan, session, specs[index], pool)
                      for index in split}
            replies = pool.map(_fit_spec, [specs[index] for index in single], chunksize=5)
            results = dict(zip(single, replies, strict=True))
            results.update((index, job.result()) for index, job in pieces.items())

    forecasts = []
    for index in range(len(specs)):
        rows, exclusions = results[index]
        forecasts.extend(rows)
        session.exclusions.update(exclusions)
    return forecasts

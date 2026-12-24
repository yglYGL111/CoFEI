"""Two attempts per session, with solver diagnostics."""
from dataclasses import asdict
import time
import traceback
import warnings
from .storage import encode


def error_context(progress):
    # Never put an invalid solver return (e.g., NaN) back into the failure log.
    fits = progress['fits']
    last = None
    if fits:
        last = {k:fits[-1][k] for k in ('n','history','last','hypothetical','stream','status')
                if k in fits[-1]}
        last['fit_info_repr'] = repr(fits[-1].get('fit_info'))[:2000]
    return dict(last_fit=last,pending=progress.get('pending'),
                completed_rounds=len(progress['rounds']))


def attempt(job):
    from .engine import session
    try:
        import resource
    except ImportError:
        resource = None
    errors = []
    start = time.perf_counter()
    for index in range(2):
        progress = dict(rounds=[],fits=[])
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as events:
            warnings.simplefilter('once')
            try:
                record = session(job,progress)
                encode(record)  # check strict JSON, e.g. nonfinite native metadata
            except Exception as exc:
                errors.append(dict(kind=type(exc).__name__,message=str(exc),
                    detail=traceback.format_exc(),attempt=index+1,**error_context(progress),
                    seconds=time.perf_counter()-t0,
                    warnings=[str(w.message) for w in events]))
                if index==0:
                    continue
                record = dict(**asdict(job),status='FAILED')
            record.update(attempts=index+1,errors=errors,elapsed=time.perf_counter()-start,
                warnings=[str(w.message) for w in events],
                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None)
            return record

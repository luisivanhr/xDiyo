"""Honor sparse, reviewed result-release bounds in historical populations."""


def respect_result_availability(metadata, available):
    """Never let a proxy predate a reviewed result bound; retain unknown releases.

    ``result_available_at`` is sparse UTC datetime metadata, not a predictor.
    It may be a conservative end-of-completion-day bound rather than an exact
    publication timestamp. Explicit later availability remains later. NaT in
    the supplied availability remains unknown even when a bound is present.
    """
    import pandas as pd

    if isinstance(available, pd.Series) and not available.index.equals(metadata.index):
        raise ValueError('Result availability must align with metadata.')
    result = pd.Series(available, index=metadata.index)
    if 'result_available_at' not in metadata:
        return result
    bound = result_availability_bounds(metadata)
    result = pd.to_datetime(result, utc=True, errors='raise')
    return result.mask(result.notna() & bound.notna() & result.lt(bound), bound)


def result_availability_bounds(metadata):
    """Parse sparse reviewed bounds without interpreting numbers as epochs."""
    import pandas as pd
    from pandas.api.types import is_numeric_dtype
    raw = metadata['result_available_at']
    if is_numeric_dtype(raw.dtype) and raw.notna().any():
        raise TypeError('result_available_at must contain datetimes, not unitless numbers.')
    return pd.to_datetime(raw, utc=True, errors='raise')

DEFAULT_RESULT_DELAY_MINUTES = 120


def validate_result_delay(value):
    if type(value) is not int or value < 0:
        raise ValueError("result_delay_minutes must be a nonnegative integer")
    return value


def result_release_ns(kick, *, result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES, available_at=None):
    """UTC ns for a completed match. A reviewed lower bound can only delay admission."""
    import numpy as np

    kick = np.asarray(kick)
    if kick.ndim != 1 or kick.dtype.kind != "i":
        raise ValueError("Expected signed integer kickoff nanoseconds")
    delay = validate_result_delay(result_delay_minutes) * 60_000_000_000
    if delay > np.iinfo(np.int64).max or np.any(kick > np.iinfo(np.int64).max - delay):
        raise ValueError("Result delay exceeds the timestamp range")
    release = kick.astype(np.int64) + delay
    if available_at is not None:
        bounds = np.asarray(available_at)
        if bounds.shape != kick.shape or bounds.dtype.kind != "i":
            raise ValueError("Expected aligned UTC result bounds in integer nanoseconds")
        release = np.maximum(release, bounds)
    return release


def daily_admission(kick, *, result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES, available_at=None):
    """First eligible midnight in UTC ns, with a strictly earlier kickoff even at delay zero."""
    import numpy as np

    day = 86_400_000_000_000
    release = result_release_ns(kick, result_delay_minutes=result_delay_minutes, available_at=available_at)
    return np.maximum(np.asarray(kick) // day + 1, -(-release // day)) * day


def delayed_results(metadata, kickoff, result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES):
    """Apply the recipe clock and the native reviewed result floor to an aligned Series."""
    import pandas as pd

    delay = pd.Timedelta(minutes=validate_result_delay(result_delay_minutes))
    return respect_result_availability(metadata, kickoff + delay)

"""Daily historical map: raw-clock hourly speed and mean 15-minute proxy index."""
from datetime import date
import h5py
import numpy as np

# Same fixed working calibration as the shipped W1 map snapshot.
V_FREE, V_JAM = 69.25, 25.444


def query(ds, day):
    if ds.source != 'METR-LA':
        raise ValueError('METR-LA is not active')
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError('Use YYYY-MM-DD')
    meta = ds.meta
    first, last = [v[:10] for v in meta['raw_time_range']]
    if not first <= day <= last:
        raise ValueError(f'Available dates: {first} to {last}')
    unit = meta['time_unit']
    start = np.datetime64(day, unit).astype('int64')
    ticks = int(np.timedelta64(5, 'm') / np.timedelta64(1, unit))
    with h5py.File(meta['file'], 'r') as f:
        group = f[meta['h5_group']]
        clock = group[meta['time_axis']][:]
        lo, hi = np.searchsorted(clock, [start, start + 288*ticks])
        raw = group['block0_values'][lo:hi]
        labels = group['block0_items'] if 'block0_items' in group else group['axis0']
        ids = [x.decode() if isinstance(x, bytes) else str(x) for x in labels[:]]
    offsets = (clock[lo:hi] - start) // ticks
    values = np.full((288, len(ids)), np.nan)
    values[offsets] = np.where(np.isfinite(raw) & (raw > 0), raw, np.nan)
    def average(arr, axis):
        valid = np.isfinite(arr)
        counts = valid.sum(axis=axis)
        sums = np.where(valid, arr, 0).sum(axis=axis)
        means = np.full(counts.shape, np.nan)
        np.divide(sums, counts, out=means, where=counts > 0)
        return means, counts
    quarter, _ = average(values.reshape(96, 3, len(ids)), 1)
    proxy = np.clip(1 + 9*(V_FREE-quarter)/(V_FREE-V_JAM), 1, 10)
    idx, quarters = average(proxy.reshape(24, 4, len(ids)), 1)
    speed, counts = average(values.reshape(24, 12, len(ids)), 1)
    def number(x):
        return round(float(x), 3) if np.isfinite(x) else None
    return {'date': day, 'source': 'METR-LA', 'coverage': [first,last],
            'by_sensor': {sid: {str(h): {'mean':number(speed[h,i]), 'index':number(idx[h,i]),
                                          'n':int(counts[h,i]), 'index_slots':int(quarters[h,i])}
                                for h in range(24)} for i,sid in enumerate(ids)},
            'expected_per_hour': 12, 'v_free': V_FREE, 'v_jam': V_JAM,
            'timezone': 'Raw clock; timezone unverified',
            'index_measure': 'Mean of valid 15-minute speed-based indices; missing excluded'}

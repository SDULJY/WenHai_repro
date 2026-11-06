"""Verify downloaded assets, dependency imports and GPU model loading; no forecast."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import numpy as np
import xarray as xr
import pandas as pd
import metpy
from metpy.calc import specific_humidity_from_dewpoint
from metpy.units import units
from aerobulk.flux import noskin_np
import onnxruntime as ort

root = Path(__file__).resolve().parent.parent
report = {'files': {}, 'versions': {}, 'datasets': {}}
for item in json.loads((root / 'setup/official-files.json').read_text()):
    if item['name'] in ('inference.py', 'Readme.md'):
        continue
    path = root / item['name']
    assert path.stat().st_size == item['size'], path.name
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
    report['files'][path.name] = {'bytes': path.stat().st_size, 'sha256': sha.hexdigest()}
    print('FILE OK:', path.name, flush=True)
for name, channels in [('GLORYS', 93), ('flux', 8)]:
    lower = np.load(root / ('min_' + name + '.npy'), allow_pickle=False)
    upper = np.load(root / ('max_' + name + '.npy'), allow_pickle=False)
    assert lower.shape == upper.shape == (channels,)
    assert np.isfinite(lower).all() and np.isfinite(upper).all()
    assert (upper > lower).all()
with xr.open_dataset(root / 'sample_GLORYS_23lev.nc') as ocean, xr.open_dataset(root / 'sample_ERA5_d0.083.nc') as forcing, xr.open_dataset(root / 'mask_GLORYS.nc') as mask:
    for name, ds in [('ocean', ocean), ('forcing', forcing), ('mask', mask)]:
        report['datasets'][name] = {'sizes': dict(ds.sizes), 'variables': list(ds.data_vars)}
        print(name, report['datasets'][name], flush=True)
    assert ocean.sizes['time'] == 1 and ocean.sizes['depth'] == 23
    assert forcing.sizes['time'] == 10
    for name in ['uo', 'vo', 'thetao', 'so']:
        assert ocean[name].shape == (1, 23, 2041, 4320), (name, ocean[name].shape)
    assert ocean.zos.shape == (1, 2041, 4320)
    assert mask['mask'].shape == (93, 2041, 4320)
    for name in ['t2m', 'd2m', 'u10', 'v10', 'mtpr', 'ssr', 'strd', 'msl']:
        assert forcing[name].shape == (10, 2041, 4320), (name, forcing[name].shape)
    for coord in ['latitude', 'longitude']:
        physical = {'latitude': 'lat', 'longitude': 'lon'}[coord]
        np.testing.assert_allclose(ocean[coord], forcing[physical], atol=1e-5)
        np.testing.assert_allclose(ocean[coord], mask[coord], atol=1e-5)
    report['initial_time'] = str(ocean.time.values[0])
    report['forcing_time'] = [str(t) for t in forcing.time.values]
    report['forcing_units'] = {v: forcing[v].attrs.get('units') for v in forcing.data_vars}
    assert ocean.time.values[0].astype('datetime64[D]') == forcing.time.values[0].astype('datetime64[D]')
    assert np.all(np.diff(forcing.time.values) == np.timedelta64(1, 'D'))
q = specific_humidity_from_dewpoint(101325 * units.Pa, 285 * units.K).to('kg/kg').magnitude
fields = [np.full(4, value, dtype=np.float64) for value in (293.15, 290.15, q, 5.0, 1.0, 101325.0)]
flux = noskin_np(*fields, 'ncar', 2, 10, 4, False)
assert len(flux) == 5 and all(np.isfinite(f).all() for f in flux)
print('AEROBULK and METPY OK', flush=True)
for name in ['numpy', 'xarray', 'pandas', 'metpy', 'onnxruntime', 'aerobulk-python']:
    try:
        report['versions'][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        import sys
        records = list((Path(sys.prefix) / 'conda-meta').glob(name + '-*.json'))
        report['versions'][name] = json.loads(records[0].read_text())['version'] if records else 'unavailable'
print('ORT available providers:', ort.get_available_providers(), flush=True)
assert 'CUDAExecutionProvider' in ort.get_available_providers()
options = ort.SessionOptions()
options.intra_op_num_threads = 4
session = ort.InferenceSession(str(root / 'WenHai.onnx'), sess_options=options, providers=['CUDAExecutionProvider'])
report['model_providers'] = session.get_providers()
assert report['model_providers'][0] == 'CUDAExecutionProvider', report['model_providers']
report['model_inputs'] = [{'name': x.name, 'shape': x.shape, 'type': x.type} for x in session.get_inputs()]
report['model_outputs'] = [{'name': x.name, 'shape': x.shape, 'type': x.type} for x in session.get_outputs()]
report['forecast_run'] = False
(root / 'setup/verification.json').write_text(json.dumps(report, indent=2))
print('GPU MODEL LOAD OK:', report['model_inputs'], flush=True)
print('SETUP VERIFIED. No forecast executed.', flush=True)

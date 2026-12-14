"""End-to-end test of the command-line pipeline on small synthetic videos (CPU, a few seconds each)."""
import json

import numpy as np
import pytest
import tifffile

from unlucky_imaging import ser
from unlucky_imaging.cli import main
from unlucky_imaging.synthetic import make_video, write_ser

TEL_ARGS = ['--aperture', '235', '--obstruction', '85', '--pixel-scale', '0.1665']


@pytest.mark.parametrize('camera', ['mono', 'bayer'])
def test_cli_run_and_frc(tmp_path, camera):
    capture = tmp_path / 'capture.ser'
    write_ser(capture, make_video(camera=camera, n_frames=40, size=128, seed=1))
    assert ser.read_header(capture).is_bayer == (camera == 'bayer')

    work = tmp_path / 'work'
    main(['run', str(capture), '-o', str(work), '--keep', '24', '--outer', '2', '--device', 'cpu', '--frc']
         + TEL_ARGS)

    prep = json.loads((work / 'prep.json').read_text())
    assert prep['camera'] == camera
    assert np.load(work / 'aligned_stack.npy').shape[0] == len(prep['frame_indices'])

    summary = json.loads((work / 'mfbd.json').read_text())
    assert summary['patches_done'] > 0
    assert 0.5 < summary['median_chi2'] < 2.0  # raw chi^2/N of the patch fits

    img = tifffile.imread(work / 'mfbd_target.tif')
    h, w = prep['crop_size']
    assert img.shape == ((h, w, 3) if camera == 'bayer' else (h, w))
    assert np.isfinite(img).all()
    assert (work / 'mfbd_comparison.png').exists() and (work / 'mfbd_loss.png').exists()
    out = np.load(work / 'mfbd.npz')
    assert out['chi2_history'].shape == (summary['patches_done'], 3)  # --outer 2: 3 object steps
    assert np.abs(out['channel_shifts']).max() < 0.5  # synthetic data have no dispersion

    frames = np.genfromtxt(work / 'mfbd_frames.csv', delimiter=',', names=True)
    assert len(frames) == summary['n_frames'] and out['frame_chi2'].shape == (summary['patches_done'], summary['n_frames'])

    # a window of sharpness ranks: frames 6..13 of the stack, even ones only
    main(['deconvolve', str(work), '--skip', '5', '--frames', '8', '--half', 'even', '--tag', '_w', '--outer', '1',
          '--lam-modes', '1e-3', '--device', 'cpu'] + TEL_ARGS)
    w = np.load(work / 'mfbd_w_even.npz')
    assert w['frames'].tolist() == [5, 7, 9, 11]
    wj = json.loads((work / 'mfbd_w_even.json').read_text())
    assert wj['skip'] == 5 and wj['lam_modes'] == 1e-3

    # results written elsewhere than the prepared stack
    main(['deconvolve', str(work), '--frames', '4', '--outer', '1', '--out-dir', str(work / 'elsewhere'),
          '--device', 'cpu'] + TEL_ARGS)
    assert (work / 'elsewhere' / 'mfbd.npz').exists() and (work / 'elsewhere' / 'mfbd_target.tif').exists()

    frc = json.loads((work / 'frc.json').read_text())
    assert len(frc['channels']) == (3 if camera == 'bayer' else 1)
    assert (work / 'frc.png').exists()


def test_cli_export_raw_and_rgb(tmp_path):
    capture = tmp_path / 'capture.ser'
    write_ser(capture, make_video(camera='bayer', n_frames=12, size=128, seed=2))
    for mode, color_id in (('raw', ser.BAYER_RGGB), ('bilinear', ser.RGB)):
        out = tmp_path / f'centred_{mode}.ser'
        main(['export', str(capture), str(out), '--demosaic', mode])
        hdr = ser.read_header(out)
        assert hdr.frame_count == 12
        assert hdr.color_id in (color_id,) + ((ser.BAYER_GRBG, ser.BAYER_GBRG, ser.BAYER_BGGR) if mode == 'raw' else ())

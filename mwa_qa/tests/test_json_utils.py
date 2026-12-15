import functools
import http.server
import json
import threading

import pytest

from mwa_qa import json_utils as ju


@pytest.fixture
def served_json(tmp_path):
    """A metrics json served over http, like a presigned object store link."""
    path = tmp_path / 'birli_1442000200_prepvis_metrics.json'
    path.write_text(json.dumps({'OBSID': 'field', 'ANNUMBERS': [0, 1]}))
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield path, 'http://127.0.0.1:%d/%s' % (server.server_port, path.name)
    server.shutdown()


def test_load_json_from_path(served_json):
    path, _ = served_json
    assert ju.load_json(str(path))['ANNUMBERS'] == [0, 1]


def test_load_json_from_url(served_json):
    path, url = served_json
    assert ju.load_json(url + '?X-Amz-Signature=abc') == ju.load_json(str(path))


def test_url_basename_drops_the_query():
    url = 'https://host/bucket/birli_1442000200_x.json?X-Amz-Date=20261215T015435Z'
    assert ju.url_basename(url) == 'birli_1442000200_x.json'
    assert ju.url_basename('dir/birli_1.json') == 'birli_1.json'
    assert ju.is_url(url) and not ju.is_url('dir/birli_1.json')


def test_local_copy_downloads_and_cleans_up(served_json, tmp_path, monkeypatch):
    import os
    from mwa_qa.remote import local_copy
    path, url = served_json
    cache = tmp_path / 'cache'
    cache.mkdir()
    monkeypatch.setenv('MWA_QA_CACHE_DIR', str(cache))
    with local_copy(url + '?X-Amz-Signature=abc') as local:
        assert os.path.basename(local) == path.name
        assert open(local).read() == path.read_text()
        assert os.path.dirname(local).startswith(str(cache))
    assert os.listdir(cache) == []


def test_local_copy_leaves_a_path_alone(served_json):
    from mwa_qa.remote import local_copy
    path, _ = served_json
    with local_copy(str(path)) as local:
        assert local == str(path)
    assert path.exists()


def test_image_reads_from_url(tmp_path):
    """Image takes a url, including the pixel to sky lookup, which has no file."""
    import functools
    import http.server
    import threading
    import numpy as np
    from astropy.io import fits
    from mwa_qa.read_image import Image

    hdu = fits.PrimaryHDU(np.random.RandomState(0).normal(
        size=(1, 1, 64, 64)).astype('float32'))
    for key, value in (('OBJECT', 'obs'), ('DATE-OBS', '2026-01-01T00:00:00'),
                       ('CDELT1', -0.01), ('CDELT2', 0.01), ('BMAJ', 0.05),
                       ('BMIN', 0.04), ('BPA', 0.0), ('CRVAL4', -5.0),
                       ('CTYPE1', 'RA---SIN'), ('CTYPE2', 'DEC--SIN'),
                       ('CRVAL1', 60.0), ('CRVAL2', -30.0),
                       ('CRPIX1', 32.0), ('CRPIX2', 32.0)):
        hdu.header[key] = value
    path = tmp_path / 'wsclean_1088806248_XX.fits'
    hdu.writeto(path)
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = 'http://127.0.0.1:%d/%s?X-Amz-Date=20261215' % (
            server.server_port, path.name)
        remote, local = Image(url), Image(str(path))
    finally:
        server.shutdown()
    assert remote.rms == local.rms and remote.image_size == local.image_size
    assert remote.src_pix((60.0, -30.0)) == local.src_pix((60.0, -30.0))

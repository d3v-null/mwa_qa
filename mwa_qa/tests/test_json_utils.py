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

from contextlib import contextmanager
from urllib.request import urlopen
import os
import shutil
import tempfile

from mwa_qa.json_utils import is_url, url_basename

CHUNK = 16 * 1024 * 1024


@contextmanager
def local_copy(path, cache_dir=None, timeout=60):
    """
    A local path for a file given as a path or an http(s) url, such as the
    presigned link `rclone link` prints. A url is downloaded to a temporary
    directory that is removed afterwards, so the file is only on disk while
    it is being read.

    A visibility file can be tens of GB, so point cache_dir (or the
    MWA_QA_CACHE_DIR or TMPDIR environment variables, in that order) at a disk
    with room for it.
    """
    if not is_url(path):
        yield str(path)
        return
    cache_dir = cache_dir or os.environ.get('MWA_QA_CACHE_DIR') or None
    tmpdir = tempfile.mkdtemp(prefix='mwa_qa_', dir=cache_dir)
    try:
        local = os.path.join(tmpdir, url_basename(path) or 'download')
        with urlopen(path, timeout=timeout) as src, open(local, 'wb') as dst:
            shutil.copyfileobj(src, dst, CHUNK)
        yield local
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

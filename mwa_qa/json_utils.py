import json
from urllib.parse import urlparse
from urllib.request import urlopen
import numpy as np


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def write_metrics(metrics, filename):
    """
    Writing metrics stored as a dictionary to json file
    - metrics : Dictionary containing the metrics
    - filename : Name of the output file.
    """
    if filename.split('.')[-1] != 'json':
        filename += '.json'
    with open(filename, 'w') as outfile:
        json.dump(metrics, outfile, indent=4, cls=NpEncoder)


def is_url(path):
    return urlparse(str(path)).scheme in ('http', 'https')


def url_basename(path):
    """
    The file name of a path or a url. A presigned link such as the ones
    `rclone link` makes carries a long query string, which is not part of the
    name and would hide the obsid in it from anything that parses the name.
    """
    return urlparse(str(path)).path.rsplit('/', 1)[-1]


def local_name(path):
    """
    A path to derive output names from: the file name for a url, which has
    nowhere to write beside it, and the path itself otherwise.
    """
    return url_basename(path) if is_url(path) else path


def load_json(filename, timeout=60):
    """
    Read a json file from a local path or an http(s) url, e.g. the link
    `rclone link mwaeor:<bucket>/<file>.json` prints.
    """
    if is_url(filename):
        with urlopen(filename, timeout=timeout) as fl:
            return json.load(fl)
    with open(filename, 'r') as fl:
        data = json.load(fl)
    return data


def json_keys(filename):
    data = load_json(filename)
    return list(data.keys())

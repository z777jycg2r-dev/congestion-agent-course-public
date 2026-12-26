"""This release has no CSV upload backend. Fail explicitly for dataset requests."""


class UploadError(Exception):
    status = 503
    payload = {"error": "此版本暂未接入文件上传服务，请切回默认数据。"}


def receive(headers, stream):
    raise UploadError()


def resolve(dataset_id, token):
    raise UploadError()

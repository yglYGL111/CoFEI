"""Strict JSON serialization for session records."""
import json


def encode(value):
    def scalar(v):
        if hasattr(v,'tolist'):
            return v.tolist()
        if hasattr(v,'item'):
            return v.item()
        raise TypeError(type(v).__name__)
    return json.dumps(value,default=scalar,ensure_ascii=False,allow_nan=False,
                      separators=(',',':')).encode('utf-8')

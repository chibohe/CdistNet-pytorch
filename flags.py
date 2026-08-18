'''
Description: CDistNet
version: 1.0
Author: YangBitao
Date: 2021-11-26 20:20:28
Contact: yangbitao001@ke.com
'''


from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import yaml


class FlagsNode():
    """Picklable attribute-access container for nested flag dictionaries.

    Replaces the dynamically-created namedtuple, whose class lived inside a
    function and could not be resolved by pickle. That made any torch Dataset
    holding the flags (e.g. LmdbDataset) raise _pickle.PicklingError on
    Windows, where DataLoader workers are spawned.
    """

    def __init__(self, d):
        for key, value in d.items():
            if type(value) is dict:
                setattr(self, key, FlagsNode(value))
            else:
                setattr(self, key, value)


class Flags():

    def __init__(self, config_file):
        with open(config_file, 'r') as f:
            d = yaml.safe_load(f)

        self.flags = FlagsNode(d)

    def get(self):
        return self.flags

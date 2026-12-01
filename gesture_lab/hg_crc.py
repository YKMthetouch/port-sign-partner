"""Table CRC for HG telemetry/arm messages using the installed SDK's packing.

No transport is created here. The SDK's little-endian word packing (including
padding and exclusion of the final CRC field) is preserved exactly. Only its
Python bit loop is replaced; Windows otherwise spends most of a 500 Hz receive
budget in that loop and can starve other SDK response callbacks.
"""
from __future__ import annotations

_POLYNOMIAL = 0x04C11DB7
_MASK = 0xFFFFFFFF


def _make_table():
    values = []
    for byte in range(256):
        crc = byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (_POLYNOMIAL if crc & 0x80000000 else 0)) & _MASK
        values.append(crc)
    return tuple(values)


_TABLE = _make_table()


def crc32_words(words):
    """SDK CRC: MSB-first uint32 words, init FFFFFFFF, no final xor."""
    crc = _MASK
    table = _TABLE
    for word in words:
        crc ^= word
        crc = ((crc << 8) & _MASK) ^ table[crc >> 24]
        crc = ((crc << 8) & _MASK) ^ table[crc >> 24]
        crc = ((crc << 8) & _MASK) ^ table[crc >> 24]
        crc = ((crc << 8) & _MASK) ^ table[crc >> 24]
    return crc


class HGCRC:
    """Use official SDK packing; fail closed if its required interface changes.

    The private packers are deliberately reused rather than duplicating the
    protocol layout. Their presence and outputs are covered by offline tests
    against the installed SDK, including both HG LowState and HG LowCmd.
    """
    def __init__(self, sdk_crc):
        self._packers = {
            'unitree_hg.msg.dds_.LowState_': getattr(sdk_crc, '_CRC__PackHGLowState', None),
            'unitree_hg.msg.dds_.LowCmd_': getattr(sdk_crc, '_CRC__PackHGLowCmd', None),
        }
        if not all(callable(packer) for packer in self._packers.values()):
            raise RuntimeError('Installed SDK HG CRC packing interface is unsupported')

    def Crc(self, message):
        packer = self._packers.get(getattr(message, '__idl_typename__', None))
        if packer is None:
            raise TypeError('HG CRC requires an HG LowState or LowCmd message')
        return crc32_words(packer(message))

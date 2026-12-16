"""Lossless PCM WAV delta encoding. Audio bytes are not LLM text tokens."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import struct
import zlib

AUDIO_EXTENSIONS = {'.wav', '.wave'}
MAX_AUDIO_BYTES = 50 * 1024 * 1024
MAGIC = b'SDTCWAV1'
HEADER = struct.Struct('<8scI32s')


@dataclass(frozen=True)
class PCMLayout:
    channels: int
    sample_rate: int
    sample_width: int
    data_offset: int
    data_size: int

    @property
    def frames(self) -> int:
        return self.data_size // (self.channels * self.sample_width)

    def metadata(self) -> dict:
        return {'channels': self.channels, 'sample_rate_hz': self.sample_rate,
                'sample_width_bits': self.sample_width * 8, 'frames': self.frames,
                'duration_seconds': self.frames / self.sample_rate,
                'pcm_bytes': self.data_size, 'format': 'integer_pcm_wav'}


def inspect_wav(data: bytes) -> PCMLayout:
    """Locate PCM samples while retaining every other RIFF byte."""
    if not 12 <= len(data) <= MAX_AUDIO_BYTES or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('Expected a nonempty RIFF PCM WAV file up to 50 MB')
    end = struct.unpack_from('<I', data, 4)[0] + 8
    if end > len(data) or end < 12:
        raise ValueError('Invalid RIFF length')
    fmt = samples = None
    pos = 12
    while pos < end:
        if pos + 8 > end:
            raise ValueError('Truncated WAV chunk header')
        kind, size = struct.unpack_from('<4sI', data, pos)
        start = pos + 8
        stop = start + size
        if stop > end or (stop < end and stop + (size & 1) > end):
            raise ValueError('Truncated WAV chunk')
        if kind == b'fmt ':
            if fmt is not None or size < 16:
                raise ValueError('Missing or duplicate WAV format information')
            fmt = struct.unpack_from('<HHIIHH', data, start)
            tag = fmt[0]
            if tag == 0xfffe and size >= 40:
                # WAVE_FORMAT_EXTENSIBLE with integer PCM subformat.
                tag = 1 if data[start+24:start+40] == bytes.fromhex('0100000000001000800000aa00389b71') else tag
            if tag != 1:
                raise ValueError('Only integer PCM WAV is supported; compressed or floating-point audio is not transcoded')
        elif kind == b'data':
            if samples is not None:
                raise ValueError('Multiple WAV data chunks are not supported')
            samples = (start, size)
        pos = min(end, stop + (size & 1))
    if fmt is None or samples is None:
        raise ValueError('WAV needs both format and audio data chunks')
    _, channels, rate, byte_rate, align, bits = fmt
    offset, size = samples
    width = bits // 8
    if bits not in (8, 16, 24, 32) or not channels or not rate or align != channels * width or byte_rate != rate * align or size % align:
        raise ValueError('Unsupported or inconsistent PCM sample layout')
    return PCMLayout(channels, rate, width, offset, size)


class DeltaEncoder:
    """First-order modular differences along each separate audio channel."""

    @staticmethod
    def transform(data: bytes, layout: PCMLayout, inverse: bool = False) -> bytes:
        start, size, width = layout.data_offset, layout.data_size, layout.sample_width
        raw = data[start:start+size]
        if not raw:
            return data
        try:
            import numpy as np
        except ImportError:
            # Standard-library fallback; no additional model required.
            mask = (1 << (width * 8)) - 1
            previous = [0] * layout.channels
            result = bytearray(size)
            for index in range(0, size, width):
                ch = (index // width) % layout.channels
                value = int.from_bytes(raw[index:index+width], 'little')
                out = (value + previous[ch] if inverse else value - previous[ch]) & mask
                previous[ch] = out if inverse else value
                result[index:index+width] = out.to_bytes(width, 'little')
            encoded = bytes(result)
        else:
            if width == 3:
                octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1,3).astype(np.uint32)
                values = (octets[:,0] | (octets[:,1] << 8) | (octets[:,2] << 16)).reshape(-1,layout.channels)
            else:
                values = np.frombuffer(raw, dtype=np.dtype(f'<u{width}')).reshape(-1,layout.channels)
            if inverse:
                result = np.cumsum(values, axis=0, dtype=values.dtype)
            else:
                result = np.empty_like(values)
                result[0] = values[0]
                result[1:] = values[1:] - values[:-1]
            if width == 3:
                flattened = result.reshape(-1)
                encoded = np.stack((flattened & 255,(flattened >> 8) & 255,(flattened >> 16) & 255),axis=1).astype(np.uint8).tobytes()
            else:
                encoded = result.tobytes()
        return data[:start] + encoded + data[start+size:]

    @staticmethod
    def decode(packet: bytes) -> bytes:
        # Adaptive raw fallback remains directly playable WAV.
        if packet.startswith(b'RIFF'):
            inspect_wav(packet)
            return packet
        if len(packet) < HEADER.size:
            raise ValueError('Truncated audio packet')
        magic, mode, length, digest = HEADER.unpack_from(packet)
        if magic != MAGIC or mode not in (b'D',b'Z') or not 12 <= length <= MAX_AUDIO_BYTES:
            raise ValueError('Invalid audio packet header')
        stream = zlib.decompressobj()
        try:
            payload = stream.decompress(packet[HEADER.size:],length+1)
        except zlib.error as exc:
            raise ValueError('Invalid compressed audio payload') from exc
        if len(payload) != length or not stream.eof or stream.unused_data or stream.unconsumed_tail:
            raise ValueError('Audio packet size or stream integrity mismatch')
        layout = inspect_wav(payload)
        original = DeltaEncoder.transform(payload, layout, inverse=True) if mode == b'D' else payload
        if sha256(original).digest() != digest:
            raise ValueError('Audio packet checksum mismatch')
        return original

    @staticmethod
    def encode(data: bytes) -> AudioResult:
        layout = inspect_wav(data)
        digest = sha256(data).digest()
        def pack(mode, transformed):
            return HEADER.pack(MAGIC,mode,len(data),digest) + zlib.compress(transformed,level=3)
        delta = pack(b'D',DeltaEncoder.transform(data,layout))
        plain = pack(b'Z',data)
        # Include complete packet overhead; prefer the original on ties.
        packet, method = min(((data,'original_wav'),(delta,'delta_zlib'),(plain,'plain_zlib')),key=lambda pair:len(pair[0]))
        if DeltaEncoder.decode(packet) != data:
            raise AssertionError('Audio did not reconstruct byte-for-byte')
        return AudioResult(packet,method,len(data),len(delta),len(plain),digest.hex(),layout)


@dataclass(frozen=True)
class AudioResult:
    packet: bytes
    method: str
    original_bytes: int
    delta_candidate_bytes: int
    plain_candidate_bytes: int
    sha256_original: str
    layout: PCMLayout

    @property
    def filename(self) -> str:
        return 'audio.wav' if self.method == 'original_wav' else 'audio.sdtca'

    def manifest(self) -> dict:
        return {**self.layout.metadata(), 'method': self.method,
                'delta_encoding_attempted': True,
                'delta_encoding_selected': self.method == 'delta_zlib',
                'original_bytes': self.original_bytes, 'payload_bytes': len(self.packet),
                'delta_candidate_bytes': self.delta_candidate_bytes,
                'plain_zlib_candidate_bytes': self.plain_candidate_bytes,
                'bytes_saved': self.original_bytes-len(self.packet),
                'reduction_percent': round(100*(self.original_bytes-len(self.packet))/self.original_bytes,2),
                'sha256_original': self.sha256_original,
                'sha256_payload': sha256(self.packet).hexdigest(),
                'exact_roundtrip_verified': True, 'audio_model_tokens_measured': False,
                'transcription_performed': False, 'packet_path': 'payload/audio/'+self.filename}


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='Lossless PCM WAV delta encoder/decoder')
    parser.add_argument('operation',choices=['encode','decode'])
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    data = args.input.read_bytes()
    result = DeltaEncoder.encode(data).packet if args.operation == 'encode' else DeltaEncoder.decode(data)
    args.output.write_bytes(result)

"""Audio transport tests with real PCM bytes, API and package recovery."""
import io
import random
import struct
import wave
import zipfile
from hashlib import sha256
import pytest
from askly_layer.audio_delta import DeltaEncoder, inspect_wav
from askly_layer.service import CompressionService


def wav(width,channels,frames):
    stream=io.BytesIO()
    with wave.open(stream,'wb') as w:
        w.setparams((channels,width,16000,0,'NONE',''))
        w.writeframes(frames)
    return stream.getvalue()


@pytest.mark.parametrize('width',[1,2,3,4])
@pytest.mark.parametrize('channels',[1,2,3])
def test_sample_width_and_channel_roundtrip(width,channels):
    rnd=random.Random(12345)
    samples=bytes(rnd.getrandbits(8) for _ in range(width*channels*201))
    source=wav(width,channels,samples)
    layout=inspect_wav(source)
    delta=DeltaEncoder.transform(source,layout)
    assert DeltaEncoder.transform(delta,layout,inverse=True)==source
    result=DeltaEncoder.encode(source)
    assert len(result.packet)<=len(source)
    assert DeltaEncoder.decode(result.packet)==source
    assert result.manifest()['sha256_original']==sha256(source).hexdigest()


def test_delta_beats_plain_zlib_and_keeps_metadata():
    source=wav(2,2,b''.join(struct.pack('<hh',i%30000,-(i%30000)) for i in range(32000)))
    # Arbitrary metadata and non-audio trailing bytes are preserved.
    chunk=b'JUNK'+struct.pack('<I',5)+b'abcde\x00'
    body=source[8:12]+chunk+source[12:]
    source=b'RIFF'+struct.pack('<I',len(body))+body+b'trailer'
    r=DeltaEncoder.encode(source)
    assert r.method=='delta_zlib'
    assert len(r.packet)<r.plain_candidate_bytes
    assert DeltaEncoder.decode(r.packet)==source
    for broken in (r.packet[:-1],r.packet[:20]+b'\x00'*20+r.packet[40:]):
        with pytest.raises(ValueError): DeltaEncoder.decode(broken)


def test_raw_fallback_and_invalid_format():
    source=wav(1,1,b'\x00')
    result=DeltaEncoder.encode(source)
    assert result.method=='original_wav' and result.packet==source
    with pytest.raises(ValueError): DeltaEncoder.encode(b'not audio')
    float_source=bytearray(source)
    struct.pack_into('<H',float_source,20,3)
    with pytest.raises(ValueError,match='integer PCM'): DeltaEncoder.encode(bytes(float_source))


def test_package_and_api_integration():
    source=wav(2,1,b''.join(struct.pack('<h',i%10000) for i in range(16000)))
    job=CompressionService(profile='fast').compress_file('sample.wav',source)
    summary=job.summary()
    assert summary['audio']['delta_encoding_selected']
    assert summary['audio_model_tokens_measured'] is False
    assert summary['exact_markdown_reconstruction_verified']
    assert summary['audio_bytes_after']<summary['audio_bytes_before']
    assert job.dispatch_payload()['audio'][0]['requires_audio_capable_model']
    assert job.dispatch_payload()['images']==[]
    for archive in (job.output_zip(),job.slim_zip()):
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            assert DeltaEncoder.decode(z.read(summary['audio']['packet_path']))==source
    from fastapi.testclient import TestClient
    from askly_layer.api import app
    with TestClient(app) as client:
        response=client.post('/v1/compress/fast/file',files={'file':('sample.wav',source,'audio/wav')})
        assert response.status_code==200
        row=response.json()
        assert row['audio']['exact_roundtrip_verified']
        base='/v1/jobs/'+row['job_id']
        assert client.get(base+'/audio').content==source
        assert DeltaEncoder.decode(client.get(base+'/audio-packet').content)==source
        assert client.get(base+'/dispatch').json()['audio'][0]['url']==base+'/audio'

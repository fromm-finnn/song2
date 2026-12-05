"""Metadata/ZIP guards using synthetic fixtures only, no model/media requests."""
import io
import json
import struct
import zipfile

from PIL import Image, PngImagePlugin
import pytest

from evaluation import release_bundle as bundle


def webp(alpha=False, lossless=True):
    image=Image.new('RGBA' if alpha else 'RGB',(12,9),(20,40,80,100) if alpha else (20,40,80))
    exif=Image.Exif();exif[270]='synthetic metadata, not a private record'
    output=io.BytesIO();image.save(output,format='WEBP',lossless=lossless,exif=exif)
    return output.getvalue()


@pytest.mark.parametrize('alpha',[False,True])
def test_webp_removes_metadata_preserves_pixels_and_payload(alpha):
    original=webp(alpha);cleaned,removed=bundle.strip_webp(original)
    assert removed==['EXIF']
    assert b'synthetic metadata' not in cleaned
    assert b'VP8X' not in cleaned and b'EXIF' not in cleaned
    with Image.open(io.BytesIO(original)) as a,Image.open(io.BytesIO(cleaned)) as b:
        assert a.convert('RGBA').tobytes()==b.convert('RGBA').tobytes()
        assert not b.info.get('exif')
    assert bundle.strip_webp(cleaned)==(cleaned,[])


def test_webp_rejects_lossy_and_malformed_input():
    for data in (webp(lossless=False),webp()+b'extra',b'not a webp'):
        with pytest.raises(ValueError):bundle.strip_webp(data)


def test_webp_rejects_unknown_chunks_instead_of_copying_them():
    data=webp();extra=b'JUNK'+struct.pack('<I',4)+b'test'
    data=data[:4]+struct.pack('<I',len(data)-8+len(extra))+data[8:]+extra
    with pytest.raises(ValueError,match='LOSSLESS_WEBP'):bundle.strip_webp(data)


def test_png_removes_text_and_exif_without_reencoding_pixels():
    image=Image.new('RGBA',(13,11),(40,50,60,180));info=PngImagePlugin.PngInfo()
    info.add_text('Comment','synthetic metadata')
    exif=Image.Exif();exif[270]='synthetic description'
    stream=io.BytesIO();image.save(stream,format='PNG',pnginfo=info,exif=exif)
    original=stream.getvalue();cleaned,removed=bundle.strip_png(original)
    assert set(removed)=={'tEXt','eXIf'}
    assert b'synthetic metadata' not in cleaned
    with Image.open(io.BytesIO(cleaned)) as after:
        assert after.tobytes()==image.tobytes()
        assert not after.info
    assert bundle.strip_png(cleaned)==(cleaned,[])


def test_png_crc_and_trailing_bytes_fail_closed():
    stream=io.BytesIO();Image.new('RGB',(5,5)).save(stream,format='PNG');original=stream.getvalue()
    corrupt=bytearray(original);corrupt[20]^=1
    for data in (bytes(corrupt),original+b'extra'):
        with pytest.raises(ValueError):bundle.strip_png(data)


@pytest.mark.parametrize('name',['../escape','/absolute','C:/drive','a\\b','a/../b','a//b','x\x00y'])
def test_archive_names_cannot_escape_or_normalize_ambiguously(name):
    with pytest.raises(ValueError):bundle.safe_name(name)


def test_bundle_readme_resolves_source_links_without_claiming_zip_is_an_app():
    text='## 1. Introduction\n[x](portfolio_release/data/measurements.json) [code](characters/original/profile.json)'
    result=bundle.render_readme(text)
    assert '(data/measurements.json)' in result
    assert '(REPRODUCIBILITY.md#source-layout)' in result
    assert 'assets-only package' in result


def test_unexpected_private_media_is_rejected_before_opening(tmp_path,monkeypatch):
    (tmp_path/'not-for-release.wav').write_bytes(b'not audio')
    monkeypatch.setattr(bundle,'PUBLIC',tmp_path)
    with pytest.raises(ValueError,match='UNEXPECTED_RELEASE_FILE'):bundle.validate_public()


def test_zip_verifier_rejects_unlisted_files_and_hash_changes(tmp_path,monkeypatch):
    content=b'public fixture';entry={'path':'example.md','bytes':len(content),'sha256':bundle.digest(content)}
    manifest=json.dumps({'entries':[entry]}).encode()
    (tmp_path/'RELEASE_MANIFEST.json').write_bytes(manifest)
    archive=tmp_path/'owned.zip'
    monkeypatch.setattr(bundle,'PUBLIC',tmp_path);monkeypatch.setattr(bundle,'ARCHIVE',archive)
    monkeypatch.setattr(bundle,'validate_public',lambda:[entry])
    for extra,corrupt in ((True,False),(False,True)):
        with zipfile.ZipFile(archive,'w') as z:
            z.writestr('SONG2_PORTFOLIO_ASSETS/RELEASE_MANIFEST.json',manifest)
            z.writestr('SONG2_PORTFOLIO_ASSETS/example.md',b'changed' if corrupt else content)
            if extra:z.writestr('SONG2_PORTFOLIO_ASSETS/unlisted.txt','not allowed')
        with pytest.raises(ValueError):bundle.verify_archive()
